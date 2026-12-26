"""Native, dynamically switchable Agent capabilities for the local RPC bridge.

The registry exposes SDK-owned operations as Python Agent tools and as direct
RPC resources. It never routes these operations through TypeScript callbacks.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..tools import Tool
from ..notes import make_notes_tool
from ..memory_tools import make_memory_tool


CAPABILITY_NAMES = ("notes", "memory", "files", "sandbox", "python_packages")
WORKSPACE_CAPABILITIES = frozenset({"files", "sandbox", "python_packages"})
DEFAULT_CAPABILITIES = {
    "notes": True,
    "memory": False,
    "files": False,
    "sandbox": False,
    "python_packages": False,
}
MAX_WRITE_BYTES = 4 * 1024 * 1024
MAX_LIST_FILES = 500
MAX_FILE_TOOL_TEXT = 80_000

CAPABILITY_TOOLS: dict[str, tuple[str, ...]] = {
    "notes": ("notes",),
    "memory": ("memory",),
    "files": ("read_file", "write_file", "list_files"),
    "sandbox": (
        "run_command", "start_process", "process_status", "process_output",
        "stop_process", "sandbox_status",
    ),
    "python_packages": (
        "install_package", "list_packages", "uninstall_package",
        "clear_package_cache", "reset_package_environment",
    ),
}
ALL_NATIVE_TOOL_NAMES = frozenset(
    name for names in CAPABILITY_TOOLS.values() for name in names
)
_PACKAGE_SPEC = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_.-]*(?:\[[A-Za-z0-9_,.-]+\])?"
    r"(?:(?:==|>=|<=|~=|!=|>|<)[A-Za-z0-9.*+!-]+)?$"
)
_PACKAGE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    function: Any,
    *,
    required: Sequence[str] = (),
) -> Tool:
    return Tool(
        function=function,
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
    )


class AgentCapabilityRegistry:
    """Owns the built-in tools and their per-Agent enable/disable state."""

    def __init__(
        self,
        client: Any,
        agent: Any,
        *,
        host_tool_names: Sequence[str],
        workspace: Mapping[str, Any] | None = None,
        requested: Mapping[str, Any] | None = None,
    ) -> None:
        self.client = client
        self.agent = agent
        self.workspace: Path | None = None
        self.share_network = False
        self.file_max_bytes = 20 * 1024 * 1024
        if workspace is not None:
            if not isinstance(workspace, Mapping):
                raise ValueError("workspace must be an object")
            root = workspace.get("root")
            if not isinstance(root, str) or not root.strip():
                raise ValueError("workspace.root must be a non-empty path")
            self.workspace = Path(root).expanduser().resolve()
            if not self.workspace.exists() or not self.workspace.is_dir():
                raise ValueError(f"workspace root is not an existing directory: {self.workspace}")
            share_network = workspace.get("share_network", False)
            if not isinstance(share_network, bool):
                raise ValueError("workspace.share_network must be a boolean")
            self.share_network = share_network
            file_max_bytes = workspace.get("file_max_bytes", self.file_max_bytes)
            if isinstance(file_max_bytes, bool) or not isinstance(file_max_bytes, int):
                raise ValueError("workspace.file_max_bytes must be an integer")
            self.file_max_bytes = file_max_bytes
            if not 1 <= self.file_max_bytes <= 20 * 1024 * 1024:
                raise ValueError("workspace.file_max_bytes must be between 1 and 20 MiB")

        self._sandbox: Any = None
        self._sandbox_lock = asyncio.Lock()
        self._custom_tools = set(host_tool_names)
        self._legacy_override: set[str] | None = None
        collisions = self._custom_tools.intersection(ALL_NATIVE_TOOL_NAMES)
        if collisions:
            raise ValueError("Host tools use reserved SDK tool names: " + ", ".join(sorted(collisions)))

        self.enabled = dict(DEFAULT_CAPABILITIES)
        self.enabled["memory"] = bool(getattr(agent, "memory_enabled", False))
        if requested is not None:
            if not isinstance(requested, Mapping):
                raise ValueError("capabilities must be an object")
            unknown = set(requested).difference(CAPABILITY_NAMES)
            if unknown:
                raise ValueError("Unknown capabilities: " + ", ".join(sorted(unknown)))
            for name, value in requested.items():
                if not isinstance(value, bool):
                    raise ValueError(f"capabilities.{name} must be a boolean")
                self.enabled[name] = value

        self._register_tools()
        # Package operations use the same OS sandbox as command execution.
        if self.enabled["python_packages"]:
            self.enabled["sandbox"] = True
        for name in WORKSPACE_CAPABILITIES:
            if self.enabled[name] and self.workspace is None:
                raise ValueError(f"Capability {name!r} requires workspace.root")
        self._apply()
        
    def _register_tools(self) -> None:
        if "notes" not in self.agent.tools:
            self.agent.add_tools([make_notes_tool(self.agent.notes)])
        if "memory" not in self.agent.tools:
            self.agent.add_tools([
                make_memory_tool(self.client.memory, namespace=self.agent.memory_namespace)
            ])

        tools = [
            _tool(
                "read_file",
                "Read and process a file inside the configured workspace. Supports text, documents and Runtime-supported media.",
                {
                    "path": {"type": "string", "description": "Workspace-relative file path."},
                    "profile": {"type": "string", "enum": ["agent", "document", "code"]},
                    "query": {"type": "string", "description": "Optional question about image/audio/video content."},
                },
                self.read_file,
                required=("path",),
            ),
            _tool(
                "write_file",
                "Create or replace a UTF-8 text file inside the configured workspace.",
                {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "create_parents": {"type": "boolean"},
                },
                self.write_file,
                required=("path", "content"),
            ),
            _tool(
                "list_files",
                "List workspace-relative files matching a glob pattern. Common generated/cache directories are excluded.",
                {
                    "pattern": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIST_FILES},
                },
                self.list_files,
            ),
            _tool(
                "run_command",
                "Run a command in the isolated Linux workspace sandbox. Commands are argv arrays by default; pass a string only when shell syntax is required.",
                {
                    "command": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}},
                        ]
                    },
                    "cwd": {"type": "string"},
                    "timeout_s": {"type": "number", "minimum": 0.1},
                    "env": {"type": "object", "additionalProperties": {"type": "string"}},
                },
                self.run_command,
                required=("command",),
            ),
            _tool(
                "start_process",
                "Start a long-running command in the isolated workspace sandbox and return its process ID.",
                {
                    "command": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}},
                        ]
                    },
                    "cwd": {"type": "string"},
                    "env": {"type": "object", "additionalProperties": {"type": "string"}},
                },
                self.start_process,
                required=("command",),
            ),
            _tool("process_status", "Check a sandbox process.", {
                "process_id": {"type": "string"},
            }, self.process_status, required=("process_id",)),
            _tool("process_output", "Read bounded stdout and stderr from a sandbox process.", {
                "process_id": {"type": "string"},
            }, self.process_output, required=("process_id",)),
            _tool("stop_process", "Stop a sandbox process.", {
                "process_id": {"type": "string"},
                "grace_s": {"type": "number", "minimum": 0},
            }, self.stop_process, required=("process_id",)),
            _tool("sandbox_status", "Return sandbox availability, process counts and resource limits.", {}, self.sandbox_status),
            _tool(
                "install_package",
                "Install a Python package into the workspace-persistent sandbox virtual environment.",
                {
                    "package": {"type": "string", "description": "Package name and optional version constraint, e.g. requests>=2.31."},
                    "upgrade": {"type": "boolean"},
                },
                self.install_package,
                required=("package",),
            ),
            _tool("list_packages", "List packages installed in the sandbox virtual environment.", {}, self.list_packages),
            _tool(
                "uninstall_package",
                "Uninstall one package from the sandbox virtual environment.",
                {"package": {"type": "string"}},
                self.uninstall_package,
                required=("package",),
            ),
            _tool("clear_package_cache", "Clear the sandbox pip download/build cache while preserving installed packages.", {}, self.clear_package_cache),
            _tool("reset_package_environment", "Remove workspace-installed packages and recreate the sandbox virtual environment.", {}, self.reset_package_environment),
        ]
        self.agent.add_tools(tools)

    def _apply(self) -> list[str]:
        if self._legacy_override is not None:
            names = set(self._legacy_override)
        else:
            names = set(self._custom_tools)
            for capability, enabled in self.enabled.items():
                if enabled:
                    names.update(CAPABILITY_TOOLS[capability])
        self.agent.memory_enabled = bool(self.enabled["memory"])
        self.agent.set_available_tools(names)
        return list(self.agent.available_tool_names)

    def list(self) -> dict[str, Any]:
        return {
            "workspace": {
                "root": str(self.workspace) if self.workspace else None,
                "share_network": self.share_network,
                "configured": self.workspace is not None,
            },
            "capabilities": {
                name: {
                    "enabled": self.enabled[name],
                    "tools": list(CAPABILITY_TOOLS[name]),
                    "requires_workspace": name in WORKSPACE_CAPABILITIES,
                    "configured": name not in WORKSPACE_CAPABILITIES or self.workspace is not None,
                }
                for name in CAPABILITY_NAMES
            },
            "registered_tools": list(self.agent.tools),
            "available_tools": list(self.agent.available_tool_names),
        }

    def enable(self, names: Sequence[str]) -> dict[str, Any]:
        self._legacy_override = None
        for name in names:
            self._validate_capability(name)
            if name in WORKSPACE_CAPABILITIES and self.workspace is None:
                raise ValueError(f"Capability {name!r} requires workspace.root at Agent creation")
        for name in names:
            self.enabled[name] = True
        if "python_packages" in names:
            self.enabled["sandbox"] = True
        self._apply()
        return self.list()

    def disable(self, names: Sequence[str]) -> dict[str, Any]:
        self._legacy_override = None
        for name in names:
            self._validate_capability(name)
        for name in names:
            self.enabled[name] = False
        if "sandbox" in names:
            self.enabled["python_packages"] = False
        self._apply()
        return self.list()

    def set(self, names: Sequence[str]) -> dict[str, Any]:
        self._legacy_override = None
        selected = set(names)
        unknown = selected.difference(CAPABILITY_NAMES)
        if unknown:
            raise ValueError("Unknown capabilities: " + ", ".join(sorted(unknown)))
        for name in WORKSPACE_CAPABILITIES.intersection(selected):
            if self.workspace is None:
                raise ValueError(f"Capability {name!r} requires workspace.root at Agent creation")
        self.enabled = {name: name in selected for name in CAPABILITY_NAMES}
        if self.enabled["python_packages"]:
            self.enabled["sandbox"] = True
        self._apply()
        return self.list()

    def set_available_tools(self, names: Sequence[str]) -> dict[str, Any]:
        """Preserve the legacy exact tool-surface override, including partial groups."""
        selected = set(names)
        unknown = selected.difference(self.agent.tools)
        if unknown:
            raise ValueError("Unknown tools: " + ", ".join(sorted(unknown)))
        self._custom_tools = selected.difference(ALL_NATIVE_TOOL_NAMES)
        self._legacy_override = selected
        for name, tool_names in CAPABILITY_TOOLS.items():
            self.enabled[name] = set(tool_names).issubset(selected)
        if self.enabled["python_packages"]:
            self.enabled["sandbox"] = True
        self._apply()
        return self.list()

    @staticmethod
    def _validate_capability(name: str) -> None:
        if name not in CAPABILITY_NAMES:
            raise ValueError(f"Unknown capability {name!r}; expected one of {', '.join(CAPABILITY_NAMES)}")

    def _require(self, capability: str) -> None:
        if not self.enabled[capability]:
            raise PermissionError(f"Agent capability {capability!r} is disabled")
        if capability in WORKSPACE_CAPABILITIES and self.workspace is None:
            raise ValueError(f"Agent capability {capability!r} requires workspace.root")

    def _resolve_path(self, value: str, *, must_exist: bool = False) -> Path:
        self._require("files")
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError("path must be a non-empty workspace-relative path")
        candidate = Path(value)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError("path must stay relative to the workspace")
        assert self.workspace is not None
        resolved = (self.workspace / candidate).resolve(strict=must_exist)
        if not resolved.is_relative_to(self.workspace):
            raise ValueError("path resolves outside the configured workspace")
        if must_exist and not resolved.is_file():
            raise FileNotFoundError(resolved)
        return resolved

    async def read_file(
        self,
        path: str,
        profile: str = "agent",
        query: str | None = None,
    ) -> dict[str, Any]:
        source = self._resolve_path(path, must_exist=True)
        result = await self.client.files.read(source, profile=profile, query=query)
        text = result.text
        truncated = len(text) > MAX_FILE_TOOL_TEXT
        return {
            "path": source.relative_to(self.workspace).as_posix(),  # type: ignore[union-attr]
            "filename": result.filename,
            "mime_type": result.mime_type,
            "detected_kind": result.detected_kind,
            "text": text[:MAX_FILE_TOOL_TEXT],
            "text_truncated": truncated,
            "source_sha256": result.source_sha256,
            "source_size_bytes": result.source_size_bytes,
            "supported": result.supported,
            "partial": result.partial,
            "warnings": list(result.warnings),
            "metadata": result.metadata,
            "request_id": result.request_id,
        }

    async def write_file(
        self,
        path: str,
        content: str,
        create_parents: bool = True,
    ) -> dict[str, Any]:
        target = self._resolve_path(path)
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        data = content.encode("utf-8")
        if len(data) > min(MAX_WRITE_BYTES, self.file_max_bytes):
            raise ValueError(f"file exceeds the {min(MAX_WRITE_BYTES, self.file_max_bytes)}-byte write limit")

        def write() -> None:
            if create_parents:
                target.parent.mkdir(parents=True, exist_ok=True)
            if not target.parent.is_dir():
                raise FileNotFoundError(target.parent)
            # Re-resolve after parent creation to close the symlink/parent escape window.
            resolved_parent = target.parent.resolve()
            if self.workspace is None or not resolved_parent.is_relative_to(self.workspace):
                raise ValueError("parent directory resolves outside the configured workspace")
            current = target
            if current.exists() and not current.resolve().is_relative_to(self.workspace):
                raise ValueError("target resolves outside the configured workspace")
            with tempfile.NamedTemporaryFile("wb", dir=resolved_parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.replace(temporary, resolved_parent / target.name)
            finally:
                temporary.unlink(missing_ok=True)

        await asyncio.to_thread(write)
        return {
            "path": target.relative_to(self.workspace).as_posix(),  # type: ignore[union-attr]
            "bytes_written": len(data),
            "created": True,
        }

    async def list_files(self, pattern: str = "**/*", limit: int = 200) -> dict[str, Any]:
        self._require("files")
        if not isinstance(pattern, str) or not pattern or Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            raise ValueError("pattern must be a workspace-relative glob")
        limit = max(1, min(int(limit), MAX_LIST_FILES))
        assert self.workspace is not None

        def collect() -> list[str]:
            excluded = {".git", ".arc-sandbox", "node_modules", ".venv", "__pycache__"}
            found: list[str] = []
            for item in self.workspace.glob(pattern):
                try:
                    resolved = item.resolve()
                    if not resolved.is_relative_to(self.workspace) or not resolved.is_file():
                        continue
                    relative = item.relative_to(self.workspace)
                    if any(part in excluded for part in relative.parts):
                        continue
                    found.append(relative.as_posix())
                except (OSError, ValueError):
                    continue
                if len(found) >= limit + 1:
                    break
            return sorted(found)

        items = await asyncio.to_thread(collect)
        return {"files": items[:limit], "count": min(len(items), limit), "truncated": len(items) > limit}

    async def _get_sandbox(self) -> Any:
        self._require("sandbox")
        async with self._sandbox_lock:
            if self._sandbox is None:
                from ..sandbox import Sandbox
                assert self.workspace is not None
                self._sandbox = await asyncio.to_thread(
                    Sandbox, str(self.workspace), share_network=self.share_network
                )
            return self._sandbox

    async def sandbox_status(self) -> dict[str, Any]:
        sandbox = await self._get_sandbox()
        return await asyncio.to_thread(sandbox.status)

    async def run_command(
        self,
        command: str | Sequence[str],
        cwd: str = ".",
        timeout_s: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        sandbox = await self._get_sandbox()
        result = await asyncio.to_thread(
            sandbox.run, command, cwd=cwd, timeout_s=timeout_s, env=env
        )
        return {
            "command": result.command,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "duration_s": result.duration_s,
            "timed_out": result.timed_out,
            "ok": result.returncode == 0 and not result.timed_out,
        }

    async def start_process(
        self,
        command: str | Sequence[str],
        cwd: str = ".",
        env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        sandbox = await self._get_sandbox()
        info = await asyncio.to_thread(sandbox.start_process, command, cwd=cwd, env=env)
        return {
            "process_id": info.process_id,
            "pid": info.pid,
            "command": info.command,
            "started_at": info.started_at,
        }

    async def process_status(self, process_id: str) -> dict[str, Any]:
        return await asyncio.to_thread((await self._get_sandbox()).process_status, process_id)

    async def process_output(self, process_id: str) -> dict[str, Any]:
        stdout, stderr = await asyncio.to_thread((await self._get_sandbox()).process_output, process_id)
        return {"stdout": stdout, "stderr": stderr}

    async def stop_process(self, process_id: str, grace_s: float = 2.0) -> dict[str, Any]:
        return await asyncio.to_thread(
            (await self._get_sandbox()).stop_process, process_id, grace_s=grace_s
        )

    async def install_package(self, package: str, upgrade: bool = False) -> dict[str, Any]:
        self._require("python_packages")
        if not isinstance(package, str) or not _PACKAGE_SPEC.fullmatch(package):
            raise ValueError("package must be a package name with an optional version constraint, not a URL or path")
        command = ["python", "-m", "pip", "install", "--disable-pip-version-check"]
        if upgrade:
            command.append("--upgrade")
        command.append(package)
        result = await self.run_command(command, timeout_s=600)
        return result

    async def list_packages(self) -> dict[str, Any]:
        self._require("python_packages")
        result = await self.run_command(
            ["python", "-m", "pip", "list", "--format=json"], timeout_s=60
        )
        if result["returncode"] != 0:
            return result
        try:
            result["packages"] = json.loads(result["stdout"] or "[]")
        except json.JSONDecodeError:
            result["packages"] = []
            result["parse_warning"] = "pip returned invalid JSON"
        return result

    async def uninstall_package(self, package: str) -> dict[str, Any]:
        self._require("python_packages")
        if not isinstance(package, str) or not _PACKAGE_NAME.fullmatch(package):
            raise ValueError("package must be a package name")
        return await self.run_command(
            ["python", "-m", "pip", "uninstall", "--yes", package], timeout_s=300
        )

    async def clear_package_cache(self) -> dict[str, Any]:
        return await asyncio.to_thread((await self._get_sandbox()).clear_package_cache)

    async def reset_package_environment(self) -> dict[str, Any]:
        return await asyncio.to_thread((await self._get_sandbox()).clear_package_environment)

    async def call(self, operation: str, params: Mapping[str, Any]) -> Any:
        """Call a direct, capability-gated SDK resource method."""
        if operation == "files.read":
            return await self.read_file(
                str(params.get("path") or ""),
                profile=str(params.get("profile", "agent")),
                query=params.get("query"),
            )
        if operation == "files.write":
            return await self.write_file(
                str(params.get("path") or ""),
                str(params.get("content") or ""),
                create_parents=bool(params.get("create_parents", True)),
            )
        if operation == "files.list":
            return await self.list_files(
                pattern=str(params.get("pattern", "**/*")),
                limit=int(params.get("limit", 200)),
            )
        if operation == "sandbox.status":
            return await self.sandbox_status()
        if operation == "sandbox.run":
            return await self.run_command(
                params.get("command", []),
                cwd=str(params.get("cwd", ".")),
                timeout_s=params.get("timeout_s"),
                env=params.get("env"),
            )
        if operation == "sandbox.start_process":
            return await self.start_process(
                params.get("command", []),
                cwd=str(params.get("cwd", ".")),
                env=params.get("env"),
            )
        if operation == "sandbox.process_status":
            return await self.process_status(str(params.get("process_id") or ""))
        if operation == "sandbox.process_output":
            return await self.process_output(str(params.get("process_id") or ""))
        if operation == "sandbox.stop_process":
            return await self.stop_process(
                str(params.get("process_id") or ""),
                grace_s=float(params.get("grace_s", 2.0)),
            )
        if operation == "packages.install":
            return await self.install_package(str(params.get("package") or ""), upgrade=bool(params.get("upgrade", False)))
        if operation == "packages.list":
            return await self.list_packages()
        if operation == "packages.uninstall":
            return await self.uninstall_package(str(params.get("package") or ""))
        if operation == "packages.clear_cache":
            self._require("python_packages")
            return await self.clear_package_cache()
        if operation == "packages.reset_environment":
            self._require("python_packages")
            return await self.reset_package_environment()
        raise KeyError(operation)

    async def aclose(self) -> None:
        sandbox, self._sandbox = self._sandbox, None
        if sandbox is not None:
            await asyncio.to_thread(sandbox.close)
