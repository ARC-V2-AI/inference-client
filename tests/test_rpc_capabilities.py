from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arc_v2_inference_client.notes import AgentNotes
from arc_v2_inference_client.rpc.capabilities import AgentCapabilityRegistry
from arc_v2_inference_client.tools import ensure_tool


class AsyncFakeMemory:
    async def retrieve(self, *args, **kwargs):
        return {"memories": []}

    async def remember(self, *args, **kwargs):
        return {"id": 1}

    async def update_memory(self, *args, **kwargs):
        return {"updated": True}

    async def forget(self, *args, **kwargs):
        return {"forgotten": True}


class FakeFiles:
    async def read(self, path, **kwargs):
        source = Path(path)
        return SimpleNamespace(
            text=source.read_text(encoding="utf-8"),
            filename=source.name,
            mime_type="text/plain",
            detected_kind="text",
            source_sha256="sha256-test",
            source_size_bytes=source.stat().st_size,
            supported=True,
            partial=False,
            warnings=(),
            metadata={},
            request_id="request-test",
        )


class FakeClient:
    def __init__(self):
        self.memory = AsyncFakeMemory()
        self.files = FakeFiles()


class FakeAgent:
    def __init__(self):
        self.notes = AgentNotes()
        self.memory_enabled = False
        self.memory_namespace = "default"
        self.tools = {}
        self._available = []

        def host_lookup() -> str:
            return "host"

        self.add_tools([host_lookup])

    @property
    def available_tool_names(self):
        return tuple(self._available)

    def add_tools(self, tools):
        for item in tools:
            spec = ensure_tool(item)
            self.tools[spec.name] = spec

    def set_available_tools(self, names):
        selected = set(names)
        unknown = selected.difference(self.tools)
        if unknown:
            raise ValueError(f"Unknown tools: {sorted(unknown)}")
        self._available = [name for name in self.tools if name in selected]


def make_registry(tmp_path, *, requested=None):
    agent = FakeAgent()
    registry = AgentCapabilityRegistry(
        FakeClient(),
        agent,
        host_tool_names=["host_lookup"],
        workspace={"root": str(tmp_path)},
        requested=requested or {
            "notes": True,
            "memory": False,
            "files": False,
            "sandbox": False,
            "python_packages": False,
        },
    )
    return agent, registry


def test_native_capabilities_are_registered_but_workspace_tools_start_disabled(tmp_path):
    agent, registry = make_registry(tmp_path)

    assert "host_lookup" in agent.available_tool_names
    assert "notes" in agent.available_tool_names
    assert "memory" not in agent.available_tool_names
    assert "read_file" in agent.tools
    assert "run_command" in agent.tools
    assert "install_package" in agent.tools
    assert "read_file" not in agent.available_tool_names
    assert registry.list()["capabilities"]["files"]["enabled"] is False


@pytest.mark.asyncio
async def test_files_capability_can_be_enabled_disabled_and_reenabled_without_agent_recreation(tmp_path):
    agent, registry = make_registry(tmp_path)
    identity = id(agent)

    enabled = registry.enable(["files"])
    assert enabled["capabilities"]["files"]["enabled"] is True
    assert "read_file" in agent.available_tool_names
    assert "write_file" in agent.available_tool_names
    assert "host_lookup" in agent.available_tool_names

    written = await registry.write_file("src/main.py", "print('ARC')\n")
    assert written["bytes_written"] == len("print('ARC')\n".encode())
    assert (tmp_path / "src/main.py").read_text(encoding="utf-8") == "print('ARC')\n"

    listing = await registry.list_files("**/*.py")
    assert listing["files"] == ["src/main.py"]

    read = await registry.read_file("src/main.py")
    assert read["text"] == "print('ARC')\n"
    assert read["source_sha256"] == "sha256-test"

    registry.disable(["files"])
    assert "read_file" not in agent.available_tool_names
    with pytest.raises(PermissionError, match="disabled"):
        await registry.read_file("src/main.py")

    registry.enable(["files"])
    assert "read_file" in agent.available_tool_names
    assert id(agent) == identity


def test_workspace_paths_cannot_escape_through_parent_segments_or_symlinks(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (workspace / "escape.txt").symlink_to(outside)

    _, registry = make_registry(workspace)
    registry.enable(["files"])

    with pytest.raises(ValueError, match="relative"):
        registry._resolve_path("../outside.txt")
    with pytest.raises(ValueError, match="outside"):
        registry._resolve_path("escape.txt")


def test_python_packages_automatically_enables_sandbox_and_sandbox_disable_cascades(tmp_path):
    agent, registry = make_registry(tmp_path)

    state = registry.enable(["python_packages"])
    assert state["capabilities"]["python_packages"]["enabled"] is True
    assert state["capabilities"]["sandbox"]["enabled"] is True
    assert "install_package" in agent.available_tool_names
    assert "run_command" in agent.available_tool_names

    state = registry.disable(["sandbox"])
    assert state["capabilities"]["sandbox"]["enabled"] is False
    assert state["capabilities"]["python_packages"]["enabled"] is False
    assert "install_package" not in agent.available_tool_names


def test_workspace_capabilities_require_a_configured_workspace():
    agent = FakeAgent()
    with pytest.raises(ValueError, match="workspace.root"):
        AgentCapabilityRegistry(
            FakeClient(),
            agent,
            host_tool_names=[],
            workspace=None,
            requested={"files": True},
        )


def test_dynamic_memory_toggle_updates_agent_memory_state_and_preserves_host_tools(tmp_path):
    agent, registry = make_registry(tmp_path)

    registry.enable(["memory"])
    assert agent.memory_enabled is True
    assert "memory" in agent.available_tool_names
    assert "host_lookup" in agent.available_tool_names

    registry.disable(["memory"])
    assert agent.memory_enabled is False
    assert "memory" not in agent.available_tool_names
    assert "host_lookup" in agent.available_tool_names


def test_legacy_set_available_tools_maps_native_tools_to_capability_groups(tmp_path):
    agent, registry = make_registry(tmp_path)

    state = registry.set_available_tools(["host_lookup", "notes", "read_file", "write_file", "list_files"])
    assert state["capabilities"]["files"]["enabled"] is True
    assert state["capabilities"]["notes"]["enabled"] is True
    assert state["capabilities"]["sandbox"]["enabled"] is False
    assert "host_lookup" in agent.available_tool_names
    assert "read_file" in agent.available_tool_names


def test_workspace_network_option_must_be_boolean(tmp_path):
    agent = FakeAgent()
    with pytest.raises(ValueError, match="share_network must be a boolean"):
        AgentCapabilityRegistry(
            FakeClient(),
            agent,
            host_tool_names=[],
            workspace={"root": str(tmp_path), "share_network": "false"},
        )


def test_legacy_tools_set_can_select_individual_native_tools(tmp_path):
    agent, registry = make_registry(tmp_path)

    state = registry.set_available_tools(["host_lookup", "read_file"])
    assert state["available_tools"] == ["host_lookup", "read_file"]
    assert state["capabilities"]["files"]["enabled"] is False
    assert state["capabilities"]["notes"]["enabled"] is True

    state = registry.enable(["files"])
    assert state["capabilities"]["files"]["enabled"] is True
    assert state["capabilities"]["notes"]["enabled"] is True
    assert "host_lookup" in state["available_tools"]
    assert set(("read_file", "write_file", "list_files")).issubset(state["available_tools"])

