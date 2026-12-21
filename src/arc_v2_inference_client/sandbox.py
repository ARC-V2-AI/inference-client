"""Linux process sandbox built on bubblewrap.

This backend fails closed: it never falls back to running commands directly on
the host when bubblewrap is unavailable or cannot create its namespaces.
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any


class SandboxError(RuntimeError):
    """Base error for sandbox execution failures."""


class SandboxUnavailableError(SandboxError):
    """Raised when a secure OS sandbox cannot be created."""


class SandboxConfigurationError(SandboxError):
    """Raised for invalid or unsupported sandbox configuration."""


@dataclass(frozen=True, slots=True)
class SandboxLimits:
    timeout_s: float = 30.0
    cpu_seconds: int = 180
    memory_bytes: int = 4 * 1024 * 1024 * 1024
    file_size_bytes: int = 128 * 1024 * 1024
    output_bytes: int = 1 * 1024 * 1024
    open_files: int = 64
    processes: int = 64

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if min(self.cpu_seconds, self.memory_bytes, self.file_size_bytes,
               self.output_bytes, self.open_files, self.processes) <= 0:
            raise ValueError("sandbox resource limits must all be positive")


@dataclass(frozen=True, slots=True)
class SandboxResult:
    command: str | tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


@dataclass(frozen=True, slots=True)
class SandboxProcessInfo:
    process_id: str
    pid: int
    command: str | tuple[str, ...]
    started_at: float


@dataclass(slots=True)
class _ProcessRecord:
    info: SandboxProcessInfo
    process: subprocess.Popen[bytes]
    temp_dir: tempfile.TemporaryDirectory[str]
    stdout_file: Any
    stderr_file: Any
    lock: threading.RLock = field(default_factory=threading.RLock)


_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]{0,127}$")
_RESERVED_ENV = {
    "PATH", "HOME", "LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH",
    "PYTHONHOME", "BASH_ENV", "ENV",
}
_SANDBOX_STATE_DIR = ".arc-sandbox"
_PIP_CACHE_MAX_BYTES = 512 * 1024 * 1024


class Sandbox:
    """A per-workspace Linux sandbox using bubblewrap namespaces.

    The workspace is the only writable host bind mount. The rest of the
    filesystem visible to the process is a minimal, read-only runtime view.
    Network namespaces are disabled. If bwrap or user namespaces are
    unavailable, execution raises SandboxUnavailableError rather than
    running on the host.
    """

    def __init__(
        self,
        workspace: str | Path,
        *,
        limits: SandboxLimits | None = None,
        bwrap_path: str | None = None,
        env: Mapping[str, str] | None = None,
        share_network: bool = False,
    ) -> None:
        if sys.platform != "linux":
            raise SandboxUnavailableError("The bubblewrap sandbox is currently supported only on Linux.")
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        if not self.workspace.is_dir():
            raise SandboxConfigurationError("workspace must be a directory")
        self._prepare_package_environment()
        self.limits = limits or SandboxLimits()
        self.bwrap_path = bwrap_path or shutil.which("bwrap")
        if not self.bwrap_path:
            raise SandboxUnavailableError(
                "bubblewrap (bwrap) is required. Install bubblewrap; ARC will not run unsandboxed."
            )
        self.prlimit_path = shutil.which("prlimit")
        if not self.prlimit_path:
            raise SandboxUnavailableError(
                "prlimit (util-linux) is required to enforce process resource limits."
            )
        self.env = self._validate_env(env or {})
        self.share_network = bool(share_network)
        self._processes: dict[str, _ProcessRecord] = {}
        self._lock = threading.RLock()
        self._closed = False

    def _prepare_package_environment(self) -> None:
        """Create persistent, workspace-scoped locations for pip and Python user installs."""
        state_dir = self.workspace / _SANDBOX_STATE_DIR
        resolved = state_dir.resolve()
        if not resolved.is_relative_to(self.workspace):
            raise SandboxConfigurationError(
                "The sandbox state directory must remain inside the selected workspace."
            )
        state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        state_dir.chmod(0o700)
        self.state_dir = state_dir
        self.home_dir = state_dir / "home"
        self.venv_dir = state_dir / "venv"
        self.pip_cache_dir = state_dir / "pip-cache"
        self.temp_path = state_dir / "tmp"
        for directory in (self.home_dir, self.pip_cache_dir, self.temp_path):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            resolved_directory = directory.resolve()
            if not resolved_directory.is_relative_to(self.workspace):
                raise SandboxConfigurationError(
                    f"Sandbox directory escaped workspace: {directory.name}"
                )
            directory.chmod(0o700)
        self._ensure_virtual_environment()
        self._repair_pip_launchers()
        # Cache is disposable. Keep installed packages, but reclaim a runaway
        # download/build cache automatically instead of deleting the environment.
        if self._directory_size(self.pip_cache_dir) > _PIP_CACHE_MAX_BYTES:
            self.clear_package_cache()

    def _ensure_virtual_environment(self) -> None:
        """Create a workspace venv from the system Python mounted inside bubblewrap."""
        venv_python = self.venv_dir / "bin" / "python"
        venv_pip = self.venv_dir / "bin" / "pip"
        venv_config = self.venv_dir / "pyvenv.cfg"
        if not (venv_python.is_file() and venv_pip.is_file() and venv_config.is_file()):
            if self.venv_dir.exists():
                shutil.rmtree(self.venv_dir)
            base_python = next(
                (
                    candidate for candidate in (Path("/usr/bin/python3"), Path("/usr/bin/python"))
                    if candidate.is_file() and os.access(candidate, os.X_OK)
                ),
                None,
            )
            if base_python is None:
                raise SandboxConfigurationError(
                    "The sandbox needs /usr/bin/python3 (or /usr/bin/python) to create its "
                    "persistent workspace environment. Install the system Python package first."
                )
            try:
                completed = subprocess.run(
                    [str(base_python), "-m", "venv", "--copies", str(self.venv_dir)],
                    capture_output=True, text=True, timeout=120, check=False,
                )
                if completed.returncode != 0:
                    detail = (completed.stderr or completed.stdout or "venv creation failed").strip()
                    raise SandboxConfigurationError(
                        f"Could not initialize the sandbox Python environment: {detail[:500]}"
                    )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise SandboxConfigurationError(
                    "Could not initialize the persistent workspace Python environment: "
                    f"{type(exc).__name__}: {str(exc)[:240]}"
                ) from exc
        resolved_venv = self.venv_dir.resolve()
        if not resolved_venv.is_relative_to(self.workspace):
            raise SandboxConfigurationError("The package virtual environment escaped the workspace.")
        self.venv_dir.chmod(0o700)

    def _repair_pip_launchers(self) -> None:
        """Rewrite pip entry-point shebangs for the sandbox's /workspace mount path."""
        sandbox_python = f"/workspace/{_SANDBOX_STATE_DIR}/venv/bin/python"
        bin_dir = self.venv_dir / "bin"
        for launcher in bin_dir.glob("pip*"):
            if not launcher.is_file():
                continue
            try:
                contents = launcher.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            lines = contents.splitlines()
            if not lines or not lines[0].startswith("#!"):
                continue
            expected = f"#!{sandbox_python}"
            if lines[0] != expected:
                lines[0] = expected
                launcher.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
            launcher.chmod(0o700)

    @staticmethod
    def _directory_size(path: Path) -> int:
        total = 0
        for root, dirs, files in os.walk(path, followlinks=False):
            dirs[:] = [name for name in dirs if not (Path(root) / name).is_symlink()]
            for name in files:
                candidate = Path(root) / name
                try:
                    if not candidate.is_symlink():
                        total += candidate.stat().st_size
                except OSError:
                    continue
        return total

    def clear_package_cache(self) -> dict[str, int | str]:
        """Clear only pip's download/build cache; installed user packages are preserved."""
        before = self._directory_size(self.pip_cache_dir) if self.pip_cache_dir.exists() else 0
        if self.pip_cache_dir.exists():
            shutil.rmtree(self.pip_cache_dir)
        self.pip_cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        return {
            "cache_cleared": True,
            "bytes_freed": before,
            "cache_bytes": self._directory_size(self.pip_cache_dir),
            "installed_packages_preserved": True,
            "path": f"/workspace/{_SANDBOX_STATE_DIR}/pip-cache",
        }

    def clear_package_environment(self) -> dict[str, int | str]:
        """Reset workspace-installed Python packages; refuse while a command is running."""
        with self._lock:
            running = [
                record for record in self._processes.values()
                if record.process.poll() is None
            ]
            if running:
                raise SandboxError(
                    "Cannot reset sandbox packages while a sandbox process is running. Stop processes first."
                )
        before = self._directory_size(self.venv_dir) if self.venv_dir.exists() else 0
        if self.venv_dir.exists():
            shutil.rmtree(self.venv_dir)
        self._ensure_virtual_environment()
        self._repair_pip_launchers()
        cache = self.clear_package_cache()
        return {
            "environment_reset": True,
            "bytes_freed": before + int(cache.get("bytes_freed", 0)),
            "installed_packages_removed": True,
            "package_path": f"/workspace/{_SANDBOX_STATE_DIR}/venv",
            "pip_cache_cleared": True,
        }

    @staticmethod
    def _validate_env(env: Mapping[str, str]) -> dict[str, str]:
        result: dict[str, str] = {}
        for key, value in env.items():
            name = str(key)
            if not _ENV_NAME.fullmatch(name) or name in _RESERVED_ENV:
                raise SandboxConfigurationError(f"Environment variable {name!r} is not allowed")
            text = str(value)
            if "\x00" in text or len(text) > 16_384:
                raise SandboxConfigurationError(f"Invalid value for environment variable {name!r}")
            result[name] = text
        return result

    @property
    def available(self) -> bool:
        return bool(self.bwrap_path) and not self._closed

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "available": self.available,
                "backend": "bubblewrap",
                "workspace": str(self.workspace),
                "network": "shared with host" if self.share_network else "disabled",
                "package_environment": {
                    "path": f"/workspace/{_SANDBOX_STATE_DIR}/venv",
                    "persistent": True,
                    "virtual_environment": True,
                    "base_interpreter": "/usr/bin/python3 or /usr/bin/python",
                    "installed_bytes": self._directory_size(self.venv_dir),
                    "pip_cache_bytes": self._directory_size(self.pip_cache_dir),
                    "pip_cache_limit_bytes": _PIP_CACHE_MAX_BYTES,
                },
                "active_processes": sum(
                    1 for record in self._processes.values()
                    if record.process.poll() is None
                ),
                "limits": {
                    "timeout_s": self.limits.timeout_s,
                    "cpu_seconds": self.limits.cpu_seconds,
                    "memory_bytes": self.limits.memory_bytes,
                    "file_size_bytes": self.limits.file_size_bytes,
                    "output_bytes": self.limits.output_bytes,
                    "open_files": self.limits.open_files,
                    "processes": self.limits.processes,
                },
            }

    def _workspace_cwd(self, cwd: str | Path | None) -> str:
        relative = Path(cwd or ".")
        if relative.is_absolute():
            raise SandboxConfigurationError("cwd must be relative to the sandbox workspace")
        target = (self.workspace / relative).resolve()
        if not target.is_relative_to(self.workspace):
            raise SandboxConfigurationError("cwd must stay inside the sandbox workspace")
        if not target.is_dir():
            raise SandboxConfigurationError(f"cwd does not exist inside the workspace: {cwd}")
        return target.relative_to(self.workspace).as_posix() or "."

    @staticmethod
    def _runtime_mounts(*, share_network: bool = False) -> list[str]:
        args: list[str] = []
        # Mount only runtime directories needed by common Linux executables.
        # Symlinked top-level paths (e.g. /bin -> usr/bin) are reproduced as
        # symlinks so their targets remain inside the read-only /usr mount.
        for source in ("/usr", "/bin", "/sbin", "/lib", "/lib64"):
            path = Path(source)
            if not path.exists() and not path.is_symlink():
                continue
            if path.is_symlink():
                args.extend(["--symlink", os.readlink(source), source])
            else:
                args.extend(["--ro-bind", source, source])
        # Keep host identity and service configuration files out of the
        # sandbox. Only public CA certificates are exposed for local tooling;
        # networking itself remains disabled in this backend.
        args.extend(["--dir", "/etc", "--dir", "/etc/ssl", "--dir", "/etc/ssl/certs"])
        if Path("/etc/ssl/certs").is_dir():
            args.extend(["--ro-bind", "/etc/ssl/certs", "/etc/ssl/certs"])
        if share_network:
            # --share-net shares the host network namespace, but DNS still needs
            # the host resolver configuration. Bind only public resolver and
            # name-service files; never expose the complete /etc directory.
            for config in (
                "/etc/resolv.conf",
                "/etc/hosts",
                "/etc/nsswitch.conf",
                "/etc/gai.conf",
                "/etc/host.conf",
            ):
                source = Path(config)
                try:
                    resolved = source.resolve(strict=True)
                except (OSError, RuntimeError):
                    continue
                if resolved.is_file():
                    args.extend(["--ro-bind", str(resolved), config])
        return args

    def build_command(
        self,
        command: str | Sequence[str],
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> list[str]:
        if self._closed:
            raise SandboxError("sandbox is closed")
        if isinstance(command, str):
            if not command.strip():
                raise SandboxConfigurationError("command must not be empty")
            argv = ["/bin/sh", "-c", command]
        else:
            argv = [str(value) for value in command]
            if not argv:
                raise SandboxConfigurationError("command must contain at least one argument")
        if any("\x00" in item for item in argv):
            raise SandboxConfigurationError("command arguments must not contain NUL bytes")
        guest_cwd = self._workspace_cwd(cwd)
        child_env = self._validate_env(env or {})
        args = [
            str(self.bwrap_path),
            "--die-with-parent",
            "--new-session",
            "--unshare-all",
            "--cap-drop", "ALL",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            # Mount resolver files before replacing /run with a private tmpfs:
            # systemd-resolved often stores the real resolv.conf under /run.
            *self._runtime_mounts(share_network=self.share_network),
            "--dir", "/run",
            "--dir", "/workspace",
            "--bind", str(self.workspace), "/workspace",
            "--chdir", "/workspace" if guest_cwd == "." else f"/workspace/{guest_cwd}",
            "--clearenv",
            # Keep each invocation isolated while reusing one workspace-scoped
            # virtual environment. PATH makes both "python" and "pip" resolve
            # to that venv without requiring an extra tool or shell activation.
            "--setenv", "HOME", f"/workspace/{_SANDBOX_STATE_DIR}/home",
            "--setenv", "TMPDIR", f"/workspace/{_SANDBOX_STATE_DIR}/tmp",
            "--setenv", "TMP", f"/workspace/{_SANDBOX_STATE_DIR}/tmp",
            "--setenv", "TEMP", f"/workspace/{_SANDBOX_STATE_DIR}/tmp",
            "--setenv", "VIRTUAL_ENV", f"/workspace/{_SANDBOX_STATE_DIR}/venv",
            "--setenv", "PIP_CACHE_DIR", f"/workspace/{_SANDBOX_STATE_DIR}/pip-cache",
            "--setenv", "PIP_DISABLE_PIP_VERSION_CHECK", "1",
            "--setenv", "PATH", f"/workspace/{_SANDBOX_STATE_DIR}/venv/bin:/usr/local/bin:/usr/bin:/bin",
            "--setenv", "LANG", "C.UTF-8",
        ]
        if self.share_network:
            # bwrap explicitly documents --share-net as overriding --unshare-all.
            args.append("--share-net")
        for key, value in {**self.env, **child_env}.items():
            args.extend(["--setenv", key, value])
        args.extend([
            "--",
            str(self.prlimit_path),
            f"--cpu={self.limits.cpu_seconds}",
            f"--as={self.limits.memory_bytes}",
            f"--fsize={self.limits.file_size_bytes}",
            f"--nofile={self.limits.open_files}",
            f"--nproc={self.limits.processes}",
            "--",
            *argv,
        ])
        return args

    def start_process(
        self,
        command: str | Sequence[str],
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> SandboxProcessInfo:
        if self._closed:
            raise SandboxError("sandbox is closed")
        cmd = self.build_command(command, cwd=cwd, env=env)
        temp_dir = tempfile.TemporaryDirectory(prefix="arc-sandbox-")
        stdout_file = open(Path(temp_dir.name) / "stdout.log", "w+b", buffering=0)
        stderr_file = open(Path(temp_dir.name) / "stderr.log", "w+b", buffering=0)
        started = time.monotonic()
        try:
            process = subprocess.Popen(
                cmd,
                cwd=str(self.workspace),
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                start_new_session=True,
                close_fds=True,
            )
        except FileNotFoundError as exc:
            stdout_file.close()
            stderr_file.close()
            temp_dir.cleanup()
            raise SandboxUnavailableError("bubblewrap executable disappeared before launch") from exc
        except OSError as exc:
            stdout_file.close()
            stderr_file.close()
            temp_dir.cleanup()
            raise SandboxUnavailableError(f"Could not start OS sandbox: {exc}") from exc
        info = SandboxProcessInfo(
            process_id=uuid.uuid4().hex,
            pid=process.pid,
            command=command if isinstance(command, str) else tuple(str(x) for x in command),
            started_at=started,
        )
        with self._lock:
            self._processes[info.process_id] = _ProcessRecord(
                info, process, temp_dir, stdout_file, stderr_file
            )
        return info

    def _record(self, process_id: str) -> _ProcessRecord:
        with self._lock:
            record = self._processes.get(process_id)
        if record is None:
            raise SandboxError(f"Unknown sandbox process: {process_id}")
        return record

    @staticmethod
    def _read_file(file_obj: Any, limit: int) -> str:
        file_obj.flush()
        file_obj.seek(0)
        data = file_obj.read(limit + 1)
        truncated = len(data) > limit
        if truncated:
            data = data[:limit]
        text = data.decode("utf-8", errors="replace")
        if truncated:
            text += "\n[ARC sandbox output truncated]"
        return text

    def process_output(self, process_id: str) -> tuple[str, str]:
        record = self._record(process_id)
        with record.lock:
            return (
                self._read_file(record.stdout_file, self.limits.output_bytes),
                self._read_file(record.stderr_file, self.limits.output_bytes),
            )

    def process_status(self, process_id: str) -> dict[str, Any]:
        record = self._record(process_id)
        return {
            "process_id": record.info.process_id,
            "pid": record.info.pid,
            "command": record.info.command,
            "running": record.process.poll() is None,
            "returncode": record.process.poll(),
            "duration_s": max(0.0, time.monotonic() - record.info.started_at),
        }

    def stop_process(self, process_id: str, *, grace_s: float = 2.0) -> dict[str, Any]:
        if grace_s < 0:
            raise ValueError("grace_s must not be negative")
        record = self._record(process_id)
        if record.process.poll() is None:
            try:
                os.killpg(record.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                record.process.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(record.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                record.process.wait()
        return self.process_status(process_id)

    def run(
        self,
        command: str | Sequence[str],
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> SandboxResult:
        timeout = self.limits.timeout_s if timeout_s is None else float(timeout_s)
        if timeout <= 0:
            raise ValueError("timeout_s must be positive")
        info = self.start_process(command, cwd=cwd, env=env)
        record = self._record(info.process_id)
        timed_out = False
        try:
            record.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            self.stop_process(info.process_id)
        stdout, stderr = self.process_output(info.process_id)
        returncode = record.process.returncode
        duration = max(0.0, time.monotonic() - info.started_at)
        self._release_process(info.process_id)
        # Reclaim transient wheel/download/build artifacts after a command
        # completes, while keeping the installed workspace venv untouched.
        if self._directory_size(self.pip_cache_dir) > _PIP_CACHE_MAX_BYTES:
            try:
                self.clear_package_cache()
            except OSError:
                # A cleanup failure must not turn a successfully executed
                # package install into a command failure. status() exposes size.
                pass
        return SandboxResult(
            command=info.command,
            returncode=int(returncode if returncode is not None else -1),
            stdout=stdout,
            stderr=stderr,
            duration_s=duration,
            timed_out=timed_out,
        )

    def _release_process(self, process_id: str) -> None:
        with self._lock:
            record = self._processes.pop(process_id, None)
        if record is not None:
            for file_obj in (record.stdout_file, record.stderr_file):
                try:
                    file_obj.close()
                except OSError:
                    pass
            record.temp_dir.cleanup()

    def close(self) -> None:
        with self._lock:
            process_ids = list(self._processes)
        for process_id in process_ids:
            try:
                self.stop_process(process_id)
            finally:
                self._release_process(process_id)
        self._closed = True

    def __enter__(self) -> "Sandbox":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
