from __future__ import annotations

import pytest

import arc_v2_inference_client.sandbox as sandbox_module
from arc_v2_inference_client import (
    Sandbox,
    SandboxConfigurationError,
    SandboxLimits,
    SandboxUnavailableError,
)


def test_sandbox_builds_fail_closed_network_isolated_command(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: "/usr/bin/prlimit")
    sandbox = Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap")
    command = sandbox.build_command(["python3", "--version"])

    assert command[0] == "/usr/bin/bwrap"
    assert "--unshare-all" in command
    assert "--cap-drop" in command
    assert "--bind" in command
    assert str(tmp_path.resolve()) in command
    assert "/usr/bin/prlimit" in command
    assert "--nproc=64" in command
    assert sandbox.status()["network"] == "disabled"
    sandbox.close()


def test_sandbox_rejects_workspace_escape(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: "/usr/bin/prlimit")
    sandbox = Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap")

    with pytest.raises(SandboxConfigurationError):
        sandbox.build_command("pwd", cwd="../../")

    sandbox.close()


def test_sandbox_rejects_reserved_environment_variables(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: "/usr/bin/prlimit")
    with pytest.raises(SandboxConfigurationError):
        Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap", env={"LD_PRELOAD": "/tmp/inject.so"})


def test_sandbox_fails_closed_when_bwrap_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: None)
    with pytest.raises(SandboxUnavailableError):
        Sandbox(tmp_path)


def test_sandbox_resource_limits_are_validated():
    with pytest.raises(ValueError):
        SandboxLimits(timeout_s=0)



def test_sandbox_shared_network_is_explicit_and_opt_in(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: "/usr/bin/prlimit")
    isolated = Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap")
    assert isolated.status()["network"] == "disabled"
    isolated_command = isolated.build_command(["python3", "--version"])
    assert "--share-net" not in isolated_command
    assert "/etc/resolv.conf" not in isolated_command
    isolated.close()

    shared = Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap", share_network=True)
    command = shared.build_command(["python3", "--version"])
    assert shared.status()["network"] == "shared with host"
    assert command.index("--share-net") > command.index("--unshare-all")
    # Shared networking needs the host DNS/name-service files as well.
    if sandbox_module.Path("/etc/resolv.conf").exists():
        assert "/etc/resolv.conf" in command
    shared.close()
