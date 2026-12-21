from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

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



def test_sandbox_pip_installs_into_persistent_workspace_venv(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: "/usr/bin/prlimit")
    if not Path("/usr/bin/python3").is_file() and not Path("/usr/bin/python").is_file():
        pytest.skip("system Python interpreter is unavailable in this test environment")
    sandbox = Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap")

    command = sandbox.build_command("python3 -m pip install requests")
    pairs = {
        command[index + 1]: command[index + 2]
        for index, value in enumerate(command[:-2])
        if value == "--setenv"
    }

    assert pairs["HOME"] == "/workspace/.arc-sandbox/home"
    assert pairs["VIRTUAL_ENV"] == "/workspace/.arc-sandbox/venv"
    assert pairs["PIP_CACHE_DIR"] == "/workspace/.arc-sandbox/pip-cache"
    assert pairs["TMPDIR"] == "/workspace/.arc-sandbox/tmp"
    assert pairs["PATH"].startswith("/workspace/.arc-sandbox/venv/bin:")
    assert (tmp_path / ".arc-sandbox" / "venv" / "pyvenv.cfg").is_file()
    assert (tmp_path / ".arc-sandbox" / "venv" / "bin" / "pip").is_file()
    assert (tmp_path / ".arc-sandbox" / "venv" / "bin" / "python").is_file()
    pip_launcher = (tmp_path / ".arc-sandbox" / "venv" / "bin" / "pip").read_text(encoding="utf-8")
    assert pip_launcher.splitlines()[0] == "#!/workspace/.arc-sandbox/venv/bin/python"
    venv_config = (tmp_path / ".arc-sandbox" / "venv" / "pyvenv.cfg").read_text(encoding="utf-8")
    assert "home = /usr/bin" in venv_config
    assert (tmp_path / ".arc-sandbox" / "pip-cache").is_dir()
    sandbox.close()


def test_sandbox_package_environment_is_reused_by_new_sandbox_instance(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: "/usr/bin/prlimit")
    first = Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap")
    site_packages = next((first.venv_dir / "lib").glob("python*/site-packages"))
    package_marker = site_packages / "example.pth"
    package_marker.parent.mkdir(parents=True, exist_ok=True)
    package_marker.write_text("persistent", encoding="utf-8")
    first.close()

    second = Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap")
    second_site_packages = next((second.venv_dir / "lib").glob("python*/site-packages"))
    assert (second_site_packages / "example.pth").read_text(encoding="utf-8") == "persistent"
    assert second.status()["package_environment"]["persistent"] is True
    second.close()


def test_sandbox_cache_cleanup_preserves_installed_packages(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: "/usr/bin/prlimit")
    sandbox = Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap")
    site_packages = next((sandbox.venv_dir / "lib").glob("python*/site-packages"))
    package_marker = site_packages / "example.pth"
    package_marker.parent.mkdir(parents=True, exist_ok=True)
    package_marker.write_text("installed package", encoding="utf-8")
    cache_marker = sandbox.pip_cache_dir / "cache-entry"
    cache_marker.write_text("download cache", encoding="utf-8")

    result = sandbox.clear_package_cache()

    assert result["cache_cleared"] is True
    assert result["installed_packages_preserved"] is True
    assert package_marker.read_text(encoding="utf-8") == "installed package"
    assert not cache_marker.exists()
    sandbox.close()


def test_sandbox_rejects_symlinked_package_state_outside_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: "/usr/bin/prlimit")
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (tmp_path / ".arc-sandbox").symlink_to(outside, target_is_directory=True)
    with pytest.raises(SandboxConfigurationError):
        Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap")



def test_sandbox_reset_clears_installed_packages_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: "/usr/bin/prlimit")
    if not Path("/usr/bin/python3").is_file() and not Path("/usr/bin/python").is_file():
        pytest.skip("system Python interpreter is unavailable in this test environment")
    sandbox = Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap")
    site_packages = next((sandbox.venv_dir / "lib").glob("python*/site-packages"))
    marker = site_packages / "user-package.pth"
    marker.write_text("installed", encoding="utf-8")
    (sandbox.pip_cache_dir / "cache-entry").write_text("cached", encoding="utf-8")

    result = sandbox.clear_package_environment()

    assert result["environment_reset"] is True
    assert result["installed_packages_removed"] is True
    assert result["pip_cache_cleared"] is True
    new_site_packages = next((sandbox.venv_dir / "lib").glob("python*/site-packages"))
    assert not (new_site_packages / "user-package.pth").exists()
    assert sandbox._directory_size(sandbox.pip_cache_dir) == 0
    assert (sandbox.venv_dir / "bin" / "pip").is_file()
    sandbox.close()


def test_sandbox_refuses_package_reset_while_process_is_running(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: "/usr/bin/prlimit")
    if not Path("/usr/bin/python3").is_file() and not Path("/usr/bin/python").is_file():
        pytest.skip("system Python interpreter is unavailable in this test environment")
    sandbox = Sandbox(tmp_path, bwrap_path="/usr/bin/bwrap")
    # Simulate a managed server without requiring bubblewrap to be installed in CI.
    sandbox._processes["fake-running-process"] = SimpleNamespace(
        process=SimpleNamespace(poll=lambda: None)
    )
    try:
        with pytest.raises(sandbox_module.SandboxError, match="process is running"):
            sandbox.clear_package_environment()
    finally:
        sandbox._processes.clear()
        sandbox.close()
