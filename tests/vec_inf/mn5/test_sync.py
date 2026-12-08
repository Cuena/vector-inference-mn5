"""Tests for scoped, reproducible MN5 source synchronization."""

import subprocess
from pathlib import Path

import pytest

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.remote import CommandError, CommandResult
from vec_inf.mn5.sync import (
    DEPLOYMENT_PATHS,
    RepositorySync,
    environment_fingerprint,
    source_fingerprint,
)


class FakeRemote:
    """Capture remote operations made during synchronization."""

    def __init__(self) -> None:
        self.scripts: list[tuple[str, str, list[str]]] = []
        self.internet_commands: list[list[str]] = []
        self.remote_environment_fingerprint: str | None = None

    def script(self, target, script, args=None, timeout=None):
        """Record a fixed remote script."""
        self.scripts.append((target, script, args or []))
        if "test -x" in script:
            value = self.remote_environment_fingerprint
            return CommandResult(
                ("ssh", target),
                0 if value else 1,
                f"{value}\n" if value else "",
                "",
            )
        return CommandResult(("ssh", target), 0, "", "")

    def internet(self, command, timeout=None):
        """Record an internet-login command."""
        self.internet_commands.append(command)
        return CommandResult(tuple(command), 0, "", "")


def test_sync_is_marker_scoped_and_uses_frozen_environment(
    tmp_path: Path, monkeypatch
) -> None:
    """Deployment protects unknown directories and installs the exact lockfile."""
    config = MN5Config(remote_user="alice")
    remote = FakeRemote()
    root = Path(__file__).resolve().parents[3]
    repository = RepositorySync(config, remote=remote, repo_root=root)  # type: ignore[arg-type]
    local_calls: list[list[str]] = []
    progress: list[str] = []

    def fake_run_local(args, **kwargs):
        local_calls.append(args)
        return CommandResult(tuple(args), 0, "", "")

    monkeypatch.setattr("vec_inf.mn5.sync.run_local", fake_run_local)
    result = repository.sync(progress.append)

    prepare = remote.scripts[0][1]
    assert ".vec-inf-mn5-checkout" in prepare
    assert "Refusing to manage non-empty directory" in prepare
    assert "--delete-delay" in local_calls[0]
    assert "--exclude=mn5.local.yaml" in local_calls[0]
    assert "--exclude=/*" in local_calls[0]
    for path in DEPLOYMENT_PATHS:
        pattern = (
            f"--include=/{path}***" if path.endswith("/") else f"--include=/{path}"
        )
        assert pattern in local_calls[0]
    assert remote.internet_commands == [
        ["uv", "sync", "--frozen", "--no-dev", "--project", config.checkout]
    ]
    assert result.checkout == config.checkout
    assert len(result.fingerprint) == 64
    assert len(progress) == 4
    assert "uv sync --frozen --no-dev" in progress[2]
    assert result.environment_updated


def test_sync_skips_internet_host_when_dependencies_are_current(monkeypatch) -> None:
    """Code-only synchronization does not require VPN access to alogin4."""
    config = MN5Config(remote_user="alice")
    remote = FakeRemote()
    root = Path(__file__).resolve().parents[3]
    remote.remote_environment_fingerprint = environment_fingerprint(root)
    repository = RepositorySync(config, remote=remote, repo_root=root)  # type: ignore[arg-type]
    progress: list[str] = []

    monkeypatch.setattr(
        "vec_inf.mn5.sync.run_local",
        lambda args, **kwargs: CommandResult(tuple(args), 0, "", ""),
    )
    result = repository.sync(progress.append)

    assert not remote.internet_commands
    assert not result.environment_updated
    assert "skipping alogin4.bsc.es" in progress[2]


def test_sync_rejects_source_changes_during_upload(monkeypatch) -> None:
    """A changing checkout is never recorded as the version deployed to MN5."""
    config = MN5Config(remote_user="alice")
    remote = FakeRemote()
    root = Path(__file__).resolve().parents[3]
    repository = RepositorySync(config, remote=remote, repo_root=root)  # type: ignore[arg-type]
    fingerprints = iter(["before", "after"])

    monkeypatch.setattr(repository, "local_fingerprint", lambda: next(fingerprints))
    monkeypatch.setattr(
        "vec_inf.mn5.sync.run_local",
        lambda args, **kwargs: CommandResult(tuple(args), 0, "", ""),
    )

    with pytest.raises(CommandError, match="Local source changed"):
        repository.sync()

    assert not remote.internet_commands


def test_research_records_do_not_change_deployment_fingerprint(tmp_path: Path) -> None:
    """Research records may change independently; source edits invalidate sync."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for directory in ("vec_inf", "docs", "benchmarks", "patches"):
        (tmp_path / directory).mkdir()
    source = tmp_path / "vec_inf/launcher.py"
    source.write_text("original")
    original = source_fingerprint(tmp_path)
    (tmp_path / "docs/notes.md").write_text("new finding")
    (tmp_path / "benchmarks/result.json").write_text('{"job_id": 123}')
    (tmp_path / "AGENTS.md").write_text("experiment instructions")
    assert source_fingerprint(tmp_path) == original
    source.write_text("fixed")
    changed = source_fingerprint(tmp_path)
    assert changed != original
    source.unlink()
    assert source_fingerprint(tmp_path) != changed
    patch = tmp_path / "patches/fix.py"
    patch.write_text("patch")
    assert source_fingerprint(tmp_path) != original
