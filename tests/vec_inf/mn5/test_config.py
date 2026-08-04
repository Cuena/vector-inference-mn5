"""Tests for typed MN5 configuration."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from vec_inf.mn5.config import MN5Config, load_config, write_config


def test_derived_paths_are_unambiguous() -> None:
    """User identity determines all unspecified remote paths."""
    config = MN5Config(remote_user="bsc123")

    assert config.checkout == "/home/bsc/bsc123/repos/vector-inference-mn5"
    assert config.remote_cli_venv == f"{config.checkout}/.venv"
    assert config.remote_config_dir.endswith("/vec_inf/config/marenostrum5")
    assert config.work_dir == "/gpfs/scratch/bsc70/users/bsc123/vec-inf-work"

    alternate = MN5Config(remote_user="bsc123", account="bsc99")
    assert alternate.work_dir == "/gpfs/scratch/bsc99/users/bsc123/vec-inf-work"


def test_invalid_values_are_rejected() -> None:
    """Unsafe usernames, hosts, paths, and ports are rejected."""
    with pytest.raises(ValidationError):
        MN5Config(remote_user="bad user")
    with pytest.raises(ValidationError):
        MN5Config(remote_user="alice", local_port=70000)
    with pytest.raises(ValidationError):
        MN5Config(remote_user="alice", remote_checkout="relative/path")


def test_write_and_load_round_trip_with_secure_permissions(tmp_path: Path) -> None:
    """Local configuration round-trips with owner-only permissions."""
    path = tmp_path / "mn5.local.yaml"
    original = MN5Config(
        remote_user="alice",
        account="bsc70",
        local_port=6789,
        remote_checkout="/home/bsc/alice/repos/custom",
        remote_work_dir="/gpfs/scratch/bsc70/users/alice/custom-work",
    )

    write_config(original, path)
    loaded = load_config(path)

    assert loaded == original
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(payload) == {
        "remote_user",
        "account",
        "local_port",
        "remote_checkout",
        "remote_work_dir",
    }


def test_unknown_legacy_keys_are_rejected(tmp_path: Path) -> None:
    """Old environment-file field names are not silently accepted."""
    path = tmp_path / "mn5.local.yaml"
    path.write_text(
        "remote_user: alice\nVEC_INF_CONFIG_DIR_REMOTE: /old/path\n",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_config(path)
