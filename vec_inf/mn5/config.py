"""Typed configuration for the local-to-MN5 workflow."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, field_validator


CONFIG_FILE_NAME = "mn5.local.yaml"
CONFIG_EXAMPLE_NAME = "mn5.local.example.yaml"
SITE_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "marenostrum5" / "site.yaml"
)
MODEL_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "marenostrum5" / "models.yaml"
)
EXPERIMENTAL_MODEL_CONFIG_PATH = MODEL_CONFIG_PATH.with_name("experimental-models.yaml")
ENVIRONMENT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "marenostrum5" / "environment.yaml"
)


class MN5Config(BaseModel):
    """Resolved local orchestration settings for MareNostrum 5."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    remote_user: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    account: str = "bsc70"
    remote_launch_host: str = "alogin1.bsc.es"
    remote_transfer_host: str = "transfer1.bsc.es"
    remote_internet_host: str = "alogin4.bsc.es"
    remote_checkout: str | None = None
    remote_work_dir: str | None = None
    local_port: int = Field(default=5678, ge=1, le=65535)
    default_model: str | None = None
    job_start_timeout: int = Field(default=900, ge=0)
    server_ready_timeout: int = Field(default=2000, ge=0)
    poll_interval: int = Field(default=30, ge=1)

    @field_validator(
        "remote_launch_host", "remote_transfer_host", "remote_internet_host"
    )
    @classmethod
    def _validate_host(cls, value: str) -> str:
        if not value.endswith(".bsc.es"):
            raise ValueError("MN5 hosts must use the bsc.es domain")
        return value

    @field_validator("remote_checkout", "remote_work_dir")
    @classmethod
    def _validate_remote_path(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith("/"):
            raise ValueError("remote paths must be absolute")
        return value

    @property
    def checkout(self) -> str:
        """Return the explicit or derived remote checkout path."""
        return self.remote_checkout or (
            f"/home/bsc/{self.remote_user}/repos/vector-inference-mn5"
        )

    @property
    def work_dir(self) -> str:
        """Return the explicit or derived remote Slurm work directory."""
        return self.remote_work_dir or (
            f"/gpfs/scratch/{self.account}/users/{self.remote_user}/vec-inf-work"
        )

    @property
    def remote_cli_venv(self) -> str:
        """Return the remote login-node environment used by the internal CLI."""
        return f"{self.checkout}/.venv"

    @property
    def remote_config_dir(self) -> str:
        """Return the remote MN5 cluster-profile directory."""
        return f"{self.checkout}/vec_inf/config/marenostrum5"

    @property
    def launch_target(self) -> str:
        """Return the SSH target used for Slurm operations and tunnels."""
        return f"{self.remote_user}@{self.remote_launch_host}"

    @property
    def transfer_target(self) -> str:
        """Return the SSH target used for rsync."""
        return f"{self.remote_user}@{self.remote_transfer_host}"

    @property
    def internet_target(self) -> str:
        """Return the SSH target used for dependency installation."""
        return f"{self.remote_user}@{self.remote_internet_host}"


def find_repo_root(start: Path | None = None) -> Path:
    """Find the source checkout containing ``pyproject.toml`` and ``vec_inf``."""
    candidate = (start or Path.cwd()).resolve()
    for directory in (candidate, *candidate.parents):
        if (directory / "pyproject.toml").is_file() and (
            directory / "vec_inf"
        ).is_dir():
            return directory
    raise FileNotFoundError(
        "Could not find the vector-inference-mn5 checkout. Run the command inside "
        "the repository or pass --config explicitly."
    )


def find_config_path(explicit: Path | None = None, start: Path | None = None) -> Path:
    """Resolve the local user configuration path."""
    if explicit is not None:
        return explicit.expanduser().resolve()
    return find_repo_root(start) / CONFIG_FILE_NAME


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"MN5 configuration not found: {path}. Run `vec-inf-mn5 setup`."
        ) from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return payload


def load_site_defaults(path: Path = SITE_CONFIG_PATH) -> dict[str, Any]:
    """Load tracked MN5 site defaults."""
    return _read_yaml(path)


def load_config(path: Path | None = None, start: Path | None = None) -> MN5Config:
    """Load site defaults followed by the local user configuration."""
    config_path = find_config_path(path, start)
    values = {**load_site_defaults(), **_read_yaml(config_path)}
    return MN5Config.model_validate(values)


def write_config(config: MN5Config, path: Path) -> None:
    """Atomically write user-owned values with owner-only permissions."""
    payload: dict[str, Any] = {
        "remote_user": config.remote_user,
        "account": config.account,
        "local_port": config.local_port,
    }
    if config.remote_checkout is not None:
        payload["remote_checkout"] = config.remote_checkout
    if config.remote_work_dir is not None:
        payload["remote_work_dir"] = config.remote_work_dir
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    path.chmod(0o600)
