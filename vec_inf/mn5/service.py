"""Shared application service used by the MN5 CLI."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Any, Callable

import yaml  # type: ignore[import-untyped]

from vec_inf.benchmark.spec import BenchmarkSuite
from vec_inf.client._resolution import resolve_launch_config
from vec_inf.client.config import ModelConfig
from vec_inf.mn5.benchmark import BenchmarkManager
from vec_inf.mn5.config import (
    ENVIRONMENT_CONFIG_PATH,
    EXPERIMENTAL_MODEL_CONFIG_PATH,
    MODEL_CONFIG_PATH,
    MN5Config,
)
from vec_inf.mn5.doctor import Check, Doctor
from vec_inf.mn5.jobs import JobManager, JobStatus
from vec_inf.mn5.remote import CommandError, RemoteRunner
from vec_inf.mn5.state import JobRecord, StateStore
from vec_inf.mn5.sync import RepositorySync, SyncResult
from vec_inf.mn5.tunnel import TunnelAttachment, TunnelManager, TunnelStatus


def resolve_model_profile(model: dict[str, Any], config: MN5Config) -> dict[str, Any]:
    """Resolve a catalog entry with the serving policies and remote user paths."""
    environment = (
        yaml.safe_load(ENVIRONMENT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    )
    values = {
        **{
            key: value
            for key, value in environment.get("default_args", {}).items()
            if value != ""
        },
        **model,
        "account": config.account,
        "work_dir": config.work_dir,
    }
    resolved = resolve_launch_config(
        ModelConfig.model_validate(
            values,
            context={
                "project_root": config.checkout,
                "environ": {
                    "HOME": f"/home/bsc/{config.remote_user}",
                    "USER": config.remote_user,
                },
            },
        )
    )
    # Paths in this preview refer to the remote checkout, not this laptop.
    resolved["src_dir"] = f"{config.checkout}/vec_inf"
    return resolved


class SessionRefreshError(CommandError):
    """A scheduler lookup failed after local tunnels were inspected."""

    def __init__(
        self, detail: str, jobs: list[JobRecord], tunnels: list[TunnelStatus]
    ) -> None:
        super().__init__(detail)
        self.jobs = jobs
        self.tunnels = tunnels


class MN5Service:
    """Facade over configuration, deployment, jobs, and tunnels."""

    def __init__(
        self,
        config: MN5Config,
        *,
        state_root: Path | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.config = config
        self.remote = RemoteRunner(config)
        self.state = StateStore(state_root)
        self.repository = RepositorySync(config, self.remote, repo_root)
        self.jobs = JobManager(config, self.remote, self.state, self.repository)
        self.benchmarks = BenchmarkManager(
            config, self.remote, self.state, self.repository, self.jobs
        )
        self.tunnels = TunnelManager(config, self.jobs, self.remote, self.state)
        self.doctor = Doctor(config, self.remote, self.repository)

    def models(self) -> list[dict[str, Any]]:
        """Return raw MN5 model definitions with model names included."""
        payload = yaml.safe_load(MODEL_CONFIG_PATH.read_text(encoding="utf-8")) or {}
        return [
            {"model_name": name, **values}
            for name, values in payload.get("models", {}).items()
        ]

    def model(self, model_name: str) -> dict[str, Any]:
        """Return one MN5 model definition or reject an unknown name."""
        try:
            return next(
                item for item in self.models() if item["model_name"] == model_name
            )
        except StopIteration as exc:
            raise ValueError(
                f"Unknown verified MN5 model: {model_name}. Check `models --experimental`."
            ) from exc

    def experimental_models(self) -> list[dict[str, Any]]:
        """List candidates without exposing them in the normal serving menu."""
        payload = yaml.safe_load(EXPERIMENTAL_MODEL_CONFIG_PATH.read_text()) or {}
        return [
            {"model_name": name, **values}
            for name, values in payload.get("models", {}).items()
        ]

    def experimental_model(self, model_name: str) -> dict[str, Any]:
        """Require an explicitly selected candidate from the experimental catalog."""
        for model in self.experimental_models():
            if model["model_name"] == model_name:
                return model
        raise ValueError(f"Unknown experimental MN5 model: {model_name}")

    def resolved_model(self, model_name: str) -> dict[str, Any]:
        """Return the effective profile submitted after site defaults."""
        return resolve_model_profile(self.model(model_name), self.config)

    def sync(self, progress: Callable[[str], None] | None = None) -> SyncResult:
        """Synchronize source and the locked remote environment."""
        return self.repository.sync(progress=progress)

    def diagnose(
        self, model_name: str | None = None, *, experimental: bool = False
    ) -> list[Check]:
        """Run local and remote checks."""
        if model_name:
            if experimental:
                self.experimental_model(model_name)
            else:
                self.model(model_name)
        return self.doctor.run(model_name)

    def launch(
        self,
        model_name: str,
        progress: Callable[[str], None] | None = None,
        *,
        experimental: bool = False,
    ) -> JobRecord:
        """Synchronize changed source when needed, then submit a model."""
        if experimental:
            self.experimental_model(model_name)
        else:
            self.model(model_name)
        if not self.repository.synchronized():
            self.sync(progress=progress)
        if experimental:
            return self.jobs.launch(
                model_name,
                require_sync=False,
                config_path=f"{self.config.remote_config_dir}/experimental-models.yaml",
            )
        return self.jobs.launch(model_name, require_sync=False)

    def benchmark(
        self,
        model_name: str,
        suite: BenchmarkSuite,
        overrides: dict[str, Any],
        *,
        dry_run: bool = False,
        experimental: bool = False,
        progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Reuse the deployment workflow for a single bounded benchmark trial."""
        if experimental:
            self.experimental_model(model_name)
        else:
            self.model(model_name)
        if not self.repository.synchronized():
            self.sync(progress=progress)
        if experimental:
            return self.benchmarks.run(
                model_name, suite, overrides, dry_run=dry_run, experimental=True
            )
        return self.benchmarks.run(model_name, suite, overrides, dry_run=dry_run)

    def wait(
        self,
        job_id: str,
        *,
        progress: Callable[[JobStatus], None] | None = None,
        cancel_event: Event | None = None,
    ) -> JobStatus:
        """Wait for a submitted server to become ready."""
        return self.jobs.wait(
            job_id,
            progress=progress,
            cancel_event=cancel_event,
        )

    def attach(
        self, job_id: str, *, port: int | None = None, background: bool = False
    ) -> TunnelAttachment:
        """Attach a managed local tunnel to a ready job."""
        return self.tunnels.attach(job_id, port=port, background=background)

    def close_tunnel(self, job_id: str | None = None) -> list[str]:
        """Close one or all managed tunnels without changing remote jobs."""
        if job_id is None:
            return self.tunnels.close_all()
        return [job_id] if self.tunnels.close(job_id) else []

    def list_jobs(self) -> list[JobRecord]:
        """Return locally tracked inference launches, newest first."""
        return self.state.list()

    def list_sessions(
        self, limit: int | None = 8
    ) -> tuple[list[JobRecord], list[TunnelStatus]]:
        """Return active tracked jobs and every locally managed tunnel."""
        records = self.state.list()
        local_tunnels = self.tunnels.statuses()
        try:
            active_ids = self.jobs.active_job_ids([record.job_id for record in records])
        except CommandError as exc:
            local_ids = {tunnel.job_id for tunnel in local_tunnels}
            raise SessionRefreshError(
                str(exc),
                [record for record in records if record.job_id in local_ids],
                local_tunnels,
            ) from exc
        tunnels = [
            replace(tunnel, job_active=tunnel.job_id in active_ids)
            for tunnel in local_tunnels
        ]
        tunnel_ids = {tunnel.job_id for tunnel in tunnels}
        visible_ids = active_ids | tunnel_ids
        sessions = [record for record in records if record.job_id in visible_ids]
        return sessions[:limit], tunnels

    def list_tunnels(self) -> list[TunnelStatus]:
        """Return managed tunnel process and endpoint health without contacting MN5."""
        return self.tunnels.statuses()
