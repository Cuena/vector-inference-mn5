"""Shared application service used by the MN5 CLI."""

from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import Any, Callable

import yaml  # type: ignore[import-untyped]

from vec_inf.mn5.config import MODEL_CONFIG_PATH, MN5Config
from vec_inf.mn5.doctor import Check, Doctor
from vec_inf.mn5.jobs import JobManager, JobStatus
from vec_inf.mn5.remote import RemoteRunner
from vec_inf.mn5.state import JobRecord, StateStore
from vec_inf.mn5.sync import RepositorySync, SyncResult
from vec_inf.mn5.tunnel import TunnelAttachment, TunnelManager, TunnelStatus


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
            raise ValueError(f"Unknown MN5 model: {model_name}") from exc

    def sync(self, progress: Callable[[str], None] | None = None) -> SyncResult:
        """Synchronize source and the locked remote environment."""
        return self.repository.sync(progress=progress)

    def diagnose(self, model_name: str | None = None) -> list[Check]:
        """Run local and remote checks."""
        if model_name:
            self.model(model_name)
        return self.doctor.run(model_name)

    def launch(
        self,
        model_name: str,
        progress: Callable[[str], None] | None = None,
    ) -> JobRecord:
        """Synchronize changed source when needed, then submit a model."""
        self.model(model_name)
        if not self.repository.synchronized():
            self.sync(progress=progress)
        return self.jobs.launch(model_name, require_sync=False)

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

    def list_tunnels(self) -> list[TunnelStatus]:
        """Return managed tunnel process and endpoint health without contacting MN5."""
        return self.tunnels.statuses()
