"""Remote Slurm job lifecycle for MN5 inference servers."""

from __future__ import annotations

import os
import shlex
import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event

from vec_inf.client._client_vars import SLURM_FAILED_STATES
from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.remote import CommandError, RemoteRunner, extract_json_object
from vec_inf.mn5.state import JOB_ID_PATTERN, JobRecord, StateStore
from vec_inf.mn5.sync import RepositorySync


ACTIVE_STATES = {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED"}


class WaitCancelledError(Exception):
    """The local readiness wait was stopped without affecting the Slurm job."""


@dataclass(frozen=True)
class JobStatus:
    """Normalized remote and server status for one job."""

    job_id: str
    model_name: str
    slurm_state: str
    server_state: str
    base_url: str | None = None
    reason: str | None = None
    local_port: int | None = None
    tunnel_pid: int | None = None


class JobManager:
    """Submit models and resolve the inference readiness needed by tunnels."""

    def __init__(
        self,
        config: MN5Config,
        remote: RemoteRunner | None = None,
        state: StateStore | None = None,
        repository: RepositorySync | None = None,
    ) -> None:
        self.config = config
        self.remote = remote or RemoteRunner(config)
        self.state = state or StateStore()
        self.repository = repository or RepositorySync(config, self.remote)

    def _core_script(self, command: list[str], api_key: str | None = None) -> str:
        quoted = " ".join(shlex.quote(part) for part in command)
        key_line = f"export VEC_INF_API_KEY={shlex.quote(api_key)}\n" if api_key else ""
        return f"""set -euo pipefail
export VEC_INF_CONFIG_DIR={shlex.quote(self.config.remote_config_dir)}
export VEC_INF_PROJECT_ROOT={shlex.quote(self.config.checkout)}
{key_line}exec {quoted}
"""

    def launch(
        self,
        model_name: str,
        *,
        require_sync: bool = True,
        config_path: str | None = None,
    ) -> JobRecord:
        """Submit a model and persist its local job index."""
        if require_sync and not self.repository.synchronized():
            raise CommandError(
                "Local source differs from the MN5 checkout. Run `vec-inf-mn5 sync` "
                "and retry."
            )
        command = [
            f"{self.config.remote_cli_venv}/bin/python",
            "-m",
            "vec_inf.cli._cli",
            "launch",
            model_name,
            "--json-mode",
            "--account",
            self.config.account,
            "--work-dir",
            self.config.work_dir,
        ]
        api_key = os.getenv("VEC_INF_API_KEY")
        if config_path:
            command.extend(["--config", config_path])
        fingerprint = self.repository.local_fingerprint()
        result = self.remote.script(
            self.config.launch_target,
            self._core_script(command, api_key=api_key),
            timeout=120,
        ).require_success("Model submission failed")
        payload = extract_json_object(result.stdout)
        job_id = str(payload.get("slurm_job_id", ""))
        if not JOB_ID_PATTERN.fullmatch(job_id):
            raise CommandError(
                "Submission succeeded but returned no valid Slurm job ID"
            )
        log_dir_value = payload.get("log_dir")
        log_dir = str(log_dir_value) if log_dir_value else None
        json_file = payload.get("json_file")
        remote_json_path = str(json_file) if json_file else None
        if not remote_json_path and log_dir:
            remote_json_path = (
                f"{log_dir}/{model_name}.{job_id}/{model_name}.{job_id}.json"
            )
        try:
            record = JobRecord(
                job_id=job_id,
                model_name=model_name,
                remote_host=self.config.launch_target,
                remote_log_dir=log_dir,
                remote_json_path=remote_json_path,
                source_fingerprint=fingerprint,
            )
            self.state.save(record)
        except (OSError, ValueError) as exc:
            raise CommandError(
                f"Slurm accepted job {job_id}, but saving its local record failed: {exc}"
            ) from exc
        return record

    def slurm_state(self, job_id: str) -> tuple[str, str | None]:
        """Resolve state through squeue first and sacct second."""
        if not JOB_ID_PATTERN.fullmatch(job_id):
            raise ValueError(f"Invalid Slurm job ID: {job_id}")
        queue = self.remote.launch(
            ["squeue", "-h", "-j", job_id, "-o", "%T|%R"], timeout=20
        )
        if queue.returncode == 0 and queue.stdout.strip():
            state, _, reason = queue.stdout.strip().splitlines()[0].partition("|")
            return state.strip().upper(), reason.strip() or None
        accounting = self.remote.launch(
            ["sacct", "-n", "-P", "-j", job_id, "--format=State,Reason"],
            timeout=20,
        )
        if accounting.returncode == 0:
            for line in accounting.stdout.splitlines():
                if not line.strip():
                    continue
                state, _, reason = line.partition("|")
                normalized = state.strip().split()[0].split("+")[0].upper()
                if normalized:
                    return normalized, reason.strip().strip("|") or None
        return "UNKNOWN", None

    def active_job_ids(self, job_ids: list[str]) -> set[str]:
        """Return locally tracked job IDs that are still active in Slurm."""
        if not job_ids:
            return set()
        for job_id in job_ids:
            if not JOB_ID_PATTERN.fullmatch(job_id):
                raise ValueError(f"Invalid Slurm job ID: {job_id}")
        result = self.remote.launch(
            [
                "squeue",
                "-h",
                "-u",
                self.config.remote_user,
                "-o",
                "%i|%T",
            ],
            timeout=20,
        ).require_success("Could not refresh active Slurm jobs")
        active: set[str] = set()
        tracked = set(job_ids)
        for line in result.stdout.splitlines():
            reported_id, separator, state = line.strip().partition("|")
            normalized_state = state.strip().upper()
            if (
                separator
                and reported_id in tracked
                and normalized_state in ACTIVE_STATES
            ):
                active.add(reported_id)
        return active

    def _core_status(self, job_id: str) -> dict[str, object] | None:
        result = self.remote.script(
            self.config.launch_target,
            self._core_script(
                [
                    f"{self.config.remote_cli_venv}/bin/python",
                    "-m",
                    "vec_inf.cli._cli",
                    "status",
                    job_id,
                    "--json-mode",
                ]
            ),
            timeout=45,
        )
        if result.returncode != 0:
            return None
        try:
            return extract_json_object(result.stdout)
        except ValueError:
            return None

    def _resolved_slurm_state(
        self, job_id: str, payload: dict[str, object] | None
    ) -> tuple[str, str | None]:
        """Use the batched core result, with direct Slurm as a fallback."""
        reported = payload.get("slurm_state") if payload else None
        if reported:
            return str(reported).strip().split()[0].upper(), None
        return self.slurm_state(job_id)

    def status(self, job_id: str) -> JobStatus:
        """Return a normalized view of Slurm, server, and local tunnel state."""
        record = self.state.load_optional(job_id)
        payload = self._core_status(job_id)
        slurm_state, slurm_reason = self._resolved_slurm_state(job_id, payload)
        model_name = record.model_name if record else "<unknown>"
        base_url = record.base_url if record else None
        reported_server = None
        reason = slurm_reason
        if payload:
            model_name = str(payload.get("model_name") or model_name)
            candidate = payload.get("base_url")
            if candidate and str(candidate).startswith(("http://", "https://")):
                base_url = str(candidate)
            reported_server = payload.get("model_status")
            reason_value = payload.get("failed_reason") or payload.get("pending_reason")
            if reason_value:
                reason = str(reason_value)

        if record is None and payload:
            log_dir_value = payload.get("log_dir")
            remote_log_dir = str(log_dir_value) if log_dir_value else None
            json_file = payload.get("json_file")
            remote_json_path = str(json_file) if json_file else None
            if not remote_json_path and remote_log_dir:
                # Older status replies report StdOut's parent directly.
                remote_json_path = f"{remote_log_dir}/{model_name}.{job_id}.json"
            record = JobRecord(
                job_id=job_id,
                model_name=model_name,
                remote_host=self.config.launch_target,
                remote_log_dir=remote_log_dir,
                remote_json_path=remote_json_path,
                base_url=base_url,
            )
            self.state.save(record)

        if slurm_state in SLURM_FAILED_STATES:
            server_state = "FAILED"
        elif slurm_state == "COMPLETED":
            server_state = "STOPPED"
        elif reported_server:
            server_state = str(reported_server)
        elif slurm_state == "RUNNING":
            server_state = "STARTING"
        elif slurm_state == "PENDING":
            server_state = "PENDING"
        else:
            server_state = "UNKNOWN"

        if record and base_url != record.base_url:
            record = self.state.update(job_id, base_url=base_url)
        return JobStatus(
            job_id=job_id,
            model_name=model_name,
            slurm_state=slurm_state,
            server_state=server_state,
            base_url=base_url,
            reason=reason,
            local_port=record.local_port if record else None,
            tunnel_pid=record.tunnel_pid if record else None,
        )

    def wait(
        self,
        job_id: str,
        *,
        progress: Callable[[JobStatus], None] | None = None,
        cancel_event: Event | None = None,
    ) -> JobStatus:
        """Wait through queue and startup phases using separate timeouts."""
        queue_started = time.monotonic()
        server_started: float | None = None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise WaitCancelledError
            status = self.status(job_id)
            if progress is not None:
                progress(status)
            if status.server_state == "READY":
                return status
            if status.server_state == "FAILED":
                raise CommandError(
                    f"Server startup for job {job_id} was reported as failed while "
                    f"Slurm is {status.slurm_state}: "
                    f"{status.reason or 'no failure detail was reported'}"
                )
            if status.server_state == "STOPPED":
                raise CommandError(
                    f"Job {job_id} ended before the server became ready: "
                    f"{status.reason or status.slurm_state}"
                )
            now = time.monotonic()
            if status.slurm_state == "PENDING":
                if (
                    self.config.job_start_timeout
                    and now - queue_started >= self.config.job_start_timeout
                ):
                    raise CommandError(
                        f"Job {job_id} is still pending after "
                        f"{self.config.job_start_timeout}s; it remains submitted."
                    )
            else:
                server_started = server_started or now
                if (
                    self.config.server_ready_timeout
                    and now - server_started >= self.config.server_ready_timeout
                ):
                    raise CommandError(
                        f"Server for job {job_id} is not ready after "
                        f"{self.config.server_ready_timeout}s; the job remains submitted."
                    )
            if cancel_event is None:
                time.sleep(self.config.poll_interval)
            elif cancel_event.wait(self.config.poll_interval):
                raise WaitCancelledError
