"""Local control of remote benchmark allocations, without inference tunnels."""

from __future__ import annotations

import json
import os
import shlex
import time
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import uuid4

from vec_inf.benchmark.spec import BenchmarkSuite, validate_overrides
from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.jobs import ACTIVE_STATES, JobManager
from vec_inf.mn5.remote import CommandError, RemoteRunner, extract_json_object
from vec_inf.mn5.state import JobRecord, StateStore
from vec_inf.mn5.sync import RepositorySync


class BenchmarkManager:
    """Expose reproducible, noninteractive benchmark operations to users/agents."""

    def __init__(
        self,
        config: MN5Config,
        remote: RemoteRunner,
        state: StateStore,
        repository: RepositorySync,
        jobs: JobManager,
    ) -> None:
        self.config = config
        self.remote = remote
        self.repository = repository
        self.jobs = jobs
        # Benchmarks have their own history, so serving UI/tunnels stay unaffected.
        self.state = StateStore(state.root / "benchmarks")

    def run(
        self,
        model_name: str,
        suite: BenchmarkSuite,
        overrides: dict[str, Any],
        *,
        dry_run: bool = False,
        experimental: bool = False,
    ) -> dict[str, Any]:
        """Submit exactly one candidate, preserving the catalog and trial inputs."""
        run_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]
        )
        payload: dict[str, Any] = {
            "model_name": model_name,
            "suite": suite.model_dump(),
            "overrides": validate_overrides(overrides),
            "dry_run": dry_run,
            "run_id": run_id,
            "account": self.config.account,
            "work_dir": self.config.work_dir,
            "source_fingerprint": self.repository.local_fingerprint(),
            "experimental": experimental,
        }
        key = os.getenv("VEC_INF_API_KEY")
        key_line = f"export VEC_INF_API_KEY={shlex.quote(key)}\n" if key else ""
        command = [
            f"{self.config.remote_cli_venv}/bin/python",
            "-m",
            "vec_inf.benchmark.submit",
        ]
        script = (
            "set -euo pipefail\n"
            f"export VEC_INF_CONFIG_DIR={shlex.quote(self.config.remote_config_dir)}\n"
            f"export VEC_INF_PROJECT_ROOT={shlex.quote(self.config.checkout)}\n"
            + key_line
            + "exec "
            + shlex.join(command)
            + " <<'VEC_INF_BENCH_REQUEST'\n"
            + json.dumps(payload)
            + "\nVEC_INF_BENCH_REQUEST\n"
        )
        result = self.remote.script(self.config.launch_target, script, timeout=120)
        result.require_success("Benchmark preparation/submission failed")
        response = extract_json_object(result.stdout)
        if not dry_run:
            record = JobRecord(
                job_id=str(response["job_id"]),
                model_name=model_name,
                remote_host=self.config.launch_target,
                remote_log_dir=response["config"]["benchmark"]["run_dir"],
                remote_json_path=response["results_dir"] + "/summary.json",
                source_fingerprint=payload["source_fingerprint"],
            )
            self.state.save(record)
        return response

    def _read(self, record: JobRecord, name: str) -> dict[str, Any] | None:
        """Read a small progress/result snapshot over the submission connection."""
        path = f"{record.remote_log_dir}/results/{name}.json"
        return self._read_path(record, path)

    def _read_path(self, record: JobRecord, path: str) -> dict[str, Any] | None:
        """Read an application-owned JSON artifact without SSH argument parsing."""
        result = self.remote.script(
            record.remote_host, "exec cat -- " + shlex.quote(path) + "\n", timeout=30
        )
        if result.returncode:
            return None
        return extract_json_object(result.stdout)

    def status(self, job_id: str) -> dict[str, Any]:
        """Combine Slurm terminal failures with atomic runtime progress."""
        record = self.state.load(job_id)
        state, reason = self.jobs.slurm_state(job_id)
        runtime = self._read(record, "status")
        phase = (
            runtime.get("state")
            if runtime
            else ("queued" if state == "PENDING" else "initializing")
        )
        if state not in ACTIVE_STATES | {"UNKNOWN", "COMPLETED"}:
            phase = "failed"
        elif state == "COMPLETED" and phase != "completed":
            phase = "failed"
            reason = reason or "Allocation ended without a completed benchmark status"
        return {
            "job_id": job_id,
            "model_name": record.model_name,
            "slurm_state": state,
            "state": phase,
            "reason": reason,
            "runtime": runtime,
            "results_dir": f"{record.remote_log_dir}/results",
        }

    def results(self, job_id: str) -> dict[str, Any]:
        """Return raw official per-run metrics plus repeat aggregates."""
        status = self.status(job_id)
        record = self.state.load(job_id)
        summary = self._read(record, "summary")
        if summary is None:
            raise CommandError(f"Benchmark results are not available yet for {job_id}")
        summary["eligible_for_comparison"] = (
            summary.get("state") == "completed" and status["slurm_state"] == "COMPLETED"
        )
        return {
            "job": status,
            "summary": summary,
            "configuration": self._read_path(
                record, f"{record.remote_log_dir}/serving-config.json"
            ),
            "provenance": self._read(record, "provenance"),
        }

    def cancel(self, job_id: str) -> None:
        """Cancel one explicitly selected, locally tracked benchmark allocation."""
        record = self.state.load(job_id)
        self.remote.script(
            record.remote_host,
            "exec scancel " + shlex.quote(record.job_id) + "\n",
            timeout=30,
        ).require_success("Could not cancel benchmark")

    def wait(
        self,
        job_id: str,
        *,
        timeout: int,
        progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Wait locally for allocation completion; interrupting leaves it submitted."""
        deadline = time.monotonic() + timeout
        while True:
            status = self.status(job_id)
            if progress:
                progress(status)
            if status["slurm_state"] == "COMPLETED" and status["state"] == "completed":
                return self.results(job_id)
            if status["slurm_state"] not in ACTIVE_STATES | {"UNKNOWN"}:
                error = (status.get("runtime") or {}).get("error") or status.get(
                    "reason"
                )
                raise CommandError(
                    f"Benchmark {job_id} failed: {error or status['slurm_state']}"
                )
            if time.monotonic() >= deadline:
                raise CommandError(
                    f"Wait timed out; benchmark job {job_id} remains submitted"
                )
            time.sleep(min(10, max(0, deadline - time.monotonic())))

    def list(self) -> list[JobRecord]:
        """Return benchmark-only local submission history."""
        return self.state.list()
