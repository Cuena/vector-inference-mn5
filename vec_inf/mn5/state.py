"""Persistent local state for MN5 jobs and SSH tunnels."""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


JOB_ID_PATTERN = re.compile(r"^[0-9]+(?:\+[0-9]+)?$")


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class JobRecord(BaseModel):
    """Locally indexed metadata for one remotely submitted Slurm job."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    model_name: str
    submitted_at: str = Field(default_factory=utc_now)
    remote_host: str
    remote_log_dir: str | None = None
    remote_json_path: str | None = None
    base_url: str | None = None
    source_fingerprint: str | None = None
    local_port: int | None = None
    tunnel_pid: int | None = None


class StateStore:
    """Read and write job records below an XDG-compatible state directory."""

    def __init__(self, root: Path | None = None) -> None:
        if root is None:
            configured = os.getenv("XDG_STATE_HOME")
            base = Path(configured) if configured else Path.home() / ".local" / "state"
            root = base / "vec-inf-mn5"
        self.root = root
        self.jobs_dir = root / "jobs"

    def _path(self, job_id: str) -> Path:
        if not JOB_ID_PATTERN.fullmatch(job_id):
            raise ValueError(f"Invalid Slurm job ID: {job_id}")
        return self.jobs_dir / f"{job_id}.json"

    def _ensure_directories(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        self.jobs_dir.mkdir(exist_ok=True, mode=0o700)
        self.jobs_dir.chmod(0o700)

    @contextmanager
    def _file_lock(self, job_id: str, suffix: str) -> Iterator[None]:
        """Hold one job-scoped advisory file lock."""
        self._path(job_id)
        self._ensure_directories()
        lock_path = self.jobs_dir / f"{job_id}.{suffix}"
        descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _locked(self, job_id: str) -> AbstractContextManager[None]:
        """Serialize record changes across CLI and TUI processes."""
        return self._file_lock(job_id, "lock")

    def tunnel_locked(self, job_id: str) -> AbstractContextManager[None]:
        """Serialize tunnel lifecycle operations independently of record writes."""
        return self._file_lock(job_id, "tunnel.lock")

    def _save_unlocked(self, record: JobRecord) -> None:
        path = self._path(record.job_id)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{record.job_id}.", suffix=".tmp", dir=self.jobs_dir
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(record.model_dump(mode="json"), handle, indent=2)
                handle.write("\n")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        path.chmod(0o600)

    def save(self, record: JobRecord) -> None:
        """Atomically save a record with owner-only permissions."""
        with self._locked(record.job_id):
            self._save_unlocked(record)

    def load(self, job_id: str) -> JobRecord:
        """Load one record."""
        path = self._path(job_id)
        try:
            return JobRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"No local state found for job {job_id}") from exc

    def load_optional(self, job_id: str) -> JobRecord | None:
        """Load one record when present."""
        try:
            return self.load(job_id)
        except FileNotFoundError:
            return None

    def list(self) -> list[JobRecord]:
        """Return all valid locally indexed jobs, newest first."""
        if not self.jobs_dir.exists():
            return []
        records: list[JobRecord] = []
        for path in self.jobs_dir.glob("*.json"):
            try:
                records.append(
                    JobRecord.model_validate_json(path.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError):
                continue
        return sorted(records, key=lambda item: item.submitted_at, reverse=True)

    def update(self, job_id: str, **values: object) -> JobRecord:
        """Update selected record values and persist the result."""
        with self._locked(job_id):
            current = self.load(job_id)
            updated = current.model_copy(update=values)
            self._save_unlocked(updated)
        return updated

    def delete(self, job_id: str) -> None:
        """Delete local state for a job when it exists."""
        with self._locked(job_id):
            self._path(job_id).unlink(missing_ok=True)
