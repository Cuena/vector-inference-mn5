"""Tests for normalized MN5 job lifecycle behavior."""

from __future__ import annotations

from pathlib import Path
from threading import Event

import pytest

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.jobs import JobManager, WaitCancelledError
from vec_inf.mn5.remote import CommandResult
from vec_inf.mn5.state import JobRecord, StateStore


class FakeRemote:
    """Small remote-runner double for lifecycle tests."""

    def __init__(self) -> None:
        self.queue = CommandResult(("squeue",), 0, "RUNNING|None\n", "")
        self.status_payload = (
            '{"model_name":"Model","model_status":"LAUNCHING",'
            '"slurm_state":"RUNNING","base_url":"http://node1:8080/v1"}'
        )
        self.healthy = True

    def launch(self, command, timeout=None):
        """Return deterministic Slurm and health responses."""
        if command[0] == "squeue":
            return self.queue
        if command[0] == "curl":
            return CommandResult(tuple(command), 0 if self.healthy else 1, "", "")
        if command[0] == "getent":
            return CommandResult(tuple(command), 0, "10.0.0.1 STREAM node1\n", "")
        return CommandResult(tuple(command), 0, "", "")

    def script(self, target, script, args=None, timeout=None):
        """Return the configured internal CLI JSON payload."""
        return CommandResult(("ssh", target), 0, self.status_payload, "")


class RejectStaleFilterRemote(FakeRemote):
    """Model Slurm rejecting a queue lookup that names a finished job."""

    def launch(self, command, timeout=None):
        """Return the stale-ID failure only for an explicitly filtered query."""
        if command[0] == "squeue" and "-j" in command:
            return CommandResult(tuple(command), 1, "", "Invalid job id specified")
        return super().launch(command, timeout)


class FakeRepository:
    """Repository double whose source is always synchronized."""

    def synchronized(self) -> bool:
        """Report synchronized source."""
        return True

    def local_fingerprint(self) -> str:
        """Return a stable source fingerprint."""
        return "abc123"


def test_status_uses_batched_remote_status(tmp_path: Path) -> None:
    """The core status result avoids duplicate Slurm and health SSH calls."""
    config = MN5Config(remote_user="alice")
    state = StateStore(tmp_path)
    state.save(
        JobRecord(
            job_id="12345",
            model_name="Model",
            remote_host=config.launch_target,
        )
    )
    manager = JobManager(
        config,
        remote=FakeRemote(),  # type: ignore[arg-type]
        state=state,
        repository=FakeRepository(),  # type: ignore[arg-type]
    )

    status = manager.status("12345")

    assert status.slurm_state == "RUNNING"
    assert status.server_state == "LAUNCHING"
    assert status.base_url == "http://node1:8080/v1"


def test_active_job_ids_uses_one_squeue_lookup(tmp_path: Path) -> None:
    """Session discovery filters terminal jobs with one remote command."""
    config = MN5Config(remote_user="alice")
    remote = FakeRemote()
    remote.queue = CommandResult(
        ("squeue",),
        0,
        "12345|RUNNING\n34567|PENDING\n",
        "",
    )
    manager = JobManager(
        config,
        remote=remote,  # type: ignore[arg-type]
        state=StateStore(tmp_path),
        repository=FakeRepository(),  # type: ignore[arg-type]
    )

    active = manager.active_job_ids(["12345", "23456", "34567"])

    assert active == {"12345", "34567"}

def test_active_job_ids_does_not_query_finished_ids_directly(tmp_path: Path) -> None:
    """A finished tracked job is an empty queue result, not a refresh failure."""
    config = MN5Config(remote_user="alice")
    remote = RejectStaleFilterRemote()
    remote.queue = CommandResult(("squeue",), 0, "", "")
    manager = JobManager(
        config,
        remote=remote,  # type: ignore[arg-type]
        state=StateStore(tmp_path),
        repository=FakeRepository(),  # type: ignore[arg-type]
    )

    assert manager.active_job_ids(["23456"]) == set()



def test_launch_records_job_without_owning_its_lifetime(tmp_path: Path) -> None:
    """Submission persists job identity without a controlling process."""
    config = MN5Config(remote_user="alice")
    remote = FakeRemote()
    remote.status_payload = (
        '{"slurm_job_id":"45678","log_dir":"/home/alice/.vec-inf-logs"}'
    )
    state = StateStore(tmp_path)
    manager = JobManager(
        config,
        remote=remote,  # type: ignore[arg-type]
        state=state,
        repository=FakeRepository(),  # type: ignore[arg-type]
    )

    record = manager.launch("Model")

    assert record.job_id == "45678"
    assert record.tunnel_pid is None
    assert state.load("45678").model_name == "Model"


def test_status_recovers_a_known_remote_job_into_local_state(tmp_path: Path) -> None:
    """A directly queried job becomes attachable even without prior local state."""
    config = MN5Config(remote_user="alice")
    remote = FakeRemote()
    state = StateStore(tmp_path)
    remote.status_payload = (
        '{"model_name": "recovered-model", "model_status": "READY", '
        '"base_url": "http://gpu01:8000/v1"}\n'
    )
    manager = JobManager(
        config,
        remote=remote,  # type: ignore[arg-type]
        state=state,
        repository=FakeRepository(),  # type: ignore[arg-type]
    )

    status = manager.status("12345")

    assert status.server_state == "READY"
    recovered = state.load("12345")
    assert recovered.model_name == "recovered-model"
    assert recovered.base_url == "http://gpu01:8000/v1"


def test_wait_cancellation_does_not_contact_or_cancel_slurm(tmp_path: Path) -> None:
    """Closing a local waiter stops before another remote status poll."""
    remote = FakeRemote()
    manager = JobManager(
        MN5Config(remote_user="alice"),
        remote=remote,  # type: ignore[arg-type]
        state=StateStore(tmp_path),
        repository=FakeRepository(),  # type: ignore[arg-type]
    )
    cancelled = Event()
    cancelled.set()

    with pytest.raises(WaitCancelledError):
        manager.wait("12345", cancel_event=cancelled)
