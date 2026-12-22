"""Tests for normalized MN5 job lifecycle behavior."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock, patch

import pytest
import requests
from click.testing import CliRunner

from vec_inf.cli._cli import cli as core_cli
from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.jobs import JobManager, WaitCancelledError
from vec_inf.mn5.remote import CommandError, CommandResult
from vec_inf.mn5.state import JobRecord, StateStore
from vec_inf.mn5.tunnel import TunnelManager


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


@pytest.mark.parametrize("json_file", [None, "/logs/staged/serving-config.json"])
def test_launch_records_job_without_owning_its_lifetime(
    tmp_path: Path, json_file
) -> None:
    """Submission persists job identity without a controlling process."""
    config = MN5Config(remote_user="alice")
    remote = FakeRemote()
    remote.status_payload = json.dumps(
        {
            "slurm_job_id": "45678",
            "log_dir": "/home/alice/.vec-inf-logs",
            "json_file": json_file,
        }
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
    assert record.remote_json_path == (
        json_file or "/home/alice/.vec-inf-logs/Model.45678/Model.45678.json"
    )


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


def _core_status(job_dir, monkeypatch, state="RUNNING"):
    """Drive the internal status CLI with local job files and fake Slurm."""
    output = job_dir / "Model.12345.out"
    monkeypatch.setattr(
        "vec_inf.client._helper.utils.run_bash_command",
        lambda command: (
            f"JobId=12345 JobName=Model-vec-inf JobState={state} StdOut={output} StdErr={output.with_suffix('.err')}",
            "",
        ),
    )
    remote = FakeRemote()

    def status_script(target, script, args=None, timeout=None):
        response = CliRunner().invoke(core_cli, ["status", "12345", "--json-mode"])
        assert response.exit_code == 0, response.output
        return CommandResult(("ssh", target), 0, response.output, "")

    remote.script = status_script
    return JobManager(
        MN5Config(remote_user="alice"),
        remote=remote,  # type: ignore[arg-type]
        state=StateStore(job_dir / "local state"),
    )


def test_legacy_job_status_and_attach_with_metrics_warning(tmp_path, monkeypatch):
    """A healthy legacy job is recovered and attaches through the real status path."""
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            paths.append(self.path)
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            config_path = tmp_path / "Model.12345.json"
            config_path.write_text(json.dumps({"server_address": url}))
            (tmp_path / "Model.12345.err").write_text(
                "INFO:     Application startup complete.\n"
                "WARNING: Failed to export metrics, retrying\n"
            )
            manager = _core_status(tmp_path, monkeypatch)
            assert manager.wait("12345").base_url == url
            assert manager.state.load("12345").remote_json_path == str(config_path)

            tunnels = TunnelManager(manager.config, manager)
            process = Mock(pid=4321)
            with (
                patch.object(tunnels, "port_available", return_value=True),
                patch.object(tunnels, "_wait_until_bound"),
                patch(
                    "vec_inf.mn5.tunnel.subprocess.Popen", return_value=process
                ) as ssh,
            ):
                assert tunnels.attach("12345", port=5678, background=True).pid == 4321
            assert (
                f"127.0.0.1:5678:10.0.0.1:{server.server_port}" in ssh.call_args.args[0]
            )
            assert paths == ["/health", "/health"]
        finally:
            server.shutdown()
            thread.join()


def test_wait_keeps_polling_during_connection_refusal(tmp_path, monkeypatch):
    """A refused health connection with a warning is a normal startup poll."""
    (tmp_path / "serving-config.json").write_text(
        '{"server_address": "http://node1:8080/v1"}'
    )
    (tmp_path / "Model.12345.err").write_text(
        "WARNING: Failed to export metrics, retrying\n"
    )
    manager = _core_status(tmp_path, monkeypatch)
    probe = Mock(
        side_effect=[
            requests.ConnectionError("Connection refused"),
            Mock(status_code=200),
        ]
    )
    monkeypatch.setattr("vec_inf.client._utils.requests.get", probe)
    monkeypatch.setattr("vec_inf.mn5.jobs.time.sleep", Mock())
    updates = []
    assert manager.wait("12345", progress=updates.append).server_state == "READY"
    assert [status.server_state for status in updates] == ["LAUNCHING", "READY"]
    assert probe.call_count == 2


def test_wait_reports_fatal_startup_details(tmp_path, monkeypatch):
    """A real startup failure reaches the waiter before the endpoint is published."""
    (tmp_path / "serving-config.json").write_text("{}")
    (tmp_path / "Model.12345.err").write_text("ERROR 12:00:00 CUDA out of memory\n")
    manager = _core_status(tmp_path, monkeypatch)

    with pytest.raises(CommandError, match="12345.*CUDA out of memory"):
        manager.wait("12345")


@pytest.mark.parametrize("state", ["COMPLETED", "FAILED", "TIMEOUT", "CANCELLED"])
def test_terminal_slurm_state_ends_wait(tmp_path, monkeypatch, state):
    """A terminal Slurm state ends the wait without a probe or sleep."""
    manager = _core_status(tmp_path, monkeypatch, state=state)
    probe, sleep = Mock(), Mock()
    monkeypatch.setattr("vec_inf.client._utils.requests.get", probe)
    monkeypatch.setattr("vec_inf.mn5.jobs.time.sleep", sleep)

    with pytest.raises(CommandError, match=f"12345.*{state}"):
        manager.wait("12345")
    probe.assert_not_called()
    sleep.assert_not_called()


def test_terminal_startup_failure_preserves_stderr(tmp_path, monkeypatch):
    """The first poll can see a failed allocation and still report its startup error."""
    (tmp_path / "Model.12345.err").write_text("RuntimeError: CUDA out of memory\n")
    manager = _core_status(tmp_path, monkeypatch, state="FAILED")

    with pytest.raises(CommandError, match="12345.*FAILED.*CUDA out of memory"):
        manager.wait("12345")


def test_launch_reports_accepted_id_if_local_record_save_fails(tmp_path, monkeypatch):
    """A bookkeeping error leaves the accepted job identifiable by ID."""
    remote = FakeRemote()
    remote.status_payload = (
        '{"slurm_job_id":"45678","json_file":"/logs/serving-config.json"}'
    )
    state = StateStore(tmp_path)
    monkeypatch.setattr(state, "save", Mock(side_effect=OSError("disk full")))
    manager = JobManager(
        MN5Config(remote_user="alice"),
        remote=remote,  # type: ignore[arg-type]
        state=state,
        repository=FakeRepository(),  # type: ignore[arg-type]
    )

    with pytest.raises(CommandError, match="Slurm accepted job 45678.*disk full"):
        manager.launch("Model")
