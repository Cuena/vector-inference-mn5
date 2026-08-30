"""Tests for tunnel ownership and cleanup semantics."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.state import JobRecord, StateStore
from vec_inf.mn5.tunnel import TunnelManager


class FakeJobs:
    """Minimal job manager carrying shared configuration and state."""

    def __init__(self, config: MN5Config, state: StateStore) -> None:
        self.config = config
        self.state = state
        self.remote = object()


def _record(state: StateStore, pid: int = 4321) -> None:
    state.save(
        JobRecord(
            job_id="123",
            model_name="model",
            remote_host="alice@alogin1.bsc.es",
            local_port=5678,
            tunnel_pid=pid,
        )
    )


def test_close_only_signals_an_owned_ssh_tunnel(tmp_path: Path) -> None:
    """Closing a tunnel verifies ownership and never invokes job cancellation."""
    config = MN5Config(remote_user="alice")
    state = StateStore(tmp_path)
    _record(state)
    manager = TunnelManager(config, FakeJobs(config, state), state=state)  # type: ignore[arg-type]

    command = "ssh -N -L 127.0.0.1:5678:10.0.0.1:8000 alice@alogin1.bsc.es"
    with (
        patch("vec_inf.mn5.tunnel.subprocess.run") as run,
        patch("vec_inf.mn5.tunnel.os.kill") as kill,
        patch.object(manager, "port_available", return_value=True),
    ):
        run.return_value.stdout = command
        manager.close("123")

    kill.assert_called_once()
    assert state.load("123").tunnel_pid is None
    assert state.load("123").local_port is None


def test_attach_keeps_previous_managed_tunnel(tmp_path: Path) -> None:
    """Different ready jobs receive independent local tunnel endpoints."""
    config = MN5Config(remote_user="alice")
    state = StateStore(tmp_path)
    _record(state)
    state.save(
        JobRecord(
            job_id="456",
            model_name="new-model",
            remote_host=config.launch_target,
        )
    )
    manager = TunnelManager(
        config,
        FakeJobs(config, state),
        state=state,  # type: ignore[arg-type]
    )
    process = MagicMock(pid=9876)

    with (
        patch.object(manager, "_resolve_endpoint", return_value=("10.0.0.2", 8000)),
        patch.object(manager, "_owns_tunnel", return_value=True),
        patch.object(manager, "port_available", side_effect=lambda port: port != 5678),
        patch.object(manager, "_wait_until_bound"),
        patch("vec_inf.mn5.tunnel.subprocess.Popen", return_value=process),
        patch("vec_inf.mn5.tunnel.os.kill") as kill,
    ):
        attachment = manager.attach("456", background=True)

    kill.assert_not_called()
    assert attachment.job_id == "456"
    assert attachment.local_port == 5679
    assert state.load("123").tunnel_pid == 4321
    assert state.load("123").local_port == 5678
    assert state.load("456").tunnel_pid == 9876


def test_attach_reuses_a_healthy_tunnel_for_the_same_job(tmp_path: Path) -> None:
    """Repeated attach is idempotent when the current endpoint is healthy."""
    config = MN5Config(remote_user="alice")
    state = StateStore(tmp_path)
    _record(state)
    manager = TunnelManager(config, FakeJobs(config, state), state=state)  # type: ignore[arg-type]

    with (
        patch.object(manager, "_resolve_endpoint", return_value=("10.0.0.1", 8000)),
        patch.object(manager, "_owns_tunnel", return_value=True),
        patch.object(manager, "probe_local", return_value=(True, ["model"])),
        patch("vec_inf.mn5.tunnel.subprocess.Popen") as popen,
    ):
        attachment = manager.attach("123", background=True)

    popen.assert_not_called()
    assert attachment.reused is True
    assert attachment.local_port == 5678
    assert attachment.pid == 4321


def test_attach_automatically_chooses_the_next_free_port(tmp_path: Path) -> None:
    """An unmanaged listener on the preferred port does not block attachment."""
    config = MN5Config(remote_user="alice")
    state = StateStore(tmp_path)
    state.save(
        JobRecord(
            job_id="456",
            model_name="new-model",
            remote_host=config.launch_target,
        )
    )
    manager = TunnelManager(config, FakeJobs(config, state), state=state)  # type: ignore[arg-type]
    process = MagicMock(pid=9876)

    with (
        patch.object(manager, "_resolve_endpoint", return_value=("10.0.0.2", 8000)),
        patch.object(manager, "port_available", side_effect=lambda port: port != 5678),
        patch.object(manager, "_wait_until_bound"),
        patch("vec_inf.mn5.tunnel.subprocess.Popen", return_value=process),
    ):
        attachment = manager.attach("456", background=True)

    assert attachment.local_port == 5679
    assert state.load("456").local_port == 5679


def test_statuses_report_local_endpoint_health(tmp_path: Path) -> None:
    """Tunnel listing distinguishes a live process from a healthy endpoint."""
    config = MN5Config(remote_user="alice")
    state = StateStore(tmp_path)
    _record(state)
    manager = TunnelManager(config, FakeJobs(config, state), state=state)  # type: ignore[arg-type]

    with (
        patch.object(manager, "_owns_tunnel", return_value=True),
        patch.object(manager, "probe_local", return_value=(True, ["model"])),
    ):
        statuses = manager.statuses()

    assert len(statuses) == 1
    assert statuses[0].state == "HEALTHY"
    assert statuses[0].base_url == "http://127.0.0.1:5678/v1"
    assert statuses[0].served_models == ("model",)


def test_probe_reports_health_when_model_discovery_needs_auth(tmp_path: Path) -> None:
    """A missing API key hides model IDs without making a live tunnel unhealthy."""
    config = MN5Config(remote_user="alice")
    state = StateStore(tmp_path)
    _record(state)
    manager = TunnelManager(config, FakeJobs(config, state), state=state)  # type: ignore[arg-type]
    health_response = MagicMock()
    health_response.__enter__.return_value.status = 200

    with patch(
        "vec_inf.mn5.tunnel.request.urlopen",
        side_effect=[health_response, OSError("authentication required")],
    ):
        healthy, models = manager.probe_local("123")

    assert healthy
    assert models == []


def test_reconcile_clears_reused_process_id_without_signalling(tmp_path: Path) -> None:
    """Stale state is removed when its PID belongs to another process."""
    config = MN5Config(remote_user="alice")
    state = StateStore(tmp_path)
    _record(state)
    manager = TunnelManager(config, FakeJobs(config, state), state=state)  # type: ignore[arg-type]

    with (
        patch("vec_inf.mn5.tunnel.subprocess.run") as run,
        patch("vec_inf.mn5.tunnel.os.kill") as kill,
    ):
        run.return_value.stdout = "python unrelated.py"
        manager.reconcile("123")

    kill.assert_not_called()
    assert state.load("123").tunnel_pid is None
    assert state.load("123").local_port is None
