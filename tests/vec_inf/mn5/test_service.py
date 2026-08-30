"""Tests for the user-facing MN5 service workflow."""

from unittest.mock import Mock

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.service import MN5Service, resolve_model_profile
from vec_inf.mn5.tunnel import TunnelStatus


def test_resolved_model_profile_includes_effective_mn5_paths() -> None:
    """CLI and TUI inspect the same defaults that submission receives."""
    config = MN5Config(remote_user="alice", account="project")
    model = {
        "model_name": "Model",
        "model_type": "LLM",
        "num_nodes": 1,
        "gpus_per_node": 4,
        "vllm_args": {"--tensor-parallel-size": 4},
    }

    resolved = resolve_model_profile(model, config)

    assert resolved["account"] == "project"
    assert resolved["work_dir"] == config.work_dir
    assert resolved["time"] == "02:00:00"
    assert resolved["image_path"].endswith("vllm_openai_0.18.0.sif")
    assert resolved["model_weights_path"].endswith("/Model")


def test_launch_synchronizes_changed_source_automatically() -> None:
    """Plain launch preserves the original sync-before-submit workflow."""
    service = object.__new__(MN5Service)
    service.model = Mock(return_value={})
    service.repository = Mock()
    service.repository.synchronized.return_value = False
    service.sync = Mock()
    service.jobs = Mock()
    progress = Mock()

    service.launch("Model", progress=progress)

    service.sync.assert_called_once_with(progress=progress)
    service.jobs.launch.assert_called_once_with("Model", require_sync=False)


def test_launch_skips_rsync_when_source_matches() -> None:
    """An unchanged checkout submits without an unnecessary rsync."""
    service = object.__new__(MN5Service)
    service.model = Mock(return_value={})
    service.repository = Mock()
    service.repository.synchronized.return_value = True
    service.sync = Mock()
    service.jobs = Mock()

    service.launch("Model")

    service.sync.assert_not_called()
    service.jobs.launch.assert_called_once_with("Model", require_sync=False)


def test_list_jobs_returns_only_local_launch_history() -> None:
    """The UI gets app-owned records without querying the cluster scheduler."""
    service = object.__new__(MN5Service)
    tracked = [Mock()]
    service.state = Mock()
    service.state.list.return_value = tracked

    records = service.list_jobs()

    assert records == tracked
    service.state.list.assert_called_once_with()


def test_list_tunnels_is_local_and_returns_only_live_records() -> None:
    """Tunnel discovery delegates to local process and endpoint inspection."""
    service = object.__new__(MN5Service)
    active = TunnelStatus(
        job_id="123",
        model_name="Model",
        local_port=5678,
        pid=4321,
        healthy=True,
        served_models=("Model",),
    )
    service.tunnels = Mock()
    service.tunnels.statuses.return_value = [active]

    records = service.list_tunnels()

    assert records == [active]
    service.tunnels.statuses.assert_called_once_with()
