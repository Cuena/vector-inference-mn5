"""Tests for the user-facing MN5 service workflow."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from vec_inf.client._resolution import resolve_launch_config
from vec_inf.client.config import ModelConfig
from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.remote import CommandError
from vec_inf.mn5.service import MN5Service, SessionRefreshError, resolve_model_profile
from vec_inf.mn5.tunnel import TunnelStatus


def _session_tunnel(job_id: str) -> TunnelStatus:
    """Return a locally healthy tunnel without a scheduler observation."""
    return TunnelStatus(job_id, "Model", 5678, 4321, True, ("Model",))


def test_resolved_model_profile_includes_effective_mn5_paths() -> None:
    """CLI and TUI inspect the same defaults that submission receives."""
    config = MN5Config(remote_user="alice", account="project")
    model = {
        "model_name": "Model",
        "model_family": "Test",
        "vocab_size": 1000,
        "model_type": "LLM",
        "num_nodes": 1,
        "gpus_per_node": 4,
        "vllm_args": {"--tensor-parallel-size": 4},
    }

    resolved = resolve_model_profile(model, config)

    assert resolved["account"] == "project"
    assert resolved["work_dir"] == config.work_dir
    assert resolved["time"] == "02:00:00"
    assert resolved["cpus_per_task"] == "80"
    assert "mem_per_node" not in resolved
    assert resolved["image_path"].endswith("vllm_openai_0.33.0-cu130-ray.sif")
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


def test_list_sessions_excludes_finished_history_but_keeps_live_tunnels() -> None:
    """The interactive session list contains only actionable launches."""
    service = object.__new__(MN5Service)
    active = Mock(job_id="123")
    finished = Mock(job_id="456")
    tunneled = Mock(job_id="789")
    tunnel = _session_tunnel("789")
    service.state = Mock()
    service.state.list.return_value = [finished, active, tunneled]
    service.jobs = Mock()
    service.jobs.active_job_ids.return_value = {"123"}
    service.tunnels = Mock()
    service.tunnels.statuses.return_value = [tunnel]

    sessions, tunnels = service.list_sessions()

    assert sessions == [active, tunneled]
    assert tunnels == [replace(tunnel, job_active=False)]
    service.jobs.active_job_ids.assert_called_once_with(["456", "123", "789"])


def test_list_sessions_keeps_tunnels_when_slurm_is_unreachable() -> None:
    """Local tunnel cleanup remains available without a scheduler response."""
    service = object.__new__(MN5Service)
    tunneled = Mock(job_id="789")
    tunnel = _session_tunnel("789")
    service.state = Mock()
    service.state.list.return_value = [Mock(job_id="456"), tunneled]
    service.jobs = Mock()
    service.jobs.active_job_ids.side_effect = CommandError("SSH unavailable")
    service.tunnels = Mock()
    service.tunnels.statuses.return_value = [tunnel]

    with pytest.raises(SessionRefreshError, match="SSH unavailable") as failure:
        service.list_sessions()

    assert failure.value.jobs == [tunneled]
    assert failure.value.tunnels == [tunnel]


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


def test_list_sessions_can_include_every_managed_tunnel() -> None:
    """The UI can request all sessions instead of hiding tunnels past row eight."""
    service = object.__new__(MN5Service)
    records = [Mock(job_id=str(index)) for index in range(12)]
    service.state = Mock()
    service.state.list.return_value = records
    service.jobs = Mock()
    service.jobs.active_job_ids.return_value = set()
    service.tunnels = Mock()
    local_tunnels = [_session_tunnel(record.job_id) for record in records]
    service.tunnels.statuses.return_value = local_tunnels

    sessions, tunnels = service.list_sessions(limit=None)

    assert sessions == records
    assert tunnels == [replace(tunnel, job_active=False) for tunnel in local_tunnels]


def test_experimental_launch_selects_explicit_remote_catalog():
    """Candidates remain runnable without putting them back into serving defaults."""
    service = object.__new__(MN5Service)
    service.config = MN5Config(remote_user="alice")
    service.experimental_model = Mock(return_value={})
    service.model = Mock()
    service.repository = Mock()
    service.repository.synchronized.return_value = True
    service.jobs = Mock()
    service.launch("Candidate", experimental=True)
    service.model.assert_not_called()
    service.jobs.launch.assert_called_once_with(
        "Candidate",
        require_sync=False,
        config_path=f"{service.config.remote_config_dir}/experimental-models.yaml",
    )


def test_verified_display_matches_serving_and_benchmark_resolution(tmp_path) -> None:
    """Fresh remote processes resolve exactly the configuration displayed locally."""
    config = MN5Config(remote_user="alice", remote_checkout="/custom/checkout")
    service = MN5Service(config, state_root=tmp_path)
    remote_environment = {
        **os.environ,
        "HOME": "/home/bsc/alice",
        "USER": "alice",
        "VEC_INF_PROJECT_ROOT": config.checkout,
    }
    remote_environment.pop("VEC_INF_CONFIG_DIR", None)
    script = """
import json, sys
from vec_inf.client._helper import ModelLauncher
from vec_inf.benchmark.submit import prepare
payload = json.load(sys.stdin)
launcher = ModelLauncher(payload["model_name"], {
    "account": payload["account"], "work_dir": payload["work_dir"]
})
benchmark, _, _ = prepare(payload)
print(json.dumps({"serving": launcher.params, "benchmark": benchmark}))
"""
    for model in service.models():
        payload = {
            "model_name": model["model_name"],
            "account": config.account,
            "work_dir": config.work_dir,
            "run_id": "resolution-test",
            "suite": {
                "name": "test",
                "repeats": 1,
                "args": {
                    "--dataset-name": "random",
                    "--random-input-len": 32,
                    "--random-output-len": 16,
                    "--num-prompts": 1,
                    "--max-concurrency": 1,
                },
                "cases": [{"name": "c1", "args": {}}],
            },
        }
        displayed = resolve_model_profile(model, config)
        # Importing the remote resolver does not create log directories or jobs.
        remote = subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps(payload),
            env=remote_environment,
            capture_output=True,
            text=True,
            check=False,
        )
        assert remote.returncode == 0, remote.stderr
        resolved = json.loads(remote.stdout)
        serving = resolved["serving"]
        serving["src_dir"] = f"{config.checkout}/vec_inf"
        assert displayed == serving
        benchmark = resolved["benchmark"]
        for key in (
            "cpus_per_task",
            "gpus_per_node",
            "num_nodes",
            "gres",
            "image_path",
            "bind",
            "engine_args",
            "env",
            "model_weights_path",
        ):
            assert displayed[key] == benchmark[key]
        assert "mem_per_node" not in benchmark
        bindings = displayed["bind"].split(",")
        assert bindings[0] == "/home/bsc/alice"
        assert len(bindings) == len(model["bind"].split(","))
        for binding, configured in zip(
            bindings[1:], model["bind"].split(",")[1:], strict=True
        ):
            source, destination, mode = binding.split(":")
            assert mode == "ro"
            if not configured.startswith("@mn5/"):
                # Shared checkpoint mounts retain their absolute MN5 paths.
                assert binding == configured
                assert Path(source).is_absolute()
                continue
            assert source.startswith("/custom/checkout/patches/")
            assert destination.startswith("/usr/local/lib/python3.12/dist-packages/")
            local_source = Path(__file__).resolve().parents[3] / source.removeprefix(
                "/custom/checkout/"
            )
            assert local_source.is_file()


def test_preview_resolution_does_not_create_log_directories(tmp_path) -> None:
    """Inspecting a profile cannot create directories or mutate caller overrides."""
    model = ModelConfig(
        model_name="test",
        model_family="test",
        model_type="LLM",
        vocab_size=1000,
        gpus_per_node=1,
        num_nodes=1,
        account="project",
        work_dir=str(tmp_path),
        log_dir=tmp_path / "logs",
    )
    overrides = {"vllm_args": "--max-model-len=1024", "env": "FOO=bar"}
    before = dict(overrides)
    first = resolve_launch_config(model, overrides)
    assert resolve_launch_config(model, overrides) == first
    assert overrides == before
    assert not (tmp_path / "logs").exists()
