"""Tests for the unified MN5 CLI."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from vec_inf.mn5.cli import cli
from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.jobs import JobStatus
from vec_inf.mn5.state import JobRecord
from vec_inf.mn5.sync import SyncResult
from vec_inf.mn5.tunnel import TunnelAttachment, TunnelStatus


def _tunnel_status(
    job_id: str, local_port: int, model_name: str = "Model"
) -> TunnelStatus:
    """Build a healthy tunnel row for CLI rendering tests."""
    return TunnelStatus(
        job_id=job_id,
        model_name=model_name,
        local_port=local_port,
        pid=local_port,
        healthy=True,
        served_models=(model_name,),
    )


def test_cli_exposes_only_inference_specific_operations() -> None:
    """Generic Slurm operations stay separate from local inference history."""
    assert {"status", "logs", "stop"}.isdisjoint(cli.commands)
    assert {"launch", "attach", "recent", "tunnels", "close-tunnel", "ui"} <= set(
        cli.commands
    )


def test_setup_writes_typed_local_config(tmp_path: Path) -> None:
    """Setup writes only the typed YAML configuration."""
    config_path = tmp_path / "mn5.local.yaml"
    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(config_path),
            "setup",
            "--remote-user",
            "alice",
            "--no-sync",
            "--no-doctor",
        ],
    )

    assert result.exit_code == 0, result.output
    text = config_path.read_text(encoding="utf-8")
    assert "remote_user: alice" in text
    assert "VEC_INF_" not in text


def test_models_lists_mn5_catalog(tmp_path: Path) -> None:
    """Models reads the packaged MN5 catalog."""
    config_path = tmp_path / "mn5.local.yaml"
    config_path.write_text("remote_user: alice\n", encoding="utf-8")

    result = CliRunner().invoke(cli, ["--config", str(config_path), "models"])

    assert result.exit_code == 0, result.output
    assert "DeepSeek-V4.1-Flash-1017" in result.output
    assert "Kimi-K2.7-Code" not in result.output
    assert "Llama-3.2-3B-Instruct" in result.output


@pytest.mark.parametrize(
    "options", [[], ["--account", "override", "--local-port", "7000"]]
)
def test_setup_resolves_site_defaults_before_sync(
    tmp_path: Path, options: list[str]
) -> None:
    """The first deployment uses tracked defaults and explicit setup overrides."""
    defaults = {
        "account": "team",
        "local_port": 6789,
        "remote_launch_host": "alogin2.bsc.es",
        "poll_interval": 7,
    }
    path = tmp_path / "mn5.local.yaml"
    with (
        patch("vec_inf.mn5.cli.load_site_defaults", return_value=defaults),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
    ):
        service_type.return_value.sync.return_value = SyncResult(
            fingerprint="test-source",
            checkout="/home/bsc/alice/repos/test",
            environment_updated=True,
        )
        service_type.return_value.diagnose.return_value = []
        result = CliRunner().invoke(
            cli,
            [
                "--json",
                "--config",
                str(path),
                "setup",
                "--remote-user",
                "alice",
                "--sync",
                *options,
            ],
        )

    assert result.exit_code == 0, result.output
    configured = service_type.call_args.args[0]
    assert configured.remote_launch_host == "alogin2.bsc.es"
    assert configured.poll_interval == 7
    assert configured.account == ("override" if options else "team")
    assert configured.local_port == (7000 if options else 6789)
    service_type.return_value.sync.assert_called_once()
    service_type.return_value.diagnose.assert_called_once_with()


def test_setup_refuses_to_replace_existing_config(tmp_path: Path) -> None:
    """Setup preserves existing user configuration unless force is explicit."""
    config_path = tmp_path / "mn5.local.yaml"
    config_path.write_text("remote_user: original\n", encoding="utf-8")

    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(config_path),
            "setup",
            "--remote-user",
            "replacement",
            "--no-doctor",
        ],
    )

    assert result.exit_code != 0
    assert "already exists" in result.output
    assert "original" in config_path.read_text(encoding="utf-8")


def test_version_uses_mn5_distribution_name() -> None:
    """The sole entry point exposes the MN5 package version."""
    result = CliRunner().invoke(cli, ["--version"])

    assert result.exit_code == 0
    assert "vec-inf-mn5" in result.output


def test_attach_waits_and_backgrounds_by_default(tmp_path: Path) -> None:
    """The straightforward attach command performs the complete happy path."""
    config = MN5Config(remote_user="alice")
    attachment = TunnelAttachment(
        job_id="123",
        model_name="Model",
        local_port=5678,
        pid=4321,
    )
    with (
        patch("vec_inf.mn5.cli.load_config", return_value=config),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
    ):
        service = service_type.return_value
        service.config = config
        service.attach.return_value = attachment
        result = CliRunner().invoke(
            cli, ["--config", str(tmp_path / "config.yaml"), "attach", "123"]
        )

    assert result.exit_code == 0, result.output
    service.wait.assert_called_once()
    wait_args, wait_kwargs = service.wait.call_args
    assert wait_args == ("123",)
    assert callable(wait_kwargs["progress"])
    service.attach.assert_called_once_with("123", port=None, background=True)
    assert "http://127.0.0.1:5678/v1" in result.output


def test_attach_prints_only_wait_state_changes(tmp_path: Path) -> None:
    """Long MN5 waits remain visible without printing the same poll repeatedly."""
    config = MN5Config(remote_user="alice")
    attachment = TunnelAttachment(
        job_id="123",
        model_name="Model",
        local_port=5678,
        pid=4321,
    )

    def wait(job_id, *, progress):
        pending = JobStatus(job_id, "Model", "PENDING", "PENDING", reason="Priority")
        ready = JobStatus(job_id, "Model", "RUNNING", "READY")
        progress(pending)
        progress(pending)
        progress(ready)
        return ready

    with (
        patch("vec_inf.mn5.cli.load_config", return_value=config),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
    ):
        service = service_type.return_value
        service.config = config
        service.wait.side_effect = wait
        service.attach.return_value = attachment
        result = CliRunner().invoke(
            cli, ["--config", str(tmp_path / "config.yaml"), "attach", "123"]
        )

    assert result.exit_code == 0, result.output
    assert result.output.count("Slurm PENDING, server PENDING") == 1
    assert "Priority" in result.output
    assert "Slurm RUNNING, server READY" in result.output


def test_tunnels_prints_health_and_authoritative_endpoint(tmp_path: Path) -> None:
    """Tunnel status reports the endpoint users should actually call."""
    config = MN5Config(remote_user="alice")
    status = TunnelStatus(
        job_id="123",
        model_name="Model",
        local_port=5679,
        pid=4321,
        healthy=True,
        served_models=("Model",),
    )
    with (
        patch("vec_inf.mn5.cli.load_config", return_value=config),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
    ):
        service = service_type.return_value
        service.config = config
        service.list_tunnels.return_value = [status]
        result = CliRunner().invoke(
            cli, ["--config", str(tmp_path / "config.yaml"), "tunnels"]
        )

    assert result.exit_code == 0, result.output
    assert "HEALTHY" in result.output
    assert "http://127.0.0.1:5679/v1" in result.output
    assert "close-tunnel (choose interactively)" in result.output
    assert "close-tunnel --all" in result.output


def test_close_tunnel_needs_no_job_id(tmp_path: Path) -> None:
    """The normal single-tunnel cleanup does not require remembered metadata."""
    config = MN5Config(remote_user="alice")
    with (
        patch("vec_inf.mn5.cli.load_config", return_value=config),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
    ):
        service = service_type.return_value
        service.config = config
        service.list_tunnels.return_value = [_tunnel_status("123", 5678)]
        service.close_tunnel.return_value = ["123"]
        result = CliRunner().invoke(
            cli, ["--config", str(tmp_path / "config.yaml"), "close-tunnel"]
        )

    assert result.exit_code == 0, result.output
    service.close_tunnel.assert_called_once_with(None)
    assert "123" in result.output


def test_close_tunnel_prompts_for_one_of_multiple_tunnels(tmp_path: Path) -> None:
    """Interactive cleanup avoids copying a job ID from `tunnels` output."""
    config = MN5Config(remote_user="alice")
    with (
        patch("vec_inf.mn5.cli.load_config", return_value=config),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
        patch("vec_inf.mn5.cli._stdin_is_interactive", return_value=True),
    ):
        service = service_type.return_value
        service.config = config
        service.list_tunnels.return_value = [
            _tunnel_status("123", 5678, "Model A"),
            _tunnel_status("456", 5679, "Model B"),
        ]
        service.close_tunnel.return_value = ["456"]
        result = CliRunner().invoke(
            cli,
            ["--config", str(tmp_path / "config.yaml"), "close-tunnel"],
            input="9\n2\n",
        )

    assert result.exit_code == 0, result.output
    service.close_tunnel.assert_called_once_with("456")
    assert "Model A" in result.output
    assert "http://127.0.0.1:5679/v1" in result.output
    assert "Enter 1-2" in result.output
    assert "456" in result.output


def test_close_tunnel_interactive_cancel_leaves_tunnels_alone(tmp_path: Path) -> None:
    """A cancelled picker performs no local or remote change."""
    config = MN5Config(remote_user="alice")
    with (
        patch("vec_inf.mn5.cli.load_config", return_value=config),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
        patch("vec_inf.mn5.cli._stdin_is_interactive", return_value=True),
    ):
        service = service_type.return_value
        service.config = config
        service.list_tunnels.return_value = [
            _tunnel_status("123", 5678),
            _tunnel_status("456", 5679),
        ]
        result = CliRunner().invoke(
            cli,
            ["--config", str(tmp_path / "config.yaml"), "close-tunnel"],
            input="q\n",
        )

    assert result.exit_code == 0, result.output
    service.close_tunnel.assert_not_called()
    assert "No tunnel closed." in result.output


def test_close_tunnel_without_tty_keeps_closing_all(tmp_path: Path) -> None:
    """Scripted cleanup retains the documented close-all behavior."""
    config = MN5Config(remote_user="alice")
    with (
        patch("vec_inf.mn5.cli.load_config", return_value=config),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
        patch("vec_inf.mn5.cli._stdin_is_interactive", return_value=False),
    ):
        service = service_type.return_value
        service.config = config
        service.list_tunnels.return_value = [
            _tunnel_status("123", 5678),
            _tunnel_status("456", 5679),
        ]
        service.close_tunnel.return_value = ["123", "456"]
        result = CliRunner().invoke(
            cli, ["--config", str(tmp_path / "config.yaml"), "close-tunnel"]
        )

    assert result.exit_code == 0, result.output
    service.close_tunnel.assert_called_once_with(None)
    assert "123, 456" in result.output


def test_close_tunnel_all_skips_the_picker(tmp_path: Path) -> None:
    """Explicit --all remains available for scripts and large cleanups."""
    config = MN5Config(remote_user="alice")
    with (
        patch("vec_inf.mn5.cli.load_config", return_value=config),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
    ):
        service = service_type.return_value
        service.config = config
        service.close_tunnel.return_value = ["123", "456"]
        result = CliRunner().invoke(
            cli,
            ["--config", str(tmp_path / "config.yaml"), "close-tunnel", "--all"],
        )

    assert result.exit_code == 0, result.output
    service.close_tunnel.assert_called_once_with(None)
    service.list_tunnels.assert_not_called()


def test_recent_lists_local_jobs_and_tunnel_endpoints(tmp_path: Path) -> None:
    """Recent provides job IDs and attach actions without querying Slurm."""
    config = MN5Config(remote_user="alice")
    jobs = [
        JobRecord(
            job_id="123",
            model_name="Model A",
            submitted_at="2026-08-12T10:15:00+00:00",
            remote_host=config.launch_target,
        ),
        JobRecord(
            job_id="456",
            model_name="Model B",
            submitted_at="2026-08-12T10:20:00+00:00",
            remote_host=config.launch_target,
        ),
    ]
    tunnel = TunnelStatus(
        job_id="123",
        model_name="Model A",
        local_port=5678,
        pid=4321,
        healthy=True,
        served_models=("Model A",),
    )
    with (
        patch("vec_inf.mn5.cli.load_config", return_value=config),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
    ):
        service = service_type.return_value
        service.config = config
        service.list_jobs.return_value = jobs
        service.list_tunnels.return_value = [tunnel]
        result = CliRunner().invoke(
            cli, ["--config", str(tmp_path / "config.yaml"), "recent"]
        )

    assert result.exit_code == 0, result.output
    assert "123" in result.output
    assert "456" in result.output
    assert "http://127.0.0.1:5678/v1" in result.output
    assert "attach 456" in result.output
    assert "close-tunnel" in result.output
    assert "close-tunnel 123" not in result.output
    assert "slurm-launcher job-show JOB_ID" in result.output


def test_setup_json_is_one_document(tmp_path: Path) -> None:
    """Machine-readable setup output is a single structured result."""
    config_path = tmp_path / "mn5.local.yaml"
    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(config_path),
            "--json",
            "setup",
            "--remote-user",
            "alice",
            "--no-sync",
            "--no-doctor",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["resolved"]["remote_user"] == "alice"
    assert payload["sync"] is None
    assert payload["doctor"] is None


def test_launch_requires_a_model_without_submitting(tmp_path: Path) -> None:
    """Catalog cutover never silently selects an expensive verified model."""
    config = MN5Config(remote_user="alice")
    with (
        patch("vec_inf.mn5.cli.load_config", return_value=config),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
    ):
        service = service_type.return_value
        service.config = config
        for extra in ([], ["--experimental"]):
            result = CliRunner().invoke(cli, ["launch", *extra])
            assert result.exit_code == 2
            assert "Choose a model explicitly" in result.output
        service.launch.assert_not_called()


def test_launch_honors_an_explicit_user_default() -> None:
    """A user can deliberately choose a default without changing catalog policy."""
    config = MN5Config(remote_user="alice", default_model="Candidate")
    with (
        patch("vec_inf.mn5.cli.load_config", return_value=config),
        patch("vec_inf.mn5.cli.MN5Service") as service_type,
    ):
        service = service_type.return_value
        service.config = config
        service.launch.return_value = JobRecord(
            job_id="123", model_name="Candidate", remote_host=config.launch_target
        )
        result = CliRunner().invoke(cli, ["launch", "--experimental"])
    assert result.exit_code == 0, result.output
    assert service.launch.call_args.args == ("Candidate",)
    assert service.launch.call_args.kwargs["experimental"] is True
