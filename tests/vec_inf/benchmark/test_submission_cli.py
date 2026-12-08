"""Check profile resolution, immutable staging and the user/agent command surface."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner

from vec_inf.benchmark.spec import BenchmarkSuite
from vec_inf.benchmark.submit import submit
from vec_inf.client.config import ModelConfig
from vec_inf.mn5.cli import cli


def request_payload(tmp_path):
    """Describe one explicitly bounded candidate."""
    return {
        "model_name": "test-profile",
        "run_id": "unique-trial",
        "account": "test",
        "work_dir": str(tmp_path),
        "dry_run": True,
        "suite": {
            "name": "test",
            "repeats": 1,
            "args": {
                "--dataset-name": "random",
                "--num-prompts": 2,
                "--max-concurrency": 1,
                "--random-input-len": 32,
                "--random-output-len": 16,
            },
            "cases": [{"name": "c1", "args": {}}],
        },
        "overrides": {
            "vllm_args": {
                "--max-num-batched-tokens": 8192,
                "--enable-prefix-caching": None,
                "--speculative-config": {
                    "method": "dspark",
                    "num_speculative_tokens": 3,
                },
            },
            "env": {"TRIAL": "1"},
        },
    }


def model(tmp_path):
    """Use the real resolver and resource validation with a temporary catalog."""
    return ModelConfig(
        model_name="test-profile",
        model_family="test",
        model_type="LLM",
        vocab_size=1000,
        num_nodes=2,
        gpus_per_node=4,
        model_weights_parent_dir=Path("/weights"),
        model_weights_dir_name="checkpoint",
        log_dir=tmp_path / "logs",
        venv="singularity",
        image_path="/image.sif",
        env={"KEEP": "1"},
        vllm_args={
            "--tensor-parallel-size": 8,
            "--pipeline-parallel-size": 1,
            "--max-num-batched-tokens": 4096,
            "--enable-prefix-caching": True,
        },
    )


def test_dry_run_reuses_real_profile_resolution_without_submission(tmp_path):
    """A trial preserves defaults and the catalog but changes selected parameters."""
    original = model(tmp_path)
    before = original.model_dump()
    with (
        patch("vec_inf.client._helper.utils.load_config", return_value=[original]),
        patch("vec_inf.benchmark.submit.subprocess.run") as process,
    ):
        result = submit(request_payload(tmp_path))
    process.assert_not_called()
    assert result["submitted"] is False
    assert result["config"]["engine_args"]["--max-num-batched-tokens"] == 8192
    assert "--enable-prefix-caching" not in result["config"]["engine_args"]
    assert result["config"]["env"] == {"KEEP": "1", "TRIAL": "1"}
    assert (
        json.loads(result["config"]["engine_args"]["--speculative-config"])["method"]
        == "dspark"
    )
    assert original.model_dump() == before
    assert not (tmp_path / "benchmarks/unique-trial").exists()


def test_inputs_exist_before_sbatch_and_runner_is_staged(tmp_path):
    """An immediately starting job cannot race creation of its request/config."""
    payload = request_payload(tmp_path)
    payload["dry_run"] = False
    root = tmp_path / "benchmarks/unique-trial"

    def sbatch(command, **_kwargs):
        assert command == ["sbatch", "--parsable", str(root / "benchmark.sbatch")]
        assert json.loads((root / "request.json").read_text())["suite_sha256"]
        assert (
            json.loads((root / "serving-config.json").read_text())["benchmark"][
                "run_id"
            ]
            == "unique-trial"
        )
        assert (root / "runtime.py").is_file()
        return Mock(returncode=0, stdout="123;cluster\n", stderr="")

    with (
        patch(
            "vec_inf.client._helper.utils.load_config", return_value=[model(tmp_path)]
        ),
        patch("vec_inf.benchmark.submit.subprocess.run", side_effect=sbatch),
    ):
        result = submit(payload)
    assert result["job_id"] == "123"
    assert (root / "submission.json").is_file()


def cli_config(tmp_path):
    """Keep CLI tests independent from the user's MN5 settings."""
    path = tmp_path / "mn5.local.yaml"
    path.write_text("remote_user: alice\n")
    return path


def test_cli_json_submission_never_launches_a_tunnel(tmp_path):
    """Autonomous callers receive only the small structured submission response."""
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps(request_payload(tmp_path)["suite"]))
    result_data = {
        "job_id": "123",
        "model_name": "test-profile",
        "run_id": "trial",
        "suite_sha256": "abc",
        "results_dir": "/results",
    }
    with patch("vec_inf.mn5.cli.MN5Service") as service:
        service.return_value.benchmark.return_value = result_data
        result = CliRunner().invoke(
            cli,
            [
                "--config",
                str(cli_config(tmp_path)),
                "--json",
                "bench",
                "run",
                "test-profile",
                "--suite",
                str(suite),
            ],
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == result_data
    service.return_value.launch.assert_not_called()
    service.return_value.attach.assert_not_called()
    service.return_value.benchmarks.wait.assert_not_called()
    assert isinstance(service.return_value.benchmark.call_args.args[1], BenchmarkSuite)


def test_invalid_suite_fails_before_contacting_mn5(tmp_path):
    """A typo cannot trigger synchronization or an unexpected resource allocation."""
    suite = tmp_path / "suite.json"
    suite.write_text('{"name":"test","cases":[]}')
    with patch("vec_inf.mn5.cli.MN5Service") as service:
        result = CliRunner().invoke(
            cli,
            [
                "--config",
                str(cli_config(tmp_path)),
                "bench",
                "run",
                "test-profile",
                "--suite",
                str(suite),
            ],
        )
    assert result.exit_code != 0
    service.assert_not_called()


def test_slurm_budget_override_is_checked_before_submission(tmp_path):
    """Reject a shortened allocation before sbatch or immutable staging."""
    payload = request_payload(tmp_path)
    payload["dry_run"] = False
    payload["overrides"]["time"] = "00:30:00"
    with (
        patch(
            "vec_inf.client._helper.utils.load_config", return_value=[model(tmp_path)]
        ),
        patch("vec_inf.benchmark.submit.subprocess.run") as process,
        pytest.raises(ValueError, match="Slurm time limit"),
    ):
        submit(payload)
    process.assert_not_called()
    assert not (tmp_path / "benchmarks/unique-trial").exists()
