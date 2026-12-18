"""Exercise benchmark protocols, real child cleanup and Slurm script integration."""

import argparse
import importlib
import json
import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from vec_inf.benchmark.runtime import BenchmarkRun, build_command, collect_provenance
from vec_inf.benchmark.spec import BenchmarkSuite, validate_overrides
from vec_inf.client._slurm_script_generator import SlurmScriptGenerator
from vec_inf.mn5.benchmark import BenchmarkManager
from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.remote import CommandResult
from vec_inf.mn5.state import JobRecord, StateStore


def suite_payload():
    """Provide a small explicit protocol, including a separate warmup."""
    return {
        "name": "test",
        "repeats": 2,
        "case_timeout_seconds": 1,
        "ready_timeout_seconds": 1,
        "run_timeout_seconds": 10,
        "args": {
            "--dataset-name": "random",
            "--num-prompts": 2,
            "--max-concurrency": 1,
            "--random-input-len": 10,
            "--random-output-len": 4,
        },
        "warmup": {"name": "warmup", "args": {"--num-prompts": 1}},
        "cases": [{"name": "c1", "args": {}}],
    }


@pytest.mark.parametrize(
    "option", ["--base-url", "--model", "--result-dir", "--header", "--seed"]
)
def test_suite_rejects_managed_options(option):
    """User arguments cannot redirect a managed run or leak authentication."""
    payload = suite_payload()
    payload["args"][option] = "override"
    with pytest.raises(ValueError, match="managed or invalid"):
        BenchmarkSuite.model_validate(payload)


def test_suite_fingerprint_changes_with_sampling_and_requires_bounded_requests():
    """Agents can distinguish workload changes from serving changes."""
    payload = suite_payload()
    original = BenchmarkSuite.model_validate(payload).fingerprint()
    payload["args"]["--extra-body"] = {"chat_template_kwargs": {"thinking": True}}
    assert BenchmarkSuite.model_validate(payload).fingerprint() != original
    del payload["args"]["--num-prompts"]
    with pytest.raises(ValueError, match="positive integer"):
        BenchmarkSuite.model_validate(payload)


def test_trial_overrides_keep_false_flags_explicit():
    """Keep false overrides so they can suppress inherited flags."""
    overrides = {"vllm_args": {"--enable-prefix-caching": False}}
    assert validate_overrides(overrides) == overrides
    assert validate_overrides({"vllm_args": {"--enable-prefix-caching": None}})
    with pytest.raises(ValueError, match="Unsupported trial"):
        validate_overrides({"model_weights_dir_name": "other-checkpoint"})


def config_payload():
    """Represent a model whose profile alias differs from its checkpoint path."""
    return {
        "model_name": "profile-alias",
        "model_weights_parent_dir": "/weights",
        "model_weights_dir_name": "checkpoint",
        "slurm_job_id": "123",
        "engine_args": {
            "--tokenizer-mode": "deepseek_v41",
            "--trust-remote-code": True,
        },
    }


def test_command_uses_checkpoint_tokenizer_and_managed_measurement_boundaries(tmp_path):
    """An alias cannot cause downloads; readiness cannot warm a measured prompt."""
    command = build_command(
        config_payload(),
        {"--num-prompts": 2},
        base_url="http://head:1234",
        output=tmp_path,
        name="c1",
        seed=42,
    )
    assert command[:3] == ["vllm", "bench", "serve"]
    assert command[command.index("--model") + 1] == "/weights/checkpoint"
    assert command[command.index("--served-model-name") + 1] == "profile-alias"
    assert command[command.index("--ready-check-timeout-sec") + 1] == "0"
    assert command[command.index("--num-warmups") + 1] == "0"


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """Use real subprocesses, without vLLM, GPUs, Slurm or network listeners."""
    executable = tmp_path / "vllm"
    executable.write_text("""#!/usr/bin/env python3
import json,os,pathlib,sys,time
args=sys.argv[1:]
if any(arg.startswith("--help") for arg in args):
    print("--backend --endpoint --model --tokenizer --served-model-name --base-url "
          "--seed --num-warmups --ready-check-timeout-sec --percentile-metrics "
          "--metric-percentiles --save-result --save-detailed --result-dir "
          "--result-filename --tokenizer-mode --trust-remote-code --dataset-name "
          "--random-input-len --output-len --custom-output-len --skip-chat-template --dataset-path "
          "--num-prompts --max-concurrency --random-output-len --ignore-eos "
          "--random-range-ratio")
    sys.exit(0)
def value(key):return args[args.index(key)+1]
mode=os.environ.get("FAKE_BENCH_MODE", "ok")
if mode=="fail":sys.exit(9)
if mode=="hang":
    pathlib.Path(os.environ["CLIENT_PID_FILE"]).write_text(str(os.getpid()))
    time.sleep(30)
n=int(value("--num-prompts"))
path=pathlib.Path(value("--result-dir"))/value("--result-filename")
path.write_text(json.dumps({"completed":n if mode!="partial" else n-1,"failed":0,
 "duration":1,"output_throughput":n*4,"total_output_tokens":n*4,
 "input_lens":[10]*n,"output_lens":[3 if mode=="short" else 4]*n,
 "median_ttft_ms":10,"median_tpot_ms":2}))
""")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CLIENT_PID_FILE", str(tmp_path / "client.pid"))
    monkeypatch.setattr("vec_inf.benchmark.runtime.collect_provenance", lambda *_: {})
    monkeypatch.setattr("vec_inf.benchmark.runtime.http", lambda *_: "{}")
    request = tmp_path / "request.json"
    suite = BenchmarkSuite.model_validate(suite_payload())
    request.write_text(
        json.dumps(
            {
                "suite": suite.model_dump(),
                "suite_sha256": suite.fingerprint(),
                "run_id": "trial",
            }
        )
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps(config_payload()))
    pidfile = tmp_path / "server.pid"
    server = [
        sys.executable,
        "-c",
        f"import os,pathlib,time;pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()));time.sleep(30)",
    ]
    args = argparse.Namespace(
        request=str(request),
        config=str(config),
        output=str(tmp_path / "results"),
        base_url="http://unused",
        server=server,
    )
    return BenchmarkRun(args), tmp_path


def assert_server_stopped(path):
    """Verify the allocation retains no serving process after the suite exits."""
    pid = int((path / "server.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_runtime_runs_official_cli_excludes_warmup_and_cleans_up(fake_run):
    """Exercise the complete parent/client lifecycle with real processes."""
    run, path = fake_run
    assert run.execute() == 0
    summary = json.loads((path / "results/summary.json").read_text())
    assert summary["state"] == "completed"
    assert summary["eligible_for_comparison"] is True
    assert summary["job_id"] == "123"
    assert summary["results"][0]["completed"] == 4
    assert summary["results"][0]["runs"] == 2
    assert len(summary["cases"]) == 3
    seeds = [row["seed"] for row in summary["cases"]]
    assert len(set(seeds)) == 3
    assert_server_stopped(path)


@pytest.mark.parametrize("mode", ["fail", "partial", "hang"])
def test_runtime_rejects_errors_missing_requests_and_timeouts(
    fake_run, monkeypatch, mode
):
    """A CLI exit of zero alone cannot turn partial work into a successful trial."""
    run, path = fake_run
    monkeypatch.setenv("FAKE_BENCH_MODE", mode)
    assert run.execute() == 1
    summary = json.loads((path / "results/summary.json").read_text())
    assert summary["state"] == "failed"
    assert summary["eligible_for_comparison"] is False
    assert summary["error"]
    assert_server_stopped(path)
    if mode == "hang":
        with pytest.raises(ProcessLookupError):
            os.kill(int((path / "client.pid").read_text()), 0)


def test_required_cache_reset_cannot_silently_fall_back(fake_run, monkeypatch):
    """A frontend without reset support cannot satisfy a cold-cache protocol."""
    run, path = fake_run
    run.suite["reset_prefix_cache"] = True

    def response(_base, _route, method="GET"):
        if method == "POST":
            raise OSError("404 reset unsupported")
        return "{}"

    monkeypatch.setattr("vec_inf.benchmark.runtime.http", response)
    assert run.execute() == 1
    summary = json.loads((path / "results/summary.json").read_text())
    assert "reset unsupported" in summary["error"]
    # The server is still owned and stopped even when no measured case starts.
    assert run.server.poll() is not None


def test_unsupported_benchmark_flags_fail_before_starting_server(fake_run):
    """Version mismatches should not waste a model load on an invalid CLI."""
    run, path = fake_run
    run.suite["args"]["--made-up-option"] = "value"
    assert run.execute() == 1
    assert "does not support --made-up-option" in run.state["error"]
    assert not (path / "server.pid").exists()
    assert run.server is None


def test_short_outputs_cannot_win_fixed_token_comparisons(fake_run, monkeypatch):
    """A successful response with fewer tokens invalidates a fixed-length trial."""
    run, _ = fake_run
    run.suite["args"].update({"--ignore-eos": True, "--random-range-ratio": 0})
    monkeypatch.setenv("FAKE_BENCH_MODE", "short")
    assert run.execute() == 1
    assert "Fixed output-token budget was not met" in run.state["error"]
    assert run.server.poll() is not None


@pytest.mark.parametrize("nodes,container", [(1, False), (1, True), (2, True)])
def test_generated_benchmark_reuses_server_args_without_a_second_client_step(
    tmp_path, nodes, container
):
    """Validate shell syntax for venv, single-container and Ray-container paths."""
    params = {
        **config_payload(),
        "model_weights_parent_dir": "/weights",
        "src_dir": "/src",
        "num_nodes": nodes,
        "gpus_per_node": 4,
        "cpus_per_task": 80,
        "venv": "singularity" if container else "/venv",
        "work_dir": str(tmp_path),
        "log_dir": str(tmp_path),
        "env": {"CUSTOM_FLAG": "1"},
        "engine": "vllm",
        "engine_args": {"--max-num-seqs": 16},
    }
    serve = SlurmScriptGenerator(params)._generate_script_content()
    params["benchmark"] = {
        "run_dir": str(tmp_path),
        "runner_path": "/work/runtime.py",
        "request_path": "/work/request.json",
        "config_path": "/work/config.json",
        "results_dir": "/work/results",
    }
    benchmark = SlurmScriptGenerator(params)._generate_script_content()
    assert "--max-num-seqs 16" in serve and "--max-num-seqs 16" in benchmark
    assert "python3 /work/runtime.py" in benchmark
    assert "--overlap" not in benchmark
    assert "trap benchmark_cleanup EXIT" in benchmark
    if nodes > 1:
        head = benchmark.split("<<'VEC_INF_HEAD_SCRIPT'", 1)[1].split(
            "\nVEC_INF_HEAD_SCRIPT", 1
        )[0]
        assert "runtime.py" in head
        assert benchmark.count("srun --nodes=1 --ntasks=1 -w") == serve.count(
            "srun --nodes=1 --ntasks=1 -w"
        )
    process = subprocess.run(
        ["bash", "-n"], input=benchmark, text=True, capture_output=True, check=False
    )
    assert process.returncode == 0, process.stderr


def test_scheduler_failure_overrides_stale_runtime_success(tmp_path):
    """Do not promote a run if the Slurm allocation failed during teardown."""
    config = MN5Config(remote_user="alice")
    remote, repository, jobs = Mock(), Mock(), Mock()
    manager = BenchmarkManager(config, remote, StateStore(tmp_path), repository, jobs)
    manager.state.save(
        JobRecord(
            job_id="123", model_name="Model", remote_host="acc", remote_log_dir="/run"
        )
    )
    jobs.slurm_state.return_value = ("OUT_OF_MEMORY", "oom")
    remote.script.return_value = CommandResult(
        (), 0, json.dumps({"state": "completed", "results": []}), ""
    )
    payload = manager.results("123")
    assert payload["job"]["state"] == "failed"
    assert payload["summary"]["eligible_for_comparison"] is False


@pytest.mark.parametrize(
    "arguments",
    [
        {"--random-output-len": -1},
        {"--random-input-len": True},
        {"--random-prefix-len": -1},
        {"--request-rate": 0},
        {"--max-concurrency": 3},
        {"--random-range-ratio": 1},
        {"--random-range-ratio": {"input": 0}},
        {"--ignore-eos": False},
        {"--ignore-eos": "false"},
        {"--extra-body": {"stream": False}},
        {"--extra-body": {"max_completion_tokens": 1}},
        {"--extra-body": {"chat_template_kwargs": {"thinking": "false"}}},
        {
            "--extra-body": {
                "chat_template_kwargs": {"thinking": False, "enable_thinking": True}
            }
        },
        {"--temperature": 0, "--extra-body": {"temperature": 1}},
    ],
)
def test_invalid_workloads_cannot_silently_change_measurements(arguments):
    """Reject workloads that would measure a different protocol than requested."""
    payload = suite_payload()
    payload["args"].update(arguments)
    with pytest.raises(ValueError):
        BenchmarkSuite.model_validate(payload)


def test_case_override_cannot_discard_required_custom_chat_formatting():
    """Keep raw custom prompts for server-side chat formatting."""
    payload = suite_payload()
    payload["args"].update(
        {
            "--dataset-name": "custom",
            "--dataset-path": "/work/prompts.jsonl",
            "--skip-chat-template": True,
            "--custom-output-len": -1,
        }
    )
    suite = BenchmarkSuite.model_validate(payload)
    assert suite.args["--custom-output-len"] == -1
    payload["cases"][0]["args"]["--skip-chat-template"] = False
    with pytest.raises(ValueError, match="double formatting"):
        BenchmarkSuite.model_validate(payload)


@pytest.mark.parametrize(
    "family,template",
    [
        ("GLM-5.3", {"thinking": False}),
        ("GLM-5.3", {"reasoning_effort": "none"}),
        ("NVIDIA-Nemotron-3", {"thinking": False}),
        ("DeepSeek-V4.1", {"reasoning_effort": 101}),
        ("Mistral-5", {"reasoning_effort": "high"}),
    ],
)
def test_known_models_reject_ignored_or_invalid_reasoning_settings(family, template):
    """Reject model-specific switches that silently select another reasoning mode."""
    payload = suite_payload()
    payload["args"]["--extra-body"] = {"chat_template_kwargs": template}
    suite = BenchmarkSuite.model_validate(payload)
    with pytest.raises(ValueError):
        suite.validate_for_model(
            {"time": "02:00:00", "model_family": family, "engine_args": {}}
        )


def test_mistral5_accepts_top_level_reasoning_effort_and_rejects_invalid_values():
    """Accept top-level Mistral-5 reasoning_effort in low/high/max only."""
    payload = suite_payload()
    payload["args"]["--extra-body"] = {"reasoning_effort": "low"}
    suite = BenchmarkSuite.model_validate(payload)
    suite.validate_for_model(
        {"time": "02:00:00", "model_family": "Mistral-5", "engine_args": {}}
    )
    payload["args"]["--extra-body"] = {"reasoning_effort": "none"}
    suite = BenchmarkSuite.model_validate(payload)
    with pytest.raises(ValueError, match="low, high or max"):
        suite.validate_for_model(
            {"time": "02:00:00", "model_family": "Mistral-5", "engine_args": {}}
        )


def test_provenance_hashes_mistral_consolidated_metadata(tmp_path, monkeypatch):
    """Hash params.json and tekken.json for Mistral consolidated checkpoints."""
    monkeypatch.setattr(
        "vec_inf.benchmark.runtime.subprocess.run",
        Mock(return_value=Mock(stdout="", stderr="")),
    )
    model_dir = tmp_path / "NemoChonk-Nano-95B-A7B-Preview"
    model_dir.mkdir()
    (model_dir / "params.json").write_text('{"vocab_size":262144}\n')
    (model_dir / "tekken.json").write_text('{"version":15}\n')
    config = {
        "model_name": "NemoChonk-Nano-95B-A7B-Preview",
        "model_weights_parent_dir": str(tmp_path),
        "model_weights_dir_name": "NemoChonk-Nano-95B-A7B-Preview",
    }
    provenance = collect_provenance(config, {"suite": suite_payload()})
    assert set(provenance["checkpoint_metadata_sha256"]) == {
        "params.json",
        "tekken.json",
    }


def test_context_check_uses_generic_length_override_and_prefix():
    """Apply vLLM's generic-length precedence when checking the context budget."""
    payload = suite_payload()
    payload["args"].update(
        {"--input-len": 100, "--output-len": 50, "--random-prefix-len": 10}
    )
    suite = BenchmarkSuite.model_validate(payload)
    config = {"time": "02:00:00", "engine_args": {"--max-model-len": 159}}
    with pytest.raises(ValueError, match="exceeds --max-model-len"):
        suite.validate_for_model(config)
    config["engine_args"]["--max-model-len"] = 160
    suite.validate_for_model(config)


def test_timeout_checks_reserve_time_for_allocation_teardown():
    """Reject unreachable phase deadlines and allocations shorter than the run."""
    payload = suite_payload()
    payload["case_timeout_seconds"] = 11
    with pytest.raises(ValueError, match="cannot exceed"):
        BenchmarkSuite.model_validate(payload)
    payload["case_timeout_seconds"] = 1
    suite = BenchmarkSuite.model_validate(payload)
    with pytest.raises(ValueError, match="Slurm time limit"):
        suite.validate_for_model({"time": "00:00:10", "engine_args": {}})


@pytest.mark.parametrize(
    "arguments,successful",
    [
        ({}, False),  # vLLM forces ignore_eos even when the flag was omitted.
        ({"--random-range-ratio": {"input": 0.5, "output": 0}}, False),
        ({"--random-range-ratio": {"input": 0, "output": 0.5}}, True),
        (
            {"--output-len": 3},
            True,
        ),  # General length overrides dataset-specific length.
    ],
)
def test_output_budget_checks_follow_official_length_semantics(
    fake_run, monkeypatch, arguments, successful
):
    """Check real result acceptance for EOS, independent ranges, and length aliases."""
    run, _ = fake_run
    run.suite["args"].update(arguments)
    monkeypatch.setenv("FAKE_BENCH_MODE", "short")
    assert run.execute() == (0 if successful else 1)
    assert run.state["state"] == ("completed" if successful else "failed")
    if not successful:
        assert "Fixed output-token budget" in run.state["error"]


def test_missing_custom_dataset_fails_before_model_start(fake_run):
    """Reject a missing dataset without starting the expensive server."""
    run, path = fake_run
    run.suite["args"].update(
        {
            "--dataset-name": "custom",
            "--dataset-path": str(path / "missing.jsonl"),
            "--skip-chat-template": True,
        }
    )
    assert run.execute() == 1
    assert "Custom dataset file does not exist" in run.state["error"]
    assert run.server is None


def test_missing_custom_dependency_fails_before_model_start(fake_run, monkeypatch):
    """CLI help can work while a dataset's optional dependencies are missing."""
    run, path = fake_run
    dataset = path / "prompts.jsonl"
    dataset.write_text('{"prompt":"hello"}\n')
    run.suite["args"].update(
        {
            "--dataset-name": "custom",
            "--dataset-path": str(dataset),
            "--skip-chat-template": True,
        }
    )
    original_import = importlib.import_module

    def without_pandas(name, package=None):
        if name == "pandas":
            raise ModuleNotFoundError("No module named 'pandas'")
        return original_import(name, package)

    monkeypatch.setattr(importlib, "import_module", without_pandas)
    assert run.execute() == 1
    assert "Custom datasets require pandas" in run.state["error"]
    assert run.server is None
    assert not (path / "server.pid").exists()
    assert run.state["cases"] == []


@pytest.mark.parametrize("ignore_eos", [False, True])
def test_custom_natural_eos_is_distinct_from_fixed_output_budget(
    fake_run, monkeypatch, ignore_eos
):
    """Allow early EOS only when the custom protocol does not require fixed output."""
    run, path = fake_run
    dataset = path / "prompts.jsonl"
    dataset.write_text('{"prompt":"hello"}\n{"prompt":"world"}\n')
    monkeypatch.setitem(sys.modules, "pandas", Mock())
    run.suite["args"].update(
        {
            "--dataset-name": "custom",
            "--dataset-path": str(dataset),
            "--skip-chat-template": True,
            "--custom-output-len": 4,
            "--ignore-eos": ignore_eos,
        }
    )
    monkeypatch.setenv("FAKE_BENCH_MODE", "short")
    assert run.execute() == (1 if ignore_eos else 0)
    assert run.state["state"] == ("failed" if ignore_eos else "completed")
    if ignore_eos:
        assert "Fixed output-token budget" in run.state["error"]
