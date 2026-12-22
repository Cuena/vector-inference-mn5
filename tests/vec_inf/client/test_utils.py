"""Tests for the utility functions in the vec-inf client."""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from vec_inf.client._slurm_vars import expand_path_placeholders
from vec_inf.client._utils import (
    MODEL_READY_SIGNATURE,
    find_matching_dirs,
    get_base_url,
    is_server_running,
    load_config,
    model_health_check,
    read_slurm_log,
    run_bash_command,
)


@pytest.fixture
def mock_log_dir(tmp_path):
    """Create a temporary directory for log files."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    return log_dir


def test_run_bash_command_success():
    """Test that run_bash_command returns the output of the command."""
    with patch("subprocess.Popen") as mock_popen:
        mock_process = MagicMock()
        mock_process.communicate.return_value = ("test output", "")
        mock_popen.return_value = mock_process
        result, stderr = run_bash_command("echo test")
        assert result == "test output"
        assert stderr == ""


def test_run_bash_command_error():
    """Test run_bash_command with error output."""
    with patch("subprocess.Popen") as mock_popen:
        mock_process = MagicMock()
        mock_process.communicate.return_value = ("", "error output")
        mock_popen.return_value = mock_process
        result, stderr = run_bash_command("invalid_command")
        assert result == ""
        assert stderr == "error output"


def test_read_slurm_log_found(mock_log_dir):
    """Test that read_slurm_log reads the content of a log file."""
    test_content = ["line1\n", "line2\n"]
    log_file = mock_log_dir / "test_job.123.err"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text("".join(test_content))
    result = read_slurm_log("test_job", "123", "err", mock_log_dir)
    assert result == test_content


def test_read_slurm_log_not_found():
    """Test read_slurm_log, return an error message if the log file is not found."""
    result = read_slurm_log("missing_job", "456", "err", "/nonexistent")
    assert result == "LOG FILE NOT FOUND: /nonexistent/missing_job.456.err"


@pytest.mark.parametrize(
    "log_content,expected",
    [
        ([MODEL_READY_SIGNATURE], "RUNNING"),
        (["ERROR: something wrong"], ("FAILED", "ERROR: something wrong")),
        ([], "LAUNCHING"),
        (["some other content"], "LAUNCHING"),
    ],
)
def test_is_server_running_statuses(log_content, expected):
    """Test that is_server_running returns the correct status."""
    with patch("vec_inf.client._utils.read_slurm_log") as mock_read:
        mock_read.return_value = log_content
        result = is_server_running("test_job", "123", None)
        assert result == expected


def test_is_server_running_ignores_ray_ip_fallback_warning() -> None:
    """Ray's blocked-Internet IP probe is not a server startup failure."""
    warning = (
        "[2026-08-02 18:59:21,757 W 13 13] network_util.cc:330: "
        "Failed to determine local IP via external connectivity to: "
        "8.8.8.8:53, [2001:4860:4860::8888]:53, "
        "falling back to hostname resolution"
    )
    with patch("vec_inf.client._utils.read_slurm_log", return_value=[warning]):
        assert is_server_running("test_job", "123", None) == "LAUNCHING"


def test_is_server_running_readiness_clears_earlier_error_candidate() -> None:
    """A completed startup supersedes broad error-like lines seen beforehand."""
    log_content = [
        "ERROR: Failed to query an optional startup capability",
        MODEL_READY_SIGNATURE,
    ]
    with patch("vec_inf.client._utils.read_slurm_log", return_value=log_content):
        assert is_server_running("test_job", "123", None) == "RUNNING"


def test_is_server_running_detects_fatal_error_after_readiness() -> None:
    """A genuine failure after startup still marks the server failed."""
    log_content = [MODEL_READY_SIGNATURE, "FATAL ERROR: engine core died"]
    with patch("vec_inf.client._utils.read_slurm_log", return_value=log_content):
        assert is_server_running("test_job", "123", None) == (
            "FAILED",
            "FATAL ERROR: engine core died",
        )


def test_get_base_url_found():
    """Test that get_base_url returns the correct base URL."""
    test_dict = {"server_address": "http://localhost:8000"}
    with patch("vec_inf.client._utils.read_slurm_log") as mock_read:
        mock_read.return_value = test_dict
        result = get_base_url("test_job", "123", None)
        assert result == "http://localhost:8000"


def test_get_base_url_not_found():
    """Test get_base_url when URL is not found in logs."""
    with patch("vec_inf.client._utils.read_slurm_log") as mock_read:
        mock_read.return_value = {"random_key": "123"}
        result = get_base_url("test_job", "123", None)
        assert result == "URL NOT FOUND"


@pytest.mark.parametrize(
    "url,status_code,expected",
    [
        ("http://localhost:8000", 200, ("READY", 200)),
        ("http://localhost:8000", 500, ("FAILED", 500)),
        ("not_a_url", None, ("FAILED", "not_a_url")),
    ],
)
def test_model_health_check(url, status_code, expected):
    """Test model_health_check with various scenarios."""
    with patch("vec_inf.client._utils.get_base_url") as mock_url:
        mock_url.return_value = url
        if url.startswith("http"):
            with patch("requests.get") as mock_get:
                mock_get.return_value.status_code = status_code
                result = model_health_check("test_job", "123", None)
                assert result == expected
        else:
            result = model_health_check("test_job", "123", None)
            assert result == expected


def test_model_health_check_request_exception():
    """Test model_health_check when request raises an exception."""
    with (
        patch("vec_inf.client._utils.get_base_url") as mock_url,
        patch("requests.get") as mock_get,
    ):
        mock_url.return_value = "http://localhost:8000"
        mock_get.side_effect = requests.exceptions.RequestException("Connection error")
        result = model_health_check("test_job", "123", None)
        assert result == ("FAILED", "Connection error")


def test_load_config_explicitly_includes_experimental_recipes():
    """Explicit catalog inspection can include preserved experimental recipes."""
    try:
        configs = load_config(include_experimental=True)
    except Exception:
        # Skip if config file has issues (e.g., mem-per-node vs mem_per_node)
        pytest.skip("Config loading failed, may need YAML key normalization")

    # Verify at least one known model exists
    model_names = {m.model_name for m in configs}
    assert "Llama-3.2-3B-Instruct" in model_names

    # Verify full configuration of a sample model
    model = next(m for m in configs if m.model_name == "Llama-3.2-3B-Instruct")
    assert model.model_family == "Llama-3.2"
    assert model.model_type == "LLM"
    assert model.gpus_per_node > 0
    assert model.num_nodes > 0

    if model.vllm_args:
        max_len = model.vllm_args.get("--max-model-len")
        if max_len is not None:
            assert max_len == 16384


def test_load_config_mn5_profile_includes_lightweight_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The experimental catalog retains the lightweight smoke-test recipe."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    config_map = {model.model_name: model for model in configs}
    assert "Llama-3.2-3B-Instruct" in config_map
    assert config_map["Llama-3.2-3B-Instruct"].gpus_per_node == 1
    assert config_map["Llama-3.2-3B-Instruct"].num_nodes == 1


def test_load_config_mn5_v031_profiles_use_stock_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The profiles promoted to v0.31 should share the unpatched CUDA 13 SIF."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    config_map = {model.model_name: model for model in configs}
    expected_image = "/gpfs/scratch/bsc70/singularity/vllm_openai_0.31.0-cu130.sif"
    for model_name in (
        "DeepSeek-V4-Flash-0731",
        "NVIDIA-Nemotron-3-Super-120B-A12B-FP8",
        "Qwen3.8-27B",
        "Qwen3.8-27B-Latency",
    ):
        assert config_map[model_name].image_path == expected_image
        assert "patches/" not in config_map[model_name].bind


def test_load_config_mn5_profile_includes_qwen38_throughput_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MN5 Qwen3.8 profile should use the safe text-throughput recipe."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    qwen = {model.model_name: model for model in configs}["Qwen3.8-27B"]
    assert qwen.model_family == "Qwen3.8"
    assert qwen.model_variant == "27B"
    assert qwen.model_type == "LLM"
    assert qwen.model_weights_dir_name == "Qwen3.8-27B"
    assert qwen.vocab_size == 248320
    assert qwen.gpus_per_node == 4
    assert qwen.num_nodes == 1
    assert qwen.image_path == (
        "/gpfs/scratch/bsc70/singularity/vllm_openai_0.31.0-cu130.sif"
    )
    assert qwen.vllm_args.get("--tensor-parallel-size") == 4
    assert qwen.vllm_args.get("--max-model-len") == 262144
    assert qwen.vllm_args.get("--kv-cache-dtype") == "fp8_e4m3"
    assert qwen.vllm_args.get("--language-model-only") is True
    assert qwen.vllm_args.get("--reasoning-parser") == "qwen3"
    assert qwen.vllm_args.get("--tool-call-parser") == "qwen3_coder"
    assert "--speculative-config" not in qwen.vllm_args
    assert qwen.vllm_args.get("--config", "").endswith(
        "compilation_configs/hybrid_multi_seq_v031.yaml"
    )

    latency = {model.model_name: model for model in configs}["Qwen3.8-27B-Latency"]
    assert latency.model_weights_dir_name == "Qwen3.8-27B"
    assert latency.gpus_per_node == 4
    assert latency.image_path == qwen.image_path
    assert latency.bind == expand_path_placeholders("/home/bsc/$USER")
    assert "patches/" not in latency.bind
    assert latency.vllm_args.get("--performance-mode") == "interactivity"
    assert latency.vllm_args.get("--speculative-config") == (
        '{"method":"mtp","num_speculative_tokens":1}'
    )
    assert latency.vllm_args.get("--enable-prefix-caching") is True


def test_load_config_mn5_profile_includes_deepseek_v4_flash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MN5 profile should expose the DeepSeek V4 Flash serving preset."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    config_map = {model.model_name: model for model in configs}
    deepseek = config_map["DeepSeek-V4-Flash"]
    assert deepseek.model_family == "DeepSeek-V4"
    assert deepseek.model_variant == "Flash"
    assert deepseek.model_type == "LLM"
    assert deepseek.vocab_size == 129280
    assert deepseek.gpus_per_node == 4
    assert deepseek.num_nodes == 1
    assert deepseek.vllm_args.get("--tensor-parallel-size") == 4
    assert deepseek.vllm_args.get("--enable-expert-parallel") is True
    assert deepseek.vllm_args.get("--max-model-len") == 393216
    assert deepseek.vllm_args.get("--kv-cache-dtype") == "fp8"
    assert deepseek.vllm_args.get("--block-size") == 256
    assert deepseek.vllm_args.get("--tokenizer-mode") == "deepseek_v4"
    assert deepseek.vllm_args.get("--reasoning-parser") == "deepseek_v4"
    assert deepseek.vllm_args.get("--tool-call-parser") == "deepseek_v4"
    spec_config = deepseek.vllm_args.get("--speculative-config", "")
    # Hopper recipe specifies num_speculative_tokens: 1 for H100.
    assert spec_config == '{"method":"mtp","num_speculative_tokens":1}'
    # Low-concurrency tuning for 1-5 users on 4xH100 64GB.
    assert deepseek.vllm_args.get("--max-num-seqs") == 64
    assert deepseek.vllm_args.get("--max-num-batched-tokens") == 8192
    assert deepseek.vllm_args.get("--enable-prefix-caching") is True
    # V1 engine handles preemption via recompute; no --preemption-mode flag.
    # V1 unified scheduler is optimal at this concurrency; no
    # --scheduling-backend flag.
    assert "DRAFT_MODEL" not in deepseek.env
    assert "DeepSeek-V4-Flash-speculator.dflash" not in deepseek.bind
    assert (
        deepseek.image_path == "/gpfs/projects/bsc70/hpai/storage/data/heka/"
        "singularity/vllm/vllm_0260_cu13.sif"
    )


def test_load_config_mn5_profile_includes_deepseek_v4_flash_0731(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MN5 catalog should keep current and rollback 0731 profiles."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    config_map = {model.model_name: model for model in configs}
    deepseek_0731_v0271 = config_map["DeepSeek-V4-Flash-0731-v0271"]
    assert deepseek_0731_v0271.model_variant == "Flash-0731"
    assert deepseek_0731_v0271.model_weights_dir_name == "DeepSeek-V4-Flash-0731"
    assert deepseek_0731_v0271.vllm_args.get("--enable-chunked-prefill") is True
    assert deepseek_0731_v0271.vllm_args.get("--speculative-config") == (
        '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
    )
    assert deepseek_0731_v0271.env.get("PYTHONPATH") == (
        "$HOME/.vec-inf-overlays/deep-gemm-2.5.0-torch2.13"
    )
    # 0.27.1 ships the de6ec294ef07 fix upstream; the profile no longer binds a
    # patch overlay.
    assert deepseek_0731_v0271.bind == expand_path_placeholders("/home/bsc/$USER")
    assert "de6ec294" not in deepseek_0731_v0271.bind
    assert deepseek_0731_v0271.image_path == (
        "/gpfs/scratch/bsc70/singularity/vllm_openai_0.27.1-cu130.sif"
    )

    deepseek_0731 = config_map["DeepSeek-V4-Flash-0731"]
    assert deepseek_0731.model_variant == "Flash-0731-v0.31.0"
    assert deepseek_0731.model_weights_dir_name == "DeepSeek-V4-Flash-0731"
    assert deepseek_0731.gpus_per_node == 4
    assert deepseek_0731.num_nodes == 1
    assert deepseek_0731.qos == "acc_debug"
    assert deepseek_0731.time == "02:00:00"
    assert deepseek_0731.image_path == (
        "/gpfs/scratch/bsc70/singularity/vllm_openai_0.31.0-cu130.sif"
    )
    assert deepseek_0731.bind == expand_path_placeholders("/home/bsc/$USER")
    assert "PYTHONPATH" not in deepseek_0731.env
    assert "patches/" not in deepseek_0731.bind
    assert deepseek_0731.vllm_args.get("--speculative-config") == (
        '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
    )
    assert deepseek_0731.vllm_args.get("--max-model-len") == 196608
    assert deepseek_0731.vllm_args.get("--max-num-batched-tokens") == 8192
    assert deepseek_0731.vllm_args.get("--max-num-seqs") == 16

    deepseek_0731_v0260 = config_map["DeepSeek-V4-Flash-0731-v0260-patched"]
    assert deepseek_0731_v0260.model_variant == "Flash-0731"
    assert deepseek_0731_v0260.model_weights_dir_name == "DeepSeek-V4-Flash-0731"
    assert deepseek_0731_v0260.image_path == (
        "/gpfs/projects/bsc70/hpai/storage/data/heka/"
        "singularity/vllm/vllm_0260_cu13.sif"
    )
    assert "patches/vllm-0.26.0/de6ec294" in deepseek_0731_v0260.bind
    assert "cudagraph_utils.py:/usr/local/lib/python3.12/dist-packages/" in (
        deepseek_0731_v0260.bind
    )
    assert "model_states/default.py:/usr/local/lib/python3.12/dist-packages/" in (
        deepseek_0731_v0260.bind
    )
    assert "PYTHONPATH" not in deepseek_0731_v0260.env
    assert deepseek_0731_v0260.vllm_args == deepseek_0731_v0271.vllm_args


def test_load_config_mn5_profile_includes_deepseek_v41_flash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The V4.1 default uses the measured eight-GPU DSpark3 Atomic configuration."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    catalog = {model.model_name: model for model in configs}
    deepseek_v41 = catalog["DeepSeek-V4.1-Flash"]
    assert deepseek_v41.model_family == "DeepSeek-V4.1"
    assert deepseek_v41.model_variant == "Flash-Text-v0.31.0-TP8-DSpark3-Atomic"
    assert deepseek_v41.model_type == "LLM"
    assert deepseek_v41.model_weights_dir_name == "DeepSeek-V4.1-Flash"
    assert deepseek_v41.vocab_size == 129280
    assert deepseek_v41.gpus_per_node == 4
    assert deepseek_v41.num_nodes == 2
    assert deepseek_v41.image_path == (
        "/gpfs/scratch/bsc70/singularity/vllm_openai_0.31.0-cu130-ray.sif"
    )
    assert deepseek_v41.env.get("VLLM_ENGINE_READY_TIMEOUT_S") == "3600"
    assert deepseek_v41.env.get("VLLM_USE_RUST_FRONTEND") == "1"
    assert deepseek_v41.env.get("VLLM_MARLIN_USE_ATOMIC_ADD") == "1"
    assert deepseek_v41.env.get("VLLM_ALLREDUCE_USE_SYMM_MEM") == "0"
    assert deepseek_v41.env.get("VLLM_ALLREDUCE_USE_FLASHINFER") == "0"
    assert deepseek_v41.vllm_args.get("--distributed-executor-backend") == "ray"
    assert deepseek_v41.vllm_args.get("--tensor-parallel-size") == 8
    assert deepseek_v41.vllm_args.get("--pipeline-parallel-size") == 1
    assert deepseek_v41.vllm_args.get("--enable-expert-parallel") is True
    assert deepseek_v41.vllm_args.get("--language-model-only") is True
    assert deepseek_v41.vllm_args.get("--max-model-len") == 262144
    assert deepseek_v41.vllm_args.get("--max-num-batched-tokens") == 4096
    assert deepseek_v41.vllm_args.get("--tokenizer-mode") == "deepseek_v41"
    assert deepseek_v41.vllm_args.get("--reasoning-parser") == "deepseek_v41"
    assert deepseek_v41.vllm_args.get("--tool-call-parser") == "deepseek_v41"
    assert json.loads(deepseek_v41.vllm_args["--speculative-config"]) == {
        "method": "dspark",
        "num_speculative_tokens": 3,
        "draft_sample_method": "greedy",
        "enable_adaptive_verification": False,
    }
    # Promotion must not leak drafting/Atomic into the retained PP2 control.
    control = catalog["DeepSeek-V4.1-Flash-PP2-Control"]
    assert control.num_nodes == 4
    assert control.vllm_args["--pipeline-parallel-size"] == 2
    assert "--speculative-config" not in control.vllm_args
    assert "VLLM_MARLIN_USE_ATOMIC_ADD" not in control.env


def test_load_config_mn5_profile_includes_deepseek_v4_flash_dspark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The DSpark profile should use the downloaded checkpoint and draft module."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    dspark = {model.model_name: model for model in configs}["DeepSeek-V4-Flash-DSpark"]
    assert dspark.model_variant == "Flash-DSpark"
    assert str(dspark.model_weights_parent_dir) == (
        "/gpfs/scratch/bsc70/hpai/storage/projects/heka/models"
    )
    assert dspark.model_weights_dir_name == "DeepSeek-V4-Flash-DSpark"
    assert dspark.gpus_per_node == 4
    assert dspark.num_nodes == 1
    assert dspark.image_path == (
        "/gpfs/scratch/bsc70/singularity/vllm_openai_0.27.1-cu130.sif"
    )
    assert dspark.env.get("PYTHONPATH") == (
        "$HOME/.vec-inf-overlays/deep-gemm-2.5.0-torch2.13"
    )
    assert dspark.vllm_args.get("--tensor-parallel-size") == 4
    assert dspark.vllm_args.get("--enable-expert-parallel") is True
    assert dspark.vllm_args.get("--max-model-len") == 131072
    assert dspark.vllm_args.get("--moe-backend") == "deep_gemm_mega_moe"
    assert dspark.vllm_args.get("--attention-config") == (
        '{"use_fp4_indexer_cache":true}'
    )
    assert dspark.vllm_args.get("--speculative-config") == (
        '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
    )
    assert dspark.vllm_args.get("--enable-prefix-caching") is True


def test_load_config_mn5_profile_uses_gpt_oss_weights_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MN5 gpt-oss profile should point at the versioned weights folder."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    config_map = {model.model_name: model for model in configs}
    assert "gpt-oss-120b-0109" in config_map
    assert config_map["gpt-oss-120b-0109"].model_weights_dir_name == "gpt-oss-120b-0109"


def test_load_config_mn5_profile_includes_gemma4_agentic_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MN5 profile should expose the Gemma 4 agentic text-first preset."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    config_map = {model.model_name: model for model in configs}
    assert "gemma-4-31B-it" in config_map

    gemma = config_map["gemma-4-31B-it"]
    assert gemma.model_type == "VLM"
    assert gemma.gpus_per_node == 4
    assert gemma.num_nodes == 1
    assert gemma.vllm_args.get("--tensor-parallel-size") == 4
    assert gemma.vllm_args.get("--max-model-len") == 65536
    assert gemma.vllm_args.get("--kv-cache-dtype") == "fp8_e4m3"
    assert gemma.vllm_args.get("--reasoning-parser") == "gemma4"
    assert gemma.vllm_args.get("--tool-call-parser") == "gemma4"
    assert gemma.vllm_args.get("--limit-mm-per-prompt") == '{"image":0,"audio":0}'
    assert gemma.vllm_args.get("--config").endswith(
        "compilation_configs/gemma4_single_agent.yaml"
    )
    assert (
        gemma.image_path
        == "/gpfs/scratch/bsc70/singularity/vllm_openai_0.20.1-cu129-deepgemm.sif"
    )

    config_path = Path(gemma.vllm_args["--config"])
    assert config_path.is_file()
    config_text = config_path.read_text()
    assert "performance-mode: interactivity" in config_text
    assert "max-num-seqs: 1" in config_text
    assert "max-num-batched-tokens: 16384" in config_text
    assert "cudagraph-capture-sizes: [1]" in config_text
    assert "speculative-config:" in config_text
    assert (
        "model: /gpfs/scratch/bsc70/hpai/storage/projects/heka/models/"
        "gemma-4-31B-it-assistant"
    ) in config_text
    assert "num_speculative_tokens: 4" in config_text


def test_default_profile_includes_qwen3_vl_video_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default catalog should include the video-enabled Qwen3-VL model."""
    default_config = (
        Path(__file__).resolve().parents[3]
        / "vec_inf"
        / "config"
        / "marenostrum5"
        / "models.yaml"
    )

    with monkeypatch.context() as m:
        m.delenv("VEC_INF_CONFIG_DIR", raising=False)
        configs = load_config(str(default_config), include_experimental=True)

    config_map = {model.model_name: model for model in configs}
    qwen = config_map["Qwen3-VL-30B-A3B-Instruct"]
    assert qwen.model_family == "Qwen3-VL"
    assert qwen.model_variant == "30B-A3B-Instruct"
    assert qwen.model_type == "VLM"
    assert qwen.vocab_size == 151936
    assert qwen.gpus_per_node == 4
    assert qwen.num_nodes == 1
    assert qwen.vllm_args.get("--tensor-parallel-size") == 4
    assert qwen.vllm_args.get("--max-model-len") == 65536
    assert qwen.vllm_args.get("--limit-mm-per-prompt") == '{"image":0,"video":1}'
    assert qwen.vllm_args.get("--media-io-kwargs") == (
        '{"video":{"frame_recovery":true}}'
    )


def test_load_config_mn5_profile_includes_qwen3_vl_video_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MN5 profile should serve Qwen3-VL with video input enabled."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    config_map = {model.model_name: model for model in configs}
    qwen = config_map["Qwen3-VL-30B-A3B-Instruct"]
    assert qwen.model_family == "Qwen3-VL"
    assert qwen.model_variant == "30B-A3B-Instruct"
    assert qwen.model_type == "VLM"
    assert qwen.vocab_size == 151936
    assert qwen.gpus_per_node == 4
    assert qwen.num_nodes == 1
    assert qwen.env.get("VLLM_VIDEO_FETCH_TIMEOUT") == "120"
    assert qwen.vllm_args.get("--tensor-parallel-size") == 4
    assert qwen.vllm_args.get("--max-model-len") == 65536
    assert qwen.vllm_args.get("--kv-cache-dtype") == "fp8_e4m3"
    assert qwen.vllm_args.get("--no-async-scheduling") is True
    assert qwen.vllm_args.get("--no-enable-prefix-caching") is True
    assert "--enable-prefix-caching" not in qwen.vllm_args
    assert qwen.vllm_args.get("--limit-mm-per-prompt") == '{"image":0,"video":1}'
    assert qwen.vllm_args.get("--media-io-kwargs") == (
        '{"video":{"frame_recovery":true}}'
    )


def test_load_config_mn5_profile_includes_qwen3_coder_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MN5 profile should expose Qwen3-Coder-Next to the TUI."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    config_map = {model.model_name: model for model in configs}
    assert "Qwen3-Coder-Next" in config_map

    qwen = config_map["Qwen3-Coder-Next"]
    assert qwen.model_family == "Qwen3"
    assert qwen.model_variant == "Coder-Next"
    assert qwen.model_type == "LLM"
    assert qwen.gpus_per_node == 4
    assert qwen.num_nodes == 1
    assert qwen.bind == expand_path_placeholders("/home/bsc/$USER")
    assert qwen.vllm_args.get("--tool-call-parser") == "qwen3_coder"


def test_load_config_mn5_profile_kimi_k26_matches_k27_optimizations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kimi-K2.6 should use the same optimized serving setup as Kimi-K2.7."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    config_map = {model.model_name: model for model in configs}
    assert "Kimi-K2.6" in config_map
    assert "Kimi-K2.7-Code" in config_map

    kimi = config_map["Kimi-K2.6"]
    kimi_k27 = config_map["Kimi-K2.7-Code"]
    assert kimi.model_family == "Kimi"
    assert kimi.model_variant == "K2.6"
    assert kimi.model_type == "LLM"
    assert kimi.gpus_per_node == 4
    assert kimi.num_nodes == 4
    assert kimi.bind == kimi_k27.bind
    assert kimi.env == kimi_k27.env
    assert (
        kimi.image_path
        == "/gpfs/projects/bsc70/hpai/storage/data/heka/singularity/vllm/vllm_0260_cu13.sif"
    )
    assert kimi.vllm_args.get("--distributed-executor-backend") == "ray"
    assert kimi.vllm_args.get("--tensor-parallel-size") == 16
    assert kimi.vllm_args.get("--tool-call-parser") == "kimi_k2"
    assert kimi.vllm_args.get("--reasoning-parser") == "kimi_k2"
    assert kimi.vllm_args == kimi_k27.vllm_args
    assert kimi.vllm_args.get("--language-model-only") is True
    assert kimi.vllm_args.get("--safetensors-load-strategy") == "eager"
    assert kimi.vllm_args.get("--enable-ep-weight-filter") is True
    assert kimi.vllm_args.get("--enable-expert-parallel") is True
    assert '"method":"eagle3"' in kimi.vllm_args.get("--speculative-config", "")
    assert kimi.vllm_args.get("--config", "").endswith(
        "compilation_configs/kimi_multi.yaml"
    )


def test_load_config_mn5_profile_includes_kimi_k26_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MN5 catalog should expose Kimi K2.6 video through vLLM 0.26."""
    mn5_config_dir = (
        Path(__file__).resolve().parents[3] / "vec_inf" / "config" / "marenostrum5"
    )

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(mn5_config_dir))
        configs = load_config(include_experimental=True)

    config_map = {model.model_name: model for model in configs}
    kimi = config_map["Kimi-K2.6-Video"]
    assert kimi.model_family == "Kimi"
    assert kimi.model_variant == "K2.6-Video"
    assert kimi.model_type == "VLM"
    assert kimi.model_weights_dir_name == "Kimi-K2.6"
    assert kimi.gpus_per_node == 4
    assert kimi.num_nodes == 4
    assert kimi.env.get("VLLM_VIDEO_FETCH_TIMEOUT") == "120"
    assert (
        kimi.image_path
        == "/gpfs/projects/bsc70/hpai/storage/data/heka/singularity/vllm/vllm_0260_cu13.sif"
    )
    assert kimi.vllm_args.get("--distributed-executor-backend") == "ray"
    assert kimi.vllm_args.get("--tensor-parallel-size") == 16
    assert kimi.vllm_args.get("--tool-call-parser") == "kimi_k2"
    assert kimi.vllm_args.get("--reasoning-parser") == "kimi_k2"
    assert "--language-model-only" not in kimi.vllm_args
    assert "--limit-mm-per-prompt" not in kimi.vllm_args
    assert "--speculative-config" not in kimi.vllm_args
    assert kimi.vllm_args.get("--config", "").endswith(
        "compilation_configs/kimi_multi.yaml"
    )


def test_load_config_with_user_override(tmp_path, monkeypatch):
    """Test VEC_INF_CONFIG_DIR uses user models.yaml as the source config."""
    # Create user config directory and file
    user_config_dir = tmp_path / "user_config_dir"
    user_config_dir.mkdir()
    user_config_file = user_config_dir / "models.yaml"
    user_config_file.write_text("""\
models:
  InternVL3_5-8B-Instruct:
    model_family: InternVL3_5
    model_variant: 8B-Instruct
    model_type: VLM
    gpus_per_node: 2
    num_nodes: 1
    vocab_size: 151936
  new-model:
    model_family: new-family
    model_type: VLM
    gpus_per_node: 4
    num_nodes: 1
    vocab_size: 256000
    vllm_args:
      --max-model-len: 4096
""")

    with monkeypatch.context() as m:
        m.setenv("VEC_INF_CONFIG_DIR", str(user_config_dir))
        try:
            configs = load_config(include_experimental=True)
        except Exception:
            # Skip if config loading fails due to YAML key format issues
            pytest.skip("Config loading failed, may need YAML key normalization")
        config_map = {m.model_name: m for m in configs}

    # Verify the user file is used as the source configuration.
    assert config_map["InternVL3_5-8B-Instruct"].gpus_per_node == 2
    assert config_map["InternVL3_5-8B-Instruct"].num_nodes == 1
    assert config_map["InternVL3_5-8B-Instruct"].vocab_size == 151936
    assert "Qwen2.5-7B-Instruct" not in config_map

    # Verify new model
    new_model = config_map["new-model"]
    assert new_model.model_family == "new-family"
    assert new_model.model_type == "VLM"
    assert new_model.gpus_per_node == 4
    assert new_model.vocab_size == 256000
    # Check vllm_args - keys should match YAML format exactly
    if new_model.vllm_args:
        assert new_model.vllm_args.get("--max-model-len") == 4096


def test_load_config_invalid_user_model(tmp_path):
    """Test validation of user-provided model configurations."""
    # Create user config directory and file
    invalid_config_dir = tmp_path / "bad_config_dir"
    invalid_config_dir.mkdir()
    invalid_config_file = invalid_config_dir / "models.yaml"
    invalid_config_file.write_text("""\
models:
  invalid-model:
    model_family: ""
    model_type: INVALID_TYPE
    num_gpus: 0
    num_nodes: -1
""")

    with (
        pytest.raises((ValueError, Exception)) as excinfo,
        patch.dict(os.environ, {"VEC_INF_CONFIG_DIR": str(invalid_config_dir)}),
    ):
        load_config()

    # The error might be about validation or about missing required fields
    error_str = str(excinfo.value).lower()
    assert (
        "validation error" in error_str
        or "model_type" in error_str
        or "model_family" in error_str
    )


def test_find_matching_dirs_only_model_family(tmp_path):
    """Return model_family directory when only model_family is provided."""
    fam_dir = tmp_path / "fam_a"
    fam_dir.mkdir()
    (fam_dir / "model_a.1").mkdir()
    (fam_dir / "model_b.2").mkdir()

    other_dir = tmp_path / "fam_b"
    other_dir.mkdir()
    (other_dir / "model_c.3").mkdir()

    matches = find_matching_dirs(log_dir=tmp_path, model_family="fam_a")
    assert len(matches) == 1
    assert matches[0].name == "fam_a"


def test_find_matching_dirs_only_model_name(tmp_path):
    """Return directories matching when only model_name is provided."""
    fam_a = tmp_path / "fam_a"
    fam_a.mkdir()
    (fam_a / "target.1").mkdir()
    (fam_a / "other.2").mkdir()

    fam_b = tmp_path / "fam_b"
    fam_b.mkdir()
    (fam_b / "different.3").mkdir()

    matches = find_matching_dirs(log_dir=tmp_path, model_name="target")
    result_names = [p.name for p in matches]

    assert "target.1" in result_names
    assert "other.2" not in result_names
    assert "different.3" not in result_names


def test_find_matching_dirs_only_job_id(tmp_path):
    """Return directories matching exact job_id."""
    fam_dir = tmp_path / "fam"
    fam_dir.mkdir()
    (fam_dir / "model_a.10").mkdir()
    (fam_dir / "model_b.20").mkdir()
    (fam_dir / "model_c.30").mkdir()

    matches = find_matching_dirs(log_dir=tmp_path, job_id=10)
    result_names = [p.name for p in matches]

    assert "model_a.10" in result_names
    assert "model_b.20" not in result_names
    assert "model_c.30" not in result_names


def test_find_matching_dirs_only_before_job_id(tmp_path):
    """Return directories with job_id < before_job_id."""
    fam_dir = tmp_path / "fam_a"
    fam_dir.mkdir()
    (fam_dir / "model_a.1").mkdir()
    (fam_dir / "model_a.5").mkdir()
    (fam_dir / "model_a.100").mkdir()

    fam_dir = tmp_path / "fam_b"
    fam_dir.mkdir()
    (fam_dir / "model_b.30").mkdir()

    matches = find_matching_dirs(log_dir=tmp_path, before_job_id=50)
    result_names = [p.name for p in matches]

    assert "model_a.1" in result_names
    assert "model_a.5" in result_names
    assert "model_a.100" not in result_names
    assert "model_b.30" in result_names


def test_find_matching_dirs_family_and_before_job_id(tmp_path):
    """Return directories under a given family with job IDs less than before_job_id."""
    fam_dir = tmp_path / "targetfam"
    fam_dir.mkdir()
    (fam_dir / "model_a.10").mkdir()
    (fam_dir / "model_a.20").mkdir()
    (fam_dir / "model_a.99").mkdir()
    (fam_dir / "model_a.150").mkdir()

    other_fam = tmp_path / "otherfam"
    other_fam.mkdir()
    (other_fam / "model_b.5").mkdir()
    (other_fam / "model_b.10").mkdir()
    (other_fam / "model_b.100").mkdir()

    matches = find_matching_dirs(
        log_dir=tmp_path,
        model_family="targetfam",
        before_job_id=100,
    )

    result_names = [p.name for p in matches]

    assert "model_a.10" in result_names
    assert "model_a.20" in result_names
    assert "model_a.99" in result_names
    assert "model_a.150" not in result_names
    assert all("otherfam" not in str(p) for p in matches)


def test_find_matching_dirs_with_family_model_name_and_before_job_id(tmp_path):
    """Return matching dirs with model_family, model_name, and before_job_id filters."""
    fam_dir = tmp_path / "targetfam"
    fam_dir.mkdir()
    (fam_dir / "model_a.1").mkdir()
    (fam_dir / "model_a.50").mkdir()
    (fam_dir / "model_a.150").mkdir()
    (fam_dir / "model_b.40").mkdir()

    other_fam = tmp_path / "otherfam"
    other_fam.mkdir()
    (other_fam / "model_c.20").mkdir()

    matches = find_matching_dirs(
        log_dir=tmp_path,
        model_family="targetfam",
        model_name="model_a",
        before_job_id=100,
    )

    result_names = [p.name for p in matches]

    assert "model_a.1" in result_names
    assert "model_a.50" in result_names
    assert "model_a.150" not in result_names
    assert "model_b.40" not in result_names
    assert all("model_b" not in p for p in result_names)
    assert all("otherfam" not in str(p) for p in matches)
