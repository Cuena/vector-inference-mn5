"""Tests for structured remote output handling."""

import pytest

from vec_inf.mn5.remote import CommandResult, extract_json_object


def test_extract_json_ignores_shell_startup_noise() -> None:
    """Structured output survives login-shell noise."""
    output = 'module notice\nold {not json}\n{"slurm_job_id": "123"}\n'

    assert extract_json_object(output) == {"slurm_job_id": "123"}


def test_extract_json_returns_outer_launch_payload() -> None:
    """Nested model configuration does not replace the launch result."""
    output = (
        'shell notice\n{"slurm_job_id":"44057194","env":{"TMPDIR":"/tmp"},'
        '"vllm_args":{"--limit-mm-per-prompt":{"video":1}}}\n'
    )

    assert extract_json_object(output)["slurm_job_id"] == "44057194"


def test_extract_json_requires_an_object() -> None:
    """Missing structured output produces a useful error."""
    with pytest.raises(ValueError):
        extract_json_object("no structured output")


def test_command_result_reports_context() -> None:
    """Failed command details include operation context."""
    result = CommandResult(("ssh",), 1, "", "permission denied")

    with pytest.raises(RuntimeError, match="Connecting: permission denied"):
        result.require_success("Connecting")
