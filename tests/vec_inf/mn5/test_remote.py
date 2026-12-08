"""Tests for structured remote output handling."""

import pytest

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.remote import (
    CommandResult,
    RemoteRunner,
    extract_json_object,
    run_local,
)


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


@pytest.mark.parametrize("script_mode", [False, True])
def test_ssh_arguments_survive_remote_shell_parsing(tmp_path, monkeypatch, script_mode):
    """Slurm pipes, spaces, quotes, and shell syntax stay literal SSH arguments."""
    sentinel = tmp_path / "must-not-exist"
    values = ["%i|%T", "path with spaces", "it's quoted", f"$(touch {sentinel})", ""]

    def emulate_ssh(args, *, input_text=None, timeout=None):
        # SSH joins command arguments with spaces before the remote shell parses them.
        return run_local(
            ["bash", "-c", " ".join(args[4:])],
            input_text=input_text,
            timeout=timeout,
        )

    monkeypatch.setattr("vec_inf.mn5.remote.run_local", emulate_ssh)
    runner = RemoteRunner(MN5Config(remote_user="alice"))
    if script_mode:
        result = runner.script(
            runner.config.launch_target, 'printf "%s\\n" "$@"\n', values
        )
    else:
        result = runner.launch(["printf", "%s\\n", *values])

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == values
    assert not sentinel.exists()
