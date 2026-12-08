"""Centralized subprocess and SSH execution for MN5."""

from __future__ import annotations

import json
import shlex
import subprocess
from dataclasses import dataclass
from json import JSONDecodeError
from typing import Any

from vec_inf.mn5.config import MN5Config


class CommandError(RuntimeError):
    """A local or remote command failed."""


@dataclass(frozen=True)
class CommandResult:
    """Captured command outcome."""

    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str

    def require_success(self, context: str) -> CommandResult:
        """Raise a concise error when the command failed."""
        if self.returncode != 0:
            detail = self.stderr.strip() or self.stdout.strip() or "no output"
            raise CommandError(f"{context}: {detail}")
        return self


def run_local(
    args: list[str],
    *,
    input_text: str | None = None,
    timeout: int | None = None,
) -> CommandResult:
    """Run a local command without a shell."""
    try:
        completed = subprocess.run(
            args,
            input=input_text,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise CommandError(f"Command not found: {args[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise CommandError(f"Command timed out after {timeout}s: {args[0]}") from exc
    return CommandResult(
        tuple(args), completed.returncode, completed.stdout, completed.stderr
    )


def extract_json_object(output: str) -> dict[str, Any]:
    """Extract the final JSON object from output containing possible shell noise."""
    decoder = json.JSONDecoder()
    candidates: list[tuple[int, dict[str, Any]]] = []
    for index, character in enumerate(output):
        if character != "{":
            continue
        try:
            value, end = decoder.raw_decode(output[index:])
        except JSONDecodeError:
            continue
        if isinstance(value, dict):
            candidates.append((index + end, value))
    if not candidates:
        raise ValueError("Remote command did not return a JSON object")
    return max(candidates, key=lambda candidate: candidate[0])[1]


class RemoteRunner:
    """Execute commands through the correct MN5 SSH endpoint."""

    def __init__(self, config: MN5Config) -> None:
        self.config = config

    def run(
        self,
        target: str,
        command: list[str],
        *,
        timeout: int | None = None,
    ) -> CommandResult:
        """Execute an argv-style command remotely via ``bash -s``."""
        script = 'exec "$@"\n'
        return run_local(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                target,
                shlex.join(["bash", "-s", "--", *command]),
            ],
            input_text=script,
            timeout=timeout,
        )

    def script(
        self,
        target: str,
        script: str,
        args: list[str] | None = None,
        *,
        timeout: int | None = None,
    ) -> CommandResult:
        """Execute a fixed application-owned Bash program remotely."""
        return run_local(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                target,
                shlex.join(["bash", "-s", "--", *(args or [])]),
            ],
            input_text=script,
            timeout=timeout,
        )

    def launch(self, command: list[str], timeout: int | None = None) -> CommandResult:
        """Run a command on the submission host."""
        return self.run(self.config.launch_target, command, timeout=timeout)

    def transfer(self, command: list[str], timeout: int | None = None) -> CommandResult:
        """Run a command on the transfer host."""
        return self.run(self.config.transfer_target, command, timeout=timeout)

    def internet(self, command: list[str], timeout: int | None = None) -> CommandResult:
        """Run a command on the internet-enabled login host."""
        return self.run(self.config.internet_target, command, timeout=timeout)
