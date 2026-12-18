"""Validated benchmark workloads shared by submission and agent clients."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, model_validator


# The runtime owns routing, output files, authentication and timing boundaries.
MANAGED_ARGS = {
    "--model",
    "--served-model-name",
    "--tokenizer",
    "--tokenizer-mode",
    "--base-url",
    "--host",
    "--port",
    "--endpoint",
    "--save-result",
    "--save-detailed",
    "--append-result",
    "--result-dir",
    "--result-filename",
    "--metadata",
    "--num-warmups",
    "--ready-check-timeout-sec",
    "--seed",
    "--header",
    "--api-key",
    "--help",
    "--version",
    "--skip-tokenizer-init",
}


def validate_arguments(arguments: dict[str, Any]) -> None:
    """Reject routing overrides and values that cannot form CLI arguments."""
    for name, value in arguments.items():
        if not re.fullmatch(r"--[a-z][a-z0-9-]*", name) or name in MANAGED_ARGS:
            raise ValueError(f"Benchmark argument is managed or invalid: {name}")
        if value is None or not isinstance(value, (str, int, float, bool, dict, list)):
            raise ValueError(f"Invalid benchmark argument value: {name}")
    json.dumps(arguments, allow_nan=False)
    for option in (
        "--ignore-eos",
        "--skip-chat-template",
        "--no-oversample",
        "--no-stream",
    ):
        if option in arguments and type(arguments[option]) is not bool:
            raise ValueError(f"{option} must be a YAML boolean, not a string")
    body = _json_mapping(arguments.get("--extra-body", {}), "--extra-body")
    protected = {
        "model",
        "messages",
        "prompt",
        "stream",
        "stream_options",
        "max_tokens",
        "max_completion_tokens",
        "ignore_eos",
        "n",
        "best_of",
    }
    if keys := protected.intersection(body):
        raise ValueError(
            f"--extra-body cannot override managed request fields: {sorted(keys)}"
        )
    for option in ("temperature", "top_p", "top_k", "min_p"):
        if option in body and "--" + option.replace("_", "-") in arguments:
            raise ValueError(
                f"Specify {option} only once, not in both CLI args and --extra-body"
            )
    template = body.get("chat_template_kwargs", {})
    if not isinstance(template, dict):
        raise ValueError("chat_template_kwargs must be a mapping inside --extra-body")
    for key in ("thinking", "enable_thinking", "clear_thinking", "low_effort"):
        if key in template and type(template[key]) is not bool:
            raise ValueError(f"chat_template_kwargs.{key} must be a boolean")
    if (
        "thinking" in template
        and "enable_thinking" in template
        and template["thinking"] != template["enable_thinking"]
    ):
        raise ValueError("thinking and enable_thinking disagree")


def _json_mapping(value: Any, name: str) -> dict[str, Any]:
    """Accept CLI JSON objects and equivalent YAML mappings."""
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object or YAML mapping")
    return value


def _validate_workload(arguments: dict[str, Any]) -> None:
    """Check workload mistakes without cloning vLLM's version-specific parser."""
    if arguments["--max-concurrency"] > arguments["--num-prompts"]:
        raise ValueError("--max-concurrency cannot exceed --num-prompts")
    for option in (
        "--input-len",
        "--output-len",
        "--random-input-len",
        "--random-output-len",
        "--custom-output-len",
    ):
        if option not in arguments:
            continue
        value = arguments[option]
        if (
            arguments["--dataset-name"] == "custom"
            and option in ("--output-len", "--custom-output-len")
            and type(value) is int
            and value == -1
        ):
            continue  # Per-row output_tokens is an upstream-supported custom protocol.
        if type(value) is not int or value < 1:
            raise ValueError(f"{option} requires a positive integer")
    prefix = arguments.get("--random-prefix-len", 0)
    if type(prefix) is not int or prefix < 0:
        raise ValueError("--random-prefix-len requires a nonnegative integer")
    _validate_rate_and_ratio(arguments)
    _validate_dataset(arguments)


def _validate_rate_and_ratio(arguments: dict[str, Any]) -> None:
    """Check arrival rate and random length variation."""
    rate = arguments.get("--request-rate", "inf")
    if rate != "inf" and (
        type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0
    ):
        raise ValueError("--request-rate must be positive or the string 'inf'")
    ratio = arguments.get("--random-range-ratio", 0)
    if isinstance(ratio, dict):
        if set(ratio) != {"input", "output"}:
            raise ValueError("--random-range-ratio needs both input and output keys")
        ratios = list(ratio.values())
    else:
        ratios = [ratio]
    if any(type(value) not in (int, float) or not 0 <= value < 1 for value in ratios):
        raise ValueError("--random-range-ratio values must be numeric and in [0, 1)")


def _validate_dataset(arguments: dict[str, Any]) -> None:
    """Require dataset-specific inputs and unambiguous chat formatting."""
    if arguments["--dataset-name"] == "random":
        for kind in ("input", "output"):
            if (
                f"--{kind}-len" not in arguments
                and f"--random-{kind}-len" not in arguments
            ):
                raise ValueError(
                    f"random workloads require an explicit --random-{kind}-len"
                )
        if arguments.get("--ignore-eos") is False:
            raise ValueError(
                "vLLM forces ignore_eos for random datasets; use custom for natural EOS"
            )
        if arguments.get("--dataset-path"):
            raise ValueError("random workloads do not use --dataset-path")
    if arguments["--dataset-name"] == "custom":
        if (
            not isinstance(arguments.get("--dataset-path"), str)
            or not arguments["--dataset-path"].strip()
        ):
            raise ValueError("custom workloads require --dataset-path")
        if arguments.get("--skip-chat-template") is not True:
            raise ValueError(
                "custom openai-chat workloads require --skip-chat-template: true to avoid double formatting"
            )


def _validate_family_reasoning(
    family: Any, body: dict[str, Any], template: dict[str, Any]
) -> None:
    """Reject known ignored or invalid model-family reasoning settings."""
    if family == "GLM-5.3":
        if {"thinking", "enable_thinking"}.intersection(template):
            raise ValueError(
                "GLM-5.3 ignores thinking toggles; use chat_template_kwargs.reasoning_effort: low/high/max"
            )
        if "reasoning_effort" in template and template["reasoning_effort"] not in (
            "low",
            "high",
            "max",
        ):
            raise ValueError(
                "GLM-5.3 reasoning_effort must be low, high or max; other values silently become max"
            )
    elif family == "NVIDIA-Nemotron-3" and "thinking" in template:
        raise ValueError(
            "Nemotron uses chat_template_kwargs.enable_thinking, not thinking"
        )
    elif family == "DeepSeek-V4.1" and "reasoning_effort" in template:
        effort = template["reasoning_effort"]
        if not (
            (type(effort) is int and 1 <= effort <= 100)
            or (
                isinstance(effort, str)
                and effort in ("none", "low", "high", "xhigh", "max")
            )
        ):
            raise ValueError(
                "DeepSeek V4.1 reasoning_effort must be none/low/high/xhigh/max or an integer in [1, 100]"
            )
    elif family == "Mistral-5":
        if template:
            raise ValueError(
                "Mistral-5 tokenizers reject chat_template_kwargs; pass top-level reasoning_effort (low/high/max) in --extra-body"
            )
        if "reasoning_effort" in body and body["reasoning_effort"] not in (
            "low",
            "high",
            "max",
        ):
            raise ValueError("Mistral-5 reasoning_effort must be low, high or max")


class BenchmarkCase(BaseModel):
    """One workload, using the installed vLLM CLI's own argument names."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    args: dict[str, Any] = Field(default_factory=dict)


class BenchmarkSuite(BaseModel):
    """A bounded, explicit protocol reusable across serving profiles."""

    model_config = ConfigDict(extra="forbid")
    version: int = Field(default=1, ge=1, le=1)
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    repeats: int = Field(default=3, ge=1, le=20)
    seed: int = Field(default=42, ge=0, le=1_000_000_000)
    ready_timeout_seconds: int = Field(default=3600, ge=1, le=86400)
    case_timeout_seconds: int = Field(default=900, ge=1, le=86400)
    run_timeout_seconds: int = Field(default=5400, ge=1, le=172800)
    client_threads: int = Field(default=4, ge=1, le=16)
    reset_prefix_cache: bool = False
    args: dict[str, Any] = Field(default_factory=dict)
    warmup: BenchmarkCase | None = None
    cases: list[BenchmarkCase] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_cases(self) -> BenchmarkSuite:
        """Require bounded requests and reject accidental duplicate workloads."""
        names = [case.name for case in self.cases]
        if len(set(names)) != len(names):
            raise ValueError("Benchmark case names must be unique")
        validate_arguments(self.args)
        if (
            max(self.ready_timeout_seconds, self.case_timeout_seconds)
            > self.run_timeout_seconds
        ):
            raise ValueError(
                "Readiness and case timeouts cannot exceed run_timeout_seconds"
            )
        for case in [*self.cases, *([self.warmup] if self.warmup else [])]:
            arguments = {**self.args, **case.args}
            validate_arguments(arguments)
            for option in ("--num-prompts", "--max-concurrency"):
                value = arguments.get(option)
                if type(value) is not int or value < 1:
                    raise ValueError(
                        f"{case.name} requires a positive integer {option}"
                    )
            if arguments.get("--backend", "openai-chat") != "openai-chat":
                raise ValueError("The initial benchmark runner supports openai-chat")
            if not arguments.get("--dataset-name"):
                raise ValueError(f"{case.name} requires an explicit --dataset-name")
            _validate_workload(arguments)
        return self

    def validate_for_model(self, config: dict[str, Any]) -> None:
        """Reject allocation/context conflicts and known ignored reasoning switches."""
        hours, minutes, seconds = map(int, str(config["time"]).split(":"))
        if self.run_timeout_seconds >= hours * 3600 + minutes * 60 + seconds:
            raise ValueError(
                "run_timeout_seconds must be shorter than the Slurm time limit; leave startup/cleanup headroom"
            )
        engine = config["engine_args"]
        context = str(engine.get("--max-model-len", ""))
        for case in [*self.cases, *([self.warmup] if self.warmup else [])]:
            arguments = {**self.args, **case.args}
            body = _json_mapping(arguments.get("--extra-body", {}), "--extra-body")
            template = _json_mapping(
                body.get("chat_template_kwargs", {}), "chat_template_kwargs"
            )
            _validate_family_reasoning(config.get("model_family"), body, template)
            if context.isdecimal() and arguments["--dataset-name"] == "random":
                input_len = arguments.get(
                    "--input-len", arguments.get("--random-input-len", 0)
                )
                output_len = arguments.get(
                    "--output-len", arguments.get("--random-output-len", 0)
                )
                # Chat formatting and variable lengths can add tokens to this budget.
                if input_len + arguments.get(
                    "--random-prefix-len", 0
                ) + output_len > int(context):
                    raise ValueError(
                        f"{case.name}: requested input + prefix + output exceeds --max-model-len={context}"
                    )

    def fingerprint(self) -> str:
        """Identify the complete protocol, including seeds and sampling settings."""
        encoded = json.dumps(self.model_dump(), sort_keys=True, allow_nan=False)
        return hashlib.sha256(encoded.encode()).hexdigest()


def load_suite(path: Path) -> BenchmarkSuite:
    """Read a YAML/JSON suite; paths in CLI arguments refer to remote files."""
    return BenchmarkSuite.model_validate(yaml.safe_load(path.read_text()))


def load_overrides(path: Path | None) -> dict[str, Any]:
    """Read per-trial changes without editing the model catalog."""
    if path is None:
        return {}
    payload = yaml.safe_load(path.read_text()) or {}
    return validate_overrides(payload)


def validate_overrides(payload: Any) -> dict[str, Any]:
    """Validate trial changes again at the submission boundary."""
    if not isinstance(payload, dict):
        raise ValueError("Overrides must be a YAML mapping")
    allowed = {
        "vllm_args",
        "env",
        "image_path",
        "bind",
        "num_nodes",
        "gpus_per_node",
        "cpus_per_task",
        "time",
        "qos",
        "partition",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"Unsupported trial overrides: {sorted(unknown)}")
    for name in ("vllm_args", "env"):
        if name in payload and not isinstance(payload[name], dict):
            raise ValueError(f"{name} overrides must be a mapping")
    reserved = {"--model", "--served-model-name", "--host", "--port", "--api-key"}
    for name in payload.get("vllm_args", {}):
        if not re.fullmatch(r"--[a-z][a-z0-9-]*", name) or name in reserved:
            raise ValueError(f"Serving argument is managed or invalid: {name}")
    json.dumps(payload, allow_nan=False)
    return payload
