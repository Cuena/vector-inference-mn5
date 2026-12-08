"""Resolve an existing model profile and submit one self-contained benchmark job."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from vec_inf.benchmark.spec import BenchmarkSuite, validate_overrides
from vec_inf.client._helper import ModelLauncher
from vec_inf.client._slurm_script_generator import SlurmScriptGenerator
from vec_inf.client.config import ModelConfig


def prepare(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Reuse serving resolution and resource checks, keeping trials out of YAML."""
    suite = BenchmarkSuite.model_validate(payload["suite"])
    overrides = validate_overrides(payload.get("overrides", {}))
    run_id = str(payload["run_id"])
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", run_id):
        raise ValueError("Invalid benchmark run ID")
    config_dir = Path(__file__).resolve().parents[1] / "config/marenostrum5"
    catalog_name = (
        "experimental-models.yaml" if payload.get("experimental") else "models.yaml"
    )
    catalog_path = config_dir / catalog_name
    launcher = ModelLauncher(
        payload["model_name"],
        {
            "account": payload["account"],
            "work_dir": payload["work_dir"],
            **({"config": str(catalog_path)} if payload.get("experimental") else {}),
        },
    )
    model = launcher.model_config.model_dump(exclude_none=True)
    for key, value in overrides.items():
        if key in ("env", "vllm_args"):
            merged = {**(model.get(key) or {}), **value}
            model[key] = {
                name: item for name, item in merged.items() if item is not None
            }
            if key == "vllm_args":
                model[key] = {
                    name: json.dumps(item) if isinstance(item, (dict, list)) else item
                    for name, item in model[key].items()
                }
        else:
            model[key] = value
    launcher.model_config = ModelConfig.model_validate(model)
    config = launcher._get_launch_params()
    if config["engine"] != "vllm" or model["model_type"] not in ("LLM", "VLM"):
        raise ValueError("Bench currently supports vLLM chat-generating models")
    if any(value is False for value in config["engine_args"].values()):
        raise ValueError(
            "False serving flags are ambiguous; remove them or use explicit --no-* flags"
        )
    managed = {"--model", "--host", "--port", "--served-model-name", "--api-key"}
    if managed.intersection(config["engine_args"]):
        raise ValueError(
            "The benchmark runner owns server model, routing and authentication"
        )
    suite.validate_for_model(config)
    run_dir = Path(config["work_dir"]) / "benchmarks" / run_id
    config["benchmark"] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "request_path": str(run_dir / "request.json"),
        "config_path": str(run_dir / "serving-config.json"),
        "runner_path": str(run_dir / "runtime.py"),
        "results_dir": str(run_dir / "results"),
        "experimental": bool(payload.get("experimental")),
    }
    config["out_file"] = str(run_dir / "server-%j.out")
    config["err_file"] = str(run_dir / "server-%j.err")
    request = {
        "run_id": run_id,
        "suite": suite.model_dump(),
        "suite_sha256": suite.fingerprint(),
        "overrides": overrides,
        "source_fingerprint": payload.get("source_fingerprint"),
    }
    script = SlurmScriptGenerator(config)._generate_script_content()
    return config, request, script


def submit(payload: dict[str, Any]) -> dict[str, Any]:
    """Stage immutable inputs before sbatch; preview mode never submits a job."""
    config, request, script = prepare(payload)
    result = {
        "submitted": False,
        "model_name": payload["model_name"],
        "run_id": request["run_id"],
        "suite_sha256": request["suite_sha256"],
        "config": config,
        "sbatch_script": script,
        "results_dir": config["benchmark"]["results_dir"],
    }
    if payload.get("dry_run"):
        return result
    run_dir = Path(config["benchmark"]["run_dir"])
    run_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
    for name, value in (("request.json", request), ("serving-config.json", config)):
        (run_dir / name).write_text(json.dumps(value, indent=2) + "\n")
    shutil.copyfile(Path(__file__).with_name("runtime.py"), run_dir / "runtime.py")
    script_path = run_dir / "benchmark.sbatch"
    script_path.write_text(script)
    process = subprocess.run(
        ["sbatch", "--parsable", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if process.returncode:
        raise RuntimeError(
            f"sbatch failed: {process.stderr.strip() or process.stdout.strip()}"
        )
    job_id = process.stdout.strip().split(";", 1)[0]
    if not re.fullmatch(r"[0-9]+", job_id):
        raise RuntimeError(
            f"sbatch returned an unrecognized job ID: {process.stdout!r}"
        )
    result.update(submitted=True, job_id=job_id)
    (run_dir / "submission.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    """Receive structured submission data over SSH stdin."""
    try:
        print(json.dumps(submit(json.load(sys.stdin)), indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
