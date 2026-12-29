"""Standalone stdlib runner: own a server and official vLLM benchmark processes."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import signal
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now() -> str:
    """Return an unambiguous timestamp for remote and local consumers."""
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    """Publish complete JSON snapshots even when a run is interrupted."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path: Path) -> str:
    """Hash inputs incrementally, without reading a dataset into RAM."""
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def cli_arguments(arguments: dict[str, Any]) -> list[str]:
    """Convert typed flag values to argv without invoking a shell."""
    result = []
    for name, value in arguments.items():
        if value is False:
            continue
        result.append(name)
        if value is not True:
            result.append(
                json.dumps(value, separators=(",", ":"))
                if isinstance(value, (dict, list))
                else str(value)
            )
    return result


def _fixed_output_length(arguments: dict[str, Any]) -> int | None:
    """Follow vLLM 0.31/0.32 length aliases and random-dataset EOS behavior."""
    dataset = arguments.get("--dataset-name")
    if dataset == "random":
        ratio = arguments.get("--random-range-ratio", 0)
        output_ratio = ratio.get("output", 0) if isinstance(ratio, dict) else ratio
        if output_ratio != 0:
            return None
        return arguments.get("--output-len", arguments.get("--random-output-len"))
    if dataset == "custom" and arguments.get("--ignore-eos") is True:
        length = arguments.get("--output-len", arguments.get("--custom-output-len"))
        return length if isinstance(length, int) and length > 0 else None
    return None


def build_command(
    config: dict[str, Any],
    arguments: dict[str, Any],
    *,
    base_url: str,
    output: Path,
    name: str,
    seed: int,
) -> list[str]:
    """Use the serving profile's tokenizer and the installed official CLI."""
    model_path = str(
        Path(config["model_weights_parent_dir"])
        / (config.get("model_weights_dir_name") or config["model_name"])
    )
    managed = {
        "--backend": "openai-chat",
        "--endpoint": "/v1/chat/completions",
        "--model": model_path,
        "--tokenizer": model_path,
        "--served-model-name": config["model_name"],
        "--base-url": base_url,
        "--seed": seed,
        "--num-warmups": 0,
        "--ready-check-timeout-sec": 0,
        "--percentile-metrics": "ttft,tpot,itl,e2el",
        "--metric-percentiles": "50,95,99",
        "--save-result": True,
        "--save-detailed": True,
        "--result-dir": str(output),
        "--result-filename": name + ".json",
    }
    for option in ("--tokenizer-mode", "--trust-remote-code"):
        if option in config["engine_args"]:
            managed[option] = config["engine_args"][option]
    return ["vllm", "bench", "serve", *cli_arguments({**managed, **arguments})]


def stop(process: subprocess.Popen[Any] | None) -> None:
    """Terminate only a process group created by this runner."""
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)
    except ProcessLookupError:
        pass


def http(base_url: str, route: str, method: str = "GET") -> str:
    """Contact this allocation's API with optional in-memory authentication."""
    key = os.getenv("VEC_INF_API_KEY") or os.getenv("OPENAI_API_KEY")
    headers = {"Authorization": "Bearer " + key} if key else {}
    request = urllib.request.Request(base_url + route, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=5) as response:
        return str(response.read().decode())


def collect_provenance(
    config: dict[str, Any], request: dict[str, Any]
) -> dict[str, Any]:
    """Identify the effective software, checkpoint, patches and workload inputs."""
    versions: dict[str, str | None] = {}
    for package in ("vllm", "ray", "torch", "transformers", "numpy", "pandas"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    model_path = Path(config["model_weights_parent_dir"]) / (
        config.get("model_weights_dir_name") or config["model_name"]
    )
    files = {}
    for name in ("config.json", "tokenizer_config.json", "params.json", "tekken.json"):
        path = model_path / name
        if path.is_file():
            files[name] = digest(path)
    revisions = set()
    for path in (model_path / ".cache/huggingface/download").glob("*.metadata"):
        lines = path.read_text().splitlines()
        if lines:
            revisions.add(lines[0])
    patches = {}
    for bind in str(config.get("bind", "")).split(","):
        parts = bind.split(":")
        if len(parts) >= 2:
            target = Path(parts[1])
            if target.suffix == ".py" and target.is_file():
                patches[str(target)] = digest(target)
    datasets = {}
    suite = request["suite"]
    for case in [*suite["cases"], *([suite["warmup"]] if suite.get("warmup") else [])]:
        arguments = {**suite["args"], **case["args"]}
        if dataset := arguments.get("--dataset-path"):
            path = Path(str(dataset))
            datasets[str(path)] = digest(path) if path.is_file() else "not-a-local-file"
    try:
        hardware = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,pci.bus_id",
                "--format=csv",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        gpu_inventory = hardware.stdout.strip()
        gpu_inventory_error = hardware.stderr.strip()
    except OSError as exc:
        gpu_inventory = ""
        gpu_inventory_error = str(exc)
    return {
        "versions": versions,
        "checkpoint_path": str(model_path),
        "checkpoint_metadata_sha256": files,
        "checkpoint_revisions": sorted(revisions),
        "mounted_python_sha256": patches,
        "datasets_sha256": datasets,
        "gpu_inventory": gpu_inventory,
        "gpu_inventory_error": gpu_inventory_error,
        "runner_sha256": digest(Path(__file__)),
    }


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep official metrics and aggregate repeat variation without peak estimates."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["measured"] and row.get("valid"):
            groups.setdefault(row["case"], []).append(row)
    result = []
    for name, runs in groups.items():
        item: dict[str, Any] = {
            "case": name,
            "runs": len(runs),
            "completed": sum(row["metrics"]["completed"] for row in runs),
        }
        for key in (
            "output_throughput",
            "request_throughput",
            "mean_ttft_ms",
            "median_ttft_ms",
            "p95_ttft_ms",
            "p99_ttft_ms",
            "median_tpot_ms",
            "p95_tpot_ms",
            "p99_tpot_ms",
            "median_itl_ms",
            "p95_itl_ms",
            "p99_itl_ms",
            "median_e2el_ms",
            "p95_e2el_ms",
            "p99_e2el_ms",
            "spec_decode_acceptance_rate",
            "spec_decode_acceptance_length",
        ):
            values = [
                row["metrics"][key]
                for row in runs
                if row["metrics"].get(key) is not None
            ]
            if values:
                item[key] = {
                    "median": statistics.median(values),
                    "min": min(values),
                    "max": max(values),
                }
        result.append(item)
    return result


class BenchmarkRun:
    """Execute one bounded suite and preserve failure state before cleanup."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.output = Path(args.output)
        self.request = json.loads(Path(args.request).read_text())
        self.config = json.loads(Path(args.config).read_text())
        self.suite = self.request["suite"]
        self.server: subprocess.Popen[Any] | None = None
        self.client: subprocess.Popen[Any] | None = None
        self.deadline = time.monotonic() + self.suite["run_timeout_seconds"]
        self.state: dict[str, Any] = {
            "schema_version": 1,
            "state": "starting",
            "started_at": now(),
            "job_id": self.config.get("slurm_job_id", os.getenv("SLURM_JOB_ID", "")),
            "model_name": self.config["model_name"],
            "run_id": self.request["run_id"],
            "suite_sha256": self.request["suite_sha256"],
            "source_fingerprint": self.request.get("source_fingerprint"),
            "overrides": self.request.get("overrides", {}),
            "cases": [],
        }

    def publish(self) -> None:
        """Expose progress and a partial summary after every transition."""
        self.state["updated_at"] = now()
        write_json(self.output / "status.json", self.state)
        write_json(
            self.output / "summary.json",
            {
                **self.state,
                "eligible_for_comparison": self.state["state"] == "completed",
                "suite": self.suite,
                "results": aggregate(self.state["cases"]),
                "aggregation": "Median/min/max of official per-run metrics; percentiles are not pooled.",
            },
        )

    def check(self) -> None:
        """Detect lost engines and enforce the whole-run wall-time budget."""
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Benchmark run_timeout_seconds exceeded")
        if self.server is not None and self.server.poll() is not None:
            raise RuntimeError(
                f"Serving process exited with status {self.server.returncode}"
            )

    def run_case(
        self, case: dict[str, Any], repeat: int, measured: bool, seed: int
    ) -> None:
        """Run the official CLI, checking both exit status and completed requests."""
        self.check()
        name = (case["name"] + f"-r{repeat}") if measured else "warmup"
        self.state.update(state="running", current_case=name)
        self.publish()
        arguments = {**self.suite["args"], **case["args"]}
        if self.suite["reset_prefix_cache"]:
            # A requested cold-cache protocol must not silently become a warm one.
            http(self.args.base_url, "/reset_prefix_cache", "POST")
        command = build_command(
            self.config,
            arguments,
            base_url=self.args.base_url,
            output=self.output,
            name=name,
            seed=seed,
        )
        write_json(self.output / (name + ".command.json"), command)
        environment = os.environ.copy()
        environment["OMP_NUM_THREADS"] = str(self.suite["client_threads"])
        environment["OPENBLAS_NUM_THREADS"] = str(self.suite["client_threads"])
        if key := environment.get("VEC_INF_API_KEY"):
            environment["OPENAI_API_KEY"] = key
        row: dict[str, Any] = {
            "case": case["name"],
            "repeat": repeat,
            "measured": measured,
            "seed": seed,
            "valid": False,
        }
        self.state["cases"].append(row)
        print(f"Starting benchmark {name}", flush=True)
        end = min(self.deadline, time.monotonic() + self.suite["case_timeout_seconds"])
        try:
            with (self.output / (name + ".log")).open("w") as log:
                self.client = subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    start_new_session=True,
                )
                while self.client.poll() is None:
                    self.check()
                    if time.monotonic() >= end:
                        raise TimeoutError(f"Benchmark case timed out: {name}")
                    time.sleep(0.2)
            row["returncode"] = self.client.returncode
            if self.client.returncode:
                raise RuntimeError(f"vllm bench failed for {name}; see {name}.log")
            result = json.loads((self.output / (name + ".json")).read_text())
            completed = result.get("completed", 0)
            if completed != arguments["--num-prompts"] or result.get("failed", 0):
                raise RuntimeError(f"Incomplete or failed benchmark requests: {name}")
            throughput = result.get("output_throughput")
            if (
                not isinstance(throughput, (int, float))
                or not math.isfinite(throughput)
                or throughput <= 0
            ):
                raise RuntimeError(f"Missing/invalid output throughput: {name}")
            if (expected := _fixed_output_length(arguments)) is not None:
                lengths = result.get("output_lens", [])
                if len(lengths) != completed or any(
                    length != expected for length in lengths
                ):
                    raise RuntimeError(f"Fixed output-token budget was not met: {name}")
            # Keep token counts from server usage; never count SSE chunks as tokens.
            keys = (
                "completed",
                "failed",
                "duration",
                "total_input_tokens",
                "total_output_tokens",
                "output_throughput",
                "request_throughput",
                "input_lens",
                "output_lens",
                "mean_ttft_ms",
                "median_ttft_ms",
                "p95_ttft_ms",
                "p99_ttft_ms",
                "median_tpot_ms",
                "p95_tpot_ms",
                "p99_tpot_ms",
                "median_itl_ms",
                "p95_itl_ms",
                "p99_itl_ms",
                "median_e2el_ms",
                "p95_e2el_ms",
                "p99_e2el_ms",
                "spec_decode_acceptance_rate",
                "spec_decode_acceptance_length",
            )
            row["metrics"] = {
                key: None
                if isinstance(result.get(key), float) and not math.isfinite(result[key])
                else result.get(key)
                for key in keys
            }
            row["valid"] = True
        finally:
            stop(self.client)
            self.client = None
            self.publish()

    def execute(self) -> int:
        """Run setup, readiness, warmup and repeats with guaranteed child cleanup."""
        self.output.mkdir(parents=True, exist_ok=True)
        self.publish()
        try:
            self.preflight()
            write_json(
                self.output / "provenance.json",
                collect_provenance(self.config, self.request),
            )
            self.check()
            self.server = subprocess.Popen(self.args.server, start_new_session=True)
            ready_deadline = min(
                self.deadline, time.monotonic() + self.suite["ready_timeout_seconds"]
            )
            while True:
                self.check()
                try:
                    http(self.args.base_url, "/health")
                    break
                except (OSError, urllib.error.URLError) as exc:
                    if time.monotonic() >= ready_deadline:
                        raise TimeoutError("Server readiness timeout exceeded") from exc
                    time.sleep(1)
            if self.suite.get("warmup"):
                self.run_case(
                    self.suite["warmup"], 0, False, self.suite["seed"] + 1_000_000
                )
            for repeat in range(1, self.suite["repeats"] + 1):
                for index, case in enumerate(self.suite["cases"]):
                    self.run_case(
                        case, repeat, True, self.suite["seed"] + repeat * 1000 + index
                    )
            self.state.update(state="completed", finished_at=now())
            return 0
        except BaseException as exc:
            self.state.update(
                state="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=f"{type(exc).__name__}: {exc}",
                finished_at=now(),
            )
            return 1
        finally:
            stop(self.client)
            stop(self.server)
            self.publish()

    def preflight(self) -> None:
        """Reject unsupported client flags before paying the model-loading cost."""
        result = subprocess.run(
            ["vllm", "bench", "serve", "--help=all"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=min(60, max(1, self.deadline - time.monotonic())),
            check=False,
        )
        if result.returncode:
            result = subprocess.run(
                ["vllm", "bench", "serve", "--help"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=min(60, max(1, self.deadline - time.monotonic())),
                check=False,
            )
        (self.output / "bench-help.log").write_text(result.stdout)
        if result.returncode:
            raise RuntimeError("vllm bench serve is unavailable; see bench-help.log")
        supported = set(re.findall(r"--[a-z][a-z0-9-]*", result.stdout))
        cases = [*self.suite["cases"]]
        if self.suite.get("warmup"):
            cases.append(self.suite["warmup"])
        checked_custom_dependencies = False
        for case in cases:
            arguments = {**self.suite["args"], **case["args"]}
            if arguments.get("--dataset-name") == "custom":
                path = Path(arguments["--dataset-path"])
                if not path.is_file():
                    raise ValueError(f"Custom dataset file does not exist: {path}")
                if not checked_custom_dependencies:
                    try:
                        importlib.import_module("pandas")
                    except ImportError as exc:
                        raise RuntimeError(
                            "Custom datasets require pandas and its dependencies; "
                            "install vllm[bench] in the benchmark environment "
                            "before starting the model"
                        ) from exc
                    checked_custom_dependencies = True
            command = build_command(
                self.config,
                arguments,
                base_url=self.args.base_url,
                output=self.output,
                name="preflight",
                seed=self.suite["seed"],
            )
            requested = {value for value in command[3:] if value.startswith("--")}
            unsupported = requested - supported
            if unsupported:
                raise ValueError(
                    "Installed vllm bench does not support "
                    + ", ".join(sorted(unsupported))
                    + "; see bench-help.log"
                )


def main() -> None:
    """Run as a script without requiring this repository inside the model image."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("request", "config", "output", "base-url"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("server", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.server[:1] == ["--"]:
        args.server = args.server[1:]
    if not args.server:
        parser.error("A server command must follow --")

    def interrupt(_signal: int, _frame: Any) -> None:
        raise KeyboardInterrupt("Benchmark interrupted")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    raise SystemExit(BenchmarkRun(args).execute())


if __name__ == "__main__":
    main()
