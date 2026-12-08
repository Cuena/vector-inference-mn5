#!/usr/bin/env python3
"""Run the installed official vLLM benchmark CLI inside a Slurm allocation."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
import urllib.error
import urllib.request


MODEL = "/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/DeepSeek-V4.1-Flash-1017"
NAME = "DeepSeek-V4.1-Flash-1017"
IMAGE = "/gpfs/scratch/bsc70/singularity/vllm_openai_0.31.0-cu130-ray.sif"


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def request(base, route, method="GET"):
    headers = {}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    req = urllib.request.Request(base + route, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as response:
        return response.read().decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 3600
    while True:
        try:
            request(args.base_url, "/health")
            break
        except (OSError, urllib.error.URLError):
            if time.monotonic() > deadline:
                raise RuntimeError("Server did not become healthy within 3600 seconds")
            time.sleep(5)
    print("Server healthy; collecting provenance before timed benchmarks", flush=True)
    (output / "models.json").write_text(request(args.base_url, "/v1/models"))
    versions = {}
    for package in ("vllm", "ray", "torch", "transformers", "tokenizers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    model = Path(MODEL)
    files = {}
    for path in model.iterdir():
        if path.is_file():
            files[path.name] = {"size_bytes": path.stat().st_size}
            if path.suffix == ".json":
                files[path.name]["sha256"] = sha256(path)
    patch_root = Path("/usr/local/lib/python3.12/dist-packages/vllm")
    patched = {str(path): sha256(path) for path in (
        patch_root / "v1/worker/gpu/model_runner.py",
        patch_root / "v1/worker/gpu/cudagraph_utils.py",
        patch_root / "v1/core/kv_cache_utils.py",
    )}
    dump(output / "provenance.json", {
        "source_job_id": "48075240", "benchmark_job_id": args.job_id,
        "versions": versions, "model_path": MODEL, "model_files": files,
        "image_path": IMAGE, "image_sha256": sha256(IMAGE),
        "mounted_patch_sha256": patched,
        "driver_sha256": sha256(__file__),
        "protocol": "official vllm bench serve; random tokens; streamed chat; thinking=false; temperature=0; ignore_eos; request-rate=inf",
        "cache_protocol": "separate warmup seed; unique seed per measured invocation; no measured CLI warmups or ready-check requests; reset prefix cache between cases when supported",
    })
    subprocess.run(["vllm", "bench", "serve", "--help=all"], check=True,
                   stdout=(output / "vllm-bench-serve-help.txt").open("w"), stderr=subprocess.STDOUT)

    # Repeats use different prompts; random-prefix-len=0 avoids intentionally shared prefixes.
    cases = [{"name": "warmup", "input": 1024, "output": 128, "concurrency": 16,
              "requests": 32, "repeat": 0, "seed": 970001, "measured": False}]
    for repeat in range(1, 4):
        for concurrency, requests in ((1, 16), (4, 32), (16, 64)):
            cases.append({"name": f"short-c{concurrency}-r{repeat}", "input": 1024,
                          "output": 512, "concurrency": concurrency, "requests": requests,
                          "repeat": repeat, "seed": 270000 + repeat * 100 + concurrency, "measured": True})
        cases.append({"name": f"long-generation-c1-r{repeat}", "input": 1024,
                      "output": 8192, "concurrency": 1, "requests": 1,
                      "repeat": repeat, "seed": 280000 + repeat, "measured": True})
    for length in (8192, 32768, 131072):
        cases.append({"name": f"long-input-{length}-c1", "input": length, "output": 256,
                      "concurrency": 1, "requests": 3, "repeat": 1,
                      "seed": 300000 + length, "measured": True})
    cases.append({"name": "context-capacity-261888", "input": 261888, "output": 128,
                  "concurrency": 1, "requests": 1, "repeat": 1,
                  "seed": 570001, "measured": True, "capacity_check_only": True})
    dump(output / "matrix.json", cases)
    statuses = []
    for case in cases:
        name = case["name"]
        reset = {"supported": False}
        try:
            reset = {"supported": True, "response": request(args.base_url, "/reset_prefix_cache", "POST")}
        except (OSError, urllib.error.URLError) as exc:
            reset["error"] = str(exc)
        command = [
            "vllm", "bench", "serve", "--backend", "openai-chat",
            "--base-url", args.base_url, "--endpoint", "/v1/chat/completions",
            "--model", MODEL, "--served-model-name", NAME, "--tokenizer", MODEL,
            "--tokenizer-mode", "deepseek_v41", "--trust-remote-code",
            "--dataset-name", "random", "--random-input-len", str(case["input"]),
            "--random-output-len", str(case["output"]), "--random-range-ratio", "0",
            "--random-prefix-len", "0", "--num-prompts", str(case["requests"]),
            "--max-concurrency", str(case["concurrency"]), "--request-rate", "inf",
            "--seed", str(case["seed"]), "--temperature", "0", "--ignore-eos",
            "--extra-body", '{"chat_template_kwargs":{"thinking":false}}',
            "--num-warmups", "0", "--ready-check-timeout-sec", "0",
            "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,95,99",
            "--disable-tqdm", "--save-result", "--save-detailed",
            "--result-dir", str(output), "--result-filename", name + ".json",
            "--metadata", "source_job=48075240", "benchmark_job=" + args.job_id,
            "workload=" + name, "thinking=false", "repeat=" + str(case["repeat"]),
        ]
        dump(output / (name + ".command.json"), command)
        (output / (name + ".command.sh")).write_text(shlex.join(command) + "\n")
        print(f"START {name}: input={case['input']} output={case['output']} c={case['concurrency']} n={case['requests']}", flush=True)
        started = time.time()
        with (output / (name + ".log")).open("w") as log:
            try:
                returncode = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                            timeout=1200).returncode
            except subprocess.TimeoutExpired:
                returncode = 124
        status = {"case": name, "returncode": returncode, "wall_seconds": time.time() - started,
                  "prefix_cache_reset": reset, "expected_requests": case["requests"]}
        result_path = output / (name + ".json")
        if result_path.exists():
            result = json.loads(result_path.read_text())
            status.update({key: result.get(key) for key in (
                "completed", "failed", "duration", "output_throughput", "total_output_tokens")})
            lengths = result.get("output_lens", [])
            status["fixed_output_lengths_verified"] = len(lengths) == case["requests"] and all(
                length == case["output"] for length in lengths)
        statuses.append(status)
        dump(output / "status.json", statuses)
        print("END " + json.dumps(status), flush=True)
        if returncode or status.get("completed") != case["requests"] or status.get("failed") != 0:
            raise RuntimeError(f"Benchmark {name} did not complete successfully; see its log and status.json")
    print("All official benchmark cases completed", flush=True)


if __name__ == "__main__":
    main()
