#!/usr/bin/env python3
"""Bounded OpenAI streaming benchmark; works on an SSH login host with stdlib only."""

import argparse
import concurrent.futures
import datetime
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def headers(config):
    """Build request headers without including credentials in benchmark output."""
    result = {"Content-Type": "application/json"}
    if config.get("api_key"):
        result["Authorization"] = "Bearer " + config["api_key"]
    return result


def consume_stream(lines, start, clock=time.perf_counter):
    """Use server token usage, including reasoning; stream events are not tokens."""
    first = last = None
    usage = finish = None
    done = False
    for raw in lines:
        if not raw.startswith(b"data: "):
            continue
        payload = raw[6:].strip()
        if payload == b"[DONE]":
            done = True
            break
        event = json.loads(payload)
        if event.get("error"):
            raise RuntimeError(str(event["error"]))
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                last = clock()
                if first is None:
                    first = last
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    elapsed = clock() - start
    if not done or not usage or first is None or finish is None:
        raise RuntimeError(
            "Incomplete stream: expected DONE, text, usage, and finish reason"
        )
    tokens = usage.get("completion_tokens", 0)
    if tokens <= 0:
        raise RuntimeError("Server reported no generated tokens")
    details = usage.get("completion_tokens_details") or {}
    return {
        "completion_tokens": tokens,
        "reasoning_tokens": details.get("reasoning_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "elapsed_s": elapsed,
        "ttft_ms": 1000 * (first - start),
        "decode_tokens_s_estimate": (tokens - 1) / (last - first)
        if last > first
        else None,
        "finish_reason": finish,
    }


def request(config, max_tokens=None):
    """Run one streamed, deterministic request with a bounded output budget."""
    body = {
        "model": config["model"],
        "messages": [{"role": "user", "content": config["prompt"]}],
        "temperature": 0,
        "max_tokens": max_tokens or config["max_tokens"],
        "chat_template_kwargs": {"thinking": config["thinking"]},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        config["base_url"] + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers(config),
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=config["timeout"]) as response:
        return consume_stream(response, start)


def metrics(config):
    """Read relevant model counters, or return None when metrics are unavailable."""
    req = urllib.request.Request(
        config["base_url"] + "/metrics", headers=headers(config)
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            lines = response.read().decode().splitlines()
    except Exception:
        return None
    values = {}
    for line in lines:
        if line.startswith("#") or f'model_name="{config["model"]}"' not in line:
            continue
        name = line.split("{", 1)[0]
        if name in {
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total",
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
        }:
            values[name] = values.get(name, 0) + float(line.rsplit(" ", 1)[1])
    return values


def acceptance_delta(before, after):
    """Calculate interval acceptance rather than using lifetime server totals."""
    if before is None or after is None:
        return None
    names = {
        "rounds": "vllm:spec_decode_num_drafts_total",
        "drafted": "vllm:spec_decode_num_draft_tokens_total",
        "accepted": "vllm:spec_decode_num_accepted_tokens_total",
    }
    if any(name not in before or name not in after for name in names.values()):
        return None
    delta = {key: after[name] - before[name] for key, name in names.items()}
    if any(value < 0 for value in delta.values()):
        raise RuntimeError("Server counters reset during the benchmark")
    delta["acceptance_fraction"] = (
        delta["accepted"] / delta["drafted"] if delta["drafted"] else None
    )
    delta["accepted_per_round"] = (
        delta["accepted"] / delta["rounds"] if delta["rounds"] else None
    )
    return delta


def benchmark(config):
    """Warm up, measure repeated batches, and emit a report without credentials."""
    # Exclude the short warmup request from measured times and counter deltas.
    request(config, min(128, config["max_tokens"]))
    report = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "config": {key: value for key, value in config.items() if key != "api_key"},
        "notes": "Short repeated-prompt batches; prefix caching may be active. "
        "Acceptance deltas include any simultaneous external traffic. "
        "Decode rates use streamed text timing and server completion-token usage.",
        "cases": [],
    }
    for concurrency in config["concurrency"]:
        before = metrics(config)
        rows = []
        wall = 0.0
        for _ in range(config["repeats"]):
            start = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                rows.extend(pool.map(lambda _: request(config), range(concurrency)))
            wall += time.perf_counter() - start
        after = metrics(config)
        ttfts = sorted(row["ttft_ms"] for row in rows)
        decode = [
            row["decode_tokens_s_estimate"]
            for row in rows
            if row["decode_tokens_s_estimate"] is not None
        ]
        case = {
            "concurrency": concurrency,
            "requests": len(rows),
            "completion_tokens": sum(row["completion_tokens"] for row in rows),
            "batch_wall_s": wall,
            "aggregate_tokens_s": sum(row["completion_tokens"] for row in rows) / wall,
            "median_ttft_ms": statistics.median(ttfts),
            "p95_ttft_ms": ttfts[math.ceil(len(ttfts) * 0.95) - 1],
            "median_request_s": statistics.median(row["elapsed_s"] for row in rows),
            "median_decode_tokens_s_estimate": statistics.median(decode)
            if decode
            else None,
            "acceptance_delta": acceptance_delta(before, after),
            "metrics_before": before,
            "metrics_after": after,
            "requests_detail": rows,
        }
        report["cases"].append(case)
        print(
            json.dumps(
                {
                    key: value
                    for key, value in case.items()
                    if key not in {"requests_detail", "metrics_before", "metrics_after"}
                }
            ),
            file=sys.stderr,
            flush=True,
        )
    print(json.dumps(report, indent=2), flush=True)


def positive_int(value):
    """Reject nonpositive request counts and budgets at argument parsing time."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Must be a positive integer")
    return number


def main():
    """Run locally or send the same stdlib worker through an authenticated SSH host."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Server root, without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--ssh", help="Run the HTTP client on this SSH host")
    parser.add_argument(
        "--concurrency", nargs="+", type=positive_int, default=[1, 4, 16]
    )
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--max-tokens", type=positive_int, default=512)
    parser.add_argument("--timeout", type=positive_int, default=120)
    parser.add_argument("--thinking", choices=["on", "off"], default="on")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = {
        "base_url": args.base_url.rstrip("/"),
        "model": args.model,
        "api_key": os.environ.get("VEC_INF_API_KEY", ""),
        "concurrency": args.concurrency,
        "repeats": args.repeats,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "thinking": args.thinking == "on",
        "prompt": args.prompt_file.read_text()
        if args.prompt_file
        else (
            "List the integers from 1 through 300 in order, separated by commas. "
            "Do not skip any integers."
        ),
    }
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    output = args.output.open("x")
    try:
        with output:
            run_worker(args, config, output)
    except BaseException:
        args.output.unlink(missing_ok=True)
        raise


def run_worker(args, config, output):
    """Run the benchmark worker with credentials on stdin and results on stdout."""
    if args.ssh:
        # Keep credentials in stdin, never in SSH argv or generated reports.
        command = "python3 -c " + shlex.quote(Path(__file__).read_text()) + " --worker"
        subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=12",
                "--",
                args.ssh,
                command,
            ],
            input=json.dumps(config),
            text=True,
            stdout=output,
            check=True,
        )
    else:
        # Same worker path locally, retaining one JSON output format.
        subprocess.run(
            [sys.executable, __file__, "--worker"],
            input=json.dumps(config),
            text=True,
            stdout=output,
            check=True,
        )


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--worker"]:
            benchmark(json.load(sys.stdin))
        else:
            main()
    except subprocess.CalledProcessError as exc:
        print(
            f"Benchmark worker failed (exit {exc.returncode}); no report saved.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    except (urllib.error.URLError, RuntimeError, ValueError, OSError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
