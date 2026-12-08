#!/usr/bin/env python3
"""Summarize saved official vLLM bench JSON without replacing its measurements."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root = args.results
    cases = json.loads((root / "matrix.json").read_text())
    rows = []
    groups = {}
    for case in cases:
        if not case["measured"]:
            continue
        path = root / (case["name"] + ".json")
        if not path.exists():
            raise RuntimeError(f"Missing result: {path}")
        result = json.loads(path.read_text())
        if result["failed"] or result["completed"] != case["requests"]:
            raise RuntimeError(f"Failed or incomplete case: {path}")
        inputs = result["input_lens"]
        outputs = result["output_lens"]
        if len(outputs) != case["requests"] or any(n != case["output"] for n in outputs):
            raise RuntimeError(f"Output length differs from requested length: {path}")
        row = {
            "case": case["name"], "repeat": case["repeat"], "seed": case["seed"],
            "requested_input_tokens": case["input"], "output_tokens_per_request": case["output"],
            "concurrency": case["concurrency"], "requests": case["requests"],
            "actual_input_min": min(inputs), "actual_input_max": max(inputs),
            "actual_input_mean": statistics.mean(inputs),
            "completed": result["completed"], "failed": result["failed"],
            "duration_s": result["duration"],
            "output_tokens_per_s": result["output_throughput"],
            "requests_per_s": result["request_throughput"],
            "ttft_p50_ms": result["p50_ttft_ms"], "ttft_p95_ms": result["p95_ttft_ms"],
            "tpot_p50_ms": result["p50_tpot_ms"], "tpot_p95_ms": result["p95_tpot_ms"],
            "e2el_p50_ms": result["p50_e2el_ms"], "e2el_p95_ms": result["p95_e2el_ms"],
            "capacity_check_only": case.get("capacity_check_only", False),
        }
        for key in ("spec_decode_acceptance_rate", "spec_decode_acceptance_length"):
            row[key] = result.get(key)
        rows.append(row)
        group = (case["input"], case["output"], case["concurrency"])
        groups.setdefault(group, []).append(row)
    with (root / "per-run-summary.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate = []
    for (input_len, output_len, concurrency), runs in groups.items():
        entry = {
            "requested_input_tokens": input_len, "output_tokens_per_request": output_len,
            "concurrency": concurrency, "runs": len(runs),
            "requests": sum(run["requests"] for run in runs),
            "actual_input_min": min(run["actual_input_min"] for run in runs),
            "actual_input_max": max(run["actual_input_max"] for run in runs),
            "capacity_check_only": runs[0]["capacity_check_only"],
        }
        for metric in ("output_tokens_per_s", "ttft_p50_ms", "ttft_p95_ms",
                       "tpot_p50_ms", "tpot_p95_ms", "e2el_p50_ms", "e2el_p95_ms"):
            values = [run[metric] for run in runs]
            entry[metric + "_median_across_runs"] = statistics.median(values)
            entry[metric + "_min_across_runs"] = min(values)
            entry[metric + "_max_across_runs"] = max(values)
        aggregate.append(entry)
    payload = {
        "aggregation": "Median of per-run official metrics; min/max reflect run variation. Percentiles are not pooled across runs.",
        "workload": "Synthetic random-token prompts, streamed chat, thinking=false, temperature=0, fixed output length, ignore_eos, infinite offered rate bounded by concurrency.",
        "interpretation": "Output throughput includes prefill and is aggregate across all concurrent requests. TPOT excludes the first token. Long-input cases have three observations; capacity check has one and is not a throughput claim.",
        "completed_measured_requests": sum(row["completed"] for row in rows),
        "failed_measured_requests": sum(row["failed"] for row in rows),
        "results": aggregate,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("Input / output | C | Requests | Output tok/s (median; range) | TTFT p50 ms | TPOT p50 ms")
    for row in aggregate:
        print(f"{row['requested_input_tokens']} / {row['output_tokens_per_request']} | "
              f"{row['concurrency']} | {row['requests']} | "
              f"{row['output_tokens_per_s_median_across_runs']:.1f} "
              f"({row['output_tokens_per_s_min_across_runs']:.1f}–{row['output_tokens_per_s_max_across_runs']:.1f}) | "
              f"{row['ttft_p50_ms_median_across_runs']:.1f} | "
              f"{row['tpot_p50_ms_median_across_runs']:.2f}")


if __name__ == "__main__":
    main()
