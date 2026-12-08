"""Summarize DeepSeek-V4.1-Flash-1017 GPU kernel categories and wall-time utilization."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def classify(name: str, cat: str) -> str:
    low = name.lower()
    if cat == "gpu_memcpy" or "memcpy" in low or "memset" in low:
        return "memcpy_memset"
    if "nccl" in low and "allreduce" in low:
        if "ring" in low:
            return "nccl_allreduce_ring"
        if "tree" in low:
            return "nccl_allreduce_tree"
        return "nccl_allreduce_other"
    if "nccl" in low:
        return "nccl_other"
    if "marlin" in low:
        return "marlin"
    if "humming" in low:
        return "humming"
    if "deep_gemm" in low or "deepgemm" in low:
        return "deep_gemm"
    if "flash" in low or "mla" in low or "fmha" in low or "attention" in low or "indexer" in low or "topk" in low or "top_k" in low or "block_scores" in low:
        return "attention_indexer"
    if "engram" in low or "gather" in low or "embedding" in low:
        return "engram_embed"
    if "nvjet" in low or "cublas" in low or "cutlass" in low or "gemm" in low:
        return "other_gemm"
    if "rms" in low or "norm" in low or "quant" in low or "rope" in low or "act_and_mul" in low or "silu" in low or "gelu" in low or "swiglu" in low:
        return "norm_quant_act_rope"
    return "other_kernel"


def merge_intervals(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    total = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def analyze(traces_dir: Path, out_path: Path, job_id: str) -> None:
    groups: dict[int, list[tuple[int, Path]]] = defaultdict(list)
    inventory = []
    for path in sorted(traces_dir.iterdir()):
        if not path.is_file():
            continue
        inventory.append(
            {
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        m = re.search(r"_rank(\d+)\.(\d+)\.pt\.trace\.json\.gz$", path.name)
        if m:
            groups[int(m[1])].append((int(m[2]), path))

    assert set(groups) == set(range(8)), f"Expected 8 ranks, got {sorted(groups)}"
    case_names = ("c1", "c4", "c16")
    rows = []
    for rank, paths in sorted(groups.items()):
        sorted_paths = sorted(paths)
        assert len(sorted_paths) == len(case_names), (
            f"Rank {rank}: expected {len(case_names)} traces, got {len(sorted_paths)}"
        )
        for case, (_, path) in zip(case_names, sorted_paths, strict=True):
            with gzip.open(path, "rt") as f:
                events = json.load(f)["traceEvents"]
            durations: dict[str, float] = defaultdict(float)
            counts: dict[str, int] = defaultdict(int)
            cat_ms: dict[str, float] = defaultdict(float)
            cat_calls: dict[str, int] = defaultdict(int)
            gpu_intervals: list[tuple[float, float]] = []
            for ev in events:
                if ev.get("ph") != "X":
                    continue
                cat = ev.get("cat", "")
                if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
                    continue
                dur = float(ev.get("dur", 0.0))
                ts = float(ev.get("ts", 0.0))
                name = str(ev.get("name", ""))
                ms = dur / 1000.0
                durations[name] += ms
                counts[name] += 1
                bucket = classify(name, cat)
                cat_ms[bucket] += ms
                cat_calls[bucket] += 1
                if dur > 0:
                    gpu_intervals.append((ts, ts + dur))
            total_ms = sum(durations.values())
            busy_us = merge_intervals(gpu_intervals)
            span_us = (
                max(e for _, e in gpu_intervals) - min(s for s, _ in gpu_intervals)
                if gpu_intervals
                else 0.0
            )
            gpu_util_pct = (100.0 * busy_us / span_us) if span_us > 0 else 0.0
            rows.append(
                {
                    "rank": rank,
                    "case": case,
                    "trace": path.name,
                    "gpu_event_ms": total_ms,
                    "gpu_busy_ms": busy_us / 1000.0,
                    "trace_span_ms": span_us / 1000.0,
                    "gpu_busy_pct_of_span": gpu_util_pct,
                    "gpu_events": sum(counts.values()),
                    "categories_ms": dict(sorted(cat_ms.items(), key=lambda x: -x[1])),
                    "categories_pct": {
                        k: 100.0 * v / total_ms for k, v in sorted(cat_ms.items(), key=lambda x: -x[1])
                    } if total_ms > 0 else {},
                    "categories_calls": dict(cat_calls),
                    "top_kernels": [
                        {
                            "name": name,
                            "ms": ms,
                            "pct": 100.0 * ms / total_ms if total_ms > 0 else 0.0,
                            "calls": counts[name],
                            "category": classify(name, "kernel"),
                        }
                        for name, ms in sorted(durations.items(), key=lambda x: -x[1])[:20]
                    ],
                }
            )
            del events

    summary = {}
    all_cats = sorted({k for r in rows for k in r["categories_pct"]})
    for case in case_names:
        sel = [r for r in rows if r["case"] == case]
        summary[case] = {
            "gpu_busy_pct_of_span": {
                "median": statistics.median(r["gpu_busy_pct_of_span"] for r in sel),
                "min": min(r["gpu_busy_pct_of_span"] for r in sel),
                "max": max(r["gpu_busy_pct_of_span"] for r in sel),
            },
            "trace_span_ms_median": statistics.median(r["trace_span_ms"] for r in sel),
            "gpu_event_ms_median": statistics.median(r["gpu_event_ms"] for r in sel),
            "categories_pct_median": {
                c: round(statistics.median(r["categories_pct"].get(c, 0.0) for r in sel), 2)
                for c in all_cats
            },
        }

    result = {
        "job_id": job_id,
        "diagnostic_only": True,
        "inventory": inventory,
        "total_bytes": sum(i["bytes"] for i in inventory),
        "summary": summary,
        "ranks": rows,
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"files": len(inventory), "bytes": result["total_bytes"], "summary": summary}, indent=2))


if __name__ == "__main__":
    traces_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    job_id = sys.argv[3]
    analyze(traces_dir, out_path, job_id)
