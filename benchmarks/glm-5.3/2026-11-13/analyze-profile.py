"""Summarize GPU kernels only; CPU annotations overlap and must not be added."""

import gzip
import hashlib
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
groups = defaultdict(list)
inventory = []
for path in sorted((ROOT / "profile/traces").iterdir()):
    inventory.append({"file": path.name, "bytes": path.stat().st_size,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    match = re.search(r"_rank(\d+)\.(\d+)\.pt\.trace\.json\.gz$", path.name)
    if match:
        groups[int(match[1])].append((int(match[2]), path))
assert set(groups) == set(range(16))
rows = []
for rank, paths in sorted(groups.items()):
    assert len(paths) == 2
    # Server log confirms first start/stop pair is C1, second pair is C16.
    for case, (_, path) in zip(("c1", "c16"), sorted(paths), strict=True):
        with gzip.open(path, "rt") as source:
            events = json.load(source)["traceEvents"]
        durations = defaultdict(float)
        counts = defaultdict(int)
        for event in events:
            if event.get("cat") == "kernel" and event.get("ph") == "X":
                durations[event["name"]] += event["dur"] / 1000
                counts[event["name"]] += 1
        total = sum(durations.values())
        assert total > 0
        def collective(pattern):
            names = [name for name in durations if pattern in name]
            ms = sum(durations[name] for name in names)
            return {"ms": ms, "percent_kernel_duration": 100 * ms / total,
                    "calls": sum(counts[name] for name in names)}
        rows.append({"rank": rank, "case": case, "trace": path.name,
                     "kernel_ms": total, "kernel_events": sum(counts.values()),
                     "allreduce": collective("ncclDevKernel_AllReduce"),
                     "allreduce_ring": collective("ncclDevKernel_AllReduce_bf16_RING"),
                     "allreduce_tree": collective("ncclDevKernel_AllReduce_bf16_TREE"),
                     "top_kernels": [{"name": name, "ms": ms,
                                      "percent_kernel_duration": 100 * ms / total,
                                      "calls": counts[name]}
                                     for name, ms in sorted(durations.items(),
                                                            key=lambda item: -item[1])[:12]]})
        del events
summary = {}
for case in ("c1", "c16"):
    selected = [row for row in rows if row["case"] == case]
    summary[case] = {}
    for field in ("allreduce", "allreduce_ring", "allreduce_tree"):
        values = [row[field]["percent_kernel_duration"] for row in selected]
        summary[case][field + "_percent"] = {
            "median": statistics.median(values), "min": min(values), "max": max(values)}
result = {
    "job_id": "49010083", "diagnostic_only": True,
    "method": "Sum durations of Chrome trace X events whose category is kernel, per rank and case. Never sum CPU annotations with kernels.",
    "limitations": ["Instrumented short 128-output workload; not a production throughput measurement.",
                    "Collective kernel duration includes synchronization/waiting, not only data transfer.",
                    "Summed kernel duration is not wall time; concurrent kernels can overlap.",
                    "Case mapping follows chronological trace filenames and logged profiler API start/stop order."],
    "inventory": inventory, "total_bytes": sum(item["bytes"] for item in inventory),
    "summary": summary, "ranks": rows}
(ROOT / "profile-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"files": len(inventory), "bytes": result["total_bytes"], "summary": summary}, indent=2))
