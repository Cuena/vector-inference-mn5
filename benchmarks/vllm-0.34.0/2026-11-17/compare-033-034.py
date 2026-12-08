"""Rebuild the historical DeepSeek 0.33/0.34 comparison from archived evidence."""
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD_PATH = ROOT / "benchmarks/deepseek-v4.1-flash-1017/2026-11-02/0.33.0-marlin-bench.results.json"
NEW_PATH = HERE / "deepseek-034-local-cache.results.json"
old, new = (json.loads(p.read_text()) for p in (OLD_PATH, NEW_PATH))
checks = {
    "suite_sha256": old["summary"]["suite_sha256"] == new["summary"]["suite_sha256"],
    "suite": old["summary"]["suite"] == new["summary"]["suite"],
}
for key in ("checkpoint_path", "checkpoint_metadata_sha256", "checkpoint_revisions",
            "datasets_sha256", "runner_sha256", "gpu_inventory"):
    checks[key] = old["provenance"][key] == new["provenance"][key]
assert all(checks.values()), checks

def normalized_args(data):
    args = dict(data["configuration"]["engine_args"])
    args.pop("--no-enable-prefix-caching", None)
    args.pop("--disable-prefix-caching", None)
    args.pop("--disable-extensible-kv-cache", None)
    return args

checks["engine_args_after_cache_flag_normalization"] = normalized_args(old) == normalized_args(new)
assert checks["engine_args_after_cache_flag_normalization"]
assert old["configuration"]["engine_args"]["--no-enable-prefix-caching"] is True
assert new["configuration"]["engine_args"]["--disable-prefix-caching"] is True
assert new["configuration"]["engine_args"]["--disable-extensible-kv-cache"] is True
checks["prefix_cache_off_both"] = True
old_log = (HERE / "control-48458878-startup-excerpt.txt").read_text()
new_log = (HERE / "deepseek-034-local-cache-run/server-49163013.out").read_text()
assert all("kv lcm block sizes 64" in log and "fp8_ds_mla" in log for log in (old_log, new_log))
checks["effective_kv_lcm_block_size_64_and_fp8_ds_mla_both"] = True

records = []
for name in dict.fromkeys(c["case"] for c in new["summary"]["cases"] if c["measured"]):
    groups = [[c for c in d["summary"]["cases"] if c["case"] == name and c["measured"]]
              for d in (old, new)]
    record = {"case": name}
    for label, cases in zip(("v033", "v034"), groups):
        assert len(cases) == 3 and all(c["valid"] and c["metrics"]["failed"] == 0 for c in cases)
        record[label] = {}
        for key in ("output_throughput", "median_ttft_ms", "median_tpot_ms",
                    "spec_decode_acceptance_rate", "spec_decode_acceptance_length"):
            values = [c["metrics"][key] for c in cases]
            record[label][key] = {"median": median(values), "min": min(values), "max": max(values)}
        for key in ("input_lens", "output_lens"):
            values = [v for c in cases for v in c["metrics"][key]]
            record[label][key] = {"min": min(values), "max": max(values), "total": sum(values)}
        record[label]["completed"] = sum(c["metrics"]["completed"] for c in cases)
    record["same_input_lengths_per_repeat"] = all(a["metrics"]["input_lens"] == b["metrics"]["input_lens"] for a, b in zip(*groups))
    record["same_output_lengths_per_repeat"] = all(a["metrics"]["output_lens"] == b["metrics"]["output_lens"] for a, b in zip(*groups))
    record["same_seeds"] = all(a["seed"] == b["seed"] for a, b in zip(*groups))
    assert record["same_input_lengths_per_repeat"] and record["same_seeds"]
    if not name.startswith("tasks-"):
        assert record["same_output_lengths_per_repeat"]
    for key in ("output_throughput", "median_ttft_ms", "median_tpot_ms"):
        record[key + "_change_pct"] = 100 * (record["v034"][key]["median"] / record["v033"][key]["median"] - 1)
    records.append(record)

raw_dir = HERE / "deepseek-034-local-cache-run/results"
measured = [c for c in new["summary"]["cases"] if c["measured"]]
assert len(measured) == 27
assert sum(c["metrics"]["completed"] for c in measured) == 636
assert new["summary"]["state"] == "completed"
for case in new["summary"]["cases"]:
    name = case["case"] if not case["measured"] else f'{case["case"]}-r{case["repeat"]}'
    raw = json.loads((raw_dir / f"{name}.json").read_text())
    assert raw["failed"] == 0
    for key in ("completed", "failed", "input_lens", "output_lens", "output_throughput"):
        assert raw[key] == case["metrics"][key], (name, key)

result = {
    "baseline_job": "48458878", "candidate_job": "49163013",
    "comparison_kind": "Historical matched workload; separate allocations on November 3 and 17, not an interleaved version-only experiment.",
    "source_files_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (OLD_PATH, NEW_PATH)},
    "matching_provenance": checks,
    "aggregation": "Median/min/max of three per-run official metrics; latency percentiles are not pooled.",
    "measured_requests": 636, "warmup_requests_excluded": 16, "failed_requests": 0,
    "slurm": {"state": "COMPLETED", "exit_code": "0:0", "elapsed_seconds": 1787,
              "allocated_gpus": 8, "gpu_hours": 1787 * 8 / 3600,
              "extern_elapsed_seconds": 1790, "gpu_hours_including_extern": 1790 * 8 / 3600},
    "raw_results_crosscheck": "All 28 official JSON files agree with exported case counts, token lengths and throughput; no request failures.",
    "differences": [
        "Official 0.34 image and benchmark dependencies replace 0.33 image plus readonly pandas bundle; Transformers/pandas versions differ.",
        "0.34 uses V2 runner and explicitly disables extensible KV; prefix cache is off in both, using their respective CLI aliases.",
        "0.34 Humming cache and temporary files are per-job/node-local; 0.33 control used its default shared cache.",
        "Recorded source fingerprints differ, but benchmark runtime SHA256 is identical.",
        "Natural-EOS task outputs differ; their throughput is not a fixed-output comparison.",
        "0.34 logs a Triton _block_scores_kernel compilation during inference; fixed warmup is unchanged.",
    ],
    "limitations": [
        "One allocation per image with three sequential repeats; node/system and cold-cache effects cannot be separated from version changes.",
        "Checkpoint metadata/revision and corpus match; weight shards were not rehashed individually.",
        "262K requests verify capacity, not retrieval or answer quality. No general tool/quality validation or prefix-enabled serving validation.",
        "No broad speedup: fixed C1/C4 slower, C16 flat, long generation faster. No serving promotion or extra GPU job.",
    ],
    "results": records,
}
(HERE / "comparison-033-034.json").write_text(json.dumps(result, indent=2) + "\n")
for r in records:
    x, y = (r[k]["output_throughput"]["median"] for k in ("v033", "v034"))
    print(f'{r["case"]:18} {x:8.3f} {y:8.3f} {r["output_throughput_change_pct"]:+6.2f}%')
print("All provenance, raw-result and fixed-length checks passed.")
