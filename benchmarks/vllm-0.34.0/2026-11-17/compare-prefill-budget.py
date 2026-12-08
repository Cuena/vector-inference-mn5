"""Compare archived 0.34 DeepSeek prefill budgets; no remote calls or jobs."""
import hashlib
import json
import re
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
paths = [HERE / f"deepseek-034-{name}.results.json" for name in ("local-cache", "prefill8192")]
old, new = [json.loads(p.read_text()) for p in paths]
checks = {key: old["provenance"][key] == new["provenance"][key] for key in old["provenance"]}
checks["suite"] = old["summary"]["suite"] == new["summary"]["suite"]
checks["suite_sha256"] = old["summary"]["suite_sha256"] == new["summary"]["suite_sha256"]
a, b = [dict(d["configuration"]["engine_args"]) for d in (old, new)]
assert a.pop("--max-num-batched-tokens") == 4096
assert b.pop("--max-num-batched-tokens") == 8192
checks["only_engine_change_is_prefill_budget"] = a == b
for key in ("env", "image_path", "bind", "num_nodes", "gpus_per_node", "time"):
    checks[key] = old["configuration"][key] == new["configuration"][key]
assert all(checks.values()), checks

records = []
for name in dict.fromkeys(c["case"] for c in new["summary"]["cases"] if c["measured"]):
    groups = [[c for c in d["summary"]["cases"] if c["case"] == name and c["measured"]]
              for d in (old, new)]
    record = {"case": name}
    for label, cases in zip(("prefill4096", "prefill8192"), groups):
        assert len(cases) == 3 and all(c["valid"] and c["metrics"]["failed"] == 0 for c in cases)
        record[label] = {}
        for key in ("output_throughput", "median_ttft_ms", "median_tpot_ms",
                    "spec_decode_acceptance_rate", "spec_decode_acceptance_length"):
            values = [c["metrics"][key] for c in cases]
            record[label][key] = {"median": median(values), "min": min(values), "max": max(values)}
        for key in ("input_lens", "output_lens"):
            values = [v for c in cases for v in c["metrics"][key]]
            record[label][key] = {"min": min(values), "max": max(values), "total": sum(values)}
    for key in ("seed",):
        assert all(x[key] == y[key] for x, y in zip(*groups))
    for key in ("input_lens", "output_lens"):
        equal = all(x["metrics"][key] == y["metrics"][key] for x, y in zip(*groups))
        record[f"same_{key}_per_repeat"] = equal
        if key == "input_lens" or not name.startswith("tasks-"):
            assert equal
    for key in ("output_throughput", "median_ttft_ms", "median_tpot_ms"):
        record[key + "_change_pct"] = 100 * (record["prefill8192"][key]["median"] / record["prefill4096"][key]["median"] - 1)
    records.append(record)

run = HERE / "deepseek-034-prefill8192-run"
cases = new["summary"]["cases"]
measured = [c for c in cases if c["measured"]]
assert len(measured) == 27 and sum(c["metrics"]["completed"] for c in measured) == 636
assert new["summary"]["state"] == "completed" and new["job"]["slurm_state"] == "COMPLETED"
for c in cases:
    name = c["case"] if not c["measured"] else f'{c["case"]}-r{c["repeat"]}'
    raw = json.loads((run / "results" / f"{name}.json").read_text())
    assert c["valid"] and c["metrics"]["failed"] == 0
    for key in ("completed", "failed", "input_lens", "output_lens", "output_throughput", "median_ttft_ms", "median_tpot_ms"):
        assert raw[key] == c["metrics"][key], (name, key)

log = re.sub(r"\x1b\[[0-9;]*m", "", (run / "server-49171959.out").read_text())
patterns = ("Available KV cache memory", "GPU KV cache size", "kv lcm block sizes", "Actual usage", "JIT compilation during inference", "Waiting up to")
(HERE / "deepseek-034-prefill8192.startup-excerpt.txt").write_text("\n".join(line for line in log.splitlines() if any(p in line for p in patterns)) + "\n")
assert "kv lcm block sizes 64" in log and "FileNotFoundError" not in log
manifest = {str(p.relative_to(run)): {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(run.rglob("*")) if p.is_file()}
(HERE / "deepseek-034-prefill8192.archive-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

result = {
    "baseline_job": "49163013", "candidate_job": "49171959",
    "matching_checks": checks, "changed_setting": {"--max-num-batched-tokens": [4096, 8192]},
    "source_files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    "aggregation": "Median/min/max of three official per-run metrics, not pooled percentiles.",
    "measured_requests": 636, "warmup_requests_excluded": 16, "failed_requests": 0,
    "raw_validation": "All 28 official result files match exported counts, token lengths, throughput, TTFT and TPOT.",
    "slurm": {"state": "COMPLETED", "exit_code": "0:0", "elapsed_seconds": 1844, "gpus": 8,
              "gpu_hours": 1844 * 8 / 3600, "extern_elapsed_seconds": 1846, "gpu_hours_including_extern": 1846 * 8 / 3600},
    "memory": {"prefill4096": {"available_kv_gib": 15.02, "kv_tokens": 5845408, "theoretical_262k_concurrency": 22.30, "peak_activation_gib": 2.70},
               "prefill8192": {"available_kv_gib": 13.75, "kv_tokens": 4021504, "theoretical_262k_concurrency": 15.34, "peak_activation_gib": 3.84},
               "scope": "Startup log reports, not measured concurrent 262K serving capacity or complete sampled peak memory."},
    "limitations": [
        "One allocation per setting, sequential repeats, different node addresses; no randomized crossover or fresh 4096 repeat.",
        "Cold _block_scores_kernel JIT warning in both runs; natural-EOS task outputs and DSpark acceptance vary.",
        "Short C1 prompts fit both prefill budgets, so their throughput gain cannot simply be attributed to fewer prefill chunks.",
        "32K TTFT improvement repeats consistently, but its output-throughput ranges overlap and acceptance differs.",
        "Suite does not measure sustained mixed long-prefill/decode queueing, prefix-enabled serving, or quality/tools/retrieval.",
        "Capacity cases are C1; the 8192 cache's theoretical 262K concurrency is below max-num-seqs=16.",
    ],
    "decision": "Retain 8192 as preferred opt-in 0.34 candidate for long prompts; keep verified 0.33 serving unchanged pending representative serving validation. No additional GPU job.",
    "results": records,
}
(HERE / "comparison-prefill4096-8192.json").write_text(json.dumps(result, indent=2) + "\n")
for r in records:
    print(f'{r["case"]:18} throughput {r["output_throughput_change_pct"]:+6.2f}%  TTFT {r["median_ttft_ms_change_pct"]:+6.2f}%  TPOT {r["median_tpot_ms_change_pct"]:+6.2f}%')
print(f"All matching/raw checks passed; archived {len(manifest)} files.")
