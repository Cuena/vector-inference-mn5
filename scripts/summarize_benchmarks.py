#!/usr/bin/env python3
"""Build a local benchmark ledger from retained results; never contact Slurm."""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import yaml


_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import plot_benchmarks  # noqa: E402


NOTES = {
    "DeepSeek": "deepseek-v4.1-notes.md",
    "Kimi": "kimi-k2.6-notes.md",
    "gpt-oss": "gpt-oss-120b-notes.md",
    "Llama-3.2": "llama-3.2-3b-notes.md",
    "Nemotron": "nemotron-super-notes.md",
    "GLM-5.3-Flash": "glm-5.3-flash-notes.md",
    "GLM-5.3": "glm-5.3-notes.md",
    "Inkling": "inkling-2-mini-notes.md",
    "NemoChonk": "nemochonk-notes.md",
}


def read(path):
    """Read an optional JSON input, reporting malformed retained evidence."""
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError) as exc:
        raise ValueError(f"Cannot read benchmark evidence {path}: {exc}") from exc


def mapping(value):
    """Normalize legacy JSON-valued serving arguments."""
    if isinstance(value, str):
        return json.loads(value)
    return value if isinstance(value, dict) else {}


def day(timestamp, path):
    """Display benchmark dates in the user's Madrid timezone."""
    if timestamp:
        return (
            datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            .astimezone(ZoneInfo("Europe/Madrid"))
            .date()
            .isoformat()
        )
    match = re.search(r"\d{4}-\d{2}-\d{2}", str(path))
    return match[0] if match else ""


def relative(path, repo):
    """Return a repository-relative evidence path."""
    return path.relative_to(repo).as_posix()


def finite(value):
    """Recognize finite numeric metrics."""
    return isinstance(value, (int, float)) and math.isfinite(value)


def bounds(values):
    """Summarize actual token-count ranges."""
    values = [v for v in values if finite(v)]
    return {"min": min(values), "max": max(values)} if values else None


def context(config):
    """Extract effective serving settings rather than stale variant labels."""
    args = config.get("engine_args", config.get("vllm_args", {}))
    env = config.get("env", {}) if isinstance(config.get("env"), dict) else {}
    spec = mapping(args.get("--speculative-config"))
    cache = (
        "off"
        if args.get("--no-enable-prefix-caching")
        or args.get("--disable-prefix-caching")
        else ("on" if args.get("--enable-prefix-caching") else "default")
    )
    extensible_kv = False if args.get("--disable-extensible-kv-cache") else None
    return {
        "context_limit": args.get("--max-model-len"),
        "tp": args.get("--tensor-parallel-size"),
        "pp": args.get("--pipeline-parallel-size", 1),
        "dp": args.get("--data-parallel-size"),
        "moe_backend": args.get("--moe-backend", "auto"),
        "attention_backend": args.get("--attention-backend"),
        "speculation": (
            f"{spec.get('method', 'draft')}:{spec.get('num_speculative_tokens', '?')}"
            if spec
            else "off"
        ),
        "draft_sample_method": spec.get("draft_sample_method") if spec else None,
        "prefix_cache": cache,
        "kv_dtype": args.get("--kv-cache-dtype", "auto"),
        "extensible_kv_cache": extensible_kv,
        "cudagraph_capture_size": args.get("--max-cudagraph-capture-size"),
        **(
            {"swa_bounded_replay": False} if args.get("--no-swa-bounded-replay") else {}
        ),
        "batch_tokens": args.get("--max-num-batched-tokens"),
        "max_sequences": args.get("--max-num-seqs"),
        "nccl_ib_hca": env.get("NCCL_IB_HCA"),
        "nccl_algo": env.get("NCCL_ALGO"),
        "nccl_symm_mem": env.get("VLLM_USE_NCCL_SYMM_MEM"),
        "disabled_kernels": env.get("VLLM_DISABLED_KERNELS"),
        "image_path": config.get("image_path", ""),
    }


def _vllm_version_from_image(image_path):
    """Extract a vLLM semantic version from a Singularity image path."""
    match = re.search(r"vllm[_-]openai[_-](\d+\.\d+\.\d+)", str(image_path or ""))
    return match[1] if match else None


def load_verified_catalog(repo):
    """Load verified serving profiles from MareNostrum 5 models.yaml."""
    catalog_path = repo / "vec_inf/config/marenostrum5/models.yaml"
    if not catalog_path.is_file():
        return {}
    raw = yaml.safe_load(catalog_path.read_text()) or {}
    models = raw.get("models", {})
    if not isinstance(models, dict):
        return {}
    verified = {}
    for name, cfg in models.items():
        if not isinstance(cfg, dict):
            continue
        gpus_per_node = int(cfg.get("gpus_per_node", 0) or 0)
        num_nodes = int(cfg.get("num_nodes", 1) or 1)
        ctx = context(cfg)
        verified[name] = {
            "model": name,
            "model_family": cfg.get("model_family"),
            "model_variant": cfg.get("model_variant"),
            "model_type": cfg.get("model_type"),
            "gpus": gpus_per_node * num_nodes or None,
            "gpus_per_node": gpus_per_node or None,
            "nodes": num_nodes,
            "vllm_version": _vllm_version_from_image(ctx.get("image_path")),
            "vllm_args": cfg.get("vllm_args", {}),
            "env": cfg.get("env", {}),
            **ctx,
        }
    return verified


VERIFIED_MATCH_KEYS = (
    "vllm_version",
    "gpus",
    "tp",
    "pp",
    "dp",
    "moe_backend",
    "attention_backend",
    "speculation",
    "draft_sample_method",
    "prefix_cache",
    "kv_dtype",
    "extensible_kv_cache",
    "cudagraph_capture_size",
    "batch_tokens",
    "max_sequences",
    "nccl_ib_hca",
    "nccl_algo",
    "nccl_symm_mem",
    "disabled_kernels",
)


def _norm_match_value(key, value):
    """Normalize equivalent default values when matching verified profiles."""
    if key == "pp" and value in (None, 1, "1"):
        return 1
    if key == "dp" and value in (None, 1, "1"):
        return 1
    if key in ("moe_backend", "kv_dtype") and value in (None, "", "auto"):
        return "auto"
    if key == "nccl_symm_mem" and value in (None, "", "0", 0, False):
        return "0"
    if key == "extensible_kv_cache" and value is not False:
        return True
    return value


def matches_verified_profile(job, verified_models):
    """Return True when a completed trial matches the verified models.yaml config."""
    profile = verified_models.get(job.get("model"))
    if not profile or not job.get("completed"):
        return False
    return all(
        _norm_match_value(key, job.get(key)) == _norm_match_value(key, profile.get(key))
        for key in VERIFIED_MATCH_KEYS
    )


def accounting(job_id, directory, repo):
    """Use recorded allocation accounting, never infer live scheduler status."""
    for parent in (directory, *directory.parents):
        if parent == repo.parent:
            break
        for name in ("accounting.txt", "slurm-accounting.txt"):
            path = parent / name
            if not path.is_file():
                continue
            lines = path.read_text().splitlines()
            header = (
                lines[0].split("|") if lines and lines[0].startswith("JobID|") else None
            )
            for line in lines:
                parts = line.split("|")
                if not parts or parts[0] != job_id:
                    continue
                if header:
                    row = dict(zip(header, parts))
                    return {"state": row.get("State"), "elapsed": row.get("Elapsed")}
                # Our compact sacct exports use JobID,State,ExitCode,Elapsed,TRES.
                return (
                    {"state": parts[1], "elapsed": parts[3]} if len(parts) >= 4 else {}
                )
    return {}


def modern_rows(summary, job):
    """Retain one row per measured case, preserving repeat aggregates."""
    suite = summary.get("suite", {})
    definitions = {c["name"]: c for c in suite.get("cases", [])}
    result = []
    for aggregate in summary.get("results", []):
        name = aggregate["case"]
        args = {**suite.get("args", {}), **definitions.get(name, {}).get("args", {})}
        runs = [
            c
            for c in summary.get("cases", [])
            if c.get("measured") and c.get("valid") and c["case"] == name
        ]
        inputs = [n for c in runs for n in c.get("metrics", {}).get("input_lens", [])]
        outputs = [n for c in runs for n in c.get("metrics", {}).get("output_lens", [])]
        capacity = "capacity" in name.lower()
        profiled = args.get("--profile") is True
        body = mapping(args.get("--extra-body"))
        dataset_name = args.get("--dataset-name", "unknown")
        if dataset_name == "prefix_repetition":
            prefix_len = args.get("--prefix-repetition-prefix-len", 256)
            suffix_len = args.get("--prefix-repetition-suffix-len", 256)
            req_in = (
                prefix_len + suffix_len
                if isinstance(prefix_len, int) and isinstance(suffix_len, int)
                else None
            )
            out_budget = args.get("--prefix-repetition-output-len", 128)
            prefix_tokens = prefix_len if isinstance(prefix_len, int) else None
        else:
            req_in = args.get("--input-len", args.get("--random-input-len"))
            out_budget = args.get(
                "--output-len",
                args.get("--random-output-len", args.get("--custom-output-len")),
            )
            raw_prefix = args.get("--random-prefix-len")
            prefix_tokens = (
                raw_prefix if isinstance(raw_prefix, int) and raw_prefix > 0 else None
            )
        row = {
            "job_id": job["job_id"],
            "case": name,
            "dataset": dataset_name,
            "dataset_path": args.get("--dataset-path"),
            "concurrency": args.get("--max-concurrency"),
            "repeats": aggregate.get("runs"),
            "completed_requests": aggregate.get("completed"),
            "requested_input_tokens": req_in,
            **({"prefix_tokens": prefix_tokens} if prefix_tokens is not None else {}),
            "output_token_budget": out_budget,
            "actual_input_tokens": bounds(inputs),
            "actual_output_tokens": bounds(outputs),
            "fixed_output_budget": dataset_name in ("random", "prefix_repetition")
            or args.get("--ignore-eos") is True,
            "temperature": args.get("--temperature"),
            "request_rate": args.get("--request-rate"),
            "reasoning_controls": {
                k: v
                for k, v in body.items()
                if k in ("chat_template_kwargs", "reasoning_effort")
            },
            "capacity_only": capacity,
            "profiling_instrumented": profiled,
            "eligible_for_performance_comparison": (
                job["completed"] and not capacity and not profiled
            ),
            "output_tok_s": aggregate.get("output_throughput"),
            "ttft_p50_ms": aggregate.get("median_ttft_ms"),
            "ttft_p95_ms": aggregate.get("p95_ttft_ms"),
            "ttft_p99_ms": aggregate.get("p99_ttft_ms"),
            "tpot_p50_ms": aggregate.get("median_tpot_ms"),
            "tpot_p95_ms": aggregate.get("p95_tpot_ms"),
            "tpot_p99_ms": aggregate.get("p99_tpot_ms"),
            "itl_p50_ms": aggregate.get("median_itl_ms"),
            "itl_p95_ms": aggregate.get("p95_itl_ms"),
            "itl_p99_ms": aggregate.get("p99_itl_ms"),
            "e2e_p50_ms": aggregate.get("median_e2el_ms"),
            "e2e_p95_ms": aggregate.get("p95_e2el_ms"),
            "e2e_p99_ms": aggregate.get("p99_e2el_ms"),
            "draft_acceptance_percent": aggregate.get("spec_decode_acceptance_rate"),
            "accepted_sequence_length": aggregate.get("spec_decode_acceptance_length"),
        }
        result.append(row)
    return result


def legacy_rows(summary, job):
    """Read the retained pre-CLI DeepSeek summary without mixing its protocol."""
    rows = []
    for item in summary["results"]:
        capacity = item.get("capacity_check_only", False)
        row = {
            "job_id": job["job_id"],
            "case": f"{'capacity' if capacity else 'random'}-{item['requested_input_tokens']}-{item['output_tokens_per_request']}-c{item['concurrency']}",
            "dataset": "random",
            "concurrency": item["concurrency"],
            "repeats": item["runs"],
            "completed_requests": item["requests"],
            "requested_input_tokens": item["requested_input_tokens"],
            "output_token_budget": item["output_tokens_per_request"],
            "actual_input_tokens": {
                "min": item["actual_input_min"],
                "max": item["actual_input_max"],
            },
            "actual_output_tokens": {
                "min": item["output_tokens_per_request"],
                "max": item["output_tokens_per_request"],
            },
            "fixed_output_budget": True,
            "capacity_only": capacity,
            "reasoning_controls": {"chat_template_kwargs": {"thinking": False}},
            "temperature": 0,
            "request_rate": "inf",
            "eligible_for_performance_comparison": job["completed"] and not capacity,
        }
        for target, source in (
            ("output_tok_s", "output_tokens_per_s"),
            ("ttft_p50_ms", "ttft_p50_ms"),
            ("tpot_p50_ms", "tpot_p50_ms"),
            ("e2e_p50_ms", "e2el_p50_ms"),
        ):
            row[target] = {
                key: item.get(f"{source}_{key}_across_runs")
                for key in ("median", "min", "max")
            }
        rows.append(row)
    return rows


def result_record(path, payload, repo):
    """Normalize one modern or legacy retained result."""
    summary = payload.get("summary", payload)
    modern = "suite" in summary and "cases" in summary
    legacy = "completed_measured_requests" in summary and "results" in summary
    if not (modern or legacy):
        return None
    directory = path.parent
    config = (
        payload.get("configuration")
        or read(directory / "resolved-serving-config.json")
        or read(directory / "serving-config.json")
        or read(directory.parent / "serving-config.json")
    )
    provenance = payload.get("provenance") or read(directory / "provenance.json")
    external_job = payload.get("job", {})
    job_id = str(
        summary.get("job_id")
        or external_job.get("job_id")
        or provenance.get("benchmark_job_id")
        or ""
    )
    if not job_id:
        raise ValueError(f"Benchmark job ID missing: {path}")
    saved_accounting = accounting(job_id, directory, repo)
    state = (
        summary.get("state")
        or external_job.get("state")
        or saved_accounting.get("state", "unknown").lower()
    )
    scheduler_state = external_job.get("slurm_state") or saved_accounting.get("state")
    completed = state == "completed" and scheduler_state in (None, "COMPLETED")
    # Respect an exported failure flag, including a post-runtime Slurm failure.
    completed = completed and summary.get("eligible_for_comparison", True)
    model = (
        summary.get("model_name")
        or external_job.get("model_name")
        or config.get("model_name", "unknown")
    )
    validation = read(directory / "validation.json")
    warnings = []
    for check in validation.get("checks", []):
        if not check.get("passed"):
            warnings.append(check["name"] + " failed")
        if check.get("answer_matches") is False:
            warnings.append(check["name"] + ": exact answer mismatch")
    measured = [c for c in summary.get("cases", []) if c.get("measured")]
    failed_requests = sum(c.get("metrics", {}).get("failed", 0) for c in measured)
    job = {
        "job_id": job_id,
        "model": model,
        "date": day(summary.get("started_at"), path),
        "status": (
            f"runtime {state}; recorded Slurm {scheduler_state}"
            if scheduler_state not in (None, "COMPLETED", state.upper())
            else state
        ),
        "slurm_state_recorded": scheduler_state,
        "completed": completed,
        "result_updated_at": summary.get("updated_at", summary.get("finished_at", "")),
        "exported_scheduler_state": bool(external_job.get("slurm_state")),
        "source": relative(path, repo),
        "duplicate_sources": [],
        "result_format": "official-cli" if modern else "legacy-official-client",
        "suite_sha256": summary.get("suite_sha256"),
        "protocol_id": summary.get("suite_sha256")
        or "legacy:" + hashlib.sha256(path.read_bytes()).hexdigest(),
        "suite_name": summary.get("suite", {}).get("name", "legacy-48138777"),
        "gpus": int(config.get("num_nodes", 1)) * int(config.get("gpus_per_node", 0))
        or None,
        "nodes": config.get("num_nodes"),
        "serving_variant_label": config.get("model_variant"),
        "vllm_version": provenance.get("versions", {}).get("vllm"),
        "checkpoint_revisions": provenance.get("checkpoint_revisions", []),
        "checkpoint_metadata_sha256": provenance.get("checkpoint_metadata_sha256", {}),
        "datasets_sha256": provenance.get("datasets_sha256", {}),
        "allocation_elapsed": saved_accounting.get("elapsed"),
        "completed_measured_requests": summary.get("completed_measured_requests")
        if legacy
        else sum(c.get("metrics", {}).get("completed", 0) for c in measured),
        "failed_measured_requests": summary.get(
            "failed_measured_requests", failed_requests
        ),
        "error": summary.get("error") or external_job.get("reason")
        if not completed
        else None,
        "quality_warnings": warnings,
        "notes": next(
            (
                f"docs/{note}"
                for key, note in NOTES.items()
                if key.lower() in model.lower()
            ),
            None,
        ),
        **context(config),
    }
    return job, modern_rows(summary, job) if modern else legacy_rows(summary, job)


def build(repo):
    """Index current/legacy results and known submissions, deduplicated by job ID."""
    root = repo / "benchmarks"
    jobs, rows = {}, {}
    paths = sorted(root.rglob("*.json"), key=lambda p: (len(p.parts), str(p)))
    for path in paths:
        if path.name not in ("summary.json", "results.json") and not path.name.endswith(
            ".results.json"
        ):
            continue
        record = result_record(path, read(path), repo)
        if record is None:
            continue
        job, cases = record
        key = job["job_id"]
        if key in jobs:
            # Prefer newer snapshots and explicit exported scheduler evidence.
            old_rank = (
                jobs[key]["result_updated_at"],
                jobs[key]["exported_scheduler_state"],
                len(rows[key]),
            )
            new_rank = (
                job["result_updated_at"],
                job["exported_scheduler_state"],
                len(cases),
            )
            if new_rank > old_rank:
                job["duplicate_sources"] = [
                    jobs[key]["source"],
                    *jobs[key]["duplicate_sources"],
                ]
                jobs[key], rows[key] = job, cases
            elif new_rank == old_rank and rows[key] != cases:
                raise ValueError(
                    f"Conflicting retained benchmark summaries for job {key}"
                )
            else:
                jobs[key]["duplicate_sources"].append(job["source"])
        else:
            jobs[key], rows[key] = job, cases
    for path in paths:
        if path.name != "submission.json" and not path.name.endswith(
            ".submission.json"
        ):
            continue
        data = read(path)
        job_id = str(data.get("job_id", ""))
        if not job_id or job_id in jobs:
            continue
        config = data.get("config", {})
        jobs[job_id] = {
            "job_id": job_id,
            "model": data.get("model_name", config.get("model_name", "unknown")),
            "date": day(None, path),
            "status": "results not archived",
            "completed": False,
            "source": relative(path, repo),
            "duplicate_sources": [],
            "gpus": int(config.get("num_nodes", 1))
            * int(config.get("gpus_per_node", 0))
            or None,
            "vllm_version": None,
            "suite_sha256": data.get("suite_sha256"),
            "completed_measured_requests": None,
            "failed_measured_requests": None,
            "quality_warnings": [],
            "error": None,
            "notes": None,
            **context(config),
        }
        rows[job_id] = []
    ordered = sorted(
        jobs.values(), key=lambda j: (j["date"], j["job_id"]), reverse=True
    )
    verified_models = load_verified_catalog(repo)
    for job in ordered:
        job["matches_verified_config"] = matches_verified_profile(job, verified_models)
    return {
        "schema_version": 2,
        "scope": "Locally archived structured results and known submission records; no live scheduler queries.",
        "verified_models": {
            name: {k: v for k, v in profile.items() if k not in ("vllm_args", "env")}
            for name, profile in sorted(verified_models.items())
        },
        "jobs": ordered,
        "measurements": [row for j in ordered for row in rows[j["job_id"]]],
    }


def number(value):
    """Format a finite metric for Markdown."""
    return f"{value:.2f}" if finite(value) else "—"


def span(value):
    """Format an observed token-count range."""
    if not value:
        return "—"
    return (
        str(value["min"])
        if value["min"] == value["max"]
        else f"{value['min']}–{value['max']}"
    )


def cell(value):
    """Escape a Markdown table cell."""
    return (
        str(value if value is not None else "—").replace("|", "\\|").replace("\n", " ")
    )


def link(source, destination, label):
    """Link to retained evidence relative to the report."""
    return (
        f"[{label}]({quote(os.path.relpath(destination, source.parent), safe='/.-_')})"
    )


def markdown(report, repo, output, charts=None, explorer_path=None):
    """Render trial history, embedded charts, and per-model performance tables."""
    charts_by_model = charts or {}
    lines = [
        "# Benchmark results",
        "",
        "Generated from retained evidence with `python scripts/summarize_benchmarks.py`.",
        "",
        f"**{len(report['jobs'])} trials; {len(report['measurements'])} measured case summaries.** "
        "Duplicate archive copies are counted once. Warmups are excluded.",
        "",
    ]
    if explorer_path is not None:
        lines.extend(
            [
                "Interactive explorer (filter models, matched workloads, per-GPU scaling, and copyable `vllm serve` recipes): "
                + link(output, explorer_path, "benchmark-explorer.html")
                + ".",
                "",
            ]
        )
    lines.extend(
        [
            "Coverage: locally archived structured results and known submissions, including older "
            "DeepSeek, Nemotron and GLM runs. Jobs without fetched results say **results not archived**, "
            "which is not a live queued/running status. Historical work recorded only in prose or "
            "external scratch is not automatically included.",
            "",
            "Each allocation appears once. For paired trials, see the linked model notes "
            "for comparisons and evidence from both phases.",
            "",
            "Values are medians across repeats; latency columns are medians of per-run p50, "
            "not pooled percentiles. Output tok/s is aggregate across the indicated concurrency "
            "and includes prefill and any generated reasoning tokens. The JSON index retains "
            "ranges, detailed settings, provenance and evidence paths.",
            "",
            "**Compare only matched checkpoints, software, workloads, token lengths, thinking/cache "
            "settings and concurrency.** Matching suite hashes alone do not establish this. "
            "Natural-EOS lengths can differ. Profiled runs, capacity checks and partial/failed trials are excluded "
            "from performance comparisons; their evidence is preserved. This is a ledger, not a ranking.",
            "",
            "## Trials",
            "",
            "| Date | Model | Job / evidence | Status | GPUs | vLLM | Recipe | Notes |",
            "| --- | --- | --- | --- | ---: | --- | --- | --- |",
        ]
    )
    for j in report["jobs"]:
        topology = f"TP{j.get('tp') or '?'}"
        if j.get("pp") not in (None, 1, "1"):
            topology += f"/PP{j['pp']}"
        recipe = f"{topology} / {j.get('moe_backend')} / {j.get('speculation')} / cache {j.get('prefix_cache')}"
        if j.get("swa_bounded_replay") is False:
            recipe += " / bounded replay off"
        detail = j.get("error") or "; ".join(j.get("quality_warnings", []))
        if j.get("notes"):
            detail = (detail + " " if detail else "") + link(
                output, repo / j["notes"], "model notes"
            )
        cells = [
            j["date"],
            j["model"],
            link(output, repo / j["source"], j["job_id"]),
            j["status"],
            j.get("gpus"),
            j.get("vllm_version"),
            recipe,
            detail or "—",
        ]
        lines.append("| " + " | ".join(cell(v) for v in cells) + " |")
    for model in sorted({j["model"] for j in report["jobs"]}):
        lines.extend(
            [
                "",
                f"## {model}",
                "",
            ]
        )
        for chart in charts_by_model.get(model, []):
            rel = quote(
                os.path.relpath(chart["path"], output.parent),
                safe="/.-_",
            )
            lines.extend(
                [
                    f"![{chart['alt']}]({rel})",
                    "",
                ]
            )
        lines.extend(
            [
                "Input/output columns show actual observed token ranges. Settings list context, "
                "batch limit and request reasoning controls. `fixed` means a fixed output budget; "
                "`natural` means EOS with a token cap.",
                "",
                "| Job | Case / data | C | Repeats | Input / output | Mode | Output tok/s (min–max) | TTFT p50 ms | TPOT p50 ms | Settings | Eligible |",
                "| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for j in report["jobs"]:
            if j["model"] != model:
                continue
            cases = [r for r in report["measurements"] if r["job_id"] == j["job_id"]]
            for r in cases:
                throughput = r.get("output_tok_s") or {}
                rate = f"{number(throughput.get('median'))} ({number(throughput.get('min'))}–{number(throughput.get('max'))})"
                reasoning = json.dumps(
                    r.get("reasoning_controls", {}), separators=(",", ":")
                )
                settings = f"ctx {j.get('context_limit') or '?'}; batch {j.get('batch_tokens') or '?'}; {reasoning}"
                cells = [
                    link(output, repo / j["source"], j["job_id"]),
                    f"{r['case']} / {r.get('dataset')}",
                    r.get("concurrency"),
                    r.get("repeats"),
                    f"{span(r.get('actual_input_tokens'))} / {span(r.get('actual_output_tokens'))}",
                    "fixed" if r.get("fixed_output_budget") else "natural",
                    rate,
                    number((r.get("ttft_p50_ms") or {}).get("median")),
                    number((r.get("tpot_p50_ms") or {}).get("median")),
                    settings,
                    "yes"
                    if r["eligible_for_performance_comparison"]
                    else (
                        "no (profiled)"
                        if r.get("profiling_instrumented")
                        else "no (capacity/partial)"
                    ),
                ]
                lines.append("| " + " | ".join(cell(v) for v in cells) + " |")
    lines.extend(
        [
            "",
            "## Keeping this current",
            "",
            "Archive results/configuration/provenance and useful logs under `benchmarks/` after "
            "each experiment, then rerun the generator. It accepts standalone "
            "`results/summary.json` directories, exported `vec-inf-mn5 --json bench results` "
            "objects, and the retained legacy DeepSeek summary. New submission records appear "
            "before results are fetched. Dry runs, warmups and comparison/verification reports "
            "do not create duplicate trials.",
            "",
            "```bash",
            "python scripts/summarize_benchmarks.py",
            "```",
            "",
            "Machine-readable index: "
            + link(output, repo / "benchmarks/index.json", "benchmarks/index.json")
            + ".",
            "",
        ]
    )
    return "\n".join(lines)


def generate_artifacts(repo, include_plots=True):
    """Build expected file contents for the index, charts, explorer, and ledger."""
    report = build(repo)
    json_path = repo / "benchmarks/index.json"
    md_path = repo / "docs/benchmark-results.md"
    artifacts = {
        json_path: json.dumps(report, indent=2, allow_nan=False) + "\n",
    }
    charts_by_model = {}
    explorer_path = None
    if include_plots:
        verified_full = load_verified_catalog(repo)
        plot_files, charts_by_model, explorer_path = plot_benchmarks.render_all(
            report, repo, verified_catalog=verified_full
        )
        artifacts.update(plot_files)
    artifacts[md_path] = markdown(
        report,
        repo,
        md_path,
        charts=charts_by_model,
        explorer_path=explorer_path,
    )
    return report, artifacts


def check_freshness(repo, artifacts, include_plots=True):
    """Return a list of stale, missing, or unexpected generated benchmark files."""
    issues = []
    for path, expected in sorted(artifacts.items()):
        if not path.is_file():
            issues.append(f"missing: {relative(path, repo)}")
        elif path.read_text(encoding="utf-8") != expected:
            issues.append(f"stale: {relative(path, repo)}")
    if include_plots:
        charts_dir = repo / "docs/assets/benchmarks"
        if charts_dir.is_dir():
            expected_svgs = {
                p.resolve()
                for p in artifacts
                if p.parent.resolve() == charts_dir.resolve()
            }
            for existing in sorted(charts_dir.glob("*.svg")):
                if existing.resolve() not in expected_svgs:
                    issues.append(f"extra: {relative(existing, repo)}")
    return issues


def write_artifacts(repo, artifacts, include_plots=True):
    """Write generated ledger, index, and plots, pruning obsolete SVGs."""
    for path, content in artifacts.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    if include_plots:
        charts_dir = repo / "docs/assets/benchmarks"
        if charts_dir.is_dir():
            expected_svgs = {
                p.resolve()
                for p in artifacts
                if p.parent.resolve() == charts_dir.resolve()
            }
            for existing in sorted(charts_dir.glob("*.svg")):
                if existing.resolve() not in expected_svgs:
                    existing.unlink()


def main():
    """Regenerate the Markdown ledger, machine-readable index, and visualizations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating SVG charts and the interactive HTML explorer.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated files are up to date without modifying disk.",
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    include_plots = not args.no_plots
    report, artifacts = generate_artifacts(repo, include_plots=include_plots)
    if args.check:
        issues = check_freshness(repo, artifacts, include_plots=include_plots)
        if issues:
            print(
                "Benchmark ledger/visualizations are out of date. "
                "Run `python scripts/summarize_benchmarks.py` to refresh:",
                file=sys.stderr,
            )
            for issue in issues:
                print(f"  - {issue}", file=sys.stderr)
            raise SystemExit(1)
        print(
            f"Benchmark artifacts are fresh ({len(report['jobs'])} trials, "
            f"{len(report['measurements'])} cases, {len(artifacts)} files)."
        )
        return
    write_artifacts(repo, artifacts, include_plots=include_plots)
    svg_count = sum(1 for p in artifacts if p.suffix == ".svg")
    print(
        f"Indexed {len(report['jobs'])} trials and {len(report['measurements'])} cases; "
        f"generated {svg_count} SVG charts and docs/benchmark-results.md"
    )


if __name__ == "__main__":
    main()
