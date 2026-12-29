#!/usr/bin/env python3
"""Generate minimal, deterministic SVG benchmark charts and an HTML explorer."""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import shlex
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


# Muted palette: near-black for verified profile, desaturated tones for others.
VERIFIED_COLOR = "#111111"
SERIES_STYLES: tuple[tuple[str, str], ...] = (
    ("#3b6ea5", ""),  # muted steel blue
    ("#b85d3b", ""),  # muted terracotta
    ("#4a7c59", ""),  # muted sage
    ("#737373", "5,3"),  # medium gray dashed
    ("#a3a3a3", "2,3"),  # light gray dotted
    ("#6b5b7b", "6,3"),  # muted plum dashed
)

FONT_SANS = (
    'ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", '
    "Roboto, Helvetica, Arial, sans-serif"
)
FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace'

CONFIG_SIGNATURE_KEYS = (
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

MN5_ONLY_ENV_PREFIXES = (
    "NCCL_",
    "HUMMING_",
    "XDG_CACHE_HOME",
    "TMPDIR",
    "TMP",
    "TEMP",
    "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "TIKTOKEN_RS_CACHE_DIR",
    "HF_HUB_OFFLINE",
)


def _finite(value: Any) -> bool:
    """Return True if value is a finite number."""
    return isinstance(value, (int, float)) and math.isfinite(value)


def _slugify(text: str) -> str:
    """Build a deterministic lowercase file-safe slug."""
    slug = re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-")
    return re.sub(r"-{2,}", "-", slug)


def _fmt_num(value: float, decimals: int | None = None) -> str:
    """Format a numeric axis label cleanly."""
    if decimals is not None:
        return f"{value:,.{decimals}f}"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    """Compute evenly spaced axis ticks covering [vmin, vmax]."""
    if vmax <= vmin:
        vmax = vmin + 1.0
    raw_step = (vmax - vmin) / max(count - 1, 1)
    magnitude = 10 ** math.floor(math.log10(raw_step))
    residual = raw_step / magnitude
    if residual <= 1.0:
        step = 1.0 * magnitude
    elif residual <= 2.0:
        step = 2.0 * magnitude
    elif residual <= 2.5:
        step = 2.5 * magnitude
    elif residual <= 5.0:
        step = 5.0 * magnitude
    else:
        step = 10.0 * magnitude
    lo = math.floor(vmin / step) * step
    hi = math.ceil(vmax / step) * step
    ticks: list[float] = []
    cur = lo
    for _ in range(20):
        ticks.append(round(cur, 10))
        if cur >= hi - step * 1e-6:
            break
        cur += step
    return ticks


def _norm_cfg_value(key: str, value: Any) -> Any:
    """Normalize equivalent defaults when comparing or deduplicating configs."""
    if key in ("pp", "dp") and value in (None, 1, "1"):
        return 1
    if key in ("moe_backend", "kv_dtype") and value in (None, "", "auto"):
        return "auto"
    if key == "nccl_symm_mem" and value in (None, "", "0", 0, False):
        return "0"
    if key == "extensible_kv_cache" and value is not False:
        return True
    return value


def _config_signature(job: dict[str, Any]) -> tuple[Any, ...]:
    """Build a canonical hashable signature of a job's effective serving config."""
    return tuple(_norm_cfg_value(k, job.get(k)) for k in CONFIG_SIGNATURE_KEYS)


def _format_reasoning(controls: dict[str, Any]) -> str:
    """Summarize reasoning controls tersely for chart subtitles."""
    if not controls:
        return ""
    parts: list[str] = []
    ctk = controls.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        for k, v in sorted(ctk.items()):
            if k == "clear_thinking":
                continue
            label = "effort" if k == "reasoning_effort" else k
            val = ("on" if v else "off") if isinstance(v, bool) else str(v)
            parts.append(f"{label} {val}")
    if "reasoning_effort" in controls:
        parts.append(f"effort {controls['reasoning_effort']}")
    return ", ".join(parts)


def _workload_key(
    job: dict[str, Any], row: dict[str, Any]
) -> tuple[str, str, Any, Any, bool, str, Any]:
    """Build the strict matched-comparison cohort key for one measurement row."""
    return (
        str(job.get("model", "unknown")),
        str(row.get("dataset", "unknown")),
        row.get("requested_input_tokens"),
        row.get("output_token_budget"),
        bool(row.get("fixed_output_budget")),
        json.dumps(row.get("reasoning_controls", {}), sort_keys=True),
        row.get("temperature"),
    )


def _cohort_descriptor(key: tuple[Any, ...]) -> tuple[str, str, str]:
    """Return (slug_suffix, short_tag, terse_subtitle) for a matched cohort."""
    _, dataset, req_in, out_budget, fixed, reason_json, _temp = key
    reason = _format_reasoning(json.loads(reason_json))
    if dataset == "custom" and not fixed:
        slug = f"tasks-{out_budget or 'var'}"
        short = "tasks"
        bits = [f"custom tasks (max {out_budget or '?'} tok)", reason]
    elif fixed:
        in_tag = f"{req_in}" if req_in is not None else "var"
        out_tag = f"{out_budget}" if out_budget is not None else "var"
        slug = f"fixed-{in_tag}-{out_tag}"
        short = f"{in_tag}/{out_tag} fixed"
        bits = [f"random {in_tag}/{out_tag}", reason]
    else:
        slug = f"{_slugify(str(dataset))}-{out_budget or 'var'}"
        short = str(dataset)
        bits = [f"{dataset} (max {out_budget or '?'} tok)", reason]
    subtitle = ", ".join(b for b in bits if b)
    return slug, short, subtitle


def _short_attention_name(backend: Any) -> str:
    """Shorten attention backend names for terse legends."""
    text = str(backend or "")
    return "FI-MLA" if "FLASHINFER_MLA_SPARSE" in text else text.lower()


def _single_job_label(job: dict[str, Any]) -> str:
    """Build a short label when a cohort contains one job."""
    bits = []
    if job.get("vllm_version"):
        bits.append(f"v{job['vllm_version']}")
    if job.get("tp"):
        bits.append(f"TP{job['tp']}")
    if job.get("speculation") and job["speculation"] != "off":
        bits.append(str(job["speculation"]).replace(":", ""))
    label = " ".join(bits) if bits else "baseline"
    if job.get("matches_verified_config"):
        label += " (verified)"
    return label


def _topology_token(job: dict[str, Any]) -> str:
    """Format TP/DP/PP topology compactly."""
    topo = f"TP{job.get('tp') or '?'}"
    dp = _norm_cfg_value("dp", job.get("dp"))
    pp = _norm_cfg_value("pp", job.get("pp"))
    if dp != 1:
        topo += f"/DP{dp}"
    if pp != 1:
        topo += f"/PP{pp}"
    return topo


def _spec_token(job: dict[str, Any], varying: set[str]) -> str:
    """Format speculative decoding method and sampling mode."""
    spec = str(job.get("speculation") or "off")
    if spec == "off":
        return "no spec"
    compact = spec.replace(":", "")
    dm = job.get("draft_sample_method")
    if "draft_sample_method" in varying and dm:
        short_dm = "prob" if dm == "probabilistic" else str(dm)
        return f"{compact} {short_dm}"
    return compact


def _nccl_token(job: dict[str, Any]) -> str:
    """Summarize NCCL InfiniBand / collective settings tersely."""
    has_ib = bool(job.get("nccl_ib_hca"))
    has_tree = "tree" in str(job.get("nccl_algo") or "").lower()
    if has_ib and has_tree:
        return "IB Tree"
    if has_ib:
        return "IB"
    if has_tree:
        return "Tree"
    return ""


def _core_diff_tokens(job: dict[str, Any], varying: set[str]) -> list[str]:
    """Extract primary hardware/engine differences."""
    tokens: list[str] = []
    if "vllm_version" in varying and job.get("vllm_version"):
        ver = str(job["vllm_version"])
        tokens.append(f"v{ver[:-2]}" if ver.endswith(".0") else f"v{ver}")
    if varying & {"tp", "pp", "dp"}:
        tokens.append(_topology_token(job))
    if "max_sequences" in varying and job.get("max_sequences") is not None:
        tokens.append(f"seqs {job['max_sequences']}")
    if "cudagraph_capture_size" in varying:
        cg = job.get("cudagraph_capture_size")
        tokens.append(f"CG{cg}" if cg is not None else "CG auto")
    if varying & {"speculation", "draft_sample_method"}:
        tokens.append(_spec_token(job, varying))
    return tokens


def _secondary_diff_tokens(job: dict[str, Any], varying: set[str]) -> list[str]:
    """Extract kernel, KV, cache, and comm differences."""
    tokens: list[str] = []
    if "moe_backend" in varying:
        moe = _norm_cfg_value("moe_backend", job.get("moe_backend"))
        if moe != "auto":
            tokens.append(str(moe))
    if "attention_backend" in varying and job.get("attention_backend"):
        tokens.append(_short_attention_name(job["attention_backend"]))
    if "kv_dtype" in varying:
        kv = _norm_cfg_value("kv_dtype", job.get("kv_dtype"))
        if kv != "auto":
            tokens.append(f"{kv} KV")
    if "batch_tokens" in varying and job.get("batch_tokens") is not None:
        tokens.append(f"batch {job['batch_tokens']}")
    if "prefix_cache" in varying:
        tokens.append(f"cache {job.get('prefix_cache')}")
    if "extensible_kv_cache" in varying and not _norm_cfg_value(
        "extensible_kv_cache", job.get("extensible_kv_cache")
    ):
        tokens.append("no extKV")
    if varying & {"nccl_ib_hca", "nccl_algo"}:
        nccl = _nccl_token(job)
        if nccl:
            tokens.append(nccl)
    if (
        "nccl_symm_mem" in varying
        and _norm_cfg_value("nccl_symm_mem", job.get("nccl_symm_mem")) == "1"
    ):
        tokens.append("symm-mem")
    if "disabled_kernels" in varying and job.get("disabled_kernels"):
        dk = str(job["disabled_kernels"])
        tokens.append("MarlinLin" if "Humming" in dk else f"no-{dk[:10]}")
    return tokens


def _build_series_labels(
    jobs: list[dict[str, Any]], *, include_job_id: bool = False
) -> dict[str, str]:
    """Create minimal diff-based legend labels."""
    if not jobs:
        return {}
    if len(jobs) == 1:
        base = _single_job_label(jobs[0])
        suffix = f" ({jobs[0]['job_id']})" if include_job_id else ""
        return {jobs[0]["job_id"]: f"{base}{suffix}"}

    varying = {
        k
        for k in CONFIG_SIGNATURE_KEYS
        if len({_norm_cfg_value(k, j.get(k)) for j in jobs}) > 1
    }
    raw: dict[str, str] = {}
    for job in jobs:
        tokens = _core_diff_tokens(job, varying) + _secondary_diff_tokens(job, varying)
        desc = ", ".join(tokens) if tokens else "baseline"
        if job.get("matches_verified_config"):
            desc += " (verified)"
        raw[job["job_id"]] = desc

    # Append job ID only when requested or to disambiguate identical short labels.
    counts: dict[str, int] = defaultdict(int)
    for label in raw.values():
        counts[label] += 1
    return {
        jid: f"{label} [{jid}]" if (include_job_id or counts[label] > 1) else label
        for jid, label in raw.items()
    }


def _collect_cohorts(
    report: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Group eligible measurements into strict matched cohorts per model."""
    by_job = {j["job_id"]: j for j in report.get("jobs", [])}
    raw_groups: dict[tuple[Any, ...], dict[str, dict[int, dict[str, Any]]]] = (
        defaultdict(lambda: defaultdict(dict))
    )

    for row in report.get("measurements", []):
        if not row.get("eligible_for_performance_comparison"):
            continue
        job = by_job.get(row.get("job_id", ""))
        if not job:
            continue
        conc = row.get("concurrency")
        tok_s = (row.get("output_tok_s") or {}).get("median")
        if not isinstance(conc, int) or not _finite(tok_s):
            continue
        key = _workload_key(job, row)
        existing = raw_groups[key][job["job_id"]].get(conc)
        if existing is None or (row.get("repeats") or 0) >= (
            existing.get("repeats") or 0
        ):
            raw_groups[key][job["job_id"]][conc] = row

    cohorts_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, job_map in raw_groups.items():
        model = key[0]
        all_concs = sorted({c for cmap in job_map.values() for c in cmap})
        if len(all_concs) < 2 and len(job_map) < 2:
            continue
        slug_suffix, short_title, subtitle = _cohort_descriptor(key)
        series_all = [
            {
                "job": by_job[job_id],
                "points": [cmap[c] for c in sorted(cmap)],
                "by_conc": cmap,
                "signature": _config_signature(by_job[job_id]),
            }
            for job_id, cmap in job_map.items()
        ]
        cohorts_by_model[model].append(
            {
                "key": key,
                "model": model,
                "slug_suffix": slug_suffix,
                "short_title": short_title,
                "subtitle": subtitle,
                "concurrencies": all_concs,
                "fixed": bool(key[4]),
                "dataset": str(key[1]),
                "series_all": series_all,
            }
        )

    for cohorts in cohorts_by_model.values():
        cohorts.sort(
            key=lambda c: (
                len(c["concurrencies"]),
                len(c["series_all"]),
                1 if c["fixed"] else 0,
                c["slug_suffix"],
            ),
            reverse=True,
        )
    return cohorts_by_model


def _deduplicate_series(cohort: dict[str, Any]) -> list[dict[str, Any]]:
    """Deduplicate jobs with identical effective serving configs within a cohort."""
    by_sig: dict[tuple[Any, ...], dict[str, Any]] = {}
    for entry in cohort["series_all"]:
        sig = entry["signature"]
        prev = by_sig.get(sig)
        rank = (
            1 if entry["job"].get("matches_verified_config") else 0,
            len(entry["points"]),
            entry["job"].get("date", ""),
            entry["job"].get("job_id", ""),
        )
        if prev is None or rank > (
            1 if prev["job"].get("matches_verified_config") else 0,
            len(prev["points"]),
            prev["job"].get("date", ""),
            prev["job"].get("job_id", ""),
        ):
            by_sig[sig] = entry
    return list(by_sig.values())


def _curate_static_series(
    cohort: dict[str, Any], max_series: int = 5
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate identical configs and cap static SVG series to stay legible."""
    unique = _deduplicate_series(cohort)
    total_unique = len(unique)
    if total_unique <= max_series:
        selected = unique
    else:
        chosen_ids: set[str] = set()
        selected = []

        def _add(item: dict[str, Any] | None) -> None:
            if (
                item
                and item["job"]["job_id"] not in chosen_ids
                and len(selected) < max_series
            ):
                chosen_ids.add(item["job"]["job_id"])
                selected.append(item)

        for item in sorted(
            unique,
            key=lambda e: (e["job"].get("date", ""), e["job"]["job_id"]),
            reverse=True,
        ):
            if item["job"].get("matches_verified_config"):
                _add(item)

        max_c, min_c = cohort["concurrencies"][-1], cohort["concurrencies"][0]
        with_max_c = [e for e in unique if max_c in e["by_conc"]]
        if with_max_c:
            _add(
                max(
                    with_max_c,
                    key=lambda e: (e["by_conc"][max_c]["output_tok_s"] or {}).get(
                        "median", -1.0
                    ),
                )
            )
        with_min_c = [e for e in unique if min_c in e["by_conc"]]
        if with_min_c:
            _add(
                max(
                    with_min_c,
                    key=lambda e: (e["by_conc"][min_c]["output_tok_s"] or {}).get(
                        "median", -1.0
                    ),
                )
            )

        for item in sorted(
            unique,
            key=lambda e: (
                len(e["points"]),
                e["job"].get("date", ""),
                e["job"]["job_id"],
            ),
            reverse=True,
        ):
            _add(item)

    max_c = cohort["concurrencies"][-1]
    selected.sort(
        key=lambda e: (
            1 if e["job"].get("matches_verified_config") else 0,
            (
                (e["by_conc"].get(max_c) or e["points"][-1]).get("output_tok_s") or {}
            ).get("median", 0.0),
            e["job"].get("date", ""),
            e["job"]["job_id"],
        ),
        reverse=True,
    )
    return selected, max(0, total_unique - len(selected))


def _select_static_cohorts(
    cohorts_by_model: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Choose up to two primary multi-concurrency matched cohorts per model."""
    chosen: dict[str, list[dict[str, Any]]] = {}
    for model, cohorts in sorted(cohorts_by_model.items()):
        multi_c = [c for c in cohorts if len(c["concurrencies"]) >= 2]
        if not multi_c:
            continue
        selected: list[dict[str, Any]] = []
        fixed_candidates = [c for c in multi_c if c["fixed"]]
        task_candidates = [
            c
            for c in multi_c
            if not c["fixed"] and c["dataset"] == "custom" and len(c["series_all"]) >= 2
        ]
        if fixed_candidates:
            selected.append(fixed_candidates[0])
        if task_candidates:
            selected.append(task_candidates[0])
        if not selected:
            selected.append(multi_c[0])
        chosen[model] = selected
    return chosen


def _assign_styles(series: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    """Assign solid ink to verified profile and muted styles to other series."""
    styles: dict[str, tuple[str, str]] = {}
    idx = 0
    for entry in series:
        jid = entry["job"]["job_id"]
        if entry["job"].get("matches_verified_config"):
            styles[jid] = (VERIFIED_COLOR, "")
        else:
            styles[jid] = SERIES_STYLES[idx % len(SERIES_STYLES)]
            idx += 1
    return styles


def _compute_chart_ranges(
    series: list[dict[str, Any]],
) -> tuple[list[float], list[float], bool]:
    """Compute nice Y-axis throughput ticks and X-axis Pareto interactivity ticks."""
    y_vals: list[float] = []
    pareto_x_vals: list[float] = []
    for entry in series:
        for pt in entry["points"]:
            ot = pt.get("output_tok_s") or {}
            for k in ("median", "min", "max"):
                if _finite(ot.get(k)):
                    y_vals.append(float(ot[k]))
            tpot = (pt.get("tpot_p50_ms") or {}).get("median")
            med = ot.get("median")
            if _finite(tpot) and float(tpot) > 0 and _finite(med):
                pareto_x_vals.append(1000.0 / float(tpot))

    y_max_raw = max(y_vals) if y_vals else 100.0
    y_ticks = _nice_ticks(0.0, y_max_raw * 1.1, count=5)
    has_pareto = len(pareto_x_vals) >= 2
    if has_pareto:
        px_min, px_max = min(pareto_x_vals), max(pareto_x_vals)
        px_pad = max((px_max - px_min) * 0.12, px_max * 0.08, 1.0)
        px_ticks = _nice_ticks(max(0.0, px_min - px_pad), px_max + px_pad, count=5)
    else:
        px_ticks = [0.0, 1.0]
    return y_ticks, px_ticks, has_pareto


def _svg_axes(
    *,
    width: int,
    height: int,
    plot_top: float,
    plot_h: float,
    lp_bounds: tuple[float, float],
    rp_bounds: tuple[float, float],
    title_text: str,
    subtitle_text: str,
    concs: list[int],
    y_ticks: list[float],
    px_ticks: list[float],
    has_pareto: bool,
    map_y: Any,
    map_lp_x: Any,
    map_rp_x: Any,
) -> list[str]:
    """Render minimal open L-axes, hairline gridlines, and concise titles."""
    lp_left, lp_right = lp_bounds
    rp_left, rp_right = rp_bounds
    plot_bottom = plot_top + plot_h
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{html.escape(title_text)}">',
        "  <defs>",
        "    <style>",
        f"      .title {{ font: 600 15px {FONT_SANS}; fill: #111111; }}",
        f"      .sub {{ font: 400 11px {FONT_SANS}; fill: #666666; }}",
        f"      .ptitle {{ font: 600 11.5px {FONT_SANS}; fill: #222222; }}",
        f"      .ax {{ font: 400 10.5px {FONT_SANS}; fill: #555555; }}",
        f"      .tk {{ font: 400 10px {FONT_MONO}; fill: #666666; }}",
        f"      .tag {{ font: 500 9.5px {FONT_MONO}; paint-order: stroke; stroke: #ffffff; stroke-width: 3px; stroke-linejoin: round; }}",
        f"      .leg {{ font: 400 11px {FONT_SANS}; fill: #333333; }}",
        f"      .leg-v {{ font: 600 11px {FONT_SANS}; fill: #111111; }}",
        "    </style>",
        "  </defs>",
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="16" y="26" class="title">{html.escape(title_text)}</text>',
        f'  <text x="16" y="43" class="sub">{html.escape(subtitle_text)}</text>',
        f'  <text x="{lp_left:.1f}" y="{plot_top - 10:.1f}" class="ptitle">Throughput</text>',
        f'  <text x="{rp_left:.1f}" y="{plot_top - 10:.1f}" class="ptitle">Throughput vs interactivity</text>',
    ]
    for p_left, p_right in (lp_bounds, rp_bounds):
        for tick in y_ticks:
            ty = map_y(tick)
            out.append(
                f'  <line x1="{p_left:.1f}" y1="{ty:.1f}" x2="{p_right:.1f}" y2="{ty:.1f}" '
                'stroke="#efefef" stroke-width="1"/>'
            )
            out.append(
                f'  <text x="{p_left - 8:.1f}" y="{ty + 3.5:.1f}" text-anchor="end" class="tk">'
                f"{_fmt_num(tick, 0)}</text>"
            )
        # Open L-axis (left + bottom hairlines only)
        out.append(
            f'  <line x1="{p_left:.1f}" y1="{plot_top:.1f}" x2="{p_left:.1f}" y2="{plot_bottom:.1f}" '
            'stroke="#cccccc" stroke-width="1"/>'
        )
        out.append(
            f'  <line x1="{p_left:.1f}" y1="{plot_bottom:.1f}" x2="{p_right:.1f}" y2="{plot_bottom:.1f}" '
            'stroke="#cccccc" stroke-width="1"/>'
        )

    for i, conc in enumerate(concs):
        tx = map_lp_x(i)
        out.append(
            f'  <line x1="{tx:.1f}" y1="{plot_bottom:.1f}" x2="{tx:.1f}" y2="{plot_bottom + 4:.1f}" '
            'stroke="#cccccc" stroke-width="1"/>'
        )
        out.append(
            f'  <text x="{tx:.1f}" y="{plot_bottom + 17:.1f}" text-anchor="middle" class="tk">C{conc}</text>'
        )

    out.append(
        f'  <text x="{(lp_left + lp_right) / 2:.1f}" y="{plot_bottom + 33:.1f}" '
        'text-anchor="middle" class="ax">Concurrency</text>'
    )
    out.append(
        f'  <text x="16" y="{(plot_top + plot_bottom) / 2:.1f}" '
        f'transform="rotate(-90 16 {(plot_top + plot_bottom) / 2:.1f})" '
        'text-anchor="middle" class="ax">Output tok/s</text>'
    )

    if has_pareto:
        for tick in px_ticks:
            tx = map_rp_x(tick)
            out.append(
                f'  <line x1="{tx:.1f}" y1="{plot_bottom:.1f}" x2="{tx:.1f}" y2="{plot_bottom + 4:.1f}" '
                'stroke="#cccccc" stroke-width="1"/>'
            )
            out.append(
                f'  <text x="{tx:.1f}" y="{plot_bottom + 17:.1f}" text-anchor="middle" class="tk">{_fmt_num(tick, 0)}</text>'
            )
    else:
        out.append(
            f'  <text x="{(rp_left + rp_right) / 2:.1f}" y="{(plot_top + plot_bottom) / 2:.1f}" '
            'text-anchor="middle" class="sub">p50 TPOT not recorded</text>'
        )

    out.append(
        f'  <text x="{(rp_left + rp_right) / 2:.1f}" y="{plot_bottom + 33:.1f}" '
        'text-anchor="middle" class="ax">tok/s per user (1000 / p50 TPOT ms)</text>'
    )
    return out


def _draw_left_series(
    entry: dict[str, Any],
    color: str,
    dash: str,
    conc_to_idx: dict[int, int],
    map_lp_x: Any,
    map_y: Any,
) -> list[str]:
    """Draw one throughput-vs-concurrency line with repeat min/max whiskers."""
    is_verified = bool(entry["job"].get("matches_verified_config"))
    sw = 2.3 if is_verified else 1.6
    r = 3.8 if is_verified else 3.0
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    coords = [
        (
            map_lp_x(conc_to_idx[pt["concurrency"]]),
            map_y(float(pt["output_tok_s"]["median"])),
            pt,
        )
        for pt in entry["points"]
    ]
    out: list[str] = []
    if len(coords) >= 2:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in coords)
        out.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} '
            f'stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>'
        )
    for x, y, pt in coords:
        ot = pt.get("output_tok_s") or {}
        vmin, vmax = ot.get("min"), ot.get("max")
        if _finite(vmin) and _finite(vmax) and float(vmax) > float(vmin):
            y1, y2 = map_y(float(vmax)), map_y(float(vmin))
            out.append(
                f'  <line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" '
                f'stroke="{color}" stroke-width="1" opacity="0.45"/>'
            )
        out.append(
            f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" '
            f'fill="{color}" stroke="#ffffff" stroke-width="1.2"/>'
        )
    return out


def _draw_right_series(
    entry: dict[str, Any],
    color: str,
    dash: str,
    spotlight: bool,
    plot_top: float,
    rp_right: float,
    map_rp_x: Any,
    map_y: Any,
) -> list[str]:
    """Draw one Pareto curve (interactivity vs throughput) with sparse C tags."""
    is_verified = bool(entry["job"].get("matches_verified_config"))
    sw = 2.3 if is_verified else 1.6
    r = 3.8 if is_verified else 3.0
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    coords = [
        (
            map_rp_x(1000.0 / float(pt["tpot_p50_ms"]["median"])),
            map_y(float(pt["output_tok_s"]["median"])),
            pt["concurrency"],
        )
        for pt in entry["points"]
        if _finite((pt.get("tpot_p50_ms") or {}).get("median"))
        and float(pt["tpot_p50_ms"]["median"]) > 0
        and _finite((pt.get("output_tok_s") or {}).get("median"))
    ]
    out: list[str] = []
    if len(coords) >= 2:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in coords)
        out.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} '
            f'stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>'
        )
    for x, y, _ in coords:
        out.append(
            f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" '
            f'fill="{color}" stroke="#ffffff" stroke-width="1.2"/>'
        )
    # Tag only the endpoints (Cmin and Cmax) on the spotlight curve to stay uncluttered.
    if spotlight and coords:
        for idx in sorted({0, len(coords) - 1}):
            x, y, c = coords[idx]
            near_right = x > rp_right - 34.0
            anchor = "end" if near_right else "start"
            lx = (x - 6.0) if near_right else (x + 6.0)
            ly = max(plot_top + 11.0, y - 5.0)
            out.append(
                f'  <text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
                f'class="tag" fill="{color}">C{c}</text>'
            )
    return out


def render_cohort_svg(cohort: dict[str, Any]) -> str:
    """Render a minimal 2-panel SVG for a matched benchmark cohort."""
    series, hidden_count = _curate_static_series(cohort)
    labels = _build_series_labels([e["job"] for e in series])
    styles = _assign_styles(series)
    concs: list[int] = sorted(
        {pt["concurrency"] for entry in series for pt in entry["points"]}
    )

    max_label_len = max((len(labels[e["job"]["job_id"]]) for e in series), default=16)
    legend_cols = 3 if max_label_len <= 28 else 2
    legend_rows = math.ceil(len(series) / legend_cols)

    width, plot_top, plot_h, legend_row_h = 980, 74.0, 240.0, 20.0
    plot_bottom = plot_top + plot_h
    legend_top = plot_bottom + 48.0
    height = int(legend_top + legend_rows * legend_row_h + 14.0)
    lp_bounds = (68.0, 456.0)
    rp_bounds = (548.0, 956.0)

    y_ticks, px_ticks, has_pareto = _compute_chart_ranges(series)
    y_lo, y_hi = y_ticks[0], y_ticks[-1]
    px_lo, px_hi = px_ticks[0], px_ticks[-1]

    def map_y(val: float) -> float:
        return plot_bottom - ((val - y_lo) / max(y_hi - y_lo, 1e-9)) * plot_h

    def map_lp_x(conc_idx: int) -> float:
        if len(concs) == 1:
            return (lp_bounds[0] + lp_bounds[1]) / 2.0
        pad = 22.0
        usable = (lp_bounds[1] - lp_bounds[0]) - 2 * pad
        return lp_bounds[0] + pad + usable * (conc_idx / (len(concs) - 1))

    def map_rp_x(val: float) -> float:
        return rp_bounds[0] + ((val - px_lo) / max(px_hi - px_lo, 1e-9)) * (
            rp_bounds[1] - rp_bounds[0]
        )

    gpus_set = sorted({e["job"].get("gpus") for e in series if e["job"].get("gpus")})
    gpu_tag = (
        f"{gpus_set[0]}x H100 64GB"
        if len(gpus_set) == 1
        else f"{'/'.join(str(g) for g in gpus_set)}x H100 64GB"
    )
    title_text = cohort["model"]
    sub_parts = [gpu_tag, cohort["subtitle"]]
    if hidden_count > 0:
        sub_parts.append(f"top {len(series)} of {len(series) + hidden_count} configs")
    subtitle_text = ", ".join(p for p in sub_parts if p)

    out = _svg_axes(
        width=width,
        height=height,
        plot_top=plot_top,
        plot_h=plot_h,
        lp_bounds=lp_bounds,
        rp_bounds=rp_bounds,
        title_text=title_text,
        subtitle_text=subtitle_text,
        concs=concs,
        y_ticks=y_ticks,
        px_ticks=px_ticks,
        has_pareto=has_pareto,
        map_y=map_y,
        map_lp_x=map_lp_x,
        map_rp_x=map_rp_x,
    )

    draw_order = sorted(
        series, key=lambda e: 1 if e["job"].get("matches_verified_config") else 0
    )
    conc_to_idx = {c: i for i, c in enumerate(concs)}
    spotlight_id = next(
        (e["job"]["job_id"] for e in series if e["job"].get("matches_verified_config")),
        series[0]["job"]["job_id"] if series else "",
    )
    for entry in draw_order:
        jid = entry["job"]["job_id"]
        color, dash = styles[jid]
        out.extend(_draw_left_series(entry, color, dash, conc_to_idx, map_lp_x, map_y))
        if has_pareto:
            out.extend(
                _draw_right_series(
                    entry,
                    color,
                    dash,
                    jid == spotlight_id,
                    plot_top,
                    rp_bounds[1],
                    map_rp_x,
                    map_y,
                )
            )

    col_w = (width - 32.0) / legend_cols
    for idx, entry in enumerate(series):
        jid = entry["job"]["job_id"]
        is_verified = bool(entry["job"].get("matches_verified_config"))
        color, dash = styles[jid]
        lx = 16.0 + (idx % legend_cols) * col_w
        ly = legend_top + (idx // legend_cols) * legend_row_h + 6.0
        sw = 2.3 if is_verified else 1.6
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        cls = "leg-v" if is_verified else "leg"
        out.extend(
            [
                f'  <line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 18:.1f}" y2="{ly:.1f}" stroke="{color}" stroke-width="{sw}"{dash_attr}/>',
                f'  <circle cx="{lx + 9:.1f}" cy="{ly:.1f}" r="3" fill="{color}"/>',
                f'  <text x="{lx + 24:.1f}" y="{ly + 3.5:.1f}" class="{cls}">{html.escape(labels[jid])}</text>',
            ]
        )

    out.append("</svg>\n")
    return "\n".join(out)


def _ablation_panel_svg(
    *,
    entries: list[dict[str, Any]],
    conc: int,
    left: float,
    right: float,
    top: float,
    row_h: float,
) -> list[str]:
    """Render one horizontal dot-and-stem column for a single concurrency."""
    vals = [
        float(entry["by_conc"][conc]["output_tok_s"]["median"])
        for entry in entries
        if conc in entry["by_conc"]
        and _finite((entry["by_conc"][conc].get("output_tok_s") or {}).get("median"))
    ]
    max_val = max(vals) if vals else 100.0
    ticks = _nice_ticks(0.0, max_val * 1.15, count=4)
    x_hi = ticks[-1]
    usable = (right - left) - 34.0  # room for value text on the right

    def map_x(val: float) -> float:
        return left + (val / max(x_hi, 1e-9)) * usable

    bottom = top + len(entries) * row_h
    out = [
        f'  <text x="{left:.1f}" y="{top - 10:.1f}" class="ptitle">C{conc} output tok/s</text>',
    ]
    for tick in ticks:
        tx = map_x(tick)
        out.append(
            f'  <line x1="{tx:.1f}" y1="{top:.1f}" x2="{tx:.1f}" y2="{bottom:.1f}" '
            'stroke="#efefef" stroke-width="1"/>'
        )
        out.append(
            f'  <text x="{tx:.1f}" y="{bottom + 15:.1f}" text-anchor="middle" class="tk">'
            f"{_fmt_num(tick, 0)}</text>"
        )
    out.append(
        f'  <line x1="{left:.1f}" y1="{top:.1f}" x2="{left:.1f}" y2="{bottom:.1f}" '
        'stroke="#cccccc" stroke-width="1"/>'
    )
    out.append(
        f'  <line x1="{left:.1f}" y1="{bottom:.1f}" x2="{left + usable:.1f}" y2="{bottom:.1f}" '
        'stroke="#cccccc" stroke-width="1"/>'
    )

    for idx, entry in enumerate(entries):
        pt = entry["by_conc"].get(conc)
        if not pt:
            continue
        ot = pt.get("output_tok_s") or {}
        med = ot.get("median")
        if not _finite(med):
            continue
        is_verified = bool(entry["job"].get("matches_verified_config"))
        cy = top + idx * row_h + row_h / 2.0
        cx = map_x(float(med))
        color = "#111111" if is_verified else "#555555"
        stem_color = "#111111" if is_verified else "#cccccc"
        stem_w = 2.0 if is_verified else 1.2
        r = 3.8 if is_verified else 3.0
        out.append(
            f'  <line x1="{left:.1f}" y1="{cy:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" '
            f'stroke="{stem_color}" stroke-width="{stem_w}"/>'
        )
        vmin, vmax = ot.get("min"), ot.get("max")
        if _finite(vmin) and _finite(vmax) and float(vmax) > float(vmin):
            out.append(
                f'  <line x1="{map_x(float(vmin)):.1f}" y1="{cy:.1f}" '
                f'x2="{map_x(float(vmax)):.1f}" y2="{cy:.1f}" '
                f'stroke="{color}" stroke-width="2.2" opacity="0.35"/>'
            )
        out.append(
            f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}"/>'
        )
        cls = "val-v" if is_verified else "val"
        out.append(
            f'  <text x="{cx + 7.0:.1f}" y="{cy + 3.5:.1f}" class="{cls}">'
            f"{_fmt_num(float(med))}</text>"
        )
    return out


def render_ablations_svg(cohort: dict[str, Any]) -> str:
    """Render a minimal horizontal dot chart showing every distinct ablation config."""
    unique = _deduplicate_series(cohort)
    concs: list[int] = cohort["concurrencies"]
    c_min, c_max = concs[0], concs[-1]

    unique.sort(
        key=lambda e: (
            (
                (e["by_conc"].get(c_max) or e["points"][-1]).get("output_tok_s") or {}
            ).get("median", 0.0),
            1 if e["job"].get("matches_verified_config") else 0,
            e["job"].get("job_id", ""),
        ),
        reverse=True,
    )
    labels = _build_series_labels([e["job"] for e in unique])

    width = 980
    top = 74.0
    row_h = 23.0
    height = int(top + len(unique) * row_h + 30.0)
    label_right = 376.0
    left_panel = (390.0, 668.0)
    right_panel = (696.0, 964.0)

    gpus_set = sorted({e["job"].get("gpus") for e in unique if e["job"].get("gpus")})
    gpu_tag = (
        f"{gpus_set[0]}x H100 64GB"
        if len(gpus_set) == 1
        else f"{'/'.join(str(g) for g in gpus_set)}x H100 64GB"
    )
    title_text = f"{cohort['model']} ablations"
    subtitle_text = (
        f"{gpu_tag}, {cohort['subtitle']}, all {len(unique)} configs sorted by C{c_max}"
    )

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{html.escape(title_text)}">',
        "  <defs>",
        "    <style>",
        f"      .title {{ font: 600 15px {FONT_SANS}; fill: #111111; }}",
        f"      .sub {{ font: 400 11px {FONT_SANS}; fill: #666666; }}",
        f"      .ptitle {{ font: 600 11.5px {FONT_SANS}; fill: #222222; }}",
        f"      .tk {{ font: 400 10px {FONT_MONO}; fill: #666666; }}",
        f"      .row {{ font: 400 10.5px {FONT_SANS}; fill: #333333; }}",
        f"      .row-v {{ font: 600 10.5px {FONT_SANS}; fill: #111111; }}",
        f"      .val {{ font: 400 10px {FONT_MONO}; fill: #555555; }}",
        f"      .val-v {{ font: 600 10px {FONT_MONO}; fill: #111111; }}",
        "    </style>",
        "  </defs>",
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="16" y="26" class="title">{html.escape(title_text)}</text>',
        f'  <text x="16" y="43" class="sub">{html.escape(subtitle_text)}</text>',
    ]

    for idx, entry in enumerate(unique):
        y0 = top + idx * row_h
        if idx % 2 == 1:
            out.append(
                f'  <rect x="12" y="{y0:.1f}" width="{width - 24}" height="{row_h:.1f}" fill="#fafafa"/>'
            )
        jid = entry["job"]["job_id"]
        cls = "row-v" if entry["job"].get("matches_verified_config") else "row"
        out.append(
            f'  <text x="{label_right:.1f}" y="{y0 + row_h / 2.0 + 3.5:.1f}" '
            f'text-anchor="end" class="{cls}">{html.escape(labels[jid])}</text>'
        )

    out.extend(
        _ablation_panel_svg(
            entries=unique,
            conc=c_min,
            left=left_panel[0],
            right=left_panel[1],
            top=top,
            row_h=row_h,
        )
    )
    out.extend(
        _ablation_panel_svg(
            entries=unique,
            conc=c_max,
            left=right_panel[0],
            right=right_panel[1],
            top=top,
            row_h=row_h,
        )
    )
    out.append("</svg>\n")
    return "\n".join(out)


def _generic_vllm_serve_command(
    model_name: str, profile: dict[str, Any]
) -> tuple[str, list[str]]:
    """Build a portable vllm serve command and list MN5-specific env vars separately."""
    env = profile.get("env") or {}
    vllm_args = profile.get("vllm_args") or {}

    portable_env: list[str] = []
    mn5_env: list[str] = []
    for key, raw_val in env.items():
        val = str(raw_val)
        if any(key == p or key.startswith(p) for p in MN5_ONLY_ENV_PREFIXES):
            mn5_env.append(f"{key}={val}")
        else:
            portable_env.append(f"{key}={shlex.quote(val)}")

    cmd_lines: list[str] = []
    if portable_env:
        cmd_lines.append(" ".join(portable_env) + " \\")
    cmd_lines.append(f"vllm serve <MODEL_PATH_OR_ID:{model_name}> \\")

    arg_items: list[str] = []
    for flag, val in vllm_args.items():
        if val is False or val is None:
            continue
        if val is True:
            arg_items.append(f"  {flag}")
        else:
            text = str(val)
            if "/gpfs/" in text:
                text = re.sub(r"/gpfs/[^\s\"',}]+", "<LOCAL_PATH>", text)
            arg_items.append(f"  {flag} {shlex.quote(text)}")

    for i, item in enumerate(arg_items):
        suffix = " \\" if i < len(arg_items) - 1 else ""
        cmd_lines.append(f"{item}{suffix}")

    return "\n".join(cmd_lines), mn5_env


def render_explorer_html(
    report: dict[str, Any],
    verified_catalog: dict[str, dict[str, Any]],
) -> str:
    """Render a minimal, self-contained interactive benchmark explorer."""
    verified_payload: dict[str, Any] = {}
    for name, profile in sorted(verified_catalog.items()):
        cmd, mn5_env = _generic_vllm_serve_command(name, profile)
        verified_payload[name] = {
            k: v for k, v in profile.items() if k not in ("vllm_args", "env")
        }
        verified_payload[name]["portable_command"] = cmd
        verified_payload[name]["mn5_env"] = mn5_env

    embedded = {
        "schema_version": report.get("schema_version"),
        "verified_models": verified_payload,
        "jobs": report.get("jobs", []),
        "measurements": report.get("measurements", []),
    }
    json_blob = json.dumps(embedded, separators=(",", ":"), allow_nan=False).replace(
        "</", "<\\/"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MN5 Inference Benchmarks</title>
<style>
  :root {{
    --bg: #ffffff;
    --line: #e5e5e5;
    --ink: #111111;
    --muted: #666666;
    --soft: #fafafa;
    --mono: {FONT_MONO};
    --sans: {FONT_SANS};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 24px; background: var(--bg); color: var(--ink);
    font-family: var(--sans); font-size: 13px; line-height: 1.45;
  }}
  .wrap {{ max-width: 1140px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; border-bottom: 1px solid var(--line); padding-bottom: 10px; margin-bottom: 18px; }}
  h1 {{ margin: 0; font-size: 17px; font-weight: 600; }}
  .meta {{ font-size: 12px; color: var(--muted); }}
  .models {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 18px; }}
  .mbtn {{
    border: 1px solid var(--line); background: var(--bg); color: var(--ink);
    padding: 5px 10px; border-radius: 4px; cursor: pointer; font-size: 12px;
  }}
  .mbtn:hover {{ border-color: #999999; }}
  .mbtn.active {{ background: var(--ink); color: #ffffff; border-color: var(--ink); }}
  .sec {{ border-top: 1px solid var(--line); padding: 16px 0; }}
  .sec-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }}
  h2 {{ margin: 0; font-size: 13.5px; font-weight: 600; }}
  .specs {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-bottom: 10px; }}
  .specs strong {{ color: var(--ink); font-weight: 600; }}
  pre.cmd {{
    margin: 0; padding: 10px 12px; background: var(--soft); border: 1px solid var(--line);
    border-radius: 4px; font-family: var(--mono); font-size: 11.5px; overflow-x: auto; white-space: pre;
  }}
  .btn {{
    border: 1px solid var(--line); background: var(--bg); color: var(--ink);
    padding: 4px 9px; border-radius: 4px; cursor: pointer; font-size: 11.5px;
  }}
  .btn:hover {{ background: var(--soft); }}
  .bar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 12px; }}
  select {{
    padding: 5px 8px; border: 1px solid var(--line); border-radius: 4px;
    background: var(--bg); color: var(--ink); font-size: 12px; min-width: 260px;
  }}
  .seg {{ display: inline-flex; border: 1px solid var(--line); border-radius: 4px; overflow: hidden; }}
  .seg button {{ border: 0; background: var(--bg); padding: 4px 9px; font-size: 11.5px; cursor: pointer; color: var(--muted); }}
  .seg button.active {{ background: var(--ink); color: #ffffff; }}
  .runs {{ display: flex; flex-wrap: wrap; gap: 6px 14px; margin-bottom: 14px; font-size: 12px; }}
  .runs label {{ display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; }}
  .panel h3 {{ margin: 0 0 6px 0; font-size: 12px; font-weight: 600; color: var(--ink); }}
  .panel svg {{ width: 100%; height: auto; display: block; }}
  #tip {{
    position: fixed; pointer-events: none; z-index: 99; display: none;
    background: #111111; color: #ffffff; padding: 8px 10px; border-radius: 4px;
    font-size: 11px; font-family: var(--mono); line-height: 1.4; white-space: pre;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 5px 8px; border-bottom: 1px solid var(--line); text-align: left; }}
  th {{ font-weight: 600; color: var(--muted); }}
  td.n, th.n {{ text-align: right; font-family: var(--mono); }}
  details {{ margin-top: 10px; }}
  summary {{ cursor: pointer; font-size: 12px; color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>MN5 Inference Benchmarks</h1>
    <div class="meta" id="hmeta"></div>
  </header>

  <div class="models" id="models"></div>
  <div id="recipe"></div>

  <div class="sec">
    <div class="sec-head">
      <h2>Matched workload</h2>
      <span class="meta" id="cmeta"></span>
    </div>
    <div class="bar">
      <select id="cselect"></select>
      <div class="seg" id="scale-seg">
        <button data-val="total" class="active">Total tok/s</button>
        <button data-val="per_gpu">tok/s per GPU</button>
      </div>
      <div class="seg" id="lat-seg">
        <button data-val="interactivity" class="active">tok/s per user</button>
        <button data-val="tpot">p50 TPOT ms</button>
      </div>
    </div>
    <div class="runs" id="runs"></div>
    <div class="grid" id="grid"></div>
  </div>

  <div class="sec">
    <div class="sec-head"><h2>Measurements</h2></div>
    <div style="overflow-x:auto" id="tbl"></div>
    <details>
      <summary id="fsum">Failures and warnings</summary>
      <div style="overflow-x:auto; margin-top:8px" id="ftbl"></div>
    </details>
  </div>
</div>
<div id="tip"></div>

<script id="bench-data" type="application/json">{json_blob}</script>
<script>
(function () {{
  const DATA = JSON.parse(document.getElementById("bench-data").textContent);
  const STYLES = [
    ["#3b6ea5", ""], ["#b85d3b", ""], ["#4a7c59", ""],
    ["#737373", "5,3"], ["#a3a3a3", "2,3"], ["#6b5b7b", "6,3"]
  ];
  const VERIFIED_STYLE = ["#111111", ""];
  const CFG_KEYS = [
    "vllm_version","gpus","tp","pp","dp","moe_backend","attention_backend",
    "speculation","draft_sample_method","prefix_cache","kv_dtype",
    "extensible_kv_cache","cudagraph_capture_size","batch_tokens",
    "max_sequences","nccl_ib_hca","nccl_algo","nccl_symm_mem","disabled_kernels"
  ];

  const byId = Object.fromEntries(DATA.jobs.map(j => [j.job_id, j]));
  document.getElementById("hmeta").textContent =
    `${{DATA.jobs.length}} trials, ${{DATA.measurements.length}} cases, H100 64GB`;

  function norm(k, v) {{
    if ((k === "pp" || k === "dp") && (v == null || v === 1 || v === "1")) return 1;
    if ((k === "moe_backend" || k === "kv_dtype") && (v == null || v === "" || v === "auto")) return "auto";
    if (k === "nccl_symm_mem" && (v == null || v === "" || v === "0" || v === 0 || v === false)) return "0";
    if (k === "extensible_kv_cache" && v !== false) return true;
    return v;
  }}

  function fmt(v, dec) {{
    if (v == null || !Number.isFinite(v)) return "-";
    if (dec != null) return v.toLocaleString(undefined, {{minimumFractionDigits: dec, maximumFractionDigits: dec}});
    if (Math.abs(v) >= 1000) return Math.round(v).toLocaleString();
    if (Math.abs(v) >= 100) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(1);
    return v.toFixed(2);
  }}

  function fmtReason(c) {{
    if (!c) return "";
    const out = [];
    if (c.chat_template_kwargs) {{
      for (const [k, v] of Object.entries(c.chat_template_kwargs).sort()) {{
        if (k === "clear_thinking") continue;
        const name = k === "reasoning_effort" ? "effort" : k;
        out.push(`${{name}} ${{typeof v === "boolean" ? (v ? "on" : "off") : v}}`);
      }}
    }}
    if (c.reasoning_effort != null) out.push(`effort ${{c.reasoning_effort}}`);
    return out.join(", ");
  }}

  function cohortsFor(model) {{
    const map = new Map();
    for (const m of DATA.measurements) {{
      if (!m.eligible_for_performance_comparison) continue;
      const j = byId[m.job_id];
      if (!j || j.model !== model) continue;
      if (m.concurrency == null || !m.output_tok_s || !Number.isFinite(m.output_tok_s.median)) continue;
      const key = JSON.stringify([
        m.dataset, m.requested_input_tokens ?? null, m.output_token_budget ?? null,
        !!m.fixed_output_budget, JSON.stringify(m.reasoning_controls || {{}}), m.temperature ?? null
      ]);
      if (!map.has(key)) {{
        const io = m.requested_input_tokens != null ? `${{m.requested_input_tokens}}/${{m.output_token_budget ?? "?"}}` : `max ${{m.output_token_budget ?? "?"}}`;
        const r = fmtReason(m.reasoning_controls);
        map.set(key, {{
          key,
          label: `${{m.dataset}} ${{io}}${{m.fixed_output_budget ? " fixed" : ""}}${{r ? ", " + r : ""}}`,
          byJob: new Map(),
          concs: new Set(),
        }});
      }}
      const c = map.get(key);
      c.concs.add(m.concurrency);
      if (!c.byJob.has(j.job_id)) c.byJob.set(j.job_id, new Map());
      c.byJob.get(j.job_id).set(m.concurrency, m);
    }}
    return [...map.values()]
      .map(c => ({{ ...c, concs: [...c.concs].sort((a, b) => a - b) }}))
      .sort((a, b) => (b.concs.length - a.concs.length) || (b.byJob.size - a.byJob.size));
  }}

  function labelsFor(jobs) {{
    const out = {{}};
    if (jobs.length === 1) {{
      const j = jobs[0];
      out[j.job_id] = `${{j.vllm_version ? "v" + j.vllm_version + " " : ""}}TP${{j.tp ?? "?"}}${{j.matches_verified_config ? " (verified)" : ""}} [${{j.job_id}}]`;
      return out;
    }}
    const varying = new Set(CFG_KEYS.filter(k => new Set(jobs.map(j => JSON.stringify(norm(k, j[k])))).size > 1));
    for (const j of jobs) {{
      const t = [];
      if (varying.has("vllm_version") && j.vllm_version) t.push("v" + j.vllm_version.replace(/\\.0$/, ""));
      if (varying.has("tp") || varying.has("dp") || varying.has("pp")) {{
        let s = `TP${{j.tp ?? "?"}}`;
        if (norm("dp", j.dp) !== 1) s += `/DP${{norm("dp", j.dp)}}`;
        if (norm("pp", j.pp) !== 1) s += `/PP${{norm("pp", j.pp)}}`;
        t.push(s);
      }}
      if (varying.has("max_sequences") && j.max_sequences != null) t.push(`seqs ${{j.max_sequences}}`);
      if (varying.has("cudagraph_capture_size")) t.push(j.cudagraph_capture_size != null ? `CG${{j.cudagraph_capture_size}}` : "CG auto");
      if (varying.has("speculation") || varying.has("draft_sample_method")) {{
        if (!j.speculation || j.speculation === "off") t.push("no spec");
        else {{
          const sp = j.speculation.replace(":", "");
          t.push(varying.has("draft_sample_method") && j.draft_sample_method ? `${{sp}} ${{j.draft_sample_method === "probabilistic" ? "prob" : j.draft_sample_method}}` : sp);
        }}
      }}
      if (varying.has("moe_backend") && norm("moe_backend", j.moe_backend) !== "auto") t.push(norm("moe_backend", j.moe_backend));
      if (varying.has("attention_backend") && j.attention_backend) t.push(j.attention_backend.includes("FLASHINFER") ? "FI-MLA" : j.attention_backend);
      if (varying.has("kv_dtype") && norm("kv_dtype", j.kv_dtype) !== "auto") t.push(`${{norm("kv_dtype", j.kv_dtype)}} KV`);
      if (varying.has("batch_tokens") && j.batch_tokens != null) t.push(`batch ${{j.batch_tokens}}`);
      if (varying.has("prefix_cache")) t.push(`cache ${{j.prefix_cache}}`);
      if (varying.has("nccl_ib_hca") || varying.has("nccl_algo")) {{
        const ib = !!j.nccl_ib_hca, tr = String(j.nccl_algo || "").toLowerCase().includes("tree");
        if (ib && tr) t.push("IB Tree"); else if (ib) t.push("IB"); else if (tr) t.push("Tree");
      }}
      if (varying.has("nccl_symm_mem") && norm("nccl_symm_mem", j.nccl_symm_mem) === "1") t.push("symm-mem");
      if (varying.has("disabled_kernels") && j.disabled_kernels) t.push(j.disabled_kernels.includes("Humming") ? "MarlinLin" : "no-kern");
      out[j.job_id] = `${{t.join(", ") || "baseline"}}${{j.matches_verified_config ? " (verified)" : ""}} [${{j.job_id}}]`;
    }}
    return out;
  }}

  const models = [...new Set([...Object.keys(DATA.verified_models || {{}}), ...DATA.jobs.map(j => j.model)])].sort((a, b) => {{
    const ca = cohortsFor(a).length > 0 ? 1 : 0, cb = cohortsFor(b).length > 0 ? 1 : 0;
    const va = DATA.verified_models?.[a] ? 1 : 0, vb = DATA.verified_models?.[b] ? 1 : 0;
    return (vb - va) || (cb - ca) || a.localeCompare(b);
  }});

  let state = {{
    model: models.includes("DeepSeek-V4.1-Flash-1214") ? "DeepSeek-V4.1-Flash-1214" : models[0],
    cohortIdx: 0,
    scale: "total",
    latMode: "interactivity",
    enabled: new Set(),
  }};

  const tip = document.getElementById("tip");
  const showTip = (ev, txt) => {{
    tip.textContent = txt;
    tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 320, ev.clientX + 12) + "px";
    tip.style.top = Math.min(window.innerHeight - 140, ev.clientY + 12) + "px";
  }};
  const hideTip = () => {{ tip.style.display = "none"; }};

  function niceTicks(vmin, vmax, n = 5) {{
    if (vmax <= vmin) vmax = vmin + 1;
    const raw = (vmax - vmin) / Math.max(n - 1, 1);
    const mag = 10 ** Math.floor(Math.log10(raw));
    const r = raw / mag;
    const step = (r <= 1 ? 1 : r <= 2 ? 2 : r <= 2.5 ? 2.5 : r <= 5 ? 5 : 10) * mag;
    const lo = Math.floor(vmin / step) * step, hi = Math.ceil(vmax / step) * step;
    const out = [];
    for (let x = lo; x <= hi + step * 1e-6 && out.length < 18; x += step) out.push(Number(x.toFixed(8)));
    return out;
  }}

  function panel(parent, cfg) {{
    const W = 480, H = 260, L = 58, R = 466, T = 12, B = 218;
    const div = document.createElement("div");
    div.className = "panel";
    const h3 = document.createElement("h3");
    h3.textContent = cfg.title;
    div.appendChild(h3);

    const pts = cfg.series.flatMap(s => s.pts);
    if (!pts.length) {{
      const d = document.createElement("div");
      d.className = "meta";
      d.textContent = "No data";
      div.appendChild(d);
      parent.appendChild(div);
      return;
    }}

    const yt = niceTicks(0, Math.max(...pts.map(p => p.ymax ?? p.y)) * 1.1, 5);
    const yLo = yt[0], yHi = yt[yt.length - 1];
    const mapY = v => B - ((v - yLo) / Math.max(yHi - yLo, 1e-9)) * (B - T);

    let xt = [], mapX;
    if (cfg.cats) {{
      const pad = 18;
      mapX = idx => cfg.cats.length === 1 ? (L + R) / 2 : L + pad + ((R - L - 2 * pad) * idx) / (cfg.cats.length - 1);
    }} else {{
      const xs = pts.map(p => p.x);
      const xMin = Math.min(...xs), xMax = Math.max(...xs);
      const pad = Math.max((xMax - xMin) * 0.12, xMax * 0.08, 1);
      xt = niceTicks(Math.max(0, xMin - pad), xMax + pad, 5);
      const xLo = xt[0], xHi = xt[xt.length - 1];
      mapX = v => L + ((v - xLo) / Math.max(xHi - xLo, 1e-9)) * (R - L);
    }}

    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);
    const el = (tag, attrs, txt) => {{
      const n = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, String(v));
      if (txt != null) n.textContent = txt;
      return n;
    }};

    for (const ty of yt) {{
      const y = mapY(ty);
      svg.appendChild(el("line", {{x1: L, y1: y, x2: R, y2: y, stroke: "#efefef"}}));
      svg.appendChild(el("text", {{x: L - 7, y: y + 3.5, "text-anchor": "end", fill: "#666", "font-size": 10, "font-family": "var(--mono)"}}, fmt(ty, 0)));
    }}
    svg.appendChild(el("line", {{x1: L, y1: T, x2: L, y2: B, stroke: "#ccc"}}));
    svg.appendChild(el("line", {{x1: L, y1: B, x2: R, y2: B, stroke: "#ccc"}}));

    if (cfg.cats) {{
      cfg.cats.forEach((c, i) => {{
        const x = mapX(i);
        svg.appendChild(el("line", {{x1: x, y1: B, x2: x, y2: B + 4, stroke: "#ccc"}}));
        svg.appendChild(el("text", {{x, y: B + 16, "text-anchor": "middle", fill: "#666", "font-size": 10, "font-family": "var(--mono)"}}, `C${{c}}`));
      }});
    }} else {{
      for (const tx of xt) {{
        const x = mapX(tx);
        svg.appendChild(el("line", {{x1: x, y1: B, x2: x, y2: B + 4, stroke: "#ccc"}}));
        svg.appendChild(el("text", {{x, y: B + 16, "text-anchor": "middle", fill: "#666", "font-size": 10, "font-family": "var(--mono)"}}, fmt(tx, 0)));
      }}
    }}
    svg.appendChild(el("text", {{x: (L + R) / 2, y: B + 32, "text-anchor": "middle", fill: "#555", "font-size": 10.5}}, cfg.xLabel));

    const ordered = [...cfg.series].sort((a, b) => (a.verified ? 1 : 0) - (b.verified ? 1 : 0));
    for (const s of ordered) {{
      if (s.pts.length >= 2) {{
        const attrs = {{
          fill: "none", stroke: s.color, "stroke-width": s.verified ? 2.3 : 1.6,
          "stroke-linejoin": "round", "stroke-linecap": "round",
          points: s.pts.map(p => `${{mapX(p.x).toFixed(1)}},${{mapY(p.y).toFixed(1)}}`).join(" ")
        }};
        if (s.dash) attrs["stroke-dasharray"] = s.dash;
        svg.appendChild(el("polyline", attrs));
      }}
      for (const p of s.pts) {{
        const cx = mapX(p.x), cy = mapY(p.y);
        if (p.ymin != null && p.ymax != null && p.ymax > p.ymin) {{
          svg.appendChild(el("line", {{x1: cx, y1: mapY(p.ymax), x2: cx, y2: mapY(p.ymin), stroke: s.color, opacity: 0.45}}));
        }}
        const dot = el("circle", {{cx, cy, r: s.verified ? 4 : 3.2, fill: s.color, stroke: "#fff", "stroke-width": 1.2, style: "cursor:pointer"}});
        dot.addEventListener("mousemove", ev => showTip(ev, p.tip));
        dot.addEventListener("mouseleave", hideTip);
        svg.appendChild(dot);
      }}
    }}

    div.appendChild(svg);
    parent.appendChild(div);
  }}

  function render() {{
    const mDiv = document.getElementById("models");
    mDiv.innerHTML = "";
    for (const m of models) {{
      const b = document.createElement("button");
      b.className = "mbtn" + (m === state.model ? " active" : "");
      b.textContent = m;
      b.onclick = () => {{ state.model = m; state.cohortIdx = 0; state.enabled = new Set(); render(); }};
      mDiv.appendChild(b);
    }}

    const rDiv = document.getElementById("recipe");
    const vp = DATA.verified_models?.[state.model];
    if (vp) {{
      const mn5 = vp.mn5_env?.length
        ? `<details><summary>MN5 env (${{vp.mn5_env.length}})</summary><pre class="cmd" style="margin-top:6px">${{vp.mn5_env.join("\\n")}}</pre></details>`
        : "";
      rDiv.innerHTML = `<div class="sec">
        <div class="sec-head"><h2>Verified serving config</h2><button class="btn" id="copy-btn">Copy command</button></div>
        <div class="specs">
          <span><strong>GPUs:</strong> ${{vp.gpus ?? "?"}}x H100 64GB (${{vp.nodes ?? 1}}x${{vp.gpus_per_node ?? "?"}})</span>
          <span><strong>vLLM:</strong> ${{vp.vllm_version ?? "-"}}</span>
          <span><strong>Context:</strong> ${{(vp.context_limit ?? 0).toLocaleString()}}</span>
          <span><strong>Spec:</strong> ${{vp.speculation ?? "off"}}${{vp.draft_sample_method ? " " + vp.draft_sample_method : ""}}</span>
          <span><strong>Prefix cache:</strong> ${{vp.prefix_cache ?? "default"}}</span>
        </div>
        <pre class="cmd" id="pcmd"></pre>${{mn5}}
      </div>`;
      document.getElementById("pcmd").textContent = vp.portable_command;
      document.getElementById("copy-btn").onclick = () => {{
        navigator.clipboard?.writeText(vp.portable_command);
        document.getElementById("copy-btn").textContent = "Copied";
        setTimeout(() => {{ const b = document.getElementById("copy-btn"); if (b) b.textContent = "Copy command"; }}, 1200);
      }};
    }} else {{
      rDiv.innerHTML = "";
    }}

    const cohorts = cohortsFor(state.model);
    const sel = document.getElementById("cselect");
    sel.innerHTML = "";
    const grid = document.getElementById("grid");
    const runs = document.getElementById("runs");
    const tbl = document.getElementById("tbl");

    if (!cohorts.length) {{
      document.getElementById("cmeta").textContent = "";
      runs.innerHTML = "";
      grid.innerHTML = '<div class="meta">No eligible performance benchmark runs archived for this model.</div>';
      tbl.innerHTML = "";
    }} else {{
      if (state.cohortIdx >= cohorts.length) state.cohortIdx = 0;
      cohorts.forEach((c, idx) => {{
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = `${{c.label}} (${{c.byJob.size}} runs)`;
        if (idx === state.cohortIdx) opt.selected = true;
        sel.appendChild(opt);
      }});
      sel.onchange = () => {{ state.cohortIdx = Number(sel.value); state.enabled = new Set(); render(); }};

      const cohort = cohorts[state.cohortIdx];
      const jobs = [...cohort.byJob.keys()].map(id => byId[id]).sort((a, b) =>
        ((b.matches_verified_config ? 1 : 0) - (a.matches_verified_config ? 1 : 0)) ||
        b.date.localeCompare(a.date) || b.job_id.localeCompare(a.job_id)
      );
      if (!state.enabled.size) jobs.slice(0, 6).forEach(j => state.enabled.add(j.job_id));
      const labels = labelsFor(jobs);
      const stMap = {{}};
      let sIdx = 0;
      for (const j of jobs) stMap[j.job_id] = j.matches_verified_config ? VERIFIED_STYLE : STYLES[sIdx++ % STYLES.length];

      document.getElementById("cmeta").textContent = `${{jobs.length}} matched runs`;
      runs.innerHTML = "";
      for (const j of jobs) {{
        const lab = document.createElement("label");
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = state.enabled.has(j.job_id);
        cb.onchange = () => {{
          if (cb.checked) state.enabled.add(j.job_id); else state.enabled.delete(j.job_id);
          render();
        }};
        const dot = document.createElement("span");
        dot.className = "dot";
        dot.style.background = stMap[j.job_id][0];
        const sp = document.createElement("span");
        sp.textContent = labels[j.job_id];
        if (j.matches_verified_config) sp.style.fontWeight = "600";
        lab.append(cb, dot, sp);
        runs.appendChild(lab);
      }}

      const active = jobs.filter(j => state.enabled.has(j.job_id));
      const perGpu = state.scale === "per_gpu";
      const unit = perGpu ? "tok/s per GPU" : "Output tok/s";
      const sv = (v, j) => (v == null ? null : (perGpu && j.gpus ? v / j.gpus : v));
      const activeConcs = [...new Set(active.flatMap(j => [...cohort.byJob.get(j.job_id).keys()]))].sort((a, b) => a - b);
      const concs = activeConcs.length ? activeConcs : cohort.concs;
      const cIdx = Object.fromEntries(concs.map((c, i) => [c, i]));

      const tipText = (j, m) => {{
        const ot = m.output_tok_s || {{}};
        const tpot = m.tpot_p50_ms?.median;
        const ttftTail = m.ttft_p99_ms?.median != null
          ? `p99 ${{fmt(m.ttft_p99_ms.median)}}`
          : (m.ttft_p95_ms?.median != null ? `p95 ${{fmt(m.ttft_p95_ms.median)}}` : null);
        const tpotTail = m.tpot_p99_ms?.median != null
          ? `p99 ${{fmt(m.tpot_p99_ms.median)}}`
          : (m.tpot_p95_ms?.median != null ? `p95 ${{fmt(m.tpot_p95_ms.median)}}` : null);
        return [
          `${{labels[j.job_id]}} (${{j.date}})`,
          `C${{m.concurrency}}, ${{m.repeats ?? "?"}} repeats, ${{j.gpus ?? "?"}} GPUs`,
          `Output: ${{fmt(ot.median)}} tok/s (${{fmt(ot.min)}}..${{fmt(ot.max)}})`,
          `TTFT: p50 ${{fmt(m.ttft_p50_ms?.median)}} ms${{ttftTail ? ", " + ttftTail + " ms" : ""}}`,
          `TPOT: p50 ${{fmt(tpot)}} ms${{tpotTail ? ", " + tpotTail + " ms" : ""}}`,
          m.draft_acceptance_percent?.median != null ? `Draft acc: ${{fmt(m.draft_acceptance_percent.median)}}%` : null,
        ].filter(Boolean).join("\\n");
      }};

      grid.innerHTML = "";
      panel(grid, {{
        title: `Throughput (${{unit}})`,
        cats: concs,
        xLabel: "Concurrency",
        series: active.map(j => ({{
          color: stMap[j.job_id][0], dash: stMap[j.job_id][1], verified: !!j.matches_verified_config,
          pts: concs.filter(c => cohort.byJob.get(j.job_id).has(c)).map(c => {{
            const m = cohort.byJob.get(j.job_id).get(c);
            return {{ x: cIdx[c], y: sv(m.output_tok_s.median, j), ymin: sv(m.output_tok_s.min, j), ymax: sv(m.output_tok_s.max, j), tip: tipText(j, m) }};
          }}),
        }})),
      }});

      const inter = state.latMode === "interactivity";
      panel(grid, {{
        title: inter ? `Throughput vs interactivity` : `Throughput vs TPOT`,
        xLabel: inter ? "tok/s per user (1000 / p50 TPOT ms)" : "p50 TPOT (ms)",
        series: active.map(j => ({{
          color: stMap[j.job_id][0], dash: stMap[j.job_id][1], verified: !!j.matches_verified_config,
          pts: concs.filter(c => cohort.byJob.get(j.job_id).has(c)).map(c => {{
            const m = cohort.byJob.get(j.job_id).get(c);
            const tpot = m.tpot_p50_ms?.median;
            return tpot > 0 ? {{ x: inter ? 1000 / tpot : tpot, y: sv(m.output_tok_s.median, j), tip: tipText(j, m) }} : null;
          }}).filter(Boolean),
        }})),
      }});

      panel(grid, {{
        title: "p50 TTFT (ms)",
        cats: concs,
        xLabel: "Concurrency",
        series: active.map(j => ({{
          color: stMap[j.job_id][0], dash: stMap[j.job_id][1], verified: !!j.matches_verified_config,
          pts: concs.filter(c => cohort.byJob.get(j.job_id).has(c)).map(c => {{
            const m = cohort.byJob.get(j.job_id).get(c);
            const t = m.ttft_p50_ms?.median;
            return Number.isFinite(t) ? {{ x: cIdx[c], y: t, ymin: m.ttft_p50_ms?.min, ymax: m.ttft_p50_ms?.max, tip: tipText(j, m) }} : null;
          }}).filter(Boolean),
        }})),
      }});

      const rows = active.flatMap(j =>
        concs.filter(c => cohort.byJob.get(j.job_id).has(c)).map(c => {{
          const m = cohort.byJob.get(j.job_id).get(c);
          const ot = m.output_tok_s || {{}}, tpot = m.tpot_p50_ms?.median;
          const ttftTail = m.ttft_p99_ms?.median ?? m.ttft_p95_ms?.median;
          const tpotTail = m.tpot_p99_ms?.median ?? m.tpot_p95_ms?.median;
          return `<tr>
            <td><span class="dot" style="background:${{stMap[j.job_id][0]}};margin-right:6px"></span>${{labels[j.job_id]}}</td>
            <td class="n">C${{c}}</td>
            <td class="n">${{fmt(ot.median)}} (${{fmt(ot.min)}}..${{fmt(ot.max)}})</td>
            <td class="n">${{j.gpus ? fmt(ot.median / j.gpus) : "-"}}</td>
            <td class="n">${{fmt(m.ttft_p50_ms?.median)}} / ${{fmt(ttftTail)}}</td>
            <td class="n">${{fmt(tpot)}} / ${{fmt(tpotTail)}}</td>
            <td class="n">${{tpot > 0 ? fmt(1000 / tpot) : "-"}}</td>
            <td class="n">${{m.draft_acceptance_percent?.median != null ? fmt(m.draft_acceptance_percent.median) + "%" : "-"}}</td>
          </tr>`;
        }})
      ).join("");
      tbl.innerHTML = `<table>
        <thead><tr><th>Run</th><th class="n">C</th><th class="n">Output tok/s</th><th class="n">tok/s/GPU</th><th class="n">TTFT p50/tail ms</th><th class="n">TPOT p50/tail ms</th><th class="n">tok/s/user</th><th class="n">Draft acc</th></tr></thead>
        <tbody>${{rows}}</tbody></table>`;
    }}

    const bad = DATA.jobs.filter(j => j.model === state.model && (!j.completed || j.quality_warnings?.length));
    document.getElementById("fsum").textContent = `Failures and warnings (${{bad.length}})`;
    document.getElementById("ftbl").innerHTML = bad.length
      ? `<table><thead><tr><th>Date</th><th>Job</th><th>Status</th><th>vLLM</th><th>Details</th></tr></thead><tbody>` +
        bad.map(j => `<tr><td>${{j.date}}</td><td class="n">${{j.job_id}}</td><td>${{j.status}}</td><td>${{j.vllm_version ?? "-"}}</td><td>${{j.error || (j.quality_warnings || []).join("; ") || "-"}}</td></tr>`).join("") +
        `</tbody></table>`
      : `<div class="meta">None</div>`;
  }}

  document.querySelectorAll("#scale-seg button").forEach(b => b.onclick = () => {{
    state.scale = b.dataset.val;
    document.querySelectorAll("#scale-seg button").forEach(x => x.classList.toggle("active", x === b));
    render();
  }});
  document.querySelectorAll("#lat-seg button").forEach(b => b.onclick = () => {{
    state.latMode = b.dataset.val;
    document.querySelectorAll("#lat-seg button").forEach(x => x.classList.toggle("active", x === b));
    render();
  }});

  render();
}})();
</script>
</body>
</html>
"""


def _serving_standard_regimes(
    rows: list[dict[str, Any]],
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Group serving-standard-v1 rows into the four workload regimes."""
    regime_defs = (
        ("chat-1k-1k-", "1K/1K chat"),
        ("prefill-8k-1k-", "8K/1K prefill"),
        ("decode-1k-8k-", "1K/8K decode"),
        ("prefix-16k-", "16K prefix"),
    )
    out: list[tuple[str, list[dict[str, Any]]]] = []
    for prefix, label in regime_defs:
        pts = sorted(
            [
                r
                for r in rows
                if str(r.get("case", "")).startswith(prefix)
                and isinstance(r.get("concurrency"), int)
                and _finite((r.get("output_tok_s") or {}).get("median"))
            ],
            key=lambda r: r["concurrency"],
        )
        if pts:
            out.append((label, pts))
    return out


def render_serving_standard_svg(job: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """Render a minimal 2-panel SVG comparing the four serving-standard-v1 regimes."""
    regimes = _serving_standard_regimes(rows)
    concs = sorted({pt["concurrency"] for _, pts in regimes for pt in pts})
    conc_to_idx = {c: i for i, c in enumerate(concs)}

    regime_styles = (
        ("#111111", ""),
        ("#3b6ea5", ""),
        ("#b85d3b", ""),
        ("#4a7c59", "5,3"),
    )

    width, plot_top, plot_h = 980, 74.0, 240.0
    plot_bottom = plot_top + plot_h
    legend_top = plot_bottom + 48.0
    height = int(legend_top + 32.0)
    lp_bounds = (68.0, 456.0)
    rp_bounds = (548.0, 956.0)

    y_vals = [
        float(pt["output_tok_s"][k])
        for _, pts in regimes
        for pt in pts
        for k in ("median", "min", "max")
        if _finite((pt.get("output_tok_s") or {}).get(k))
    ]
    px_vals = [
        1000.0 / float(pt["tpot_p50_ms"]["median"])
        for _, pts in regimes
        for pt in pts
        if _finite((pt.get("tpot_p50_ms") or {}).get("median"))
        and float(pt["tpot_p50_ms"]["median"]) > 0
    ]
    y_ticks = _nice_ticks(0.0, (max(y_vals) if y_vals else 100.0) * 1.1, count=5)
    y_lo, y_hi = y_ticks[0], y_ticks[-1]
    has_pareto = len(px_vals) >= 2
    if has_pareto:
        px_min, px_max = min(px_vals), max(px_vals)
        px_pad = max((px_max - px_min) * 0.12, px_max * 0.08, 1.0)
        px_ticks = _nice_ticks(max(0.0, px_min - px_pad), px_max + px_pad, count=5)
    else:
        px_ticks = [0.0, 1.0]
    px_lo, px_hi = px_ticks[0], px_ticks[-1]

    def map_y(val: float) -> float:
        return plot_bottom - ((val - y_lo) / max(y_hi - y_lo, 1e-9)) * plot_h

    def map_lp_x(conc_idx: int) -> float:
        if len(concs) == 1:
            return (lp_bounds[0] + lp_bounds[1]) / 2.0
        pad = 22.0
        usable = (lp_bounds[1] - lp_bounds[0]) - 2 * pad
        return lp_bounds[0] + pad + usable * (conc_idx / (len(concs) - 1))

    def map_rp_x(val: float) -> float:
        return rp_bounds[0] + ((val - px_lo) / max(px_hi - px_lo, 1e-9)) * (
            rp_bounds[1] - rp_bounds[0]
        )

    gpus = job.get("gpus") or "?"
    vllm_v = f"v{job['vllm_version']}" if job.get("vllm_version") else ""
    cache = f"prefix cache {job.get('prefix_cache', 'default')}"
    title_text = f"{job['model']} serving regimes"
    subtitle_text = ", ".join(
        p
        for p in (
            f"{gpus}x H100 64GB",
            vllm_v,
            cache,
            f"temp 0.6, job {job['job_id']}",
        )
        if p
    )

    out = _svg_axes(
        width=width,
        height=height,
        plot_top=plot_top,
        plot_h=plot_h,
        lp_bounds=lp_bounds,
        rp_bounds=rp_bounds,
        title_text=title_text,
        subtitle_text=subtitle_text,
        concs=concs,
        y_ticks=y_ticks,
        px_ticks=px_ticks,
        has_pareto=has_pareto,
        map_y=map_y,
        map_lp_x=map_lp_x,
        map_rp_x=map_rp_x,
    )

    for idx, (_label, pts) in enumerate(regimes):
        color, dash = regime_styles[idx % len(regime_styles)]
        pseudo_entry = {
            "job": {"matches_verified_config": idx == 0},
            "points": pts,
        }
        out.extend(
            _draw_left_series(pseudo_entry, color, dash, conc_to_idx, map_lp_x, map_y)
        )
        if has_pareto:
            out.extend(
                _draw_right_series(
                    pseudo_entry,
                    color,
                    dash,
                    idx == 0,
                    plot_top,
                    rp_bounds[1],
                    map_rp_x,
                    map_y,
                )
            )

    col_w = (width - 32.0) / max(len(regimes), 1)
    for idx, (label, _pts) in enumerate(regimes):
        color, dash = regime_styles[idx % len(regime_styles)]
        lx = 16.0 + idx * col_w
        ly = legend_top + 6.0
        sw = 2.3 if idx == 0 else 1.6
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        cls = "leg-v" if idx == 0 else "leg"
        out.extend(
            [
                f'  <line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 18:.1f}" y2="{ly:.1f}" stroke="{color}" stroke-width="{sw}"{dash_attr}/>',
                f'  <circle cx="{lx + 9:.1f}" cy="{ly:.1f}" r="3" fill="{color}"/>',
                f'  <text x="{lx + 24:.1f}" y="{ly + 3.5:.1f}" class="{cls}">{html.escape(label)}</text>',
            ]
        )
    out.append("</svg>\n")
    return "\n".join(out)


def render_all(
    report: dict[str, Any],
    repo: Path,
    verified_catalog: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[Path, str], dict[str, list[dict[str, Any]]], Path]:
    """Generate all SVG chart contents and the interactive HTML explorer in memory."""
    cohorts_by_model = _collect_cohorts(report)
    selected = _select_static_cohorts(cohorts_by_model)

    files: dict[Path, str] = {}
    charts_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    charts_dir = repo / "docs/assets/benchmarks"

    for model, cohorts in sorted(selected.items()):
        model_slug = _slugify(model)
        ablation_candidate: dict[str, Any] | None = None
        for cohort in cohorts:
            filename = f"{model_slug}-{cohort['slug_suffix']}.svg"
            path = charts_dir / filename
            files[path] = render_cohort_svg(cohort)
            charts_by_model[model].append(
                {
                    "path": path,
                    "alt": f"{model} ({cohort['short_title']}) benchmark chart",
                    "cohort": cohort["short_title"],
                }
            )
            unique_count = len(_deduplicate_series(cohort))
            if unique_count > 5 and (
                ablation_candidate is None
                or unique_count > len(_deduplicate_series(ablation_candidate))
            ):
                ablation_candidate = cohort
        if ablation_candidate is not None:
            abl_path = charts_dir / f"{model_slug}-ablations.svg"
            files[abl_path] = render_ablations_svg(ablation_candidate)
            charts_by_model[model].append(
                {
                    "path": abl_path,
                    "alt": f"{model} all ablations ({ablation_candidate['short_title']})",
                    "cohort": f"all ablations ({ablation_candidate['short_title']})",
                }
            )

    # Render a 4-regime summary SVG for each model's latest serving-standard-v1 run.
    meas_by_job: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in report.get("measurements", []):
        if row.get("eligible_for_performance_comparison"):
            meas_by_job[row["job_id"]].append(row)
    std_by_model: dict[str, dict[str, Any]] = {}
    for job in report.get("jobs", []):
        if job.get("suite_name") != "serving-standard-v1" or not job.get("completed"):
            continue
        model = job["model"]
        prev = std_by_model.get(model)
        rank = (
            1 if job.get("matches_verified_config") else 0,
            job.get("date", ""),
            job.get("job_id", ""),
        )
        if prev is None or rank > (
            1 if prev.get("matches_verified_config") else 0,
            prev.get("date", ""),
            prev.get("job_id", ""),
        ):
            std_by_model[model] = job
    for model, job in sorted(std_by_model.items()):
        rows = meas_by_job.get(job["job_id"], [])
        if len(_serving_standard_regimes(rows)) >= 2:
            std_path = charts_dir / f"{_slugify(model)}-serving-standard.svg"
            files[std_path] = render_serving_standard_svg(job, rows)
            charts_by_model[model].insert(
                0,
                {
                    "path": std_path,
                    "alt": f"{model} serving regimes (1K/1K, 8K/1K, 1K/8K, 16K prefix)",
                    "cohort": "serving-standard-v1",
                },
            )

    explorer_path = repo / "docs/benchmark-explorer.html"
    files[explorer_path] = render_explorer_html(
        report, verified_catalog=verified_catalog or {}
    )
    return files, dict(charts_by_model), explorer_path


def _load_verified_catalog_from_yaml(repo: Path) -> dict[str, dict[str, Any]]:
    """Read raw models.yaml profiles when plot_benchmarks.py runs standalone."""
    catalog_path = repo / "vec_inf/config/marenostrum5/models.yaml"
    if not catalog_path.is_file():
        return {}
    raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8")) or {}
    models = raw.get("models", {})
    if not isinstance(models, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for name, cfg in models.items():
        if not isinstance(cfg, dict):
            continue
        gpus_per_node = int(cfg.get("gpus_per_node", 0) or 0)
        num_nodes = int(cfg.get("num_nodes", 1) or 1)
        args = cfg.get("vllm_args", {})
        spec = args.get("--speculative-config")
        if isinstance(spec, str):
            spec = json.loads(spec)
        if not isinstance(spec, dict):
            spec = {}
        img = str(cfg.get("image_path", ""))
        ver_match = re.search(r"vllm[_-]openai[_-](\d+\.\d+\.\d+)", img)
        cache = (
            "off"
            if args.get("--no-enable-prefix-caching")
            or args.get("--disable-prefix-caching")
            else ("on" if args.get("--enable-prefix-caching") else "default")
        )
        out[name] = {
            "model": name,
            "model_type": cfg.get("model_type"),
            "gpus": gpus_per_node * num_nodes or None,
            "gpus_per_node": gpus_per_node or None,
            "nodes": num_nodes,
            "vllm_version": ver_match[1] if ver_match else None,
            "context_limit": args.get("--max-model-len"),
            "speculation": (
                f"{spec.get('method', 'draft')}:{spec.get('num_speculative_tokens', '?')}"
                if spec
                else "off"
            ),
            "draft_sample_method": spec.get("draft_sample_method") if spec else None,
            "prefix_cache": cache,
            "vllm_args": args,
            "env": cfg.get("env", {}),
        }
    return out


def main() -> None:
    """Regenerate benchmark SVG charts and explorer from benchmarks/index.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    report = json.loads((repo / "benchmarks/index.json").read_text(encoding="utf-8"))
    verified_full = _load_verified_catalog_from_yaml(repo)
    files, charts_by_model, explorer_path = render_all(
        report, repo, verified_catalog=verified_full
    )
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    svg_count = sum(len(v) for v in charts_by_model.values())
    print(f"Generated {svg_count} SVG charts and {explorer_path}")


if __name__ == "__main__":
    main()
