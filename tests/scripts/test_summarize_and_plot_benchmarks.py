"""Tests for scripts/summarize_benchmarks.py and scripts/plot_benchmarks.py."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest


SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import plot_benchmarks  # noqa: E402
import summarize_benchmarks  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_mock_result(
    job_id: str,
    model: str,
    *,
    vllm_version: str = "0.35.0",
    max_num_seqs: int = 16,
    thinking: bool = False,
    c1_tok_s: float = 100.0,
    c16_tok_s: float = 800.0,
    c1_tpot: float = 9.5,
    c16_tpot: float = 18.0,
) -> dict:
    """Create a minimal modern benchmark result payload for testing."""
    return {
        "configuration": {
            "model_name": model,
            "num_nodes": 1,
            "gpus_per_node": 4,
            "image_path": f"/gpfs/scratch/bsc70/singularity/vllm_openai_{vllm_version}-cu132-ray.sif",
            "env": {"NCCL_IB_HCA": "^mlx5_2", "NCCL_ALGO": "allreduce:Tree"},
            "vllm_args": {
                "--tensor-parallel-size": 4,
                "--max-model-len": 65536,
                "--max-num-batched-tokens": 4096,
                "--max-num-seqs": max_num_seqs,
                "--enable-prefix-caching": True,
                "--moe-backend": "marlin",
            },
        },
        "provenance": {"versions": {"vllm": vllm_version}},
        "summary": {
            "job_id": job_id,
            "model_name": model,
            "state": "completed",
            "started_at": "2026-12-20T10:00:00Z",
            "updated_at": "2026-12-20T10:10:00Z",
            "suite_sha256": f"suite-{int(thinking)}",
            "suite": {
                "name": "mock-suite",
                "args": {
                    "--dataset-name": "random",
                    "--random-input-len": 1024,
                    "--random-output-len": 512,
                    "--temperature": 0,
                    "--extra-body": json.dumps(
                        {"chat_template_kwargs": {"thinking": thinking}}
                    ),
                },
                "cases": [
                    {"name": "c1", "args": {"--max-concurrency": 1}},
                    {"name": "c16", "args": {"--max-concurrency": 16}},
                ],
            },
            "cases": [
                {
                    "case": "c1",
                    "measured": True,
                    "valid": True,
                    "metrics": {
                        "completed": 4,
                        "failed": 0,
                        "input_lens": [1024],
                        "output_lens": [512],
                    },
                },
                {
                    "case": "c16",
                    "measured": True,
                    "valid": True,
                    "metrics": {
                        "completed": 16,
                        "failed": 0,
                        "input_lens": [1024],
                        "output_lens": [512],
                    },
                },
            ],
            "results": [
                {
                    "case": "c1",
                    "runs": 2,
                    "completed": 8,
                    "output_throughput": {
                        "median": c1_tok_s,
                        "min": c1_tok_s * 0.95,
                        "max": c1_tok_s * 1.05,
                    },
                    "median_ttft_ms": {"median": 80.0, "min": 75.0, "max": 85.0},
                    "median_tpot_ms": {
                        "median": c1_tpot,
                        "min": c1_tpot,
                        "max": c1_tpot,
                    },
                    "median_e2el_ms": {"median": 5000.0, "min": 4900.0, "max": 5100.0},
                },
                {
                    "case": "c16",
                    "runs": 2,
                    "completed": 32,
                    "output_throughput": {
                        "median": c16_tok_s,
                        "min": c16_tok_s * 0.96,
                        "max": c16_tok_s * 1.04,
                    },
                    "median_ttft_ms": {"median": 220.0, "min": 210.0, "max": 230.0},
                    "median_tpot_ms": {
                        "median": c16_tpot,
                        "min": c16_tpot,
                        "max": c16_tpot,
                    },
                    "median_e2el_ms": {"median": 9500.0, "min": 9200.0, "max": 9800.0},
                },
            ],
        },
    }


def test_real_repo_artifacts_are_fresh_and_valid_xml() -> None:
    """Repo benchmark ledger, SVGs, and explorer match generator output."""
    report, artifacts = summarize_benchmarks.generate_artifacts(
        REPO_ROOT, include_plots=True
    )
    assert len(report["jobs"]) >= 65
    assert (
        summarize_benchmarks.check_freshness(REPO_ROOT, artifacts, include_plots=True)
        == []
    )

    svg_files = {p: content for p, content in artifacts.items() if p.suffix == ".svg"}
    assert len(svg_files) >= 12
    svg_names = {p.name for p in svg_files}
    assert "deepseek-v4.1-flash-1017-ablations.svg" in svg_names
    assert "glm-5.3-ablations.svg" in svg_names
    for path, content in svg_files.items():
        root = ET.fromstring(content)
        assert root.tag.endswith("svg"), f"Invalid SVG root in {path.name}"

    # Verify key verified profiles matched at least one benchmark job.
    verified_hits = {
        j["model"] for j in report["jobs"] if j.get("matches_verified_config")
    }
    assert {
        "DeepSeek-V4.1-Flash-1214",
        "DeepSeek-V4.1-Flash-1017",
        "Inkling-2-Mini",
        "GLM-5.3",
    } <= verified_hits


def test_matched_cohorts_never_mix_reasoning_modes(tmp_path: Path) -> None:
    """Different thinking/reasoning settings stay in separate matched cohorts."""
    bench_dir = tmp_path / "benchmarks" / "test-model"
    bench_dir.mkdir(parents=True)
    (bench_dir / "a.results.json").write_text(
        json.dumps(
            _make_mock_result("1001", "Test-Model", max_num_seqs=16, thinking=False)
        )
    )
    (bench_dir / "b.results.json").write_text(
        json.dumps(
            _make_mock_result("1002", "Test-Model", max_num_seqs=64, thinking=False)
        )
    )
    (bench_dir / "c.results.json").write_text(
        json.dumps(
            _make_mock_result("1003", "Test-Model", max_num_seqs=64, thinking=True)
        )
    )

    report = summarize_benchmarks.build(tmp_path)
    cohorts = plot_benchmarks._collect_cohorts(report)["Test-Model"]
    assert len(cohorts) == 2
    sizes = sorted(len(c["series_all"]) for c in cohorts)
    assert sizes == [1, 2]

    # Deterministic SVG generation
    svg1 = plot_benchmarks.render_cohort_svg(cohorts[0])
    svg2 = plot_benchmarks.render_cohort_svg(cohorts[0])
    assert svg1 == svg2
    ET.fromstring(svg1)


def test_freshness_check_detects_stale_and_extra_svgs(tmp_path: Path) -> None:
    """check_freshness flags modified SVGs and leftover unreferenced SVGs."""
    bench_dir = tmp_path / "benchmarks" / "demo"
    bench_dir.mkdir(parents=True)
    (bench_dir / "run1.results.json").write_text(
        json.dumps(_make_mock_result("2001", "Demo-Model", max_num_seqs=16))
    )
    (bench_dir / "run2.results.json").write_text(
        json.dumps(_make_mock_result("2002", "Demo-Model", max_num_seqs=64))
    )

    _, artifacts = summarize_benchmarks.generate_artifacts(tmp_path, include_plots=True)
    summarize_benchmarks.write_artifacts(tmp_path, artifacts, include_plots=True)
    assert (
        summarize_benchmarks.check_freshness(tmp_path, artifacts, include_plots=True)
        == []
    )

    # Mutate one SVG and add an extra stale SVG
    svg_path = next(p for p in artifacts if p.suffix == ".svg")
    svg_path.write_text(svg_path.read_text() + "<!-- stale -->")
    extra_svg = tmp_path / "docs/assets/benchmarks/obsolete.svg"
    extra_svg.write_text("<svg/>")

    issues = summarize_benchmarks.check_freshness(
        tmp_path, artifacts, include_plots=True
    )
    assert any(i.startswith("stale:") and svg_path.name in i for i in issues)
    assert "extra: docs/assets/benchmarks/obsolete.svg" in issues

    # write_artifacts cleans up the obsolete SVG and restores freshness
    summarize_benchmarks.write_artifacts(tmp_path, artifacts, include_plots=True)
    assert not extra_svg.exists()
    assert (
        summarize_benchmarks.check_freshness(tmp_path, artifacts, include_plots=True)
        == []
    )


def test_cli_check_flag_exits_nonzero_when_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running summarize_benchmarks.main --check exits 1 on stale output."""
    bench_dir = tmp_path / "benchmarks" / "demo"
    bench_dir.mkdir(parents=True)
    (bench_dir / "run1.results.json").write_text(
        json.dumps(_make_mock_result("3001", "Demo-Model"))
    )

    monkeypatch.setattr(
        sys, "argv", ["summarize_benchmarks.py", "--repo", str(tmp_path), "--check"]
    )
    with pytest.raises(SystemExit) as excinfo:
        summarize_benchmarks.main()
    assert excinfo.value.code == 1


def test_serving_standard_suite_and_tail_latency_indexing() -> None:
    """Validate serving-standard.yaml and verify p95 tail-latency indexing."""
    from vec_inf.benchmark.spec import load_suite  # noqa: PLC0415

    suite = load_suite(REPO_ROOT / "examples/benchmarks/serving-standard.yaml")
    case_names = {c.name for c in suite.cases}
    assert {
        "chat-1k-1k-c1",
        "prefill-8k-1k-c32",
        "decode-1k-8k-c8",
        "prefix-16k-c16",
    } <= case_names

    report = summarize_benchmarks.build(REPO_ROOT)
    p95_hits = [
        m
        for m in report["measurements"]
        if (m.get("ttft_p95_ms") or {}).get("median") is not None
    ]
    assert len(p95_hits) >= 200
