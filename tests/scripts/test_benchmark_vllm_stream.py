"""Check token accounting and failed-stream detection for performance comparisons."""

import json
import subprocess
import sys

import pytest

from scripts import benchmark_vllm_stream as bench
from scripts.benchmark_vllm_stream import acceptance_delta, consume_stream


def sse(event):
    """Encode one OpenAI streaming event."""
    return b"data: " + json.dumps(event).encode() + b"\n"


def test_reasoning_and_multi_token_events_use_server_usage():
    """A draft block is one stream event but can contain several output tokens."""
    events = [
        sse({"choices": [{"delta": {"role": "assistant"}}]}),
        sse({"choices": [{"delta": {"reasoning": "thinking block"}}]}),
        sse({"choices": [{"delta": {"content": "323"}}]}),
        sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        sse(
            {
                "usage": {
                    "completion_tokens": 6,
                    "prompt_tokens": 20,
                    "completion_tokens_details": {"reasoning_tokens": 5},
                }
            }
        ),
        b"data: [DONE]\n",
    ]
    ticks = iter([10.2, 10.7, 10.8])
    result = consume_stream(events, start=10.0, clock=lambda: next(ticks))
    assert result["completion_tokens"] == 6
    assert result["reasoning_tokens"] == 5
    assert result["ttft_ms"] == pytest.approx(200)
    assert result["elapsed_s"] == pytest.approx(0.8)
    assert result["decode_tokens_s_estimate"] == pytest.approx(10)


@pytest.mark.parametrize("truncation", [1, 2])
def test_truncated_stream_is_not_reported_as_a_fast_success(truncation):
    """Lost final usage or missing DONE invalidates the measurement."""
    events = [
        sse(
            {
                "choices": [
                    {"delta": {"reasoning_content": "text"}, "finish_reason": "length"}
                ]
            }
        ),
        sse({"usage": {"completion_tokens": 2}}),
        b"data: [DONE]\n",
    ]
    with pytest.raises(RuntimeError, match="Incomplete stream"):
        consume_stream(events[:-truncation], 0, clock=lambda: 1)


def test_acceptance_uses_counter_deltas():
    """Previous server traffic must not bias the current benchmark's ratio."""
    before = {
        "vllm:spec_decode_num_drafts_total": 100,
        "vllm:spec_decode_num_draft_tokens_total": 500,
        "vllm:spec_decode_num_accepted_tokens_total": 400,
    }
    after = {
        "vllm:spec_decode_num_drafts_total": 110,
        "vllm:spec_decode_num_draft_tokens_total": 550,
        "vllm:spec_decode_num_accepted_tokens_total": 410,
    }
    result = acceptance_delta(before, after)
    assert result["acceptance_fraction"] == pytest.approx(0.2)
    assert result["accepted_per_round"] == pytest.approx(1)
    with pytest.raises(RuntimeError, match="counters reset"):
        acceptance_delta(after, before)
    assert acceptance_delta(None, after) is None
    assert acceptance_delta({}, {}) is None


def test_benchmark_excludes_warmup_and_credentials(monkeypatch, capsys):
    """Only measured requests enter totals, and the API credential stays private."""
    calls = []

    def fake_request(config, max_tokens=None):
        calls.append(max_tokens or config["max_tokens"])
        return {
            "completion_tokens": 512,
            "reasoning_tokens": 512,
            "prompt_tokens": 52,
            "elapsed_s": 3,
            "ttft_ms": 100,
            "decode_tokens_s_estimate": 180,
            "finish_reason": "length",
        }

    monkeypatch.setattr(bench, "request", fake_request)
    monkeypatch.setattr(bench, "metrics", lambda _: None)
    bench.benchmark(
        {
            "model": "test",
            "base_url": "http://example.invalid",
            "api_key": "private-test-key",
            "max_tokens": 512,
            "concurrency": [1, 4],
            "repeats": 2,
        }
    )
    output = capsys.readouterr().out
    report = json.loads(output)
    assert "private-test-key" not in output
    assert "api_key" not in report["config"]
    assert calls.count(128) == 1
    assert [case["requests"] for case in report["cases"]] == [2, 8]
    assert [case["completion_tokens"] for case in report["cases"]] == [1024, 4096]


def test_failed_worker_does_not_leave_a_report(monkeypatch, tmp_path):
    """An unreachable server must not produce an empty result that looks usable."""
    output = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--base-url",
            "http://example.invalid",
            "--model",
            "test",
            "--output",
            str(output),
        ],
    )

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "test worker")

    monkeypatch.setattr(bench.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        bench.main()
    assert not output.exists()
