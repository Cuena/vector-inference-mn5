"""Zero-GPU A/B: DeepSeek V4.1 DSML tool-call streaming parser, vLLM 0.34 vs 0.35.

Drives DeepSeekV41ParserToolAdapter.extract_tool_calls_streaming over synthetic
DSML tool-call streams with token-level (faithful) and 1-char (adversarial)
chunking. Checks:
  1. accumulated streamed name/arguments == non-streaming extract_tool_calls
  2. final arguments is valid JSON matching the expected dict
  3. streaming contract: accumulated args are always a prefix of the final args
Emits a JSON report on stdout. Run inside each SIF on the MN5 login node.
"""

from __future__ import annotations

import json
import sys

MODEL = "/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/DeepSeek-V4.1-Flash-1017"

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

from vllm.parser.engine.registered_adapters import (  # noqa: E402
    DeepSeekV41ParserToolAdapter,
)
from vllm.entrypoints.openai.chat_completion.protocol import (  # noqa: E402
    ChatCompletionRequest,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "units": {"type": "string"},
                    "days": {"type": "integer"},
                    "verbose": {"type": "boolean"},
                    "location": {"type": "object"},
                },
            },
        },
    }
]

P = '<｜DSML｜ parameter'
PC = '</｜DSML｜ parameter>'
INV = '<｜DSML｜ invoke name="get_weather">'
INVE = '</｜DSML｜ invoke>'
OPEN = '<｜DSML｜ calls>'
CLOSE = '</｜DSML｜ calls>'


def param(name, value, string):
    s = f' string="true"' if string else ""
    return f'{P} name="{name}"{s}>{value}{PC}'


UNITS_JSON = json.dumps("celsius")  # '"celsius"'
LOCATION_JSON = json.dumps({"lat": 41.3851, "lon": 2.1734})


CASES = {
    "string_only": {
        "text": f'Let me check.{OPEN}{INV}{param("city", "Barcelona", True)}{INVE}{CLOSE}',
        "expect": {"city": "Barcelona"},
    },
    "nonstring_scalars": {
        "text": (
            f'{OPEN}{INV}{param("city", "Madrid", True)}'
            f'{param("days", "7", False)}'
            f'{param("verbose", "true", False)}'
            + param("units", UNITS_JSON, False) + f'{INVE}{CLOSE}'
        ),
        "expect": {"city": "Madrid", "days": 7, "verbose": True, "units": "celsius"},
    },
    "nested_object": {
        "text": (
            f'{OPEN}{INV}{param("city", "Lisbon", True)}'
            + param("location", LOCATION_JSON, False) + f'{INVE}{CLOSE}'
        ),
        "expect": {"city": "Lisbon", "location": {"lat": 41.3851, "lon": 2.1734}},
    },
    "unicode_and_quotes": {
        "text": (
            f'{OPEN}{INV}' + param("city", 'Zürich "old town" &amp; 大教堂', True)
            + f'{INVE}{CLOSE}'
        ),
        "expect": {"city": 'Zürich "old town" &amp; 大教堂'},
    },
    "two_invokes": {
        "text": (
            f'{OPEN}{INV}{param("city", "Barcelona", True)}{INVE}'
            f'{INV}{param("city", "Tokyo", True)}{param("days", "3", False)}{INVE}{CLOSE}'
        ),
        "expect": [
            {"city": "Barcelona"},
            {"city": "Tokyo", "days": 3},
        ],
    },
}


def make_request():
    return ChatCompletionRequest(
        model="ds",
        messages=[{"role": "user", "content": "weather?"}],
        tools=TOOLS,
        stream=True,
    )


def accumulate(dm, calls, trace):
    if dm is None or not dm.tool_calls:
        return
    for tc in dm.tool_calls:
        e = calls.setdefault(tc.index, {"name": "", "args": ""})
        name = tc.function.name if tc.function else None
        args = tc.function.arguments if tc.function else None
        if name:
            e["name"] += name
        if args:
            e["args"] += args
        trace.append(
            {"index": tc.index, "name": name, "arguments": args}
        )


def run_streaming(text, chunk_mode):
    request = make_request()
    parser = DeepSeekV41ParserToolAdapter(tok, tools=request.tools)
    if chunk_mode == "token":
        ids = tok.encode(text, add_special_tokens=False)
        pieces = [tok.decode([i]) for i in ids]
        chunk_ids = [[i] for i in ids]
    else:  # char: adversarial split inside tags/JSON
        pieces = list(text)
        chunk_ids = [tok.encode(c, add_special_tokens=False) for c in pieces]

    calls: dict[int, dict] = {}
    trace: list[dict] = []
    prev_text, prev_ids = "", []
    violations = []
    for piece, ids_ in zip(pieces, chunk_ids):
        cur_text = prev_text + piece
        cur_ids = prev_ids + ids_
        dm = parser.extract_tool_calls_streaming(
            prev_text, cur_text, piece, prev_ids, cur_ids, ids_, request
        )
        accumulate(dm, calls, trace)
        prev_text, prev_ids = cur_text, cur_ids
    accumulate(parser.finish_streaming(), calls, trace)

    # Streaming contract: each accumulated args must be a prefix of the final
    final_args = {i: e["args"] for i, e in calls.items()}
    acc = {i: "" for i in calls}
    for t in trace:
        if t["index"] in acc and t["arguments"]:
            acc[t["index"]] += t["arguments"]
            for i, fa in final_args.items():
                if t["index"] == i and not fa.startswith(acc[i]):
                    violations.append(
                        {"index": i, "accumulated": acc[i], "final": fa}
                    )
    return calls, trace, violations


def run_nonstreaming(text):
    request = make_request()
    parser = DeepSeekV41ParserToolAdapter(tok, tools=request.tools)
    info = parser.extract_tool_calls(text, request)
    out = []
    if info.tools_called:
        for tc in info.tool_calls:
            out.append(
                {"name": tc.function.name, "arguments": tc.function.arguments}
            )
    return out


def main():
    report = {"version": None, "cases": {}}
    import vllm

    report["version"] = vllm.__version__
    failures = 0
    for name, case in CASES.items():
        expected = case["expect"]
        ns = run_nonstreaming(case["text"])
        case_report = {"nonstreaming": ns, "modes": {}}
        for mode in ("token", "char"):
            calls, trace, violations = run_streaming(case["text"], mode)
            streamed = [
                {"name": calls[i]["name"], "arguments": calls[i]["args"]}
                for i in sorted(calls)
            ]
            checks = {
                "streamed_equals_nonstreaming": streamed == ns,
                "prefix_contract_holds": not violations,
                "valid_json": True,
            }
            # validate JSON and match expectation
            try:
                for entry in streamed:
                    parsed = json.loads(entry["arguments"])
                    entry["_parsed"] = parsed
                got = [e["_parsed"] for e in streamed] or None
                if isinstance(expected, list):
                    checks["matches_expectation"] = got == expected
                else:
                    checks["matches_expectation"] = (
                        got is not None and len(got) == 1 and got[0] == expected
                    )
            except (json.JSONDecodeError, ValueError) as exc:
                checks["valid_json"] = False
                checks["json_error"] = str(exc)
            case_report["modes"][mode] = {
                "streamed": streamed,
                "n_deltas": len(trace),
                "checks": checks,
                "prefix_violations": violations,
            }
            if not all(checks.values()):
                failures += 1
        report["cases"][name] = case_report
    report["failures"] = failures
    json.dump(report, sys.stdout, ensure_ascii=False, indent=1)
    print()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
