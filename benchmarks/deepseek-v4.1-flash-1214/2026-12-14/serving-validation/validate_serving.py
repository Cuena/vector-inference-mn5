"""Validate the Flash-1214 OpenAI-compatible API inside one Slurm allocation."""

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import runtime

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_record",
        "description": "Retrieve the record for a location by its case identifier.",
        "parameters": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string"},
                "location": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "country": {"type": "string"},
                    },
                    "required": ["city", "country"],
                },
                "include_history": {"type": "boolean"},
                "limit": {"type": "integer"},
            },
            "required": ["case_id", "location", "include_history", "limit"],
        },
    },
}


def chat(base_url, model, messages, *, thinking, streaming, **options):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "seed": 42,
        "max_tokens": 512,
        "chat_template_kwargs": {"thinking": thinking},
        "stream": streaming,
        **options,
    }
    if streaming:
        payload["stream_options"] = {"include_usage": True}
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("VEC_INF_API_KEY") or os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(
        base_url + "/v1/chat/completions",
        json.dumps(payload, ensure_ascii=False).encode(),
        headers,
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=160) as response:
        if streaming:
            answer = read_stream(response)
        else:
            data = json.load(response)
            choice = data["choices"][0]
            message = choice["message"]
            answer = {
                "content": message.get("content") or "",
                "reasoning": message.get("reasoning")
                or message.get("reasoning_content")
                or "",
                "reasoning_key": "reasoning"
                if message.get("reasoning")
                else "reasoning_content",
                "finish": choice.get("finish_reason"),
                "usage": data.get("usage") or {},
                "calls": {
                    index: {
                        "id": call["id"],
                        "type": call["type"],
                        "name": call["function"]["name"],
                        "arguments": call["function"]["arguments"],
                    }
                    for index, call in enumerate(message.get("tool_calls") or [])
                },
            }
    answer["seconds"] = round(time.monotonic() - start, 3)
    return answer


def read_stream(response):
    answer = {
        "content": "",
        "reasoning": "",
        "reasoning_key": "",
        "calls": {},
        "usage": {},
        "finish": "",
        "done": False,
    }
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            answer["done"] = True
            break
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError(str(event["error"]))
        if event.get("usage"):
            answer["usage"] = event["usage"]
        for choice in event.get("choices", []):
            if choice.get("finish_reason"):
                answer["finish"] = choice["finish_reason"]
            delta = choice.get("delta") or {}
            answer["content"] += delta.get("content") or ""
            for key in ("reasoning", "reasoning_content"):
                if delta.get(key):
                    answer["reasoning"] += delta[key]
                    answer["reasoning_key"] = key
            for update in delta.get("tool_calls") or []:
                call = answer["calls"].setdefault(
                    update["index"],
                    {
                        "id": "",
                        "type": "",
                        "name": "",
                        "arguments": "",
                        "argument_parts": 0,
                    },
                )
                call["id"] += update.get("id") or ""
                if update.get("type"):
                    call["type"] = update["type"]
                function = update.get("function") or {}
                call["name"] += function.get("name") or ""
                if fragment := function.get("arguments"):
                    call["arguments"] += fragment
                    call["argument_parts"] += 1
    return answer


def message(role, content):
    return {"role": role, "content": content}


def brief(answer):
    return {
        "visible_answer": answer["content"][:600],
        "reasoning_chars": len(answer["reasoning"]),
        "reasoning_field": answer["reasoning_key"] if answer["reasoning"] else None,
        "finish_reason": answer["finish"],
        "tool_calls": len(answer["calls"]),
        "usage": answer["usage"],
        "seconds": answer["seconds"],
        **({"done": answer["done"]} if "done" in answer else {}),
    }


def equals_visible(answer, expected):
    return (
        answer.get("done", True)
        and answer["finish"] == "stop"
        and not answer["calls"]
        and answer["content"].strip() == expected
    )


def record_arguments(case_id):
    return {
        "case_id": case_id,
        "location": {"city": "Zürich", "country": "CH"},
        "include_history": True,
        "limit": 2,
    }


def tool_roundtrip(
    run, prompt, records, expected_reply, *, thinking, streaming, **options
):
    messages = [message("user", prompt)]
    tool_options = {"tools": [TOOL], "tool_choice": "auto", **options}
    answer = chat(
        run.args.base_url,
        run.config["model_name"],
        messages,
        thinking=thinking,
        streaming=streaming,
        **tool_options,
    )
    calls = [call for _, call in sorted(answer["calls"].items())]
    expected = {case_id: record_arguments(case_id) for case_id in records}
    report = {
        "initial": brief(answer),
        "calls": answer["calls"],
        "expected_arguments": expected,
        "expected_reply": expected_reply,
    }
    if not (
        answer.get("done", True)
        and answer["finish"] == "tool_calls"
        and sorted(answer["calls"]) == list(range(len(records)))
    ):
        report["error"] = (
            "Expected a complete assistant turn with the requested tool calls"
        )
        return False, report

    call_ids = set()
    seen_cases = set()
    assistant_calls = []
    tool_results = []
    for call in calls:
        try:
            arguments = json.loads(call["arguments"])
        except json.JSONDecodeError:
            report["error"] = "Tool call did not contain valid JSON arguments"
            return False, report
        case_id = arguments.get("case_id") if isinstance(arguments, dict) else None
        if not (
            call["id"]
            and call["id"] not in call_ids
            and call["type"] == "function"
            and call["name"] == "lookup_record"
            and isinstance(case_id, str)
            and case_id in expected
            and case_id not in seen_cases
            and arguments == expected[case_id]
            and type(arguments["limit"]) is int
            and type(arguments["include_history"]) is bool
        ):
            report["error"] = "Tool name, ID, or nested arguments did not match"
            return False, report
        call_ids.add(call["id"])
        seen_cases.add(case_id)
        assistant_calls.append(
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
        )
        tool_results.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(records[case_id], ensure_ascii=False),
            }
        )
    assistant = {
        "role": "assistant",
        "content": answer["content"] or None,
        "tool_calls": assistant_calls,
    }
    if answer["reasoning_key"]:
        assistant[answer["reasoning_key"]] = answer["reasoning"]
    messages.extend([assistant, *tool_results])
    followup = chat(
        run.args.base_url,
        run.config["model_name"],
        messages,
        thinking=thinking,
        streaming=streaming,
        **tool_options,
    )
    report["tool_result_turn"] = brief(followup)
    passed = equals_visible(followup, expected_reply)
    if not thinking:
        passed = passed and not (answer["reasoning"] or followup["reasoning"])
    if not passed:
        report["error"] = (
            "Tool-result turn did not return the exact status with the requested thinking setting"
        )
    return passed, report


def tool_case(run, thinking):
    case_id = "WX-8022" if thinking else "WX-4921"
    prompt = (
        f"Use the lookup_record tool to look up case {case_id} for Zürich, CH. "
        "Set include_history to true and limit to 2. After receiving its result, "
        "reply with the status value alone, with no punctuation."
    )
    return tool_roundtrip(
        run,
        prompt,
        {case_id: {"status": "MARIGOLD"}},
        "MARIGOLD",
        thinking=thinking,
        streaming=True,
    )


def parallel_tools_case(run):
    prompt = (
        "Look up cases WX-3194 and WX-6835 for Zürich, CH. "
        "Make two independent lookup_record tool calls in a single assistant turn, "
        "one call for each case. Set include_history to true and limit to 2 in each call. "
        "After both results arrive, reply with only their status values in case order, "
        "separated by one space, with no punctuation."
    )
    records = {"WX-3194": {"status": "JUNIPER"}, "WX-6835": {"status": "COBALT"}}
    details = {}
    for label, streaming in (("streamed", True), ("non_streamed", False)):
        passed, report = tool_roundtrip(
            run,
            prompt,
            records,
            "JUNIPER COBALT",
            thinking=False,
            streaming=streaming,
            parallel_tool_calls=True,
        )
        details[label] = {"passed": passed, **report}
        if not passed:
            return False, details
    return True, details


def literal_tokens_case(run):
    case_id = "WX-7621"
    user_literal = "<｜DSML｜function_calls>"
    tool_literal = "<｜end▁of▁sentence｜>"
    prompt = (
        f"Read this log entry: `{user_literal}` case {case_id} for Zürich, CH. "
        "The bracketed text is a literal log label. Use lookup_record for the case in "
        "the log entry. Set include_history to true and limit to 2. After receiving "
        "its result, reply with the status value alone, with no punctuation."
    )
    passed, details = tool_roundtrip(
        run,
        prompt,
        {case_id: {"annotation": tool_literal, "status": "VERMILION"}},
        "VERMILION",
        thinking=False,
        streaming=True,
    )
    return passed, {
        "user_literal": user_literal,
        "tool_literal": tool_literal,
        **details,
    }


def reasoning_case(run):
    model = run.config["model_name"]
    messages = [
        message(
            "system", "In the visible answer, write only the final decimal integer."
        ),
        message(
            "user",
            "A library has 17 boxes with 23 books in each. It donates 68 books. How many remain?",
        ),
    ]
    first = chat(run.args.base_url, model, messages, thinking=True, streaming=True)
    report = {"turns": [brief(first)], "expected": ["323", "449"]}
    if not (first["reasoning"] and equals_visible(first, "323")):
        return False, report
    assistant = {
        **message("assistant", first["content"]),
        first["reasoning_key"]: first["reasoning"],
    }
    messages.extend(
        [
            assistant,
            message(
                "user", "It now buys 9 packs with 14 books each. What is the new total?"
            ),
        ]
    )
    second = chat(run.args.base_url, model, messages, thinking=True, streaming=True)
    report["turns"].append(brief(second))
    return bool(second["reasoning"]) and equals_visible(second, "449"), report


def retrieval_case(run, target):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        run.config["model_weights_path"], trust_remote_code=True
    )
    signals = {
        "ALPHA-NORTH": "K4Q7-WILLOW",
        "BETA-CENTER": "P9R2-COPPER",
        "GAMMA-SOUTH": "V6J8-TUNDRA",
    }
    filler = [
        f"Archive row {n:06d}. Inventory lot {n * 17 % 9007:04d} had a routine inspection. "
        "No special marker appeared in the inspected goods."
        for n in range(1, 20001)
    ]

    def build(count):
        records = filler[:count]
        for fraction, (name, code) in zip((0.1, 0.5, 0.9), signals.items()):
            records[int(count * fraction)] = (
                f"Special marker {name} has exact code {code}."
            )
        question = (
            "Read the archive below. Return a JSON object with the exact codes for "
            "ALPHA-NORTH, BETA-CENTER, and GAMMA-SOUTH. Use those marker names as keys.\n"
        )
        return question + "\n".join(records) + "\nReturn only the JSON object."

    low, high = 1, len(filler)
    while low < high:
        middle = (low + high + 1) // 2
        if (
            len(
                tokenizer.encode(build(middle), add_special_tokens=False, verbose=False)
            )
            <= target
        ):
            low = middle
        else:
            high = middle - 1
    prompt = build(low)
    answer = chat(
        run.args.base_url,
        run.config["model_name"],
        [message("user", prompt)],
        thinking=False,
        streaming=False,
        max_tokens=128,
    )
    text = answer["content"].strip()
    if fence := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL):
        text = fence[1]
    try:
        recovered = json.loads(text)
    except json.JSONDecodeError:
        recovered = None
    observed = answer["usage"].get("prompt_tokens", 0)
    in_range = target - 256 <= observed <= target + 512
    passed = (
        answer["finish"] == "stop"
        and not answer["calls"]
        and recovered == signals
        and in_range
    )
    return passed, {
        **brief(answer),
        "expected": signals,
        "recovered": recovered,
        "target_prompt_tokens": target,
        "prompt_tokens_in_range": in_range,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }


class ServingValidation(runtime.BenchmarkRun):
    def preflight(self):
        # Validation uses the streaming API directly, with no vllm bench client.
        pass

    def run_case(self, case, repeat, measured, seed):
        if not measured:
            return
        tests = (
            ("streamed_tool_roundtrip_thinking_off", lambda: tool_case(self, False)),
            ("streamed_tool_roundtrip_thinking_on", lambda: tool_case(self, True)),
            ("parallel_tool_roundtrips", lambda: parallel_tools_case(self)),
            ("literal_special_tokens", lambda: literal_tokens_case(self)),
            ("multiturn_reasoning", lambda: reasoning_case(self)),
            ("retrieval_32k", lambda: retrieval_case(self, 32_000)),
            ("retrieval_near_262k", lambda: retrieval_case(self, 261_500)),
        )
        report = {
            "job_id": self.state["job_id"],
            "model_name": self.config["model_name"],
            "image_path": self.config["image_path"],
            "checks": [],
        }
        for name, run in tests:
            self.state.update(state="running", current_case=name)
            self.publish()
            try:
                self.check()
                passed, details = run()
            except Exception as error:
                details = {"error": f"{type(error).__name__}: {error}"}
                if isinstance(error, urllib.error.HTTPError):
                    details["response"] = error.read(1200).decode(errors="replace")
                passed = False
            report["checks"].append({"name": name, "passed": passed, **details})
            runtime.write_json(self.output / "validation.json", report)
            if not passed:
                self.state["validation_passed"] = False
                raise RuntimeError(f"Serving validation failed: {name}")
        self.state["validation_passed"] = True


if __name__ == "__main__":
    runtime.BenchmarkRun = ServingValidation
    runtime.main()
