"""Smoke-test the OpenAI streaming API inside the serving allocation."""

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
                    "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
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
                "reasoning": message.get("reasoning") or message.get("reasoning_content") or "",
                "reasoning_key": "reasoning" if message.get("reasoning") else "reasoning_content",
                "finish": choice.get("finish_reason"),
                "usage": data.get("usage") or {},
            }
    answer["seconds"] = round(time.monotonic() - start, 3)
    return answer


def read_stream(response):
    answer = {
        "content": "", "reasoning": "", "reasoning_key": "",
        "calls": {}, "usage": {}, "finish": "", "done": False,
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
                    update["index"], {"id": "", "name": "", "arguments": "", "argument_parts": 0}
                )
                call["id"] += update.get("id") or ""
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
        "finish_reason": answer["finish"],
        "usage": answer["usage"],
        "seconds": answer["seconds"],
        **({"done": answer["done"]} if "done" in answer else {}),
    }


def equals_visible(answer, expected):
    return answer["finish"] == "stop" and answer["content"].strip() == expected


def tool_case(run, thinking):
    case_id = "WX-8022" if thinking else "WX-4921"
    expected = {
        "case_id": case_id, "location": {"city": "Zürich", "country": "CH"},
        "include_history": True, "limit": 2,
    }
    messages = [message(
        "user", f"Use the lookup_record tool to look up case {case_id} for Zürich, CH. "
        "Set include_history to true and limit to 2. After receiving its result, "
        "reply with the status value alone, with no punctuation.",
    )]
    answer = chat(
        run.args.base_url, run.config["model_name"], messages, thinking=thinking,
        streaming=True, tools=[TOOL], tool_choice="auto",
    )
    calls = answer["calls"]
    report = {"initial": brief(answer), "calls": calls, "expected_arguments": expected}
    if not (answer["done"] and answer["finish"] == "tool_calls" and list(calls) == [0]):
        return False, report
    call = calls[0]
    try:
        arguments = json.loads(call["arguments"])
    except json.JSONDecodeError:
        return False, report
    if not (call["id"] and call["name"] == "lookup_record" and arguments == expected):
        return False, report
    assistant = {
        "role": "assistant", "content": answer["content"] or None,
        "tool_calls": [{
            "id": call["id"], "type": "function",
            "function": {"name": call["name"], "arguments": call["arguments"]},
        }],
    }
    if answer["reasoning_key"]:
        assistant[answer["reasoning_key"]] = answer["reasoning"]
    messages.extend([
        assistant, {"role": "tool", "tool_call_id": call["id"], "content": '{"status":"MARIGOLD"}'},
    ])
    followup = chat(
        run.args.base_url, run.config["model_name"], messages, thinking=thinking,
        streaming=True, tools=[TOOL], tool_choice="auto",
    )
    report["tool_result_turn"] = brief(followup)
    return followup["done"] and equals_visible(followup, "MARIGOLD"), report


def reasoning_case(run):
    model = run.config["model_name"]
    messages = [
        message("system", "In the visible answer, write only the final decimal integer."),
        message("user", "A library has 17 boxes with 23 books in each. It donates 68 books. How many remain?"),
    ]
    first = chat(run.args.base_url, model, messages, thinking=True, streaming=True)
    assistant = message("assistant", first["content"])
    if first["reasoning_key"]:
        assistant[first["reasoning_key"]] = first["reasoning"]
    messages.extend([
        assistant, message("user", "It now buys 9 packs with 14 books each. What is the new total?"),
    ])
    second = chat(run.args.base_url, model, messages, thinking=True, streaming=True)
    passed = all(
        answer["done"] and answer["reasoning"] and equals_visible(answer, expected)
        for answer, expected in ((first, "323"), (second, "449"))
    )
    return bool(passed), {"turns": [brief(first), brief(second)], "expected": ["323", "449"]}


def retrieval_case(run, target):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(run.config["model_weights_path"], trust_remote_code=True)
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
            records[int(count * fraction)] = f"Special marker {name} has exact code {code}."
        question = (
            "Read the archive below. Return a JSON object with the exact codes for "
            "ALPHA-NORTH, BETA-CENTER, and GAMMA-SOUTH. Use those marker names as keys.\n"
        )
        return question + "\n".join(records) + "\nReturn only the JSON object."

    low, high = 1, len(filler)
    while low < high:
        middle = (low + high + 1) // 2
        if len(tokenizer.encode(build(middle), add_special_tokens=False, verbose=False)) <= target:
            low = middle
        else:
            high = middle - 1
    prompt = build(low)
    answer = chat(
        run.args.base_url, run.config["model_name"], [message("user", prompt)],
        thinking=False, streaming=False, max_tokens=128,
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
    passed = answer["finish"] == "stop" and recovered == signals and in_range
    return passed, {
        **brief(answer), "expected": signals, "recovered": recovered,
        "target_prompt_tokens": target, "prompt_tokens_in_range": in_range,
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
            ("multiturn_reasoning", lambda: reasoning_case(self)),
            ("retrieval_32k", lambda: retrieval_case(self, 32_000)),
            ("retrieval_near_262k", lambda: retrieval_case(self, 261_500)),
        )
        report = {"job_id": self.state["job_id"], "image_path": self.config["image_path"], "checks": []}
        for name, run in tests:
            self.check()
            self.state.update(state="running", current_case=name)
            self.publish()
            try:
                passed, details = run()
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                details = {"error": str(error)}
                if isinstance(error, urllib.error.HTTPError):
                    details["response"] = error.read(1200).decode(errors="replace")
                passed = False
            report["checks"].append({"name": name, "passed": passed, **details})
            runtime.write_json(self.output / "validation.json", report)
        self.state["validation_passed"] = all(check["passed"] for check in report["checks"])


if __name__ == "__main__":
    runtime.BenchmarkRun = ServingValidation
    runtime.main()
