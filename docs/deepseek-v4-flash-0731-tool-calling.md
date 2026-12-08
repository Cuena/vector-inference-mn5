# DeepSeek V4 Flash-0731 tool-call formatting failures

Status: historical 0.27.1 investigation; release review updated 2026-10-07.
These profiles are in the experimental catalog and require `--experimental`;
current verified serving profiles are listed in [configuration](configuration.md).

## Executive conclusion

`DeepSeek-V4-Flash-0731` intermittently emits malformed DSML tool-call markup.
vLLM's `deepseek_v4` parser can then misinterpret part of a DSML parameter tag
as the function name, or return malformed DSML as ordinary assistant content.
The client may attempt to execute the resulting unknown function name.

This is not currently attributable to an incorrect parser selection in the MN5
model profile. The configured tokenizer, reasoning parser, and tool parser are
the correct DeepSeek V4 implementations. The failure matches an open upstream
issue for DeepSeek-V4-Flash-0731 on vLLM 0.27.1 with DSpark enabled.

## vLLM 0.31 release update

The experimental `DeepSeek-V4-Flash-0731` catalog profile selects stock
vLLM 0.31.0, keeping the same `deepseek_v4` parsers and seven-token DSpark.
The `-v0271` profile remains pinned for the historical setup below.

See the [0.31 migration and benchmark notes](experiment-history.md#vllm-0310-migration-2026-10-07).
The [0.30 release](https://github.com/vllm-project/vllm/releases/tag/v0.30.0)
includes DSML recovery for missing outer wrappers
([#55954](https://github.com/vllm-project/vllm/pull/55954)), misspelled
wrappers ([#56141](https://github.com/vllm-project/vllm/pull/56141)), and
implicit parameter closes
([#54838](https://github.com/vllm-project/vllm/pull/54838)). These are upstream
parser fixes, not new model flags or local patches. The
[tagged V4 parser](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/parser/deepseek_v4.py)
contains those recovery paths.

This does **not** establish that every missing quote, composite function name,
or malformed parameter observed in August is fixed. The local traces below
have not been replayed against a live 0.31 server. Keep client-side tool-name
validation and repeat the streaming/multi-turn soak before declaring the
incident resolved. The issue-status table below is dated historical evidence,
not a current list of unmerged fixes.

## Tool-call pipeline

DeepSeek V4 does not generate OpenAI JSON tool calls directly. It generates
DSML text, which vLLM converts into the OpenAI `tool_calls` response shape.
The expected model output is:

```text
<｜DSML｜tool_calls>
<｜DSML｜invoke name="read">
<｜DSML｜parameter name="path" string="true">...</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls>
```

The relevant vLLM 0.27.1 MN5 profile is `DeepSeek-V4-Flash-0731-v0271` in
`vec_inf/config/marenostrum5/models.yaml`. Its protocol settings are:

```yaml
--tokenizer-mode: deepseek_v4
--reasoning-parser: deepseek_v4
--enable-auto-tool-choice: true
--tool-call-parser: deepseek_v4
```

These settings are correct for this checkpoint. Do not switch this profile to
a DeepSeek V3 parser as a workaround.

That historical profile runs vLLM 0.27.1 and enables DSpark:

```yaml
--speculative-config: '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
```

The server and OMP model entry both advertise a 131,072-token context window,
so the observed incident was not caused by a client/server context-window
mismatch.

## Confirmed local failure

The 2026-08-15 OMP conversation produced this parsed function name:

```text
read
<｜DSML｜parameter name="path" string="true
```

Only the `i` argument survived. The likely generated DSML was structurally
similar to:

```text
<｜DSML｜invoke name="read
<｜DSML｜parameter name="path" string="true">...
```

The closing `">` after `read` was absent. vLLM's parser terminates a tool name
at the next `">`, so it consumed the beginning of the `path` parameter tag as
part of the function name. OMP then attempted to execute the composite name and
reported that the tool was not found.

A later call failed in the same way with this parsed function name:

```text
bash>
<｜DSML｜parameter name="command" true
```

A third formatting failure appeared as ordinary assistant content:

```text
<｜DSML｜tool_calls such as bash>
```

That text is not the exact `<｜DSML｜tool_calls>` opening marker, so the strict
parser did not recognize it as a tool call.

The model later described the first failure as "broken JSON." That diagnosis
was inaccurate: the failure occurred in the DSML `<invoke name="...">`
envelope before DSML arguments were converted to JSON.

The final failed shell attempt was a separate failure mode. Its function name
was parsed correctly as `bash`, but its command payload contained invalid shell
and Python syntax.

## Sequence after corrective feedback

After OMP compacted the 2026-08-15 conversation, the model produced this tool
sequence:

1. malformed `read` function name;
2. valid `read` call;
3. valid `read` call;
4. two valid `bash` calls;
5. raw malformed DSML-like assistant text;
6. malformed `bash` function name;
7. valid `bash` envelope with a corrupted command payload.

The model therefore corrected the envelope temporarily, but the correction did
not persist. Natural-language feedback such as "use valid JSON" or "be
careful" does not constrain subsequent decoding and does not change the model's
weights.

A separate OMP conversation on 2026-08-14 showed the same family of failures.
Following compaction, generation quality deteriorated, an entire
`grep pattern=... path=...` expression was parsed as the function name, and raw
DSML appeared in assistant content.

## Compaction correlation

Both locally recorded incidents occurred after OMP conversation compaction:

- On 2026-08-15, active context reached approximately 111,695 tokens. The first
  response after compaction had 38,803 input tokens and contained the malformed
  `read` call.
- On 2026-08-14, compaction was followed by repeated malformed code and then
  malformed DSML/tool names.

This is a correlation, not a demonstrated root cause. Compaction changes the
conversation shape and may amplify the model's instability, but the available
evidence does not establish that OMP compaction itself corrupts DSML.

## Controlled verification

Twelve direct requests were sent to the running vLLM server using the same
model, DeepSeek V4 tool parser, reasoning mode, and approximately 68,325 prompt
tokens per request:

- 6 non-streaming requests: 6 valid `read` calls;
- 6 streaming requests: 6 valid `read` calls.

A separate short request initially omitted one required argument while still
producing a structurally valid tool call; a repeat produced both required
arguments.

These results establish that:

- the selected `deepseek_v4` parser works on normal requests;
- prompt length alone does not deterministically reproduce the corruption;
- the failure is intermittent and likely depends on conversation/history shape;
- streaming alone is not yet shown to cause the failure.

They do not clear DSpark. Disabling DSpark requires a separate server launch and
has not yet been tested against the same workload.

## Root-cause boundary

### Confirmed

1. The model generated near-valid but malformed DSML.
2. vLLM's strict DSML state machine mis-synchronized on a later `">` and
   returned a composite function name.
3. The client attempted to dispatch that unknown name instead of quarantining
   the malformed completion.
4. Corrective prose produced valid calls temporarily but did not prevent
   recurrence.
5. The MN5 parser and context-window selections are correct.

### Suspected but unconfirmed

1. OMP compaction or the post-compaction history shape may trigger or amplify
   the problem.
2. DSpark may contribute to protocol-token corruption. The exact upstream issue
   was reported with DSpark enabled, but its author also states that causality
   has not been established.
3. Long multi-turn agent histories may increase failure probability even after
   compaction reduces the current request's token count.

## Upstream issues to track

| Reference | Status on 2026-08-15 | Relevance |
| --- | --- | --- |
| [vLLM #51914](https://github.com/vllm-project/vllm/issues/51914) | Open | Exact model/server family: DeepSeek-V4-Flash-0731, vLLM 0.27.1, DSpark, intermittently malformed DSML wrappers. |
| [vLLM #48931](https://github.com/vllm-project/vllm/issues/48931) | Open | DeepSeek V4 omits the opening DSML wrapper under long-context agent workloads, causing raw DSML leakage. |
| [vLLM #48089](https://github.com/vllm-project/vllm/issues/48089) | Open | Unbalanced reasoning/tool tags and DSML leakage under concurrent DeepSeek V4 workloads. |
| [vLLM PR #49117](https://github.com/vllm-project/vllm/pull/49117) | Open, needs rebase | Proposed recovery for missing DSML start wrappers with declared-tool-name validation. It does not necessarily cover every missing-quote or malformed-parameter variant observed locally. |
| [DeepSeek V4 encoding documentation](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/resolve/main/encoding/README.md) | Model documentation | Explicitly states that the reference parser handles well-formed output only and does not recover malformed model output. |
| [vLLM 0.27.1 DeepSeek V4 parser](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/parser/deepseek_v4.py) | Historical deployed parser source | Defines the DSML terminals and state transitions used during the investigation. |

## Operational mitigation

Until the serving/client path is hardened:

1. After the first malformed DSML call, start a fresh OMP session rather than
   repeatedly correcting the same history.
2. Do not change `--tool-call-parser` or `--tokenizer-mode` away from
   `deepseek_v4`.
3. Treat raw `｜DSML｜` in assistant content and undeclared function names as
   protocol errors, not normal assistant responses.
4. Do not trust the model's natural-language explanation of its own formatting
   failure; inspect the parsed tool name and arguments in the transcript.

## Next diagnostic experiment

Run the same multi-turn tool-use soak against two otherwise identical profiles:

1. current profile with seven-token DSpark;
2. comparison profile without `--speculative-config`.

Keep these variables identical:

- prompts and conversation histories;
- tool schemas and tool order;
- reasoning effort, temperature, and `top_p`;
- streaming mode;
- request concurrency;
- maximum output tokens;
- compaction policy or preconstructed post-compaction prompt.

Record each failure category separately:

- malformed or missing `<｜DSML｜tool_calls>` wrapper;
- malformed `<｜DSML｜invoke name="...">` delimiter;
- undeclared/composite function name;
- raw DSML returned as content;
- missing required arguments;
- valid tool envelope with corrupted argument content;
- reasoning/tag leakage.

Do not conclude that DSpark is causal unless the same workload produces a
repeatable and materially different corruption rate with DSpark disabled.

## Required hardening

A durable fix should enforce the protocol at both boundaries:

### vLLM/parser boundary

- validate parsed function names against the tools declared in the request;
- require a complete invocation before committing a recovered call;
- validate required arguments before returning `finish_reason: tool_calls`;
- conservatively recover known missing/corrupted wrapper variants;
- return an explicit protocol error for unrecoverable DSML instead of silently
  exposing it as normal content.

### OMP/client boundary

- refuse to dispatch function names not present in the current tool registry;
- quarantine raw DSML and malformed tool-call responses;
- retry from the last clean conversation state without appending a fabricated
  tool result for the malformed call;
- distinguish envelope failures from valid calls containing invalid shell or
  code payloads.

## Evidence to save for future occurrences

For each recurrence, preserve:

- timestamp and OMP session JSONL path;
- vLLM version and `system_fingerprint`;
- model and checkpoint revision;
- complete launch arguments, especially speculative decoding;
- prompt, completion, and pre-compaction token counts;
- whether the request streamed;
- request concurrency and `max-num-seqs`;
- parsed function name and arguments;
- raw generated token IDs or raw completion text when available;
- whether the failure happened immediately after compaction;
- whether restarting from a fresh session removed the failure.
