# gpt-oss-120b-0109 on MN5

**Performance status:** TP4 beat TP2 for C1 latency and C16 throughput in a
matched screening comparison. Further tuning is unfinished. Target both single-user latency and throughput
at roughly 16 concurrent requests. Earlier promotion validates serving, not
optimal performance. Follow-up protocol: `benchmarks/model-performance/2026-11-10/`.

## Validation campaign — 2026-11-10

User requested promotion into the verified serving catalog using the newest
available Singularity image, and authorized `acc_debug` runs with initial caps
of 30 minutes for Llama, 45 for GPT-OSS, and 60 for Kimi (19.5 GPU-hours maximum
for all three initial allocations). Retries must be recorded and bounded.

Image: `/gpfs/scratch/bsc70/singularity/vllm_openai_0.33.0-cu130-ray.sif`,
existing 2026-11-02 build, SHA256
`a91798e43e96935e8f982d297cf62fa7a7d939565b9e76a23b5c87a346a2b94a`.
No source patches, CUDA compatibility shim or benchmark dependency overlays.

Trial: 1 node / 4 GPUs, 65536 context, TP4, native MXFP4 weights and FP8 E4M3 KV, reasoning effort low, openai_gptoss reasoning parser and openai tool parser.
All profiles explicitly use prefix caching, 16 sequence slots, 4096 batched
tokens, and stream interval 8. Legacy compilation config is removed; runtime
must report the effective compilation and kernel choices.

Evidence directory: `benchmarks/catalog-validation/2026-11-10/`.
Overrides and suites are separate from the catalog. Three repeats of C1/C4/C16
at requested 1024 input / 512 output, 16/32/64 requests, plus C1 with 2048 output.
16-request warmup is excluded. Model reasoning settings differ, so these are
per-model baselines, not a controlled cross-model speed comparison. Actual
formatted token counts must be reported.

Experiment-only `runtime.py` subclasses a frozen copy of the existing official
benchmark runner. After warmup it saves arithmetic/instruction responses,
automatic tool selection and tool-result roundtrip, and a near-context-limit
C1 capacity request in `validation.json`. Failures are preserved while the
performance suite continues. A capacity pass does not establish retrieval
quality, long-context concurrency, multimodal support or general task quality.
The finite whole-run and Slurm limits still apply.

Status: preparing submission; no promotion yet. Add job IDs and final results
below before changing `models.yaml`.

Sources: [vLLM 0.33 tool parsers](https://docs.vllm.ai/en/v0.33.0/features/tool_calling/),
local checkpoint config/template inspected over SSH. The directory name alone
does not certify checkpoint identity; runtime provenance records config hashes
and available revision metadata.

## Submission status

Initial submission rejected by `QOSMaxSubmitJobPerUserLimit`; staged inputs retained, no allocation consumed. Wait for Llama to finish before submission.

## Accepted submission

After Llama completed, submitted **48870020** in `acc_debug`, 4 GPUs, 45-minute cap. Remote run: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110-verify-gpt-oss-033/`. Results pending.

## Result and promotion — job 48870020

Slurm **COMPLETED**, exit `0:0`, **13m10s**, four H100 GPUs: **0.878 GPU-hours**.
All 339 measured requests plus 16 warmups passed. All 13 original official
result files were independently checked against the runner summary, including
token-count arithmetic and latency/throughput values. Actual formatted inputs
were 1091–1091 tokens, requested 1024; output counts were exactly 512
or 2048 as specified. Prefix caching remained enabled throughout.

| Case | Median output tok/s (min–max) | Median p50 TTFT ms | Median p50 TPOT ms |
| --- | ---: | ---: | ---: |
| c1 | 239.90 (226.84–240.20) | 97.56 | 3.98 |
| c4 | 828.47 (788.39–829.10) | 154.71 | 4.52 |
| c16 | 1999.89 (1637.48–2131.76) | 338.50 | 6.89 |
| long-generation | 244.51 (242.40–244.57) | 99.31 | 4.04 |

Arithmetic and exact instruction checks passed. Automatic tool selection
called `get_weather(city="Barcelona")`, then used the tool result in the
answer (19 °C) without another call. Near-limit C1 request used **65280 prompt
tokens**, returned `capacity-ok`, and stayed within the 65536 context limit.
These are serving smoke checks; they do not certify general reasoning, tool
robustness, retrieval quality or simultaneous full-context requests.
Reasoning was explicitly **low** in the benchmark requests. The server retains
its checkpoint's default effort for requests without an explicit effort;
no medium/high effort performance or quality claim is made.

Runtime: checkpoint revisions `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`,
vLLM 0.33.0, Torch 2.14.0+cu130, Transformers 5.20.2, native MXFP4 weights,
FP8 E4M3 KV, TP4, no source patch or dependency bundle. Complete hashes and GPU
inventory are in `results/provenance.json`.

The server logged an `EngineDeadError` during forced teardown **after** the
last completed case and SIGTERM; preserve the log, but do not misclassify it
as a measured request failure. Graceful shutdown behavior is not validated
by this runner's immediate child-process termination policy.

Evidence: `benchmarks/catalog-validation/2026-11-10/gpt-oss/`, including
`verification.json`, original per-run JSON, `results/validation.json`, resolved
serving config, provenance and full server logs. Slurm accounting is retained
in the campaign directory. Synthetic fixed-budget throughput includes reasoning
tokens; it is not final-answer-only token throughput.

Decision: **promote** this exact inference configuration to `models.yaml`.
Normal launch explicitly pins image 0.33.0, TP4, 65536 context, memory fraction
0.8, FP8 E4M3 KV, prefix caching, 16 sequences, 4096 batched tokens, stream
interval 8, `openai_gptoss` reasoning and `openai` auto-tool parsers. Keep the
normal tiktoken cache path and home bind; remove the historical compilation
config. Main catalog's two existing DeepSeek mappings remain unchanged.

The normal serving allocation uses the catalog's standard **02:00:00** debug
limit; the experiment retained its explicit 45-minute override. This is an
allocation policy change, not a longer measured run or a changed inference
configuration. The initial catalog-resolution test exposed the distinction:
its default 90-minute benchmark suite cannot fit a 45-minute serving default.
Normal serving now matches the existing two-hour catalog convention.

Local validation: **49 tests passed**, covering catalog/display/serving/benchmark resolution and benchmark handling. Existing DeepSeek mappings match the pre-promotion snapshot. No new allocation was submitted during promotion review.

## Performance comparison prepared — TP4 versus TP2

Target C1 latency and C16 throughput. Reuse the matched fixed-token and
handwritten task protocol from Kimi (96 measured requests/two repeats, excluded
16-request warmup), with GPT-OSS low reasoning effort in both profiles. Preserve
checkpoint, image, MXFP4 backend auto-selection, FP8 E4M3 KV, 65536 context,
cache, parsers, batching, dependencies and seeds. Change only allocated GPUs
and tensor parallel size (4 to 2). This tests whether less tensor-parallel
communication helps C1 and whether C16 capacity/throughput regresses; neither
outcome is assumed. Runtime must report effective kernels and any OOM.

Both trials have a 15-minute hard cap: maximum 1.0 GPU-hour for TP4 and 0.5
for TP2, within the 3.4375 hours remaining after Kimi. A changed GPU allocation
is intrinsic to the experiment; report performance together with GPU use.
No TP1 trial is assumed to fit a 64GB H100. Suite/control/candidate files under
`benchmarks/model-performance/2026-11-10/`. No change to normal GPT-OSS profile
until matched results justify it. Submit sequentially without a controller.

## Matched TP4 control submitted — job 48873923

Four GPUs, one node, `acc_debug`, **15-minute cap**, 660-second runner limit.
C1/C16 fixed-token and handwritten-task suite SHA256
`7971ff8d9a2fcff71d2403f5a7f95db1259abab0da8ea30c39dba85afc97804f`; low reasoning effort, 96 measured requests/two repeats,
16 excluded warmups. TP2 candidate is staged and not submitted. Dry-run checks
confirm matching image/checkpoint/context/cache/dependencies/body/seed settings,
with only allocated GPUs and tensor parallel size changing. Both scripts pass
`bash -n`. Candidate metadata inherits the serving variant label; effective GPU
count and `--tensor-parallel-size` identify each trial.

Remote results: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T135508Z-6d54f87b5ff9/results`.
Evidence: `benchmarks/model-performance/2026-11-10/gpt-oss-control.submission.json`
and `gpt-oss-pair-verification.json`. Results pending, normal GPT-OSS config
unchanged, no automatic waiter/controller. User will report when complete.
Kimi EAGLE promotion sync completed; conservative prior campaign use is
16.0625 GPU-hours. The whole GPT pair adds at most 1.5, preserving budget for
Llama scheduler tuning.

## TP4 performance control result — job 48873923

Slurm **COMPLETED**, exit `0:0`, **8m38s** on four H100 GPUs, **0.576 GPU-hours**.
All 96 measured requests and 16 warmups passed. All nine original official JSON
outputs were independently checked against the runner summary, request counts,
token arithmetic and fixed-token output budgets.

| Case | Median output tok/s (min–max) | Median p50 TTFT ms | Median p50 TPOT ms |
| --- | ---: | ---: | ---: |
| fixed-c1 | 237.13 (233.40–240.87) | 94.89 | 3.97 |
| fixed-c16 | 2065.12 (1930.27–2199.97) | 485.81 | 6.82 |
| tasks-c1 | 228.17 (210.43–245.90) | 71.44 | 3.97 |
| tasks-c16 | 1690.52 (1515.57–1865.46) | 911.50 | 7.40 |

Evidence: `benchmarks/model-performance/2026-11-10/gpt-oss-control/`, including
`verification.json`, original detailed metrics/generated texts, commands,
configuration, provenance and server logs. The task cases stop naturally under
a 512-token cap; actual response lengths must be compared with TP2. These are
two-repeat screening measurements, not a p99/SLO study. Earlier catalog suite
request counts differ, so use this matched control for the candidate decision.
Normal serving remains TP4 pending the candidate result.

Cumulative conservative use after this control is **16.6381 GPU-hours**;
a full 15-minute TP2 allocation adds at most 0.5, leaving over 2.36 for remaining
tuning under the 19.5 cap. No automatic waiter or controller.

## TP2 candidate submitted — job 48875958

Two H100 GPUs / one node in `acc_debug`, **15-minute hard cap**. Same suite
SHA256 `7971ff8d9a2fcff71d2403f5a7f95db1259abab0da8ea30c39dba85afc97804f` as completed TP4 control 48873923, with low effort,
C1/C16 fixed and task traffic, two repeats/96 measured requests plus warmup.
Only allocated GPUs and tensor parallel size differ; effective kernel selection
and actual token counts will be checked from runtime evidence. No claim of
improvement or catalog change yet.

Remote results: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T150323Z-baa9d5af47be/results`.
Evidence: `benchmarks/model-performance/2026-11-10/gpt-oss-tp2.submission.json`.
Results pending; no automatic waiter/controller. User will report completion.

## TP2 result and tuning decision — job 48875958

Slurm **COMPLETED**, exit `0:0`, **8m08s** on two H100 GPUs, **0.271 GPU-hours**.
All 96 measured requests plus 16 warmups passed. All nine original official
JSON outputs passed independent request-count/token-arithmetic/metric checks.
Software versions, checkpoint config/tokenizer hashes and revision, dataset
hash, suite fingerprint, request controls and per-repeat input arrays match
TP4 control 48873923. Only allocated GPUs and tensor parallelism changed in
serving settings; associated CPU reservation scales with GPUs.

| Case | Output tok/s TP4 → TP2 | Change | p50 TPOT ms TP4 → TP2 | p50 TTFT ms TP4 → TP2 |
| --- | ---: | ---: | ---: | ---: |
| fixed-c1 | 237.13 → 201.19 | -15.2% | 3.97 → 4.68 | 94.89 → 101.73 |
| fixed-c16 | 2065.12 → 1429.25 | -30.8% | 6.82 → 10.16 | 485.81 → 524.60 |
| tasks-c1 | 228.17 → 202.33 | -11.3% | 3.97 → 4.67 | 71.44 → 78.98 |
| tasks-c16 | 1690.52 → 1143.18 | -32.4% | 7.40 → 11.36 | 911.50 → 1217.70 |

**Decision: retain TP4 as the normal speed profile.** At identical fixed
512-token budgets, TP2 throughput falls 15.2% at C1 and 30.8% at C16; TPOT
increases 17.8%/48.9%, and median end-to-end latency increases 17.3%/44.0%.
Task throughput also falls 11.3%/32.4%, with slower TTFT, TPOT and end-to-end
latency. Task output totals differ slightly: TP4 4045/4096 versus TP2 3962/4092
at C1, and 7535/8139 versus 7519/8109 at C16. No output-equivalence claim.
Two repeats are a screen, not a production tail-latency study.

TP2 uses half the GPUs and improves fixed-case throughput **per GPU** by
69.7% at C1 and 38.4% at C16. That is a resource-efficiency option, not a speed
win for the requested single-user/C16 targets. Preserve the override rather
than promoting it as the fast default. This does not establish TP4 as the
global optimum across kernels, replicas, batching and other workloads.

TP2 runtime selected `TRITON` MXFP4 MoE and `FLASH_ATTN`, like TP4. Model load
reported 31.44 GiB/GPU, 17.64 GiB KV budget and estimated 1822900 KV tokens /
27.82 full 65536-token sequences. This is a startup estimate, not a fresh
full-context request test. No memory/serving failure occurred. Low reasoning
effort was retained in both benchmarks; other efforts remain unmeasured.

Evidence: `benchmarks/model-performance/2026-11-10/gpt-oss-tp2/`, original
per-run JSON/generated text, config, commands, provenance and logs;
`gpt-oss-comparison.json` and reproducible comparison script in the parent.
No main YAML change. Conservative campaign use is now **16.9092 GPU-hours**,
leaving **2.5908** under 19.5 for remaining tuning. No controller/waiter.

## Standard serving-regime benchmark (job 50709736, 2026-12-28)

Ran the four-regime `examples/benchmarks/serving-standard.yaml` suite
(`serving-standard-v1`, suite SHA256
`de2fd812475b3b801737f371a6bab0c7ef0afc6e075d04f656c1554ab578e933`, 2 repeats,
`temperature: 0.6`, default reasoning, `--ignore-eos: true`, 452 measured
requests) on verified `gpt-oss-120b-0109` (1 node / 4× H100 64 GB, `as01r1b25`,
`vllm_openai_0.33.0-cu130-ray.sif`, TP4, FP8 KV, `--max-num-seqs 16`, prefix
cache on). Slurm state: **COMPLETED (`0:0`)** in `00:19:49` (`1.32` GPU-hours).
Evidence: [gpt-oss-120b.results.json](../benchmarks/gpt-oss-120b/2026-12-28-serving-standard/gpt-oss-120b.results.json) ·
[accounting.txt](../benchmarks/gpt-oss-120b/2026-12-28-serving-standard/accounting.txt).

| Case | Output tok/s | p50 / p99 TTFT ms | p50 / p99 TPOT ms |
| --- | ---: | ---: | ---: |
| `chat-1k-1k-c1` | 240.9 | 95.6 / 327.3 | 4.03 / 4.04 |
| `chat-1k-1k-c8` | 1,323.7 | 204.0 / 377.9 | 5.79 / 5.83 |
| `chat-1k-1k-c32` | **2,030.4** | 7,979.3 / 9,516.0 | 7.23 / 7.47 |
| `prefill-8k-1k-c1` | 235.2 | 170.7 / 176.5 | 3.36 / 4.09 |
| `prefill-8k-1k-c8` | 1,160.3 | 769.0 / 958.9 | 6.05 / 6.39 |
| `prefill-8k-1k-c32` | 1,711.9 | 6,058.2 / 11,464.0 | 8.26 / 9.12 |
| `decode-1k-8k-c1` | 243.8 | 100.0 / 101.9 | 4.09 / 4.09 |
| `decode-1k-8k-c8` | **1,314.9** | 221.4 / 224.8 | 6.05 / 6.06 |
| `prefix-16k-c1` | 216.6 | 334.6 / 357.1 | 4.11 / 4.11 |
| `prefix-16k-c8` | 993.5 | 388.1 / 1,813.0 | 6.16 / 7.92 |
| `prefix-16k-c16` | **1,453.7** | 915.9 / 2,325.5 | 8.40 / 10.43 |

### Takeaways
- On 4× H100 64 GB, `gpt-oss-120b-0109` sustains **508 tok/s/GPU** at C32
  (`2,030.4 tok/s`) with very flat TPOT (`4.03 → 7.23 ms`, `138 tok/s/user`).
- **Queueing bottleneck at C32:** Because `models.yaml` caps `--max-num-seqs`
  at `16`, requests above C16 wait in queue, lifting p50 TTFT from `204 ms` (C8)
  to `7.98 s` (C32). Raising `--max-num-seqs` (e.g. 64–128, plus testing vLLM
  0.36.0 FA4 native FP8-KV `#63139`) is an obvious follow-up if higher
  concurrency is needed.
- **Decision:** Keep verified `models.yaml` unchanged pending a dedicated
  `--max-num-seqs` / `v0.36.0` trial.
