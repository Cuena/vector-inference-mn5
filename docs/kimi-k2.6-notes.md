# Kimi-K2.6 on MN5

**Performance status:** EAGLE3 is measured faster at C1 and C16 than the
no-draft control. Further tuning is unfinished; this is a screening winner. Target both single-user latency and throughput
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

Trial: 4 nodes / 16 GPUs, 120000 context, TP16/EP with expert filtering, compressed-tensors INT4 experts, Marlin, lazy loading, thinking=false. Text only; separate EAGLE3 draft disabled for this initial baseline.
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

Initial submission rejected by `QOSMaxSubmitJobPerUserLimit`; staged inputs retained, no allocation consumed. Run sequentially after GPT-OSS.

## Accepted submission

After GPT-OSS completed, the initial sequential controller submitted **48870833** in `acc_debug`, 16 GPUs / four nodes, 60-minute cap. It then exited; no further automatic trials are scheduled. The user interruption prevented the controller stop command from completing before submission. Remote run: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110-verify-kimi-033/`. Pending; no promotion or performance claim.

## Result and promotion — job 48870833

Slurm allocation **COMPLETED**, exit `0:0`, **26m27s** on sixteen H100 GPUs
across four nodes: **7.053 GPU-hours**. The extern step ended eight seconds
later; including that cleanup gives a conservative 7.089 GPU-hours.
All 339 measured requests plus 16 warmups passed and met their fixed output
budgets. All 13 original official JSON files were checked against the summary,
including request counts, token arithmetic and latency/throughput values.
Actual formatted random inputs were 1033–1033 tokens, requested 1024.

| Case | Median output tok/s (min–max) | Median p50 TTFT ms | Median p50 TPOT ms |
| --- | ---: | ---: | ---: |
| c1 | 66.50 (66.50–66.52) | 146.15 | 14.77 |
| c4 | 213.88 (213.87–214.10) | 452.76 | 17.85 |
| c16 | 545.22 (544.97–545.34) | 925.17 | 27.56 |
| long-generation | 66.98 (66.95–67.00) | 147.81 | 14.86 |

Short arithmetic and exact-word instruction checks passed (whitespace trimmed).
Automatic tool selection called `get_weather(city="Barcelona")`, then used the
19 °C result in the next answer without another call. The C1 context capacity
request accepted **119744 input tokens** under the **120000** configured limit.
It returned an answer, but **failed the exact-output instruction**: it added
commentary before `capacity-ok`. The recorded `near-limit-context-capacity`
pass means capacity only; its separate `answer_matches=false` must not be
hidden or described as a long-context correctness pass. This trial does not
validate general instruction following, retrieval, long-context concurrency,
vision/video, or agent robustness. Benchmark requests used `thinking=false`;
other thinking settings remain unmeasured. No cross-model quality/speed ranking.

Runtime confirmed checkpoint revision `bc8e704bad1700655b79360609fc1d6f887ce768`,
vLLM 0.33.0, Torch 2.14.0+cu130, Transformers 5.20.2, Ray 2.55.1. Checkpoint
size in the loader was 554.30 GiB, with compressed INT4 experts. Observed
`MARLIN` WNA16 MoE, `FLASH_ATTN_MLA` attention, `FLASH_ATTN` MLA prefill and
`PYNCCL` all-reduce. EP filtering loaded 24/384 experts per rank. Reported model
memory was 36.67 GiB per GPU and loading took about 302 seconds. No separate
EAGLE draft was loaded; no speculation speedup is claimed.

The worker steps marked `CANCELLED`/signal 9 and Ray SIGTERM traces occur during
forced teardown after all cases completed. The allocation and benchmark runner
both succeeded; these are preserved cleanup outcomes, not measured request
failures. Graceful distributed shutdown is not established by this runner.

Evidence: `benchmarks/catalog-validation/2026-11-10/kimi/`, including
`verification.json`, original official per-run JSON, `results/validation.json`,
resolved config, provenance, frozen source hashes and full server logs. Slurm
accounting is saved in the campaign directory.

Decision: **promote as a verified text-serving configuration** with the above
quality limitations. Pin image 0.33.0, TP16/EP/filter, Marlin, lazy loading,
120000 context, memory fraction 0.8, prefix caching, 16 sequences, 4096 batched
tokens and stream interval 8. Preserve Kimi reasoning/auto-tool parsers and
conservative optional all-reduce switches. Remove the legacy compilation config
and the EAGLE bind/env/speculation settings. Normal serving retains the existing
**two-hour** debug allocation convention; the measured trial had a **one-hour**
cap. Existing verified DeepSeek and GPT-OSS mappings remain unchanged.

Local validation: **49 tests passed**, covering verified catalog/display/serving/benchmark resolution and benchmark handling. The prior three verified model mappings match their pre-promotion snapshot.

## Performance correction and next comparison

The user clarified that performance, at C1 and around C16, is the objective.
Disabling EAGLE established a control, not a faster configuration. Its benefit
at either concurrency is unmeasured. Prepare matched EAGLE3 on/off screening on
both fixed-token and handwritten task prompts, with identical serving settings.
Control 17-minute cap plus EAGLE 18-minute cap use at most 9.333 GPU-hours,
keeping total conservative campaign use below 19.5. Reuse the existing draft
checkpoint and validated read-only pandas bundle. No new inference result or
performance-optimal promotion is claimed. Stage both trials; submit sequentially
without an automatic controller.

## Matched performance control submitted — job 48872792

Submitted the prepared C1/C16 performance suite with speculation disabled,
17-minute Slurm hard cap, 900-second runner limit, 16 H100 GPUs. This is a new
control because the earlier serving benchmark did not include representative
text for matched EAGLE acceptance. Suite SHA256 `49667a35781b37b009b09d08af21761059fbd40f2bad8f600db62322db5e25e8`;
96 measured requests (two repeats), both fixed-token and handwritten task cases,
plus 16 excluded warmups. Same v0.33 image/TP16/Marlin/context/cache/thinking
settings as the prepared EAGLE3 candidate. Draft and benchmark-dependency binds
match; only the candidate will load the draft. Two dry-run scripts passed
`bash -n`; config comparison confirms only the speculative inference argument
differs. Evidence: `benchmarks/model-performance/2026-11-10/`.

Remote results: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T131207Z-b28b523bb873/results`. Results pending; no EAGLE candidate
submitted and no waiter/controller running. User reports when this job ends.
Keep the verified baseline unchanged pending measured C1 and C16 outcomes.

## Performance control result — job 48872792

Slurm **COMPLETED**, exit `0:0`, **14m58s** on 16 GPUs: **3.991 GPU-hours**;
extern cleanup ended at 15m01s, giving a conservative **4.004 GPU-hours**.
All **96 measured requests plus 16 warmups** succeeded. All nine original
official JSON outputs were checked against the normalized summary, token
arithmetic, requested counts and fixed random output budgets.

| Case | Median output tok/s (min–max) | Median p50 TTFT ms | Median p50 TPOT ms |
| --- | ---: | ---: | ---: |
| fixed-c1 | 66.61 (66.60–66.61) | 147.40 | 14.75 |
| fixed-c16 | 552.41 (550.53–554.30) | 1163.26 | 26.68 |
| tasks-c1 | 66.76 (66.19–67.33) | 103.14 | 14.72 |
| tasks-c16 | 416.93 (390.77–443.09) | 536.05 | 27.00 |

Task output lengths were 199–512 tokens at C1 and 97–512 at C16. They use
natural EOS and a 512-token cap; compare actual lengths and generated outputs
against the EAGLE candidate before claiming an improvement. Fixed cases use
exactly 512 output tokens. The two-repeat spread, especially task C16, is
material; this is screening evidence, not a tail-latency certification.

Evidence: `benchmarks/model-performance/2026-11-10/kimi-control/`, including
`verification.json`, original per-run JSON/generated text, config, provenance,
commands and logs. Runtime suite fingerprint matches the prepared pair.
No catalog change: this remains the EAGLE-off control.

## EAGLE3 performance candidate submitted — job 48873277

Submitted on 16 GPUs / four nodes in `acc_debug`, **18-minute hard cap**,
900-second runner limit. Same target checkpoint, vLLM 0.33 image, Marlin/TP16,
120000 context, batching, cache, request reasoning controls, seeds and suite
SHA256 `49667a35781b37b009b09d08af21761059fbd40f2bad8f600db62322db5e25e8` as control 48872792. Only the speculative
inference argument adds the existing EAGLE3 MLA draft with three speculative
tokens; both allocations use identical binds and benchmark dependencies.
Draft config hash: `b03a03c3b5948f3dc992f91845bc1ceb89e4cb41113564ca2a203ba86ec1bcaf`.

Remote results: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T132959Z-b3262adf37c3/results`.
Evidence: `benchmarks/model-performance/2026-11-10/kimi-eagle3.submission.json`.
Results pending. No speedup, regression or promotion is claimed. No automatic
waiter/controller. After the control's actual time, conservative total campaign
use is **12.147 GPU-hours**; even a full 18-minute candidate adds only 4.8,
keeping the upper bound at **16.947**, below 19.5. Preserve any candidate failure.

## EAGLE3 result and performance promotion — job 48873277

Slurm **COMPLETED**, exit `0:0`, **14m38s** on sixteen GPUs, **3.902 GPU-hours**;
extern ended at 14m41s, conservative **3.916 GPU-hours**. All 96 measured
requests plus 16 warmups passed. All nine official result JSON files passed
independent count/token-arithmetic/metric checks. Both runs used the same
checkpoint config/tokenizer hashes, checkpoint revision, installed software,
dataset hash and suite fingerprint. Per-repeat input token arrays match in all
eight measured invocations. Inference arguments differ only by speculation;
binds and benchmark dependencies match. Detailed comparison:
`benchmarks/model-performance/2026-11-10/kimi-comparison.json`.

| Case | Output tok/s off → EAGLE3 | Change | p50 TPOT ms off → on | p50 TTFT ms off → on |
| --- | ---: | ---: | ---: | ---: |
| fixed-c1 | 66.61 → 110.14 | +65.3% | 14.75 → 8.98 | 147.40 → 151.94 |
| fixed-c16 | 552.41 → 721.64 | +30.6% | 26.68 → 18.72 | 1163.26 → 1190.35 |
| tasks-c1 | 66.76 → 132.33 | +98.2% | 14.72 → 7.92 | 103.14 → 108.32 |
| tasks-c16 | 416.93 → 748.86 | +79.6% | 27.00 → 16.57 | 536.05 → 517.21 |

**Strict fixed-token result:** C1 throughput +65.4%, C16 +30.6%; TPOT falls
39.1%/29.8%. Median end-to-end latency falls 38.3%/27.5%. Fixed-case TTFT is
slightly worse (+3.1%/+2.3%). These demonstrate improved decode and aggregate
throughput at both target concurrencies, not a first-token latency win.

**Natural task prompts:** throughput +98.2% at C1 and +79.6% at C16; TPOT falls
46.2%/38.6%. Input arrays match, but outputs differ: C1 totals 3155/3217 versus
2965/2935, and C16 5000/5770 versus 5142/5678. Only 1/48 task responses was
identical across profiles. Do not describe this as output-equivalent execution
or attribute all end-to-end gains to decode. Fixed-length random responses also
differ in text despite identical token budgets. Four paired task-response
excerpts were inspected (context arithmetic, checklist, two grouped throughput
calculations); this is a limited spot check, not a broad quality evaluation.

Draft acceptance on fixed C1/C16 was 40.2%/41.5%, mean sequence length
2.21/2.25. Task C1/C16 acceptance was 56.3%/53.6%, mean length 2.69/2.61.
This supports measuring real text alongside random tokens. Two repeats and a
small prompt set establish a directional screen, not production p99/SLOs.

Runtime loaded EAGLE auxiliary layers (2,30,58), target plus draft memory
37.24 GiB/GPU, 10.92 GiB KV budget. Startup estimates 164080 KV tokens / 1.37
simultaneous 120000-token requests; **this is an estimate, not a fresh full-120K
request test with EAGLE**. Existing no-draft full-context/tool checks do not
become EAGLE correctness evidence. No full-context concurrency, output identity,
new tool robustness or thinking-on claim. The server warns that 4096 batched
tokens may constrain speculative scheduling; a larger budget is a future
candidate, not a measured improvement.

Decision: **use EAGLE3 as the normal Kimi performance profile** for the measured
C1/C16 target. Add the read-only existing draft bind and three-token EAGLE
speculative config, version label EAGLE3. Preserve the target checkpoint, 120K
configured context, TP16/EP/filter, Marlin, cache/batching/memory/parser settings.
Exclude the pandas/client dependency bind and PYTHONPATH from normal serving.
The no-draft control remains reproducible in the performance override file.
This wins the measured decode/throughput comparison, without claiming a globally
optimal configuration. Keep all earlier quality/capacity limitations above.

Evidence: `benchmarks/model-performance/2026-11-10/kimi-eagle3/`, including
original detailed metrics/generated texts, config, commands, provenance and
logs; comparison script and JSON in the parent directory. Worker cancellation
and SIGTERM messages occurred during the same forced post-suite teardown.
Conservative cumulative use is now **16.0625 GPU-hours**, leaving **3.4375**
under the 19.5 cap for remaining GPT-OSS/Llama tuning. No automatic waiter or
submission controller was started.

Promotion verification: **49 local tests passed**, including parity between
catalog display, serving and benchmark resolution. The parity test previously
assumed every extra bind was a Python patch; it now also checks unchanged
absolute read-only checkpoint binds, while retaining the patch-path/file checks.
Ruff passed for the touched test. Other four profile mappings match the saved
pre-promotion snapshot. No benchmark-only dependency mount is promoted.

## Experimental vision profile (2026-12-23)

Added `Kimi-K2.6-Vision` to
`vec_inf/config/marenostrum5/experimental-models.yaml`. It mirrors the verified
vLLM 0.33.0 `Kimi-K2.6` profile exactly—same checkpoint, image, TP16/EP,
Marlin, 120000 context, 0.8 memory fraction, lazy loading, prefix caching and
EAGLE3 draft—except `model_type: VLM` and the removed `--language-model-only`
so the vision encoder is active.

The older experimental `Kimi-K2.6-Video` entry uses the vLLM 0.26 image, eager
loading, no EAGLE3 and the `kimi_multi.yaml` compilation config; it validates
image/video handling only on that older stack, not on the verified v0.33.0
serving configuration.

- **No GPU validation:** no Slurm job was submitted; the verified `Kimi-K2.6`
  entry is unchanged and remains text-only in `models.yaml`.
- **VRAM caveat:** the vision tower and video/image chunks compete with the
  120000-token KV cache, 0.8 memory fraction and EAGLE3 draft. Re-profile on
  MN5; if capacity is tight, lower `--max-model-len` or drop the speculative
  draft before comparing vision serving.
- **Media flags:** Kimi uses `vision_chunk` internally, so do not add
  modality-specific `--limit-mm-per-prompt` settings. Video-URL serving may
  additionally need `VLLM_VIDEO_FETCH_TIMEOUT: "120"` (as in
  `Kimi-K2.6-Video`). Multimodal preprocessing on the v0.33.0 image is
  unverified.
- **Decision:** keep this opt-in profile experimental until a Slurm validation
  checks image/video requests, startup KV capacity and text behavior.
