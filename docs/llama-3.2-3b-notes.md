# Llama-3.2-3B-Instruct on MN5

**Performance status (user clarification):** measured serving baseline only;
performance tuning is unfinished. Target both single-user latency and throughput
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

Trial: 1 node / 1 GPU, 16384 context, TP1, BF16 weights, memory utilization 0.7; llama3_json tool parser.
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

Llama job **48869045** submitted; pending in `acc_debug`. Newly downloaded 3B checkpoint confirmed at the default path.

## Result — job 48869045

Slurm `COMPLETED`, exit `0:0`, **8m20s / 0.139 GPU-hours**. All 339 measured
requests plus 16 warmups succeeded and met the fixed output budgets. Three
repeats, actual formatted random inputs 1057–1060 tokens (requested 1024).

| Case | Median output tok/s | Median p50 TTFT ms | Median p50 TPOT ms |
| --- | ---: | ---: | ---: |
| c1 | 184.42 | 22.62 | 5.39 |
| c4 | 686.16 | 52.45 | 5.74 |
| c16 | 2207.07 | 130.26 | 6.99 |
| long-generation | 183.19 | 23.93 | 5.45 |

Arithmetic `17*23=391` and exact-word instruction passed. Near-limit request
used **16128 prompt tokens** and returned `capacity-ok` correctly with a 16384
configured limit. This is a C1 capacity check, not long-context concurrency or
retrieval evidence. Automatic tool selection produced the correct function
and city, but the followup called the same tool again after receiving its
result. The full automatic-tool roundtrip therefore **failed**. Do not claim
validated agent/tool behavior.

Evidence: `benchmarks/catalog-validation/2026-11-10/llama/`, including original
official per-run JSON, `results/summary.json`, `results/validation.json`,
`results/provenance.json`, configuration and frozen runner hashes.
Checkpoint revision `0cb88a4f764b7a12671c53f0838cd831a0843b95`, vLLM 0.33.0,
Torch 2.14.0+cu130, Transformers 5.20.2, H100 65247 MiB, driver 595.91.07.

Decision: performance and basic chat/context passed. Prepare a short bounded
followup removing auto-tool flags for a basic-chat verified profile; preserve
the failed tool-enabled result above. Do not promote the tool-enabled trial.

Startup evidence: FlashAttention, 6.04 GiB model memory, 37.29 GiB KV budget,
and estimated 349088 cached tokens. The logged 21.31x full-context concurrency
is a capacity estimate; only C1 was tested near 16K. Engine initialization took
22.92 seconds including 10.75 seconds compilation. See preserved server logs.

## Chat-only confirmation submitted — job 48872378

After Kimi completed, submitted the prepared basic-chat followup: one H100,
`acc_debug`, **15-minute hard cap**, runner limit 600 seconds. Same image,
checkpoint, TP1, memory fraction 0.7, 16384 context, prefix caching and scheduler
limits; remove the automatic-tool flags. One repeat of 4/8/16 requests at
C1/C4/C16 with 128 output tokens confirms this narrower profile, plus separate
16-request warmup and the same short answers / near-limit capacity checks.
This shorter workload is not a matched performance comparison with the first
three-repeat 512-output baseline. The failed tool roundtrip stays preserved.

Evidence: `benchmarks/catalog-validation/2026-11-10/llama-chat.*`; remote run
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110-verify-llama-chat-033/`.
Pending; no Llama promotion until this exact basic-chat profile passes. No
automatic waiter or further submission controller was started. User will notify
when the job has ended. Completed initial allocations total 8.070 GPU-hours,
or 8.106 conservatively including Kimi extern cleanup. The extra confirmation
can add at most 0.25 GPU-hours, keeping the campaign below the initial cap.

## Confirmation result and promotion — job 48872378

Slurm **COMPLETED**, exit `0:0`, **2m13s**, one H100: **0.037 GPU-hours**.
All **28 measured requests plus 16 warmups** passed and met their fixed
128-token output budgets. The four original official JSON files were checked
against the summary, including token arithmetic and latency/throughput values.
Actual formatted input lengths were 1058–1059 tokens (requested 1024).

| Case | Output tok/s (single repeat) | p50 TTFT ms | p50 TPOT ms |
| --- | ---: | ---: | ---: |
| c1 | 176.71 | 22.70 | 5.51 |
| c4 | 640.27 | 52.15 | 5.84 |
| c16 | 1899.69 | 155.07 | 7.18 |

Arithmetic and exact-word instruction checks passed. The capacity request
again used **16128 prompt tokens** under the 16384 limit and returned exactly
`capacity-ok`. This confirms C1 capacity, not simultaneous full-context use
or retrieval. Automatic-tool checks were intentionally absent because this
profile does not expose automatic tool calling. The earlier failed tool-enabled
roundtrip remains above and in the raw evidence; no tool-use claim is made.

Runtime confirmed the same checkpoint revision
`0cb88a4f764b7a12671c53f0838cd831a0843b95`, image/vLLM 0.33.0,
Torch 2.14.0+cu130 and Transformers 5.20.2. Evidence:
`benchmarks/catalog-validation/2026-11-10/llama-chat/`, including
`verification.json`, resolved config, original official JSON, provenance,
`results/validation.json` and full server logs.

Decision: **promote the exact basic-chat inference configuration** to the
verified catalog: one GPU, TP1, BF16 weights, 16384 context, memory fraction
0.7, prefix caching, 16 sequences, 4096 batched tokens and stream interval 8.
Pin image 0.33.0, disable the compatibility shim, use the normal home bind and
cache environment. No auto-tool parser or legacy compilation file. Normal
serving retains the existing **two-hour** debug allocation convention; this
confirmation's hard cap was **15 minutes**. The original three-repeat result
provides a larger performance baseline, while this shorter single-repeat suite
validates the changed profile and cannot establish a matched speed comparison.
The previous four verified profile mappings remain unchanged.

Campaign total across all four allocations: **8.107 GPU-hours**, or
**8.143** conservatively including Kimi's eight-second extern cleanup tail.
All trials ran in Slurm compute allocations. No active controller or further
trial is scheduled. The normal verified catalog now contains five models.

Final local validation: **49 tests passed** for catalog/display/serving/benchmark resolution and benchmark handling. Previous four verified model mappings are unchanged. Default model listing shows all five profiles; README normal launch no longer requires `--experimental` for Llama.

Final source sync succeeded (`final-promotion-sync.json`); a separate remote read confirmed all five verified model names and image 0.33.0 for the three additions (`remote-catalog-verification.json`). All requested additions are complete.

## Performance scheduler comparison prepared

Target C1 speed and roughly C16 throughput. Compare the measured serving
profile's 4096-token batch budget with 16384, and retain 2048 as a possible
latency-oriented candidate. Keep one H100, TP1, image 0.33, BF16 weights,
16384 context, memory fraction 0.7, prefix caching, 16 sequences, stream
interval 8 and chat-only behavior. Change only the batch-token limit.

Suite `llama.suite.yaml` under `benchmarks/model-performance/2026-11-10/`
uses the same fixed-token and handwritten-task C1/C16 structure: two repeats,
96 measured requests, 16 excluded warmups. Natural task stopping under 512
tokens; random fixed outputs exactly 512. Same seeds and frozen dataset across
profiles; no reasoning controls. These are new matched controls because the
old single-repeat chat confirmation used 128-output budgets and different
request counts. Larger prefill batches may help C16 TTFT/throughput or interfere
with decoding; no benefit is assumed. Both targets and actual lengths matter.

Each allocation has an **8-minute hard cap** on one GPU, 360-second runner
limit. All three profiles together cost at most **0.4 GPU-hours**, within the
2.5908 remaining after GPT-OSS. Run sequentially; no controller. No main Llama
config change until measurements justify it.

## Performance control submitted — job 48876446

One H100 / TP1, batch-token limit 4096, `acc_debug`, **8-minute hard cap**.
Suite fingerprint `1c536c9536b6d2d7ac30cd614c6363fa3692fc90497703a6ab69198d557cad92`; two repeats,
96 measured requests plus 16 excluded warmups across fixed/task C1/C16.
All three dry-run scripts passed Bash syntax validation and have identical
inference arguments except batch-token limit; benchmark environment and suite
match (`llama-pair-verification.json`). Only the control was submitted.

Remote results: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T152842Z-926b4d3e9480/results`.
Submission evidence: `benchmarks/model-performance/2026-11-10/llama-control.submission.json`.
Results pending; verified Llama settings unchanged. No automatic controller
or waiter; collect after the user reports completion before submitting a candidate.

## Performance control result — job 48876446

Slurm **COMPLETED**, exit `0:0`, **4m21s**, one H100 (0.0725 GPU-hours).
All **96 measured requests plus 16 warmups** succeeded. Nine official JSON
files independently checked against summary metrics, counts and token arithmetic.

| Case | Median output tok/s | Median p50 TTFT ms | Median p50 TPOT ms |
| --- | ---: | ---: | ---: |
| fixed-c1 | 182.40 | 21.30 | 5.45 |
| fixed-c16 | 2179.30 | 157.86 | 7.02 |
| tasks-c1 | 184.90 | 19.06 | 5.36 |
| tasks-c16 | 1887.27 | 70.41 | 6.37 |

Evidence: `benchmarks/model-performance/2026-11-10/llama-control/`. Two-repeat
screen only; task outputs stop naturally. Batch 16384/2048 candidates have not
been submitted; comparison deferred while the newly requested full GLM-5.3 trial
runs. No Llama setting change or performance optimum claim. Conservative use
for the original three-model campaign is now 16.9817 GPU-hours.

## vLLM 0.34 candidate — 2026-11-17

The requested new image is being built separately. Trial override
`vec_inf/config/marenostrum5/trials/vllm-0.34.0/llama-3b.yaml` keeps TP1, 16K
context, memory fraction 0.7 and scheduler limits, pins the old general
16-token block size, disables extensible KV sizing and removes the old
benchmark dependency bundle. No 0.34 Llama-3B job/result or promotion exists.
A small Llama-1B eager image smoke, if submitted, will not certify this 3B
serving profile. See the [upgrade record](vllm-0.34.0-upgrade.md) for evidence,
current build status and validation gates. Retain the verified 0.33 profile.

The 0.34 image is now built, CPU-checked and checksum-verified at
`/gpfs/scratch/bsc70/singularity/vllm_openai_0.34.0-cu130-ray.sif`.
The checked trial uses `--disable-extensible-kv-cache`. GPU validation remains
unperformed by explicit user instruction; no new model performance result or
serving promotion is claimed. Full provenance and inherited metadata warnings
are in the 0.34 upgrade record.
