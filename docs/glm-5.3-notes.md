# Full GLM-5.3 on MN5

## Initial performance screen — 2026-11-10

User authorized running the newly downloaded full model. This is distinct from
GLM-5.3-Flash. Metadata read from the local MN5 checkpoint reports
`GlmMoeDsaForCausalLM`, 78 layers, one MTP layer and native block FP8 E4M3
(128×128); the index reports 755617140416 stored tensor bytes (~704 GiB).
The top-level BF16 dtype describes remaining computation/unquantized tensors,
not BF16 storage for all weights. Checkpoint is
`/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/GLM-5.3`.
A further download completeness check was cancelled at the user's request.

One sequential `acc_debug` allocation: **four nodes / 16 H100 64GB GPUs**,
**20-minute hard cap (maximum 5.333 GPU-hours)**, no automatic retry/controller.
This is a newly authorized GLM trial, tracked separately from the earlier
three-model campaign. Runner whole-job limit 1080s, readiness 900s, per case
180s. No inference on login nodes.

Experimental profile `GLM-5.3`: existing vLLM 0.33.0 CU130 Ray image, TP16 with
expert parallelism/filtering and lazy safetensors load, native FP8 weights,
BF16/auto KV, memory fraction 0.9, **65536 context**, chunked prefill, prefix
cache on, 16 sequences, 4096 batch tokens, CUDA graph capture cap 16, stream
interval 8, GLM47 reasoning/tool parsers and built-in **MTP5**. Python frontend
and automatic tokenizer mode; optional symmetric-memory/FlashInfer all-reduce
paths disabled initially. No source patches or image rebuild. BF16 KV is a
conservative Hopper starting point; this does not establish the best KV format
for full GLM. The configured 64K limit is not a full-context validation.

Suite and overrides: `benchmarks/glm-5.3/2026-11-10/`. Same four-case performance
structure as the current model campaign: two repeats of fixed C1/C16
(1024 requested input, 512 fixed output) and handwritten coding/extraction/
reasoning prompts at C1/C16 (natural stopping, 512 output cap). **96 measured
requests plus 16 excluded warmups**. Seed 42, temperature 0, unbounded request
rate, prefix cache not reset between cases; benchmark-only read-only pandas
bundle. Template settings `reasoning_effort: low`, `clear_thinking: true`;
thinking remains on. Task response lengths and possible truncated reasoning
must be reported. Not a matched ranking against models with different
reasoning settings/tokenizers, nor answer/tool correctness validation.

Sources: [official model/config](https://huggingface.co/zai-org/GLM-5.3),
[vLLM recipe](https://recipes.vllm.ai/zai-org/GLM-5.3). The recipe's H200/B300
measurements do not establish MN5 H100 performance. MTP5 is an initial choice,
not a measured speedup over no-MTP. Normal verified catalog is unchanged.

Decision pending: establish successful serving and a C1/C16 performance
baseline, preserve failures. Answer/tool and capacity checks remain necessary
before promotion; tuning requires matched A/B measurements. No global optimum
claim.

## Submitted — job 48881138

Run ID `20261110T171941Z-8e1850960a77`, suite `23fbbc3c26ee6e2fde635d65315b7bd826590bede4315b3bb5bacef29e92eca1`.
Results: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T171941Z-8e1850960a77/results`.
Evidence: `benchmarks/glm-5.3/2026-11-10/submission.json`, resolved dry-run config,
source sync, suite, overrides, protocol and Slurm-script syntax preflight.
No further completeness checks, automatic waiter, controller or retry.
Await user completion notification, then archive logs/results and update these notes.

## Result collected 2026-11-12 — job 48881138 failed before benchmarks

Slurm **FAILED**, exit `1:0`, elapsed **16m44s** on 16 H100 GPUs; extern
cleanup finished at 16m46s. Cost **4.462 GPU-hours**, or **4.471** conservatively
including cleanup, within the authorized single-run 5.333 maximum. No new job
or automatic retry was submitted. The allocation ran on November 10; results
were collected on November 12.

Runner failure: **`TimeoutError: Server readiness timeout exceeded`** after
its 900-second readiness window. **Zero warmup and zero measured requests**;
no C1/C16 throughput or latency result exists, and the saved summary explicitly
sets `eligible_for_comparison: false`. This is a startup failure, not a slow
measured benchmark and not evidence of a bad download.

Observed startup chronology (server log timestamps CET):

- 18:35:25: loading began; native FP8 selected `FLASHINFER_CUTLASS` MoE,
  `FLASH_ATTN_MLA_SPARSE` attention and `FLASH_ATTN` MLA prefill. EP filtering
  loaded 16/256 experts per rank. TP/EP world size 16 initialized.
- 18:37:23–24: model plus MTP load finished, reporting **46.06 GiB/GPU** and
  about 118–120 seconds total model loading. Main weight loading was about
  98–104 seconds; separate MTP weight loading was about 1.5–2.4 seconds.
- 18:44:30–31: graph capture finished in **9–10 seconds**, about **0.96 GiB**,
  with **7.97 GiB/GPU** available KV memory. Startup estimated **91136 KV
  tokens / 1.39 simultaneous 65536-token sequences**. This is a startup
  estimate, not a validated full-context request or C16 capacity guarantee.
- 18:44:52–53: JIT warmup reported finishing in roughly 21.5–22.3 seconds;
  the last worker progress referred to `ll_bf16` router GEMM warmup.
- 18:49:02: runner readiness timeout triggered shutdown. No engine-ready/API
  serving message and no CUDA out-of-memory error appeared before shutdown.
  Repeated shared-memory broadcast wait messages occurred during startup.
- 18:49:04: Ray `ActorHandleNotFoundError` messages occurred while trying to
  kill actors during cleanup. Their timing does not establish them as the
  cause of the original readiness failure.

Effective compilation mode was **NONE** with FULL_AND_PIECEWISE CUDA graphs;
CUDA graph capture is not proof of torch.compile execution. Startup also
warned that MTP5 can incur lower acceptance and the 4096 scheduling budget may
be suboptimal. Neither warning has measured performance evidence in this run.

**Unresolved:** whether initialization was still making slow progress or was
stalled after router GEMM warmup. These logs cannot distinguish the two.
A longer timeout alone is not a confirmed fix. A future bounded diagnostic
allocation should capture worker progress/stacks if readiness stalls and
explicitly account for any change to speculation or graph settings. No retry
is authorized automatically by this failed screen.

**Decision:** retain GLM-5.3 as experimental; do not add it to the verified
catalog or claim MN5 performance. Preserve this failed profile as evidence.
Answer/tool correctness, configured-context capacity and C1/C16 performance
remain unvalidated. No checkpoint completeness checks were resumed.

Evidence: `benchmarks/glm-5.3/2026-11-10/run/` contains the original summary,
status, provenance, request/config, batch script and server logs.
`accounting.txt`, `startup-excerpt.txt`, `failure-analysis.json` and updated
`protocol.json` in the parent preserve accounting, the startup timeline,
observations/hypotheses and the decision. Runtime provenance confirms vLLM
0.33.0, Torch 2.14.0+cu130, Transformers 5.20.2, Ray 2.55.1, checkpoint revision
`ba32f8c19c8738e2c57c71798c601d477a7bf844` and the frozen task dataset hash.

## Retry — 2026-11-12, job 48960715

User requested a higher timeout. Relaunched the same model/workload settings
with readiness **35 minutes**, runner limit **42 minutes**, and Slurm cap
**45 minutes** on 16 GPUs (maximum 12 GPU-hours). Server engine-ready timeout
raised to 2100s as well. Evidence: `benchmarks/glm-5.3/2026-11-12/`;
run `20261112T110506Z-229b98a83b8b`. Results pending; no further automatic submission.

## Retry result — job 48960715 passed

Slurm **COMPLETED**, exit `0:0`, **14m02s** on 16 H100s (**3.742 GPU-hours**;
3.756 including extern cleanup). All **96 measured requests + 16 warmups**
passed; all nine official JSON files independently verified against counts,
metrics, token arithmetic and fixed output lengths (`run/verification.json`).

| Workload | Output tok/s, median (range) | p50 TTFT ms | p50 TPOT ms |
| --- | ---: | ---: | ---: |
| fixed-c1 | 98.10 (93.26–102.93) | 229.01 | 9.92 |
| fixed-c16 | 202.17 (199.62–204.72) | 1294.78 | 64.41 |
| tasks-c1 | 107.34 (104.00–110.67) | 292.38 | 8.54 |
| tasks-c16 | 186.86 (176.00–197.72) | 2693.83 | 64.82 |

Fixed cases used 1036 actual prompt tokens and exactly 512 outputs. Task
outputs ranged 342–512 tokens; 8/48 task requests hit the 512-token cap.
Thinking effort low, cache enabled, MTP5; two repeats are a screening result,
not tail-latency or answer/tool correctness validation. MTP acceptance was
40–50%, accepted sequence length about 3.0–3.5; no matched no-MTP speedup claim.

Same workload/inference settings as the failed run, with only timeout changes;
same checkpoint revision and vLLM 0.33. Runtime loaded 46.06 GiB/GPU and
estimated 91136 KV tokens (not a fresh 64K capacity test). Server became ready
at 12:29 CET, about five minutes after runner start; cached kernel warmup was
shorter on this allocation. The larger timeout allowed completion but does not
isolate the previous startup delay's cause.

Decision: **working full GLM-5.3 FP8 / TP16 / MTP5 baseline**, still experimental
until answer/tool/context checks. C16 fixed throughput is only 2.06× C1; MTP
draft cost, batching and multi-node collectives are tuning hypotheses. A matched
smaller-MTP comparison is a useful next experiment, not an assumed improvement.
No further allocation submitted. Evidence: `benchmarks/glm-5.3/2026-11-12/run/`
(original metrics/texts, provenance, config and logs), `accounting.txt` and
updated `protocol.json`. Both GLM allocations total 8.227 conservative GPU-hours.

## MTP1 tuning — job 48963791

User requested performance tuning. Same suite/settings as control 48960715;
only MTP depth changes **5 → 1**, to test draft overhead across four nodes.
16 GPUs, 35-minute readiness, 45-minute Slurm cap. Lower draft overhead versus
lower acceptance length is a hypothesis; results pending. Evidence in
`benchmarks/glm-5.3/2026-11-12/mtp1.*`, including exact pair verification.
Run `20261112T125133Z-4043c6fa454f`. No serving default change or automatic waiter.

## MTP1 result — job 48963791

**COMPLETED**, 14m00s, 16 GPUs, 96 measured + 16 warmups passed; nine official
JSON files verified. Matched checkpoint/software/suite/settings/input arrays.
MTP5 → MTP1 throughput: fixed C1 **98.10 → 83.14** (-15.2%), fixed C16
**202.17 → 135.70** (-32.9%); tasks C1 **107.34 → 82.99** (-22.7%),
tasks C16 **186.86 → 138.42** (-25.9%). Fixed outputs remain exactly 512;
task outputs/texts differ. Fixed TPOT worsened 16.2%/77.5%; end-to-end latency
worsened 15.5%/76.0%. Higher one-token acceptance (~81–83%) yielded shorter
accepted sequences (~1.81–1.83 versus ~3.0–3.5), not a performance gain.
**Retain MTP5**. Evidence: `benchmarks/glm-5.3/2026-11-12/mtp1/`,
`compare-mtp.py`, `mtp-comparison.json`; cost 3.747 GPU-hours including cleanup.
No verified-catalog change; two-repeat performance screen only.

## DeepGEMM trial — job 48965219

Continue tuning with MTP5 restored; only `--moe-backend deep_gemm` changes
from baseline 48960715 (runtime auto selected FLASHINFER_CUTLASS). Same
C1/C16 suite, runner, model, image, resources and environment verified before
submission. 16 GPUs, 35-minute readiness, 45-minute cap; results pending.
[Versioned vLLM kernel documentation](https://docs.vllm.ai/en/v0.33.0/api/vllm/config/kernel/)
lists DeepGEMM for block-FP8; any speed benefit is a hypothesis. Evidence:
`benchmarks/glm-5.3/2026-11-12/deep-gemm.*`; run `20261112T134440Z-8e6334c44d71`.
Used existing remote launcher environment after dependency refresh could not
reach VPN-only alogin4; inference remains inside the same compute-node image.

## DeepGEMM result — job 48965219

**COMPLETED**, 13m42s, 16 GPUs; 96 measured + 16 warmups passed and all nine
official JSON files verified. Runtime confirmed DEEPGEMM MoE. Matched runner,
software, checkpoint, suite, settings and input arrays; only MoE backend differs.
Baseline → DeepGEMM tok/s: fixed C1 **98.10 → 90.83** (-7.4%), fixed C16
**202.17 → 170.89** (-15.5%); tasks C1 **107.34 → 93.89** (-12.5%),
tasks C16 **186.86 → 174.77** (-6.5%). **Retain MTP5/CUTLASS baseline**.
Task lengths/texts differ; fixed output budgets match. Two screening repeats
do not establish a global optimum. Evidence: `deep-gemm/`,
`compare-backend.py`, `deep-gemm-comparison.json` in the November 12 benchmark
directory. Cost **3.667 GPU-hours** including cleanup; no verified-catalog change.

## FlashInfer sparse-attention trial — job 48970597

Only attention backend changes to `FLASHINFER_MLA_SPARSE_SM90`; keep MTP5,
auto/CUTLASS MoE and all baseline settings/workloads. The
[versioned backend implementation](https://raw.githubusercontent.com/vllm-project/vllm/v0.33.0/vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py)
supports this Hopper/MLA geometry; any performance benefit remains a hypothesis.
16 GPUs, 35-minute readiness, 45-minute cap. Evidence in
`benchmarks/glm-5.3/2026-11-12/flashinfer.*`; run `20261112T153659Z-e8ad3e96d29a`.
Results pending; no normal serving configuration change or automatic waiter.

## FlashInfer result — job 48970597

**COMPLETED**, 12m59s, 16 GPUs; 96 measured + 16 warmups passed, nine official
JSON files verified. Matched software/checkpoint/runner/suite/input arrays and
settings except attention backend. Baseline → FlashInfer tok/s: fixed C1
**98.10 → 94.86** (-3.3%), fixed C16 **202.17 → 194.88** (-3.6%);
tasks C1 **107.34 → 104.43** (-2.7%), tasks C16 **186.86 → 187.20**
(+0.18%). No clear throughput gain from this two-repeat screen; **keep the
baseline attention selection**. Task lengths/texts differ and latency varies
with cache state. Evidence: `flashinfer/`, `flashinfer-comparison.json`,
`compare-backend.py` in the November 12 benchmark directory. Cost **3.471
GPU-hours** including cleanup. No verified-catalog change.

## FP8 KV trial — job 48972904

Only explicit inference change from baseline: KV dtype `auto` (BF16) →
`fp8_ds_mla`. Retain MTP5, auto/CUTLASS MoE, TP16 and matched suite.
[Versioned FlashMLA sparse code](https://raw.githubusercontent.com/vllm-project/vllm/v0.33.0/vllm/v1/attention/backends/mla/flashmla_sparse.py)
supports this cache format on Hopper; runtime kernel selection may change.
Test the cache/kernel combination without attributing any gain to precision
alone. A performance winner still requires correctness checks before promotion.
16 GPUs, 35-minute readiness, 45-minute cap; results pending. Evidence:
`benchmarks/glm-5.3/2026-11-12/fp8-kv.*`; run `20261112T160500Z-3f263f9f14d9`.
No normal serving configuration change or automatic waiter.

## FP8 KV startup failure — job 48972904

**FAILED**, 2m29s; zero warmup/measured requests. `ncclCommInitRank` failed
with `NCCL error: unhandled cuda error`, last error **CUDA out of memory**,
before model weights or KV allocation. This does not measure FP8 performance
or establish cache incompatibility. Evidence: `fp8-kv/` (summary, verification,
provenance, logs, accounting); **0.671 GPU-hours** including cleanup. Retain
baseline; retry the same inference settings once with NCCL INIT/ENV logging.

FP8 KV retry **48976866** submitted with identical inference/workload
settings and NCCL `INIT,ENV` diagnostics only; 16 GPUs / 45-minute cap,
35-minute readiness. Evidence: `benchmarks/glm-5.3/2026-11-12/fp8-kv-retry.*`;
run `20261112T165725Z-638e44319274`. No waiter or further retry controller.

Retry 48976866 failed in **21 seconds** before vLLM: Singularity parsed the
comma in diagnostic `NCCL_DEBUG_SUBSYS=INIT,ENV` as an invalid environment
entry. This was an experiment setup error; zero measurements, **0.093 GPU-hours**.
Raw logs/accounting and `fp8-kv-retry.failure.results.json` preserve the failure
(the latter is an explicit derived export; the benchmark runner never started).
Corrected to single subsystem `INIT`; verified comma-free container environment
values and unchanged inference settings. Resubmitted **48979527**, same
16 GPUs / 45-minute cap / 35-minute readiness. Evidence: `fp8-kv-retry2.*`,
run `20261112T175744Z-9e8125d3deeb`.

## Corrected FP8 KV result — job 48979527

**COMPLETED**, 12m49s, 16 GPUs; all 96 measured + 16 warmups passed, nine
official JSON files verified. Collected November 13; allocation ran November 12.
Matched checkpoint/software/runner/suite/input arrays; explicit KV dtype change
and diagnostic NCCL logging. Auto selection switched to **FLASHMLA_SPARSE**;
MoE stayed FLASHINFER_CUTLASS. Baseline → FP8 KV tok/s: fixed C1
**98.10 → 94.39** (-3.8%), fixed C16 **202.17 → 199.42** (-1.4%);
tasks C1 **107.34 → 100.93** (-6.0%), tasks C16 **186.86 → 175.21**
(-6.2%). No throughput improvement; retain the BF16 baseline. Fixed C16 p50
TPOT worsened 12.4%; C1 p50 TPOT improved 3.4%, with output lengths/texts
variable on tasks. Two screening repeats do not establish small differences
reliably; no quality-equivalence claim for the precision change.

Startup estimated **144064 KV tokens / 2.20 full 64K sequences** versus
91136 / 1.39 for BF16; these are capacity estimates, not full-context request
validation. Model memory 46.98 GiB/GPU, available KV memory 7.34 GiB/GPU.
Evidence: `fp8-kv-retry2/`, `fp8-kv-retry2-comparison.json`,
`compare-backend.py`; **3.431 GPU-hours** including cleanup. The earlier NCCL
OOM did not recur; its underlying cause remains unconfirmed.

## TP8 × DP2 topology trial — job 49005797

Continue tuning with the BF16/MTP5 baseline. Replace TP16/DP1 with **TP8/DP2**
using Ray DP and `VLLM_RAY_DP_PACK_STRATEGY=span` across the same four nodes /
16 GPUs. EP remains enabled across TP×DP=16. The
[versioned deployment guide](https://docs.vllm.ai/en/v0.33.0/serving/data_parallel_deployment/)
documents this multi-node Ray arrangement; less TP communication is a
performance hypothesis. Same suite, runner, image, checkpoint, resource
reservation, 64K context and inference settings otherwise verified.

Compare the whole topology profile: each DP engine has its own prefix/KV
cache and 4096 batch tokens / 16 sequence slots, so aggregate scheduler capacity
changes intrinsically. Client concurrency remains C1/C16; actual token counts
and placement will be checked. **35-minute readiness / 45-minute cap**.
Evidence: `benchmarks/glm-5.3/2026-11-13/tp8-dp2.*`;
run `20261113T110608Z-dbbc497d4bd5`. Results pending; no serving default change or waiter.

## Topology memory failure and 16K retry — 2026-11-13

Job **49005797** had raised a fatal DP-engine KV validation error while the
allocation remained running: **5.73 GiB** needed for 64K, **1.82 GiB** available,
estimated maximum **20736 tokens**. Model load was 50.21 GiB/GPU. No benchmarks
ran. Cancelled on status inspection; Slurm elapsed 31m29s, **8.413 GPU-hours**
including cleanup. Evidence: `tp8-dp2/` and explicit derived
`tp8-dp2.failure.results.json` (original runner summary remained `starting`).

Resubmitted as **49007626** with only configured context reduced to
**16384**; same benchmark token lengths, TP8/DP2/EP16, BF16 KV, MTP5, 16 GPUs,
35-minute readiness and 45-minute cap. This compares a 16K topology profile
against the 64K TP16 baseline; do not describe it as an identical-context
comparison. Evidence: `benchmarks/glm-5.3/2026-11-13/tp8-dp2-16k.*`;
run `20261113T114846Z-9f7b53fe22e1`. No verified serving configuration change.

## TP8/DP2 at 16K — job 49007626 result

**COMPLETED**, 21m05s, 16 GPUs; 96 measured + 16 warmups passed and all nine
official JSON files verified. Baseline → topology tok/s: fixed C1 **98.10 →
65.17** (-33.6%), fixed C16 **202.17 → 194.24** (-3.9%); tasks C1 **107.34 →
74.00** (-31.1%), tasks C16 **186.86 → 185.08** (-1.0%). **Retain TP16**.
Same checkpoint/software/runner/suite/input arrays; context is 16K versus
baseline 64K and DP partitions caches/scheduler capacity. Two-repeat profile
comparison, not an isolated TP effect. Runtime estimated 23616 KV tokens per
DP engine; model load 50.21 GiB/GPU, available KV 2.07 GiB/GPU. Inference-time
Triton JIT and FlashInfer tuning fallback warnings were recorded; their impact
is not isolated. Evidence: `tp8-dp2-16k/`, `tp8-dp2-16k-comparison.json`;
**5.631 GPU-hours** including cleanup. No verified serving change.

## Baseline bottleneck profiling — job 49010083

Topology did not improve either target. Profile the retained **TP16/MTP5,
BF16 KV, 64K** baseline before further tuning. PyTorch CPU/CUDA tracing,
8-step delay then **16 captured engine iterations** at C1 and C16; 18
instrumented requests with 1024 requested input / 128 output plus 16 excluded
warmups. Stacks/shapes/memory tracing off, gzip on, frontend profiling off.
[Versioned profiling guide](https://docs.vllm.ai/en/v0.33.0/contributing/profiling/).

This is a diagnostic, not a speed comparison; the ledger excludes `--profile`
cases from performance eligibility. Same baseline model/image/resources and
settings except the profiler. 16 GPUs, 35-minute readiness / 45-minute cap.
Evidence: `benchmarks/glm-5.3/2026-11-13/profile.*`;
run `20261113T130834Z-5ec3aec5fde7`; traces `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/glm53-baseline-profile-20261113/traces`.
No serving-default change or waiter.

## Profiling result — job 49010083

**COMPLETED**, 6m49s on 16 GPUs; all **18 instrumented requests + 16 warmups**
passed. Archived **32 compressed traces (two per rank) and 16 kernel tables**,
274998472 bytes with SHA256 inventory. Cost **1.831 GPU-hours** including
cleanup. Profiling cases remain excluded from performance comparisons.

Kernel-only Chrome trace analysis: at C1, all-reduce uses **Tree**, median
**45.3%** of summed kernel durations across ranks (42.9–47.4%). At C16,
**Ring** dominates: median all-reduce share **85.7%**, with 15 ranks at
85.4–86.0% and rank 1 at **37.2%**. Each C16 trace contains 49048 kernel
events and 2752 all-reduce calls. CPU annotations overlap GPU events and are
excluded from these sums. Per-rank text tables represent the second/C16
profile; the compressed traces retain both cases.

This identifies collective synchronization as a tuning target, **not pure
network transfer cost or an available 86% speedup**. Kernel durations include
waiting, concurrent kernels can overlap, and instrumentation can introduce
rank skew. The rank-1 asymmetry means slow progress on one rank may explain
waiting elsewhere; no network-only root cause is established. Short 128-output
profiles do not measure normal 512-output production throughput.

Evidence: `benchmarks/glm-5.3/2026-11-13/profile/` (official results,
verification, accounting, server logs and all traces), `analyze-profile.py`
and `profile-analysis.json` (reproducible kernel-only analysis and file hashes).
Decision: retain the baseline and test the collective algorithm with an
uninstrumented matched benchmark.

## Tree all-reduce trial — job 49011294

Only change from control **48960715**: **`NCCL_ALGO=allreduce:Tree`**.
[NCCL documents per-function algorithm selection since 2.24](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-algo);
the installed 2.31.2 supports this syntax. Other collective types retain their
default algorithm selection. No protocol override. Hypothesis: avoid the Ring
path observed at C16; improvement is unproven and must be measured.

Same TP16/MTP5/BF16-KV/64K baseline, runner hash, image, checkpoint path,
environment otherwise, resources and original four-case/two-repeat suite
(96 measured + 16 warmups). No profiler. **35-minute readiness / 45-minute
Slurm cap**, 16 GPUs. Exact configuration comparisons and shell syntax passed;
the first validation command read a compact receipt lacking configuration,
then the full baseline dry-run and actual submission were compared successfully.
Evidence: `benchmarks/glm-5.3/2026-11-13/nccl-tree.*`;
run `20261113T134358Z-e8acb1f68725`. Results pending; no serving-default change
or automatic waiter.

## vLLM 0.34 candidate — 2026-11-17

Release review identifies merged FP8 MoE sorted-A TMA PR #64760, with upstream
H200 measurements only. No 0.34 H100 measurement or new GLM job exists. The
trial override `vec_inf/config/marenostrum5/trials/vllm-0.34.0/glm-5.3.yaml`
preserves TP16/MTP5, BF16/auto KV, 64K context and the existing scheduler limits,
pins the previously selected 64-token sparse-backend block size, removes the
old benchmark dependency bundle, and disables new extensible KV sizing for the
initial comparison. Relevant optimized-kernel selection must be verified in
runtime logs. GLM remains experimental; no performance gain is assumed.

Build/release evidence, validation gates and budget status:
[0.34 upgrade record](vllm-0.34.0-upgrade.md) and
`benchmarks/vllm-0.34.0/2026-11-17/upstream.json`. No GLM allocation is submitted
or automatically authorized by preparing this override.

The 0.34 image is now built, CPU-checked and checksum-verified at
`/gpfs/scratch/bsc70/singularity/vllm_openai_0.34.0-cu130-ray.sif`.
The checked trial uses `--disable-extensible-kv-cache`. GPU validation remains
unperformed by explicit user instruction; no new model performance result or
serving promotion is claimed. Full provenance and inherited metadata warnings
are in the 0.34 upgrade record.

## Live check of Tree all-reduce job 49011294 — 2026-11-29

Remote inspection on `alogin1` (`sacct` + remote `summary.json` and server logs
under `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261113T134358Z-e8acb1f68725/`,
not yet locally archived) shows job **49011294** **COMPLETED** (`0:0`, `13m09s`,
16 GPUs) with `NCCL_ALGO=allreduce:Tree` active across all ranks:

- `fixed-c1`: **96.07** tok/s (vs baseline `48960715` 98.10, **-2.1%**)
- `fixed-c16`: **203.08** tok/s (vs 202.17, **+0.45%**)
- `tasks-c1`: **107.76** tok/s (vs 107.34, **+0.4%**)
- `tasks-c16`: **193.95** tok/s (vs 186.86, **+3.8%**, median TTFT 2693.83 → 1268.12 ms)

Because fixed-budget C1/C16 throughput was essentially flat (-2.1% / +0.45%),
default NCCL collective selection is retained rather than pinning `NCCL_ALGO`.

## Single catalog-validation + vLLM 0.34.0 experiment — 2026-11-29, job 49507208

User authorized running the single best-performing validation experiment in the
debug queue (`acc_debug`). Submitted **job 49507208** (4 nodes / 16 H100 GPUs,
`acc_debug`, **45-minute cap**, max 12 GPU-hours), run ID
`20261129T004304Z-4e56393929c0`, suite SHA256
`1f8675d2e75e56c3ffaa4f4e15b226d10c94131e691aef11522c66821b1fa413`.
Remote results:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261129T004304Z-4e56393929c0/results`.

Configuration retains every winning choice from the vLLM 0.33.0 tuning matrix
(TP16/EP with expert filtering and lazy safetensors load, native FP8 weights,
auto attention/MoE, BF16/auto KV, MTP5, 65536 context, prefix caching, 4096
batched tokens, 16 seqs, CUDA graph cap 16, stream interval 8, `glm47` tool and
reasoning parsers, node-local per-job Humming cache, default NCCL) and upgrades
to the verified **vLLM 0.34.0** image
(`/gpfs/scratch/bsc70/singularity/vllm_openai_0.34.0-cu130-ray.sif`, which
includes merged PR #64760 FP8 MoE sorted-A TMA and bundled benchmark extras)
with `--block-size 64`, `--disable-extensible-kv-cache`, `PYTHONPATH` unset,
and `VLLM_ENGINE_READY_TIMEOUT_S=2100`.

In one allocation, experiment-only `runtime.py` (wrapping the frozen official
`runner_core.py`) runs warmup, then records `validation.json` (arithmetic,
exact instruction, `get_weather` automatic tool-call + tool-result roundtrip,
and near-64K C1 context capacity), followed by the exact matched 4-case /
2-repeat C1/C16 fixed + real-task suite (96 measured requests + 16 warmups,
`reasoning_effort: low`, `clear_thinking: true`) for direct comparison against
vLLM 0.33.0 control `48960715`.

Evidence: `benchmarks/glm-5.3/2026-11-29/` (`overrides.yaml`, `suite.yaml`,
`runtime.py`, `submit-validation.py`, `dry-run.json`, `preview.sbatch`,
`submission.json`). Verified serving catalog (`models.yaml`) remains unchanged
pending results; no automatic waiter or retry loop installed.

## Validation + vLLM 0.34.0 result — job 49507208 passed

Slurm **COMPLETED**, exit `0:0`, **18m50s** on 16 H100 GPUs (**5.022 GPU-hours**;
**5.053 GPU-hours** conservative including `extern` cleanup at 18m57s). All
**96 measured requests + 16 warmups** passed (`0` failures), and all **9 official
vLLM JSON files** were independently verified against `summary.json` (counts,
token arithmetic, fixed 512 output lengths, 1036 actual formatted random input
tokens, and throughput/latency metrics). Worker steps showing `CANCELLED`/signal 9
or exit `1:0` (`49507208.3`, `.5`, `.7`) occurred during forced teardown after
the final case completed and are not measured request failures.

### Serving validation checks (`run/results/validation.json`)

All four catalog-validation checks recorded **`passed: true`**:

- **`arithmetic`**: **passed** — returned exact `"391"` (`stop`, 4 completion tokens).
- **`instruction`**: **passed** — returned exact `"marenostrum"` (`stop`, 6 completion tokens).
- **`automatic-tool-roundtrip`**: **passed** — called `get_weather({"city": "Barcelona"})` (`finish_reason: "tool_calls"`), then answered `"The current weather in Barcelona is sunny with a temperature of 19°C."` with no extra tool call.
- **`near-limit-context-capacity`**: **passed** (capacity) — accepted **65,280 prompt tokens** + 128 completion tokens (`65,408 <= 65,536`, `finish_reason: "length"`). **Limitation preserved:** `answer_matches: false` — on the 65,261-×`" padding"` repetitive filler prompt, the model emitted degenerate `"##0.0.0.0..."` instead of `capacity-ok`. This validates 64K KV capacity only, not long-context retrieval or instruction-following quality.

### Matched performance comparison: vLLM 0.33.0 (`48960715`) vs vLLM 0.34.0 (`49507208`)

Matched checkpoint revision (`ba32f8c19c8738e2c57c71798c601d477a7bf844`), TP16/EP,
MTP5, BF16/auto KV, 64K context, prefix caching, 4096 batch / 16 seqs, `reasoning_effort: low`,
`clear_thinking: true`, and identical 4-case / 2-repeat suite:

| Workload | vLLM 0.33.0 tok/s | vLLM 0.34.0 tok/s (range) | Delta | p50 TTFT (ms) | p50 TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed-c1 | 98.10 | 97.08 (92.23–101.93) | -1.0% | 222.33 (-2.9%) | 10.06 (+1.4%) |
| fixed-c16 | 202.17 | **220.98** (220.46–221.50) | **+9.3%** | 1294.76 (0.0%) | 62.41 (-3.1%) |
| tasks-c1 | 107.34 | 105.39 (100.81–109.98) | -1.8% | 283.49 (-3.0%) | 8.64 (+1.1%) |
| tasks-c16 | 186.86 | **202.26** (192.96–211.57) | **+8.2%** | 2100.15 (-22.0%) | 62.37 (-3.8%) |

Task outputs were coherent and ranged 351–512 tokens at C1 (3/16 capped at 512)
and 350–512 tokens at C16 (7/32 capped at 512). Mean MTP5 acceptance length was
virtually identical to 0.33.0 (`3.02–3.49` vs `3.02–3.48`).

### Runtime provenance and startup

- Stack: vLLM `0.34.0`, Torch `2.14.0`, Transformers `5.22.2`, Ray `2.55.1`,
  pandas `3.1.1` (bundled, no mounted Python patches or legacy `PYTHONPATH`).
- Backends: `FLASHINFER_CUTLASS` FP8 MoE, `FLASH_ATTN_MLA_SPARSE` attention,
  `FLASH_ATTN` MLA prefill, `PYNCCL` collectives, EP filter `16/256` experts/rank.
- Memory & graphs: `46.06 GiB/GPU` model load (up to 384s on rank 0 across GPFS),
  `8.0 GiB/GPU` available KV (`91,392` tokens / `1.39x` 64K), compilation mode
  `NONE` with `FULL_AND_PIECEWISE` CUDA graphs (`0.96 GiB` + `0.72 GiB`).
- Evidence: `benchmarks/glm-5.3/2026-11-29/run/` (full results, `validation.json`,
  `provenance.json`, `summary.json`, server logs), `accounting.txt`, and
  `comparison-033-034.json`.

**Decision:** **Promoted to `vec_inf/config/marenostrum5/models.yaml`** on
vLLM 0.34.0 (`TP16/EP`, `MTP5`, `BF16/auto KV`, `65536` context, `--block-size 64`,
`--disable-extensible-kv-cache`, `VLLM_ENGINE_READY_TIMEOUT_S=2100`, node-local
per-job Humming cache) with the verified catalog's standard `02:00:00` `acc_debug`
wall time (allocation policy matching the other verified profiles; the validation
run used its 45-minute cap). The 64K repetitive-filler `answer_matches: false`
limitation is preserved in `docs/configuration.md` and these notes.

## vLLM 0.34.0 FP8 KV (`fp8_ds_mla`) validation trial — 2026-11-29, job 49516366

Following user reports of KV-cache pressure at concurrency 6 with long
completions (approaching the 91,392-token BF16 KV ceiling), user authorized a
single matched A/B validation + performance trial changing **only**
`--kv-cache-dtype: auto` → `fp8_ds_mla` relative to vLLM 0.34.0 control
**49507208** (exact 1-parameter inference diff verified against remote dry-run;
runtime attention backend may switch as on 0.33.0).

- **Job ID**: **49516366** (`acc_debug`, 4 nodes / 16 H100 GPUs, `00:45:00` cap,
  max 12 GPU-hours)
- **Run ID**: `20261129T120232Z-334c4aa9adf8`
- **Suite SHA256**: `1879ff757855c4948937cdf704b8dbe2665923fd94082f1b39933b11fc89fc17`
- **Remote results**: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261129T120232Z-334c4aa9adf8/results`
- **Workload**: same 4 catalog-validation checks (`arithmetic`, `instruction`,
  `automatic-tool-roundtrip`, near-64K `near-limit-context-capacity` into
  `validation.json`) plus the identical 4-case / 2-repeat C1/C16 fixed + tasks
  suite (96 measured + 16 warmups, `reasoning_effort: low`, `clear_thinking: true`).
- **Evidence**: `benchmarks/glm-5.3/2026-11-29-fp8-kv/` (`overrides.yaml`,
  `suite.yaml`, `runtime.py`, `submit-validation.py`, `dry-run.json`,
  `preview.sbatch`, `submission.json`).

Results pending; verified `models.yaml` remains on BF16/auto KV pending
validation and throughput/KV-capacity results. No automatic waiter or retry loop
installed.

## vLLM 0.34.0 FP8 KV (`fp8_ds_mla`) result — job 49516366 passed

Slurm **COMPLETED**, exit `0:0`, **22m45s** on 16 H100 GPUs (**6.067 GPU-hours**;
**6.080 GPU-hours** conservative including `extern` cleanup at 22m48s; rank-0
GPFS weight load took 677s). All **96 measured requests + 16 warmups** passed
(`0` failures), and all **9 official vLLM JSON files** were verified against
`summary.json`. Worker steps `49516366.3/.5/.7` were cancelled during forced
teardown after completion.

### Validation checks (`run/results/validation.json`)

All four catalog checks passed (`passed: true`):
- **`arithmetic`**: **passed** (`"391"`)
- **`instruction`**: **passed** (`"marenostrum"`)
- **`automatic-tool-roundtrip`**: **passed** (`get_weather({"city": "Barcelona"})` → `"The current weather in Barcelona is sunny with a temperature of 19°C."`, no extra tool call)
- **`near-limit-context-capacity`**: **passed** (capacity: **65,280 prompt tokens** + 128 output = `65,408 <= 65,536`, `finish_reason: "length"`). Same caveat preserved: `answer_matches: false` (repeated filler text instead of `capacity-ok`).

### Matched A/B on vLLM 0.34.0: BF16 KV (`49507208`) vs. FP8 KV (`49516366`)

Attention backend auto-switched from `FLASH_ATTN_MLA_SPARSE` to
**`FLASHMLA_SPARSE`** (MoE stayed `FLASHINFER_CUTLASS`). KV capacity increased
**+58.2%**: **91,392 → 144,576 tokens** (`1.39× → 2.21×` simultaneous 64K
requests; model load `46.98 GiB/GPU`, available KV `7.37 GiB/GPU`).

| Workload | BF16 KV (`49507208`) tok/s | FP8 KV (`49516366`) tok/s (range) | Delta | p50 TTFT (ms) | p50 TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed-c1 | 97.08 | 93.38 (91.93–94.84) | -3.8% | 229.90 (+3.4%) | 9.69 (-3.7%) |
| fixed-c16 | 220.98 | 193.54 (192.06–195.01) | -12.4% | 1303.93 (+0.7%) | 69.47 (+11.3%) |
| tasks-c1 | 105.39 | 99.82 (97.96–101.67) | -5.3% | 301.48 (+6.3%) | 9.43 (+9.1%) |
| tasks-c16 | 202.26 | 195.29 (193.78–196.79) | -3.5% | 1069.01 (-49.1%) | 65.26 (+4.7%) |

Task outputs ranged 306–512 tokens at C1 (5/16 capped) and 345–512 at C16
(5/32 capped). Two-repeat screening does not establish quality equivalence for
FP8 KV quantization beyond the serving smoke checks.

Evidence: `benchmarks/glm-5.3/2026-11-29-fp8-kv/run/` (results, `validation.json`,
`provenance.json`, `summary.json`, logs), `accounting.txt`, and
`comparison-bf16-fp8kv.json`.

**Decision:** Verified high-capacity trade-off (+58% KV pool to `144,576` tokens
for -3.5% to -5.3% real-task throughput / -12.4% fixed-C16). Verified
`models.yaml` kept on BF16/auto KV pending user choice on whether to switch the
default `GLM-5.3` profile to `fp8_ds_mla` or keep BF16.

## vLLM 0.34.0 CUDA graph cap 16 → 96 trial — 2026-11-29, job 49517415

Log inspection of `49507208` revealed that `--max-cudagraph-capture-size 16`
with `MTP5` (6 tokens/request/step) caused vLLM to cap decode CUDA graphs at
**2 concurrent requests** (`max_decode_cudagraph_capture_requests: 2`,
`decode_cudagraph_capture_request_sizes: [1, 2]`), forcing C3–C16 decode into
eager Python dispatch.

User authorized a strict single-variable A/B trial changing **only**
`--max-cudagraph-capture-size: 16` → **`96`** (`16 × 6 = 96` tokens, covering
all 16 concurrent decode requests) relative to BF16/vLLM 0.34.0 control
**49507208** (exact 1-parameter inference diff verified on remote dry-run).

- **Job ID**: **49517415** (`acc_debug`, 4 nodes / 16 H100 GPUs, `00:45:00` cap,
  max 12 GPU-hours)
- **Run ID**: `20261129T131247Z-b0ec8c31c480`
- **Suite SHA256**: `5363c965d0b25043631363c9c173911b3bd23abde7f26f63b75d0565d651f5c8`
- **Remote results**: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261129T131247Z-b0ec8c31c480/results`
- **Workload**: same 4 catalog-validation checks (`validation.json`) plus the
  identical 4-case / 2-repeat C1/C16 fixed + tasks suite (96 measured + 16
  warmups, `reasoning_effort: low`, `clear_thinking: true`).
- **Evidence**: `benchmarks/glm-5.3/2026-11-29-cg96/` (`overrides.yaml`,
  `suite.yaml`, `runtime.py`, `submit-validation.py`, `dry-run.json`,
  `preview.sbatch`, `submission.json`).

Results pending; `models.yaml` unchanged pending throughput, KV headroom, and
validation results. No automatic waiter or retry loop installed.

## vLLM 0.34.0 CUDA graph cap 96 result — job 49517415 passed (+122% / +158% at C16)

Slurm **COMPLETED**, exit `0:0`, **12m02s** on 16 H100 GPUs (**3.209 GPU-hours**;
**3.240 GPU-hours** conservative including `extern` cleanup at 12m09s). All
**96 measured requests + 16 warmups** passed (`0` failures), and all **9 official
vLLM JSON files** were independently verified against `summary.json`. Worker
steps `49517415.3/.5/.7` occurred during forced teardown after completion.

### Runtime confirmation & validation checks (`run/results/validation.json`)

- Effective CUDA graphs: `max_decode_cudagraph_capture_requests` increased from
  **2 → 16** (`decode_cudagraph_capture_request_sizes: [1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16]`).
- Memory trade-off: graph capture took `1.40 GiB` + `0.89 GiB` (vs `0.96 + 0.72`),
  reducing available KV memory by only `0.48 GiB/GPU` (`8.00 → 7.52 GiB/GPU`,
  **91,392 → 85,952 KV tokens** / `1.31×` 64K).
- All four catalog checks passed (`passed: true`): `arithmetic` (`"391"`),
  `instruction` (`"marenostrum"`), `automatic-tool-roundtrip` (`get_weather("Barcelona")` → `19°C`),
  and `near-limit-context-capacity` (**65,280 prompt + 128 output**; same
  preserved `answer_matches: false` filler caveat).

### Matched A/B on vLLM 0.34.0: CG16 (`49507208`) vs. CG96 (`49517415`)

| Workload | CG16 (`49507208`) tok/s | CG96 (`49517415`) tok/s (range) | Delta | p50 TTFT (ms) | p50 TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed-c1 | 97.08 | 96.51 (91.67–101.35) | -0.6% | 225.21 (+1.3%) | 10.10 (+0.4%) |
| fixed-c16 | 220.98 | **490.50** (472.25–508.74) | **+122.0%** | 1313.94 (+1.5%) | **26.65 (-57.3%)** |
| tasks-c1 | 105.39 | **110.46** (107.70–113.21) | **+4.8%** | 222.27 (-21.6%) | 8.45 (-2.1%) |
| tasks-c16 | 202.26 | **521.82** (496.52–547.11) | **+158.0%** | **1127.95 (-46.3%)** | **23.80 (-61.8%)** |

Evidence: `benchmarks/glm-5.3/2026-11-29-cg96/run/` (full results,
`validation.json`, `provenance.json`, `summary.json`, logs), `accounting.txt`,
and `comparison-cg16-cg96.json`.

**Decision:** Clear, massive win (+122% fixed-C16, +158% tasks-C16, C16 p50
TPOT cut from ~62.4 ms to **23.8–26.7 ms** ≈ **38–42 tok/s/stream** at C16) for
only 0.48 GiB/GPU KV cost. Ready to promote `--max-cudagraph-capture-size: 96`
to `models.yaml` (and optionally test stacking native IB `NCCL_IB_HCA=^mlx5_2`
and/or `fp8_ds_mla` on top).

## vLLM 0.34.0 CG96 + native InfiniBand trial — 2026-11-29, job 49517925

Stacking on top of CG96 control **49517415** (BF16 KV, `--max-cudagraph-capture-size 96`),
user authorized a matched A/B trial changing **only** the NCCL IB environment to
force pure MN5 native NDR200 InfiniBand (excluding `mlx5_2/RoCE` and avoiding
`NCCL_IB_GID_INDEX=3`):

- `NCCL_IB_HCA=^mlx5_2`
- `NCCL_IB_GID_INDEX=0`
- `NCCL_IB_QPS_PER_CONNECTION=2`
- `NCCL_IB_PCI_RELAXED_ORDERING=1`

Verified on remote dry-run that `_slurm_script_generator.py` preserves
`NCCL_IB_GID_INDEX=0` without overwriting it.

- **Job ID**: **49517925** (`acc_debug`, 4 nodes / 16 H100 GPUs, `00:45:00` cap,
  max 12 GPU-hours)
- **Run ID**: `20261129T135021Z-322b32650baf`
- **Suite SHA256**: `14f5b6ff4688afd0548ceb8f5403a44af153a854e0887a65d2b1af48fef0ae19`
- **Remote results**: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261129T135021Z-322b32650baf/results`
- **Workload**: same 4 catalog-validation checks (`validation.json`) + identical
  4-case / 2-repeat C1/C16 fixed + tasks suite (96 measured + 16 warmups).
- **Evidence**: `benchmarks/glm-5.3/2026-11-29-cg96-ib/` (`overrides.yaml`,
  `suite.yaml`, `runtime.py`, `submit-validation.py`, `dry-run.json`,
  `preview.sbatch`, `submission.json`).

Results pending; `models.yaml` unchanged pending this trial's results. No
automatic waiter or retry loop installed.

## vLLM 0.34.0 CG96 + native IB result — job 49517925 passed (+16–19% over CG96; ~3× over CG16)

Slurm **COMPLETED**, exit `0:0`, **11m13s** on 16 H100 GPUs (**2.991 GPU-hours**;
**3.000 GPU-hours** conservative including `extern` cleanup at 11m15s). All
**96 measured requests + 16 warmups** passed (`0` failures), and all **9 official
vLLM JSON files** were independently verified against `summary.json`. Worker
steps `49517925.3/.5/.7` were cancelled during forced teardown after completion.

### Runtime confirmation & validation checks (`run/results/validation.json`)

- NCCL confirmed pure native NDR200 InfiniBand across all four nodes:
  `NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_1:1/IB [2]mlx5_4:1/IB [3]mlx5_5:1/IB [RO]`
  (`mlx5_2/RoCE` excluded), `NCCL_IB_QPS_PER_CONNECTION=2`,
  `NCCL_IB_PCI_RELAXED_ORDERING=1`.
- KV cache unchanged vs. CG96: `7.52 GiB/GPU`, **85,952 KV tokens** (`1.31×` 64K).
- All four catalog checks passed (`passed: true`): `arithmetic` (`"391"`),
  `instruction` (`"marenostrum"`), `automatic-tool-roundtrip` (`get_weather("Barcelona")` → `19°C`),
  and `near-limit-context-capacity` (**65,280 prompt + 128 output**; same
  preserved `answer_matches: false` filler caveat).

### Matched A/B on vLLM 0.34.0: CG96 (`49517415`) vs. CG96 + native IB (`49517925`)

| Workload | CG16 (`49507208`) | CG96 (`49517415`) | CG96+IB (`49517925`) (range) | vs CG96 | vs CG16 | p50 TTFT (ms) | p50 TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed-c1 | 97.08 | 96.51 | **99.73** (94.66–104.80) | **+3.3%** | +2.7% | 220.34 (-2.2%) | 9.77 (-3.3%) |
| fixed-c16 | 220.98 | 490.50 | **582.02** (575.89–588.15) | **+18.7%** | **+163.4%** | 1160.07 (-11.7%) | **21.71 (-18.5%)** |
| tasks-c1 | 105.39 | 110.46 | **113.21** (111.45–114.97) | **+2.5%** | **+7.4%** | 218.79 (-1.6%) | 8.41 (-0.5%) |
| tasks-c16 | 202.26 | 521.82 | **604.56** (597.84–611.28) | **+15.9%** | **+198.9%** | **968.28 (-14.2%)** | **19.89 (-16.4%)** |

Evidence: `benchmarks/glm-5.3/2026-11-29-cg96-ib/run/` (full results,
`validation.json`, `provenance.json`, `summary.json`, logs), `accounting.txt`,
and `comparison-cg96-ib.json`.

**Decision:** **Promoted to `vec_inf/config/marenostrum5/models.yaml`** —
dominant winner across every single workload and latency metric (**604.56 tok/s**
and **19.89 ms p50 TPOT ≈ 50 tok/s/stream** at C16 on real tasks — nearly **3×**
the initial vLLM 0.34.0 baseline) with zero extra KV cost over CG96. Updated
the verified `GLM-5.3` profile (`FP8-v0.34.0-TP16-MTP5-CG96-IB`) with
`--max-cudagraph-capture-size: 96` and the four native-IB NCCL env vars,
retaining the standard `02:00:00` `acc_debug` wall time.

## vLLM 0.35.0 compatibility review — 2026-12-08

MN5's deployed full GLM-5.3 catalog entry still selects `FP8-v0.34.0-TP16-MTP5-CG96-IB`.
The [vLLM 0.35 release](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)
adds Hopper kernels and skips unused MTP attention rows. Its advertised Hopper
fused all-reduce/mHC path is for GLM-5.3-Flash TP4. The full model's four-node
TP16/EP profile needs a separate measurement using `49517925` as the control.
The tagged parser retains its `--disable-extensible-kv-cache` spelling. Keep
the Python frontend, MTP5, CG96, prefix cache and native IB settings for the
full-model comparison. A GLM-5.3-Flash multimodal trial needs Rust preprocessing.
See the [shared image and driver review](deepseek-v4.1-notes.md#vllm-0350-compatibility-review-2026-12-08).
No GLM 0.35 job was submitted.
