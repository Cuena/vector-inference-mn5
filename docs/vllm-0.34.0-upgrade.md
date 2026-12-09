# vLLM 0.34.0 on MN5 — 2026-11-17

This record covers the November evaluation. The verified Flash-1017 profile
adopted vLLM 0.34.0 on December 7 and vLLM 0.35.0 on December 9. See the [current
serving catalog](configuration.md#serving-catalog) for launch settings.

## Scope and status

User requested the new Singularity image, MN5 configuration updates and a review
of H100 performance changes. The immutable image build, transfer, CPU checks and
subsequently authorized direct DeepSeek benchmark are complete. Initial job
49161891 failed on the shared Humming cache; cache-isolated retry **49163013**
passed all **636 measured requests**, including 262K capacity. Performance
was mixed against the historical 0.33 control, so the verified Flash-1017
profile stayed on 0.33 during these trials. The **8192-token prefill trial 49171959**
also passed 636 measured requests: long-input TTFT improved 12–13% versus the
4096-token 0.34 run, with reduced KV headroom. Other model trials and prefix-enabled serving remain
unvalidated. The initial preparation-only instruction was superseded for these
explicitly authorized DeepSeek runs; no further GPU work is scheduled.

Recipe: `containers/vllm_openai_0.34.0-cu130-ray.def`, derived from the project
0.33 recipe. OpenStack builder: `openstack:/home/ubuntu/kike_dir`. New artifact:
`vllm_openai_0.34.0-cu130-ray.sif`. MN5 destination after transfer/verification:
`/gpfs/scratch/bsc70/singularity/vllm_openai_0.34.0-cu130-ray.sif`.

The official CUDA 13.0 linux/amd64 manifest is pinned to
`sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484`;
index `sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`,
config `sha256:0372147e2b3daa1baa5c6aa9b90ae5de2f926e25742650f91fa24dbca9cc645a`.
Source commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; CUDA userspace 13.0.2.
The recipe adds Ray 2.55.1 and the official [benchmark extra requirements](https://github.com/vllm-project/vllm/blob/v0.34.0/setup.py), constraining every
base package and asserting that no existing distribution changed. This avoids
repeating the 0.33 custom-JSONL failure from absent pandas. Native R595 driver
injection with `--nv`, compatibility mode off, no compatibility preload.

## Saved Hopper issue

[PR #64893](https://github.com/vllm-project/vllm/pull/64893) is **open, no longer
draft, not merged**, checked through the GitHub API on November 17. It is not
part of stock 0.34. Its description has changed since the November 2 notes:
it now uses the stock DSpark drafter, depends on no open PR, and moves the
previous Hopper drafter/fused-indexer work to followups. Current upstream
H200 TP4 ABBA results report about 1.58x C1 and 1.18x C16 ITL improvement,
with about 1.04 GiB less KV cache per GPU. These are upstream results, not MN5
H100 measurements. Our TP8 across two nodes is outside that validation.
Do not enable `decode_backend=latency_specialized` or backport this PR into the
stock image. Four 64GB H100s have not been shown to fit this checkpoint/layout.

The other watched [PP KV-cache fix #63617](https://github.com/vllm-project/vllm/pull/63617)
is also still open/unmerged. MRV1 removal does not certify PP2/DSpark correctness.
Keep old 0.31 patches confined to their old image and checkpoint profiles.

## Changes actually new since our 0.33 image

Official API comparisons verify the merged commits below are ancestors of the
0.34 release tag and are not ancestors of 0.33; raw metadata, descriptions and
comparison statuses are saved in `benchmarks/vllm-0.34.0/2026-11-17/upstream.json`.
Release overview: [v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0).

| Change | Relevance and limits |
| --- | --- |
| [#63540](https://github.com/vllm-project/vllm/pull/63540): four heads/program for inverse RoPE + FP8 quantization | Direct H100 kernel measurement: 631 to 293 microseconds at 16K tokens/32 heads, 2.15x. End-to-end prefill gains were measured on B200, not our Flash-1017 TP8 setup. Near-decode sizes can be slightly slower. |
| [#59131](https://github.com/vllm-project/vllm/pull/59131): gather compressed KV once per source group | V4.1 Flash prefill reduces 38 gathers to four caches per step. Upstream B200/long-prefix observations; quantify MN5 TTFT separately from decode. |
| [#63155](https://github.com/vllm-project/vllm/pull/63155): shared decoder replay graph pool | Potential memory headroom; the 15.52 to 9.88 GiB/rank figure is GB200 DP4 prefill, not an H100 memory guarantee. |
| [#63996](https://github.com/vllm-project/vllm/pull/63996): mHC/DSpark buffer reuse | Upstream reports two 256 MiB savings at an 8192-token prefill setup. Our 4096 budget need not save the same amount. |
| [#62359](https://github.com/vllm-project/vllm/pull/62359): Engram host-NUMA cuMem sharing | Targets node-local DP sharing; current DeepSeek TP8/EP has DP1. No DP benefit is assumed for the retained layout. |
| [#64760](https://github.com/vllm-project/vllm/pull/64760): FP8 MoE sorted-A TMA | Full GLM-5.3 upstream H200 throughput gain, not a measured H100 result. Test its selected backend before assuming this kernel executes. |
| [#61258](https://github.com/vllm-project/vllm/pull/61258): best-effort NUMA binding | Upstream validation concerns local multiprocessing/PCP. Do not assume equivalent behavior or gains under our Ray executor. |

## Upgrade behavior that needs explicit checks

The finished image advertises `--disable-prefix-caching` and
`--disable-extensible-kv-cache`. The new trial files use these checked spellings,
rather than copying the release note's `--no-enable-*` examples. The 0.33
control retains its own version-specific flags.

- Model Runner V2 is now the only GPU runner. `VLLM_USE_V2_MODEL_RUNNER=0`
  fails. Current selected 0.33 profiles do not set that override. Do not confuse
  this with `VLLM_USE_RUST_FRONTEND`, which selects the API frontend.
- General default cache block size changes from 16 to 64. Model backends can
  select their own sizes. The Llama comparison pins 16; GLM sparse MLA/indexer
  previously selected 64 and its trial pins 64. DeepSeek keeps backend selection;
  record its effective block sizes and flag any change in comparisons.
- Extensible KV cache is enabled by default and sizes physical cache pages after
  graph capture/warmup. An explicit memory fraction **does not disable it** in
  the [versioned cache implementation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py). At the same fraction the cache may be
  smaller because measured overhead is accounted for. Baseline overrides use
  `--disable-extensible-kv-cache`; a separate candidate enables it at the
  existing 0.9 cap. A later 1.0-cap experiment would be another change, not an
  automatic upgrade. Record capacity, memory peaks, TTFT and TPOT.
- `huggingface_hub >= 2`, `tokenizers >= 0.23.3` and the upstream inference stack
  must remain coherent. Do not inject the old pandas/PYTHONPATH bundle into the
  new image. Run custom-JSONL loader, CLI-option, Ray-worker and dependency checks.
- Preserve explicit Marlin for Flash-1017: our matched 0.33 Humming trial lost
  at C1/C4/C16. This release does not establish that the backend preference flips.

## Trial configurations and gates

Trial overrides are in `vec_inf/config/marenostrum5/trials/vllm-0.34.0/`:
`deepseek-1017-marlin.yaml`, `deepseek-1017-extensible-kv.yaml`, `llama-3b.yaml`
and `glm-5.3.yaml`. They are opt-in and do not replace verified serving profiles.
Their Slurm time caps are ceilings, not authorization for every listed run.

1. Finish immutable image build, `singularity test`, package/runtime assertions,
   official custom-JSONL loader, CPU Ray worker and full serve/benchmark help.
2. Transfer to a temporary MN5 filename, verify SHA256, then rename to the new
   versioned destination without replacing any existing image.
3. One-GPU `acc_debug` smoke: at most eight minutes (0.1334 GPU-hours). Check
   driver-library origins, GPU matrix operation and a small eager model answer.
   This does not validate DeepSeek optimized kernels or multinode Ray.
4. If the experiment budget permits, run the saved 0.33 Marlin control and 0.34
   Marlin sequentially on the same Flash-1017 checkpoint, same suite/corpus,
   TP8/EP, greedy DSpark3, thinking off, cache off, 262K context, 4096 batch
   tokens and 16 sequences. Each has a 50-minute ceiling: at most 13.3334
   GPU-hours together, plus the smoke. Do not auto-retry failures. Reuse the
   canonical suite at `benchmarks/deepseek-v4.1-flash-1017/2026-11-02/suite.yaml`,
   fingerprint `d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`.
5. Evaluate C1 latency, C4/C16 throughput, long-generation variability, 32K TTFT,
   262K C1 capacity, draft acceptance and response correctness separately.
   Image-stack changes are not an isolated vLLM-code change. Different observed
   token lengths or cache behavior invalidate an otherwise apparently matched
   claim. Prefix-enabled serving/tool correctness needs its own validation.
6. Only promote each model/image combination after relevant GPU validation and
   evidence in its model notes. Leave unvalidated models pinned to their known
   image. Extensible KV, Humming and specialized decode are separate decisions.

User decision: **prepare validation files; do not submit GPU jobs**. No new GPU
job is submitted, no automatic controller/retry is installed, and historical
campaign budgets are not reused. The staged eight-minute smoke is a future
option and has no current submission authorization. Existing DeepSeek serving
job 49158833 was running at the initial read-only queue check and was untouched.

## Preserved first-build failure

The first build reached `%post` and failed with pip `ResolutionImpossible`:
`vllm[bench]==0.34.0` revisits the core requirement `opentelemetry-sdk>=1.45.1`,
but the official base actually installs 1.40.0. This is inherited official-image
metadata inconsistency, not an inference failure. The unsuccessful recipe and
full log are preserved as `build-attempt-1.def` / `build-attempt-1.log` in the
release evidence directory. No SIF or GPU result was produced by that attempt.

Retry: derive only requirements conditional on the `bench` extra from the
installed official vLLM wheel metadata, install those plus Ray under the full
base-package constraints, then assert no base distribution changed. This
preserves the upstream inference stack without asking pip to repair unrelated
base metadata. All base/dependency mismatches must still be reported by the
finished-image `pip check`; passing runtime checks is not a clean dependency
metadata claim. No GPU retry or allocation is involved.

## Preserved second-build check failure

Attempt two installed the additive extras successfully, then stopped at the
base-package identity assertion. The official image has duplicate distributions:
older OS metadata for PyJWT 2.7.0, cryptography 41.0.7 and six 1.16.0 alongside
active Python versions 2.15.1, 50.0.2 and 1.17.0. Iterating distributions into a
name-only dictionary picked inactive copies, while `metadata.version()` returned
the active ones. Those three packages are absent from pip's successful-install
list in this attempt; the assertion was not a valid before/after comparison.

Preserved recipe/log: `build-attempt-2.def` / `build-attempt-2.log`. The corrected
recipe snapshots effective `metadata.version()` values before installation,
then verifies both those values and every original `(name, version, location)`
distribution, including inactive duplicates, remain present afterwards. It
retains the same full pip constraints. No assertion is removed or weakened to
allow an inference-stack upgrade; no SIF/GPU result was produced by attempt two.

## Prepared files on MN5

Validation files and all four override YAMLs were copied to the isolated
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/vllm-034-preparation-20261117/`
directory (`trials/` contains the overrides). No serving checkout sync, job
submission, cancellation or current-image replacement was performed. Local
`*.local-preview.sbatch` files are resolution/syntax evidence only and must be
regenerated on MN5 by the benchmark CLI; their local user/source paths are not
remote launch instructions. The separate `validate-image.sbatch` is the prepared
standalone MN5 smoke script, still unsubmitted by explicit user instruction.

## Live storage correction — 2026-11-17

User corrected the dated assumption that OpenStack cannot see GPFS storage.
Live `findmnt` on the builder shows these **SSHFS mounts through transfer2**:
`/gpfs/projects/bsc70/hpai/storage` and `/gpfs/scratch/bsc70/hpai/storage`.
These are not the same as the separate shared image directory
`/gpfs/scratch/bsc70/singularity`. The usual route is to copy through the mounted
projects image directory, then move/copy within MN5 to the scratch destination.

An unnecessarily slow local SSH relay was stopped after the user correction;
its partial scratch files are incomplete and must never be selected as images.
The active route is now the existing writable projects directory:
`/gpfs/projects/bsc70/hpai/storage/data/heka/singularity/vllm/`.
The builder's complete original image is retained. Transfer/checksum status will
be recorded below; no GPU submission is involved.

## Finished image and CPU validation

Build attempt three completed. Image size **9,533,140,992 bytes**, SHA256
`d1b017a52b46b3a23cf7ab82e33e90d94f6cfe1e6c0e69b7872b2ee62825fb40`.
Provenance: `containers/vllm_openai_0.34.0-cu130-ray.build.json`.

Passed: finished `singularity test --cleanenv`, official custom-JSONL loading
and sample creation, OTLP gRPC exporter import, CPU Ray worker returning 42
with Torch/vLLM imported, and complete serve/bench CLI help. All serving flags
in the four locally resolved profiles (22/22/22/9 each) and 32 DeepSeek
benchmark flags are present in the new image's help. Local checks: 12 existing
submission/config tests passed, all four overrides resolve, and generated shell
previews plus the standalone GPU smoke pass shell syntax checks. The previews
remain local-only evidence, not ready-to-submit remote allocations.

Runtime: vLLM 0.34.0, Ray 2.55.1, Torch **2.14.0+cu130** (distribution metadata
says 2.14.0), CUDA 13.0, Triton 3.8.0, FlashInfer 0.7.3, Humming 0.1.19,
Transformers 5.22.2, huggingface-hub 2.4.0, tokenizers 0.23.3,
pandas 3.1.1, datasets 5.2.0. Every effective base package version and all
original distribution copies, including inactive OS metadata, were preserved.
The image contains stable-LibTorch CUDA/MoE extensions, FlashMLA, FlashAttention,
and bundled DeepGEMM extensions. The CPU builder warns that legacy `vllm._C`
cannot import; no GPU kernel execution is certified by these CPU checks.

`pip check` returns **1**, with five inherited metadata conflicts: Torch asks
for NCCL 2.30.7 but the official base has 2.31.2; the OTLP common exporter asks
for SDK ~1.45.2 but the base has 1.40.0; vLLM's API/exporter/SDK requirements
are >=1.45.1 but the base installs 1.40.0 for all three. These are preserved,
not presented as a clean dependency graph. Importing the OTLP exporter passed;
tracing deployment and GPU behavior remain unvalidated.

The initial external-validator invocation used a relative script path, which
Singularity resolved under `/root`; that harness failure is preserved in
`validation-runtime.attempt-1.log`. An explicit readonly validation-script bind
fixed the harness; the SIF was not changed or rebuilt for that correction.
Detailed stdout/help/dependency evidence is saved in the release benchmark
directory. No model inference or benchmarks ran on the CPU builder/login nodes,
and no GPU allocation was submitted. No throughput gain or catalog promotion
is claimed.

## Final transfer result

The projects-stage and final scratch checksums both match the builder SHA256.
Final image: `/gpfs/scratch/bsc70/singularity/vllm_openai_0.34.0-cu130-ray.sif`,
9,533,140,992 bytes, mode 755. Evidence: `mn5-image-verification.log` in the
release evidence directory and `mn5_transfer` in the build provenance JSON.
The projects copy completed, but SSHFS could not preserve the source permission
metadata; that warning is saved in `transfer-projects.log`. MN5 independently
verified the full file data, set scratch mode 755 and published the final name
without overwriting any existing image. Incomplete scratch relay copies and
the temporary projects staging file were then removed; the builder SIF remains.

All four CLI-corrected override YAMLs and the standalone unsubmitted smoke file
are staged in the isolated MN5 preparation directory. The verified serving
catalog, default image and active serving jobs remain unchanged. **No GPU
jobs were submitted**, as requested. DeepSeek throughput, capacity/correctness,
extensible-KV performance and multinode runtime validation are deferred.

## Subsequent direct DeepSeek validation authorization

The user subsequently requested running the previous DeepSeek benchmark on the
new image. A separately proposed smoke was unnecessary for that request and was
cancelled while pending: job 49161612, zero elapsed/allocation. Direct benchmark
**49161891** is submitted without a smoke dependency, with the unchanged matched
suite, TP8/Marlin/DSpark3, cache off as in the historical benchmark, old KV sizing,
and a 50-minute cap. No other trial, retry or promotion is included. See the
DeepSeek model notes for the submission evidence, run directory and results
status. The earlier no-GPU state describes the completed preparation phase.

## Direct DeepSeek check failed before serving

Job **49161891** loaded the weights, then an MXFP8-linear Humming worker failed
renaming a shared-HOME temporary cubin at 16:52:42 Madrid time. The remaining
engine waited; the allocation was cancelled after 18m13s, with zero benchmark
requests. This repeats a previously recorded Humming cache failure signature;
concurrent writers are plausible, not proven. An otherwise identical node-local
cache/temp override is prepared, with no retry submitted. The model notes and
`deepseek-034-failed/` evidence preserve details, resource accounting and limits.
The image is not validated for normal DeepSeek serving by this failed attempt.

## Cache-isolated retry submitted

After the user requested the fix, direct DeepSeek benchmark **49163013** was
submitted with the two previously documented node-local Humming cache/temp
variables. All engine/workload/resource settings match failed job 49161891;
remote dry-run and both node launch commands were checked. Eight GPUs and a
50-minute cap, no separate smoke or rebuild. See the model notes and
`deepseek-034-local-cache.*` evidence for inputs and pending results. No 0.34
serving promotion is claimed before successful validation.

## Completed cache-isolated benchmark (49163013)

Slurm **COMPLETED**, exit **0:0**, elapsed **29m47s** on eight H100 GPUs:
**3.971 GPU-hours**, or **3.978** including extern cleanup. All 27 measured
cases (three repeats of nine workloads), **636 requests**, passed with zero
failures; the separate 16-request warmup passed and is excluded. The earlier
missing temporary cubin did not recur. The Ray worker step was cancelled during
normal final cleanup after the final case; parent/batch and benchmark completed.

Three-repeat median output tokens/s versus 0.33 Marlin job **48458878**:

| Workload | 0.33 | 0.34 | Change |
| --- | ---: | ---: | ---: |
| Tasks C1 | 166.23 | 166.65 | +0.25% |
| Tasks C4 | 406.50 | 408.60 | +0.52% |
| Tasks C16 | 851.43 | 810.83 | −4.77% |
| Fixed 1028 input / 512 output, C1 | 149.57 | 140.80 | −5.86% |
| Fixed 1028 input / 512 output, C4 | 377.29 | 362.77 | −3.85% |
| Fixed 1028 input / 512 output, C16 | 855.37 | 854.73 | −0.07% |
| Long generation, 8192 output, C1 | 241.90 | 260.59 | +7.73% |
| Long input, 32K, C1 | 115.51 | 103.58 | −10.32% |
| Capacity, 261892 input / 128 output | 9.74 | 9.77 | +0.30% |

Long-input TTFT is essentially unchanged: **1400.87 → 1390.56 ms** at 32K,
**12178.77 → 12033.89 ms** at 262K. The 32K throughput difference is largely
decode-side and repeats overlap (0.33: 102.71–119.68, 0.34: 103.54–112.06 tok/s).
Long-generation repeat ranges do not overlap in this pair of allocations
(240.57–244.14 versus 260.25–265.34 tok/s), with DSpark acceptance increasing
76.33% → 83.96%; this observation does not isolate a particular kernel's effect.

Suite, runner SHA256, corpus SHA256, checkpoint metadata/revision, seeds and
actual fixed-case token lengths match. Both startup logs report KV LCM block
size **64** and `fp8_ds_mla`; the 0.34 global block default did not change this
model's effective block size. These are historical allocations on November 3
and 17, not interleaved controls. Image libraries, official benchmark client,
V2 runner and cache location differ; task outputs use natural EOS and vary.
A cold Triton `_block_scores_kernel` JIT warning occurred during inference with
the unchanged warmup. Do not attribute differences solely to vLLM or call this
a broad quality/tool/retrieval evaluation. Prefix caching and extensible KV were
off, so this does not validate their serving behavior or performance.

**Decision:** keep verified 0.33 serving defaults. The 0.34 image is available
and the cache-isolated DeepSeek override is reproducibly benchmarked; retain it
as an opt-in trial. No further allocation or model promotion. Failed job
49161891 remains archived. Total for these two allocated attempts is **6.400
GPU-hours**, or **6.453** conservatively including both extern steps; cancelled
pending smoke 49161612 consumed zero.

Evidence under `benchmarks/vllm-0.34.0/2026-11-17/`:
`deepseek-034-local-cache.results.json`, full frozen run and official raw results
in `deepseek-034-local-cache-run/`, final accounting in
`deepseek-034-local-cache.completion.txt`, and
`control-48458878-startup-excerpt.txt`. `comparison-033-034.json` contains ranges,
latency/acceptance metrics, matching provenance and limitations; regenerate it
with `python benchmarks/vllm-0.34.0/2026-11-17/compare-033-034.py`.

## Remaining useful opportunities after the matched run

The completed run already used the release's automatic DeepSeek prefill,
graph-pool and DSpark buffer changes; there is no additional enable flag for
those changes. Long generation improved 7.73% in the historical comparison,
but the mixed overall result does not show that each individual optimization
helped. The H100 RoPE microbenchmark in #63540 is not an end-to-end speed claim.

Suggested future priorities, **not new allocation authorization**:

1. Test a larger prefill budget, initially **4096 → 8192**, holding other
   settings constant. The release's reduced gathers and memory overhead make
   this a plausible way to improve long-prompt processing. This is a tuning
   hypothesis; larger chunks can also worsen decode latency, so include mixed
   workloads and check TTFT/TPOT and peak memory.
2. For representative prefix-enabled serving, compare the same 0.34 setup with
   and without a small cache-aware admission window, e.g. **16**. New
   [#54625](https://github.com/vllm-project/vllm/pull/54625) favors queued requests
   with resident prefixes and requires FCFS plus prefix caching. It cannot
   help the completed cache-off suite; it needs shared prefixes and an actual
   waiting queue. Prefix caching itself was already enabled in normal 0.33
   serving, so do not attribute ordinary prefix reuse to 0.34.
3. Extensible KV remains an option for greater cache pressure/concurrency,
   not a compelling first C1/C16 speed experiment. The successful baseline
   reported **5,845,408 KV tokens / 22.30x theoretical 262K concurrency**, above
   the scheduler's 16-sequence cap; short fixed cases used little cache.
   Capacity is not proof of achievable concurrent performance. At the same
   0.9 cap extensible sizing can shrink the cache; evaluate before increasing
   the cap. Its prepared override now includes the validated node-local
   Humming cache/temp mitigation, and differs from the working baseline only
   in extensible-KV flags. This mode itself remains untested.

Do not repeat previously unfavorable DSpark5/adaptive or Humming settings
merely because the release mentions them. Engram sharing across DP ranks does
not benefit current DP1. The Hopper specialized-decode PR #64893 was rechecked
and remains open; its H200 TP4 results are not shipped in stock 0.34 and do not
validate MN5 H100 TP8. No serving catalog change or GPU submission accompanies
this review.

### Authorized next trial: 8192-token prefill — 49171959

The user subsequently authorized the first candidate above. Direct benchmark
**49171959** was submitted on November 17 with only the prefill budget changed
from **4096 to 8192**, using successful 0.34 job 49163013 as the comparison.
Same suite, checkpoint, cache fix and other engine settings, two nodes/eight
H100s, 50-minute cap (**6.667 GPU-hours maximum**); no separate smoke or further
variant. Results pending. Main verified serving configuration remains 0.33.
See [model notes](deepseek-v4.1-notes.md#larger-prefill-budget-trial-submitted-49171959)
for provenance, evidence paths and the suite's mixed-workload limitations.

### Completed 8192-token trial — 49171959

All 636 measured requests and 16 warmups passed, Slurm `COMPLETED` / exit `0:0`,
30m44s (**4.098 GPU-hours**, **4.102** with extern cleanup). Three-repeat median
TTFT improved **1390.56 → 1227.67 ms** at 32K (**−11.71%**) and
**12033.89 → 10499.42 ms** at 262K (**−12.75%**), consistently across repeats.
Fixed C1/C4/C16 output throughput changed **+5.33% / +4.26% / −0.28%**;
long generation **−1.68%**. Short C1 inputs fit both budgets, and acceptance
varies; do not attribute all decode differences to larger prefill chunks.

Startup profiler reports peak activation **2.70 → 3.84 GiB**, available KV
**15.02 → 13.75 GiB**, token capacity **5,845,408 → 4,021,504**, and theoretical
262K concurrency **22.30x → 15.34x**. Concurrent maximum-length capacity and
sustained mixed-arrival latency remain untested. Retain 8192 as the preferred
opt-in 0.34 long-prompt trial; verified serving stays on 0.33. No further job.
Full evidence/limitations are in the model notes and
`benchmarks/vllm-0.34.0/2026-11-17/comparison-prefill4096-8192.json`;
`compare-prefill-budget.py` regenerates the comparison and checks raw results.
