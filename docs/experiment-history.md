# Serving experiment history

This is a dated research record, preserving measured results, failures and image
provenance. Commands and model names describe the configuration at the time of
each experiment; they are not onboarding instructions or current serving defaults.
Use [configuration](configuration.md) for current settings and the model notes for
retained decisions. Reproduce trials through explicit experimental profiles or
benchmark overrides, within a Slurm compute allocation.

**V4.1 serving default (2026-10-16):** `DeepSeek-V4.1-Flash` now resolves
to the measured `DeepSeek-V4.1-Flash-TP8-DSpark3-Atomic` configuration:
two nodes/eight GPUs, TP8/PP1, three-token greedy DSpark, Marlin atomic
reduction enabled, Adaptive disabled, a 4096-token prefill budget, and
262,144-token context. Both names use the same checkpoint, Ray SIF, and
source overrides. The original four-node TP8/PP2 no-speculation setup is
retained as `DeepSeek-V4.1-Flash-PP2-Control`; other comparison profiles
retain their settings. After syncing, the standard launch name uses the
preferred tested settings:

```bash
uv run vec-inf-mn5 sync
uv run vec-inf-mn5 launch DeepSeek-V4.1-Flash
```

## vLLM 0.33.0 image build (2026-11-02)

The skill's OpenStack helper built
`openstack:/home/ubuntu/kike_dir/vllm_openai_0.33.0-cu130-ray.sif`:
**9,084,981,248 bytes**, SHA256
`a91798e43e96935e8f982d297cf62fa7a7d939565b9e76a23b5c87a346a2b94a`.
The user transferred the image to
`/gpfs/scratch/bsc70/singularity/vllm_openai_0.33.0-cu130-ray.sif`; its SHA256
was verified on MN5 on 2026-11-02. On **2026-11-05**, at the user's request,
`DeepSeek-V4.1-Flash-1017` adopted this image with **explicit Marlin** as its
normal launch profile. It keeps TP8/EP, DSpark3, 262144 context and serving
prefix caching; the old 0.31 source-file mounts are removed. The performance
evidence and limitations are below and in `docs/deepseek-v4.1-notes.md`.

Recipe: `containers/vllm_openai_0.33.0-cu130-ray.def`; provenance:
`containers/vllm_openai_0.33.0-cu130-ray.build.json`. The official
`vllm/vllm-openai:v0.33.0` amd64 manifest is pinned to
`sha256:91ee972ab751fb7180bc71c175865e36b091686600dca783d52b2511399810b3`,
source commit `4ba787ec9959e566d3b587a796dff07673324da5`. Adds Ray 2.55.1 with
all existing package versions constrained; retains native R595/`--nv` policy,
compatibility mode disabled, and no source-file overrides.

Finished-SIF checks passed: privileged `singularity test --cleanenv`, package
and CUDA-environment assertions, a CPU Ray worker importing Torch/vLLM and
returning a result, and full serve/bench CLI help with CPU platform selection.
The configured serving/benchmark flags were present. Embedded versions:
vLLM 0.33.0, Torch 2.14.0+cu130, Triton 3.8.0, FlashInfer 0.7.2.post1,
Humming 0.1.19, Transformers 5.20.2 and Python 3.12.3. The helper unmounted its
temporary filesystem after building. Build/validation logs remain in the
explicit builder directory.

`pip check` reports two inherited base-image mismatches: Torch metadata asks
for NCCL 2.30.7 while upstream explicitly overrides it to 2.31.2 in
`/etc/uv-overrides.txt`; `opentelemetry-exporter-otlp-common` 0.66b2 asks for
SDK ~1.45.2 while the base has 1.40.0. Neither package was installed/replaced by
the Ray addition. Preserve upstream's inference stack; record the OpenTelemetry
metadata issue rather than claiming a clean dependency check. The standard
OTLP gRPC exporter import passed, which does not validate a tracing deployment.

The direct DeepSeek validation job **48404373** subsequently loaded the model
and passed all 16 warmup requests on two MN5 nodes, but the first custom
benchmark failed because the immutable image lacks optional `pandas`. No valid
measured performance result was produced. A small readonly dependency bundle
is recorded in the DeepSeek notes and trial override; the SIF stays unchanged.
Future builds should add constrained `vllm[bench]` extras and test a custom
JSONL load as well as CLI help. The benchmark runner now rejects this missing
dependency before model startup.

The pandas-fixed retry **48458878** completed on 2026-11-03: 636 measured
requests plus 16 warmups, zero failures, all 28 official JSON outputs checked.
It validated TP8/EP performance and 262020-token C1 capacity. Fixed 1028-input /
512-output C1/C4/C16 medians were 149.57/377.29/855.37 output tok/s;
8192-output C1 was 241.90. Full metrics, response arithmetic errors and comparison
limitations are in `docs/deepseek-v4.1-notes.md`. This is performance/capacity
validation, not full model-quality certification; the verified serving catalog
was not promoted automatically.

The subsequent matched 0.31 control **48460944** also completed (636 measured
requests, zero failures). Compared with 0.33 job 48458878, 0.33's fixed-output
C1/C4/C16 gain is **+6.0%/+2.7%/+6.1%**, superseding the larger historical
estimate. Long-input TTFT improved about 46–51%; the 8192-output generation
median fell 9.6%, with overlapping run ranges. Arithmetic spot-check results
were effectively identical (202/360 vs 203/360 correct groups; neither image
passed all groups in any of 72 responses). See the model notes and
`comparison-031-033.json` for details/limitations. The subsequent Humming
comparison is recorded below.

Humming trial **48563953** also completed (636 measured requests, zero
failures). Against 0.33 Marlin, Humming lost 9.5%/1.6%/5.3% at fixed-output
C1/C4/C16 and 7.6%/3.2%/4.2% on task prompts. Its extra prefill improvement
(~9–10% lower TTFT) came with slower decode; long-generation results varied
118–278 tok/s alongside large acceptance changes. Keep **explicit Marlin** as
the preferred backend for this H100/TP8 profile. The three planned configurations
are measured; the model notes and `comparison-marlin-humming.json` preserve
all tradeoffs, quality limitations and evidence. No further tuning allocation
or serving catalog change was made during result review.

The user subsequently requested promotion of **0.33 + Marlin** to normal
launching for **Flash-1017**. `models.yaml` now selects that image/backend,
retains prefix caching explicitly for serving, and drops the incompatible
0.31 Python patch mounts. Benchmark-only pandas mounts stay in trial overrides.
The other `DeepSeek-V4.1-Flash` checkpoint retains its own 0.31 profile. Local
serving/benchmark resolver and script checks passed (61 tests plus shell syntax).
The measured cache-off performance/capacity results do not claim a fresh
prefix-cache-enabled serving or tool/retrieval evaluation; no new allocation
was launched for this configuration update.

## vLLM 0.32.0 candidates (2026-10-19)

The reviewed recipe `containers/vllm_openai_0.32.0-cu130-ray.def` uses the
official v0.32.0 CUDA 13.0 linux/amd64 image, pinned to manifest digest
`sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9`.
It adds `ray[default]==2.55.1` with the existing package versions constrained,
and retains the native R595/`--nv` policy. It does not replace the upstream
Torch, FlashInfer, DeepGEMM, or Humming packages.

Build with the `mn5-vllm-singularity` skill's `build_on_openstack.sh` wrapper,
using the project recipe and explicit `--remote-host openstack
--remote-dir /home/ubuntu/kike_dir`. Expected builder artifact:
`openstack:/home/ubuntu/kike_dir/vllm_openai_0.32.0-cu130-ray.sif`.
The wrapper also saves `singularity-build-vllm_openai_0.32.0-cu130-ray.log`
there. The configured MN5 destination, after a separate transfer, is
`/gpfs/scratch/bsc70/singularity/vllm_openai_0.32.0-cu130-ray.sif`.
Building on OpenStack does not put the file on GPFS.

The 2026-10-19 build completed: **8,558,608,384 bytes**, SHA256
`4f365ff25a832b0b8596bf0e2430180e1706094226dd16d9d7eb3ff3915a99ca`.
`containers/vllm_openai_0.32.0-cu130-ray.build.json` records provenance and
validation. The finished SIF passed `singularity test --cleanenv` and a
separate CPU Ray worker task using privileged execution on the builder.
Embedded versions: Python 3.12.3, vLLM 0.32.0, Ray 2.55.1,
Torch 2.13.0+cu130, Triton 3.7.1, FlashInfer 0.7.0.post1, and Humming 0.1.17.
Server help with explicit CPU platform selection confirms the configured
flags and both MoE backends. Normal GPU auto-detection cannot run on this
CPU-only builder; GPU validation remains pending on MN5.

The opt-in V4.1 profiles keep the original checkpoint, two nodes/eight H100s,
TP8/PP1, Engram CPU offload, lazy expert-filtered weight loading, three greedy
DSpark drafts with Adaptive disabled, 4096 prefill tokens, 16 sequences, and
262144 context:

| Profile | MoE backend | Reduction/GEMM setting |
| --- | --- | --- |
| `DeepSeek-V4.1-Flash-v0.32-Marlin` | Explicit Marlin | Atomic reduction enabled |
| `DeepSeek-V4.1-Flash-v0.32-MarlinLinear` | Explicit Marlin | Atomic; exclude Humming MXFP8 linear kernel |
| `DeepSeek-V4.1-Flash-v0.32-Humming` | Explicit Humming | `grouped_contiguous` |
| `DeepSeek-V4.1-Flash-v0.32-Humming-Indexed` | Explicit Humming | `indexed` |

The explicit backend matters: v0.32 prioritizes Humming on SM90, so the old
Marlin atomic environment flag alone would not preserve the measured kernel
choice. Stock v0.32 selects grouped Humming for EP; the indexed profile uses
its supported environment override. Neither Humming profile enables the
Marlin atomic flag. These are comparison candidates; the standard
`DeepSeek-V4.1-Flash` name retains the measured v0.31 DSpark3-Atomic profile.
The October 17 checkpoint alias also retains its existing configuration.

**First MN5 run (47533558):** weights loaded at 37.58 GiB/GPU, but workers
failed during profiling at 12:22:46–12:22:59 with a missing
`~/.humming/cache/<hash>/kernel_tmp.cubin` during rename. The remaining engine
kept reporting unavailable shared-memory broadcast blocks; waiting did not
recover those failed workers. Humming 0.1.17 defaults to shared HOME for both
the kernel cache and lock/temp files. An existing final `kernel.cubin` at
the failed path, successful compiler return, and missing temporary file are
consistent with concurrent writers; the exact shared-lock failure is unproven.
All v0.32 profiles now set
`HUMMING_CACHE_DIR=/tmp/vec-inf-humming-$SLURM_JOB_ID` and
`HUMMING_TMP_DIR=/tmp/vec-inf-humming-$SLURM_JOB_ID-tmp`: `/tmp` is bound from
each host, so each node's workers share a local cache protected by local locks.
No SIF rebuild or deletion of the shared cache is required; sync and relaunch.
The MoE Marlin override does not disable Humming's separate MXFP8 linear
kernels. Job **47534351** subsequently passed startup with these overrides,
including native indexer `next_n=4` without flattening, with 37.58 GiB/GPU
weights, approximately 14.69 GiB/GPU KV budget, and 0.51 GiB actual graph pool.
The API advertises 262144 context; that limit was not exercised by the tests.
Health/model listing, arithmetic, JSON sorting/sum, and an automatic multiply
tool-call round trip passed against the running endpoint.

**Retry measurements (2026-10-19):** jobs 47534351 (Marlin MoE with automatic
linear kernels), 47536303 (MarlinLinear), and 47538077 (Humming-Indexed) used
the same benchmark prompts / settings as v0.31 job 47383544, with three
512-output-token batches at each concurrency and one 8192-output-token long
generation:

| Workload | v0.31 DSpark3-Atomic | v0.32 Marlin | v0.32 MarlinLinear | v0.32 Humming-Indexed |
| --- | ---: | ---: | ---: | ---: |
| Single request, short decode tok/s | 191.9 | 168.1 | 175.7 | 176.7 |
| Four requests, aggregate tok/s | 437.9 | 457.2 | 481.5 | 451.1 |
| Sixteen requests, aggregate tok/s | 1204.0 | 1241.4 | 1223.9 | 1192.6 |
| Single long generation, decode tok/s | 181.8 | 177.8 | 176.4 | 180.3 |

Short prompts were 52 tokens with thinking enabled; the long prompt was 129
tokens with thinking disabled. Different node allocations and generation /
speculation acceptance make these indicative comparisons, rather than an
isolated version-effect measurement. The v0.31 serving default remains in place.

The old job selected `MarlinMxfp8LinearKernel` and MXFP8 BMM emulation;
v0.32 selects `HummingMxfp8LinearKernel` for ordinary MXFP8 linear layers.
The new `DeepSeek-V4.1-Flash-v0.32-MarlinLinear` comparison profile disables
only `HummingMxfp8LinearKernel` via `VLLM_DISABLED_KERNELS`, retaining the
automatic BMM fallback. A broad `--linear-backend=marlin` override would also
filter the BMM candidates, which do not include Marlin. Job 47536303 verified
Marlin linear and MoE kernels, retained BMM emulation, native indexer
`next_n=4`, 37.53 GiB/GPU weights, 14.75 GiB/GPU KV budget, and a 0.55 GiB
actual graph pool. The first three single-request samples ranged from
174.3 to 213.8 decode tok/s, so the short-request median is noisy. C4 improved
in these samples; C16 and long generation did not improve over the first
v0.32 run. These results do not establish an across-workload winner.
An additional nine-request C1 check on MarlinLinear returned 172.3 median
decode tok/s (range 154.1–207.1), 173.7 aggregate tok/s, and 45 ms median
TTFT. Its arithmetic, JSON sorting/sum, automatic multiply tool round trip,
and post-benchmark health checks passed. The C4 gain does not offset
the lack of a demonstrated single-request / long-generation improvement for
the user's combined latency and throughput goal, so the v0.31 default stays.

**Humming-Indexed startup (47538077):** the job became API-ready at 13:51:45,
13 minutes 30 seconds after allocation. It confirmed `HummingIndexedExperts`,
37.60 GiB/GPU weights, native indexer `next_n=4`, approximately 14.76 GiB/GPU
KV budget, and a 0.50 GiB actual graph pool. The first graph capture appeared
idle while Humming compiled 265 cached cubins per node. The shared-memory
broadcast warnings during this phase were transient: engine initialization
completed in 254.65 seconds without a worker exception. Its measured decode
and aggregate throughput above do not establish a reason to replace the
v0.31 serving default. The 8192-token generation completed in 45.53 seconds;
arithmetic, JSON sorting/sum, and an automatic multiply tool-call round trip
also passed. The configured 262144 context limit was not exercised.

The new profiles bind only the home directory. They do not mount v0.31's
whole-file pipeline patches into v0.32. TP8/PP1 avoids the pipeline failures
that required those patches; a future PP2 upgrade needs its own source review.

After transferring the SIF and syncing the catalog, start with:

```bash
uv run vec-inf-mn5 sync
uv run vec-inf-mn5 launch DeepSeek-V4.1-Flash-v0.32-Marlin
```

The recipe's `%test` checks Ray/vLLM/Torch/CUDA versions. OpenStack CPU checks
cannot verify H100 startup or performance. On MN5, check the selected backend,
weight/KV/graph memory, DSpark native `next_n=4` path, health, answers, and tool
calls before benchmarking C1/C4/C16 plus long generation. The v0.31 reference
was approximately 192 single-request decode tok/s, 438/1204 aggregate tok/s
at C4/C16, and 182 tok/s for an 8192-token generation. Its 262144 setting is
the configured context limit; those speed tests did not use 262K input tokens.

Relevant tagged sources:

- [v0.32.0 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.32.0).
- [MXFP4 backend selection](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/oracle/mxfp4.py).
- [Humming GEMM override and EP default](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py).
- [Hopper native speculative indexer widths](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/utils/deep_gemm.py).

## vLLM 0.31.0 migration (2026-10-07)

The five profiles previously on 0.30.0 now use vLLM 0.31.0.
`DeepSeek-V4-Flash-0731`, `NVIDIA-Nemotron-3-Super-120B-A12B-FP8`,
`Qwen3.8-27B`, and `Qwen3.8-27B-Latency` select
`/gpfs/scratch/bsc70/singularity/vllm_openai_0.31.0-cu130.sif`.
`DeepSeek-V4.1-Flash` uses the Ray-enabled derivative described below.
The four other migrated profiles retain their comparison context, parallelism,
batching, KV precision, and speculation settings. V4.1's serving default is
the tuned configuration described above. The hybrid profiles use
`compilation_configs/hybrid_multi_seq_v031.yaml`, retaining automatic async
scheduling and FULL_AND_PIECEWISE graphs. Older image pins and the shared
0.18.0 default retain their existing configs.

**Multinode correction (2026-10-15):** `DeepSeek-V4.1-Flash` selects
`vllm_openai_0.31.0-cu130-ray.sif`. The stock SIF above has no Ray executable
or Python module; job 47336111 stopped at `ray: command not found` before
loading the model. The reviewed derivative
`containers/vllm_openai_0.31.0-cu130-ray.def` adds `ray[default]==2.55.1`,
constraining all packages already in the image to preserve the CUDA stack.
Its build tests check Ray, vLLM, Torch, and CUDA versions. The old SIF remains
available for comparison; it cannot run this Ray-based multinode profile.
The corrected SIF was built on OpenStack and passed a CPU-only Ray worker
smoke test. It was subsequently deployed on MN5: job 47350937 started Ray
and loaded model weights, then encountered the pipeline-input bug below.

The launcher now reports a missing Ray executable explicitly and stops
waiting when the head process fails, rather than consuming the two-minute
head-readiness timeout. Successful end-to-end serving still needs validation.

**Engram topology correction (job 47337347, 2026-10-15):** the Ray-enabled
image started the cluster, but model construction failed with
`Engram sharding leaves ranks without hash heads: 24 heads over 16 shards`.
The catalog now uses `--tensor-parallel-size 8 --pipeline-parallel-size 2`
on the same four nodes (16 GPUs). With the installed ceiling-based head
partition, TP16 gives two hash heads per shard and leaves the last ranks
empty; TP8 gives three heads to every rank. Engram sharding follows TP,
not PP. The model's tagged
[Engram implementation](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v41/common/engram.py)
enforces this assertion, and its
[decoder implementation](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v41/nvidia/model.py)
implements pipeline stages and intermediate tensors. Checking only the 64
attention heads and 384 experts was insufficient. The TP16 sizing statements
in the historical 0.30 migration below are superseded by this correction.

The reported Ray actor-handle errors followed the Engram assertion during
cleanup. No image rebuild is required for this topology change. Resource and
Engram partition checks do not establish GPU startup, memory capacity, or
serving correctness for TP8/PP2; those remain to be tested in an allocation.

**Collective initialization stall (job 47337762, 2026-10-15):** the TP8/PP2
run stopped making log progress at 16:42 and failed after 32m57s. A live
probe found all 16 GPUs at 0% utilization and roughly 1.3 GiB used each;
weight loading and memory profiling had not begun. Nonblocking worker stack
dumps placed a stage-0 worker in PyTorch symmetric-memory `rendezvous`, called
from `SymmMemCommunicator.__init__`; a stage-1 worker was waiting to create a
later process group. The final exception reported a 1800000 ms distributed
timeout and an all-reduce initialization barrier failure.

The local profile now sets `VLLM_ALLREDUCE_USE_SYMM_MEM=0` and
`VLLM_ALLREDUCE_USE_FLASHINFER=0` to bypass the optional communicator
initializers and establish a standard NCCL baseline. These are separate
controls from `--disable-custom-all-reduce`, verified in the installed
`cuda_communicator.py` and `envs.py`. The change requires no new SIF. It is a
targeted workaround based on captured stacks; a subsequent allocation must
still confirm successful communicator initialization and model startup.

**Pipeline token IDs (job 47350937, 2026-10-15):** the collective workaround
allowed weight loading to complete. The job failed after 18m49s during
stage-1 memory profiling, with
`ValueError: DeepSeek V4 vision MoE routing requires input_ids.` The
`ActorHandleNotFoundError` messages followed during Ray shutdown.
The V4.1 wrapper declares `requires_raw_input_tokens = True`, but the tagged
[V2 runner](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/worker/gpu/model_runner.py)
unconditionally clears `input_ids` for non-first pipeline ranks. Skipping
the vision encoder with `--language-model-only` does not remove the decoder
router's need for token IDs.

The local profile now bind-mounts version-specific runner and graph-capture
overrides from `patches/vllm-0.31.0/pp-raw-input-ids/`. Both input paths need
the guard: the separate CUDA-graph helper also clears token IDs on later PP
ranks. The guards retain the locally prepared token IDs for models declaring
that requirement during profiling, execution, and graph capture;
ordinary models still receive `None`. Hidden-state transport and removal of
input embeddings on later stages retain their original behavior. This is a
local workaround, not an upstream backport. The patch README records the
original source and image hashes; `runner.patch` shows the minimal change.
Sync the patch directory alongside the YAML to
`$HOME/repos/vector-inference-mn5/patches/vllm-0.31.0/pp-raw-input-ids` on MN5.
The existing image can then use both read-only file binds without a rebuild.

These edits concern the same V2 startup/capture machinery as the old v0.26
`de6ec294` backport, but fix a different error. That upstream
[DSA graph fix](https://github.com/vllm-project/vllm/commit/de6ec294ef07)
corrected request/token padding and is already present in v0.31. It did not
preserve raw token IDs across PP stages. The historical DeepGEMM 2.5 overlay
for v0.27.1 addressed `fp8_einsum` illegal memory accesses. Reusing either
old override would not address this failure and could replace newer code.

CPU regression checks cover both input paths, first and later stages, and
models with and without the raw-token requirement. Full GPU startup, graph capture, ordinary
chat, streaming, and repeated-token decode remain unvalidated with the
override. Neither loader tuning nor disabling CUDA graphs addresses the
observed unconditional loss of token IDs during memory profiling. TP4/PP4
would also need this pipeline fix; changing the number of pipeline stages
alone does not resolve it.

**Projected cache groups (job 47352126, 2026-10-15):** the saved launch
selected both raw-token overrides and the selective loader settings. The
job passed memory profiling, then failed after 7m16s in
`allocate_kv_cache` with `StopIteration` while looking up the local group
for a cache tensor. This matches upstream
[issue #54711](https://github.com/vllm-project/vllm/issues/54711): an empty
projected uniform cache group still carries its global per-layer spec map,
and the planner emits tensors for layers belonging to another pipeline
stage. The allocator cannot find those names among the local groups.

The local profile adds a third read-only file bind from
`patches/vllm-0.31.0/pp-kv-cache-groups/`, adapting the correction proposed in
[PR #54793](https://github.com/vllm-project/vllm/pull/54793), still open when
checked on 2026-10-15. It filters uniform specs by `group.layer_names` while
retaining empty groups and their global identities. It does not discard
local cache tensors or suppress allocator errors. Sync this directory along
with the raw-token overrides and YAML; the existing SIF can be reused.

The included CPU validator ran in the stock deployed image with real vLLM
specs and the allocator: the original code reproduced `StopIteration`, and
the corrected planner allocated successfully for empty/partial projected
groups and ordinary/all-local controls. Final GPU cache allocation, graph
capture, and serving with all three overrides remain to be validated.

Header-only inventory of the deployed checkpoint on 2026-10-15 gives the
following weight-storage budget for the 64 GB H100 nodes:

| Allocation | Stored tensor size |
| --- | --- |
| Pipeline stage 0, excluding offloaded Engram tables | 139.21 GiB, about 17.40 GiB per TP rank |
| Pipeline stage 1 | 138.90 GiB, about 17.36 GiB per TP rank |
| Engram weights and scales, both on stage 0 | 188.83 GiB of host storage, about 94.42 GiB per first-stage node |

These figures exclude the unloaded vision tower and draft layers. Dividing
stored tensors by TP is an estimate: replicated parameters, repacking,
expanded scales, loading peaks, KV caches, activations, workspaces, and graphs
add memory. The jobs selected Marlin MXFP8 dense and MXFP4 MoE kernels
and packed `fp8_ds_mla` KV. Job 47350937 reported model-loading allocations
of 18.45 GiB per stage-0 GPU and 18.13 GiB per stage-1 GPU. Weight loading
took about 726–810 seconds across the reported workers. Stage 0 reported
34.52 GiB available for KV, but stage 1 failed during profiling, so there is
no complete cache-capacity result from that job. Job 47352126 subsequently
reported 34.52 GiB and 34.27 GiB available for KV on stages 0 and 1. Its
planner printed a 10,397,036-token pool, but actual cache allocation failed,
so that estimate does not prove usable capacity or 262144-token serving.
The GPU weight
budget looks viable on 16x64 GB with CPU Engram offload; host-memory limits
and runtime headroom still need checking during the next allocation.

### Image recipe and local build

A SIF was built successfully on the authorized OpenStack builder on
2026-10-15 using the skill's `build_on_openstack.sh` workflow. CPU-side import
checks confirmed vLLM 0.31.0, Torch 2.13.0+cu130, CUDA userspace 13.0, and
disabled CUDA compatibility mode. A SHA-256 sidecar is stored beside the SIF.
MN5 transfer and GPU validation remain pending. The prepared
definition, `containers/vllm_openai_0.31.0-cu130.def`, uses the skill's
`vllm_openai` family, project source token `0.30.0-cu130`, and new recipe token
`0.31.0-cu130`. The upstream Docker tag is **`v0.31.0`**, which is CUDA 13.0;
`cu130` is our local filename suffix. Upstream publishes a separate
`v0.31.0-cu129` image. See the
[release artifacts](https://github.com/vllm-project/vllm/releases/tag/v0.31.0).

From the project root, when ready:

```bash
mkdir -p build/apptainer-tmp build/apptainer-cache
APPTAINER_TMPDIR="$PWD/build/apptainer-tmp" \
APPTAINER_CACHEDIR="$PWD/build/apptainer-cache" \
apptainer build --arch amd64 --mksquashfs-args '-processors 4 -mem 1G' \
  build/vllm_openai_0.31.0-cu130.sif \
  containers/vllm_openai_0.31.0-cu130.def
```

Use disk space sufficient for the uncompressed image. The recipe preserves
the official dependency stack and the R595/native `--nv` policy:
`VLLM_ENABLE_CUDA_COMPATIBILITY=0`, no compatibility path or `LD_PRELOAD`.
The new tag is not digest-pinned; its digest labels are explicitly unverified.
Validate on an allocated MN5 GPU node before transferring into the catalog's
destination above. The old 0.30 definition remains available.

The [tagged CUDA requirements](https://github.com/vllm-project/vllm/blob/v0.31.0/requirements/cuda.txt)
pin Torch 2.13.0 and FlashInfer 0.7.0.post1 and require torchcodec >=0.14.
These belong to the upstream image. The project's legacy local `vllm` extra
still pins torchcodec <0.10, so it is not an installation recipe for this
release; use the prepared official-image definition for this migration.

### Performance options for MN5 H100

**Serving and decode baseline (2026-10-16):** job 47352564 passed startup
with all three source overrides and ended at its two-hour Slurm time limit.
Job 47369255 also passed startup; its health endpoint returned HTTP 200,
and a streamed chat request for `17 * 19` returned `323` with a normal stop.
That short smoke test used 21 completion tokens, including 18 reasoning
tokens, and took 406 ms end to end with first generated text at 183 ms.
It is not a sustained throughput benchmark.

Later logs from job 47369255 reported 89.5–89.8 generation tokens/s over
several successive ten-second windows with one request active. A window
overlapping multiple requests reported 172.4 aggregate tokens/s; the active
request count is a snapshot, not the average concurrency over that window.
KV-cache utilization of 0.1% describes cache capacity occupied, not GPU
compute utilization. These numbers do not identify the Rust frontend as a
bottleneck. Compare per-request decode latency and aggregate throughput
using the same prompt, generation length, reasoning mode, and concurrency.

The user subsequently identified the earlier, roughly twice-as-fast run as
V4 Flash with DSpark, rather than this V4.1 checkpoint. The retained V4 Flash
DSpark profiles use TP4 on one four-GPU node and up to seven draft tokens.
The current V4.1 control uses TP8/PP2 across four nodes with speculation off
and CPU Engram tables. That observation is not evidence of a version-only
regression on the same checkpoint. The historical V4.1 job 46421255 used
the 0.30 image and TP16, but failed before container startup because its
checkpoint mount source was missing; it supplies no speed baseline.

**V4.1 DSpark requires a different topology in this image.** The target's
`DeepseekV4Model` inherits `supports_aux_hidden_states_over_pp=False` from
`EagleModelMixin` and does not override it. Runner V2 invokes the tagged
[auxiliary-state compatibility guard](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py),
which rejects DSpark with pipeline parallelism for this model. Disabling
adaptive verification alone does not remove that blocker. The existing
raw-token and cache-group overrides do not implement auxiliary-state relay.

Two opt-in profiles provide a comparison without introducing another source
patch. `DeepSeek-V4.1-Flash-TP8` uses two nodes, TP8/PP1, no speculation, and
4096 prefill tokens. `DeepSeek-V4.1-Flash-TP8-DSpark` inherits that profile
and adds five-token greedy DSpark with adaptive verification explicitly off.
Both keep CPU Engram offload and the same image, context limit, sequence
limit, cache precision selection, and source overrides. The
[official Hopper recipe](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)
uses TP8 and a 4096-token prefill budget, but its H100 validation is on 80 GB
GPUs. Both two-node profiles subsequently passed startup on MN5's 64 GB H100s:
job 47375993 loaded the control at 36.21 GiB/GPU with about 17.22 GiB/GPU
available for KV; job 47377229 loaded the target plus draft at 37.53 GiB/GPU
with about 14.8 GiB/GPU available for KV. Target and draft CUDA graph capture
completed successfully.

**Short request measurements (2026-10-16):** both profiles received the same
52-token prompt requesting integers 1 through 300, temperature zero, and a
512-token output cap. Each generated 512 reasoning tokens and hit the cap;
these tests did not validate a completed final answer.

| TP8 profile | First token | Request time | End-to-end tokens/s | Estimated decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Control, job 47375993 | 152 ms | 5.672 s | 90.3 | 92.6 |
| DSpark, job 47377229 | 308 ms | 3.561 s | 143.8 | 157.1 |

Decode is estimated as `(completion_tokens - 1) / (last_text_time - first_text_time)`;
DSpark may stream multiple tokens per event. On this short test, DSpark improved
decode about 1.70x and end-to-end output rate about 1.59x, while first-token
latency increased. These are single samples, not repeated steady-state results.

DSpark also completed batches of four and sixteen copies of that request:

| Concurrent requests | Total output tokens | Batch wall time | Aggregate tokens/s | Median request time | Median first token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 2048 | 5.326 s | 384.5 | 5.080 s | 620 ms |
| 16 | 8192 | 7.917 s | 1034.7 | 7.246 s | 161 ms |

The control was already stopped, so these batches do not establish a DSpark
speedup at concurrency four or sixteen. Repeated prompts, prefix-cache reuse,
first-use warmup, and short batches limit generalization to production traffic.
Afterward, cumulative server metrics showed 6455 accepted tokens out of 21545
drafted tokens (about 30% acceptance); those counters are not isolated by test.
No requests remained running or waiting when the metrics were read.

After syncing, launch the candidates separately for matched tests:

```bash
uv run vec-inf-mn5 launch DeepSeek-V4.1-Flash-TP8
uv run vec-inf-mn5 launch DeepSeek-V4.1-Flash-TP8-DSpark
```

The candidates each use eight GPUs, compared with the control's sixteen.
Compare single-request latency and aggregate throughput at concurrency 1,
4, and 16, recording GPU count and accepted draft length. Any result against
the four-node control combines topology and scheduling differences; the
two TP8 candidates isolate the speculation setting. A second independent
eight-GPU replica is a future way to use a sixteen-GPU budget if the TP8
candidate wins, not a measured or configured result here.

**Marlin reduction on the working DSpark profile.**
`DeepSeek-V4.1-Flash-TP8-DSpark-Atomic` inherits the same weights, SIF, all
three overrides, TP8/PP1, five-token greedy drafting, context, batching, and
Engram settings as job 47377229. Its only serving-setting change is
`VLLM_MARLIN_USE_ATOMIC_ADD=1`. The installed kernels emitted a suggestion
to test this flag. The tagged
[Marlin selector](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/layers/quantization/utils/marlin_utils.py)
restricts it to eligible small-N, large-K CUDA GEMMs; H100 supports the BF16
atomic path, but this does not promise a model-wide or twofold improvement.
It may alter reduction rounding. Check output correctness as well as speed.
Job 47381181 subsequently passed startup with this flag, and the DSpark
control keeps it unset. All four Ray workers checked on the second node
had the flag set to `1` in their actual process environment. Weights plus
draft stayed at 37.53 GiB/GPU with about 14.8 GiB/GPU available for KV.
The older `DeepSeek-V4.1-Flash-MarlinAtomic` profile remains
available for the four-node TP8/PP2 control; it does not inherit DSpark.
To repeat this candidate after syncing the repo:

```bash
uv run vec-inf-mn5 launch DeepSeek-V4.1-Flash-TP8-DSpark-Atomic
```

Compare both profiles at concurrency 1, 4, and 16, recording time to first
generated token, inter-token latency, completion token count (including
reasoning), and total completion tokens divided by wall time. Run repeated
matched requests and account for warmup, prefix-cache hits, and other active
traffic. Retain the faster profile only if the required latency and
throughput both improve; do not infer the result from one logging window.

**Atomic measurements (job 47381181, 2026-10-16):** the benchmark script
excluded one 128-token warmup and ran three batches each at concurrency
1/4/16. All 63 measured requests generated 512 completion tokens from the
same 52-token prompt, temperature zero, and thinking enabled. All streams
ended normally at the token cap; most output was reasoning. The raw report
was saved locally as `/tmp/vllm-dspark-atomic-47381181.json`.

| Concurrent requests | Requests measured | Aggregate tokens/s | Median estimated decode tokens/s per request | Median first token | Median request time | Draft acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 176.4 | 182.2 | 43 ms | 2.851 s | 31.1% |
| 4 | 12 | 421.1 | 117.9 | 148 ms | 4.488 s | 30.1% |
| 16 | 48 | 1128.8 | 76.7 | 190 ms | 6.838 s | 30.4% |

The server reported zero running/waiting requests before and after each
measured concurrency case. Acceptance uses counter deltas around each case;
it is still server-wide and would include overlapping traffic. Relative to
the earlier non-atomic samples, single-request decode was about 16% higher
and aggregate throughput at concurrency 4/16 about 10%/9% higher. Different
nodes, excluded warmup, prefix-cache state, and unequal repetitions prevent
treating those differences as an isolated causal measurement of the flag.
Repeat both profiles with this script for a stronger comparison.

Separate requests with thinking disabled completed successfully: `17 * 19`
returned `323` with `finish_reason=stop`; sorting and summing
`[10,-3,7,7,0]` returned the expected JSON; automatic tool choice produced
`multiply(a=17,b=19)` with `finish_reason=tool_calls`. These are smoke checks,
not a general numerical-equivalence or model-quality evaluation.

**Separate candidate: adaptive draft verification.**
`DeepSeek-V4.1-Flash-TP8-DSpark-Adaptive` inherits the working DSpark control
and changes only `enable_adaptive_verification` to `true`. It keeps the
Marlin atomic flag unset. This lets the runtime use predicted confidence
and startup-profiled step costs to spend less verification work on unlikely
draft continuations. Saved job 47377229 logs reported a 41.1% acceptance
interval for the single request and about 29–32% during the batches; one
busy interval accepted the fourth and fifth positions only 7.6% and 4.7%
of the time. These are workload observations, not a speedup prediction.

The deployed checkpoint has `text_config.dspark_block_size=5`, three draft
layers, and `mtp.2.confidence_head.proj.weight`. The installed NVIDIA V4.1
FlashMLA and SWA metadata builders support variable-length CUDA graphs;
the indexer has a Hopper flattening path when adaptive verification is on
and DeepGEMM is present. PP1, full CUDA graphs, and no LoRA satisfy the
configuration guards. Job 47382203 subsequently passed startup on the same
two nodes as the Atomic job: weights plus draft were 37.53 GiB/GPU,
available KV memory was about 11.56 GiB/GPU, and the final reported CUDA
graph pool was 3.77 GiB/GPU. Thus adaptive verification fits these H100s but
leaves less KV memory than fixed verification. It can spend longer
calibrating during startup.

The [upstream NVIDIA recipe](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)
combines adaptive verification with probabilistic drafting and block rejection.
This candidate deliberately retains greedy drafting and standard rejection to
isolate adaptive verification. The combined candidate below is exploratory;
retain it only if its own measurements establish a benefit.

**Single long generation (Adaptive job 47382203):** one request used a
129-token prompt asking for a detailed LRU-cache engineering guide, thinking
disabled, temperature zero, and an 8192-token output cap. It generated all
8192 visible-answer tokens in 45.993 seconds (178.1 end-to-end tokens/s;
178.3 estimated decode tokens/s), with first text at 41.6 ms after an excluded
128-token warmup. Draft acceptance during the measured request was 33.1%.
The stream ended with `finish_reason=length`, not a natural final stop, so
this demonstrates sustained generation rather than a completed-guide quality
check. The prompt was short; it does not measure long-context prefill.
The raw report is `/tmp/vllm-adaptive-long-47382203.json` and the prompt is
`/tmp/vllm-long-generation-prompt.txt` on the local machine. There is no
matching long-generation Atomic/control result, so do not compare this
number directly with the short reasoning benchmark.

**Single long input:** a separate unique synthetic prompt contained 2000
records (49,758 input tokens, 158,002 characters). It had no warmup request
and a distinct header to avoid reusing the prior short-prompt prefix cache.
With thinking disabled and a 256-token cap, first output arrived in 3.863 s
and the entire request took 4.088 s. The 58-token JSON answer correctly
returned both requested records, including their unpredictable marker and
amount fields, and finished naturally with `finish_reason=stop`. This is a
cold long-prefill retrieval smoke test, not evidence for all long-context
tasks or for the full configured 262K context. The report is
`/tmp/vllm-adaptive-long-input-47382203.json`.

**Matched short benchmark on Adaptive:** the same script, prompt, thinking
mode, output cap, concurrency levels, and three repetitions used on Atomic
were repeated on job 47382203. The two jobs used the same physical nodes,
sequentially. All 63 requests generated 512 completion tokens and ended at
the cap. The server reported no active requests at the case boundaries.

| Concurrent requests | Aggregate tokens/s | Median estimated decode tokens/s per request | Median first token | Median request time | Draft acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 166.9 | 166.7 | 47 ms | 3.108 s | 29.6% |
| 4 | 409.1 | 120.2 | 77 ms | 4.331 s | 28.6% |
| 16 | 1155.6 | 82.1 | 142 ms | 6.372 s | 26.0% |

The report is `/tmp/vllm-dspark-adaptive-47382203.json`. Relative to Atomic,
single-request median decode was about 8.5% slower, four-request aggregate
throughput about 2.8% lower, and sixteen-request aggregate throughput about
2.4% higher. Adaptive had lower median batch request latency at concurrency
4/16, but these short runs do not establish a stable 2.4% throughput gain.
Warmup, scheduling, prefix-cache state, and sequential-run variance still
apply. Between these two five-draft profiles, Atomic gave the better balance
of single-request speed and KV budget (about 3.24 GiB/GPU more). Keep the
Adaptive experiment separate. The three-draft comparison below subsequently
improved on Atomic5's measured throughput.
No equivalent long-output or long-input Atomic measurement has been made.

**Speed experiments, retaining 262,144-token context:**

1. **`DeepSeek-V4.1-Flash-TP8-DSpark3-Atomic` (preferred tested profile).** This inherits
   the measured Atomic profile and changes only `num_speculative_tokens`
   from five to three. It keeps all three draft layers and fixed greedy
   verification. The tagged
   [DeepGEMM capability helper](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/utils/deep_gemm.py)
   allows native Hopper indexer query widths only in `{1,2,4}`. Verification
   of three drafts plus one bonus uses width four; five plus one uses width
   six, which requires flattening the queries. The tagged
   [indexer selector](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/attention/backends/mla/indexer.py)
   also forces flattening with adaptive verification on Hopper, so the
   three-draft candidate keeps Adaptive off. Logs from both measured
   five-draft jobs confirm `use_flattening=True`, `next_n=6`. Fewer draft
   positions reduce both draft-head work and the maximum verification width,
   but may reduce accepted tokens per round. The checkpoint was trained at
   width five, so changed acceptance must be measured rather than assumed.
2. **`DeepSeek-V4.1-Flash-TP8-DSpark-Atomic-Adaptive`.** This keeps five
   drafts and adds adaptive verification to the measured Atomic profile.
   It tests whether the two mechanisms combine usefully. Its indexer still
   flattens on Hopper, and the larger Adaptive graph/KV-memory tradeoff
   remains relevant. Adaptive's observed throughput advantage at concurrency
   sixteen was small, so this is a secondary experiment.

Both use the same eight GPUs, SIF, weight checkpoint, source overrides,
4096-token prefill budget, sequence limit, and 0.9 GPU-memory utilization.
The three-draft profile passed GPU startup in job 47383544; logs confirm
`use_flattening=False`, `next_n=4`, and `supports_varlen=False`. Weights plus
draft used 37.53 GiB/GPU, available KV memory was 15.19 GiB/GPU, and the
actual reported CUDA graph pool was 0.41 GiB/GPU. The Atomic+Adaptive
combination has not been started on GPUs. CPU-only execution of the actual
installed capability/selector functions had also confirmed native width four
and no flattening for three fixed drafts; five fixed drafts and three
adaptive drafts selected flattening.
No extra source patch or SIF rebuild is needed.

To repeat the three-draft profile after ending the current job and syncing:

```bash
uv run vec-inf-mn5 sync
uv run vec-inf-mn5 launch DeepSeek-V4.1-Flash-TP8-DSpark3-Atomic
```

For each repeat, confirm `use_flattening=False` with `next_n=4`, then
repeat the existing 512-token benchmark at concurrency 1/4/16 and the same
8192-token long-generation prompt. Compare the short tests to Atomic5;
the existing long-generation measurement is Adaptive5, so add an Atomic5
long-generation control before attributing a long-output change to width.
Keep a completed-answer and automatic-tool-call check in the evaluation.

**Three-draft Atomic measurements (job 47383544, 2026-10-16):** the same
52-token prompt, thinking mode, 512-token cap, three repetitions at each
concurrency level, and excluded 128-token warmup were used. The job used
the same physical nodes as the previous Atomic5 and Adaptive5 tests.
All 63 measured streams generated 512 completion tokens and ended at the
cap; no requests were running or waiting at the measured case boundaries.

| Concurrent requests | Aggregate tokens/s | Median estimated decode tokens/s per request | Median first token | Median request time | Draft acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 188.3 | 191.9 | 45 ms | 2.708 s | 54.2% |
| 4 | 437.9 | 120.3 | 150 ms | 4.410 s | 41.4% |
| 16 | 1204.0 | 83.1 | 204 ms | 6.316 s | 46.8% |

Relative to Atomic5, median single-request decode increased about 5.3%,
and aggregate throughput at concurrency 4/16 about 4.0%/6.7%. Prefill/first
token latency did not improve: the corresponding Atomic5 medians were
43/148/190 ms. Draft acceptance percentages have different denominators
for three and five drafts and must not be interpreted as an equivalent
gain in accepted tokens per round. Atomic3 accepted about 1.62/1.24/1.40
tokens per round at concurrency 1/4/16, compared with Atomic5's
1.56/1.50/1.52. The smaller block can still be faster with fewer accepted
tokens because it does less work per round. These remain short sequential
experiments, with scheduling and prefix-cache variance.

A separate single long-generation test repeated the same 129-token LRU
guide prompt with thinking disabled and an 8192-token cap. It generated
8192 visible-answer tokens in 45.202 s, with first text at 139 ms and
181.8 estimated decode tokens/s (181.2 end-to-end tokens/s). It ended at
the cap, not a natural final stop. This was only about 2% faster than the
Adaptive5 long-generation sample; there is still no equivalent Atomic5
long-generation measurement for attributing that difference to draft width.
Separate arithmetic, JSON sorting/summing, and automatic multiply-tool
requests all returned the expected results and normal stop/tool-call
finish reasons. These are smoke checks, not a full quality evaluation.

The reports are `/tmp/vllm-dspark3-atomic-47383544.json`,
`/tmp/vllm-dspark3-atomic-long-47383544.json`, and
`/tmp/vllm-dspark3-atomic-checks-47383544.json` on the local machine.
`DeepSeek-V4.1-Flash` now aliases the preferred tested
`DeepSeek-V4.1-Flash-TP8-DSpark3-Atomic` profile for the balanced
decode/throughput goal. The original bring-up profile remains available as
`DeepSeek-V4.1-Flash-PP2-Control`, along with the Atomic5/Adaptive5 controls.
No running job settings were changed by these measurements or alias promotion.

**Historical measurement workflow:** the observations above used
`scripts/benchmark_vllm_stream.py`, a standalone streaming client with a
separate measurement protocol. Its login-host `--ssh acc` workflow is
historical and must not be repeated. Inference and benchmark clients must run
inside Slurm compute allocations.

Use the official [`vec-inf-mn5 bench` workflow](benchmarking.md) for new
measurements. It places the server and measurement client in the allocation,
records the suite, overrides and provenance, and preserves partial failures.
The standalone client is retained for interpreting historical results; any
manual reproduction must also run inside a compute allocation. Its results
are not interchangeable with official benchmark suites.

Keep checkpoint, prompt, thinking mode, token lengths, cache settings and
concurrency matched between profiles. Record long-prefill results separately
and check completed answers and tool calls as well as throughput.

Job 47377229 was cancelled at 14:02:35 on 2026-10-16 (Slurm `CANCELLED`,
elapsed 01:17:21). A subsequent repeated benchmark could not connect and
produced no measurements; the non-atomic baseline still consists of the
earlier short samples. The Atomic profile was later launched as job 47381181
and measured above. The Adaptive profile was later launched as job 47382203
and passed the long-generation test above.

**V4.1 loading baseline (job 47350937, 2026-10-15):** the job passed
communicator initialization with both optional all-reduce flags disabled and
started loading its 48 checkpoint shards. Its saved launch script enables
neither eager loading nor EP weight filtering; the saved earlier V4.1 job
46421255 also contains neither option. Kimi-K2.6/K2.7 profiles have both.
The running V4.1 log reports GPFS, a 475.25 GiB checkpoint, and disabled
automatic prefetch. In this image, automatic prefetch recognizes NFS/Lustre,
and also requires the checkpoint to fit within 90% of available host RAM.

The local V4.1 profile now enables `--enable-ep-weight-filter` with explicit
`--safetensors-load-strategy lazy` for the next launch. The installed loader's
expert-name matcher accepts this checkpoint's
`layers.N.ffn.experts.ID.w1.weight` names. With EP8 and 384 experts, a rank
keeps 48 expert IDs and skips non-local heavy weight tensors before
`get_tensor`; scale tensors and non-expert weights remain available. This
does not filter Engram tables or promise an eightfold total loading speedup.
These are startup settings and do not increase steady-state token throughput.

Do not copy the Kimi `eager` setting into V4.1 without measuring host-memory
peaks. The largest deployed shard is 94.6 GiB, and each node has about
503.5 GiB of host RAM with four GPU workers. In the installed
[safetensors iterator](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/model_loader/weight_utils.py),
eager mode reads the entire shard into each worker before applying the
expert filter; lazy mode filters before accessing each tensor. Four such
reads, CPU Engram tables, and temporary allocations leave little margin.
Explicit `prefetch` similarly reads the full checkpoint into page cache,
rather than only the local expert tensors. The multi-thread loader bypasses
the expert-filter iterator and rejects an explicit eager/prefetch strategy.
Keep these as separate experiments rather than combining loader switches.
See the [tagged loader arguments](https://docs.vllm.ai/en/v0.31.0/configuration/engine_args/#loadconfig).

Compare `Loading weights took` and total engine-ready time on the same
topology and checkpoint, recording whether the filesystem cache is warm.
Job 47350937 did not use the new loader flags. Job 47352126 did: reported
weight-loading times fell from about 726–810 seconds to 124–209 seconds,
with model loading around 121–226 seconds across reported workers. These
jobs used different nodes and may have had different filesystem-cache state,
so this is an observed improvement, not an isolated filtering speedup.

For generation performance, the two disabled `VLLM_ALLREDUCE_USE_*` flags
control optional all-reduce implementations, rather than disabling
FlashInfer globally. The tagged
[FlashInfer communicator](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/distributed/device_communicators/flashinfer_all_reduce.py)
selects MNNVL for cross-node groups and requires multicast support. The
current TP8 groups span two four-GPU H100 nodes; enabling the flags does not
create the required fabric, and the previous run stalled in initialization.
An alternative topology experiment is TP4/PP4 on the same 16 GPUs, verifying
that Ray places each TP group within one node. TP4 also divides the 24 Engram
hash heads. This reduces cross-node TP collectives but adds pipeline stages;
pipeline bubbles and workload concurrency can offset the benefit. Keep the
all-reduce workaround unchanged for the topology comparison, then test
individual optional communicators only after verifying topology support.
Compare time to first token, inter-token latency, and total output throughput
at both low and representative concurrent request counts. TP4/PP4 has not
been GPU-validated here and is not selected in the default profile.

These are benchmark candidates, with no measured MN5 speedup yet. Change one
option at a time after the baseline starts successfully.

Some improvements need no new flag. The
[DeepGEMM FP8 workspace correction](https://github.com/vllm-project/vllm/pull/53914)
halves an overallocated workspace. Model Runner V2's
[profiling path](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/worker/gpu/model_runner.py)
now randomizes dummy tokens to exercise MoE experts instead of routing every
token to the same experts. These can change the measured memory budget; check
the new KV capacity rather than increasing context in advance.

| Priority / profile | Candidate | Purpose and tradeoff |
| --- | --- | --- |
| 1 / Qwen latency or V4-0731 interactive use | `--max-num-active-seqs 4`, then 8, keeping `--max-num-seqs 16` | Smaller running decode batches may lower inter-token latency; queue delay can rise. Runner buffers and graphs still follow 16, so this does not directly shrink their memory. |
| 2 / mixed long prompts and active decodes | `--long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive` | Limit long-prefill interference and allow fair-share expansion when few requests compete. A lone request is exempt. The threshold defaults to 0 (off), and the adaptive switch defaults to false. |
| 3 / Qwen and Nemotron throughput | `--max-num-batched-tokens 8192` instead of 4096 | Test greater prefill throughput against decode latency and activation-memory growth. |
| 4 / V4.1 text | Compare the TP8/PP1 control with its five-token greedy DSpark candidate | V4.1's auxiliary-state relay does not support PP2 in this image; TP8/PP1 fit on the 64 GB GPUs remains to be validated. |
| 5 / V4.1 host Engram tables | `--engram-config '{"cpu_offload":true,"dp_shared_memory":false,"use_thp":true}'` | Best-effort transparent huge pages may improve host lookups; startup prefaulting takes longer. |
| 6 / repeated engine restarts in one allocation | Investigate `vllm preload` | Keeps processed weights resident across engine restarts; needs a managed daemon lifecycle and GPU allocation. It is not added to the Slurm launcher. |

The first two controls are verified in the
[tagged scheduler](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/config/scheduler.py)
and [CLI argument registration](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/engine/arg_utils.py).
The admission limit gates waiting-to-running transitions; it is not a limit
on queued API requests. See [#56758](https://github.com/vllm-project/vllm/pull/56758).
An example using the existing launcher, after the SIF is available:

```bash
uv run vec-inf-mn5 launch Qwen3.8-27B-Latency \
  --vllm-args '--max-num-active-seqs=4,--long-prefill-token-threshold=2048,--long-prefill-token-threshold-adaptive'
```

The V4.1 TP8/PP1 candidate uses this draft configuration:

```yaml
--speculative-config: '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy","enable_adaptive_verification":false}'
```

The release includes [#56448](https://github.com/vllm-project/vllm/pull/56448),
which caps DFlash/DSpark profiling query batches. This removes the previous
release-inclusion blocker; it does not add V4.1 auxiliary-state relay over
PP or validate MN5 TP8/PP1 memory. Keep the default non-speculative profile
for comparison. V4.1 uses five draft tokens, whereas
V4-0731 retains seven. Tagged
[runner compatibility checks](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/config/vllm.py)
require Model Runner V2 for DSpark and allow async scheduling when the other
settings and executor support it; avoid forcing an incompatible runner.

The [Engram config](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/config/engram.py)
requires private CPU tables for `use_thp`. Automatic sharing across co-located
DP replicas is useful for future DP deployments; the current V4.1 profile is
TP8/PP2 with DP1. Blackwell's NVFP4/mega-attention headline gains do not establish
H100 gains: the [V4.1 attention implementation](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v41/attention.py)
still uses the V4 FP8/BF16 packed record outside SM100. Retain automatic
backend/KV selection. Qwen Flash-Next/QSA improvements similarly do not imply
that its sparse-attention settings suit the dense 27B profiles.

### Compatibility and validation

The [release breaking changes](https://github.com/vllm-project/vllm/releases/tag/v0.31.0)
remove slow tokenizer mode, rename Mamba shared-prefix checkpoints, and
replace **online weight** quantization `fp8` with `fp8_per_tensor`; these are
not used by the migrated profiles. KV cache `fp8` remains valid. Per-request
multimodal processing kwargs now require explicit trust. `--enforce-eager`
also skips JIT warmup, so its startup timing is not representative of these
graph-enabled profiles.

After building, check the image's versions, driver/library origins and CUDA
availability using the definition's verification command. Smoke-test one GPU,
then the target TP/EP topology. Re-measure KV capacity, startup time, and
192K/256K context admission. Compare TTFT, inter-token latency (p50/p95),
output tokens/s, prefix hits, preemptions, and draft acceptance with 1/4/16
concurrent requests and cold/reused prefixes. Include ordinary chat, streaming
tool calls, and long prompts; none of the local config checks prove those GPU
behaviors.

## vLLM 0.30.0 migration (2026-09-22)

Historical migration record; the current catalog selection is described above.

The catalog now selects stock vLLM 0.30.0 for `DeepSeek-V4-Flash-0731`,
`DeepSeek-V4.1-Flash`, `NVIDIA-Nemotron-3-Super-120B-A12B-FP8`,
`Qwen3.8-27B`, and `Qwen3.8-27B-Latency`. Existing context lengths,
parallelism, batching limits, and speculative-decoding choices are preserved.
Other model-specific image pins and the shared 0.18.0 default are unchanged;
this is not a blanket upgrade of older validated deployments.

### Image prerequisite

Build locally with Apptainer using the
MN5 recipe `containers/vllm_openai_0.30.0-cu130.def`, adapted from the
`mn5-vllm-singularity` skill's `vllm_openai` family, source token
`0.29.0-cu130`, updated to `0.30.0-cu130`. From the project root:

```bash
mkdir -p build/apptainer-tmp build/apptainer-cache
APPTAINER_TMPDIR="$PWD/build/apptainer-tmp" \
APPTAINER_CACHEDIR="$PWD/build/apptainer-cache" \
apptainer build --arch amd64 --mksquashfs-args '-processors 4 -mem 1G' \
  build/vllm_openai_0.30.0-cu130.sif \
  containers/vllm_openai_0.30.0-cu130.def
```

The temporary directory must have space for the uncompressed image; avoid a
small RAM-backed `/tmp`. The recipe preserves the upstream package stack and
disables CUDA compatibility mode and compatibility-library preloads for the
MN5 R595 driver, using native `--nv` injection. Its source tag is not pinned
to a digest. Local builds and caches live in the ignored `build/` directory.

After validation, transfer the SIF to the configured MN5 destination
`/gpfs/scratch/bsc70/singularity/vllm_openai_0.30.0-cu130.sif` using your explicit
transfer host/account. Building locally does not install it on MN5. The
recipe includes a GPU-node version and driver verification command.

The default release image is CUDA 13.0, matching the previous 0.29 profiles.
The separate `v0.30.0-cu129` tag is CUDA 12.9; do not substitute it under the
`cu130` filename. Changing the catalog does not download an image or validate
the cluster's driver compatibility.

### Model decisions

- **DeepSeek V4 Flash-0731:** retain `deepseek_v4` tokenizer/reasoning/tool
  parsers, FP8 KV, block size 256, and seven-token greedy DSpark. With
  FlashMLA, 0.30 also resolves KV dtype `auto` to `fp8_ds_mla`; the existing
  explicit `fp8` remains valid. No old Python bind patches or DeepGEMM
  `PYTHONPATH` overlay are carried forward. The release bundles DeepGEMM 2.8.0.
- **DeepSeek V4.1 Flash:** replace the launch-day `deepseekv41-flash-0909`
  image with the official release. Keep `deepseek_v41` parsers, Rust frontend,
  text-only loading, TP16 across four MN5 nodes, and 262144 context. Explicit
  `--engram-config '{"cpu_offload":true}'` keeps Engram tables in host RAM,
  matching the upstream Hopper recipe and the 0.30 default. Leave KV/backend
  selection automatic: the new all-MXFP8 KV record is **SM100-only**; H100
  uses the V4 packed FP8/BF16 record. Do not budget H100 memory using the
  model card's FP4 cache figures.
- **V4.1 speculation:** DSpark remains off as the MN5 control baseline, not
  because Hopper is unsupported. The original warmup issue #56443 is closed
  after validation with [#56448](https://github.com/vllm-project/vllm/pull/56448),
  but that fix merged to `main` and is **absent from the v0.30.0 tag**.
  The [tagged dummy-run path](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/worker/gpu/model_runner.py)
  still lacks the draft-query batch cap. Do not infer release inclusion from
  the issue's closed status. V4.1's trained block is **five** draft tokens;
  do not copy V4-0731's seven-token configuration. Enabling it is a separate
  TP16/H100 validation and performance comparison.
- **Qwen3.8:** retain `mamba-cache-mode: align`, block size 8, the existing
  CUDA graph settings, and the throughput/no-MTP versus latency/one-token-MTP
  split. The deprecated Mamba mode is `all`, not `align`. The release's
  Qwen3.8-Flash-Next/QSA optimizations are not a reason to copy that model's
  sparse-attention or Engram options into the dense 27B profiles.
- **Nemotron Super:** retain `TRITON_ATTN`, FP8 KV, and the existing
  compilation/batching settings. No decode context parallelism is configured,
  so the new DCP backend restrictions do not require a backend switch.

### Scheduling and interactive streaming

Qwen3.8 (both profiles) and Nemotron Super now use
`compilation_configs/hybrid_multi_seq_v030.yaml`. It omits the previous
`async-scheduling: false` override, allowing vLLM 0.30 to enable async
scheduling when supported and fall back when incompatible. This targets CPU
scheduling gaps between GPU steps. Older profiles keep their existing config
files and scheduling settings.

`Qwen3.8-27B-Latency` additionally sets `--stream-interval: 1`, overriding the
shared eight-token buffer for smoother streaming. This reduces output
buffering at the cost of more host/network work; it does not make the model
compute tokens faster. The throughput profile and Nemotron retain interval 8.

Batching remains at 4096 tokens and 16 sequences for these three profiles.
An 8192-token prefill budget and adaptive DSpark verification remain benchmark
candidates, not enabled defaults. Compare time to first token, inter-token
latency, output throughput, and tool-call correctness on MN5 before claiming
a measured improvement from the scheduling changes.

Behavior is defined by the tagged
[scheduler configuration](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/scheduler.py)
and [async compatibility checks](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/vllm.py).

### Breaking-change boundaries

The upgraded profiles do not use the removed scale-out, prefix-retention, or
multimodal-hasher environment variables, GPTQ activation ordering, custom YaRN
overrides, or Mamba cache mode `all`. Plain Chat Completions serving does not
need `--enable-scale-out`; add it only for the separate scale-out endpoints.

The older `DeepSeek-V4-Flash-DSpark` profile still targets **0.27.1** and uses
`use_fp4_indexer_cache`. That alias is removed in 0.30: if upgrading that
profile later, use `--attention-config '{"indexer_kv_dtype":"mxfp4"}'` and
remove its ABI-specific DeepGEMM overlay together with the image change.
Do not apply that migration to its old image in isolation. The explicit
`-v0271` and `-v0260-patched` profiles and their patch files remain available
for their pinned engines only.

Local verification passed 160 configuration and launcher tests and generated
shell-valid launch scripts for all 24 catalog profiles. The five upgraded
scripts select the stock 0.30 image without old source or DeepGEMM overlays;
V4.1's Engram JSON survives shell quoting and its TP16, Rust frontend, and
non-speculative settings are preserved. These checks do not
prove GPU startup, KV capacity, TP16 communication, or tool-call correctness.
On MN5, check the reported engine version and KV capacity, health, ordinary
chat, streaming tools, and long-context requests before relying on the upgrade.
The 192K/256K limits have not been re-measured with 0.30.

Sources:

- [vLLM 0.30.0 release and breaking changes](https://github.com/vllm-project/vllm/releases/tag/v0.30.0)
- [Tagged V4.1 KV layout and automatic dtype resolution](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/models/deepseek_v41/attention.py)
- [Tagged Engram configuration](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/engram.py)
- [Official V4.1 recipe](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)
  (its September 20 nightly-only installation note predates the release).
- [V4.1 Hopper DSpark warmup investigation](https://github.com/vllm-project/vllm/issues/56443)
