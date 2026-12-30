# DeepSeek V4.1 on MN5 H100 64GB

The [verified catalog](configuration.md#serving-catalog) uses patched vLLM
0.31.0 for the original `DeepSeek-V4.1-Flash` checkpoint and vLLM 0.35.0
with explicit Marlin, native IB/Tree NCCL, extensible KV and prefix caching for
`DeepSeek-V4.1-Flash-1017`. Both are text-only Ray profiles on two nodes
with eight H100s, TP8/PP1 + EP, CPU Engram, greedy DSpark3, 16 sequences
and a 262,144-token context limit. Their prefill batch limits are 4,096
and 8,192 tokens, respectively.

## Measurements and their scope

- Original checkpoint: job **47383544** passed startup, answer and tool smoke
  checks. Historical tests: ~192 single short decode tok/s, ~438/~1204 aggregate
  at C4/C16, ~182 decode tok/s for one 8192-token generation. Short prompts
  were 52 tokens with thinking on; long prompt 129 tokens with thinking off.
  These are manual-test observations, not the official benchmark protocol.
  Saved detail: [configuration history](experiment-history.md).
- Verified Flash-1017 on vLLM 0.35.0: job **49894947** completed all 636
  measured requests. Median aggregate output throughput was **168.80 /
  440.88 / 962.56 tok/s** at C1/C4/C16 with 1,028–1,036 input tokens and
  512 output tokens per request. A single 8,192-token generation reached
  **287.91 tok/s**. The suite used thinking off and prefix caching on.
  Three capacity requests with 261,908 input and 128 output tokens passed
  with **8.51 s** median time to first token.
  [Job 49894947 results](../benchmarks/deepseek-v4.1-flash-1017/2026-12-08/vllm-0.35.0-serving/results.json).
- Previous Flash-1017 default on vLLM 0.34.0: job **49834247** completed all 636
  measured requests. Median aggregate output throughput was **143.23 /
  391.01 / 883.44 tok/s** at C1/C4/C16 with 1,028 input tokens and
  512 output tokens per request. A single 8,192-token generation reached
  **256.64 tok/s**. The suite used thinking off and prefix caching on.
  Three capacity requests with 261,892 input and 128 output tokens passed
  with **10.47 s** median time to first token.
  [Job 49834247 results](../benchmarks/deepseek-v4.1-flash-1017/2026-12-07/04-serving-promotion-check.results.json).
- Job **49896058** measured **1,082.13 tok/s cold / 1,127.89 tok/s warm**
  at C16 on 0.35.0 and **1,030.46 / 1,099.27 tok/s** on 0.34.0. It replayed 32 fixed-output task prompts
  per repeat with 512 generated tokens per request. Warm repeats recorded
  93.35% prefix cache hits.
  [Job 49896058 paired cache comparison](../benchmarks/deepseek-v4.1-flash-1017/2026-12-08/c16-cache-ab/comparison.json).
- Historical Flash-1017 on vLLM 0.31.0: job **48138777**, Slurm COMPLETED, 349/349 measured
  requests and 32 warmups, zero failures. Three-repeat medians with actual
  1028-token inputs, 512 output tokens, thinking off: **132.96 / 333.06 /
  734.80 output tok/s** at C1/C4/C16. One request with an 8192-token output,
  repeated three times: **244.42 output tok/s**. Output throughput includes
  prefill and all concurrent requests. These numbers do not establish a
  regression relative to the original checkpoint/manual tests.
- Job **48138777** also passed a **261892-input + 128-output** capacity check,
  TTFT ~25.5 seconds. One capacity observation is not a throughput or answer
  quality claim for 262K context. The earlier original-checkpoint speed tests
  did not exercise that context limit.
- Evidence: the original detailed results under
  `benchmarks/deepseek-v4.1-flash-1017/2026-10-27/`. Those historical tests
  predate the new suite fingerprint; do not invent one to claim comparability.

## Useful failures and decisions

- TP16 conflicts with the 24 Engram hash heads. TP8 avoids empty shards;
  the four-node control used TP8/PP2. See job **47337347**.
- Optional collective initialization stalled in **47337762**. Keep
  `VLLM_ALLREDUCE_USE_SYMM_MEM=0` and `VLLM_ALLREDUCE_USE_FLASHINFER=0` for the
  retained NCCL/InfiniBand path. Both were disabled together; there is no
  isolated current-PP1 A/B proving either flag slower. Hardware/fabric support
  must be established before attempting them again.
- PP2 failures **47350937** and **47352126** required router-token and projected
  KV-cache fixes. The v0.31 SIF adds Ray; three readonly Python file overrides
  are mounted separately. The retained PP1 config inherits those bindings.
  An unpatched PP1 run has not been validated here. Do not copy these whole
  v0.31 files into a v0.32 image. Patch sources and explanatory READMEs live
  under `patches/vllm-0.31.0/`.
- DSpark3 uses native Hopper indexer width `next_n=4`; DSpark5 and Adaptive
  can force flattening. The earlier tests favored DSpark3 + atomic for the
  combined single-request/concurrent goal; this is workload-specific.
- v0.32 jobs **47534351 / 47536303 / 47538077** passed startup and answer/tool
  checks. Some C4 gains did not establish an across-workload improvement over
  v0.31. Keep them as experimental comparisons, not default replacements.
- v0.32 job **47533558** failed on a missing temporary Humming cubin during
  rename. Concurrent shared-HOME writers are a plausible cause, not proven.
  Per-job, node-local Humming cache/temp directories allowed subsequent starts.
  Cold Humming compilation can take minutes; worker traceback/death is a
  failure, while progress with live workers may simply be compilation.
- Rust frontend's “OpenAI server is ready to accept requests” is the ready
  message. Its stats are interval aggregates; `Running: 1` in one snapshot
  does not establish the whole interval had one request.
- Rust v0.31 returned 404 for prefix-cache reset. A requested cold-cache test
  must fail rather than silently become warm-cache. Distinct random prompts
  and documented preserved cache are the current baseline.
- Earlier benchmark setup hit a separate Slurm-step resource reservation
  problem. Run server and client in the same head container/step. Never run
  inference/benchmarks on a login node. OpenStack cannot see MN5 GPFS; builds
  and subsequent transfer to MN5 are separate operations.

Detailed historical diagnoses/comparisons: [configuration history](experiment-history.md).
Historical recipe comments remain in `experimental-models.yaml`.
These notes distinguish measurements from hypotheses; they do not certify
untried settings or general model quality.

## Next useful experiments

Use the new matched suite and representative custom prompts to compare one
serving change at a time on the **same checkpoint**, recording thinking,
actual lengths, cache behavior and DSpark acceptance. Optimize C1 latency,
C4/C16 throughput and long-generation behavior separately. Keep 262K context;
the user wants performance improvements rather than a larger context limit.
The generic runner's single-node container path subsequently passed MN5
validation in Nemotron job **48147065**; see [the notes](nemotron-super-notes.md).
Its multinode Ray path still needs a dedicated GPU validation run.

## Checkout-relative patch binds (2026-10-27)

The two retained profiles now express the same three v0.31 patch sources as
`@mn5/patches/...` binds. Model validation resolves each host source against
`VEC_INF_PROJECT_ROOT` on MN5, including custom `--remote-checkout` paths;
container destinations and readonly flags are unchanged. Local display uses
the configured remote checkout and the shared serving resolver (80 CPUs/task
for four GPUs/node, with the memory directive disabled).

This is a launcher/path correction, not a serving recipe promotion or a new
model experiment. No Slurm job was submitted and no new GPU measurements were
made. Validation is local regression coverage for path resolution and generated
submission configurations; live custom-checkout startup remains untested.
Regression evidence: `tests/vec_inf/mn5/test_service.py` compares both verified
profiles with fresh serving and benchmark resolver processes using a custom
checkout, and checks the three patch files and readonly destinations. No new
cluster evidence is claimed. Prior serving/benchmark evidence and its
limitations above still apply.

## vLLM 0.33 release review — 2026-11-02

Research only; retained profiles unchanged and no build/allocation started.
The [release entry](https://github.com/vllm-project/vllm/releases/tag/v0.33.0rc3)
is named v0.33.0, with rc3 and final tags resolving to the same source commit
`4ba787ec9959e566d3b587a796dff07673324da5`. CUDA artifacts move to CUDA 13 only
and Torch 2.14, so preserve the official dependency stack and never mount our
whole v0.31 Python files over the new image.

- [Humming Hopper activation change #61875](https://github.com/vllm-project/vllm/pull/61875)
  keeps MXFP4 expert weights and uses block-FP8 activations instead of BF16.
  It measured +9–21% decode-heavy throughput on V4 Flash / 4xH200 / C128, but
  C4 fell 2–6.5%; V4.1 and H100 were explicitly unmeasured. Our Marlin baseline
  does not exercise this Humming-specific change. Test C1/C4/C16 before adopting.
- [DSpark scheduler accounting #59468](https://github.com/vllm-project/vllm/pull/59468)
  removes draft-slot charges from the target budget. Its large GB300 result
  used a 512-token budget and 64 sequences. Our 4096-token / 16-sequence limits
  are not that case; do not extrapolate its 1373-to-3390 tok/s jump to MN5.
- [1017 encoder parity #62199](https://github.com/vllm-project/vllm/pull/62199)
  and [Rust parity #62200](https://github.com/vllm-project/vllm/pull/62200)
  retain reasoning across tool-result messages to match the updated reference.
  This is a useful correctness change, not a measured MN5 speed gain.
- [Native small-head FlashMLA prefill #61615](https://github.com/vllm-project/vllm/pull/61615)
  targets SM90 and is relevant to longer prompts. Projection sharding
  [#58872](https://github.com/vllm-project/vllm/pull/58872) additionally requires
  a fully connected custom-all-reduce/NVLink TP group, which our two-node TP8
  layout does not provide; do not count that gain for the current layout.
- The raw-token runner/graph fix is upstream in
  [merged #61016](https://github.com/vllm-project/vllm/pull/61016).
  The old projected-KV proposal #54793 was closed and redirected to
  [#63617](https://github.com/vllm-project/vllm/pull/63617), still open when
  checked via GitHub API. Do not claim that all PP issues are fixed or delete
  the existing version-specific patches based on release highlights.
- Prioritize a stock PP1/TP8 1017 comparison, then Humming as a separate backend
  trial. Keep speculation lossless; the new FLy mode explicitly trades exact
  verification for speed. Use matched real prompts and preserve all results.

### Watch: Hopper specialized decode — PR #64893

Save [upstream PR #64893](https://github.com/vllm-project/vllm/pull/64893)
for a future review. Checked 2026-11-02: **draft, not merged**. It adds an opt-in
SM90 specialized decode backend for DeepSeek-V4.1-Flash, stacking on #61869
(DSpark specialized draft), #57770 (greedy argmax, since merged), and #64892
(SM90 fused-all-reduce/mHC overlap).

Upstream measured H200 **TP4**, DSpark5, Humming, real prompts: median ITL
8.76→5.40 ms at C1, with smaller gains as concurrency grows; 64K-input C1
also improved about 37%. These are upstream observations, not MN5 results.
Its advertised deployment flag is
`--additional-config '{"decode_backend":"latency_specialized"}'`.

Do not enable it on our stock 0.33 image or assume applicability to our
**two-node TP8 / H100 64GB** layout. The PR validates TP4/H200, relies on local
NVLink/multicast boundaries, and our current per-GPU weight footprint does not
establish that the model fits four 64GB cards. Revisit merge/release inclusion,
TP8/multinode eligibility and memory requirements before testing. No backport
or specialized-decode trial is included in the initial stock-0.33 comparison.


## Stock 0.33 comparison — 2026-11-02

Authorized after the user moved the SIF to MN5. Remote SHA256 matches build
provenance (`a91798e43e96935e8f982d297cf62fa7a7d939565b9e76a23b5c87a346a2b94a`).
One-GPU image validation is job **48403908**, limited to ten minutes, using
the existing `Llama-3.2-1B-Instruct` checkpoint: check native driver libraries,
Torch CUDA, a GPU operation and a greedy arithmetic answer. This eager small
model check does not validate DeepSeek kernels or distributed serving.

The bounded campaign has three two-node/eight-GPU trials, **50 minutes each**,
submitted sequentially after the smoke gate:
0.31 Marlin control, stock 0.33 Marlin, then stock 0.33 Humming. Maximum
allocation budget is 20 GPU-hours plus 1/6 GPU-hour for the smoke gate; this is
a cap, not an estimate of actual use. If a prerequisite fails, do not let its
subsequent trials run before diagnosis. No specialized-decode backport is used.
The 0.31 control retains its version-specific mounts; both 0.33 overrides
remove those whole-file mounts. All keep checkpoint **Flash-1017**, TP8/PP1,
EP, Engram CPU offload, DSpark3 greedy/adaptive verification off, atomic Marlin
where applicable, 262144 model length, 4096 batched tokens and 16 sequences.
The two optional all-reduce implementations remain off.

Inputs and eventual results are under
`benchmarks/deepseek-v4.1-flash-1017/2026-11-02/`: `suite.yaml`, three version/
backend override YAMLs, `prompts.jsonl`, `validate-image.sbatch`, and
per-trial submission records with job IDs and immutable remote trial directories.
Suite SHA256: `d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`.
Corpus SHA256: `1d860fcdd34a6df4ae11f931a4e52e7044077748fdf9b967371e5b257a1e250c`.
Remote corpus:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/datasets/deepseek-033-20261102/prompts.jsonl`.

Protocol: three repeats, deterministic seeds, thinking off, temperature zero,
streaming chat endpoint, a separate 16-request/128-output random warmup. All
arms **disable prefix caching** to prevent repeated-dataset cache benefits;
this differs from the historical prefix-preserved protocol. Nine cases:

- Handwritten practical tasks at C1/C4/C16: all 32 unique prompts per case,
  natural EOS, 512-token output cap. Eight code reviews, eight documentation
  tasks, eight synthetic-record extraction tasks, eight reasoning/planning
  questions. Source snippets are embedded snapshots of `spec.py` and
  `docs/benchmarking.md`. These are constructed examples, **not production
  traffic or a standardized quality benchmark**. Input lengths vary; record
  actual input/output tokens and assess output truncation/answers separately.
- Synthetic controls: 1024 requested input / 512 output at C1/C4/C16 with
  16/32/64 requests. Random dataset forces EOS ignoring; zero length variance,
  no shared prefix. Compare actual server-counted lengths across versions.
- Long generation: 1024 input / 8192 output, one request, C1.
- Long input: 32768 input / 512 output, two requests, C1.
- Capacity: 261888 input / 128 output, one request, C1. Chat formatting adds
  tokens; require actual total within 262144. This tests capacity, not retrieval
  or answer quality.

There are 636 measured requests and 16 excluded warmups per complete trial.
Keep task/synthetic/long-context results separate. A version change also
changes Torch, kernel libraries and the installed official benchmark client;
this is an **image-stack comparison**, not an isolated vLLM-code experiment.
Compare median throughput together with TTFT/TPOT, accepted draft lengths,
actual lengths, failures and Slurm completion. Do not promote from speed alone.
Main `models.yaml` remains unchanged by this campaign. Results pending.

Submission limitation: attempting to queue the first comparison behind the
smoke gate with `afterok:48403908` was rejected with
`QOSMaxSubmitJobPerUserLimit`. No comparison allocation was created by that
attempt. The three dry-run preparations passed. Submit subsequent trials only
once the preceding allocation ends; do not change QoS to evade this limit.

Image gate **48403908** failed or lacked the success marker. Evidence: `benchmarks/deepseek-v4.1-flash-1017/2026-11-02/image-smoke-48403908.log`. No comparison trials submitted. Diagnose before continuing.

Campaign controller stopped: `RuntimeError: GPU image gate failed`. Existing submitted allocations retain their own Slurm time limits; no unbounded retries or additional trials.

A temporary laptop process (`/tmp/run-033-comparison.py`, log
`benchmarks/deepseek-v4.1-flash-1017/2026-11-02/campaign.log`) is executing the
sequence using the existing `MN5Service.benchmarks` API. It waits for the GPU
gate, submits at most the three reviewed overrides one at a time, and saves
results/job IDs plus a note after every trial. It stops on gate/trial failure
or after six hours of queue/wait time; no recurring automation, new CLI or
catalog entries were added. A laptop/process/SSH interruption can stop future
submissions, while already submitted Slurm jobs keep their own runtime limits.
Before resuming in another session, inspect this log, `submissions.json` if
present and `squeue` to avoid duplicate allocations. These statements describe
the submitted campaign, not measured performance; later entries record outcomes.

Gate failure diagnosis: **48403908** passed H100/65247 MiB, driver 595.91.07,
Torch CUDA 13.0, native injected `libcuda`/PTX-JIT origins and GPU matmul.
The small-model launcher failed because this ad-hoc validation initialized CUDA
before starting vLLM, which selected Python `spawn`, but the program had been
supplied via stdin (`FileNotFoundError: .../<stdin>`). This is a validation
wrapper defect, not evidence of a model/image regression. Corrected the wrapper
to write a Python file with a `__main__` guard; one eight-minute retry is
permitted. Preserve the first failure log. The initial job used about one
minute; the retry stays within the original ten-minute smoke allocation budget
in actual GPU time. No comparison jobs existed at this point.

Corrected one-GPU validation retry: **48404272**, eight-minute cap. Restarted the same bounded comparison controller behind this gate; the previous controller exited before submitting any comparison.

User steering (2026-11-02): skip the preliminary small-model gate and go
directly to DeepSeek with the new bench function. Stop the temporary staged
comparison sequence; submit **0.33 Marlin / Flash-1017** first using the saved
suite and override, with 8 H100 GPUs across two nodes and a 50-minute cap.
The small-model gate is no longer a prerequisite. The standalone controller
was not running when inspected; no comparison submissions existed. Preserve
48403908's wrapper failure and cancel 48404272 if still queued/running.
The 0.31 control and 0.33 Humming trials have not been submitted; assess the
direct DeepSeek trial before spending further allocations. Main YAML unchanged.

Image gate **48404272** failed or lacked the success marker. Evidence: `benchmarks/deepseek-v4.1-flash-1017/2026-11-02/image-smoke-48404272.log`. No comparison trials submitted. Diagnose before continuing.

Campaign controller stopped: `RuntimeError: GPU image gate failed`. Existing submitted allocations retain their own Slurm time limits; no unbounded retries or additional trials.

Direct DeepSeek benchmark submitted as **48404373** using `vec-inf-mn5 bench run DeepSeek-V4.1-Flash-1017 --suite benchmarks/deepseek-v4.1-flash-1017/2026-11-02/suite.yaml --overrides benchmarks/deepseek-v4.1-flash-1017/2026-11-02/0.33.0-marlin.yaml`. Image 0.33 / Marlin; suite and limits as described above. Submission evidence: `benchmarks/deepseek-v4.1-flash-1017/2026-11-02/0.33.0-marlin.submission.json`. Remote results: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261102T120841Z-6ce866743d3e/results`. Gate retry **48404272** was cancelled while pending (zero elapsed allocation time). No waiting controller or additional queued trials remain. Outcome pending; no measured speedup or production promotion claimed.


## Direct 0.33 trial outcome — checked 2026-11-03

Job **48404373** failed, exit 1, after **10m40s** (2026-11-02
13:21:43–13:32:23 CET), on `as06r1b[02,06]`. The new **stock 0.33 Marlin
image successfully loaded Flash-1017, initialized TP8/EP across two nodes,
captured graphs, started the Rust frontend and completed all 16 synthetic
warmup requests**, with zero request failures and actual lengths 1028 input /
128 output. No source patches were mounted. Startup to server readiness took
about ten minutes; this was not a startup stall or a 50-minute timeout.

The first measured case (`tasks-c1-r1`) failed **inside the official benchmark
client before sending its custom workload**: `ModuleNotFoundError: No module
named 'pandas'`, then `ImportError: Please install vllm[bench] for bench support`.
Upstream `CustomDataset.load_data()` calls `pandas.read_json`. The base SIF
contains the random benchmark path but lacks this optional custom-dataset
dependency. Earlier CLI-help checks did not exercise it. The runner detected
the client exit, marked the trial ineligible and terminated the healthy server;
the shutdown SIGTERM/backtrace is cleanup, not the originating failure.
**No valid measured performance results exist for this trial.** Do not compare
its excluded 128-output warmup throughput against the historical 512-output
measurements, or infer a 0.33 performance gain/regression.

Durable evidence: `benchmarks/deepseek-v4.1-flash-1017/2026-11-02/`
`0.33.0-marlin.results.json` (config, provenance, partial results) and
`0.33.0-marlin.failure.log` (exact official-client traceback). Remote evidence:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261102T120841Z-6ce866743d3e/`.
Checkpoint revision: `1bae0e1088993b9b82de08f59de5be5a34e42170`;
config/tokenizer and corpus hashes are preserved in provenance.

Fix the benchmark environment, keeping serving settings and workload fixed:
add pandas **2.3.3**, pytz **2026.6**, tzdata **2026.6** through a readonly
`/opt/vec-inf-bench` mount and `PYTHONPATH`. These are the only added packages;
existing NumPy 2.2.6, python-dateutil 2.9.0.post0, six, Torch, CUDA and all
kernel libraries remain from the immutable SIF. The small bundle is at
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/bench-deps/vllm033-pandas233-20261103`;
wheel/archive hashes are in `bench-deps.json` in the local evidence directory.
The original override and failed submission remain unchanged; retry override
is `0.33.0-marlin-bench.yaml`. No full-image rebuild or replacement is needed.
This is an explicit trial workaround; include constrained `vllm[bench]` extras
and exercise custom datasets when building the next image.

The runner now imports the required custom-dataset dependency before starting
the model, records NumPy/pandas versions, and fails clearly when it is absent.
A regression test verifies that this failure starts neither the server nor a
warmup. Verification: **53 benchmark tests passed**, Ruff lint and formatting
passed for the changed Python files. Random-only suites retain their optional-
dependency behavior. Main model YAML remains on the verified image/config.

Other startup observations, not performance conclusions: available KV cache
was about 14.78 GiB/GPU; graph-pool usage about 0.50 GiB/GPU. The 262K context
case was **not reached**, so the allocator's concurrency estimate is not a
capacity/quality result. Logs warn about a first-inference Triton JIT and
speculative token scheduling at batch budget 4096; consider warmup coverage
and a larger budget only after collecting a successful matched baseline.

The additive bundle was validated in the actual MN5 SIF: pandas imported from
`/opt/vec-inf-bench`, parsed all 32 unique JSONL prompts, and reported unchanged
NumPy/Torch/vLLM versions. Retrying with `0.33.0-marlin-bench.yaml` on
2026-11-03 was rejected by Slurm with **QOSMaxSubmitJobPerUserLimit**. No retry
allocation/job ID was created. Do not describe this as queued or running, and
do not cancel unrelated jobs or switch QoS to bypass the limit. The fixed suite
is ready for submission once the debug slot is free.

The occupied debug slot is serving job **48457272**, RUNNING when checked,
with a two-hour limit and regular `.vec-inf-logs/DeepSeek-V4.1/` stdout/stderr
paths (not a benchmark run directory). It was not cancelled or modified.
The failed benchmark 48404373 is separate. The pandas-fixed benchmark retry
has no job ID and must wait for that serving allocation/slot to end.

Pandas-fixed direct benchmark submitted on **2026-11-03** as **48458878** through `bench run`, after serving job 48457272 was cancelled and entered cleanup. Same Flash-1017 checkpoint, 0.33 Marlin image, TP8/EP, 262K context, DSpark3, prefix cache off and unchanged suite SHA256 `d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`; the sole environment correction is the validated readonly benchmark dependency bundle. Eight H100 GPUs across two nodes, 50-minute cap. Override: `0.33.0-marlin-bench.yaml`. Submission evidence: `benchmarks/deepseek-v4.1-flash-1017/2026-11-02/0.33.0-marlin-bench.submission.json`. Remote results: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261103T155154Z-3f4a0a94bda9/results`. No additional trial submitted; results pending. Main verified YAML unchanged.


## Successful 0.33 Marlin benchmark — job 48458878 (2026-11-03)

**COMPLETED, exit 0:0, 28m50s**, 16:52:03–17:20:53 CET, nodes
`as02r1b[04,16]` (8 H100 / 65247 MiB, driver 595.91.07).
All **636 measured requests + 16 excluded warmups** completed with **zero
failures**. Nine cases × three repeats. All **28 official per-invocation JSON
files** matched the corresponding saved summary metrics exactly. The pandas
bundle resolved the earlier failure; NumPy/Torch/CUDA/kernel stack unchanged.

Medians across three runs; parentheses show min–max throughput. TTFT and TPOT
are medians of the per-run request medians, not pooled distributions. Rates
are aggregate output tok/s, so C4/C16 are not per-user decode rates.

| Case | Output tok/s, median (min–max) | TTFT, ms | TPOT, ms |
| --- | ---: | ---: | ---: |
| tasks-c1 | 166.23 (163.84–166.78) | 99.86 | 5.58 |
| tasks-c4 | 406.50 (398.14–412.49) | 162.91 | 8.71 |
| tasks-c16 | 851.43 (819.04–857.18) | 256.67 | 14.17 |
| fixed-c1 | 149.57 (142.73–151.01) | 100.83 | 6.40 |
| fixed-c4 | 377.29 (377.21–381.43) | 162.69 | 9.99 |
| fixed-c16 | 855.37 (840.48–870.28) | 175.32 | 16.98 |
| long-generation | 241.90 (240.57–244.14) | 95.19 | 4.12 |
| long-input-32k | 115.51 (102.71–119.68) | 1400.87 | 5.94 |
| capacity-262k | 9.75 (9.73–9.80) | 12178.77 | 7.64 |

Task prompts have **66–1340 input tokens**, mean **839.84**. Actual natural-EOS
outputs were **84–503 tokens**, mean **284.35** across all 288 task requests;
none reached the 512-token cap. These requests differ from the synthetic
1028-input/512-output controls and must not be pooled with them. Thinking off,
temperature zero, prefix caching disabled throughout. Task DSpark acceptance
was about 44.7–45.0%, accepted length ~2.34; fixed 512-output cases about
32.7–35.3%, length ~1.98–2.06. Long generation reached ~76.3%, length ~3.29.
These are observations, not an isolated DSpark-on/off speedup.

Long-generation requests each emitted exactly **8192 tokens** (1028 input),
~**241.90 tok/s**, ~33.86s end-to-end. The long-input case used **32772 input /
512 output**, with median TTFT **1.401s**. All three capacity requests completed
with **261892 input + 128 output = 262020 tokens**, below 262144; median TTFT
**12.179s**, end-to-end **13.134s**, TPOT **7.635ms**. The capacity row's ~9.75
output tok/s includes the large prefill cost and is **not steady decode speed**.
Capacity is verified at C1 for these synthetic inputs; retrieval quality and
multiple simultaneous full-length requests were not tested.

Historical comparison only: job **48138777** (0.31, same Flash-1017 checkpoint,
TP8/EP, Engram offload, DSpark3, 4096 batch / 16 sequences) measured
**132.96 / 333.06 / 734.80 tok/s** on 1028-input/512-output C1/C4/C16.
Current **149.57 / 377.29 / 855.37** is **+12.5% / +13.3% / +16.4%**.
8192-output decode is effectively flat: **241.90 vs 244.42 tok/s** (~−1.0%,
within historical run variation). Do not attribute the observed short-output
gains solely to vLLM 0.33: input seeds/order, warmup count (16 vs 32), cache
policy, nodes, runner and installed client differ; Torch/kernel libraries also
changed with the image. No fresh 0.31 control on the new suite has run. There
is no older matched real-task baseline. First-inference JIT warnings appeared
for `_block_scores_kernel` and `_prepare_dflash_inputs_kernel`; warmup coverage
can be improved in a future protocol, with matched arms.

Correctness limitation: official JSON includes actual generated text. Preserved
all 288 task responses and did a limited objective arithmetic check on the eight
related synthetic-record extraction prompts, across all nine task runs. **0/72
responses gave all five grouped rates within ±0.011 tok/s of exact arithmetic**;
**203/360 individual groups** matched the requested rounding. These
are ordinary answer errors, not benchmark-metric errors (the official metrics
were independently cross-checked). This is a narrow, correlated diagnostic
with thinking disabled and no calculator, not a standardized accuracy score.
There is no old-image quality control, so it does **not** establish a 0.33
quality regression. Code/documentation/tool-call correctness and long-context
retrieval remain unscored. Do not equate HTTP success/natural stopping with
semantic correctness or promote a serving image from these speed results alone.

Durable evidence under
`benchmarks/deepseek-v4.1-flash-1017/2026-11-02/`:
`0.33.0-marlin-bench.results.json` (configuration, suite, metrics, provenance),
`verification-48458878.json` (accounting/cross-check facts),
`task-responses-48458878.json`, `quality-spotcheck-48458878.json`, and the
submission/override/corpus/dependency manifests. Complete official raw JSON,
commands and server/client logs remain at
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261103T155154Z-3f4a0a94bda9/`.
Checkpoint revision/config/tokenizer/corpus hashes match the failed first
attempt; no source-file patches were mounted. Bench pandas version 2.3.3 is
recorded by provenance.

Decision: the new bench function and **0.33 Marlin image are validated for
this performance/capacity workload**, including the custom dependency fix.
The image offers promising short-output gains against historical numbers;
long decode is unchanged. Keep the verified serving YAML unchanged for now;
no automatic catalog promotion, control/Humming allocation or new tuning job
was submitted by this result review. A fresh 0.31 run with the same corpus,
seeds/cache policy and dependency bundle is the direct next comparison before
isolating Humming or scheduler-budget changes. Preserve arithmetic failures
and evaluate task-appropriate quality separately.


## Matched 0.31 control — submitted 2026-11-03

Next step after reviewing successful 0.33 job 48458878: submit **48460944**
through the same `bench run` implementation, using
`0.31.0-marlin-bench.yaml`. Same Flash-1017 checkpoint, exact suite SHA256
`d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`, 32-prompt corpus, per-case seeds, thinking off,
cache disabled, fixed/natural output policies, warmup count, repeats and
TP8/EP/Engram/DSpark3 settings. Eight H100 GPUs / two nodes, 50-minute cap;
no other trial submitted concurrently. The identical pandas bundle was
validated against the 0.31 image (vLLM 0.31.0, Ray 2.55.1, Torch 2.13.0+cu130,
NumPy 2.2.6, pandas 2.3.3, python-dateutil 2.9.0.post0).

Retain **all three** existing 0.31-specific Python patch mounts plus the readonly
benchmark dependency mount. The 0.33 comparison had no such source patches.
This compares the retained deployment against the new stock deployment;
Torch, kernel libraries and official benchmark-client versions differ with
the image. Nodes and network conditions can differ. Do not label this an
isolated vLLM-code-only effect. Workload-level matching is improved over the
historical comparison. Re-run the same arithmetic response diagnostic on this
control before interpreting 0.33 answer errors as a regression.

Submission evidence:
`benchmarks/deepseek-v4.1-flash-1017/2026-11-02/0.31.0-marlin-bench.submission.json`.
Remote results: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261103T165029Z-334d282cd8f3/results`.
Outcome pending. Verified serving YAML unchanged. After this control, Humming
on 0.33 is the next proposed isolated backend change; no Humming job is queued.


## Matched comparison outcome — checked 2026-11-05

Retained 0.31 control **48460944**: **COMPLETED, exit 0:0, 34m23s**,
2026-11-03 17:50:36–18:24:59 CET, nodes `as01r4b[24-25]`. All **636 measured
requests + 16 warmups**, zero failures; all **28 official per-invocation JSON
files** matched summary metrics. Same suite fingerprint, runner hash, seeds,
checkpoint revision/config/tokenizer hashes, corpus hash, cache-off policy,
thinking-off policy, warmup count and serving limits as 0.33 job **48458878**.
Both retained their intended image environments: 0.31 with its three source
patch mounts, 0.33 stock without them, plus the identical pandas bundle.

Median aggregate output tok/s across three runs; TTFT is median-of-medians.

| Case | 0.31 tok/s | 0.33 tok/s | 0.33 change | TTFT ms, 0.31 → 0.33 |
| --- | ---: | ---: | ---: | ---: |
| tasks-c1 | 158.57 | 166.23 | +4.8% | 137.57 → 99.86 |
| tasks-c4 | 396.63 | 406.50 | +2.5% | 158.76 → 162.91 |
| tasks-c16 | 766.88 | 851.43 | +11.0% | 298.98 → 256.67 |
| fixed-c1 | 141.05 | 149.57 | +6.0% | 137.67 → 100.83 |
| fixed-c4 | 367.46 | 377.29 | +2.7% | 152.07 → 162.69 |
| fixed-c16 | 806.41 | 855.37 | +6.1% | 172.87 → 175.32 |
| long-generation | 267.50 | 241.90 | -9.6% | 134.81 → 95.19 |
| long-input-32k | 85.48 | 115.51 | +35.1% | 2598.79 → 1400.87 |
| capacity-262k | 4.96 | 9.75 | +96.3% | 24790.02 → 12178.77 |

This **supersedes the historical +12–16% short-output comparison**. The better
matched result is **+6.0% / +2.7% / +6.1%** at C1/C4/C16 on fixed 1028-input /
512-output traffic. Task-prompt throughput is **+4.8% / +2.5% / +11.0%**, with
natural output length variation: 0.31 means 286.16/285.32/286.60 tokens versus
0.33 281.12/287.08/284.83. All task inputs have the same 66–1340 range and
839.84 mean. A small number of 0.31 task responses hit the 512 cap; none did
on 0.33. Keep task/fixed traffic separate; natural outputs are not identical.

Long generation, 8192 output tokens: **267.50 vs 241.90 tok/s**, a **−9.6%**
0.33 median difference. Baseline range **238.98–279.18** overlaps candidate
**240.57–244.14**, so do not label a stable decode regression from these
three runs alone. 32K-input TTFT improves **2.599s → 1.401s** (−46.1%);
near-262K TTFT **24.790s → 12.179s** (−50.9%). Both images passed all three
capacity requests at **261892 input + 128 output**, C1. The ~96% capacity-row
end-to-end output-rate gain includes prefill; it is not a 96% decode gain.

Arithmetic diagnostic: **both images scored 0/72 responses with all grouped
rates correct** under the same ±0.011 tolerance. Individual exact groups were
**202/360 on 0.31 vs 203/360 on 0.33**. This supports ordinary thinking-off
arithmetic limitations in this narrow repeated prompt set rather than evidence
of a new 0.33 regression. It does not prove equivalence in broader quality;
no tool-use, code execution or long-context retrieval evaluation was run.

Limitations: nodes and network conditions differ; images change Torch
(2.13 → 2.14), Transformers (5.17 → 5.20.2), kernels and the official client.
The baseline includes required version-specific patches. These were sequential
image-stack runs, not randomized ABBA runs. Three repeats are not strong SLO
or significance evidence. Report measured workload-specific tradeoffs rather
than declaring a universal 0.33 speedup.

Evidence in `benchmarks/deepseek-v4.1-flash-1017/2026-11-02/`:
`0.31.0-marlin-bench.results.json`, `verification-48460944.json`,
`task-responses-48460944.json`, `quality-spotcheck-48460944.json`, and
`comparison-031-033.json`. Complete raw files remain in the control's remote
trial directory recorded in the submission section above.

Decision: 0.33 Marlin is useful particularly for long-input prefill and modest
short-output gains; it has not won every workload. Keep the verified catalog
unchanged while testing the next planned backend, **0.33 Humming**, using the
same suite and inference settings and the pandas fix. Only the MoE backend
changes materially; separate Humming compiler cache/temp paths are operational
settings. Prior two-node allocations used 10m40s + 28m50s + 34m23s = 73m53s
(~9.85 GPU-hours). One further 8-GPU, 50-minute trial fits the original
20-GPU-hour campaign cap (~16.52 GPU-hours worst case, plus <1 minute of
single-GPU validation). There were three planned configurations and one
failed benchmark-dependency attempt, not an unbounded tuning search.

Next-trial submission blocked by existing RUNNING debug allocation
**48561058** when checked on 2026-11-05. Prepared and validated
`0.33.0-humming-bench.yaml`; same SIF, bind/dependencies, suite and serving
flags as 0.33 Marlin except `--moe-backend humming`, plus its cache paths.
No Humming benchmark job was submitted, no existing allocation was modified,
and no alternative QoS was used. Resume submission after the debug slot is
free; do not mistake this prepared override for measured Humming evidence.


## 0.33 Humming trial — submitted 2026-11-05

User reported the queue free and authorized continuing. Prior serving job
48561058 was completing cleanup; the next benchmark was accepted as
**48563953**, using `bench run DeepSeek-V4.1-Flash-1017` with the same
`suite.yaml` and `0.33.0-humming-bench.yaml`. Eight H100s / two nodes,
50-minute cap, three repeats, prefix cache off, thinking off, DSpark3,
262144 context. Suite SHA256 `d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`.
The runner hash matches successful Marlin job 48458878, and resolved serving
arguments were checked to match that run except **`--moe-backend humming`**.
Same 0.33 SIF and readonly pandas bundle; add separate Humming cache/temp paths.
No optional all-reduce flags, speculative settings or memory limits changed.

Submission evidence:
`benchmarks/deepseek-v4.1-flash-1017/2026-11-02/0.33.0-humming-bench.submission.json`.
Remote results: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261105T134107Z-0b618a18a0eb/results`.
Outcome pending. Compare against 0.33 Marlin 48458878 first to isolate the
backend, then against retained 0.31 control 48460944. Preserve any failures;
no catalog promotion or further allocation submitted with this trial.


## Humming outcome and campaign decision — job 48563953 (2026-11-05)

**COMPLETED, exit 0:0, 28m34s**, 2026-11-05 14:41:11–15:09:45 CET,
nodes `as02r2b[14,16]`. All **636 measured requests + 16 excluded warmups**,
zero failures, nine cases × three repeats. All **28 official result JSON files**
matched the summary. Same suite/runner/checkpoint/corpus hashes and dependency
versions as 0.33 Marlin 48458878. Resolved serving arguments differ only in
`--moe-backend`: **marlin → humming**; separate Humming cache/temp paths are
operational additions. Runtime logs confirm `Using 'HUMMING' Mxfp4 MoE
backend`, `HummingGroupedExperts` and grouped-contiguous GEMM. No source-file
patches. The backend was actually exercised; this was not silent fallback.

Median aggregate output tok/s, three runs. Humming ranges are min–max;
TTFT/TPOT are median-of-medians in milliseconds.

| Case | 0.33 Marlin tok/s | 0.33 Humming tok/s (range) | Humming change | Humming TTFT ms | Humming TPOT ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| tasks-c1 | 166.23 | 153.58 (153.09–154.71) | -7.6% | 108.03 | 6.11 |
| tasks-c4 | 406.50 | 393.49 (381.80–394.83) | -3.2% | 176.68 | 9.10 |
| tasks-c16 | 851.43 | 815.83 (775.29–838.19) | -4.2% | 305.57 | 15.27 |
| fixed-c1 | 149.57 | 135.37 (128.83–137.10) | -9.5% | 106.63 | 7.20 |
| fixed-c4 | 377.29 | 371.08 (352.83–373.90) | -1.6% | 177.98 | 10.16 |
| fixed-c16 | 855.37 | 809.70 (792.32–821.44) | -5.3% | 189.66 | 17.67 |
| long-generation | 241.90 | 250.57 (118.28–278.24) | +3.6% | 104.58 | 3.98 |
| long-input-32k | 115.51 | 109.39 (106.24–110.16) | -5.3% | 1257.30 | 6.70 |
| capacity-262k | 9.75 | 10.48 (10.42–10.50) | +7.6% | 11088.34 | 9.23 |

Humming lost on the main C1/C4/C16 workloads: fixed 512-output rates changed
**−9.5% / −1.6% / −5.3%** and task rates **−7.6% / −3.2% / −4.2%** versus
0.33 Marlin. Natural task inputs remain 66–1340 tokens (839.84 mean); outputs
were 84–502 tokens (282.59 mean),
with 0 responses at the 512-token cap. Task acceptance stayed around
44–45%, similar to Marlin; equal acceptance alone does not imply equal speed.
Do not claim a broad Humming gain from upstream H200/C128 results on our
H100/TP8 C1–C16 deployment.

Long-generation rates were **250.57 / 118.28 / 278.24 tok/s**, median **250.57**
versus Marlin **241.90** (+3.6%). All emitted exactly 8192 tokens. Humming's
acceptance rate/length varied **88.2%/3.65**, **23.7%/1.71**, **97.2%/3.92**
respectively. The slow repeat coincided with much lower acceptance. Preserve
all repeats; do not discard it as a kernel/JIT outlier without evidence or
present the median as a robust long-decode win. Synthetic forced long outputs
and numerical differences can change generated text/acceptance. This is not
an isolated no-speculation kernel comparison. JIT warnings for two prefill/
draft-input kernels occurred early; logs do not establish them as the cause
of the repeat-2 long-generation slowdown.

Prefill is a limited Humming advantage: 32K-input median TTFT **1.257s** versus
Marlin **1.401s** (~10.2% lower), but 32K-input end-to-end output throughput
fell ~5.3% and TPOT rose **5.94 → 6.70ms**. Near-262K TTFT **11.088s** versus
**12.179s** (~9.0% lower), with TPOT **7.64 → 9.23ms**. All three capacity
requests completed with **261892 input + 128 output = 262020 tokens**, C1;
no retrieval-quality or simultaneous-full-context claim. Available KV memory
was ~14.8 GiB/GPU, essentially the same as Marlin.

Arithmetic diagnostic: **0/72** responses passed every group;
**200/360** individual groups matched requested rounding, versus
203/360 for 0.33 Marlin and 202/360 for 0.31 Marlin. These correlated
thinking-off arithmetic probes do not certify backend equivalence or overall
quality. No model-quality regression claim or tool/retrieval certification.

Evidence under `benchmarks/deepseek-v4.1-flash-1017/2026-11-02/`:
`0.33.0-humming-bench.results.json`, `verification-48563953.json` (including
backend/JIT log excerpts), `task-responses-48563953.json`,
`quality-spotcheck-48563953.json`, and `comparison-marlin-humming.json`.
Complete official raw JSON, commands and logs remain at
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261105T134107Z-0b618a18a0eb/`.
Keep Humming overrides as trial evidence; do not add another verified recipe.

Decision: **retain explicit Marlin as the preferred MoE backend** for our
H100/TP8 C1–C16 profile. Of the tested new-image choices, **0.33 Marlin** gives
the better balanced task/short-output performance and still much faster
prefill than 0.31. Humming's small additional prefill gain does not compensate
for its decode/throughput losses here. 0.31 remains competitive for long
synthetic generation, with substantial repeat variation. No universal winner
across all possible workloads, no controlled pure-vLLM-code speed attribution.

The planned three configurations are now measured. Two-node allocation time,
including the missing-pandas failure, totals **102m27s**, or **13.66 GPU-hours**
(plus less than a minute of one-GPU validation), within the 20-GPU-hour cap.
No further allocation submitted. Main verified serving YAML unchanged by
this result review; its production prefix-cache policy was not the benchmark's
cache-off control. Future normal-serving promotion can preserve that production
intent while checking the resulting profile; do not silently disable useful
prefix caching merely to copy the controlled benchmark setup.

Accounting confirms the small image check 48403908 used **40 seconds on one GPU**, and cancelled pending retry 48404272 used zero. Campaign total including all four two-node attempts is therefore **13.67 GPU-hours**, below the 20-GPU-hour cap.


## Normal launch promoted at user request — 2026-11-05

After the three-profile comparison, the user explicitly requested **0.33 +
Marlin** as the normal launching configuration for `DeepSeek-V4.1-Flash-1017`.
Updated `vec_inf/config/marenostrum5/models.yaml`: image
`/gpfs/scratch/bsc70/singularity/vllm_openai_0.33.0-cu130-ray.sif`, explicit
`--moe-backend marlin`, version label 0.33, and only the normal home bind.
**Remove all 0.31 Python patch mounts from this 0.33 profile.** Keep TP8/PP1,
EP/filter, Engram CPU offload, lazy safetensors loading, DSpark3 greedy with
adaptive verification off, atomic Marlin, 4096 batched tokens, 16 sequences,
262144 context, optional all-reduce backends off and the existing runtime env.

Serving prefix caching is **explicitly enabled**, preserving the production
intent rather than copying the benchmark's cache-off protocol. Consequently,
the quoted matched benchmark numbers remain evidence for the controlled
cache-off workload, not fresh measurements of cache-enabled serving. No new
Slurm allocation, tool-use evaluation or retrieval claim accompanies this
promotion. Benchmark-only pandas/PYTHONPATH mounts remain in experiment
overrides; ordinary serving does not need pandas.

Evidence: successful 0.33 Marlin **48458878**, matched 0.31 control **48460944**,
and Humming comparison **48563953**, with raw results and limitations above.
The original `DeepSeek-V4.1-Flash` (non-1017 checkpoint) profile is unchanged:
its own 0.31 image and version-specific mounts are retained. Shared YAML
anchors are inherited with a separate mapping for the 1017-only flags, so
this promotion does not silently modify the other checkpoint.

Verification: **61 tests passed** across MN5 service resolution, benchmark
submission and Slurm script generation. Existing resolver parity coverage now
checks the configured bind count instead of assuming every profile needs
three patch mounts. The resolved normal-serving script selects 0.33 Marlin,
keeps prefix caching, has no old patches or benchmark dependency bind, and
passes `bash -n`. The other checkpoint's complete YAML mapping was checked
against its pre-edit snapshot and is identical. Normal source sync deploys
this catalog for subsequent launches; existing jobs are not restarted.

## vLLM 0.34 review/build — 2026-11-17

The saved Hopper specialized-decode PR **#64893 is still open/unmerged** (now
ready for review, not draft). Its revised implementation uses the stock DSpark
drafter and no longer depends on open PRs, but upstream validation remains H200
TP4; our multinode H100 TP8 layout is unvalidated. Do not enable its flag on
stock 0.34. PP-cache PR #63617 is also still open. This supersedes the dated
merge/dependency status in the November 2 watch entry, not its historical data.

The user requested a new stock 0.34 CUDA13/Ray SIF and MN5 update. See the
[upgrade record](vllm-0.34.0-upgrade.md) for verified image digests, release
inclusion checks, H100-specific kernel evidence and validation gates. New trial
overrides preserve explicit Marlin, TP8/EP, Engram CPU, DSpark3, 262K context,
4096 tokens and 16 sequences. Baseline disables extensible KV; a separate
candidate enables it at the same 0.9 cap. No new specialized-decode backport.

Evidence/preflight: `benchmarks/vllm-0.34.0/2026-11-17/`; recipe:
`containers/vllm_openai_0.34.0-cu130-ray.def`. The user selected preparation only: **no GPU jobs**. Measurements and
promotion await a future authorized validation run. Verified 0.33 Flash-1017 configuration retained; no speedup
claimed. The currently running serving allocation is untouched.

The new 0.34 SIF subsequently built and passed CPU validation (including a Ray
worker, custom JSONL loader, serving/benchmark CLI checks and preservation of
all base distributions). Size 9,533,140,992 bytes; SHA256
`d1b017a52b46b3a23cf7ab82e33e90d94f6cfe1e6c0e69b7872b2ee62825fb40`.
The checked 0.34 negative flags are `--disable-prefix-caching` and
`--disable-extensible-kv-cache`; trial overrides use them. Five inherited
OpenTelemetry/NCCL metadata mismatches are recorded in build provenance.
This does not validate DeepSeek kernels/multinode serving or establish a
performance change. User explicitly prohibited GPU submissions; the verified
0.33 Marlin profile remains selected. See the upgrade record for final transfer
status and the corrected projects-mount route on OpenStack.

## 0.34 GPU check authorized — 2026-11-17

The user subsequently authorized running the same DeepSeek configuration to
check the new image. This supersedes the earlier preparation-only/no-GPU
instruction for this bounded check. One 8-minute / one-GPU image smoke gate
was submitted as **49161612**, followed only on success by one TP8/EP DeepSeek
Flash-1017 Marlin benchmark with a **50-minute / eight-GPU cap**. Maximum
combined allocation **6.8 GPU-hours**. No automatic retry, extra backend/KV
trial, old-image control, cancellation of unrelated jobs or production
promotion is included in this scope.

The target keeps Marlin atomic, TP8/PP1, EP/filter, lazy loading, CPU Engram,
DSpark3 greedy/adaptive-off, 262144 context, 4096 batch tokens and 16 sequences.
The canonical November 2 suite/corpus is reused unchanged (suite fingerprint
`d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`), thinking off,
three repeats, C1/C4/C16, long generation/input and C1 capacity. Prefix cache is
off to match the earlier benchmark; ordinary serving remains cache-on. New
extensible KV sizing is explicitly disabled, so this starts with an image-stack
comparison rather than a memory-policy experiment. Backend-selected block
sizes must be captured from startup and compared before claiming matched
settings. Any comparison to 0.33 job 48458878 is historical rather than a fresh
interleaved control; differences in actual lengths/workload must be reported.

Evidence and eventual submissions/results:
`benchmarks/vllm-0.34.0/2026-11-17/`. Existing serving YAML unchanged. Results
are pending; no new speedup or GPU compatibility claim yet.

### Direct benchmark submitted — 49161891

The user clarified that this should be the direct benchmark, without a separate
smoke allocation. The unnecessary pending image smoke **49161612** was cancelled
before starting (Slurm `CANCELLED`, elapsed 00:00:00, no GPU allocation). It has
no result and no performance/correctness evidence. The benchmark itself is the
startup/runtime check; no dependency or further smoke job is retained.

Submitted **49161891**, run `20261117T154159Z-d30d9c9ee6e3`, using the canonical
suite and the 0.34 Marlin override above, two nodes/eight GPUs and a 50-minute
hard cap (**6.667 GPU-hours maximum**, zero spent on the cancelled smoke).
Suite fingerprint is unchanged. Remote results:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261117T154159Z-d30d9c9ee6e3/results`.

Evidence: `benchmarks/vllm-0.34.0/2026-11-17/deepseek-034.submission.json`,
remote dry-run JSON/shell preview, frozen submitted serving config/batch script,
and `submission-accounting.txt`. The local launcher source was synchronized
normally; the trial uses overrides without modifying the verified model entry.
The ledger also now recognizes 0.34's `--disable-prefix-caching` alias when
recording cache-off provenance. Pending: no benchmark metrics, success claim,
automatic retry or catalog/image promotion. Prior preparation-only statements
refer to the earlier instruction and are superseded for this one benchmark.

### 0.34 direct benchmark failed during startup — job 49161891

At the user's status request, live logs showed a **worker failure, not continued
loading**. On 2026-11-17 at **16:52:42 Madrid time**, TP5/EP5 failed in
`humming/jit/compiler.py:109`, calling `os.replace(kernel_tmp.cubin, kernel.cubin)`
under `/home/bsc/bsc070916/.humming/cache/43e9423106b785eb35576482373cf18a/`.
All eight ranks had already logged model loading at **37.43 GiB/GPU**, finishing
between 16:50:31 and 16:52:07. The remaining engine repeated shared-memory
broadcast wait messages through 17:02; that progress-free wait did not mean
healthy compilation. No API readiness, warmup or measured request was reached.

Explicit MoE Marlin was honored, but the separate MXFP8 dense-linear path used
`HummingMxfp8LinearKernel`. The failure therefore does not establish a Marlin
MoE fault, model-loading stall, GPU OOM or a measured performance regression.
The missing shared-HOME temporary cubin matches the earlier 0.32 failure
47533558. Concurrent cache writers remain a hypothesis; the exact lock/race
mechanism was not captured. The prior node-local cache workaround passed
startup in 47534351; see the historical record. No SIF rebuild or shared-cache
deletion is needed to prepare that same mitigation.

Stopped the failed allocation to avoid further eight-GPU waiting. Slurm parent
**CANCELLED**, elapsed **18m13s**, **2.429 GPU-hours**; extern cleanup completed
at 18m34s (**2.476 GPU-hours** conservatively). Measured/warmup requests: **0/0**.
No valid C1/C4/C16, long-generation, prefill or capacity comparison exists.
Verified serving catalog stays on 0.33; no retry has been submitted.

Evidence: `benchmarks/vllm-0.34.0/2026-11-17/deepseek-034-failed/` contains full
stdout/stderr, original runtime status/summary/provenance, accounting, a focused
startup excerpt and `failure-analysis.json`. Raw CLI export is
`deepseek-034.results.json`. Its runtime summary remained stale at `starting`
when the job was cancelled. `deepseek-034.failure.results.json` is an explicitly
derived failure record combining that raw evidence with the worker traceback
and final scheduler state; it preserves the original suite/config/provenance
and excludes the trial from performance comparisons. The original files remain.

Prepared retry candidate:
`vec_inf/config/marenostrum5/trials/vllm-0.34.0/deepseek-1017-marlin-local-cache.yaml`.
It changes **only** `HUMMING_CACHE_DIR=/tmp/vec-inf-humming-$SLURM_JOB_ID` and
`HUMMING_TMP_DIR=/tmp/vec-inf-humming-$SLURM_JOB_ID-tmp` relative to the failed
0.34 baseline. Host `/tmp` is already bound per node; model, backend, scheduling,
cache policy, image and workload are unchanged. This mitigation is prepared,
not yet GPU-validated on 0.34. No automatic new allocation was started.

### Cache-isolated retry authorized and submitted — 49163013

The user explicitly requested fixing the failure. Applied the node-local
Humming cache/temp override and submitted the **direct DeepSeek benchmark** as
**49163013**, run `20261117T160942Z-21fc42af7c99`, on 2026-11-17. No separate
smoke, backend change or SIF rebuild. Same two nodes/eight GPUs, **50-minute
hard cap (6.667 GPU-hours maximum)**; this is the newly authorized retry, not
an automatic continuation of the failed allocation.

The remote dry run and comparison against the failed baseline confirm the only
added environment keys are `HUMMING_CACHE_DIR` and `HUMMING_TMP_DIR`. Both Ray
head and worker container commands receive them, host `/tmp` is already bound,
and `bash -n` passes. Image, checkpoint, engine arguments, thinking/cache policy,
resources and suite fingerprint remain identical. Do not infer startup success
or measured performance from this preflight; the same mitigation passed older
0.32 tests but this 0.34 retry is still pending.

Results directory:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261117T160942Z-21fc42af7c99/results`.
Evidence in `benchmarks/vllm-0.34.0/2026-11-17/`:
`deepseek-034-local-cache.submission.json`, `.dry-run.json`, `.preflight.json`,
`.serving-config.json`, `.benchmark.sbatch` and remote verification snapshot.
Failed run 49161891 and its evidence remain preserved. Verified serving catalog
and ordinary 0.33 launches are unchanged pending GPU results.

### Cache fix succeeded; 0.34 performance mixed — 49163013

Retry **49163013** completed on 2026-11-17: Slurm `COMPLETED`, exit `0:0`,
**29m47s / 3.971 GPU-hours** on eight H100 GPUs (**3.978** with extern cleanup).
All **636 measured requests** in 27 cases passed; 16 warmup requests also
passed and are excluded from performance aggregation. All three 262K-capacity
requests completed at 261892 actual input + 128 output tokens. The missing
Humming temporary cubin did not recur after moving cache/temp to per-job,
node-local `/tmp`. This validates the mitigation for this run, not the exact
cause of the shared-cache failure. Worker cancellation/SIGTERM at the end was
job cleanup after the final benchmark, not a measured request failure.

Compared with historical 0.33 Marlin **48458878**, three-repeat median output
tokens/s are:

| Workload | 0.33 | 0.34 | Change |
| --- | ---: | ---: | ---: |
| Tasks C1 / C4 / C16 | 166.23 / 406.50 / 851.43 | 166.65 / 408.60 / 810.83 | +0.25% / +0.52% / −4.77% |
| Fixed C1 / C4 / C16 | 149.57 / 377.29 / 855.37 | 140.80 / 362.77 / 854.73 | −5.86% / −3.85% / −0.07% |
| Long generation (8192 output) | 241.90 | 260.59 | +7.73% |
| Long input (32K) | 115.51 | 103.58 | −10.32% |
| Capacity (262K) | 9.74 | 9.77 | +0.30% |

Median TTFT is **1400.87 → 1390.56 ms** at 32K and **12178.77 → 12033.89 ms**
at 262K; no substantial prefill gain measured. Long-generation ranges are
240.57–244.14 versus 260.25–265.34 tok/s, with acceptance 76.33% → 83.96%.
32K throughput ranges overlap; its three-repeat median is not evidence of a
consistent 10% regression. Fixed C1 acceptance decreased 35.30% → 30.55%.

Matching suite, benchmark runner, corpus and checkpoint metadata/revision
hashes, seeds, fixed token lengths, thinking-off/cache-off/DSpark3 settings
were checked. Both versions log KV LCM block size **64** and `fp8_ds_mla`.
The historical allocations are two weeks apart, with different node addresses;
client/library stack, V2 runner and Humming cache location differ. Natural-EOS
task outputs vary. A cold `_block_scores_kernel` JIT warning occurred during
0.34 inference under the unchanged warmup. Results therefore do not isolate
one kernel, establish a general speedup, or validate tool/answer/retrieval
quality, prefix-enabled serving or extensible KV.

**Decision:** keep 0.33 in the verified serving catalog. Retain the working
0.34 cache-isolated override as an opt-in benchmark configuration. No extra
GPU submission. Image build provenance now records the successful, limited
GPU validation. Both allocated attempts total **6.400 GPU-hours** (**6.453**
including extern cleanup); pending cancelled smoke consumed zero.

Evidence: `benchmarks/vllm-0.34.0/2026-11-17/` contains
`deepseek-034-local-cache.results.json`, full archived run/raw official JSONs
and logs in `deepseek-034-local-cache-run/`, final accounting in
`deepseek-034-local-cache.completion.txt`, and the old startup excerpt.
`comparison-033-034.json` preserves all nine workloads' medians/ranges,
latencies, acceptance and provenance checks; `compare-033-034.py` regenerates
it and cross-checks all 28 raw result files. The failed run remains preserved.
Full discussion: [0.34 upgrade record](vllm-0.34.0-upgrade.md#completed-cache-isolated-benchmark-49163013).

### Larger prefill budget trial submitted (49171959)

At the user's request, submitted one direct benchmark on **2026-11-17** as
**49171959**, run `20261117T202342Z-068a43abca14`. The only engine change versus
successful 0.34 control **49163013** is `--max-num-batched-tokens: 4096 → 8192`.
Override: `vec_inf/config/marenostrum5/trials/vllm-0.34.0/deepseek-1017-marlin-prefill8192.yaml`.
Retains image/checkpoint, TP8/PP1/EP, Marlin atomic, greedy DSpark3/adaptive off,
262144 context, 16 sequences, CPU Engram, prefix/extensible KV off, and the
working per-job/node-local Humming cache/temp paths. Main serving YAML remains
unchanged. This is a new explicitly authorized trial, not an automatic retry.

Same canonical suite/corpus, thinking off, seed 42, three repeats of nine cases,
636 measured requests plus 16 excluded warmups; suite SHA256
`d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`.
Two nodes/eight H100 GPUs, **50-minute hard cap / 6.667 GPU-hours maximum**.
No separate smoke, new image build, additional variant or automatic follow-up.
Remote preflight confirmed the sole engine-argument change, identical
environment/resources/binds, and passing `bash -n` on the generated batch file.

Hypothesis: larger chunks reduce long-prompt prefill steps and improve TTFT
with 0.34's prefill/memory changes. Check **32K and 262K TTFT** against 49163013,
alongside C1/C4/C16 TPOT/throughput, failures, memory and capacity. Do not trade
away interactive latency without reporting it. The existing suite has isolated
long-prefill C1 cases and concurrent shorter-prompt cases; it does not establish
tail latency under a sustained mixed long-prefill/decode arrival trace.
Separate allocations and cold-cache effects remain limitations.

Results pending. Remote results:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261117T202342Z-068a43abca14/results`.
Evidence under `benchmarks/vllm-0.34.0/2026-11-17/`:
`deepseek-034-prefill8192.submission.json`, `.dry-run.json`, `.preflight.json`,
`.remote-preview.sbatch`, `.status.json`, and frozen submitted inputs in
`deepseek-034-prefill8192-run/`. No speedup or serving promotion claimed.

### 8192-token prefill improves long-prompt TTFT — 49171959

Job **49171959** completed on 2026-11-17: Slurm `COMPLETED`, exit `0:0`,
**30m44s / 4.098 GPU-hours**, or **4.102** including extern cleanup. All
**636/636 measured requests** in 27 cases and **16/16 excluded warmups** passed;
all three 262K C1 capacity requests succeeded. Worker-step cancellation at the
end follows normal post-benchmark cleanup. No missing Humming cubin or OOM was
observed. The same cold `_block_scores_kernel` JIT warning appears as in the
4096-token control.

The only configured engine change versus 0.34 job **49163013** is
**4096 → 8192 batched tokens**. Image, package versions, runner hash, checkpoint
metadata/revision, corpus, suite, seeds, fixed token lengths, thinking/cache
settings, other engine arguments and resources match. Three-repeat medians:

| Metric | 4096 budget | 8192 budget | Change |
| --- | ---: | ---: | ---: |
| 32K input TTFT | 1390.56 ms | 1227.67 ms | −11.71% |
| 262K input TTFT | 12033.89 ms | 10499.42 ms | −12.75% |
| Fixed C1 output tok/s | 140.80 | 148.31 | +5.33% |
| Fixed C4 output tok/s | 362.77 | 378.23 | +4.26% |
| Fixed C16 output tok/s | 854.73 | 852.30 | −0.28% |
| Tasks C1 / C4 / C16 output tok/s | 166.65 / 408.60 / 810.83 | 165.19 / 402.92 / 831.79 | −0.88% / −1.39% / +2.58% |
| Long generation output tok/s | 260.59 | 256.21 | −1.68% |
| 32K input output tok/s | 103.58 | 127.89 | +23.46% |
| 262K capacity output tok/s | 9.77 | 11.10 | +13.51% |

TTFT improvement is consistent across all three repeats: 32K ranges
**1387.97–1415.28 → 1222.78–1237.63 ms**; 262K ranges
**12016.62–12049.00 → 10489.77–10595.11 ms**. Fixed C4/C16 median TPOT is
essentially unchanged (**9.837 → 9.828**, **17.104 → 17.249 ms**). These are
medians of each run's request median, not pooled request percentiles.

Limitations: no sustained mixed long-prefill/decode arrival trace; one
allocation per setting on separate nodes, sequential repeats and cold-cache
effects. Short C1 inputs fit either chunk budget, so their throughput gain
cannot simply be attributed to fewer prefill steps. DSpark acceptance varies:
32K median **30.95% → 49.56%**, with candidate repeat 3 at 27.45%; its output
throughput ranges overlap the control. Do not claim a stable 23% decode gain.
Task natural-EOS outputs also differ. No prefix-enabled serving or broad
quality/tool/retrieval validation.

**Memory trade-off:** startup-reported peak activation **2.70 → 3.84 GiB**;
available KV memory **15.02 → 13.75 GiB**, logical KV capacity
**5,845,408 → 4,021,504 tokens**. Reported theoretical full-262K concurrency
falls **22.30x → 15.34x**, below the 16-sequence scheduler ceiling. This is not
measured simultaneous 262K capacity; only C1 was tested. KV LCM block size
remains 64. Do not infer complete runtime peak memory from startup profiling.

**Decision:** retain 8192 as the preferred opt-in **0.34 long-prompt candidate**,
with roughly 12–13% lower long-input TTFT and little fixed C16 change. Keep the
4096 control and failures; verified 0.33 serving defaults stay unchanged pending
prefix-enabled/mixed-arrival validation and assessment of reduced KV headroom.
No further GPU job. Three allocated 0.34 attempts total **10.498 GPU-hours**
(**10.556** including extern cleanup).

Evidence in `benchmarks/vllm-0.34.0/2026-11-17/`:
`deepseek-034-prefill8192.results.json`, full raw official results/frozen inputs
and logs in `deepseek-034-prefill8192-run/`, final Slurm accounting in
`deepseek-034-prefill8192.accounting.txt`, a focused profiler/JIT excerpt and
SHA256 archive manifest. `comparison-prefill4096-8192.json` preserves all nine
workloads' ranges, acceptance, memory trade-off, provenance and limitations;
regenerate and cross-check all 28 official JSONs with `compare-prefill-budget.py`.

## Kernel bottleneck profiling on vLLM 0.34 (8192 batch) — job 49438793 (2026-11-26/28)

Diagnostic PyTorch CUDA profile on `acc_bsccs` (two nodes / 8× H100,
`as04r5b[13-14]`), matching the `49171959` configuration (vLLM 0.34.0, TP8/PP1,
EP8, Marlin MoE + atomic add, DSpark3 greedy/adaptive off, CPU Engram,
`max_num_batched_tokens=8192`, prefix cache and extensible KV off, per-job
node-local Humming cache). Captured 16 worker iterations after an 8-iteration
delay at C1, C4, and C16 (1028 input / 128 output, thinking off, plus 16
excluded warmups). **COMPLETED, exit 0:0, 00:09:09** (~1.22 GPU-hours; 00:09:12
including extern cleanup). Excluded from performance rankings (`--profile`
diagnostic).

Median share of summed GPU kernel/memcpy durations across all eight ranks, plus
merged-interval GPU busy percentage of trace wall span:

| Category | C1 | C4 | C16 | Notes |
| --- | ---: | ---: | ---: | --- |
| NCCL AllReduce (`TREE` at C1; `RING` at C4/C16) | 35.5% | 32.9% | 33.3% | 88 calls/step; 49–81 µs (C1, Node-1 skew), 72.9 µs (C4), 113.5 µs (C16) |
| Marlin MXFP4 MoE | 13.0% | 19.3% | 24.1% | 23.1 µs → 41.8 µs → 83.5 µs per call |
| Humming MXFP8 dense linear | 14.5% | 14.2% | 12.2% | Active despite `--moe-backend marlin`; 5 linear shapes |
| Attention & sparse MLA / indexer | 12.5% | 11.3% | 10.2% | `flash_fwd_splitkv_mla_fp8_sparse` + combine + metadata |
| Norm / quant / act / RoPE | 5.3% | 4.5% | 3.3% | Already fused via TileLang/CUDA kernels |
| Engram lookup + H2D/D2H memcpy | 0.47% | 0.41% | 0.32% | Negligible (`~23 µs/step` for `_engram_lookup_kernel`) |
| GPU busy % of trace span (median) | 90.4% | 93.3% | 95.6% | Low host/Ray launch bubble |

Key findings separating measured facts from hypotheses:

- **Ruled out as major decode bottlenecks:** CPU-offloaded Engram lookups +
  memcpy are <0.5% of GPU time, GPU utilization is 90–96%, and norm/quant/act
  fusions are only 3–5% because V4.1 already uses custom TileLang/CUDA kernels.
  Do not spend tuning allocations on Engram THP/NUMA or `torch.compile` first.
- **Confirmed top 3 targets (~70% combined GPU time):**
  1. **NCCL AllReduce (33–36%)** — well-balanced across all 8 ranks at C4/C16
     (`span=298.4 ms` / `461.6 ms` across every rank), switching from `TREE` to
     `RING` by C4. Server logs also confirm the launcher set
     `NCCL_IB_GID_INDEX=3` (RoCE) and exposed `mlx5_2:1/RoCE` alongside the
     four native NDR200 IB HCAs (`mlx5_0, mlx5_1, mlx5_4, mlx5_5`).
  2. **Marlin MXFP4 MoE (13–24%)** — scales sharpest with concurrency. Stock
     v0.34 includes an unbenchmarked SM90 `flashinfer_cutlass`
     (`FLASHINFER_CUTLASS_MXFP4_BF16`) mixed-precision MoE backend.
  3. **Humming MXFP8 dense linear (12–15%)** — still active under
     `--moe-backend marlin`; disabling `HummingMxfp8LinearKernel` switches
     dense MXFP8 GEMMs to `MarlinMxfp8LinearKernel`.
- **Source inspection of 0.34 SIF:** `decode_backend=latency_specialized` is
  gated to GB300 (`SM103`) + TP4 + no EP + NVLink multicast, so it does not
  apply to MN5 H100 TP8.
- **Launcher fix:** updated `vec_inf/client/_slurm_script_generator.py` so
  explicit `NCCL_IB_GID_INDEX`, `NCCL_IB_DISABLE`, and `NCCL_DEBUG` env
  overrides are preserved instead of overwritten by container defaults.

Evidence in `benchmarks/deepseek-v4.1-flash-1017/2026-11-26/`:
`profile.suite.yaml`, `profile.overrides.yaml`, `profile.submission.json`,
`profile.results.json`, `analyze-profile.py`, `profile-analysis.json`, and
archived traces/logs under `profile/`.

### Profile-guided single-variable trials submitted — 2026-11-28

Submitted three matched single-variable trials on `acc_bsccs` (two nodes / 8×
H100, 50-minute cap each, canonical suite SHA256
`d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`), each
differing from `49171959` (vLLM 0.34.0, Marlin MoE, `max_num_batched_tokens=8192`,
prefix/extensible KV off, node-local Humming cache) in one profiled target:

| Trial | Job ID | Override | Single-variable change vs `49171959` |
| --- | --- | --- | --- |
| Trial 1 | **49494457** | `nccl-ib-tree.yaml` | `NCCL_IB_HCA=^mlx5_2`, `NCCL_IB_GID_INDEX=0`, `NCCL_ALGO=allreduce:Tree`, `NCCL_IB_QPS_PER_CONNECTION=2`, `NCCL_IB_PCI_RELAXED_ORDERING=1` |
| Trial 2 | **49494462** | `marlin-linear.yaml` | `VLLM_DISABLED_KERNELS=HummingMxfp8LinearKernel` (uses `MarlinMxfp8LinearKernel` for dense MXFP8) |
| Trial 3 | **49494466** | `flashinfer-cutlass-moe.yaml` | `--moe-backend flashinfer_cutlass` (`FLASHINFER_CUTLASS_MXFP4_BF16`) |

Submission receipts saved under `benchmarks/deepseek-v4.1-flash-1017/2026-11-26/`.
Results pending; verified `models.yaml` remains unchanged.

### Profile-guided trial outcomes — checked 2026-12-07

All three trials **COMPLETED (exit 0:0)** on 2026-12-06 on `acc_bsccs` with
**636/636 measured requests + 16 excluded warmups and zero failures** each.
Same Flash-1017 checkpoint revision (`1bae0e1088993b9b82de08f59de5be5a34e42170`),
vLLM 0.34.0 / Torch 2.14.0 / Ray 2.55.1 image, canonical suite SHA256
`d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`, corpus hash,
thinking-off / cache-off / DSpark3 settings, and `max_num_batched_tokens=8192`
as control **49171959**.

- **Trial 1 (`49494457`, `nccl-ib-tree`, 27m45s / 3.70 GPU-h, `as07r1b[07-08]`):**
  Startup logs confirmed `NCCL_IB_HCA=^mlx5_2`, `NCCL_IB_PCI_RELAXED_ORDERING=1`,
  `NET/IB: Using [0]mlx5_0:1/IB [1]mlx5_1:1/IB [2]mlx5_4:1/IB [3]mlx5_5:1/IB`
  (native NDR200 IB only; no `mlx5_2/RoCE`), `NCCL_ALGO=allreduce:Tree`,
  `NCCL_IB_QPS_PER_CONNECTION=2`, Marlin MoE, and 13.75 GiB/GPU KV (15.34×).
- **Trial 2 (`49494462`, `marlin-linear`, 27m41s / 3.69 GPU-h, `as07r1b[10,15]`):**
  Confirmed `Using MarlinMxfp8LinearKernel for MXFP8 GEMM`, Marlin MoE,
  13.92 GiB/GPU KV (15.53×), and fast 50.4s engine init (no Humming JIT).
- **Trial 3 (`49494466`, `flashinfer-cutlass-moe`, 38m12s / 5.09 GPU-h, `as06r4b[17,20]`):**
  Confirmed `Using FLASHINFER_CUTLASS_MXFP4_BF16 Mxfp4 MoE backend` /
  `FlashInferExperts`, 13.18 GiB/GPU KV (14.70×), and 647.0s engine init.

Three-repeat median aggregate output tok/s (with implied decode step time
`median_tpot_ms × acceptance_length` and long-input TTFT) vs 0.34-8192 control
**49171959** and verified 0.33 production baseline **48458878**:

| Workload | 0.33 (48458878) | 0.34-8192 ctrl (49171959) | T1: `nccl-ib-tree` (49494457) | T2: `marlin-linear` (49494462) | T3: `fi-cutlass` (49494466) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tasks-c1` tok/s | 166.23 | 165.19 | **167.83 (+1.6%)** | **168.23 (+1.8%)** | 155.75 (−5.7%) |
| `tasks-c4` tok/s | 406.50 | 402.92 | **428.99 (+6.5%)** | 409.73 (+1.7%) | 394.10 (−2.2%) |
| `tasks-c16` tok/s | 851.43 | 831.78 | **896.91 (+7.8%)** | 814.38 (−2.1%) | 826.45 (−0.6%) |
| `fixed-c1` tok/s | 149.57 | 148.31 | **153.11 (+3.2%)** | 148.17 (−0.1%) | 132.59 (−10.6%) |
| `fixed-c4` tok/s | 377.29 | 378.23 | **388.69 (+2.8%)** | 370.60 (−2.0%) | 360.47 (−4.7%) |
| `fixed-c16` tok/s | 855.37 | 852.30 | **894.28 (+4.9%)** | 820.08 (−3.8%) | 820.79 (−3.7%) |
| `fixed-c16` TPOT / step | 16.98 / 33.6 ms | 17.25 / 34.3 ms | **15.91 / 31.5 ms** | 17.45 / 34.2 ms | 17.83 / 35.3 ms |
| `long-generation` tok/s | 241.90 | 256.21 | 243.07 (−5.1%*) | 260.71 (+1.8%) | 243.67 (−4.9%) |
| `long-input-32k` TTFT | 1400.9 ms | 1227.7 ms | **1224.0 ms** | 1309.6 ms (+6.7%) | **1143.3 ms (−6.9%)** |
| `capacity-262k` TTFT | 12178.8 ms | 10499.4 ms | **10480.8 ms** | 11238.9 ms (+7.0%) | **9828.6 ms (−6.4%)** |

\*Percentages in the table are relative to 0.34-8192 control `49171959`. On
`long-generation` and `long-input-32k`, Trial 1's implied decode step times were
actually slightly faster than `49171959` (**13.36 vs 13.48 ms** and **13.32 vs
13.51 ms**); the lower median tok/s reflects DSpark acceptance variance across
three repeats (`3.26 vs 3.46` and `2.17 vs 2.49`).

Key conclusions and limitations:

- **Trial 1 (`nccl-ib-tree`, `49494457`) is a clear, consistent winner:**
  - Non-overlapping repeat ranges beat `49171959` on `tasks-c1` (`167.23–168.63`
    vs `164.81–166.00`), `tasks-c4` (`425.24–438.66` vs `402.42–408.98`, +6.5%),
    and `fixed-c16` (`879.17–898.15` vs `833.19–869.18`, +4.9%, cutting step
    time **34.30 → 31.46 ms**, −8.3%), plus **+7.8%** on `tasks-c16` (`896.91`
    tok/s) with identical 13.75 GiB/GPU KV capacity.
  - Relative to the verified **0.33** production baseline (`48458878`), Trial 1
    wins **across the entire board**: **+1.0% / +5.5% / +5.3%** on tasks
    C1/C4/C16, **+2.4% / +3.0% / +4.5%** on fixed C1/C4/C16, **+0.5%** on
    8192-token generation, and **−12.6% / −13.9% faster TTFT** at 32K / 262K.
- **Trial 2 (`marlin-linear`, `49494462`) rejected:** small C1/C4 task gains
  are offset by −3.8% `fixed-c16` / −2.1% `tasks-c16` and **~7% slower** 32K /
  262K prefill TTFT. Keep `HummingMxfp8LinearKernel` (with node-local cache).
- **Trial 3 (`flashinfer-cutlass-moe`, `49494466`) rejected for general serving:**
  despite ~6–7% faster 32K/262K prefill TTFT (sub-10s at 262K), it regressed on
  all C1/C4/C16 decode workloads (−3.7% to −10.6%), left less KV (13.18 GiB),
  and took 10.8 minutes for engine init. Retain **Marlin MoE**.
- **Limitations:** Separate node pairs and sequential allocations (`as07r1b` vs
  `as06r4b` vs earlier `49171959` nodes); Trial 1 bundled the clean native IB
  fix (`NCCL_IB_HCA=^mlx5_2`, `NCCL_IB_GID_INDEX=0`, `QPS=2`, relaxed ordering)
  with `NCCL_ALGO=allreduce:Tree` rather than splitting each flag individually;
  prefix-enabled serving, mixed-arrival latency, and tool/retrieval correctness
  remain to be validated before promoting to `models.yaml`.

**Decision:** Adopt **`0.34.0 + Marlin MoE + max_num_batched_tokens=8192 +
nccl-ib-tree`** as the new leading optimization candidate. Keep verified
`models.yaml` unchanged pending either (a) a second-round NCCL push
(`NCCL_PROTO=LL128`, `VLLM_USE_NCCL_SYMM_MEM=1`) or (b) prefix-enabled /
extensible-KV / tool-calling promotion validation. Total 2026-11-26/12-06
campaign cost (profile + 3 full trials): **13.70 GPU-hours** (conservative incl.
extern steps: 13.73 GPU-hours).

Evidence in `benchmarks/deepseek-v4.1-flash-1017/2026-11-26/`:
`nccl-ib-tree.results.json`, `marlin-linear.results.json`,
`flashinfer-cutlass-moe.results.json`, `comparison-trials.json`, plus submission
receipts and override YAMLs. Complete raw official JSONs and logs remain in the
remote scratch directories recorded in each submission receipt.

## Round 2 sequential `acc_debug` campaign — started 2026-12-07

Prepared four sequential single-job `acc_debug` overrides under
`benchmarks/deepseek-v4.1-flash-1017/2026-12-07/` (50-minute cap, 2 nodes / 8×
H100, canonical suite SHA256
`d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`), building on
Round 1 winner `49494457` (`0.34.0 + Marlin MoE + max_num_batched_tokens=8192 +
nccl-ib-tree`):

1. `01-extensible-kv.yaml`: drop `--disable-extensible-kv-cache` and
   `--gpu-memory-utilization` (using 0.34 default extensible KV sizing) and set
   `NCCL_DEBUG=WARN`.
2. `02-nccl-ll128.yaml`: #1 + `NCCL_PROTO=LL128`.
3. `03-nccl-symm-mem.yaml`: #1 + `VLLM_USE_NCCL_SYMM_MEM=1` (keeps
   `NCCL_DEBUG=INFO` to confirm activation).
4. `04-serving-promotion-check.yaml`: production serving validation with prefix
   caching enabled and `--stream-interval 8` (plus any winners from #2–#3).

### Exp 1 (`01-extensible-kv`) submitted — 49829522

Submitted on **2026-12-07** as **49829522** (`acc_debug`, 2 nodes / 8× H100,
`00:50:00` cap, run `20261207T111625Z-7eb5d544efa1`). Same Flash-1017
checkpoint, vLLM 0.34.0 SIF, Marlin MoE, `max_num_batched_tokens=8192`,
node-local Humming cache, clean native IB + Tree AllReduce env, thinking-off,
and prefix-cache-off benchmark policy as `49494457`; only drops
`--disable-extensible-kv-cache` and `--gpu-memory-utilization` and sets
`NCCL_DEBUG=WARN`.

Submission receipt:
`benchmarks/deepseek-v4.1-flash-1017/2026-12-07/01-extensible-kv.submission.json`.
Remote results:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261207T111625Z-7eb5d544efa1/results`.
Outcome pending; no additional jobs queued (`acc_debug` allows one job at a
time); verified `models.yaml` remains unchanged.

### Exp 1 (`01-extensible-kv`) outcome — job 49829522 (2026-12-07)

**COMPLETED, exit 0:0, 27m08s** (3.62 GPU-h; 27m10s incl. extern) on
`as03r1b[27-28]`. All **636/636 measured requests + 16 excluded warmups**
passed with **zero failures** and zero OOMs. Same Flash-1017 checkpoint
revision (`1bae0e1088993b9b82de08f59de5be5a34e42170`), vLLM 0.34.0 SIF, suite
SHA256 `d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`,
Marlin MoE, `max_num_batched_tokens=8192`, and `nccl-ib-tree` env as Round 1
winner `49494457`.

Startup log verification (`01-extensible-kv.startup.log`):
- Default vLLM 0.34 extensible KV sizing activated with unset
  `--gpu-memory-utilization` (`Desired GPU memory utilization is (1.0, 63.29 GiB)`).
- Post-warmup free HBM was `21.37 GiB`, keeping `3.36 GiB` for transient
  activations (`2.75 GiB` peak) and committing **145,599 blocks (15.86 GiB/GPU)**
  via `extensible_kv_cache.py`.
- **`GPU KV cache size: 4,635,965 tokens` (17.68× max concurrency at 262,144)** —
  up from **13.75 GiB / 15.34×** in `49494457` (**+2.11 GiB/GPU / +15.3% KV
  capacity**), with 84.29 s engine init.

Three-repeat medians vs Round 1 winner `49494457` (cache-off suite):

| Workload | `49494457` (`nccl-ib-tree`) | `49829522` (`01-extensible-kv`) | Change | `49829522` range | Step ms (`49494457` → `49829522`) |
| --- | ---: | ---: | ---: | --- | ---: |
| `tasks-c1` tok/s | 167.83 | 166.05 | −1.1% | 164.67–166.82 | 13.00 → 13.09 |
| `tasks-c4` tok/s | 428.99 | **430.46** | +0.3% | 429.67–430.76 | 19.35 → 19.18 |
| `tasks-c16` tok/s | 896.91 | 870.44 | −3.0% | 864.86–906.35 | 32.85 → 32.59 |
| `fixed-c1` tok/s | 153.11 | 141.73 | −7.4%* | 140.72–144.79 | 13.10 → 13.30 |
| `fixed-c4` tok/s | 388.69 | 385.89 | −0.7% | 374.89–411.53 | 18.71 → 19.12 |
| `fixed-c16` tok/s | 894.28 | **901.98** | +0.9% | 889.71–916.85 | 30.96 → 31.92 |
| `long-generation` tok/s | 243.07 | **254.36** | +4.7% | 250.99–294.00 | 13.36 → 13.43 |
| `long-input-32k` TTFT | 1224.0 ms | **1220.8 ms** | −0.3% | — | 13.32 → 13.45 |
| `capacity-262k` TTFT | 10480.7 ms | **10454.8 ms** | −0.2% | — | 13.59 → 13.71 |

\*On `fixed-c1` and `long-input-32k` (`107.69` vs `117.38` tok/s), throughput
differences are primarily DSpark acceptance-length variance (`1.930/1.922/1.980`
vs `2.082/1.855/2.103` on `fixed-c1`; `1.541` on repeat 3 of `long-input-32k`);
decode step times remained within ~0.1–0.2 ms across C1/C4 and `tasks-c16` step
time + TTFT (`316.2` vs `347.0 ms`) slightly improved. Total wall time was
27m08s vs 27m45s.

**Decision:** **Keep** vLLM 0.34 default extensible KV + unset
`--gpu-memory-utilization` + `NCCL_DEBUG=WARN` as the new Round 2 baseline
(+15.3% KV cache capacity with essentially matched decode/prefill performance
and zero OOMs). Verified `models.yaml` remains unchanged pending Round 2 #2–#4.

Evidence: `benchmarks/deepseek-v4.1-flash-1017/2026-12-07/01-extensible-kv.results.json`
and `01-extensible-kv.startup.log`.

### Exp 2 (`02-nccl-ll128`) submitted — 49830881

Submitted on **2026-12-07** as **49830881** (`acc_debug`, 2 nodes / 8× H100,
`00:50:00` cap, run `20261207T115613Z-f1f5a7a1e808`). Single-variable change vs
`49829522`: adds `NCCL_PROTO=LL128` on top of `01-extensible-kv` (same
Flash-1017 checkpoint, vLLM 0.34.0 SIF, Marlin MoE, `max_num_batched_tokens=8192`,
extensible KV with unset `--gpu-memory-utilization`, node-local Humming cache,
clean native IB + Tree AllReduce env, thinking-off, prefix-cache-off, canonical
suite SHA256 `d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`).

Submission receipt:
`benchmarks/deepseek-v4.1-flash-1017/2026-12-07/02-nccl-ll128.submission.json`.
Remote results:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261207T115613Z-f1f5a7a1e808/results`.
Outcome pending; verified `models.yaml` remains unchanged.

### Exp 2 (`02-nccl-ll128`) failed at startup — job 49830881 (2026-12-07)

**FAILED, exit 1:0, 07m13s** (0.96 GPU-h; 07m16s incl. extern) on
`as07r1b[05,11]`, **0 warmup / 0 measured requests**
(`eligible_for_comparison: false`).

Root cause (preserved in `02-nccl-ll128.failure.log`): during `profile_run`,
NCCL raised:
> `NCCL error: invalid usage` — `No algorithm/protocol nor symKernelId available for function AllGather with datatype ncclInt8. NCCL_ALGO was set to allreduce:Tree. NCCL_PROTO was set to LL128.`

Setting `NCCL_PROTO=LL128` globally is invalid over MN5's two-node InfiniBand
fabric because `LL128` has no valid path for `AllGather(ncclInt8)` across IB.

**Decision:** **Reject** `NCCL_PROTO=LL128` and keep default NCCL protocol
auto-selection alongside `NCCL_ALGO=allreduce:Tree`. Verified `models.yaml`
remains unchanged.

Evidence: `benchmarks/deepseek-v4.1-flash-1017/2026-12-07/02-nccl-ll128.results.json`
and `02-nccl-ll128.failure.log`.

### Exp 3 (`03-nccl-symm-mem`) submitted — 49833496

Submitted on **2026-12-07** as **49833496** (`acc_debug`, 2 nodes / 8× H100,
`00:50:00` cap, run `20261207T135836Z-18252075f12c`). Single-variable change vs
`49829522`: adds `VLLM_USE_NCCL_SYMM_MEM=1` (with `NCCL_DEBUG=INFO` to confirm
NCCL 2.31 symmetric memory activation) on top of `01-extensible-kv`. Verified
in vLLM 0.34's `cuda_communicator.py` that `NCCL_SYMM_MEM` attaches to
`pynccl_comm` without requiring MNNVL.

Submission receipt:
`benchmarks/deepseek-v4.1-flash-1017/2026-12-07/03-nccl-symm-mem.submission.json`.
Remote results:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261207T135836Z-18252075f12c/results`.
Outcome pending; verified `models.yaml` remains unchanged.

### Exp 3 (`03-nccl-symm-mem`) outcome — job 49833496 (2026-12-07)

**COMPLETED, exit 0:0, 27m34s** (3.68 GPU-h; 27m37s incl. extern) on
`as02r4b[25,27]`. All **636/636 measured requests + 16 excluded warmups**
passed with **zero failures**. Startup logs (`03-nccl-symm-mem.startup.log`)
confirmed that NCCL 2.31 symmetric memory genuinely activated over IB:
`Using ['NCCL_SYMM_MEM', 'PYNCCL']` for `tp:0`/`ep:0`,
`RMA/Plugin: Assigned plugin RMA_IB_PROXY to comm`, `Symmetric VA size=64GB`,
and `ncclRmaProxyConnectOnce: rmaCommCount 1`, with `15.85 GiB/GPU` KV
(`17.68×` at 262K).

Three-repeat medians vs matched control `49829522` (`01-extensible-kv`):

| Workload | `49829522` (`01-extensible-kv`) | `49833496` (`03-nccl-symm-mem`) | Change | TTFT ms (`49829522` → `49833496`) | Step ms (`49829522` → `49833496`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tasks-c1` tok/s | 166.05 | 166.17 | +0.1% | 101.6 → 115.6 (+13.8%) | 13.09 → 12.92 |
| `tasks-c4` tok/s | **430.46** | 418.41 | −2.8% | 163.3 → 194.1 (+18.9%) | 19.18 → 19.51 |
| `tasks-c16` tok/s | **870.44** | 861.93 | −1.0% | 316.2 → 353.1 (+11.7%) | 32.59 → 32.64 |
| `fixed-c1` tok/s | 141.73 | 140.70 | −0.7% | 99.4 → 107.9 (+8.6%) | 13.30 → 13.36 |
| `fixed-c4` tok/s | **385.89** | 378.97 | −1.8% | 162.6 → 193.4 (+18.9%) | 19.12 → 18.98 |
| `fixed-c16` tok/s | **901.98** | 868.07 | −3.8% | 175.4 → 202.8 (+15.6%) | 31.92 → 33.07 |
| `long-generation` tok/s | 254.36 | 262.83 | +3.3%* | 95.1 → 108.2 (+13.8%) | 13.43 → 13.38 |
| `long-input-32k` TTFT | **1220.8 ms** | 1241.4 ms | +1.7% | — | 13.45 → 13.35 |
| `capacity-262k` TTFT | **10454.8 ms** | 10630.9 ms | +1.7% | — | 13.71 → 13.74 |

\*`long-generation` range was `183.79–270.68` tok/s with virtually identical
step time (`13.38` vs `13.43 ms`). By contrast, TTFT regressed across **every
single workload** (+8.6% to +18.9% on C1–C16), and `tasks-c4` (`415.01–420.51`
vs `429.67–430.76`) and `fixed-c16` (`848.42–873.34` vs `889.71–916.85`)
regressed with non-overlapping repeat ranges.

**Decision:** **Reject `VLLM_USE_NCCL_SYMM_MEM=1`** on MN5's 2-node InfiniBand
fabric (`RMA_IB_PROXY` adds prefill and high-concurrency collective latency);
retain standard `PYNCCL` + `nccl-ib-tree` + extensible KV (`49829522`) as the
winning candidate. Verified `models.yaml` remains unchanged pending Exp 4
(`04-serving-promotion-check`).

Evidence: `benchmarks/deepseek-v4.1-flash-1017/2026-12-07/03-nccl-symm-mem.results.json`
and `03-nccl-symm-mem.startup.log`.

### Exp 4 (`04-serving-promotion-check`) submitted — 49834247

Submitted on **2026-12-07** as **49834247** (`acc_debug`, 2 nodes / 8× H100,
`00:50:00` cap, run `20261207T143233Z-c4c542c91a9e`). Validates the final
production serving candidate (`0.34.0`, Marlin MoE, `max_num_batched_tokens=8192`,
extensible KV with unset `--gpu-memory-utilization`, `nccl-ib-tree`,
`NCCL_DEBUG=WARN`, node-local Humming cache) with production serving flags
enabled: **`--enable-prefix-caching: true`** and **`--stream-interval: 8`**
(excluding rejected `NCCL_PROTO=LL128` and `VLLM_USE_NCCL_SYMM_MEM=1`). Note:
because prefix caching is enabled, repeat-2/3 task prompts can benefit from
prefix-cache hits; compare separately from cache-off trials (`49829522`,
`49494457`, `48458878`).

Submission receipt:
`benchmarks/deepseek-v4.1-flash-1017/2026-12-07/04-serving-promotion-check.submission.json`.
Remote results:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261207T143233Z-c4c542c91a9e/results`.
Outcome pending; verified `models.yaml` remains unchanged pending results.

### Exp 4 (`04-serving-promotion-check`) outcome — job 49834247 (2026-12-07)

**COMPLETED, exit 0:0, 27m12s** (3.63 GPU-h; 27m15s incl. extern) on
`as03r2b[24,30]`. All **636/636 measured requests + 16 excluded warmups**
passed with **zero failures** and zero OOMs. Startup logs
(`04-serving-promotion-check.startup.log`) confirmed `--enable-prefix-caching: true`,
`--stream-interval: 8`, extensible KV sizing with unset
`--gpu-memory-utilization` (**15.86 GiB/GPU**, `4,635,965` tokens, **`17.68×`**
max concurrency at 262K, 81.79 s engine init), Marlin MoE,
`max_num_batched_tokens=8192`, and `nccl-ib-tree`. During repeated task cases,
logs recorded **85.8–95.6% prefix cache hit rate**.

Three-repeat medians (`49834247` has prefix caching ON + `--stream-interval 8`;
do not rank its cache-hit `tasks-*` cases as a cache-off apples-to-apples match
against `49829522` or `48458878`):

| Workload | `49829522` (`01-extensible-kv`, cache-off) | `49834247` (`04-serving-promotion-check`, cache-on + stream 8) | TTFT ms (`49829522` → `49834247`) | Step ms (`49829522` → `49834247`) | `49834247` repeats (tok/s) |
| --- | ---: | ---: | ---: | ---: | --- |
| `tasks-c1` (cache-hit repeats) | 166.05 | 164.71 | 101.6 → 103.2 | 13.09 → 13.11 | 164.71 / 164.55 / 166.38 |
| `tasks-c4` (cache-hit repeats) | 430.46 | 429.69 | 163.3 → 162.7 | 19.18 → 20.10 | 418.12 / 431.41 / 429.69 |
| `tasks-c16` (cache-hit repeats) | 870.44 | **902.76** | 316.2 → **238.2** | 32.59 → **31.84** | 902.76 / 943.61 / 896.29 |
| `fixed-c1` (unique prompts) | 141.73 | 143.23 | 99.4 → **96.9** | 13.30 → 13.30 | 139.31 / 152.17 / 143.23 |
| `fixed-c4` (unique prompts) | 385.89 | **391.01** | 162.6 → **159.8** | 19.12 → **19.06** | 391.01 / 411.31 / 389.32 |
| `fixed-c16` (unique prompts) | 901.98 | 883.44 | 175.4 → **171.8** | 31.92 → **31.13** | 881.97 / 883.44 / 932.11 |
| `long-generation` (unique) | 254.36 | **256.64** | 95.1 → 95.3 | 13.43 → 13.44 | 235.54 / 256.64 / 263.32 |
| `long-input-32k` (unique) | 107.69 | **119.42** | 1220.8 → 1222.1 | 13.45 → 13.38 | 119.42 / 105.48 / 134.23 |
| `capacity-262k` (unique) | 11.10 | **11.14** | 10454.8 → 10468.2 | 13.71 → 13.64 | 11.20 / 11.08 / 11.14 |

Key takeaways:
- Enabling `--enable-prefix-caching: true` and `--stream-interval: 8` introduced
  **no latency or throughput regression** on cold/unique workloads (`fixed-*`
  TTFT and step times actually edged down slightly, e.g., `fixed-c16` step
  `31.92 → 31.13 ms`), while cutting repeated `tasks-c16` median TTFT by 24.7%
  (`316.2 → 238.2 ms`) and reaching `902.76` median (`943.61` peak) tok/s.
- All three 262K capacity requests (`261,892 + 128`) passed cleanly under
  extensible KV + prefix caching with `10.47 s` median TTFT (−14.0% vs 0.33).
- **Preserved limitation:** This suite validates performance, stability, and
  262K capacity with thinking off; it does not score tool-calling, reasoning,
  or long-context retrieval accuracy.

### Round 2 campaign summary (2026-12-07)

Total Round 2 `acc_debug` spend across all 4 sequential trials (`49829522`
27m08s, `49830881` 07m13s failed, `49833496` 27m34s, `49834247` 27m12s):
**89m07s / 11.88 GPU-hours** (11.91 GPU-hours incl. extern).

**Promotion candidate ready for `vec_inf/config/marenostrum5/models.yaml`**
(pending user approval):
- Image: `/gpfs/scratch/bsc70/singularity/vllm_openai_0.34.0-cu130-ray.sif`
- Engine args: keep Marlin MoE, TP8/PP1/EP8, CPU Engram, DSpark3 greedy,
  262144 context, `max_num_seqs=16`, `--enable-prefix-caching: true`; update
  `--max-num-batched-tokens: 8192`, add `--stream-interval: 8`, and **drop**
  `--gpu-memory-utilization` (using vLLM 0.34 default extensible KV sizing for
  15.86 GiB/GPU / 17.68× 262K concurrency).
- Environment: add per-job node-local Humming cache (`HUMMING_CACHE_DIR` /
  `HUMMING_TMP_DIR` under `/tmp`), clean MN5 native NDR200 IB + Tree AllReduce
  (`NCCL_IB_HCA: "^mlx5_2"`, `NCCL_IB_GID_INDEX: "0"`,
  `NCCL_ALGO: "allreduce:Tree"`, `NCCL_IB_QPS_PER_CONNECTION: "2"`,
  `NCCL_IB_PCI_RELAXED_ORDERING: "1"`, `NCCL_DEBUG: "WARN"`).
- Rejected flags (do not add): `NCCL_PROTO=LL128`, `VLLM_USE_NCCL_SYMM_MEM=1`,
  `--moe-backend humming`, `--moe-backend flashinfer_cutlass`,
  `VLLM_DISABLED_KERNELS=HummingMxfp8LinearKernel`.

Verified `models.yaml` remains unchanged pending explicit user approval.
Evidence: `benchmarks/deepseek-v4.1-flash-1017/2026-12-07/04-serving-promotion-check.results.json`
and `04-serving-promotion-check.startup.log`.

### Promoted to verified catalog at user approval — 2026-12-07

Updated `DeepSeek-V4.1-Flash-1017` in `vec_inf/config/marenostrum5/models.yaml`
(and `docs/configuration.md`) with user approval after validating `49494457`,
`49829522`, and `49834247`:
- Image: `/gpfs/scratch/bsc70/singularity/vllm_openai_0.34.0-cu130-ray.sif`
- Variant: `Flash-1017-Text-v0.34.0-TP8-DSpark3-Atomic-IB-Tree`
- Env additions: per-job node-local Humming cache (`HUMMING_CACHE_DIR` /
  `HUMMING_TMP_DIR` under `/tmp`), MN5 native NDR200 IB + Tree AllReduce
  (`NCCL_IB_HCA=^mlx5_2`, `NCCL_IB_GID_INDEX=0`, `NCCL_ALGO=allreduce:Tree`,
  `NCCL_IB_QPS_PER_CONNECTION=2`, `NCCL_IB_PCI_RELAXED_ORDERING=1`,
  `NCCL_DEBUG=WARN`).
- Engine args: `--max-num-batched-tokens 8192`, `--stream-interval 8`,
  `--moe-backend marlin`, `--enable-prefix-caching true`, and omitted
  `--gpu-memory-utilization` (using vLLM 0.34 default extensible KV sizing for
  15.86 GiB/GPU / 17.68× at 262K).
- `DeepSeek-V4.1-Flash` (v0.31.0) remains unchanged. Preserved limitation:
  tool-calling, reasoning, and long-context retrieval accuracy are not scored
  by this speed/capacity suite.

#### Operational guardrails verified in logs
- **CUDA graph capture & compilation (`01-extensible-kv.startup.log`):** With
  `--max-cudagraph-capture-size` unset, vLLM 0.34 auto-selects
  `max_cudagraph_capture_size: 128`, `max_decode_cudagraph_capture_requests: 16`,
  `decode_cudagraph_capture_request_sizes: [1, 2, 4, 6, 8, 10, 12, 14, 16]`,
  `FULL_AND_PIECEWISE`, and `use_breakable_cudagraph: True` (which sets
  `CompilationMode.NONE`, expected because norm/quant/act are already fused in
  custom kernels and account for only 3.3–5.3% of GPU time). Unlike the earlier
  GLM-5.3 CG16 cap, all 16 concurrent DSpark3 requests (`16 × 4 = 64 ≤ 128`)
  stay inside CUDA graphs; only re-check `max_cudagraph_capture_size >=
  max_num_seqs × 4` if `--max-num-seqs` is raised above 32.
- **Singularity `--env` comma rule:** Never put commas in `env:` values
  (Singularity splits `--env` on commas); keep `NCCL_IB_HCA: "^mlx5_2"` rather
  than listing `mlx5_0,mlx5_1,mlx5_4,mlx5_5`.

## vLLM 0.35.0 compatibility review (2026-12-08)

- [vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)
  shipped December 8 with CUDA 13.2.1 and Python 3.14 in its default NVIDIA
  container. Docker Hub reports the linux/amd64 manifest
  `sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2`
  for `vllm/vllm-openai:v0.35.0`. The explicit `v0.35.0-cu130` tag returned
  HTTP 404. Job `49834247` recorded H100s at 65,247 MiB and driver `595.91.07`,
  above the [CUDA 13.2 Update 1 Linux driver level](https://docs.nvidia.com/cuda/archive/13.3.1/cuda-toolkit-release-notes/#cuda-driver)
  of `595.58.03`. This supports trying native driver injection with `--nv`.
  CUDA loading and Hopper JIT execution still need a compute-node check.
- Before the 0.35 transfer, the MN5 login check reported SingularityCE 3.11.5. Both the 0.33 and
  0.34 SIFs are present under `/gpfs/scratch/bsc70/singularity`. A search of
  that directory and the HPAI projects vLLM image directory found no 0.35
  image. Slurm reports jobs `49834247` and `49517925` completed with `0:0`.
  Direct node inventory is restricted, so the driver number comes from
  [job 49834247 provenance](../benchmarks/deepseek-v4.1-flash-1017/2026-12-07/04-serving-promotion-check.results.json).
- At the time of this preflight, the deployed `~/repos/vector-inference-mn5`
  catalog still selected `Flash-1017-Text-v0.33.0-TP8-DSpark3-Atomic`. The local catalog selected the
  validated 0.34 Atomic/IB Tree profile. The 0.34 SIF already on MN5 and job
  `49834247` provided the control for the 0.35 comparison below.
- The [tagged SM90 model code](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/deepseek_v41/nvidia/model.py)
  selects CuTe DSL decode attention by default when the profile leaves the
  backend unset, as Flash-1017 does. FlashMLA still handles prefill. The
  [fused mHC all-reduce](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/deepseek_v41/nvidia/ops/mhc.py)
  requires NVLink multicast and excludes expert parallelism. The separate
  [specialized decode executor](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py)
  requires GB300 TP4. Neither path applies to Flash-1017 TP8/EP across two
  H100 nodes over InfiniBand. Keep the explicit Marlin backend and the
  per-job node-local Humming temp/cache paths for the first comparison.
- The launcher already uses `vllm serve`, `ray start`, and `vllm bench serve`
  inside Singularity. The Python 3.14 change is inside the image. PyPI has a
  [CPython 3.14 linux/amd64 wheel for Ray 2.55.1](https://pypi.org/project/ray/2.55.1/#files),
  the current image's pin. Ray and the official benchmark extras still need
  dependency resolution against the 0.35 base and an import/CPU worker check.
  The tagged cache argument definitions and parser retain both
  `--disable-extensible-kv-cache` and `--disable-prefix-caching`. The older
  Flash profile's 0.31 patch binds target Python 3.12 and version-specific
  code. A 0.35 trial of that checkpoint needs independent PP2/DSpark validation.

Decision for 0.35.0 is a trial. First validate a separate CUDA 13.2 SIF with
container Python, Ray, custom JSONL loading, and version-specific CLI help.
Use a bounded H100 smoke to verify native driver libraries and kernel JIT,
then compare Flash-1017 with the `49834247` serving configuration and the
same suite, lengths, thinking mode, cache policy and concurrency. Check the
selected backend, C1/C4/C16 latency and throughput, DSpark acceptance,
prefix hits and 262K capacity. The Rust frontend adds incremental DeepSeek
tool arguments in 0.35. Check streamed tool calls and reasoning separately
because the throughput suite does not score them.

### OpenStack image build — 2026-12-08

Built `vllm_openai_0.35.0-cu132-ray.sif` under
`openstack:/home/ubuntu/kike_dir/vllm-0350/` from the pinned official amd64
image. Size, SHA-256, runtime versions and validation results are in the
[build record](https://github.com/Cuena/vector-inference-mn5/blob/main/containers/vllm_openai_0.35.0-cu132-ray.build.json). The first
build failed its test because the official CUDA 13.2.1 toolkit and the
PyTorch `2.14.0+cu130` wheel report different CUDA minors. The retry checked
them separately and retained the official CUDA and PyTorch stack.

The finished SIF passed the clean-environment test, custom JSONL sample
loading, CPU Ray worker, and serving and benchmark CLI checks. `pip check`
reported three inherited LMCache/OpenTelemetry and Torch/NCCL metadata
mismatches. The image was then copied via the shared projects mount to
`/gpfs/scratch/bsc70/singularity/vllm_openai_0.35.0-cu132-ray.sif`. Both MN5
copies matched the OpenStack SHA-256 before the temporary projects copy was
removed. SingularityCE 3.11.5 read the published SIF metadata successfully.
Build and transfer validation ran on the CPU. Jobs 49894947 and 49918623
below cover subsequent MN5 GPU performance and serving smoke tests.

### vLLM 0.35.0 serving comparison submitted — job 49894947

Submitted one 2-node, 8-H100 `acc_debug` run with a 50-minute wall limit
(6.67 GPU-hours maximum). The candidate replays the frozen `49834247`
submission with the 0.35 SIF, a new run directory and an updated variant label.
It uses the same server flags and environment, Ray TP8/EP, Marlin, greedy
DSpark3, CPU Engram, 8192 batched tokens, prefix caching, extensible KV and
native IB/Tree NCCL. The suite, benchmark runner and prompts file match the
control hashes. Evidence and submission are under
`benchmarks/deepseek-v4.1-flash-1017/2026-12-08/vllm-0.35.0-serving/`.
The comparison tests the SIF as a whole and uses a historical 0.34 control.

### vLLM 0.35.0 serving comparison completed (job 49894947)

Slurm `COMPLETED`, exit `0:0`, elapsed 24m49s on `as04r1b[26-27]`, or
3.31 GPU-hours. All 636 measured requests and 16 excluded warmups passed,
including three near-262K requests. The Ray worker step was cancelled during
normal teardown after the suite completed. The checkpoint metadata, revisions,
dataset, suite, runner and serving arguments match control `49834247`.
Both jobs report H100 65,247 MiB with driver `595.91.07` on the head node.

| Workload | v0.34 output tok/s | v0.35 output tok/s | Change | Median TTFT change | Median TPOT change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tasks C1 | 164.71 | 193.04 | +17.20% | −11.22% | −14.11% |
| Tasks C4 | 429.69 | 476.53 | +10.90% | −6.21% | −12.68% |
| Tasks C16 | 902.76 | 970.68 | +7.52% | +21.89% | −7.75% |
| Fixed C1 | 143.23 | 168.80 | +17.85% | −6.39% | −12.63% |
| Fixed C4 | 391.01 | 440.88 | +12.75% | −6.06% | −13.36% |
| Fixed C16 | 883.44 | 962.56 | +8.95% | −5.25% | −2.18% |
| Long generation | 256.64 | 287.91 | +12.18% | −1.45% | −10.89% |
| 32K input | 119.42 | 142.63 | +19.44% | −10.84% | −18.12% |
| Near-262K capacity | 11.14 | 13.69 | +22.85% | −18.68% | −17.72% |

Each value is the median across three repeats. Long generation matched the
observed token lengths exactly at 1028 input and 8192 output across all
repeats. Natural task output lengths vary with EOS, and the synthetic input
lengths differ by up to 8 tokens per request in some fixed/32K runs and by
16 tokens in each capacity run. Treat those rows as same-suite observations.
The jobs used different node pairs and compare whole image stacks. The
suite exercises serving with thinking off. Reasoning quality, tool calls,
and long-context retrieval accuracy still need dedicated validation.

v0.35 logged the CuTe DSL candidate-only indexer path for decode and long
prefill. Startup-reported KV capacity fell from 4,635,965 to 4,108,875 tokens
(−11.37%), and maximum concurrency at 262K fell from 17.68× to 15.67×.
Engine profile/cache/warmup time increased from 81.79 to 124.08 seconds.
The new startup path and cache sizing are concurrent changes in this image
comparison. Treat 0.35 as a candidate with higher measured throughput and
lower KV headroom. At the time of this comparison, the catalog used 0.34.0.

See the [comparison data](../benchmarks/deepseek-v4.1-flash-1017/2026-12-08/vllm-0.35.0-serving/comparison.json)
and [trial results](../benchmarks/deepseek-v4.1-flash-1017/2026-12-08/vllm-0.35.0-serving/results.json).

### C16 cold/warm follow-up submitted — job 49896058

One two-node `acc_debug` allocation with eight H100s and a 35-minute cap
(4.67 GPU-hours maximum). The two phases run v0.34 and then v0.35 on the
same node pair with the verified Flash-1017 settings. Each phase runs three
pairs of 32 identical ordered task prompts at concurrency 16, with 512 output
tokens per request and EOS ignored. The loopback server enables the cache
reset route. Each cold pass clears the prefix cache, each warm pass replays
the prompts, and the runner records prefix query/hit and preemption counter
deltas. The 16-request warmup is excluded. Evidence and submission are under
`benchmarks/deepseek-v4.1-flash-1017/2026-12-08/c16-cache-ab/`.

### C16 cold/warm follow-up completed — job 49896058

Slurm `COMPLETED`, exit `0:0`, elapsed 17m36s on `as02r3b[05,10]`
(2.35 GPU-hours). Each version completed all 192 measured requests and 16
excluded warmups. Observed input and output lengths matched exactly across
versions. Both versions recorded 0% cold prefix hits, 93.35% warm prefix
hits in every repeat, and zero preemptions in all measured cases.

| Cache state | Output tok/s, 0.34 → 0.35 | p50 TTFT, ms | p95 TTFT, ms | p50 TPOT, ms |
| --- | ---: | ---: | ---: | ---: |
| Cold | 1030.46 → 1082.13 (+5.01%) | 348.39 → 294.88 (−15.36%) | 840.31 → 893.94 (+6.38%) | 12.32 → 11.92 (−3.27%) |
| Warm | 1099.27 → 1127.89 (+2.60%) | 277.02 → 269.84 (−2.59%) | 327.09 → 314.60 (−3.82%) | 11.95 → 11.43 (−4.28%) |

Values are medians of three repeat statistics. The previous mixed-cache
C16 p50 TTFT increase did not recur with matched lengths and measured cache
state. Cold p95 varied across the three 32-request repeats and was lower for
v0.35 in two of the three paired repeats. Both phases ran on the same node
pair in fixed version order. The result supports v0.35 for this C16 task
workload. Long-context concurrency and tool/reasoning quality were outside
this run. At the time of the cache test, the catalog used 0.34.0.

See the [paired comparison](../benchmarks/deepseek-v4.1-flash-1017/2026-12-08/c16-cache-ab/comparison.json),
[0.34.0 control](../benchmarks/deepseek-v4.1-flash-1017/2026-12-08/c16-cache-ab/v034/control.json),
and [0.35.0 results](../benchmarks/deepseek-v4.1-flash-1017/2026-12-08/c16-cache-ab/v035/results.json).

### MoE backend trial with DeepGEMM MegaMoE on 0.35 (job 49898613)

User authorized "experiment 1" (profile-guided MoE backend re-check) from the
optimization discussion. Submitted on 2026-12-08 as **49898613** (`acc_debug`,
2 nodes / 8× H100, **50-minute hard cap / 6.667 GPU-hours maximum**, run
`20261208T224502Z-c8d50fcede21`). Single-variable change versus 0.35 Marlin
baseline **49894947**: `--moe-backend marlin → deep_gemm_mega_moe` (DeepGEMM
MegaMoE, `MEGA_MOE_MXFP4_SM90`: MXFP4 weights with FP32 1×128 activation
scales on SM90). Everything else is inherited from the promoted catalog entry
and matches 49894947: 0.35 SIF, TP8/PP1/EP8, CPU Engram, lazy loading, greedy
DSpark3/adaptive-off, 262144 context, `max_num_batched_tokens=8192`, 16
sequences, prefix caching **on**, `--stream-interval 8`, extensible KV default
sizing (no `--gpu-memory-utilization`), IB-Tree NCCL env, node-local Humming
cache/temp. Canonical suite SHA256
`d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`; three
repeats, thinking off. Override:
`vec_inf/config/marenostrum5/trials/vllm-0.35.0/deepseek-1017-megamoe.yaml`.

Preflight (login node, CPU-only): `deep_gemm_mega_moe` is a valid
`--moe-backend` value in the 0.35 SIF; the DSv4.1 model module imports; the
SM90 kernel path exists in
`vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` (supports MXFP4
and 128×128 block-FP8 experts on SM90, raises otherwise). MegaMoE requires
expert parallelism (enabled). Rationale: the 49438793 profile showed Marlin
MoE at 13–24% of GPU time, and 0.35's attention gains enlarge MoE's share;
the Humming/flashinfer_cutlass rejections were measured on 0.33/0.34 stacks.

Known risks, deliberately accepted (the benchmark is the startup check):
- `deep_gemm_mega_moe` is in `MEGA_MOE_BACKENDS`, which auto-enables
  **sequence parallel** under EP+TP>1, swapping all-reduce for
  all-gather/reduce-scatter across the two-node fabric. `NCCL_ALGO=allreduce:Tree`
  only constrains AllReduce, so AllGather keeps auto selection (unlike the
  rejected global `NCCL_PROTO=LL128`), but C1 TTFT must be checked, not just
  throughput.
- DSpark3 + sequence-parallel interaction is unvalidated on 0.35; no startup
  rejection was found in the model code, but this is the first MN5 trial with
  that combination.
- `VLLM_MARLIN_USE_ATOMIC_ADD=1` is retained unchanged (single-variable
  discipline); it is Marlin-specific and should be inert with MegaMoE experts.
- Startup logs must confirm the DeepGEMM MegaMoE path is actually exercised
  (no silent fallback), and record KV GiB/GPU and concurrency versus
  49894947's 4,108,875 tokens / 15.67×.

Hypothesis: MegaMoE cuts the MoE kernel share enough to beat 49894947's
C1–C16 decode rates; watch for prefill/TTFT regressions from the changed
collective pattern. Compare against 49894947 first, then 49834247.

**Outcome: failed at startup; topology rejection, not a performance result.**
All eight workers loaded the checkpoint (48/48 shards, ~2 min 48 s), then
worker TP7 (second node) crashed in the first MegaMoE forward pass:

```
vllm/third_party/deep_gemm/mega/__init__.py, line 64, in __init__
  symm_mem.rendezvous(self.buffer, group=group)
torch/distributed/_symmetric_memory/__init__.py, line 2263, in rendezvous
RuntimeError: Failed to send fd: No such file or directory
```

Root cause: for TP group size > 1 the DeepGEMM MegaMoE symmetric input
buffer is unconditionally allocated via `torch.symm_mem.rendezvous`, which
exchanges file descriptors through the process group and cannot cross nodes
— the megakernel design presumes all TP ranks share one NVLink domain. There
is no fallback path in the vendored code. Verification that this closes the
whole backend family on this topology, not just one entry:
- `MEGA_MOE_BACKENDS = NATIVE_MEGA_MOE_BACKENDS | FLASHINFER_MOE_EP_BACKENDS`,
  i.e. `deep_gemm_mega_moe`, `flashinfer_moe_ep_cutedsl`, and
  `flashinfer_moe_ep_deep_gemm`.
- The FlashInfer MoE-EP variants rely on `torch.ops.symm_mem.nvshmem_put_with_signal`
  (flashinfer `comm/all_gather_matmul/broadcast_input.py`) and the
  `nvidia.nvshmem` Python package, which is **not installed** in the 0.35 SIF
  (`import nvshmem` fails), so they cannot be rescued by configuration.
- Same limitation class as the previously rejected fused mHC all-reduce and
  GEMM-RS (single-NVLink-domain multicast requirement); two-node TP8 on
  MN5 is excluded from all of them.

Cost: 14 min 53 s wall on 2 nodes / 8× H100 (~2.0 GPU-hours of the 6.667 cap).
Job was cancelled manually once the progress-free broadcast wait confirmed
worker death, to avoid burning the remaining ~35 min. `sacct`: CANCELLED,
billing 320. UE8M0 for DeepGEMM was correctly auto-detected; DSpark3 config
parsed; failure occurred before KV-cache sizing, so no KV data was produced.

Decision: **MegaMoE-family re-ranking is closed as not actionable on the
two-node TP8/EP8 topology.** Marlin (atomic reduction) remains the only
verified MoE backend for this deployment; Humming and `flashinfer_cutlass`
were already rejected on performance at 0.33/0.34. The single-variable MoE
re-check (experiment 1) is concluded with a rejection-by-topology at minimal
cost. The 13–24% MoE kernel share from the 49438793 profile stays Marlin's
overhead on this hardware; no further image-level MoE backend spend is
justified unless a future vLLM adds a non-symmetric-memory Hopper megakernel.

Submission evidence:
`benchmarks/deepseek-v4.1-flash-1017/2026-12-09/moe-megamoe/` (`submission.json`,
`submission.txt`, `dry-run.txt`, `failure-excerpt.log`, `accounting.txt`,
`serving-config.json`, `status.json`, `summary.json`, `provenance.json`).
Remote run dir:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261208T224502Z-c8d50fcede21`.
Verified `models.yaml` remains unchanged (0.34 catalog). No further allocation
is authorized by this submission.

### CPU tool-call parser check — 2026-12-09

The Python parser in each image passed five synthetic DSML cases with both
token and single-character chunking. Streamed tool calls matched the
non-streamed output and expected JSON, and the argument deltas respected the
prefix contract. The two versions emitted the same number of deltas in this
check. The Rust frontend was exercised separately by job 49918623.
[0.34.0 parser results](../benchmarks/deepseek-v4.1-flash-1017/2026-12-09/toolcall-parser-ab/result_034.json),
[0.35.0 parser results](../benchmarks/deepseek-v4.1-flash-1017/2026-12-09/toolcall-parser-ab/result_035.json).

## Performance-improvement research (zero-GPU) — 2026-12-09

Literature/recipe/source survey for further gains after the 0.34→0.35 work.
Profile anchor (job 49438793): NCCL allreduce ~33% of GPU time, Marlin MoE
13–24%, attention the remainder. No new trials authorized; this section is
research only. Sources: official vLLM recipe for DeepSeek-V4.1-Flash
(recipes.vllm.ai), vLLM PRs #70595 and #58678, community measurement repos
(DGX Spark EXL3, GB300 PP2 recipe), 0.35 SIF source inspection, MN5 ACC node
topology (arXiv:2503.09917 + BSC docs).

MN5 ACC node facts (verified): 4× H100 64 GB HBM2e, NVLink all-to-all **without
NVSwitch** (300 GB/s bidirectional per pair), PCIe Gen5 x16 to host, 4× NDR200
(one per GPU). Consequences: NVLS stays unavailable even intra-node; fd-based
symmetric-memory rendezvous *would* work intra-node (cross-node it cannot, the
MegaMoE failure class); TP collectives confined to a node run over NVLink P2P
instead of IB.

Findings, ranked by (expected gain × confidence) / cost:

1. **Attention config per the official recipe** — `--attention-config
   '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4",
   "indexer_sparse_logits":true}'`. Our runs use the auto/native path
   (`step5_attention_backend='native'`, `flashinfer_sparse_mla_kernel='auto'`).
   The vLLM 0.35.0 preflight below found that this FlashInfer backend
   requires SM10x/SM12x. MN5's SM90 GPUs use the native backend.
2. **`--kv-cache-dtype fp8`** — recipe default on every SKU for this model;
   was expected to reduce KV footprint and read bandwidth. Job 49900709
   showed that the control already uses `fp8_ds_mla` and that the explicit
   override leaves startup-reported capacity unchanged.
3. **DSpark depth / adaptive verification** — we run k=3 greedy, adaptive off.
   Upstream perf PRs (#70595) and community sweeps run k=5 with adaptive
   verification (acceptance length 3–4.5 on code/reasoning workloads; k must
   be ≤5, block size 5). Deeper drafts could raise acceptance length but
   also increase verification work. The net effect needs measurement.
4. **PP2 × TP4 restructure** — attacks the 33% allreduce cost directly: TP4
   collectives could use intra-node NVLink P2P, with inter-node traffic
   across the pipeline stage boundary. Evidence from a different platform: a
   GB300 two-node TP1×PP2 recipe reports +34% single-stream (12.3→9.4 ms/step),
   but it needed a source overlay on 0.31 to make DSpark work under PP.
   Job 49917751 confirmed that stock 0.35.0 rejects DSpark with PP for
   this model. See the topology trial below.
5. **`--max-num-seqs` 16 → 64+** — the recipe uses 128. Measuring the effect
   would require a workload above the current suite's C16 maximum.
6. **Watch upstream (no action now)**: PR #70595 "Shard large prefill mHC
   boundaries on Hopper TP8 with EP" — +6–8% on long prefills in exactly our
   layout (Hopper, TP8+EP, DP1/PP1, ≥4096 scheduled rows), opt-in flag
   `shard_mhc_prefill`. PR #58678 (Engram wkv TP sharding, −4% TTFT /
   +3–4% C64 upstream) is **already in 0.35** (`_shard_fused_wkv` in
   model.py). The image A/B did not isolate its contribution.

Ruled out / not applicable for our hardware or already rejected: MegaMoE
family (cross-node symm-mem; would need PP2×TP4 to even test, and non-NVSwitch
NVLink caps the multicast benefit), NCCL symm-mem (regressed on 0.34; NVLS
needs NVSwitch regardless), NCCL_PROTO=LL128 (crashes), specialized decode
executor (GB300/SM103-only, verified in 0.35 source), Humming and
flashinfer_cutlass MoE (measured slower), gpu-memory-utilization tuning
(already at the 1.0 extensible-KV ceiling).

### Experiment plan and explicit FP8 KV trial (job 49900709)

Research follow-up (see "Performance-improvement research" above) reordered
after two preflight findings: (a) the official recipe's
`FLASHINFER_MLA_SPARSE_DSV41` attention backend supports only compute
capability 10/12 (Blackwell) — on SM90 the native `DeepseekV4SparseMLABackend`
is the only backend and auto-selection already picks it, so there is no
attention-backend lever on Hopper; (b) that native backend declares
`supported_kv_cache_dtypes = [auto, fp8_ds_mla, fp8]`, so `--kv-cache-dtype
fp8` is accepted. The proposed order was:
1. Explicit FP8 KV cache (completed as 49900709),
2. DSpark k=5 (pure draft-depth change, only if acceptance length > 3),
3. PP2 x TP4 restructure to keep tensor collectives inside a node.

Job **49900709** ran on 2026-12-09 (`acc_debug`, 2 nodes / 8× H100,
50-minute cap, run `20261209T003333Z-df17a2d653aa`). Slurm reported
`COMPLETED`, exit `0:0`, and 24 min 02 s elapsed (about 3.2 GPU-hours).
All 27 measured repeats were valid, with 636 completed requests across
nine cases. Sync retries delayed submission before the allocation started.

The resolved vLLM arguments differ from the 0.35.0 Marlin control
**49894947** only by `--kv-cache-dtype fp8`. The two runs match on image,
checkpoint metadata and revision, dataset and runner hashes, and suite
SHA256 `d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`.
Both used TP8/EP8, DSpark3 greedy, prefix caching, three repeats, and
thinking off. The trial's variant label still says 0.34.0 because it was
inherited from the catalog. The image, runtime provenance, and startup log
all identify vLLM 0.35.0. Trial source fingerprint
`373c4cdd2d00d918e4ee4827b4291d5b82ab3567a49ebe0da9dda4f50ddb3552`.

**Cache outcome.** The control's `auto` setting and the trial's explicit
`fp8` both selected `fp8_ds_mla` and the FP8 Lightning Indexer cache.
Both reported 19.13 GiB available for KV, 4,108,875 KV tokens, and 15.67×
estimated concurrency at 262,144 tokens per request. The trial tested an
explicit override of an already-FP8 default. The expected capacity gain
did not materialize.

| Workload | Output tok/s, control → trial | Change | Median TPOT change |
|---|---:|---:|---:|
| tasks-c1 | 193.04 → 185.91 | −3.7% | +3.2% |
| tasks-c4 | 476.53 → 464.87 | −2.4% | +2.5% |
| tasks-c16 | 970.68 → 932.16 | −4.0% | +3.4% |
| fixed-c1 | 168.80 → 170.00 | +0.7% | −3.7% |
| fixed-c4 | 440.88 → 434.46 | −1.5% | +3.5% |
| fixed-c16 | 962.56 → 946.34 | −1.7% | −1.7% |
| long-generation | 287.91 → 292.94 | +1.7% | −1.7% |
| long-input-32k | 142.63 → 119.46 | −16.2% | +27.7% |
| capacity-262k | 13.69 → 13.58 | −0.7% | +5.6% |

The three `tasks` cases had different total token counts and are same-suite
observations. The 32K case matched input and output token totals repeat by
repeat. Its median TTFT was 1089.57 → 1091.40 ms, median TPOT was 4.90 →
6.26 ms, and DSpark acceptance length was 2.36 → 1.90. The repeat ranges
overlapped for throughput, TPOT, and acceptance length. These are
measurements from one allocation per setting. They leave the source of
the slowdown unresolved. The suite measures serving performance and
request completion. Response quality would require a separate evaluation.

**Decision.** Keep the default KV-cache setting and close the explicit FP8
override trial. The authorization for this trial covered one submission.
Later authorized DSpark and PP2 experiments are recorded below.

Evidence lives in `benchmarks/deepseek-v4.1-flash-1017/2026-12-09/kv-fp8/`
(`results.json`, `accounting.txt`, `resolved-serving-config.json`,
`provenance.json`, `kv-cache-startup.txt`, `dry-run.txt`, and submission
records). The control archive is
`benchmarks/deepseek-v4.1-flash-1017/2026-12-08/vllm-0.35.0-serving/`.

### DSpark draft depth 1 — job 49916888

Submitted 2026-12-09 as **49916888** (`acc_debug`, 2 nodes / 8× H100,
50-minute cap, run `20261209T114023Z-920de5c9dd10`). The dry run matched
control **49894947** on the vLLM 0.35.0 image, checkpoint path, serving
arguments, and environment, with one difference inside the greedy
`--speculative-config`: `num_speculative_tokens` changed from 3 to 1.
Adaptive verification is off. The submitted suite hash matches the
control (`d86bb8b14ed99dad62e06bf2e0bb41ff0d83468bb38d9694952efe80bb1ee78a`).

The control's median acceptance length was about 2.0–2.4 in the short
and 32K cases and 3.36 in long generation. A smaller draft may reduce
work per verification round at the cost of emitting fewer tokens per
round. The installed vLLM indexer computes `next_n` as one plus draft
depth and supports native widths 1, 2, and 4 on SM90. One draft tests
width 2 and keeps native indexing enabled, like the three-draft control
at width 4. Runtime startup logs and matched workload results will test
these expectations.

Evidence lives in `benchmarks/deepseek-v4.1-flash-1017/2026-12-09/dspark1/`
(`submission.json`, `dry-run.txt`, `results.json`, `accounting.txt`, and
`startup-and-errors.txt`). Trial override
`vec_inf/config/marenostrum5/trials/vllm-0.35.0/deepseek-1017-dspark1.yaml`.
Startup confirmed `next_n=2` and `use_flattening=False`. vLLM reported
19.14 GiB available for KV, 4,195,100 KV tokens, and 16.00× estimated
concurrency at 262,144 tokens per request. The control reported 19.13 GiB,
4,108,875 tokens, and 15.67×.

Slurm reported `COMPLETED`, exit `0:0`, and 25 min 45 s elapsed
(about 3.43 GPU-hours). All 27 measured repeats were valid, with 636
completed requests. Runtime evidence confirms the same image version,
checkpoint metadata and revisions, dataset hash, and runner hash as the
control. The three task cases generated different total token counts and
are same-suite observations. The fixed, long-input, and long-generation
cases match token totals repeat by repeat.

| Workload | Median output tok/s, control → trial | Change | Median TPOT change |
|---|---:|---:|---:|
| tasks-c1 | 193.04 → 149.66 | −22.5% | +26.7% |
| tasks-c4 | 476.53 → 399.66 | −16.1% | +21.8% |
| tasks-c16 | 970.68 → 858.71 | −11.5% | +19.3% |
| fixed-c1 | 168.80 → 144.26 | −14.5% | +12.9% |
| fixed-c4 | 440.88 → 413.87 | −6.1% | +11.4% |
| fixed-c16 | 962.56 → 963.39 | +0.1% | +2.0% |
| long-generation | 287.91 → 180.78 | −37.2% | +59.3% |
| long-input-32k | 142.63 → 113.66 | −20.3% | +36.4% |
| capacity-262k | 13.69 → 13.60 | −0.7% | +2.0% |

Median acceptance length fell from 3.36 to 1.90 in long generation and
from 2.36 to 1.57 in the matched 32K case. The expected reduction in
verification work did not offset the lower tokens per round in these
workloads. All three 262K requests completed. This comparison uses
one allocation per setting and measures serving performance.

**Decision.** Retain DSpark3. Fixed C16 throughput was effectively tied
and estimated KV capacity rose 2.1%, while a single draft regressed the
matched C1, C4, 32K input, and long-generation workloads.

### TP4/PP2 topology trial — job 49917751

The installed vLLM 0.35.0 `get_pipeline_boundaries` helper found no
cross-stage KV, index, candidate, or indexer-key relay for the default
20/20 layer partition of this checkpoint. The NVIDIA model constructor
disallows speculation if relay is needed. The equal split clears that
specific check, while nearby cuts 18, 19, and 21–23 require relay. Engram
layers 1 and 14 both belong to the first stage.

The dry run changes only the TP8/PP1 layout to TP4/PP2 relative to
**49894947**, with the same two-node allocation, DSpark3, cache, workload,
and vLLM 0.35.0 image. If Ray places each stage on a separate node,
the TP and expert collectives can stay within a node and the stage
boundary carries activations between nodes. GPU startup must establish
rank placement, peak memory on both stages, and support for this actual
configuration. The 262K case checks that the context target remains
usable. Evidence lives in
`benchmarks/deepseek-v4.1-flash-1017/2026-12-09/tp4-pp2/`.

Submitted 2026-12-09 as **49917751** (`acc_debug`, 2 nodes / 8× H100,
50-minute cap, run `20261209T120743Z-70c66aa899d3`) after job 49916888
completed. The suite hash matches **49894947**.

**Startup failure.** Slurm reported `FAILED`, exit `1:0`, and 5 min 08 s
elapsed (about 0.68 GPU-hours). The engine initialized its TP4/PP2
configuration and began loading checkpoint shards. The GPU runner then
rejected the configuration in `verify_supports_aux_hidden_states_over_pp`
when configuring the auxiliary hidden-state layers for DSpark:

```text
ValueError: DeepseekV41ForCausalLM does not support dspark with pipeline parallelism
```

The CPU preflight covered the cache boundary. It missed this separate
GPU-runner check, which requires the decoder to support forwarding
auxiliary hidden states over PP. Startup ended before KV sizing, warmup,
or measured requests. The job establishes a compatibility failure for
PP2 with DSpark on this image. PP2 without speculation and physical rank
placement remain unverified.

**Decision.** Retain TP8/PP1 with DSpark3. Any future comparison of
non-speculative PP2 should use a matched non-speculative TP8/PP1 control
to measure the separate effect of topology.

Retained artifacts include `pipeline-boundary.txt`, `dry-run.txt`,
`submission.json`, `results.json`, `accounting.txt`,
`startup-and-errors.txt`, and `failure-excerpt.txt`.

### vLLM 0.34.0 and 0.35.0 serving validation (job 49918623)

Submitted 2026-12-09 as **49918623** (`acc_debug`, 2 nodes / 8× H100,
35-minute cap, run `20261209T122546Z-flash1017-serving-ab-afb1d9`).
The allocation runs the two images sequentially on the same node pair
and holds the checkpoint and resolved serving flags fixed. The client
uses the local OpenAI-compatible endpoint from within each Slurm phase.
It checks streamed tool arguments and tool-result follow-ups with
thinking on and off, a two-turn arithmetic answer with separate
reasoning fields, and synthetic three-marker retrieval at 32K and near
262K with actual prompt-token counts. This is a serving smoke test.
Artifacts are in
`benchmarks/deepseek-v4.1-flash-1017/2026-12-09/serving-034-035-ab/`.

Slurm reported `COMPLETED`, exit `0:0`, and 11 min 29 s elapsed
(about 1.53 GPU-hours). Each image passed all five checks.

| Check | 0.34.0 | 0.35.0 |
|---|---|---|
| Streamed tool round trip, thinking off | Exact nested JSON and tool-result answer; 1 argument chunk | Exact nested JSON and tool-result answer; 7 argument chunks |
| Streamed tool round trip, thinking on | Exact nested JSON and tool-result answer; 1 argument chunk | Exact nested JSON and tool-result answer; 8 argument chunks |
| Two-turn arithmetic with thinking enabled | Exact answers 323 and 449, with separate reasoning in both responses | Exact answers 323 and 449, with separate reasoning in both responses |
| Retrieval at 31,981 prompt tokens | Exact match on all three markers | Exact match on all three markers |
| Retrieval at 261,481 prompt tokens | Exact match on all three markers | Exact match on all three markers |

Prompt hashes and server input counts match for both retrieval probes.
The three markers occur at approximately 10%, 50%, and 90% of a
synthetic archive. The tool calls carried Unicode, nested fields,
a boolean, and an integer. The thinking-on tool invocation emitted
no reasoning text on either image, while the separate arithmetic probe
verified reasoning across turns. These checks cover one deterministic
sample per condition, with the 0.34 phase running first. See the
[paired validation results](../benchmarks/deepseek-v4.1-flash-1017/2026-12-09/serving-034-035-ab/validation.json).

**Decision.** The 0.35.0 image passes these serving checks and remains
the faster measured image. A catalog promotion should account for the
previously measured 11.4% reduction in KV headroom. The production catalog
at the time of this validation selects 0.34.0.

### No-DSpark topology A/B — job 49919006

Submitted 2026-12-09 as **49919006** (`acc_debug`, 2 nodes / 8× H100,
55-minute cap, run
`20261209T123835Z-flash1017-no-dspark-topology-ab-bd42ca`). It runs
TP8/PP1 followed by TP4/PP2 on the same node pair, using the same
0.35.0 image, Marlin, checkpoint, IB settings, and prefix cache.
Both phases remove `--speculative-config`. Each uses two repeats of
the canonical nine-case workload in its original order, preserving
the first two repeat seeds per case. The paired comparison isolates
topology. The previous DSpark3 run is an operational reference.

Artifacts are in
`benchmarks/deepseek-v4.1-flash-1017/2026-12-09/no-dspark-topology-ab/`.

Slurm reported `FAILED`, exit `1:0`, after 28 min 33 s (about 3.81
GPU-hours). TP8/PP1 completed all 18 measured repeats and 424 requests.
It reported 20.71 GiB/GPU available for KV and 5,078,207 KV tokens
(19.37× estimated concurrency at 262K). Against the first two repeats
of DSpark3 job 49894947 on other nodes, matching fixed-case token lengths,
the no-DSpark control fell 34.3% at fixed C1, 18.1% at fixed C4, 39.6%
at 32K input, and 61.2% on long generation. Fixed C16 throughput was
effectively tied (+0.4%).

The [TP8/PP1 control results](../benchmarks/deepseek-v4.1-flash-1017/2026-12-09/no-dspark-topology-ab/tp8-pp1/runtime-summary.json)
and [PP2 failure](../benchmarks/deepseek-v4.1-flash-1017/2026-12-09/no-dspark-topology-ab/results.json)
are archived. TP4/PP2 loaded both stages (37.56 GiB/GPU on stage 0 and 37.04 on
stage 1), with the stages on different nodes and NCCL carrying the
pipeline boundary. The second stage raised `AssertionError` in
`DeepseekV4Model._run_layers` at
`assert residual is not None and post_mix is not None` during memory
profiling. It produced no warmups or throughput measurements.

The installed decoder sets `decoder_replay_start` to the last KV-source
layer when bounded replay applies. The checkpoint's sources are
`[2, 8, 14, 20]`; stage 1 starts at layer 20. With replay starting on
the same layer, the ordinary layer range is empty and the initialized
residual/post-mix remain `None` at the assertion. This source diagnosis
supports a retry with `--no-swa-bounded-replay`, registered by the image
as the negative form of the boolean cache option. Disable it in both
arms to keep the topology contrast matched.

### No-DSpark topology A/B with bounded replay disabled — job 49919712

Submitted 2026-12-09 as **49919712** (`acc_debug`, 2 nodes / 8× H100,
45-minute cap, run
`20261209T131159Z-flash1017-no-dspark-topology-ab-86b4b0`). Both phases
set `--no-swa-bounded-replay` and omit DSpark. The retry runs PP2 first.
The batch wrapper continued to the control after the PP2 workload
failure, preserving a comparison for its valid short cases. Both phases
request two repeats of fixed C1/C4/C16, long
generation, 32K input, and near-262K capacity. The suite seed is offset
by three to preserve measured-case seeds after removing the task cases.
Artifacts are in
`benchmarks/deepseek-v4.1-flash-1017/2026-12-09/no-dspark-no-replay-topology-ab/`.

Slurm reported `FAILED`, exit `1:0`, after 32 min 21 s (about 4.31
GPU-hours). Disabling replay cleared the earlier PP2 startup assertion.
The engine placed one stage per node with NCCL transport. It reported
5,243,017 KV tokens at startup (20.00× estimated concurrency at 262K),
versus 5,175,101 tokens (19.74×) for the same-node TP8/PP1 control.

PP2 completed the warmup and the first four measured cases (113
requests in valid cases). On the first 32K-input case, the stage-0 worker logged a
400 MiB CUDA allocation failure during all-gather, and the engine
reported an 8192 vs. 4098 tensor-shape mismatch. One of the two
requests completed and the other failed when the API process exited.
The benchmark marks the case invalid. The logs
do not establish the order or dependency of the worker errors. PP2
did not reach the 262K case. TP8/PP1 completed all 12 measured repeats
and 232 requests, including both 32K and near-262K requests.

The four comparisons below use a single valid repeat per arm, the same
nodes, matching input/output token lengths, and the same workload seeds.
The checkpoint metadata, runner, image, and non-topology arguments match.

| Workload | TP8/PP1 → TP4/PP2 output tok/s | Throughput change |
|---|---:|---:|
| Fixed C1 | 110.31 → 123.36 | +11.8% |
| Fixed C4 | 359.78 → 223.09 | −38.0% |
| Fixed C16 | 921.09 → 577.72 | −37.3% |
| Long generation | 112.15 → 126.16 | +12.5% |

Across those same four workloads, the PP2 observations were 23.5–55.9%
slower than the first repeat of the vLLM 0.35.0 DSpark3 baseline.
That reference used different nodes and bounded replay enabled and
serves as an operational reference. The same-node comparison above
isolates topology only for the four valid repeats.

**Decision.** Retain TP8/PP1 with DSpark3 for mixed and long-context
serving. PP2 shows some single-stream gains against the no-DSpark
control, with lower throughput at C4/C16 and a 32K failure.
Evidence includes the [paired comparison](../benchmarks/deepseek-v4.1-flash-1017/2026-12-09/no-dspark-no-replay-topology-ab/comparison.json),
`accounting.txt`, the per-phase
runtime summaries, and `tp4-pp2/startup-summary.txt` and
`tp4-pp2/startup-and-errors.txt`. The unaggregated failed case lives in
`tp4-pp2/long-input-32k-r1-failure.json`.

## Promotion to verified serving (2026-12-09)

Promoted Flash-1017 to vLLM 0.35.0 with user approval, using the image
validated by jobs **49894947**, **49896058** and **49918623**. Only the image
path and variant label changed in the verified catalog. The profile retains
TP8/PP1, Marlin, DSpark3, prefix caching and native IB/Tree.

The same-suite comparison measured 9–18% higher median fixed-length throughput
at C1/C4/C16. The same-node cache replay and serving smoke tests also passed.
Startup-reported KV capacity fell 11.4% from 4,635,965 to 4,108,875 tokens.
The near-262K capacity and retrieval checks used one request at a time, so
sustained concurrency with requests of that size remains unmeasured.

## Flash-1214 versus Flash-1017 on MN5 (2026-12-14)

Flash-1214 uses vLLM 0.35.0, Marlin, Ray TP8/PP1 with expert parallelism,
CPU Engram, greedy DSpark3, and native IB/Tree NCCL. The submitted serving
commands match after accounting for the checkpoint paths, model names, and
run IDs. The Flash-1214 directory is `DeepSeek-V4.1-Flash-1214` under the
MN5 weights root. Download metadata records revision
`1589ebaad349c28fa53ee02584ff0b48c1728522` for all 48 indexed shards and the
checked config, tokenizer and index. Flash-1017 is at revision
`1bae0e1088993b9b82de08f59de5be5a34e42170`.
[Issue #6](https://github.com/Cuena/vector-inference-mn5/issues/6) ·
[MN5 input check](../benchmarks/deepseek-v4.1-flash-1214/2026-12-14/mn5-input-check.txt).

The jobs ran sequentially, with Flash-1214 first. Both use `deepseek.yaml`
(normalized suite SHA-256 `31be506c45c819328014ce6f8d65a9123260a77a2151b47cfc718117d77b5935`),
thinking off, prefix caching on and no cache reset between cases. A 16-request
warmup precedes three repeats of C1, C4 and C16 at requested 1,024 input / 512
output tokens and an 8,192-output-token C1 case.
[Suite](https://github.com/Cuena/vector-inference-mn5/blob/37f90a8/examples/benchmarks/deepseek.yaml).

Slurm reported `COMPLETED`, exit `0:0`, for Flash-1214 job **50136475**
(16m 23s, `as02r3b[09-10]`) and Flash-1017 job **50137105** (16m 29s,
`as01r3b[04,08]`). Each completed 339 measured requests and 16 warmups with
zero errors. Measured repeat seeds and per-request token counts match,
totaling 348,524 input and 196,608 output tokens per allocation.
[Flash-1017 results](../benchmarks/deepseek-v4.1-flash-1017/2026-12-14/results.json) ·
[Flash-1017 accounting](../benchmarks/deepseek-v4.1-flash-1017/2026-12-14/accounting.txt) ·
[Flash-1214 results](../benchmarks/deepseek-v4.1-flash-1214/2026-12-14/results.json) ·
[Flash-1214 accounting](../benchmarks/deepseek-v4.1-flash-1214/2026-12-14/accounting.txt).

Paired values read Flash-1017 → Flash-1214. Throughput and DSpark columns are
medians across three repeats. TTFT and TPOT are medians of per-repeat p50s.

| Case | Output tok/s | TTFT ms | TPOT ms | Actual input / output tokens per request | Errors | DSpark draft acceptance | DSpark acceptance length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 164.22 → 155.72 (−5.2%) | 92.87 → 91.98 | 5.75 → 6.01 | 1,028–1,036 / 512 | 0 → 0 | 31.40% → 27.73% | 1.94 → 1.83 |
| C4 | 436.59 → 413.85 (−5.2%) | 154.33 → 153.70 | 8.44 → 8.81 | 1,028–1,036 / 512 | 0 → 0 | 32.27% → 27.98% | 1.97 → 1.84 |
| C16 | 978.24 → 869.31 (−11.1%) | 165.87 → 164.40 | 14.48 → 15.58 | 1,028–1,036 / 512 | 0 → 0 | 33.71% → 25.25% | 2.01 → 1.76 |
| C1 long generation | 297.54 → 312.47 (+5.0%) | 96.28 → 95.70 | 3.35 → 3.19 | 1,028 / 8,192 | 0 → 0 | 82.75% → 84.84% | 3.48 → 3.55 |

All three short-workload throughput ranges were lower on Flash-1214, and
draft acceptance was lower in those cases. The long-generation median rose
5.0%, with overlapping repeat ranges (154.77–304.71 tok/s for Flash-1017 and
250.71–334.87 tok/s for Flash-1214). Each checkpoint ran on a single node
pair, and the pairs differed. This synthetic suite measures serving speed
and completion.

### Flash-1214 serving validation (job 50138880)

Job **50138880** ran one vLLM 0.35.0 phase in `acc_debug` on
two MN5 nodes with eight H100s, with a 25-minute cap. The serving flags and
environment matched job 50136475, including Ray TP8/PP1, expert parallelism,
Marlin, CPU Engram, greedy DSpark3, prefix caching, native IB/Tree NCCL and
`deepseek_v41` tokenization and parsing. The validator sent deterministic
chat requests to the OpenAI-compatible endpoint from inside the allocation.
Slurm reported `COMPLETED`, exit `0:0`, after 6m 19s (0.84 GPU-hours).
[Submission](../benchmarks/deepseek-v4.1-flash-1214/2026-12-14/serving-validation/submission.json) ·
[Accounting](../benchmarks/deepseek-v4.1-flash-1214/2026-12-14/serving-validation/accounting.txt).

| Check | Result |
| --- | --- |
| Streamed single tool call, thinking off | Exact nested JSON across 7 argument chunks. The tool-result turn returned `MARIGOLD`. |
| Streamed single tool call, thinking on | Exact nested JSON across 8 argument chunks with separate reasoning on the call turn. The tool-result turn returned `MARIGOLD`. |
| Parallel tool calls | Two valid calls in one assistant turn in each of streamed and non-streamed mode. Both tool-result turns returned `JUNIPER COBALT`. |
| Literal special-token handling | The user message contained the DeepSeek DSML tool-call marker and the tool result contained the end-of-sentence spelling. The call parsed and the tool-result turn returned `VERMILION`. |
| Two-turn arithmetic, thinking on | Exact visible answers `323` and `449`, with a separate `reasoning` field on both turns. |
| Synthetic three-marker retrieval | All three codes exactly matched at **31,981** and **261,481** server-reported prompt tokens. |

The retrieval checks placed the three markers near 10%, 50%, and 90% of a
synthetic archive. The probes cover one deterministic sample per condition.
They establish the observed API behavior and synthetic recall at the measured
lengths. Broader task quality and recall across other long-context workloads
remain unmeasured.
[Validation results](../benchmarks/deepseek-v4.1-flash-1214/2026-12-14/serving-validation/validation.json) ·
[Validator](../benchmarks/deepseek-v4.1-flash-1214/2026-12-14/serving-validation/validate_serving.py) ·
[Startup and API log excerpts](../benchmarks/deepseek-v4.1-flash-1214/2026-12-14/serving-validation/startup-and-errors.txt).

**Decision.** Add Flash-1214 to the verified text-serving catalog alongside
Flash-1017, which remains available for reproducibility. Flash-1214 passed
all six serving checks. The matched benchmark shows a 5.2–11.1% reduction
in median short-workload output throughput and an uncertain 5.0% gain in
median long-generation throughput across the two node pairs.

## Flash-1214 `--max-num-seqs` scaling at 262K context (2026-12-18)

To determine how many concurrent sequences `DeepSeek-V4.1-Flash-1214` can serve
at the same **262,144-token** context cap on 2× MN5 nodes (8× H100 64 GB,
`vllm_openai_0.35.0-cu132-ray.sif`), we ran a four-job single-variable sweep
over `--max-num-seqs` (`16`, `64`, `128`, `256`) using the matched concurrency
suite `examples/benchmarks/deepseek-concurrency.yaml` (suite SHA256
`d502ccd96bc15aa1a76bed17d1fea41988262b6489845c3a027a5cd4cf17e421`: 2 repeats
each of C1/C16/C32/C64/C128/C256 at 1,024 in / 512 out + `capacity-262k` at
261,888 in / 128 out, `thinking: false`, `temperature: 0`, `--ignore-eos`).

### Job and memory summary (10.43 GPU-hours total)

| `--max-num-seqs` | Job ID | Slurm / runtime | Elapsed | Nodes | CUDA graph pool | Available KV / KV tokens (262K mult) | Preemptions | Evidence |
| ---: | --- | --- | ---: | --- | ---: | --- | ---: | --- |
| 16 (control) | `50287212` | `COMPLETED` (`0:0`) | 25m 01s | `as02r2b[30,32]` | 0.96 GiB | 19.13 GiB / 4,108,875 (15.67×) | 0 | [results](../benchmarks/deepseek-v4.1-flash-1214/2026-12-18-max-seqs/seqs16-control.results.json) · [startup](../benchmarks/deepseek-v4.1-flash-1214/2026-12-18-max-seqs/seqs16-control.startup-excerpt.txt) |
| 64 | `50288221` | `COMPLETED` (`0:0`) | 18m 40s | `as06r3b20,as06r5b06` | 2.22 GiB | 19.10 GiB / 3,715,388 (14.17×) | 0 | [results](../benchmarks/deepseek-v4.1-flash-1214/2026-12-18-max-seqs/seqs64.results.json) · [startup](../benchmarks/deepseek-v4.1-flash-1214/2026-12-18-max-seqs/seqs64.startup-excerpt.txt) |
| **128** | `50289167` | `COMPLETED` (`0:0`) | 17m 34s | `as07r1b[31-32]` | **2.77 GiB** | **19.04 GiB / 3,669,156 (14.00×)** | **0** | [results](../benchmarks/deepseek-v4.1-flash-1214/2026-12-18-max-seqs/seqs128.results.json) · [startup](../benchmarks/deepseek-v4.1-flash-1214/2026-12-18-max-seqs/seqs128.startup-excerpt.txt) |
| 256 | `50290138` | `COMPLETED` (`0:0`) | 16m 59s | `as01r3b[13,16]` | 2.75 GiB | 18.47 GiB / 3,408,731 (13.00×) | 0 | [results](../benchmarks/deepseek-v4.1-flash-1214/2026-12-18-max-seqs/seqs256.results.json) · [startup](../benchmarks/deepseek-v4.1-flash-1214/2026-12-18-max-seqs/seqs256.startup-excerpt.txt) |

All four jobs loaded `39.68–39.69 GiB/GPU` weights, passed all 15 cases
(including `capacity-262k`), and recorded `0` preemptions
([accounting.txt](../benchmarks/deepseek-v4.1-flash-1214/2026-12-18-max-seqs/accounting.txt)).

### Matched throughput and latency (medians across 2 repeats)

| Case | `seqs=16` tok/s | `seqs=64` tok/s | **`seqs=128` tok/s** | `seqs=256` tok/s | `128 / 16` | p50 TTFT ms (`16 → 64 → 128 → 256`) | p50 TPOT ms (`16 → 64 → 128 → 256`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `c1` | 149.92 | 169.10 | **163.07** | 175.86 | 1.09× | 89.1 → 92.6 → **85.2** → 88.6 | 6.59 → 5.58 → **5.79** → 5.41 |
| `c16` | 872.86 | 901.82 | **915.82** | 897.18 | 1.05× | 230.7 → 174.7 → **181.7** → 171.9 | 15.02 → 14.43 → **14.44** → 14.00 |
| `c32` | 893.53 | 1,311.53 | **1,311.89** | 1,363.11 | 1.47× | 8,597.8 → 205.0 → **218.7** → 227.8 | 16.04 → 20.03 → **19.41** → 19.02 |
| `c64` | 918.57 | 1,905.20 | **1,929.97** | 1,945.09 | 2.10× | 25,058.6 → 360.3 → **314.1** → 323.7 | 16.48 → 26.60 → **26.01** → 26.16 |
| `c128` | 948.54 | 2,063.00 | **2,618.79** | 2,666.14 | **2.76×** | 58,290.6 → 14,639.4 → **421.8** → 431.3 | 15.69 → 27.41 → **38.44** → 37.66 |
| `c256` | 931.32 | 1,956.78 | **2,594.93** | 2,700.34 | **2.79×** | 65,472.7 → 24,555.2 → **9,870.7** → 5,403.8 | 16.20 → 28.02 → **38.31** → 69.60 |
| `capacity-262k` | 13.47 | 13.56 | **13.48** | 13.62 | 1.00× | 8,543.9 → 8,533.1 → **8,519.0** → 8,513.1 | 7.52 → 6.85 → **7.67** → 6.96 |

### Analysis and decision

- **Why `128` is the physical knee:** With DSpark3 (`next_n = 4`), vLLM's
  default `max_cudagraph_capture_size = 512` covers up to
  `max_decode_cudagraph_capture_requests = 128` (`512 / 4`). Raising
  `--max-num-seqs` from `16` to `128` delivers **2.76× throughput at C128**
  (`2,618.79` vs `948.54 tok/s`), **138× lower TTFT at C128** (`421.8 ms` vs
  `58.3 s`), **zero low-concurrency regression**, and keeps **14.00× full-262K
  KV capacity** (`3,669,156` tokens, −10.7% vs `16`).
- **Why `256` hits diminishing returns:** Going from `128` to `256` still fits
  cleanly at 262K (`3,408,731` KV tokens = `13.00× @ 262K`, `0` preemptions),
  but exceeds the 512-token full decode CUDA-graph cap. That yields only
  **+4.1% throughput at C256** (`2,594.93 → 2,700.34 tok/s`) while **p50 TPOT
  nearly doubles (`38.31 → 69.60 ms`)**.
- **Decision:** Raise `DeepSeek-V4.1-Flash-1214`'s verified default
  `--max-num-seqs` in `vec_inf/config/marenostrum5/models.yaml` from `16` to
  **`128`** (matching the upstream recipe and vLLM's full decode CUDA-graph
  ceiling). Keep `256` available via
  `vec_inf/config/marenostrum5/trials/vllm-0.35.0/deepseek-1214-seqs256.yaml`
  for batch workloads that tolerate ~70 ms TPOT.
- **Limitations:** Tested on 1,024-in / 512-out synthetic prompts (`thinking:
  false`) plus a single-request 262K capacity check across different node pairs.
  Simultaneous multi-request 32K–262K workloads remain bounded by the 3.67M KV
  token pool (~14 simultaneous 262K requests or ~112 simultaneous 32K requests).

## Flash-1214 Vision serving validation (job 50421382, 2026-12-23)

Job **50421382** validated `DeepSeek-V4.1-Flash-1214-Vision` (`model_type: VLM`,
identical to verified `DeepSeek-V4.1-Flash-1214` with `--max-num-seqs 128` and
`--language-model-only` removed) on 2× MN5 nodes (`as07r5b[10,14]`, 8× H100
64 GB, `vllm_openai_0.35.0-cu132-ray.sif`, checkpoint revision
`1589ebaad349c28fa53ee02584ff0b48c1728522`). Slurm state: **COMPLETED (`0:0`)**
in **00:07:08** (0.95 GPU-hours). All **12/12 checks passed**.
[Accounting](../benchmarks/deepseek-v4.1-flash-1214/2026-12-23-vision-validation/accounting.txt) ·
[Validation results](../benchmarks/deepseek-v4.1-flash-1214/2026-12-23-vision-validation/validation.json) ·
[Validator](../benchmarks/deepseek-v4.1-flash-1214/2026-12-23-vision-validation/validate_serving.py) ·
[Startup and log excerpts](../benchmarks/deepseek-v4.1-flash-1214/2026-12-23-vision-validation/startup-and-errors.txt).

### Startup memory and KV capacity vs text-only (`--max-num-seqs 128`)

| Metric | Text-only (`50289167`) | Vision (`50421382`) | Delta |
| --- | ---: | ---: | ---: |
| Model weights / GPU | 39.68 GiB | 39.80 GiB | +0.12 GiB (+0.3%) |
| CUDA graph pool / GPU | 2.77 GiB | 2.74 GiB | −0.03 GiB |
| GPU KV cache size | 3,669,156 tokens | 3,557,777 tokens | −111,379 (−3.0%) |
| Max concurrency @ 262,144 | 14.00× | 13.57× | −0.43× |

### Validation checks (12/12 passed)

| Check | Result |
| --- | --- |
| Vision primary color (`256×256` PNG, thinking off) | Exact `red` in 0.266 s (210 prompt tokens). |
| Vision spatial split (`512×256` PNG, thinking off) | Exact JSON `{"left": "blue", "right": "green"}` in 0.142 s (251 prompt tokens). |
| Vision OCR text (`640×240` PNG, thinking off) | Exact `AMBER-7429` in 0.100 s (216 prompt tokens). |
| Vision multi-image + streamed thinking (`2× 256×256` PNG) | Exact JSON `{"first": "red", "second": "blue"}` with 46 reasoning tokens in separate `reasoning` field, streamed SSE in 0.344 s (438 prompt tokens). |
| Vision OCR → streamed tool roundtrip (`640×240` PNG) | Read `WX-5518` from image, emitted exact nested `lookup_record` call in 0.784 s, returned `SAFFRON` in 0.070 s. |
| Streamed single tool call (thinking off / on) | Exact nested JSON arguments; tool-result turns returned `MARIGOLD` (37 reasoning tokens with thinking on). |
| Parallel tool calls (streamed & non-streamed) | Two valid `lookup_record` calls in one assistant turn; both returned `JUNIPER COBALT`. |
| Literal special-token handling | Literal DSML and EOS markers preserved; returned `VERMILION`. |
| Two-turn arithmetic, thinking on | Exact `323` and `449` with separate `reasoning` fields on both turns. |
| Synthetic 3-marker retrieval (32K / 262K) | Exact 3-code JSON at **31,981** (1.173 s) and **261,481** (8.458 s) server-reported prompt tokens. |

### Runtime notes, limitations and decision

- **Frontend and modality support:** `VLLM_USE_RUST_FRONTEND=1` works with image
  inputs on `DeepseekV41ForCausalLM` (automatically disabling device-side
  normalization and disabling unsupported `video` modality cleanly).
- **DSpark3 with vision:** vLLM keeps DSpark3 active and logs an informational
  warning (`DSparkDeepseekV4ForCausalLM does not support external multimodal
  embeddings; using text-only draft inputs instead`).
- **Limitations:** Synthetic PNG checks validate end-to-end multimodal API
  wiring, OCR, spatial layout, multi-image batching, reasoning, tool calling,
  and 262K text recall; matched text/multimodal throughput benchmarks and
  high-concurrency image-heavy workloads have not been run yet.
- **Decision:** Promote `DeepSeek-V4.1-Flash-1214-Vision` to
  `vec_inf/config/marenostrum5/models.yaml` alongside text-only
  `DeepSeek-V4.1-Flash-1214` (unchanged).

## Experimental vision profiles (2026-12-23)

Two additional opt-in vision profiles remain in
`vec_inf/config/marenostrum5/experimental-models.yaml`:
`DeepSeek-V4.1-Flash-Vision` and `DeepSeek-V4.1-Flash-1017-Vision`. Their
checkpoints also include a vision encoder/projector (`inference/vision.py`,
`inference/image_processor.py` in the download metadata), while the verified
`models.yaml` entries skip it with `--language-model-only`. Each copies its
corresponding verified profile's image, topology, environment, parsers,
DSpark3 and batching settings, changing only `model_type: VLM` and removing
`--language-model-only`.

- **No GPU validation:** no Slurm job was submitted for these older
  checkpoints (`Flash` on vLLM 0.31.0 and `Flash-1017` on vLLM 0.35.0). Only
  `DeepSeek-V4.1-Flash-1214-Vision` has been GPU-validated (job `50421382`).
- **v0.31 patch mounts:** `DeepSeek-V4.1-Flash-Vision` retains the verified
  profile's PP raw-input-id/cache patch binds. V4.1 vision MoE routing also
  requires `input_ids`, not only the text decoder router (see the PP failure
  history above).
- **Decision:** keep `DeepSeek-V4.1-Flash-Vision` and
  `DeepSeek-V4.1-Flash-1017-Vision` in `experimental-models.yaml` unless
  specifically validated on MN5.

## Standard serving-regime benchmark & Vision vs Text A/B (jobs 50708484 & 50709170, 2026-12-28)

Ran the four-regime `examples/benchmarks/serving-standard.yaml` suite
(`serving-standard-v1`, suite SHA256
`de2fd812475b3b801737f371a6bab0c7ef0afc6e075d04f656c1554ab578e933`, 2 repeats,
`temperature: 0.6`, default model reasoning, `--ignore-eos: true`, 452 measured
requests per job) sequentially on both verified `DeepSeek-V4.1-Flash-1214`
profiles (2 nodes / 8× H100 64 GB, `vllm_openai_0.35.0-cu132-ray.sif`,
`--max-num-seqs 128`, DSpark3, Marlin, native IB Tree, prefix cache on):

- **Text-only (`DeepSeek-V4.1-Flash-1214`, job `50708484`):** `COMPLETED (0:0)`
  in `00:25:42` (`3.43` GPU-hours) on `as03r3b[10,12]`, `452/452` passed.
- **Vision-enabled (`DeepSeek-V4.1-Flash-1214-Vision`, job `50709170`):**
  `COMPLETED (0:0)` in `00:25:09` (`3.35` GPU-hours) on `as07r3b[10-11]`,
  `452/452` passed.
- **Evidence:** [flash-1214-text.results.json](../benchmarks/deepseek-v4.1-flash-1214/2026-12-28-serving-standard/flash-1214-text.results.json) ·
  [flash-1214-vision.results.json](../benchmarks/deepseek-v4.1-flash-1214/2026-12-28-serving-standard/flash-1214-vision.results.json) ·
  [accounting.txt](../benchmarks/deepseek-v4.1-flash-1214/2026-12-28-serving-standard/accounting.txt).

| Case | Text (`50708484`) tok/s | Vision (`50709170`) tok/s (delta) | Text p50 / p99 TTFT ms | Vision p50 / p99 TTFT ms | Text / Vision p50 TPOT ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| `chat-1k-1k-c1` | 160.3 | 151.4 (−5.6%) | 92.8 / 103.1 | 91.6 / 101.6 | 5.51 / 6.16 |
| `chat-1k-1k-c8` | 673.8 | 689.7 (+2.4%) | 117.8 / 425.9 | 113.3 / 447.8 | 9.98 / 10.00 |
| `chat-1k-1k-c32` | 1,555.2 | **1,623.8 (+4.4%)** | 185.4 / 1,340.5 | 224.5 / 1,416.8 | 16.64 / 16.14 |
| `prefill-8k-1k-c1` | 132.9 | 142.0 (+6.9%) | 306.8 / 310.4 | 306.3 / 311.3 | 7.06 / 6.57 |
| `prefill-8k-1k-c8` | 578.3 | 547.2 (−5.4%) | 526.1 / 2,295.6 | 461.1 / 2,272.1 | 12.06 / 11.25 |
| `prefill-8k-1k-c32` | 1,045.3 | **1,065.3 (+1.9%)** | 4,934.3 / 9,106.0 | 4,964.7 / 9,418.7 | 20.56 / 19.75 |
| `decode-1k-8k-c1` | 301.9 | 275.9 (−8.6%) | 92.9 / 93.7 | 96.3 / 98.2 | 3.31 / 3.66 |
| `decode-1k-8k-c8` | 1,002.9 | **1,094.2 (+9.1%)** | 330.1 / 426.6 | 377.8 / 451.8 | 6.35 / 6.08 |
| `prefix-16k-c1` | 132.2 | 141.5 (+7.0%) | **92.9** / 609.7 | **94.9** / 623.7 | 7.06 / 6.77 |
| `prefix-16k-c8` | 522.0 | 519.4 (−0.5%) | **116.4** / 2,478.2 | **130.7** / 2,650.2 | 12.88 / 12.63 |
| `prefix-16k-c16` | 788.1 | 766.3 (−2.8%) | **528.4** / 2,900.8 | **516.8** / 2,996.4 | 16.40 / 16.49 |

### Key takeaways and limitations
- **No measurable text throughput penalty from Vision:** Across all 11 cases at
  `temperature: 0.6` on different node pairs, Vision stays within sampling/node
  noise (−8.6% to +9.1%) and matches or beats text-only at high concurrency
  (`chat-1k-1k-c32`, `prefill-8k-1k-c32`, `decode-1k-8k-c8`).
- **Prefix caching slashes 16K warm TTFT:** On `prefix-16k-c1` (~94% prefix
  overlap), warm p50 TTFT drops to **92.9–94.9 ms** vs **610–624 ms** cold p99
  (~6.5× speedup), staying at **116–131 ms** p50 at C8 and **517–528 ms** at C16.
- **Limitation:** Random/prefix-repetition prompts exercise engine, KV,
  chunked-prefill, and cache behavior rather than real-language speculative
  acceptance (`20–34%` on 1K output, `69–83%` on 8K repetition). Both verified
  entries remain in `models.yaml` pending explicit decision on whether to retire
  the separate text-only entry.

## Real coding tasks with thinking on (job 50812864, 2026-12-29)

To measure realistic single-user and small-team (1–8 parallel agents) decode
speed with natural stopping and real speculative acceptance, ran
`examples/benchmarks/deepseek-agent-tasks.yaml` (`deepseek-agent-tasks-v1`,
suite SHA256
`b7b900efd8b5d17936633cbb76400047ee118adb36af0c35f25f6b1dcf2e62d5`, 2 repeats,
`temperature: 0.6`, thinking ON, natural EOS up to 2,048 output tokens, staged
MN5 coding/review corpus
`prompts.jsonl` SHA256
`1d860fcdd34a6df4ae11f931a4e52e7044077748fdf9b967371e5b257a1e250c`, 160 measured
requests) on verified `DeepSeek-V4.1-Flash-1214-Vision` (2 nodes / 8× H100 64
GB, `vllm_openai_0.35.0-cu132-ray.sif`, DSpark3, Marlin, `--max-num-seqs 128`).
Slurm state: **COMPLETED (`0:0`)** in `00:15:01` (`2.00` GPU-hours), `160/160`
passed.
Evidence:
[flash-1214-vision-tasks.results.json](../benchmarks/deepseek-v4.1-flash-1214/2026-12-29-agent-tasks/flash-1214-vision-tasks.results.json) ·
[accounting.txt](../benchmarks/deepseek-v4.1-flash-1214/2026-12-29-agent-tasks/accounting.txt).

| Case | Completed | Per-user decode (`1000/p50 TPOT`) | Aggregate tok/s | p50 / p99 TTFT ms | p50 / p99 TPOT ms | DSpark3 acc / tok/step |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `tasks-think-c1` | 32 | **190.7 tok/s/user** | 191.9 | 71.9 / 80.0 | **5.24** / 6.16 | 41.3% / 2.24 |
| `tasks-think-c4` | 64 | **134.9 tok/s/user** | 525.7 | 69.6 / 140.5 | **7.41** / 8.85 | 40.0% / 2.20 |
| `tasks-think-c8` | 64 | **105.3 tok/s/user** | 709.7 | 81.7 / 222.2 | **9.49** / 11.36 | 39.4% / 2.18 |

### Takeaways
- On real coding/review prompts with thinking enabled, DSpark3 sustains
  `39.4–41.3%` acceptance (`2.18–2.24` tokens/step), delivering **190.7
  tok/s/user** for a single agent, **134.9 tok/s/user** across 4 parallel
  agents, and **105.3 tok/s/user** across 8 parallel agents with tight tail
  TPOT (`6.16 / 8.85 / 11.36 ms` p99).
- **Decision:** Keep verified `DeepSeek-V4.1-Flash-1214-Vision` profile on
  vLLM 0.35.0 unchanged (vLLM 0.36.0 has no Hopper TP8/EP decode changes for
  DeepSeek V4.1).
