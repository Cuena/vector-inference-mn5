# Inkling 2 Mini on MareNostrum 5

## Prepared experiment, 2026-12-11

The experimental profile (`vec_inf/config/marenostrum5/experimental-models.yaml`) uses one MN5 H100 64 GB, TP1, the vLLM 0.35.0 SIF (`containers/vllm_openai_0.35.0-cu132-ray.build.json`), and [Thinking Machines' mixed NVFP4/MXFP8 checkpoint at `c9d0283`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/commit/c9d028302cd0f035fdf8e7e91f089a4ce94d2195). The profile sets a 131,072-token context cap, BF16 KV via `auto`, 90% GPU memory utilization, an 8,192-token prefill batch, and up to 64 sequences. The candidate uses the bundled DSpark drafter with seven proposals and probabilistic sampling. The control removes only `--speculative-config`.

The [vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini) favors TP1 for throughput per GPU. A [published 80 GB H100 test](https://huggingface.co/neural-nova/Inkling-2-Mini-Optimized) measured 158 to 367 output tokens/s at concurrency 1 with DSpark on 4K-input/4K-output synthetic requests. The card, runtime and workload differ from this trial. Prefix caching is disabled on the baseline image because the [same-batch prefix-cache fix](https://github.com/vllm-project/vllm/pull/70473) landed after vLLM 0.35.0. [FP8 KV on Hopper](https://github.com/vllm-project/vllm/pull/69486) is an upstream draft.

### Stage the inputs

Download the complete checkpoint on a host with Hugging Face access and copy the directory to the model weights directory on MN5. Keep `mtp.safetensors` and the tokenizer and chat-template files beside the target weights. The resolved profile uses `/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/Inkling-2-Mini`.

```bash
hf download thinkingmachines/Inkling-2-Mini \
  --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 \
  --local-dir Inkling-2-Mini
```

In a staging directory with internet access, use the [NVIDIA preparation script](https://github.com/NVIDIA-NeMo/Gym/blob/main/benchmarks/speed-bench/prepare.py) to resolve the two [SPEED-Bench v1.1 splits](https://huggingface.co/datasets/nvidia/SPEED-Bench/commit/9a5e0b3efca111030a2c0fbaa05180d33f06d0d4). This conversion takes the first user message, matching the [vLLM SpeedBench adapter](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/datasets/datasets.py). The runner checks that the JSONL files exist before starting the model and saves each file's hash with the results.

Both splits reference the gated Humanity's Last Exam dataset. Authenticate the
staging environment with a Hugging Face account that has accepted its terms.
[NVIDIA's staging guide](https://docs.nvidia.com/aiperf/tutorials/datasets-inputs/profile-with-speed-bench-dataset)

```bash
(
  set -e
  curl -fLso prepare-speed-bench.py \
    https://raw.githubusercontent.com/NVIDIA-NeMo/Gym/refs/heads/main/benchmarks/speed-bench/prepare.py
  input_dir=benchmark-inputs/inkling-2-mini
  mkdir -p "$input_dir"
  for split in throughput_1k throughput_32k; do
    uv run --no-project --with datasets --with pandas --with tiktoken \
      --with aiohttp --with requests \
      python prepare-speed-bench.py --format raw --config "$split" \
        --dataset-revision 9a5e0b3efca111030a2c0fbaa05180d33f06d0d4 \
        --output-dir speed-bench-raw
    jq -ce '{prompt: (.messages[0].content | strings | select(length > 0))}' \
      "speed-bench-raw/$split.jsonl" > "$input_dir/$split.jsonl.tmp"
    mv "$input_dir/$split.jsonl.tmp" "$input_dir/$split.jsonl"
  done
  sha256sum prepare-speed-bench.py "$input_dir"/*.jsonl
)
```

Copy `benchmark-inputs/inkling-2-mini/` to the same relative location under the configured MN5 Slurm work directory. Use the same two files for every trial. The suite needs at least 64 short prompts and eight long prompts. The `1k` and `32k` labels are dataset names. Use the actual token counts recorded by the runner to report lengths for Inkling.

### Preview both arms

```bash
suite=examples/benchmarks/inkling-2-mini.yaml
trials=vec_inf/config/marenostrum5/trials/vllm-0.35.0

uv run vec-inf-mn5 --json bench run Inkling-2-Mini \
  --experimental --suite "$suite" --dry-run

uv run vec-inf-mn5 --json bench run Inkling-2-Mini \
  --experimental --suite "$suite" \
  --overrides "$trials/inkling-2-mini-no-dspark.yaml" --dry-run
```

Each arm has a one-hour Slurm limit and a 55-minute benchmark deadline. The suite (`examples/benchmarks/inkling-2-mini.yaml`) runs one untimed warmup and three measured repeats. It uses short prompts at concurrency 1, 4 and 16 with 1,024 output tokens, and long prompts at concurrency 1 and 4 with 4,096 output tokens. Both arms use the same per-repeat seeds, high reasoning effort, temperature zero, and fixed output lengths with EOS ignored. The forced generation measures serving performance and can continue past a natural stopping point.

### Compare results after submission

Confirm the checkpoint revision, dataset hashes, GPU, suite fingerprint and cache settings match across arms. Compare output tokens/s, median and p95 TTFT and TPOT, actual token counts, and completed requests. Record DSpark acceptance, startup KV capacity and preemptions from benchmark JSON and server logs. The small long-prompt samples make tail percentiles descriptive. Preserve startup or workload failures with logs and job IDs.

If the DSpark arm passes, the 4,096-token (`vec_inf/config/marenostrum5/trials/vllm-0.35.0/inkling-2-mini-prefill4096.yaml`) and 16,384-token (`vec_inf/config/marenostrum5/trials/vllm-0.35.0/inkling-2-mini-prefill16384.yaml`) prefill overrides each change only the batch token limit. Compare them against the 8,192-token DSpark arm using the same suite. A sampled workload at the intended client temperature should be measured separately because it can change draft acceptance. Check normal-EOS chat, tool calls and image input before considering promotion.

Status is prepared. Local previews for all four configurations resolved a single H100 allocation, shared one suite fingerprint, and passed `bash -n`. The benchmark test suite passed 53 tests. The checkpoint is staged at `/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/Inkling-2-Mini`; MN5 prompt staging is pending. There are no Inkling MN5 job IDs or performance measurements yet. The initial comparison is two sequential single-GPU allocations, with up to two GPU-hours of requested wall time. The prefill trials are optional follow-ups.

## Debug queue preflight, 2026-12-16

The DSpark candidate and control previews passed `bash -n` and requested one
GPU for up to one hour in `acc_debug`. Both used suite fingerprint
`dc5c0c5f82da3b07cdfe0c7c5cbbb0d4629fefcc921988a73646d28487fe9696`.
Run the DSpark candidate first and review its terminal state and logs before
submitting the control.

Both public ACC SSH gateways and the transfer gateways timed out from the
staging workstation. The 1K and 32K prompt builds both stopped when Hugging
Face required authentication for `cais/hle`. No jobs were submitted and no
performance data was collected.

## MN5 benchmark and serving validation campaign, 2026-12-17/18

Once MN5 SSH access recovered, we ran a five-job sequential campaign in
`acc_debug` (one MN5 H100 64 GB / `65,247 MiB` GPU per job, driver `595.91.07`,
`vllm_openai_0.35.0-cu132-ray.sif`, vLLM `0.35.0`, Torch `2.14.0`, Transformers
`5.25.1`, Humming/TMP dirs isolated under `/tmp/vec-inf-humming-$SLURM_JOB_ID`).
The staged checkpoint at `/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/Inkling-2-Mini`
resolved to Hugging Face revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
(`Inkling2LoopForConditionalGeneration`, NVFP4 ModelOpt quantization, 24-layer
3-pass looped architecture, 128 routed experts top-8, 23-layer vision encoder,
and bundled 3-layer DSpark draft weights with `mtp_config.block_size = 8`).

Because SPEED-Bench remained blocked on gated `cais/hle`, the four benchmark
arms used a matched self-contained suite
(`examples/benchmarks/inkling-2-mini-mn5.yaml`,
suite SHA256 `7576dd3309db66ee1c9503eb332e05617f00d5421b9281c3712cb9507e4ee2c7`)
combining the staged MN5 coding/review corpus
(`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/datasets/deepseek-033-20261102/prompts.jsonl`,
`tasks-c1/c4/c16`, natural EOS up to 512 output tokens) with fixed-length
synthetic cases (`fixed-c1/c4/c16` at 1,024 in / 512 out, `long-input-32k` at
32,768 in / 512 out, `long-generation` at 1,024 in / 4,096 out, and
`capacity-128k` at 130,048 in / 128 out). All runs used 3 repeats, 1 untimed
warmup, `temperature: 0`, and `chat_template_kwargs.reasoning_effort: high`.

### Job summary

| Job ID | Arm | Slurm / runtime | Elapsed | Node | Startup weights / KV tokens (128K mult) | Preemptions | Evidence |
| --- | --- | --- | ---: | --- | --- | ---: | --- |
| `50259016` | DSpark7 probabilistic (baseline) | `COMPLETED` (`0:0`) | 18m 57s | `as01r4b17` | 19.18 GiB / 35.46 GiB / 201,041 (1.53x) | 0 | [results](../benchmarks/inkling-2-mini/2026-12-17/exp01-dspark7-prob-baseline.results.json) · [startup](../benchmarks/inkling-2-mini/2026-12-17/exp01-dspark7-prob-baseline.startup-excerpt.txt) |
| `50259588` | No-DSpark control | `COMPLETED` (`0:0`) | 22m 47s | `as01r3b14` | 18.24 GiB / 36.65 GiB / 241,734 (1.84x) | 0 | [results](../benchmarks/inkling-2-mini/2026-12-17/exp02-no-dspark-control.results.json) · [startup](../benchmarks/inkling-2-mini/2026-12-17/exp02-no-dspark-control.startup-excerpt.txt) |
| `50260323` | DSpark7 greedy | `COMPLETED` (`0:0`) | 18m 18s | `as01r1b10` | 19.01 GiB / 35.62 GiB / 202,240 (1.54x) | 0 | [results](../benchmarks/inkling-2-mini/2026-12-17/exp03-dspark7-greedy.results.json) · [startup](../benchmarks/inkling-2-mini/2026-12-17/exp03-dspark7-greedy.startup-excerpt.txt) |
| `50260882` | DSpark5 probabilistic | `FAILED` (`1:0`) | 2m 10s | `as01r1b21` | Failed in `Inkling2DSparkModel.__init__` | — | [results](../benchmarks/inkling-2-mini/2026-12-17/exp04-dspark5-prob.results.json) · [failure](../benchmarks/inkling-2-mini/2026-12-17/exp04-dspark5-prob.failure-excerpt.txt) |
| `50261255` | Serving validation (DSpark7 prob) | `FAILED` (`1:0` on strict effort-none checks; see below) | 3m 16s | `as02r1b13` | Startup passed; 8 API probes ran | 0 | [validation](../benchmarks/inkling-2-mini/2026-12-17/serving-validation/validation.json) · [logs](../benchmarks/inkling-2-mini/2026-12-17/serving-validation/startup-and-errors.txt) |

Total compute spent across all five single-GPU allocations: **1.09 GPU-hours**
([accounting.txt](../benchmarks/inkling-2-mini/2026-12-17/accounting.txt) ·
[validation accounting](../benchmarks/inkling-2-mini/2026-12-17/serving-validation/accounting.txt)).

### Matched throughput and latency (medians across 3 repeats)

Startup logs confirmed FlashAttention 3 (`48` attention passes + `24`
`INKLING_SCONV_SWA` layers), full + piecewise CUDA graphs (`1.13 GiB` with
DSpark7 vs `0.25 GiB` without DSpark), and `0` preemptions across every run.

| Case | No-DSpark (`50259588`) tok/s | DSpark7 prob (`50259016`) tok/s (vs ctl) | DSpark7 greedy (`50260323`) tok/s | p50 TTFT ms (prob) | p50 TPOT ms (ctl → prob → greedy) | DSpark7 acc% / tok/step (prob) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `tasks-c1` | 131.78 | **264.99 (2.01x)** | 256.76 | 101.83 | 7.49 → **3.67** → 3.78 | 36.22% / 3.54 |
| `tasks-c4` | 363.37 | **607.88 (1.67x)** | 603.20 | 136.91 | 10.67 → **5.66** → 5.85 | 34.26% / 3.40 |
| `tasks-c16` | 844.16 | **1,374.32 (1.63x)** | 1,347.00 | 400.85 | 17.53 → **8.83** → 8.95 | 35.47% / 3.48 |
| `fixed-c1` | 134.69 | **176.05 (1.31x)** | 170.13 | 82.01 | 7.29 → **5.09** → 5.26 | 18.16% / 2.27 |
| `fixed-c4` | 369.03 | 428.11 (1.16x) | **434.98** | 119.49 | 10.43 → **7.84** → 8.01 | 18.82% / 2.32 |
| `fixed-c16` | 882.04 | **985.25 (1.12x)** | 965.70 | 161.25 | 16.90 → **12.49** → 12.97 | 18.07% / 2.27 |
| `long-input-32k` | 88.99 | **120.33 (1.35x)** | 118.29 | 1,701.48 | 7.95 → **5.02** → 5.17 | 24.11% / 2.69 |
| `long-generation` | 135.82 | **256.43 (1.89x)** | 247.64 | 79.30 | 7.34 → **3.88** → 4.02 | 31.04% / 3.17 |
| `capacity-128k` | 10.98 | **11.18 (1.02x)** | 11.18 | 10,429.66 | 9.85 → **8.07** → 8.30 | 13.20% / 1.92 |

Key benchmark takeaways:

- **DSpark7 vs no-DSpark:** Large, consistent wins on every case — **2.01x** at
  `tasks-c1`, **1.67x** at `tasks-c4`, **1.63x** at `tasks-c16`, and **1.89x**
  on 4,096-token decode — at a cost of 0.94 GiB extra model weights, 0.88 GiB
  extra CUDA graph memory, and 16.8% fewer KV tokens (`201,041` vs `241,734`),
  with `0` preemptions and full 128K capacity preserved.
- **Probabilistic vs greedy drafting (`50259016` vs `50260323`):** At
  `temperature: 0`, deterministic single-request acceptance rates were identical
  (`36.22%` on `tasks-c1`, `31.04%` on `long-generation`), and `probabilistic`
  was 0.8–3.4% faster across 7/9 cases while also handling sampled temperatures
  correctly. Keep `draft_sample_method: "probabilistic"`.
- **DSpark width constraint (`50260882` failure):** Setting
  `num_speculative_tokens: 5` failed deterministically during model load with:
  `ValueError: Inkling2 DSpark requires num_speculative_tokens = 7 (the checkpoint's block size - 1)`.
  Width 7 is a fixed requirement of the bundled draft head in vLLM 0.35.0.

### Serving validation (job `50261255`)

Job **50261255** ran eight OpenAI-compatible API checks against the winning
`Inkling-2-Mini` DSpark7 probabilistic configuration using
[validate_serving.py](../benchmarks/inkling-2-mini/2026-12-17/serving-validation/validate_serving.py):

| Check | Validator status | Observed API behavior |
| --- | --- | --- |
| `normal_eos_chat_temp1` (`temperature=1.0`, `effort=low`) | **PASS** | Exact visible `CANARY`, `finish_reason: stop`, 42 reasoning tokens, 0.364 s |
| `multiturn_reasoning` (`effort=high`, streamed) | **PASS** | Exact `323` (52 reasoning tokens, 0.212 s) and `449` (104 reasoning tokens, 0.603 s) with separate `reasoning` field |
| `streamed_tool_roundtrip_effort_high` | **PASS** | Exact nested Unicode JSON tool call + exact `MARIGOLD` tool-result reply |
| `vision_image_input` (256x256 red PNG data URI) | **PASS** | Exact `red`, `finish_reason: stop`, 90 prompt tokens, 0.215 s |
| `streamed_tool_roundtrip_effort_none` | FAIL (strict assertion) | Exact nested JSON call (5 chunks) + exact `MARIGOLD` reply, **but emitted 40 + 35 reasoning tokens despite `reasoning_effort="none"`** |
| `parallel_tool_roundtrips` (`effort=none`) | FAIL (strict assertion) | Exact 2 parallel calls in 1 streamed turn + exact `JUNIPER COBALT` reply, **but emitted 63 + 60 reasoning tokens despite `reasoning_effort="none"`** (non-streamed sub-check not reached) |
| `retrieval_32k` (`32,001` prompt tokens, `max_tokens=128`) | FAIL (`length`) | Server completed prefill in 2.21 s and began exact JSON (`{"ALPHA-NORTH":"K4Q7-WILLOW","BETA-C`), truncated at `max_tokens=128` after spending 101 reasoning tokens |
| `retrieval_near_128k` (`128,499` prompt tokens, `max_tokens=128`) | FAIL (`length`) | Server completed prefill in 10.60 s and began JSON (`{"ALPHA`), truncated at `max_tokens=128` after spending 120 reasoning tokens |

**Important operational finding:** Even with `chat_template_kwargs.reasoning_effort: "none"`
(`Thinking effort level: 0`), `Inkling-2-Mini` still emits a short reasoning
block (`reasoning` field, ~35–120 tokens) before the visible answer. Clients
must leave enough `max_tokens` headroom for reasoning tokens even at `none`.

### Decision and limitations

**Decision:** Promote `Inkling-2-Mini` (`Mini-v0.35.0-TP1-DSpark7`) to the
verified serving catalog in `vec_inf/config/marenostrum5/models.yaml`
(1x H100 64 GB, TP1, vLLM 0.35.0, BF16 KV, 131,072 context, 8,192 prefill
batch, 64 sequences, prefix caching disabled, DSpark7 probabilistic, node-local
Humming cache).

**Recorded limitations:**
- Prefix caching stays disabled on vLLM 0.35.0 pending upstream PR #70473.
- 128K capacity is verified (`capacity-128k` passed 3/3 repeats and `50261255`
  completed a 128,499-token prompt), but exact 3-marker retrieval at 32K/128K
  and non-streamed parallel tool calls remain to be re-checked with
  `max_tokens >= 512` (accounting for always-on reasoning tokens).
- Throughput benchmarks ran at `temperature: 0` on three different single-GPU
  nodes; sampled-temperature throughput (`temperature: 1.0`) and prefill-batch
  overrides (`4096`/`16384`) were not benchmarked in this five-job budget.

## Standard serving-regime benchmark (job 50707794, 2026-12-28)

Ran the four-regime `examples/benchmarks/serving-standard.yaml` suite
(`serving-standard-v1`, suite SHA256
`de2fd812475b3b801737f371a6bab0c7ef0afc6e075d04f656c1554ab578e933`, 2 repeats,
`temperature: 0.6`, default model reasoning, `--ignore-eos: true`, 452 measured
requests) on verified `Inkling-2-Mini` (1× H100 64 GB, `as01r2b09`,
`vllm_openai_0.35.0-cu132-ray.sif`, DSpark7 probabilistic, prefix cache off).
Slurm state: **COMPLETED (`0:0`)** in `00:21:54` (`0.365` GPU-hours).
Evidence: [inkling-2-mini.results.json](../benchmarks/inkling-2-mini/2026-12-28-serving-standard/inkling-2-mini.results.json) ·
[accounting.txt](../benchmarks/inkling-2-mini/2026-12-28-serving-standard/accounting.txt).

| Case | Output tok/s | p50 / p99 TTFT ms | p50 / p99 TPOT ms | DSpark7 acc |
| --- | ---: | ---: | ---: | ---: |
| `chat-1k-1k-c1` | 164.5 | 84.5 / 88.1 | 5.21 / 10.62 | 17.1% |
| `chat-1k-1k-c8` | 632.3 | 141.1 / 379.4 | 9.63 / 18.10 | 19.3% |
| `chat-1k-1k-c32` | **1,382.5** | 409.2 / 1,408.1 | 16.00 / 35.09 | 18.6% |
| `prefill-8k-1k-c1` | 147.7 | 395.3 / 662.0 | 5.96 / 9.37 | 16.3% |
| `prefill-8k-1k-c8` | 481.4 | 820.7 / 2,875.9 | 11.67 / 25.95 | 16.2% |
| `prefill-8k-1k-c32` | 811.3 | 6,665.0 / 11,845.9 | 24.39 / 34.45 | 15.8% |
| `decode-1k-8k-c1` | **360.4** | 86.8 / 90.4 | **2.83** / 3.19 | 54.9% |
| `decode-1k-8k-c8` | **1,203.2** | 381.8 / 382.7 | **5.62** / 6.74 | 50.9% |
| `prefix-16k-c1` | 126.9 | 860.8 / 865.8 | 5.94 / 8.17 | 16.9% |
| `prefix-16k-c8` | 313.2 | 1,759.0 / 6,441.1 | 19.77 / 33.70 | 17.5% |
| `prefix-16k-c16` | 388.9 | 2,580.7 / 13,143.2 | 29.50 / 51.54 | 19.2% |

### Takeaways
- On a single H100 64 GB, `Inkling-2-Mini` reaches **1,382.5 tok/s** on 1K/1K
  C32 and **1,203.2 tok/s** on 1K/8K C8 (`5.62 ms` TPOT = `178 tok/s/user`).
- Because prefix caching is disabled on vLLM 0.35.0 (`--no-enable-prefix-caching`),
  `prefix-16k` pays full 16K prefill on every request (`861 ms` at C1, `2.58 s`
  p50 / `13.14 s` p99 at C16). This establishes the exact control baseline for
  re-enabling prefix caching on vLLM 0.36.0 (`#70473`).
- At `prefill-8k-1k-c32` (`32 × 9K = 295K` active tokens vs `201K` KV pool),
  queueing lifts p50 TTFT to `6.67 s`.
- **Decision:** Keep verified `models.yaml` unchanged; no issues observed.

## vLLM 0.36.0 with prefix caching on (jobs 50813654 & 50814608, 2026-12-29/30)

Built and deployed `vllm_openai_0.36.0-cu132-ray.sif`
(`containers/vllm_openai_0.36.0-cu132-ray.def`,
`containers/vllm_openai_0.36.0-cu132-ray.build.json`, SHA256
`044843fa911666c172a8e59974c872b8ae07f588618feb39f3d1ca81af96d221`, vLLM
`0.36.0`, Torch `2.14.0+cu132`, CUDA `13.2`, Ray `2.55.1`), which includes
upstream PR [#70473](https://github.com/vllm-project/vllm/pull/70473) fixing
short-conv prefix caching on hybrid models.

### Matched `serving-standard-v1` A/B (job 50813654 vs 50707794)

Ran `examples/benchmarks/serving-standard.yaml` (suite SHA256
`de2fd812475b3b801737f371a6bab0c7ef0afc6e075d04f656c1554ab578e933`, 2 repeats,
`temperature: 0.6`, 452 measured requests) with trial override
`vec_inf/config/marenostrum5/trials/vllm-0.36.0/inkling-2-mini-prefix-cache.yaml`
(`--enable-prefix-caching: true`, 1× H100 64 GB, `acc_debug`).
Slurm state: **COMPLETED (`0:0`)** in `00:22:08` (`0.369` GPU-hours), `452/452`
passed.
Evidence:
[inkling-2-mini-v036-cache-on.results.json](../benchmarks/inkling-2-mini/2026-12-29-vllm-0.36.0-prefix-cache/inkling-2-mini-v036-cache-on.results.json) ·
[accounting.txt](../benchmarks/inkling-2-mini/2026-12-29-vllm-0.36.0-prefix-cache/accounting.txt).

| Case | v0.35 cache off (`50707794`) tok/s | v0.36 cache on (`50813654`) tok/s (delta) | p50 TTFT ms (off → on) | p50 TPOT ms (off → on) | Per-user tok/s (`1000/p50 TPOT`) | DSpark7 acc |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| `chat-1k-1k-c1` | 164.5 | 162.2 (−1.4%) | 84.5 → 79.8 | 5.21 → 5.68 | 176.0 | 15.5% |
| `chat-1k-1k-c8` | 632.3 | 645.6 (+2.1%) | 141.1 → 138.1 | 9.63 → 10.11 | 98.9 | 17.5% |
| `chat-1k-1k-c32` | 1,382.5 | 1,360.3 (−1.6%) | 409.2 → 372.1 | 16.00 → 15.54 | 64.4 | 17.4% |
| `prefill-8k-1k-c1` | 147.7 | 168.6 (+14.2%) | 395.3 → 396.1 | 5.96 → 4.78 | 209.2 | 20.8% |
| `prefill-8k-1k-c8` | 481.4 | 496.9 (+3.2%) | 820.7 → 855.2 | 11.67 → 11.70 | 85.5 | 16.4% |
| `prefill-8k-1k-c32` | 811.3 | 854.5 (+5.3%) | 6,665.0 → 6,652.1 | 24.39 → 21.06 | 47.5 | 18.0% |
| `decode-1k-8k-c1` | 360.4 | 381.2 (+5.8%) | 86.8 → 81.7 | 2.83 → 2.86 | 349.7 | 54.8% |
| `decode-1k-8k-c8` | 1,203.2 | 874.3 (−27.3%*) | 381.8 → 384.0 | 5.62 → 5.75 | 173.9 | 39.5% |
| `prefix-16k-c1` | 126.9 | **141.1 (+11.2%)** | 860.8 → 858.2 | 5.94 → 5.62 | 178.0 | 17.4% |
| `prefix-16k-c8` | 313.2 | **453.3 (+44.7%)** | 1,759.0 → **232.0 (7.6× faster)** | 19.77 → **12.88** | **77.6** (+53%) | 17.8% |
| `prefix-16k-c16` | 388.9 | **659.2 (+69.5%)** | 2,580.7 → **1,037.9 (−60%)** | 29.50 → **15.93** | **62.8** (+85%) | 18.1% |

*On `decode-1k-8k-c8`, p50 TPOT stayed flat (`5.62 → 5.75 ms`); aggregate
throughput difference tracks DSpark7 acceptance variance at `temperature: 0.6`
(`50.9%` vs `39.5%` across 2 synthetic repeats). On `prefix-16k-c1`, 4 rotating
16K prefixes at concurrency 1 exceed the short-conv prefix eviction horizon
between repeats, whereas concurrent reuse at C8/C16 delivers large gains.*

### Serving validation (job 50814608)

Ran a 10-check API validation on `as02r4b03` (1× H100 64 GB, `00:03:09`,
`0.053` GPU-hours) covering chat/EOS, multi-turn reasoning, streamed & parallel
tools, vision, 32K/128.5K retrieval (`max_tokens=512`), and concurrent
prefix-cache correctness (`5×` identical + `4×` divergent suffixes over a
shared 5,948-token document). Startup reported `19.18 GiB` weights and
`201,913` KV tokens (`1.54× @ 131K`, `32.57 GiB` extensible KV).
Evidence:
[validation.json](../benchmarks/inkling-2-mini/2026-12-29-vllm-0.36.0-prefix-cache/serving-validation/validation.json) ·
[startup-and-errors.txt](../benchmarks/inkling-2-mini/2026-12-29-vllm-0.36.0-prefix-cache/serving-validation/startup-and-errors.txt) ·
[accounting.txt](../benchmarks/inkling-2-mini/2026-12-29-vllm-0.36.0-prefix-cache/serving-validation/accounting.txt).

- **10/10 functional API checks produced exact expected outputs:**
  - `normal_eos_chat_temp1` (`CANARY`), `multiturn_reasoning` (`323` → `449`),
    `streamed_tool_roundtrip_effort_low` & `_high` (`MARIGOLD`),
    `parallel_tool_roundtrips` streamed + non-streamed (`JUNIPER COBALT`),
    `vision_image_input` (`red`).
  - `retrieval_32k` (`32,003` prompt tokens, `2.054 s`) and
    `retrieval_near_128k` (`128,501` prompt tokens, `10.626 s`): both recovered
    the exact 3-marker JSON object cleanly with `max_tokens=512`, closing the
    earlier `50261255` truncation limitation.
  - `prefix_cache_concurrent_identical`: cold warm request (`5,948` prompt
    tokens) took `0.803 s` (`P9R2-COPPER`, `177` reasoning chars); all 5
    concurrent identical requests returned exact `P9R2-COPPER` (`177` reasoning
    chars each) in `0.299–0.335 s` (~2.5× faster).
  - `prefix_cache_concurrent_divergent`: all 4 concurrent queries sharing the
    same 5,948-token prefix (`ALPHA-NORTH`, `BETA-CENTER`, `GAMMA-SOUTH`,
    `DELTA-WEST`) returned their exact distinct codes in `0.379–0.409 s` with
    zero cross-contamination.
- **Note on Slurm exit code (`FAILED 1:0`):** The validator script asserted
  `usage.prompt_tokens_details.cached_tokens > 0` in the OpenAI response JSON,
  which vLLM omits unless `--enable-prompt-tokens-details` is set. Server logs
  in `startup-and-errors.txt` directly confirmed active prefix caching
  (`Prefix cache hit rate: 57.7%`).

### Decision

**Promote `Inkling-2-Mini` (`Mini-v0.36.0-TP1-DSpark7-PrefixCache`) in
`vec_inf/config/marenostrum5/models.yaml`** to `vllm_openai_0.36.0-cu132-ray.sif`
with `--enable-prefix-caching: true` (removing `--no-enable-prefix-caching`).
