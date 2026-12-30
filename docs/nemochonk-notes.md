# Mistral 5 (NemoChonk) Nano and Flash on MareNostrum 5

## Prepared experiments, 2026-12-17

Two experimental profiles are prepared in
`vec_inf/config/marenostrum5/experimental-models.yaml`
for Mistral AI's December 17, 2026 Mistral 5 preview checkpoints:

| Model | Hugging Face revision | Stored safetensors | Architecture summary | MN5 H100 64 GB topology |
| --- | --- | ---: | --- | --- |
| [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/commit/734979ee6f2e51b194a223139ce58b00f7a6dde2) | `734979e` | 58.94 GiB (63,290,582,542 B, 4 shards) | 95.2B total / 6.7B active, 72 layers (GDP linear attention + sparse MQA `topk=2048`, `n_heads=16`, `dsa.n_heads=4`, `gdp.n_qk_heads=24`), 512 MXFP4 routed experts + 1 shared, MXFP8 trunk, 3-token MTP, Pixtral vision, 262,144 vocab | **1 node, 2 GPUs (TP2)**; optional TP4 override |
| [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/commit/418b84aa0a1f4c912fe220f544f515a44b259389) | `418b84a` | 240.53 GiB (258,266,030,870 B, 13 shards) | 422.1B total / 24.1B active, 92 layers (GDP linear attention + sparse MQA `topk=2048`, `n_heads=32`, `dsa.n_heads=8`, `gdp.n_qk_heads=40`), 512 MXFP4 routed experts + 1 shared, BF16 trunk, 3-token MTP, Pixtral vision, 262,144 vocab | **2 nodes, 8 GPUs (TP8 via Ray)** |

### Key MN5 sizing and architecture constraints

- **MN5 H100s have 64 GB (`65,247 MiB` = 63.72 GiB), not 80 GB.** Upstream docs
  list "1x H100" for Nano assuming 80 GB cards. On MN5, Nano's 58.94 GiB stored
  weights leave virtually no headroom on one 64 GB GPU for KV cache, GDP
  recurrent state, activations, and CUDA graphs. The prepared Nano baseline uses
  **TP2 (2 GPUs, ~29.5 GiB weights/GPU)** with a
  TP4 override (`vec_inf/config/marenostrum5/trials/nemochonk/nemochonk-nano-tp4.yaml`)
  for full-node scaling.
- **Flash requires 2 nodes (8x64 GB H100, TP8).** Its 240.53 GiB weights exceed
  one 4-GPU node's usable VRAM budget (254.87 GiB raw). TP8 (~30.1 GiB
  weights/GPU) evenly divides `n_heads=32` (4/rank), `dsa.n_heads=8` (1/rank),
  `gdp.n_qk_heads=40` (5/rank), `vision_encoder.num_attention_heads=16` (2/rank),
  and `num_experts=512` (64/rank). Note that TP16 would not divide `dsa.n_heads`
  or `gdp.n_qk_heads`.
- **Pure tensor parallelism only.** The
  [Mistral vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview)
  explicitly notes that expert parallelism (EP), data parallelism (DP), and
  decode-context parallelism (DCP) are not validated for these checkpoints. Do
  not add `--enable-expert-parallel` or `--enable-ep-weight-filter`.
- **Auto-detected quantization, Hopper kernels, and Humming cache isolation.**
  Do not pass `--quantization`: vLLM auto-detects
  `mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts` (Nano) and
  `mistral_bf16_mxfp4_mxfp8_routed_experts` (Flash) from `params.json` and
  safetensors headers. On Hopper (SM90), MXFP4 routed experts run on Humming
  kernels, sparse-MQA runs on Triton kernels, and GDP runs on FLA. Both profiles
  isolate `HUMMING_CACHE_DIR` and `HUMMING_TMP_DIR` under `/tmp/vec-inf-humming-$SLURM_JOB_ID`
  to avoid the shared-GPFS/HOME cubin rename race observed on MN5 in earlier
  vLLM 0.32/0.34 trials.
- **Context and KV cache.** Both checkpoints support 1M tokens natively and
  default to `fp8_ds_mla` KV cache (`block_size=64`). Both MN5 baselines start
  conservatively at `--max-model-len 131072` and `gpu_memory_utilization: 0.90`.
  Raise to 262K via
  `vec_inf/config/marenostrum5/trials/nemochonk/nemochonk-ctx-262k.yaml`
  only after confirming startup KV capacity. If `fp8_ds_mla` hits an SM90 Triton
  issue, fall back to BF16 KV with
  `vec_inf/config/marenostrum5/trials/nemochonk/nemochonk-kv-bf16.yaml`.
- **Mistral tokenizer request protocol.** Mistral's `validate_request_params`
  rejects `chat_template_kwargs` with a validation error. Pass top-level
  `reasoning_effort` (`low`, `high`, or `max`) in `--extra-body` instead. The
  benchmark validator (`vec_inf/benchmark/spec.py`) now enforces this for
  `model_family: Mistral-5`, and `collect_provenance` hashes `params.json` and
  `tekken.json` alongside `config.json`/`tokenizer_config.json`.

### Prerequisite 1: Build and transfer the NemoChonk Singularity image

Stock `vllm_openai_0.35.0-cu132-ray.sif` does **not** include the Mistral 5
model architecture, quantization auto-detection, or `mistral-common >= 2.0.0rc1`
(`tekken.json` v15). Build a dedicated image from
`containers/vllm_openai_nemochonk-cu132-ray.def`
on the OpenStack builder before submitting any MN5 job:

- Base image: `vllm/vllm-openai:v0.35.0` (`sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2`),
  matching Torch `2.14.0+cu130`, CUDA `13.2.1`, FlashInfer `0.7.6.post1`, and
  Humming `0.1.20`.
- Fork overlay: `mistral/Mistral5-NemoChonk-Preview` pinned at commit
  `16916ca8d880553d3fa46e40715654c1b6d2f2c3` with Hopper precompiled wheel
  commit `5443de9e975463966b139b7d0432f074b3f0cfc2` (`VLLM_PRECOMPILED_WHEEL_VARIANT=cu132`),
  plus `mistral-common[image]>=2.0.0rc1`, `[runai,bench]`, and `ray[default]==2.55.1`.
- Build and verify on OpenStack, then copy and verify SHA256 at
  `/gpfs/scratch/bsc70/singularity/vllm_openai_nemochonk-cu132-ray.sif`:

```bash
singularity build vllm_openai_nemochonk-cu132-ray.sif \
  containers/vllm_openai_nemochonk-cu132-ray.def
singularity test vllm_openai_nemochonk-cu132-ray.sif
sha256sum vllm_openai_nemochonk-cu132-ray.sif
```

### Prerequisite 2: Confirm staged checkpoint directories on MN5

The profiles expect Mistral's consolidated checkpoint format (`params.json`,
`tekken.json`, `consolidated.safetensors.index.json`, and all
`consolidated-*-of-*.safetensors` shards) at:

- `/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/NemoChonk-Nano-95B-A7B-Preview` (4 shards, 58.94 GiB)
- `/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/NemoChonk-Flash-422B-A24B-Preview` (13 shards, 240.53 GiB)

### Benchmark suites

1. **Primary bring-up and throughput suite** —
   `examples/benchmarks/nemochonk.yaml`
   (`nemochonk-text-fixed`, fingerprint
   `f3101d935097cf59d44d751c9f1f4ec6ff51f94ff3aeec5ffa24fd7e2348f08e`):
   - Self-contained random-token workload (no external/gated dataset download
     required).
   - Shared across both Nano (`01:30:00` Slurm cap) and Flash (`02:00:00` Slurm
     cap) with `ready_timeout_seconds: 1800`, `case_timeout_seconds: 600`,
     `run_timeout_seconds: 4800`.
   - Warmup (`16` prompts, C16, `128` output tokens) + 3 repeats of:
     - `c1` / `c4` / `c16`: `1024` input, `512` output, `16`/`32`/`64` prompts
     - `long-input-32k`: `32768` input, `512` output, `4` prompts, C1 (exercises
       sparse-MQA `topk=2048` + GDP hybrid prefill)
     - `long-generation`: `1024` input, `4096` output, `1` prompt, C1
   - Temperature `0`, `--ignore-eos: true`, top-level `reasoning_effort: low`.
   - Limitation: random tokens measure serving throughput and KV/kernel
     stability, not realistic MTP3 acceptance rates or answer quality.

2. **Optional real-prompt MTP evaluation suite** —
   `examples/benchmarks/nemochonk-speed-bench.yaml`
   (`nemochonk-speed-bench`, fingerprint
   `4d0dd7e38f6cf08673475ad67f829ae875b1ce144466244e8b20aa22ad6a467c`):
   - Same SPEED-Bench v1.1 `throughput_1k` / `throughput_32k` prompt protocol as
     [Inkling-2-Mini](inkling-2-mini-notes.md), with top-level
     `reasoning_effort: high`.
   - Requires staging `benchmark-inputs/speed-bench/throughput_1k.jsonl` and
     `throughput_32k.jsonl` under the MN5 Slurm work directory (blocked on
     authenticated Hugging Face access to gated `cais/hle`).

### Preview commands (no Slurm submission)

```bash
suite=examples/benchmarks/nemochonk.yaml
trials=vec_inf/config/marenostrum5/trials/nemochonk

# 1. Nano baseline (TP2, MTP3) and control (TP2, no MTP)
uv run vec-inf-mn5 --json bench run NemoChonk-Nano-95B-A7B-Preview \
  --experimental --suite "$suite" --dry-run
uv run vec-inf-mn5 --json bench run NemoChonk-Nano-95B-A7B-Preview \
  --experimental --suite "$suite" --overrides "$trials/nemochonk-no-mtp.yaml" --dry-run

# 2. Flash baseline (2 nodes / TP8, MTP3) and control (TP8, no MTP)
uv run vec-inf-mn5 --json bench run NemoChonk-Flash-422B-A24B-Preview \
  --experimental --suite "$suite" --dry-run
uv run vec-inf-mn5 --json bench run NemoChonk-Flash-422B-A24B-Preview \
  --experimental --suite "$suite" --overrides "$trials/nemochonk-no-mtp.yaml" --dry-run
```

### Staged execution plan and budget ceilings

Run sequentially and inspect logs after each arm before spending larger
allocations:

1. **Gate 1 — Nano bring-up (TP2, MTP3):** 1 node, 2 GPUs, `01:30:00` cap
   (up to 3.0 GPU-hours). Confirm container launch, `mistral_common` Tekken v15
   tokenization, Humming MXFP4 + Triton sparse-MQA + FLA GDP kernel selection,
   loaded GiB/GPU, startup KV capacity, and zero preemptions.
   - If `fp8_ds_mla` fails on SM90, test `nemochonk-kv-bf16.yaml` before moving
     on.
2. **Gate 2 — Nano MTP control (TP2, no MTP):** 1 node, 2 GPUs, `01:30:00` cap
   (up to 3.0 GPU-hours) using `nemochonk-no-mtp.yaml` on the same suite.
   - Optional follow-ups: `nemochonk-nano-tp4.yaml` (4 GPUs, 1 node) and
     `nemochonk-ctx-262k.yaml` once KV margin is known.
3. **Gate 3 — Flash bring-up (2 nodes / TP8, MTP3):** 2 nodes, 8 GPUs,
   `02:00:00` cap (up to 16.0 GPU-hours). Confirm cross-node Ray + native IB
   NCCL Tree all-reduce, weight load time (~241 GiB), KV headroom, and all 5
   cases.
4. **Gate 4 — Flash MTP control (TP8, no MTP):** 2 nodes, 8 GPUs, `02:00:00` cap
   (up to 16.0 GPU-hours) using `nemochonk-no-mtp.yaml`.
   - Optional follow-up: `nemochonk-runai-streamer.yaml` to measure distributed
     GPFS load-time improvement over `--load-format mistral`, and real-prompt
     SPEED-Bench runs for realistic MTP3 acceptance rates.
5. **Before any catalog promotion:** verify normal-EOS chat at Mistral's
   recommended sampling (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`,
   `reasoning_effort` in `low`/`high`/`max`), `[THINK]...[/THINK]` reasoning
   parsing, native tool calls, and Pixtral image input.

### Current status

Prepared and locally verified on 2026-12-17; container built and Nano bring-up
completed on 2026-12-30 (see below). Flash (`422B`) remains unrun.

## Nano bring-up and `serving-standard-v1` benchmark (job 50814959, 2026-12-30)

Built and transferred `vllm_openai_nemochonk-cu132-ray.sif`
(`containers/vllm_openai_nemochonk-cu132-ray.def`,
`containers/vllm_openai_nemochonk-cu132-ray.build.json`,
SHA256 `921ecf1e96ed738e1303aee95e68e51755f38f7b30d46a9aeaada9069779124e`,
`vLLM 0.1.dev1+g16916ca8d`, `mistral_common 2.0.0rc1`, `meteorjson 3.13.0`,
`Ray 2.55.1`, 12 compiled `.so` extensions) to
`/gpfs/scratch/bsc70/singularity/vllm_openai_nemochonk-cu132-ray.sif`.

Ran `NemoChonk-Nano-95B-A7B-Preview` (`--experimental`, TP2, 2× H100 64 GB on
`as01r5b15`, `acc_debug`, `time: 02:00:00`, MTP3, `--max-model-len 131072`,
`--max-num-seqs 32`, auto-detected `fp8_ds_mla` KV cache) on the matched
four-regime `examples/benchmarks/serving-standard.yaml` suite
(`serving-standard-v1`, suite SHA256
`de2fd812475b3b801737f371a6bab0c7ef0afc6e075d04f656c1554ab578e933`, 2 repeats,
`temperature: 0.6`, 452 measured requests).

- **Slurm / runtime:** **COMPLETED (`0:0`)** in `00:22:53` (`0.763` GPU-hours),
  `452/452` requests completed, `0` preemptions.
- **Startup & memory:** `29.79 GiB/GPU` weights (`161.47 s` load),
  `24.74 GiB` available KV memory (`20.70 GiB` extensible KV, 5,314 blocks),
  **`3,364,814` GPU KV tokens (`25.67× @ 131K`)** — peak KV usage at
  `prefill-8k-1k-c32` was only `19.9%`.
- **Hopper kernel selection:** `32` `GDN_ATTN` layers, `8`
  `MISTRAL_SPARSE_MQA [kv_cache=fp8_ds_mla]` + `8` `DEEPSEEK_V32_INDEXER`
  layers, `30` `FLASH_ATTN` vision encoder layers, `88`
  `HummingMxfp8LinearKernel` modules, and `28` `HummingIndexedExperts`
  (`w=float4e2m1`) MoE layers.
- **Evidence:**
  [nemochonk-nano-tp2-mtp3.results.json](../benchmarks/nemochonk-nano/2026-12-30-serving-standard/nemochonk-nano-tp2-mtp3.results.json) ·
  [startup-excerpt.txt](../benchmarks/nemochonk-nano/2026-12-30-serving-standard/startup-excerpt.txt) ·
  [accounting.txt](../benchmarks/nemochonk-nano/2026-12-30-serving-standard/accounting.txt).

| Case | Output tok/s | Per-user decode (`1000/p50 TPOT`) | p50 / p99 TTFT ms | p50 / p99 TPOT ms | MTP3 acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| `chat-1k-1k-c1` | **202.2** | **222.3 tok/s/user** | 508.0 / 516.9 | **4.50** / 5.02 | 41.7% |
| `chat-1k-1k-c8` | **877.3** | **130.0 tok/s/user** | 1,229.6 / 2,560.1 | **7.69** / 9.12 | 40.5% |
| `chat-1k-1k-c32` | **1,689.9** | **75.4 tok/s/user** | 3,789.1 / 9,631.2 | **13.27** / 17.91 | 39.6% |
| `prefill-8k-1k-c1` | **187.2** | **212.6 tok/s/user** | 682.6 / 687.7 | **4.70** / 5.15 | 38.9% |
| `prefill-8k-1k-c8` | **746.5** | **127.8 tok/s/user** | 2,270.6 / 3,741.0 | **7.82** / 11.08 | 40.0% |
| `prefill-8k-1k-c32` | **1,399.1** | **73.5 tok/s/user** | 8,617.7 / 12,025.3 | **13.61** / 18.80 | 40.1% |
| `decode-1k-8k-c1` | **279.2** | **282.6 tok/s/user** | 511.2 / 514.1 | **3.54** / 3.60 | 62.7% |
| `decode-1k-8k-c8` | **1,331.1** | **187.7 tok/s/user** | 2,367.4 / 2,594.5 | **5.33** / 5.72 | 63.0% |
| `prefix-16k-c1` | **151.7** | **209.7 tok/s/user** | 1,074.8 / 1,177.9 | **4.77** / 5.08 | 37.3% |
| `prefix-16k-c8` | **534.6** | **108.7 tok/s/user** | 1,616.6 / 5,980.4 | **9.20** / 14.91 | 34.2% |
| `prefix-16k-c16` | **794.0** | **98.8 tok/s/user** | 3,500.8 / 7,664.0 | **10.13** / 17.28 | 36.0% |

### Takeaways, limitations, and decision

- **Fastest TPOT and highest per-GPU throughput on `serving-standard-v1`:** On
  just 2× H100 64 GB, `NemoChonk-Nano-95B-A7B-Preview` delivered **222.3
  tok/s/user** at C1 (`chat-1k-1k-c1`), **130.0 tok/s/user** at C8, and
  **1,689.9 tok/s** aggregate at C32 — outpacing 1-GPU `Inkling-2-Mini` and
  8-GPU `DeepSeek-V4.1-Flash-1214-Vision` on every `1K/1K`, `8K/1K`, and
  `prefix-16k` case, with `25.67× @ 131K` KV headroom.
- **Higher base TTFT:** Even at 1K input C1, p50 TTFT is **508 ms** (vs ~80–93
  ms on Inkling/DeepSeek), scaling to `1.23 s` at C8 and `3.79 s` at C32.
  Prefix caching engaged during `prefix-16k` (peaking at `41.0%` hit rate in
  server logs), though TTFT remained higher than DeepSeek/Inkling (`1.62 s` at
  C8 vs `131 ms` / `232 ms`).
- **Limitations & decision:** Keep `NemoChonk-Nano-95B-A7B-Preview` in
  `vec_inf/config/marenostrum5/experimental-models.yaml` until serving API
  validation (normal-EOS chat, `[THINK]...[/THINK]` reasoning, tool calling,
  Pixtral vision, and long-context retrieval) is run. `NemoChonk-Flash-422B`
  was intentionally skipped in this budget.
