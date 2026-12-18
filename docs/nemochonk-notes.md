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

Prepared and locally verified on 2026-12-17:

- All 20 local Slurm script previews (Nano and Flash baselines plus all trial
  overrides across both `nemochonk.yaml` and `nemochonk-speed-bench.yaml`)
  resolved expected node/GPU/CPU/TP/arg settings and passed `bash -n`.
- Benchmark test suite passed **56 tests** (including new `Mistral-5` reasoning
  validation and consolidated metadata provenance tests).
- **Pending before launch:** (1) working MN5 SSH/transfer connectivity, (2)
  building and transferring `vllm_openai_nemochonk-cu132-ray.sif` to
  `/gpfs/scratch/bsc70/singularity/`, and (3) verifying the two downloaded
  checkpoint directories on MN5. No jobs have been submitted and no performance
  data has been collected.
