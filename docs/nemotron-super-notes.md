# Nemotron-3 Super 120B FP8 on MN5

## Benchmark runner validation — 2026-10-27

Job **48147065 passed** the new single-node container benchmark workflow.
Slurm recorded `COMPLETED`, exit `0:0`, **19:00:34–19:23:07 CET** (22m33s).
All **339 measured requests and 16 warmups** succeeded; every fixed output-token
budget was met. The server shut down and the allocation ended automatically.

The laptop-side wait was stopped while the job was queued; the HPC run continued
independently. Reconnecting through status/results, JSON export, human-readable
results and the wait-completion path all worked. No implementation fixes were
needed for this run. All 13 original official vLLM result files matched the
exported metrics. Ray/multinode and virtual-environment paths remain unvalidated
by this particular GPU test.

- Profile: `NVIDIA-Nemotron-3-Super-120B-A12B-FP8`, experimental catalog.
- Runtime: vLLM 0.31.0 CUDA 13.0 stock SIF, one node/four H100 64GB GPUs,
  TP4, FP8 weights/KV, configured context 262144. No source overrides.
- Shared compilation settings: `hybrid_multi_seq_v031.yaml` (4096 prefill
  tokens, 16 sequences, full/piecewise CUDA graphs, stream interval 8).
- Workload: 1024 requested input tokens, 512 fixed output tokens, concurrency
  1/4/16; a single-request case uses 2048 output tokens. Three repeats, one
  separate warmup, temperature 0, ignore EOS, prefix cache preserved.
- Reasoning: explicitly disabled with `chat_template_kwargs.enable_thinking=false`,
  supported by the checkpoint's local `chat_template.jinja`.
- Suite/override files: `benchmarks/nemotron-super/2026-10-27/`.
- Remote artifacts: `/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261027T174641Z-98c7eb4ceb4c/`.
- Limits: 30-minute runner budget, 40-minute Slurm allocation limit.

### Measurements

Median of three runs; **1040 actual input tokens** after chat formatting,
thinking off. Throughput includes prefill and is aggregate across concurrency.

| Case | Output tokens/request | Output tok/s | p50 TTFT (ms) | p50 TPOT (ms) |
| --- | ---: | ---: | ---: | ---: |
| C1 | 512 | 141.53 | 89.72 | 6.90 |
| C4 | 512 | 431.31 | 176.99 | 8.98 |
| C16 | 512 | 939.35 | 236.87 | 16.64 |
| Single longer generation | 2048 | 143.90 | 96.12 | 6.90 |

Saved results/config/provenance:
`benchmarks/nemotron-super/2026-10-27/results.json`. Each short case used
16/32/64 requests per run for C1/C4/C16; the longer case used one per run.

Runtime provenance confirmed vLLM **0.31.0**, Torch **2.13.0+cu130**,
Transformers **5.17.0**, four H100s with **65247 MiB** each and driver
**595.91.07**. Startup selected `FLASHINFER_CUTLASS` FP8 MoE, loaded
**32.86 GiB/GPU** in roughly **410 seconds**, then reported **22.69 GiB/GPU**
available for KV. Engine profiling/cache/warmup took another **124.55 seconds**;
cold startup was about eleven minutes. These initialization times are separate
from official measured request throughput.

The checkpoint metadata identifies `NemotronHForCausalLM`, revision
`9f80cb76c26738e29c4d4d7a30fe882f938a25a6`, with 128,334,890,312 bytes of
stored tensors. This architecture is listed in the
[v0.31 supported models](https://docs.vllm.ai/en/v0.31.0/models/supported_models/).

This experiment validates orchestration and synthetic workload performance.
It does not test 262K context capacity, semantic answer quality or tool
correctness. The configuration remains experimental pending those checks.
