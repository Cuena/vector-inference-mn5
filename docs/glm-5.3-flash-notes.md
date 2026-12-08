# GLM-5.3-Flash on MN5

## Initial trial — 2026-10-27

User authorized trying GLM after the model shortlist. One bounded benchmark
allocation: two nodes, eight H100 64GB GPUs, 50-minute Slurm limit and a
45-minute runner limit. **Submitted job 48155574**; run ID
`20261027T211853Z-165205404f4d`, suite SHA256
`759bebd4e1e1681e73f2c772d81deed62d419ecdd3e272d0960f35cbf150157e`.
Remote artifacts:
`/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261027T211853Z-165205404f4d/`.

- Checkpoint: `/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/GLM-5.3-Flash`;
  `Glm5NextForConditionalGeneration`, native block FP8, 328,326,771,576 stored
  tensor bytes. This is approximately 306 GiB before runtime/cache overhead.
- Image: existing `vllm_openai_0.32.0-cu130-ray.sif`, no source overrides.
  Metadata inspection confirmed vLLM 0.32.0, Transformers 5.19.0,
  FlashInfer 0.7.0.post1, Torch 2.13.0+cu130 and Ray 2.55.1.
- Text-only TP8 + expert parallelism, selective expert/lazy safetensors loading, built-in MTP3,
  262144 configured context, BF16 KV, memory utilization 0.9, 4096 prefill tokens,
  16 sequences, full/piecewise CUDA graphs and stream interval 8.
- Keep the stable MN5 TP8 profile's optional symmetric-memory/FlashInfer
  all-reduce paths disabled initially. This is a conservative starting choice,
  not evidence that either option harms GLM performance.
- Humming cache/temp paths are job-specific and node-local, preserving the
  workaround for the shared-GPFS cache race seen in earlier v0.32 experiments.
- GLM always starts thinking. Its local chat template accepts `reasoning_effort`
  `low`/`high`/`max`; it does not implement the earlier models' thinking-off flag.
  The suite explicitly requests `low` and `clear_thinking=true`.
- Protocol: `benchmarks/glm-5.3-flash/2026-10-27/suite.yaml`, three repeats of
  C1/C4/C16 (1024 requested input, 512 output) plus C1 with 2048 output tokens;
  fixed seeds and separate warmup. Input counts after formatting must be reported.
- Synthetic fixed-budget throughput is not answer-quality validation; reasoning
  settings differ from the earlier DeepSeek/Nemotron thinking-off measurements.
  Random-token MTP acceptance is not representative of coding/chat traffic.
  A configured 262K limit alone does not demonstrate a full-context request fits.

Sources: [official checkpoint](https://huggingface.co/zai-org/GLM-5.3-Flash),
[vLLM recipe](https://recipes.vllm.ai/zai-org/GLM-5.3-Flash). The recipe specifies
BF16 KV on Hopper; its FP8-KV and Blackwell throughput examples do not apply
directly to MN5. Profile remains in `experimental-models.yaml` pending evidence.

## Result — job 48155574

**Passed:** Slurm `COMPLETED`, exit `0:0`, 22:20:39–22:41:54 CET on
2026-10-27 (21m15s). All **339 measured requests and 16 warmups** succeeded;
every request met its fixed output budget. The server/allocation shut down
automatically. No image rebuild or mounted source patches were needed.
All 13 original official vLLM JSON files (including warmup) matched the exported
request counts, throughput and p50 latency metrics.

Median of three repeats; **1036 actual input tokens** after chat formatting.
Output throughput includes prefill and is aggregate across concurrent requests.

| Case | Output tokens/request | Output tok/s (min–max) | p50 TTFT (ms) | p50 TPOT (ms) |
| --- | ---: | ---: | ---: | ---: |
| C1 | 512 | 162.53 (158.25–175.46) | 151.72 | 5.98 |
| C4 | 512 | 391.55 (369.39–394.77) | 176.19 | 9.69 |
| C16 | 512 | 865.49 (815.94–884.91) | 198.82 | 16.81 |
| Single longer generation | 2048 | 171.72 (158.66–189.79) | 154.87 | 5.75 |

MTP was active: median draft-token acceptance approximately 50–51% on the short
cases, with mean accepted sequence length about 2.5 tokens. This is not a
measured speedup over no-MTP; that would require an otherwise matched A/B run.

Observed startup selected `FLASHINFER_MLA_SPARSE_SM90` sparse attention,
`FLASH_ATTN` MLA prefill, `FLASHINFER_CUTLASS` FP8 MoE and `PYNCCL` collectives.
The EP filter loaded 36/288 experts per rank. Weight/model loading took about
102–104 seconds and 39.44 GiB/GPU; KV budget was 14.09 GiB/GPU. Startup estimated
1,134,735 KV tokens / 4.33 simultaneous 262144-token sequences. This estimate is
not a full-context request test. Engine profile/cache/warmup took 440.53 seconds.
Although the command requested `VLLM_COMPILE`, the effective engine config
reported compilation mode `NONE` and automatically enabled breakable CUDA
graphs. Logs confirmed CUDA graph use (about 0.89 GiB actual graph pool on a
reported rank). Do not describe this result as validated torch.compile execution.

Compared with the earlier 1017 short synthetic tests, the observed GLM rates are
22.2% higher at C1, 17.6% at C4 and 17.8% at C16 on the same eight-GPU allocation.
These are observations across different models/tokenizers, reasoning settings,
speculation methods and vLLM versions, not an isolated optimization result.
DeepSeek's 8192-output result is not directly comparable to this 2048-output case.
Against Nemotron Super, GLM was 14.8% faster at C1 but about 8–9% slower at C4/C16
while using twice the GPUs; task quality remains unevaluated for both trials.

Full exported metrics, resolved configuration and runtime provenance:
`benchmarks/glm-5.3-flash/2026-10-27/results.json`. Runtime confirmed checkpoint
revision `eb9eb208eb0d988989d07a6a12d0fdeb5f52574a`, vLLM 0.32.0,
Torch 2.13.0+cu130, Transformers 5.19.0, Ray 2.55.1 and H100 65247 MiB cards.

Decision: retain the experimental profile as a successful performance baseline.
Validate real answer/tool correctness and a full 262K request before promoting
it to the verified serving catalog. No additional allocations submitted.

## vLLM 0.33 release review — 2026-11-02

Research only; no image built, job submitted or serving profile changed.
The [release entry](https://github.com/vllm-project/vllm/releases/tag/v0.33.0rc3)
is titled v0.33.0 and is not marked prerelease by GitHub. Its rc3 tag and the
annotated v0.33.0 tag both resolve to `4ba787ec9959e566d3b587a796dff07673324da5`.

- The advertised GLM FP8-KV default / 9.8% result is **not an H100 result**.
  [PR #61228's merged code](https://github.com/vllm-project/vllm/pull/61228/files)
  gates the auto-to-FP8 change on CUDA capability family 100. Keep BF16 KV on
  MN5 SM90; do not change this profile to explicit FP8 from that headline.
- GLM mHC TileLang decode kernels highlighted in the release target Blackwell.
  Lookahead prefix-cache hashing for MTP is relevant to cached real workloads;
  it is not evidence of a speedup on the previous random-input suite.
- A version-only comparison should retain the same checkpoint, TP8, 262K
  context, BF16 KV, MTP3 and reasoning settings. Compare v0.32/v0.33 on the same
  real-prompt suite too; the earlier 162.53/391.55/865.49 synthetic rates alone
  do not establish useful task latency or quality.
