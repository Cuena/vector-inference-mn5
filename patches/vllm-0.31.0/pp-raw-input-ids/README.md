# vLLM 0.31.0: retain raw token IDs on later pipeline stages

This is a local workaround, not an upstream backport. It is selected only by
the DeepSeek-V4.1-Flash profile, through two read-only Singularity file binds.

Job 47350937 loaded weights, then failed during Model Runner V2 memory
profiling on PP rank 1 with:

```text
ValueError: DeepSeek V4 vision MoE routing requires input_ids.
```

The V4.1 wrapper declares `requires_raw_input_tokens = True`, but the V2
runner and the separate CUDA-graph capture helper unconditionally replace
`model_inputs["input_ids"]` with `None` on non-first PP ranks. Both overrides
honor that existing model contract on those ranks during profiling, eager
execution, and graph capture. They retain the locally prepared token IDs;
they do not invent
dummy IDs, remove vision routing, or change the checkpoint. Intermediate
hidden states continue to arrive from the preceding stage, and input
embeddings remain absent on later stages.

The source was copied from the deployed image:

- Image: `vllm_openai_0.31.0-cu130-ray.sif`
- Image SHA256: `6b5f0cf566898a0284896d0412fdcab031c376708cce118fa00944881621e397`
- Original runner SHA256: `725c47114e148ade3a26b4cc9c5f7295588fdd387afc3cb5fdb2d16513a1bb5c`
- Original graph helper SHA256: `8e6ac6f655dd013dd2a3d3561bc88fe05ceeea2b060e5cb6bc85decb0bb2f813`
- Targets: `model_runner.py` and `cudagraph_utils.py` under
  `/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/`

Sync this entire patch directory alongside the YAML to
`$HOME/repos/vector-inference-mn5/patches/vllm-0.31.0/pp-raw-input-ids` on MN5.
The patch adds the same guard to both input paths and requires no image
rebuild. Use `runner.patch` to review the exact difference. Do not reuse the
full source files with another vLLM version or image whose originals differ.

The old v0.26 `de6ec294` patch fixed DSA request/token padding in breakable
piecewise graphs. Its fix is already present in this v0.31 image. It did not
preserve raw token IDs on later PP stages. The old v0.27.1 DeepGEMM 2.5
overlay addressed an illegal memory access in `fp8_einsum`, a separate
compiled-kernel failure. Neither older override should be applied here.

CPU regression checks execute the input-selection statements extracted from
both files for first/later stages and ordinary/raw-token models. They cover
the reported failure mechanism, but do not establish complete GPU startup,
CUDA graph correctness, or decode correctness. A follow-up allocation must
pass profiling, graph capture, chat/streaming, and repeated-token decode
checks before benchmarking performance. Keep speculation off for that check.
