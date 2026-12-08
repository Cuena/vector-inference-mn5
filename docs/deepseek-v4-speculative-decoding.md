# DeepSeek V4 Flash speculative decoding on MN5

This note records the original MN5 investigation performed on 2026-08-03 and
the version-specific 0.27.1 workaround below. These profiles belong to the
experimental catalog and require `--experimental`. The recorded
`DeepSeek-V4-Flash-0731` profile selects stock vLLM 0.31.0 with seven-token
DSpark and no patch/DeepGEMM overlay. See the
[0.31 migration decisions](experiment-history.md#vllm-0310-migration-2026-10-07).
The older `DeepSeek-V4-Flash` profile remains on 0.26.0 with built-in MTP;
this upgrade does not enable an external DFlash checkpoint.

## Recorded 0.26.0 configuration

The older `DeepSeek-V4-Flash` profile uses vLLM 0.26.0 with one native MTP token:

```json
{"method":"mtp","num_speculative_tokens":1}
```

MTP does not require a separate draft checkpoint or bind mount. It remains
the fallback for this older profile; the local configuration is not evidence
of a successful GPU launch.

## DFlash checkpoints found

Two public DFlash checkpoints were found for the target model:

- [RedHatAI/DeepSeek-V4-Flash-speculator.dflash](https://huggingface.co/RedHatAI/DeepSeek-V4-Flash-speculator.dflash)
- [inference-optimization/dflash-DeepSeek-V4-Flash-all-swa-muon-speculators-50k](https://huggingface.co/inference-optimization/dflash-DeepSeek-V4-Flash-all-swa-muon-speculators-50k)

Both have the same relevant architecture: five auxiliary hidden-state inputs,
`hidden_size=4096`, and four mHC streams (`hc_mult=4`). Consequently, both need
the same DeepSeek-specific multi-stream integration and neither is a workaround
for stock vLLM 0.26.0. The Red Hat checkpoint also has the better published
validation metrics of the two.

## Failed MN5 attempts

The following jobs used the Red Hat checkpoint with image
`/gpfs/projects/bsc70/hpai/storage/data/heka/singularity/vllm/vllm_0260_cu13.sif`:

| Job | Draft TP | Result |
| --- | --- | --- |
| `44133609` | inherited/default | Failed while loading the DFlash projection |
| `44134254` | explicitly `1` | Failed with the identical projection mismatch |

The target checkpoint loaded successfully (approximately 148.66 GiB). Loading
the approximately 3.36 GiB drafter then failed with:

```text
AssertionError: Tried to load weights of size torch.Size([4096, 81920])
to a parameter of size torch.Size([4096, 20480])
```

The second job's rendered Slurm script was inspected and did contain
`"draft_tensor_parallel_size":1`, ruling out stale configuration and draft
tensor parallelism as the cause.

## Root cause

The dimensions account for the failure exactly:

```text
checkpoint input width = 5 aux layers * 4 mHC streams * 4096 = 81920
stock vLLM input width = 5 aux layers * 1 reduced stream * 4096 = 20480
```

Inspection of the installed 0.26.0 source found two incompatible behaviors:

1. The generic Qwen3 DFlash implementation constructs the projection from the
   draft hidden size and number of auxiliary features. It has no `hc_mult`
   handling for this checkpoint.
2. The NVIDIA DeepSeek V4 auxiliary-state path explicitly reduces the four mHC
   streams with `mean(dim=1)` before returning them. The DFlash checkpoint was
   trained on all four streams concatenated, not their mean.

Merely setting `target_hidden_size=16384` would make the projection allocation
match the weight file, but runtime inputs would still be only 20,480 wide
because the target's streams are averaged. Both sides must be changed together.

The checkpoint's model card explicitly requires a vLLM build with DeepSeek V4
multi-stream hidden-state extraction and sliding-window DFlash support. Generic
DFlash support in a vLLM version is therefore not sufficient.

## DFlash configuration that was attempted

This is retained for use with a future compatible image:

```json
{
  "model": "/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/DeepSeek-V4-Flash-speculator.dflash",
  "num_speculative_tokens": 7,
  "method": "dflash",
  "draft_tensor_parallel_size": 1,
  "attention_backend": "FLASH_ATTN",
  "kv_cache_dtype": "auto"
}
```

The target can retain `--kv-cache-dtype fp8`. The draft used an unquantized KV
cache because DFlash's attention path is not compatible with the target's FP8
KV-cache setting in the tested build.

## Requirements for revisiting DFlash

A usable image or overlay must do all of the following:

1. Preserve and expose the four DeepSeek V4 mHC streams at auxiliary layers
   `[3, 13, 23, 32, 42]` instead of averaging them.
2. Concatenate the five four-stream features to an 81,920-wide DFlash input.
3. Construct the draft projection with a target feature width of 16,384.
4. Support this checkpoint's five sliding-window draft layers with a window of
   2,048 and up to seven speculative tokens.
5. Keep the DFlash draft KV cache unquantized unless the chosen attention
   backend explicitly supports its attention mode with quantized KV.

No compatible SIF was found in the MN5 image inventory during this
investigation. Before another full launch, verify the candidate image's source
or run a lightweight draft-load check; otherwise each attempt spends several
minutes loading the target before reaching the same assertion.

## DeepSeek-V4-Flash-0731 on vLLM 0.27.1

The `DeepSeek-V4-Flash-0731-v0271` profile uses the checkpoint's built-in DSpark
draft model:

```json
{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}
```

On 2026-08-12, the stock vLLM 0.27.1 CUDA 13.0 image loaded the target and
DSpark weights on 4xH100 but failed during warmup:

```text
deep_gemm_fp8_o_proj
fp8_einsum
CUDA_ERROR_ILLEGAL_ADDRESS
```

The working vLLM 0.26.0 image bundled DeepGEMM 2.5.0 with PyTorch 2.11.0. The
new image bundles DeepGEMM 2.6.1 with PyTorch 2.13.0. Reverting vLLM's
CompressedTensors scale-selection change and opting out of breakable CUDA
graphs both reproduced the failure, so neither model-weight conversion nor a
CUDA-graph mode flag fixes it.

The validated compatibility configuration keeps vLLM 0.27.1 and prepends an
external DeepGEMM 2.5.0 build to `PYTHONPATH`. The wheel was built from
DeepGEMM revision `891d57b` against the new image's exact PyTorch 2.13/CUDA 13
ABI. Copying the old image's compiled extension is not valid because PyTorch
minor versions have incompatible C++ symbols.

The pinned 0.27.1 profiles expect the rebuilt package at:

```text
$HOME/.vec-inf-overlays/deep-gemm-2.5.0-torch2.13
```

With that pin, job `44516170` started with DSpark, custom all-reduce, and
breakable CUDA graphs enabled. Two health checks and 17 chat completions
returned HTTP 200, speculative-acceptance metrics were emitted, and no illegal
memory access followed. This workaround belongs to the 0.27.1 image only.
Do not inject that ABI-specific package into 0.30, which bundles its own
DeepGEMM 2.8.0; keep the overlay only on profiles still pinned to 0.27.1.

## References

- [Red Hat DeepSeek V4 Flash DFlash model card](https://huggingface.co/RedHatAI/DeepSeek-V4-Flash-speculator.dflash)
- [Alternative 50k DFlash checkpoint](https://huggingface.co/inference-optimization/dflash-DeepSeek-V4-Flash-all-swa-muon-speculators-50k)
- [vLLM MTP documentation](https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/)
- [vLLM DeepSeek V4 recipe](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4-Pro.yaml)
