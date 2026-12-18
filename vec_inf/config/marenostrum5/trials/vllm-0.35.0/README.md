# vLLM 0.35 MN5 trial overrides

These archived benchmark overrides use the [vLLM 0.35.0 image build](../../../../../containers/vllm_openai_0.35.0-cu132-ray.build.json).
The verified Flash-1017 profile now selects this image. Job **49894947**
measured higher median throughput on all nine cases of the same suite
and 11.4% less startup-reported KV capacity. See the
[comparison and matching limits](../../../../../docs/deepseek-v4.1-notes.md#vllm-0350-serving-comparison-completed-job-49894947).
The separate [serving smoke test](../../../../../docs/deepseek-v4.1-notes.md#vllm-0340-and-0350-serving-validation-job-49918623)
passed on both images.

Use the base model name and `bench run --overrides FILE` to resolve these
recipes. The original runs inherited the Flash-1017 serving flags from the
0.34.0 catalog entry and selected the 0.35.0 image explicitly.

| Override | Base profile | Purpose |
| --- | --- | --- |
| `deepseek-1017-dspark1.yaml` | `DeepSeek-V4.1-Flash-1017` | COMPLETED 49916888. Width 2 used native indexing. Matched 32K and long-generation throughput fell 20.3% and 37.2%. Retain three drafts. |
| `deepseek-1017-tp4-pp2.yaml` | `DeepSeek-V4.1-Flash-1017` | FAILED 49917751. The stock 0.35.0 GPU runner rejects DeepSeek V4.1 DSpark with PP. The allocation ended before benchmarking. |
| `deepseek-1017-fp8kv.yaml` | `DeepSeek-V4.1-Flash-1017` | COMPLETED 49900709. Both the explicit override and the 0.35 Marlin control 49894947 used `fp8_ds_mla` and reported 4,108,875 KV tokens. The trial's median 32K throughput fell 16.2%. Retain the default KV setting. See the [result and limitations](../../../../../docs/deepseek-v4.1-notes.md#experiment-plan-and-explicit-fp8-kv-trial-job-49900709). |
| `deepseek-1017-megamoe.yaml` | `DeepSeek-V4.1-Flash-1017` | CANCELLED 49898613 after `deep_gemm_mega_moe` failed at startup during cross-node symmetric-memory rendezvous. The allocation produced no performance data. |
| `deepseek-1214-seqs16-control.yaml` | `DeepSeek-V4.1-Flash-1214` | COMPLETED 50287212. Control (`--max-num-seqs 16`) for the 262K concurrency sweep: 948.54 tok/s at C128, 4,108,875 KV tokens (15.67× @ 262K). |
| `deepseek-1214-seqs64.yaml` | `DeepSeek-V4.1-Flash-1214` | COMPLETED 50288221. `--max-num-seqs 64`: 1,905.20 tok/s at C64 (2.07×), 2,063.00 at C128 (2.17×), 3,715,388 KV tokens (14.17× @ 262K). |
| `deepseek-1214-seqs128.yaml` | `DeepSeek-V4.1-Flash-1214` | COMPLETED 50289167. `--max-num-seqs 128` (promoted default): 2,618.79 tok/s at C128 (2.76×), 421.8 ms TTFT, 3,669,156 KV tokens (14.00× @ 262K), 0 preemptions. |
| `deepseek-1214-seqs256.yaml` | `DeepSeek-V4.1-Flash-1214` | COMPLETED 50290138. `--max-num-seqs 256`: 2,700.34 tok/s at C256 (+4.1% vs 128), 3,408,731 KV tokens (13.00× @ 262K), but TPOT nearly doubled (38.3 → 69.6 ms) past the 512-token CUDA graph cap. |
| `inkling-2-mini-no-dspark.yaml` | `Inkling-2-Mini` | COMPLETED 50259588. Matched control removing `--speculative-config`. DSpark7 probabilistic baseline (50259016) beat this control 2.01x at `tasks-c1` and 1.63x at `tasks-c16`. |
| `inkling-2-mini-dspark7-greedy.yaml` | `Inkling-2-Mini` | COMPLETED 50260323. Matched `draft_sample_method: greedy` trial. Identical deterministic acceptance rates at `temperature=0`, 0.8–3.4% slower on 7/9 cases vs probabilistic. Retain `probabilistic`. |
| `inkling-2-mini-dspark5-prob.yaml` | `Inkling-2-Mini` | FAILED 50260882 at startup (`ValueError: Inkling2 DSpark requires num_speculative_tokens = 7 (the checkpoint's block size - 1)`). Retain width 7. |
| `inkling-2-mini-prefill4096.yaml` | `Inkling-2-Mini` | Prepared optional prefill-batch override (`--max-num-batched-tokens: 4096`); not run. |
| `inkling-2-mini-prefill16384.yaml` | `Inkling-2-Mini` | Prepared optional prefill-batch override (`--max-num-batched-tokens: 16384`); not run. |

The [MegaMoE trial notes](../../../../../docs/deepseek-v4.1-notes.md#moe-backend-trial-with-deepgemm-megamoe-on-035-job-49898613)
document the startup failure and why the untested FlashInfer MoE-EP variants
were ruled out for this image and topology.
