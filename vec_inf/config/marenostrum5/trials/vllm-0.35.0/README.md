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

The [MegaMoE trial notes](../../../../../docs/deepseek-v4.1-notes.md#moe-backend-trial-with-deepgemm-megamoe-on-035-job-49898613)
document the startup failure and why the untested FlashInfer MoE-EP variants
were ruled out for this image and topology.
