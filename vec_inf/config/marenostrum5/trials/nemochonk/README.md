# Mistral 5 (NemoChonk) MN5 trial overrides

These opt-in trial overrides target the experimental `NemoChonk-Nano-95B-A7B-Preview`
and `NemoChonk-Flash-422B-A24B-Preview` profiles in `experimental-models.yaml`.
All trials require the custom Singularity image built from
[vllm_openai_nemochonk-cu132-ray.def](../../../../../containers/vllm_openai_nemochonk-cu132-ray.def).
See [docs/nemochonk-notes.md](../../../../../docs/nemochonk-notes.md) for sizing math,
container build steps, and staged execution gates.

| Override | Target profile(s) | Purpose |
| --- | --- | --- |
| `nemochonk-no-mtp.yaml` | Nano, Flash | Control arm with `--speculative-config` removed to isolate 3-token MTP speedup and KV overhead. |
| `nemochonk-kv-bf16.yaml` | Nano, Flash | Force `--kv-cache-dtype bfloat16` instead of the fork's default `fp8_ds_mla` (fallback or accuracy/speed check on SM90). |
| `nemochonk-nano-tp4.yaml` | Nano | Scale Nano from 2 to 4 MN5 64 GB H100s (one full node, TP4) for higher concurrency and KV headroom. |
| `nemochonk-runai-streamer.yaml` | Flash (or Nano) | Replace `--load-format mistral` with Run:ai distributed model streamer (`runai_streamer`) to test multi-GPU GPFS load time. |
| `nemochonk-ctx-262k.yaml` | Nano, Flash | Raise `--max-model-len` from 131,072 to 262,144 after confirming startup KV capacity at 128K. |
