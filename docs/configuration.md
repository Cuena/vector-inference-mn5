# Configuration

Configuration has two explicit layers:

1. `vec_inf/config/marenostrum5/site.yaml` contains tracked team defaults.
2. `mn5.local.yaml` contains ignored, user-owned settings for this checkout.

There is no legacy `.launch.env` compatibility layer. Run setup to create the
local file:

```bash
uv run vec-inf-mn5 setup --no-doctor
uv run vec-inf-mn5 config
```

The generated file contains:

```yaml
remote_user: bscXXXXXX
account: bsc70
local_port: 5678
```

`remote_user` is required. The local file is created with mode `0600` and may
override any of these typed settings:

| Setting | Default | Purpose |
| --- | --- | --- |
| `account` | `bsc70` | Slurm account |
| `remote_launch_host` | `alogin1.bsc.es` | submission, readiness, tunnels |
| `remote_transfer_host` | `transfer1.bsc.es` | repository synchronization |
| `remote_internet_host` | `alogin4.bsc.es` | locked environment synchronization |
| `local_port` | `5678` | default local tunnel port |
| `default_model` | `Llama-3.2-3B-Instruct` | model used when launch omits a name |
| `job_start_timeout` | `900` | queue wait in seconds; `0` means unlimited |
| `server_ready_timeout` | `2000` | server startup wait; `0` means unlimited |
| `poll_interval` | `30` | status polling interval in seconds |

The following paths are derived unless explicitly overridden:

```text
remote_checkout = /home/bsc/USER/repos/vector-inference-mn5
remote_work_dir = /gpfs/scratch/ACCOUNT/users/USER/vec-inf-work
remote_cli_venv = REMOTE_CHECKOUT/.venv
remote_config_dir = REMOTE_CHECKOUT/vec_inf/config/marenostrum5
```

Set `remote_checkout` or `remote_work_dir` in `mn5.local.yaml` only when the
derived paths are unsuitable. Remote paths must be absolute and unknown keys
are rejected.

## Environment variables

The orchestration workflow intentionally has a small environment surface:

- `VEC_INF_API_KEY` optionally protects the inference endpoint. It is forwarded
  at submission time and is not persisted by this tool.
- `XDG_STATE_HOME` optionally relocates local job/tunnel state. The default is
  `~/.local/state/vec-inf-mn5`.

The internal remote launcher receives `VEC_INF_CONFIG_DIR` and
`VEC_INF_PROJECT_ROOT` from the orchestration layer. Users should not set these
for the MN5 workflow.

Model and cluster runtime definitions live in
`vec_inf/config/marenostrum5/models.yaml` and `environment.yaml`. They are team
configuration, not per-user configuration.

## vLLM 0.30.0 migration (2026-09-22)

The catalog now selects stock vLLM 0.30.0 for `DeepSeek-V4-Flash-0731`,
`DeepSeek-V4.1-Flash`, `NVIDIA-Nemotron-3-Super-120B-A12B-FP8`,
`Qwen3.8-27B`, and `Qwen3.8-27B-Latency`. Existing context lengths,
parallelism, batching limits, and speculative-decoding choices are preserved.
Other model-specific image pins and the shared 0.18.0 default are unchanged;
this is not a blanket upgrade of older validated deployments.

### Image prerequisite

Build locally with Apptainer using the
[MN5 recipe](../containers/vllm_openai_0.30.0-cu130.def), adapted from the
`mn5-vllm-singularity` skill's `vllm_openai` family, source token
`0.29.0-cu130`, updated to `0.30.0-cu130`. From the project root:

```bash
mkdir -p build/apptainer-tmp build/apptainer-cache
APPTAINER_TMPDIR="$PWD/build/apptainer-tmp" \
APPTAINER_CACHEDIR="$PWD/build/apptainer-cache" \
apptainer build --arch amd64 --mksquashfs-args '-processors 4 -mem 1G' \
  build/vllm_openai_0.30.0-cu130.sif \
  containers/vllm_openai_0.30.0-cu130.def
```

The temporary directory must have space for the uncompressed image; avoid a
small RAM-backed `/tmp`. The recipe preserves the upstream package stack and
disables CUDA compatibility mode and compatibility-library preloads for the
MN5 R595 driver, using native `--nv` injection. Its source tag is not pinned
to a digest. Local builds and caches live in the ignored `build/` directory.

After validation, transfer the SIF to the configured MN5 destination
`/gpfs/scratch/bsc70/singularity/vllm_openai_0.30.0-cu130.sif` using your explicit
transfer host/account. Building locally does not install it on MN5. The
recipe includes a GPU-node version and driver verification command.

The default release image is CUDA 13.0, matching the previous 0.29 profiles.
The separate `v0.30.0-cu129` tag is CUDA 12.9; do not substitute it under the
`cu130` filename. Changing the catalog does not download an image or validate
the cluster's driver compatibility.

### Model decisions

- **DeepSeek V4 Flash-0731:** retain `deepseek_v4` tokenizer/reasoning/tool
  parsers, FP8 KV, block size 256, and seven-token greedy DSpark. With
  FlashMLA, 0.30 also resolves KV dtype `auto` to `fp8_ds_mla`; the existing
  explicit `fp8` remains valid. No old Python bind patches or DeepGEMM
  `PYTHONPATH` overlay are carried forward. The release bundles DeepGEMM 2.8.0.
- **DeepSeek V4.1 Flash:** replace the launch-day `deepseekv41-flash-0909`
  image with the official release. Keep `deepseek_v41` parsers, Rust frontend,
  text-only loading, TP16 across four MN5 nodes, and 262144 context. Explicit
  `--engram-config '{"cpu_offload":true}'` keeps Engram tables in host RAM,
  matching the upstream Hopper recipe and the 0.30 default. Leave KV/backend
  selection automatic: the new all-MXFP8 KV record is **SM100-only**; H100
  uses the V4 packed FP8/BF16 record. Do not budget H100 memory using the
  model card's FP4 cache figures.
- **V4.1 speculation:** DSpark remains off as the MN5 control baseline, not
  because Hopper is unsupported. The original warmup issue #56443 is closed
  after validation with [#56448](https://github.com/vllm-project/vllm/pull/56448),
  but that fix merged to `main` and is **absent from the v0.30.0 tag**.
  The [tagged dummy-run path](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/worker/gpu/model_runner.py)
  still lacks the draft-query batch cap. Do not infer release inclusion from
  the issue's closed status. V4.1's trained block is **five** draft tokens;
  do not copy V4-0731's seven-token configuration. Enabling it is a separate
  TP16/H100 validation and performance comparison.
- **Qwen3.8:** retain `mamba-cache-mode: align`, block size 8, the existing
  CUDA graph settings, and the throughput/no-MTP versus latency/one-token-MTP
  split. The deprecated Mamba mode is `all`, not `align`. The release's
  Qwen3.8-Flash-Next/QSA optimizations are not a reason to copy that model's
  sparse-attention or Engram options into the dense 27B profiles.
- **Nemotron Super:** retain `TRITON_ATTN`, FP8 KV, and the existing
  compilation/batching settings. No decode context parallelism is configured,
  so the new DCP backend restrictions do not require a backend switch.

### Scheduling and interactive streaming

Qwen3.8 (both profiles) and Nemotron Super now use
`compilation_configs/hybrid_multi_seq_v030.yaml`. It omits the previous
`async-scheduling: false` override, allowing vLLM 0.30 to enable async
scheduling when supported and fall back when incompatible. This targets CPU
scheduling gaps between GPU steps. Older profiles keep their existing config
files and scheduling settings.

`Qwen3.8-27B-Latency` additionally sets `--stream-interval: 1`, overriding the
shared eight-token buffer for smoother streaming. This reduces output
buffering at the cost of more host/network work; it does not make the model
compute tokens faster. The throughput profile and Nemotron retain interval 8.

Batching remains at 4096 tokens and 16 sequences for these three profiles.
An 8192-token prefill budget and adaptive DSpark verification remain benchmark
candidates, not enabled defaults. Compare time to first token, inter-token
latency, output throughput, and tool-call correctness on MN5 before claiming
a measured improvement from the scheduling changes.

Behavior is defined by the tagged
[scheduler configuration](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/scheduler.py)
and [async compatibility checks](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/vllm.py).

### Breaking-change boundaries

The upgraded profiles do not use the removed scale-out, prefix-retention, or
multimodal-hasher environment variables, GPTQ activation ordering, custom YaRN
overrides, or Mamba cache mode `all`. Plain Chat Completions serving does not
need `--enable-scale-out`; add it only for the separate scale-out endpoints.

The older `DeepSeek-V4-Flash-DSpark` profile still targets **0.27.1** and uses
`use_fp4_indexer_cache`. That alias is removed in 0.30: if upgrading that
profile later, use `--attention-config '{"indexer_kv_dtype":"mxfp4"}'` and
remove its ABI-specific DeepGEMM overlay together with the image change.
Do not apply that migration to its old image in isolation. The explicit
`-v0271` and `-v0260-patched` profiles and their patch files remain available
for their pinned engines only.

Local verification passed 160 configuration and launcher tests and generated
shell-valid launch scripts for all 24 catalog profiles. The five upgraded
scripts select the stock 0.30 image without old source or DeepGEMM overlays;
V4.1's Engram JSON survives shell quoting and its TP16, Rust frontend, and
non-speculative settings are preserved. These checks do not
prove GPU startup, KV capacity, TP16 communication, or tool-call correctness.
On MN5, check the reported engine version and KV capacity, health, ordinary
chat, streaming tools, and long-context requests before relying on the upgrade.
The 192K/256K limits have not been re-measured with 0.30.

Sources:

- [vLLM 0.30.0 release and breaking changes](https://github.com/vllm-project/vllm/releases/tag/v0.30.0)
- [Tagged V4.1 KV layout and automatic dtype resolution](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/models/deepseek_v41/attention.py)
- [Tagged Engram configuration](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/engram.py)
- [Official V4.1 recipe](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)
  (its September 20 nightly-only installation note predates the release).
- [V4.1 Hopper DSpark warmup investigation](https://github.com/vllm-project/vllm/issues/56443)
