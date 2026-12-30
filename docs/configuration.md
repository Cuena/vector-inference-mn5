# Configuration

## Local settings

Configuration has two layers:

1. `vec_inf/config/marenostrum5/site.yaml` contains tracked team defaults.
2. `mn5.local.yaml` contains ignored settings for this checkout and overrides them.

Run [onboarding](onboarding.md) to create the local file, then inspect resolved
settings with `uv run vec-inf-mn5 config`. Commands find the file from the checkout
root, including when run from a subdirectory. Pass `--config PATH` before the
subcommand to use another file. Deployment still requires a Git checkout.

Setup writes this minimal file with mode `0600`:

```yaml
remote_user: bscXXXXXX
account: bsc70
local_port: 5678
```

`remote_user` is required. Unknown keys are rejected. Edit the YAML directly for
advanced overrides; setup refuses to replace it unless `--force` is explicit.

| Setting | Default | Purpose |
| --- | --- | --- |
| `remote_user` | required | BSC login username |
| `account` | `bsc70` | Slurm account; use your authorized account |
| `remote_launch_host` | `alogin1.bsc.es` | Submission, readiness and tunnels |
| `remote_transfer_host` | `transfer1.bsc.es` | Source synchronization |
| `remote_internet_host` | `alogin4.bsc.es` | Remote Python environment installation |
| `remote_checkout` | derived below | Managed remote source directory |
| `remote_work_dir` | derived below | Slurm working directory |
| `local_port` | `5678` | First automatic local tunnel port |
| `default_model` | `null` | Optional model when launch omits a name |
| `job_start_timeout` | `900` | Queue wait in seconds; `0` means unlimited |
| `server_ready_timeout` | `2000` | Server startup wait in seconds; `0` means unlimited |
| `poll_interval` | `30` | Status polling interval in seconds |

Paths are derived from `remote_user` and `account` unless overridden:

```text
remote_checkout = /home/bsc/USER/repos/vector-inference-mn5
remote_work_dir = /gpfs/scratch/ACCOUNT/users/USER/vec-inf-work
remote_cli_venv = REMOTE_CHECKOUT/.venv
remote_config_dir = REMOTE_CHECKOUT/vec_inf/config/marenostrum5
```

Remote paths must be absolute. The account changes the work directory; it does
not relocate the team's shared weights or images. Those paths belong to the
model/environment configuration and must be readable by your BSC user.

## Serving catalog

`vec_inf/config/marenostrum5/models.yaml` contains verified serving profiles.
`experimental-models.yaml` is a separate opt-in trial catalog. `--experimental`
selects that catalog; it does not add its entries to the verified catalog.
`default_model` does not bypass this selection.

| Model | GPUs / nodes | Context tokens | Runtime | Evidence and limits |
| --- | --- | ---: | --- | --- |
| DeepSeek-V4.1-Flash | 8 / 2 | 262144 | vLLM 0.31.0, TP8/EP, DSpark3 | [Model notes](deepseek-v4.1-notes.md); checkpoint distinct from 1017; source patch mounts required |
| DeepSeek-V4.1-Flash-1017 | 8 / 2 | 262144 | vLLM 0.35.0, TP8/EP, Marlin, DSpark3, native IB/Tree, extensible KV | [Jobs 49894947 and 49896058](deepseek-v4.1-notes.md#measurements-and-their-scope) validated performance, capacity and prefix-cached serving. [Job 49918623](deepseek-v4.1-notes.md#vllm-0340-and-0350-serving-validation-job-49918623) passed targeted tool, reasoning and synthetic retrieval smoke tests. |
| DeepSeek-V4.1-Flash-1214 | 8 / 2 | 262144 | vLLM 0.35.0, TP8/EP, Marlin, DSpark3, native IB/Tree, extensible KV, 128 seqs | [Job 50138880](deepseek-v4.1-notes.md#flash-1214-serving-validation-job-50138880) passed tool, reasoning and 261,481-token retrieval checks. [Concurrency sweep 50287212/50288221/50289167/50290138](deepseek-v4.1-notes.md#flash-1214-max-num-seqs-scaling-at-262k-context-2026-12-18) verified `--max-num-seqs 128` (2.76× C128 throughput, 14.00× 262K KV capacity, 0 preemptions). |
| DeepSeek-V4.1-Flash-1214-Vision | 8 / 2 | 262144 | vLLM 0.35.0, TP8/EP, VLM, Marlin, DSpark3, native IB/Tree, extensible KV, 128 seqs | [Job 50421382](deepseek-v4.1-notes.md#flash-1214-vision-serving-validation-job-50421382-2026-12-23) passed 12/12 vision + text/262K checks (3,557,777 KV tokens, 13.57× @ 262K). [Matched benchmark 50709170 vs 50708484](deepseek-v4.1-notes.md#standard-serving-regime-benchmark-vision-vs-text-ab-jobs-50708484-50709170-2026-12-28) confirmed zero text throughput penalty; [job 50812864](deepseek-v4.1-notes.md#real-coding-tasks-with-thinking-on-job-50812864-2026-12-29) measured 190.7 / 134.9 / 105.3 tok/s/user at C1/C4/C8 on real coding prompts with thinking on. Image modality only (no video). |
| Llama-3.2-3B-Instruct | 1 / 1 | 16384 | vLLM 0.33.0, TP1 | [Job 48872378](llama-3.2-3b-notes.md); chat only, tool roundtrip failed |
| Kimi-K2.6 | 16 / 4 | 120000 | vLLM 0.33.0, TP16/EP, Marlin, EAGLE3 | [Jobs 48872792/48873277](kimi-k2.6-notes.md); text only; draft weights required |
| gpt-oss-120b-0109 | 4 / 1 | 65536 | vLLM 0.33.0, TP4, FP8 KV | [Job 48870020](gpt-oss-120b-notes.md); benchmarks used low reasoning effort |
| GLM-5.3 | 16 / 4 | 65536 | vLLM 0.34.0, TP16/EP, FP8, MTP5, CG96, native IB | [Job 49517925](glm-5.3-notes.md); 64K capacity pass only (`answer_matches: false` on filler); benchmarks used low reasoning effort |
| Inkling-2-Mini | 1 / 1 | 131072 | vLLM 0.36.0, TP1, BF16 KV, DSpark7 probabilistic, prefix cache on | [Matched A/B 50813654 vs 50707794](inkling-2-mini-notes.md#vllm-0360-with-prefix-caching-on-jobs-50813654-50814608-2026-12-2930) measured +44.7% / +69.5% throughput and up to 7.6× lower TTFT on 16K prefix workloads (`#70473`). [Serving validation 50814608](inkling-2-mini-notes.md#serving-validation-job-50814608) passed all 10/10 functional checks (temp=1.0 EOS, multi-turn reasoning, streamed/parallel tools, vision, 5× identical + 4× divergent concurrent prefix-cache queries with 57.7% server-logged hit rate, and exact 32K/128.5K retrieval at `max_tokens=512`). Always emits reasoning tokens even at low/none effort. |

These profiles use Singularity on H100 compute allocations with a two-hour
`acc_debug` wall time. Context settings and synthetic throughput are not general
quality or long-context retrieval guarantees. Review the evidence before changing
a verified profile; use [benchmark overrides](benchmarking.md) for trials.
For Flash-1017, the [vLLM 0.35.0 comparison](deepseek-v4.1-notes.md#vllm-0350-serving-comparison-completed-job-49894947)
measured higher throughput and 11.4% less startup-reported KV capacity.

Additional vision-enabled profiles for older/other multimodal checkpoints remain
in `experimental-models.yaml` (use `--experimental`):
`DeepSeek-V4.1-Flash-Vision`, `DeepSeek-V4.1-Flash-1017-Vision` and
`Kimi-K2.6-Vision`. Each mirrors its verified text profile except
`model_type: VLM` and the removed `--language-model-only` flag, and is **not
GPU-validated** on MN5 yet. See [DeepSeek V4.1 notes](deepseek-v4.1-notes.md)
and [Kimi-K2.6 notes](kimi-k2.6-notes.md) for flags and limitations.

Inspect the effective resources, paths, environment and engine arguments:

```bash
uv run vec-inf-mn5 models
uv run vec-inf-mn5 models Llama-3.2-3B-Instruct
uv run vec-inf-mn5 models --experimental
```

`environment.yaml` defines shared runtime paths and cluster policies: four GPUs
per node, up to 16 nodes, 20 CPUs per GPU (at most 80 per task), and no Slurm memory
directive. Each profile can choose its own image. The source patches used by the
verified v0.31 profile are part of its validated runtime and must stay deployed.
Images are provisioned separately; `sync` installs the lightweight launcher,
not vLLM, model weights or Singularity images.

SGLang container trials must set an explicit `image_path`; there is no verified
site SGLang image. SGLang virtual environments use the profile's `venv` path.

In `vllm_args` and `sglang_args`, a YAML Boolean `true` emits a bare flag and
`false` omits it, leaving the engine default in effect. To pass a negative
flag, set the engine's explicit `--no-*` option to `true`. Numeric and string
values are passed as flag arguments.

Profile `env` values can contain commas or spaces. Batch-shell variables such
as `$SLURM_JOB_ID` expand at job startup. Both the serving container and Ray
worker containers receive the resulting profile values.

## Deployment and state

Synchronization deploys runtime source, patches, compilation configs, container
recipes, scripts, package metadata, the lockfile and README. Research notes,
benchmark archives, Git metadata and the local configuration stay local.
`launch`, benchmark submission and the TUI synchronize when the deployment
fingerprint changes. A benchmark dry run also performs this synchronization.

Source uploads and environment checks use the transfer host. The internet host
is contacted only when `pyproject.toml` or `uv.lock` changed, or the remote
`.venv/bin/python` is missing. The launcher environment uses
`uv sync --frozen --no-dev`; inference dependencies come from the selected image.

Serving job records live in `~/.local/state/vec-inf-mn5/jobs/`; benchmark records
live under `~/.local/state/vec-inf-mn5/benchmarks/jobs/`. Local state records job
IDs and managed tunnels; it does not control the lifetime of Slurm jobs.
`XDG_STATE_HOME` changes the parent of the `vec-inf-mn5` state directory.

## Environment variables

- `VEC_INF_API_KEY` enables vLLM bearer-token authentication for single-node
  and multi-node serving and benchmarks. Export it before submission and
  configure request clients to send the same key. The launcher passes it
  through the job environment and keeps it out of generated scripts, serving
  metadata, and local job state.
- `XDG_STATE_HOME` optionally relocates local state as described above.

The orchestration layer sets `VEC_INF_CONFIG_DIR` and `VEC_INF_PROJECT_ROOT`
for the remote launcher. Users configure MN5 through YAML.
`VEC_INF_BASE_URL` and `VEC_INF_MODEL` are request-example settings only; see the
[examples guide](onboarding.md#send-a-request).

Image build provenance and previous trials are preserved in the
[experiment history](experiment-history.md) and per-model notes.
