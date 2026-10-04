# Vector Inference for MareNostrum 5

This repository launches containerized vLLM and SGLang inference servers as
Slurm jobs on BSC MareNostrum 5. It provides one local command,
`vec-inf-mn5`, for configuration, source deployment, model submission, readiness,
and SSH tunnels.

The local command talks to the MN5 login and transfer nodes. Inference itself
runs inside the configured Singularity image on compute nodes.

## Requirements

- Python 3.10 or newer and [uv](https://docs.astral.sh/uv/) locally
- `uv` available on `alogin4.bsc.es` (BSC VPN or on-site access required)
- SSH access to `alogin1.bsc.es`, `alogin4.bsc.es`, and `transfer1.bsc.es`
- access to the configured MN5 Slurm account and shared model/image paths
- `ssh` and `rsync` installed locally

## First use

```bash
git clone git@github.com:Cuena/vector-inference-mn5.git
cd vector-inference-mn5
uv sync --frozen
uv run vec-inf-mn5 setup --sync
```

`setup` asks for your BSC username, writes the ignored `mn5.local.yaml` with
mode `0600`, synchronizes this checkout to MN5, creates the locked remote
Python environment, and runs diagnostics. Use `vec-inf-mn5 config` to see all
resolved paths and defaults.

## Launch a model

```bash
uv run vec-inf-mn5 models
uv run vec-inf-mn5 launch Llama-3.2-3B-Instruct --tunnel
```

The second command submits a Slurm job, waits for the HTTP health endpoint, and
opens `http://127.0.0.1:5678/v1`. Exiting a launcher or foreground tunnel never
cancels the Slurm job.

Attach to an existing inference job and inspect locally managed tunnels:

```bash
uv run vec-inf-mn5 recent
uv run vec-inf-mn5 attach JOB_ID
uv run vec-inf-mn5 tunnels
uv run vec-inf-mn5 close-tunnel JOB_ID
```

Each job can have its own managed tunnel. Automatic ports start at `5678` and
advance to the next free port, so two models can remain available at `5678` and
`5679`. Attach is idempotent for an already healthy job. `close-tunnel JOB_ID`
closes one local connection; omitting the ID closes all managed tunnels. Neither
operation cancels a Slurm job.

Generic Slurm inspection, logs, and cancellation intentionally stay outside
this project. Use `slurm-launcher jobs`, `slurm-launcher job-show JOB_ID`,
`slurm-launcher job-log JOB_ID`, or normal MN5 commands such as `squeue`,
`sacct`, and `scancel` over SSH.

For the interactive model launcher:

```bash
uv run vec-inf-mn5 ui
```

Filter and select a model, inspect its effective MN5 resources, runtime paths,
environment, and engine arguments, then confirm **Launch + tunnel** or
**Launch only**. The normal keyboard flow is Enter to select and Enter to
confirm launch with a tunnel.

The **Sessions & tunnels** tab (`t`) gives connections their own workspace.
Select a session and press Enter or **Open tunnel** to wait for readiness and
connect. Enter on a healthy connection leaves it open. Use **Reconnect** for an
unresponsive tunnel, **Copy endpoint** for its local API URL (requires terminal
clipboard support), and **Disconnect** to close only that local connection.
**Refresh sessions** (`r`) checks current health and preserves the selection.
All active tracked sessions are shown, including every managed tunnel.

Return to **Models** with `m`, or press `/` to search. The status area keeps the
current operation and Slurm job ID visible across tabs. Quitting while it waits
stops only the local wait; submitted jobs and detached tunnels keep running.

The TUI uses the same automatic source synchronization as the CLI. It links to
the relevant `slurm-launcher job-show` and `job-log` commands instead of
duplicating cluster-wide job inspection or log management.

Before submission, `launch` compares the local and deployed source fingerprints
and automatically synchronizes when they differ. An explicit `vec-inf-mn5 sync`
remains available when you want to deploy without launching.

Code and model-catalog changes only use `transfer1`. `alogin4` is contacted
only when `pyproject.toml` or `uv.lock` changed, or the remote `.venv` is missing.

## Authentication

Set `VEC_INF_API_KEY` in the local environment before launch to protect the
inference server. It is forwarded to the submitted job but is not written to
`mn5.local.yaml` or local job state.

```bash
export VEC_INF_API_KEY='your-secret'
uv run vec-inf-mn5 launch MODEL --tunnel
curl -H "Authorization: Bearer $VEC_INF_API_KEY" http://127.0.0.1:5678/v1/models
```

See the [documentation](docs/index.md) for configuration, command semantics,
and troubleshooting.

For the upgraded DeepSeek, Qwen3.8, and Nemotron Super profiles, see the
[vLLM 0.30 migration notes](docs/configuration.md#vllm-0300-migration-2026-09-22)
for the required Singularity image, model settings, and MN5 validation steps.

## Development

```bash
uv sync --frozen --group dev
uv run pytest
uv run ruff check .
uv run mypy vec_inf/mn5
```

This MN5 adaptation retains the original project's MIT license.
