# Vector Inference for MareNostrum 5

Launch and manage containerized inference servers on BSC MareNostrum 5 with
`vec-inf-mn5`. The local CLI and terminal interface handle configuration, source
deployment, Slurm submission, readiness and SSH tunnels. Inference and benchmarks
run in Slurm compute allocations.

## First use

You need Python 3.10+, [uv](https://docs.astral.sh/uv/), `git`, `ssh` and `rsync`
locally. On MN5 you need non-interactive BSC SSH access, an authorized Slurm
account, and access to the shared images and weights. Remote environment
installation requires `uv` on `alogin4.bsc.es` and BSC VPN or on-site access.

```bash
git clone https://github.com/Cuena/vector-inference-mn5.git
cd vector-inference-mn5
uv sync --frozen
uv run vec-inf-mn5 setup --sync
uv run vec-inf-mn5 models
uv run vec-inf-mn5 launch Llama-3.2-3B-Instruct --tunnel
```

Setup prompts for your BSC username, writes the ignored `mn5.local.yaml` with
mode `0600`, deploys source, creates the locked remote launcher environment, and
runs diagnostics. The default account is `bsc70`; pass `--account YOUR_ACCOUNT`
to setup if needed. Images and model weights must already be provisioned.
See [onboarding](docs/onboarding.md) for SSH prerequisites, offline setup, request
examples and recovery after an interrupted setup.

Launch prints the local API URL, normally `http://127.0.0.1:5678/v1`. It chooses
the next free port when needed. Closing a tunnel or exiting the launcher leaves
the Slurm job running; cancel the allocation explicitly when finished.

```bash
uv run vec-inf-mn5 recent
uv run vec-inf-mn5 attach JOB_ID
uv run vec-inf-mn5 tunnels
uv run vec-inf-mn5 close-tunnel JOB_ID
ssh YOUR_BSC_USER@alogin1.bsc.es scancel JOB_ID
```

For the interactive model launcher and session manager:

```bash
uv run vec-inf-mn5 ui
```

Launch synchronizes runtime source changes automatically. Source uploads use
`transfer1`; `alogin4` is contacted only when launcher dependencies changed or
the remote `.venv` is missing. Use `uv run vec-inf-mn5 sync` to deploy explicitly.

## Models and requests

See the [serving catalog](docs/configuration.md#serving-catalog) for model names,
resources and capabilities.

Export `VEC_INF_API_KEY` before launching a vLLM server or benchmark to enable
bearer-token authentication on single-node and multi-node jobs. Request clients
use the same key. The launcher passes it through the job environment and keeps
it out of generated scripts, serving metadata, and local job state.
The [request examples](examples/README.md) use the local tunnel and read this
variable automatically.

## Benchmarks

Run a reproducible workload inside one allocation, without a tunnel:

```bash
uv run vec-inf-mn5 bench run DeepSeek-V4.1-Flash-1017 \
  --suite examples/benchmarks/deepseek.yaml --wait
```

See the [benchmark guide](docs/benchmarking.md) for suites and overrides,
the [results ledger & charts](docs/benchmark-results.md) for archived measurements
and auto-generated SVG plots, or open [docs/benchmark-explorer.html](docs/benchmark-explorer.html)
locally for interactive filtering and portable `vllm serve` commands.

Refresh the index, ledger, SVG charts, and interactive explorer after archiving
new results (verified in CI with `--check`):

```bash
python scripts/summarize_benchmarks.py
```

![DeepSeek-V4.1-Flash-1214 concurrency scaling and Pareto frontier](docs/assets/benchmarks/deepseek-v4.1-flash-1214-fixed-1024-512.svg)

## Documentation and development

Start with the [documentation index](docs/index.md),
[command reference](docs/commands.md) and [troubleshooting](docs/troubleshooting.md).
Generic Slurm inspection and cancellation use Slurm over SSH or the separately
installed `slurm-launcher` tool.

```bash
uv sync --frozen --group dev --group docs
uv run pytest
uv run ruff format --check .
uv run ruff check .
uv run mypy vec_inf/mn5
uv run mkdocs build --strict
```

See [contributing](docs/contributing.md) for the development workflow. This MN5
adaptation retains the original project's MIT license.
