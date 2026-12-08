# Onboarding

## Requirements

- Python 3.10 or newer and [uv](https://docs.astral.sh/uv/) locally.
- Local `git`, `ssh` and `rsync`.
- BSC SSH access to the launch (`alogin1.bsc.es`), transfer (`transfer1.bsc.es`)
  and installation (`alogin4.bsc.es`) hosts, using the configured defaults.
- BSC VPN or on-site access for `alogin4`, with `uv` available on that host.
- An authorized Slurm account and read access to the shared model weights and
  Singularity images in the selected profile.

Images and weights must already exist on MN5. Setup deploys the source checkout
and installs the remote Python launcher; it does not build images or download
models. You do not need a local GPU or local inference packages.

## Configure and deploy

```bash
git clone https://github.com/Cuena/vector-inference-mn5.git
cd vector-inference-mn5
uv sync --frozen
uv run vec-inf-mn5 setup --sync
```

Setup asks for your BSC username, writes the ignored `mn5.local.yaml` with mode
`0600`, uploads runtime source via the transfer host, installs the locked remote
launcher environment on the installation host, and runs diagnostics. SSH must
work without interactive password prompts (`BatchMode=yes`). Establish SSH host
trust and your normal BSC authentication before running setup.

The default account is `bsc70`. Supply your authorized account if it differs:

```bash
uv run vec-inf-mn5 setup --remote-user YOUR_BSC_USER --account YOUR_ACCOUNT --sync
```

Run one setup command. If the local file already exists, edit it and rerun
`sync` and `doctor`; `setup --force` replaces the file and its advanced settings.
The remote target must be empty or already managed by this tool. Choose a fresh
path with `--remote-checkout /absolute/path` if another checkout occupies it.

For offline configuration before connecting to BSC:

```bash
uv run vec-inf-mn5 setup --no-sync --no-doctor
uv run vec-inf-mn5 config
# Once BSC access is available:
uv run vec-inf-mn5 sync
uv run vec-inf-mn5 doctor
```

`setup` without `--sync` creates only local configuration and then runs diagnostics
by default. On a fresh installation, deployment checks will fail until you sync.
If synchronization fails after the YAML is written, fix connectivity or paths,
then run `sync` and `doctor`; there is no need to recreate the configuration.

See [configuration](configuration.md) for defaults and path overrides, or
[troubleshooting](troubleshooting.md) for failed checks.

## Launch and connect

```bash
uv run vec-inf-mn5 models
uv run vec-inf-mn5 doctor --model Llama-3.2-3B-Instruct
uv run vec-inf-mn5 launch Llama-3.2-3B-Instruct --tunnel
```

Llama uses one H100 and is the smallest verified chat profile. Launch submits a
Slurm job, waits for the server health endpoint, and creates a detached SSH
tunnel. Use the API URL printed by the command: automatic port selection starts
at `5678` and advances if a port is occupied. Model loading and queueing can take
time. A wait timeout or interruption leaves the submitted job running.

For a terminal interface, run `uv run vec-inf-mn5 ui`. See
[commands](commands.md#model-launcher-interface) for model details and sessions.

## Send a request

Install request-example dependencies separately from the lightweight launcher:

```bash
uv sync --frozen --group dev
export VEC_INF_BASE_URL=http://127.0.0.1:5678/v1
uv run python examples/inference/llm/chat_completions.py
```

Set `VEC_INF_BASE_URL` to the endpoint printed by launch or attach. Examples use
the first model advertised by `/v1/models` unless `VEC_INF_MODEL` is set. The
[examples README](https://github.com/Cuena/vector-inference-mn5/tree/main/examples)
explains which requests need embedding, multimodal or logprob support.

To enable server authentication, set `VEC_INF_API_KEY` **before launch** and use
the same value in request clients. Example scripts read it automatically. An
already running job keeps the key it received at submission.

## Reconnect and finish

```bash
uv run vec-inf-mn5 recent
uv run vec-inf-mn5 attach JOB_ID
uv run vec-inf-mn5 tunnels
uv run vec-inf-mn5 close-tunnel JOB_ID
```

Closing the tunnel or quitting the TUI leaves the remote allocation running.
Cancel a serving allocation explicitly when finished:

```bash
ssh YOUR_BSC_USER@alogin1.bsc.es scancel JOB_ID
```

Use `squeue`, `sacct` and `scontrol` over SSH for job inspection, or
`slurm-launcher` if separately installed. It is not required for onboarding.
Benchmark allocations have their own [bounded workflow](benchmarking.md) and
stop the server when the suite ends.
