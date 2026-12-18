# Commands

Run commands from the source checkout, using `uv run vec-inf-mn5` in place of
`vec-inf-mn5` below. Global `--config PATH` and `--json` go before the subcommand.
`--json` makes data commands machine-readable; the TUI remains interactive.
See [onboarding](onboarding.md) for first-time setup.

## Onboarding and deployment

```bash
vec-inf-mn5 setup [--sync] [--no-doctor] [--force]
vec-inf-mn5 config
vec-inf-mn5 doctor [--model MODEL] [--experimental]
vec-inf-mn5 sync
```

`doctor` is read-only. It checks the local client, the launch and transfer SSH
connections, the configured Slurm account, the deployed launcher, shared
paths, optional model weights, and the deployed source fingerprint. It does not
contact `alogin4`; dependency installation is checked by `sync` only when it is
needed.

`setup` accepts `--remote-user`, `--account`, `--local-port`, `--remote-checkout`
and `--remote-work-dir`; unspecified settings come from `site.yaml`. It creates
local configuration, skips synchronization unless `--sync` is supplied, and runs
diagnostics unless `--no-doctor` is supplied. It refuses to replace existing YAML
unless `--force` is explicit. Edit advanced settings in place.

`sync` only manages a remote directory carrying the
`.vec-inf-mn5-checkout` marker. It refuses a non-empty unmarked target, deploys
with rsync, and records the source fingerprint. It runs `uv sync --frozen
--no-dev` on `alogin4` only when dependencies changed or the remote `.venv` is
missing; accessing that node requires the BSC VPN or an on-site connection. The
ignored local configuration and Git metadata are not copied.

## Models and launch

```bash
vec-inf-mn5 models [MODEL] [--experimental]
vec-inf-mn5 launch [MODEL] [--experimental] [--wait]
vec-inf-mn5 launch [MODEL] --tunnel [--port PORT] [--foreground]
```

Choose `MODEL` explicitly, or set your own `default_model` in `mn5.local.yaml`.
There is no team default model; experimental recipes also require
`--experimental`.

`launch` compares source fingerprints and automatically synchronizes pending
repository changes before submission. The remote launcher creates a unique
directory for the script, logs, and serving metadata before submission. Slurm
assigns the job ID, and the batch script publishes the endpoint in
`serving-config.json` as it starts. Existing job IDs can still be opened with
`attach`.

While waiting, the CLI reports lifecycle changes. HTTP 200 from `/health`
marks the server ready even when stderr contains warnings. A refused
connection during initialization keeps the wait active. Fatal startup
diagnostics or a terminal Slurm state end the wait. Queue and server-start
timeouts end local waiting while the submitted job continues.

## Tunnels

```bash
vec-inf-mn5 recent
vec-inf-mn5 attach JOB_ID [--no-wait] [--port PORT] [--foreground]
vec-inf-mn5 tunnels
vec-inf-mn5 close-tunnel [JOB_ID] [--all]
```

`recent` lists the launches persisted by this application, their job IDs, local
endpoints, and the next attach or close command. It reads local state only and
does not duplicate `slurm-launcher jobs`.

`attach` waits for readiness and opens a background tunnel by default. It is
idempotent for an already healthy job. Each job keeps an independent tunnel;
unless `--port` is explicit, the first free port starting at `local_port` is
selected and printed.

`tunnels` clears stale process records, probes every local health endpoint, and
prints each API URL. `close-tunnel JOB_ID` closes one tunnel. With no job ID and
more than one live tunnel, `close-tunnel` lists them and prompts for a number
(`a` closes all, `q` cancels). `close-tunnel --all` skips the prompt. In a
non-interactive shell, a missing job ID still closes all managed tunnels. These
commands never cancel Slurm jobs.

To share an existing job, run this from the checkout:

```bash
./scripts/print_tunnel_cmd.py JOB_ID [LOCAL_PORT] [--user BSC_USER]
```

The script uses the tracked job's live MN5 metadata and prints an SSH command
without opening a tunnel. If omitted, `LOCAL_PORT` comes from `mn5.local.yaml`
and `BSC_USER` is printed as `YOUR_BSC_USER` for the recipient to replace. The
recipient runs the command with their own BSC account and uses
`http://127.0.0.1:LOCAL_PORT/v1` once the server is ready.

## Slurm operations

This CLI deliberately does not duplicate generic job listing, log reading, or
cancellation. Use `slurm-launcher` when installed, or standard Slurm commands
over SSH:

```bash
slurm-launcher jobs
slurm-launcher job-show JOB_ID
slurm-launcher job-log JOB_ID
ssh USER@LOGIN squeue -j JOB_ID
ssh USER@LOGIN scancel JOB_ID
```

## Model launcher interface

```bash
vec-inf-mn5 ui
```

The TUI uses terminal-native foreground and background colors with compact
controls and a mostly monochrome style.

The TUI provides a searchable catalog and shows the selected model's effective
MN5 resources before launch. **Paths**, **Environment**, and engine arguments
start collapsed; click a section heading, or Tab to it and press Enter to expand.
The same sections are available in the narrow-terminal **Details** dialog.
Enter opens a confirmation dialog; Enter again takes the common **Launch +
tunnel** path, while **Launch only** remains available. It uses the same service
as the CLI, including automatic synchronization when repository files changed.

The launch panel keeps the current phase, model, and Slurm job ID visible. For
**Launch + tunnel**, it progresses through submission, queueing, server startup,
readiness, and tunnel attachment. After submission, quitting the TUI stops only
the local readiness wait: the Slurm job continues, and the panel provides the
`attach JOB_ID` command to use later. Once the panel says
**TUNNEL ACTIVE**, the detached tunnel also survives closing the TUI.

The **Sessions & tunnels** tab (`t`) lists active inference jobs tracked by this
app, including every managed tunnel. Select a row and press Enter or
**Open tunnel** to wait for server readiness and connect locally. The selected
connection panel shows queueing, server startup, and tunnel progress separately.
**Stop waiting** ends local readiness polling without cancelling the Slurm job;
connect again later with **Open tunnel**. Newly submitted jobs appear while they
start. Enter on a healthy connection leaves it open.

Use **Reconnect** to retry an unresponsive tunnel, **Copy endpoint** to copy its
local API URL (requires terminal clipboard support), and **Disconnect** to close
only that tunnel. **Refresh sessions** (`r`) checks current health and preserves
the selection. Connections for other jobs remain independent.

The visible sessions tab refreshes every 15 seconds and checks Slurm for jobs
with tunnels as well as jobs without them. Finished jobs disappear after a
successful refresh. If their local SSH tunnel process remains, they appear as
**Job inactive** until **Disconnect** cleans it up. A failed scheduler check
shows **Status unavailable**, disables connection and endpoint-copy actions,
and keeps local tunnel cleanup available; it never treats cached health as a
current connection.

Wide terminals show the session list and connection panel side by side; small
terminals stack them. Return to **Models** with `m`, or press `/` to search.
On narrow terminals, **Details** (`i`) opens the selected model's complete
configuration in a scrollable dialog. The launch confirmation keeps all choices
visible while its resource summary scrolls.

Scheduler details and logs continue to use the displayed
`slurm-launcher job-show JOB_ID` and `slurm-launcher job-log JOB_ID` commands;
the TUI does not duplicate generic Slurm inspection, logs, or cancellation.

## Benchmark profiles without a tunnel

Use `vec-inf-mn5 bench run MODEL --suite SUITE.yaml [--overrides TRIAL.yaml]
[--dry-run | --wait]`. The server and official `vllm bench serve` client run
inside one Slurm allocation and stop when the suite ends. `bench status JOB`,
`bench results JOB`, `bench list`, and `bench cancel JOB` manage these trials.
Global `--json` exposes machine-readable submission, progress and result data.
See [benchmarking](benchmarking.md) for workload files and agent-driven trials.

## Experimental profiles

`models --experimental`, `launch MODEL --experimental`, and
`bench run MODEL --experimental` explicitly select candidates/historical recipes.
Normal model listing, launch and the TUI use the verified serving catalog.
`bench run --overrides FILE` creates a trial from a verified baseline.

Save conclusions directly in the model's Markdown notes and useful results
under `benchmarks/`; see [benchmarking](benchmarking.md#experiment-notes).
