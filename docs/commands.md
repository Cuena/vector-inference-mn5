# Commands

All commands accept `--config PATH` before the subcommand. Add global `--json`
for machine-readable output.

## Onboarding and deployment

```bash
vec-inf-mn5 setup [--sync] [--no-doctor] [--force]
vec-inf-mn5 config
vec-inf-mn5 doctor [--model MODEL]
vec-inf-mn5 sync
```

`doctor` is read-only. It checks the local client, the launch and transfer SSH
connections, the configured Slurm account, the deployed launcher, shared
paths, optional model weights, and the deployed source fingerprint. It does not
contact `alogin4`; dependency installation is checked by `sync` only when it is
needed.

`setup` refuses to replace an existing `mn5.local.yaml` unless `--force` is
explicit. Advanced overrides should normally be edited in place.

`sync` only manages a remote directory carrying the
`.vec-inf-mn5-checkout` marker. It refuses a non-empty unmarked target, deploys
with rsync, and records the source fingerprint. It runs `uv sync --frozen
--no-dev` on `alogin4` only when dependencies changed or the remote `.venv` is
missing; accessing that node requires the BSC VPN or an on-site connection. The
ignored local configuration and Git metadata are not copied.

## Models and launch

```bash
vec-inf-mn5 models [MODEL]
vec-inf-mn5 launch [MODEL] [--wait]
vec-inf-mn5 launch [MODEL] --tunnel [--port PORT] [--foreground]
```

`launch` compares source fingerprints and automatically synchronizes pending
repository changes before submission. Submission records the Slurm job
immediately. Queue and server-start timeouts only stop local waiting; they never
cancel the job. While waiting, the CLI prints only lifecycle changes rather than
repeating every poll. Readiness is determined by the server health endpoint
rather than a log-message match.

## Tunnels

```bash
vec-inf-mn5 recent
vec-inf-mn5 attach JOB_ID [--no-wait] [--port PORT] [--foreground]
vec-inf-mn5 tunnels
vec-inf-mn5 close-tunnel [JOB_ID]
```

`recent` lists the launches persisted by this application, their job IDs, local
endpoints, and the next attach or close command. It reads local state only and
does not duplicate `slurm-launcher jobs`.

`attach` waits for readiness and opens a background tunnel by default. It is
idempotent for an already healthy job. Each job keeps an independent tunnel;
unless `--port` is explicit, the first free port starting at `local_port` is
selected and printed.

`tunnels` clears stale process records, probes every local health endpoint, and
prints each API URL. `close-tunnel JOB_ID` closes one tunnel; omit the job ID to
close all managed tunnels. These commands never cancel Slurm jobs.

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

The TUI provides a searchable catalog and shows the selected model's effective
MN5 resources, runtime paths, environment, and engine arguments before launch.
Enter opens a confirmation dialog; Enter again takes the common **Launch +
tunnel** path, while **Launch only** remains available. It uses the same service
as the CLI, including automatic synchronization when repository files changed.

The launch panel keeps the current phase, model, and Slurm job ID visible. For
**Launch + tunnel**, it progresses through submission, queueing, server startup,
readiness, and tunnel attachment. After submission, quitting the TUI stops only
the local readiness wait: the Slurm job continues, and the panel provides the
`attach JOB_ID` command to use later. Once the panel says
**TUNNEL ACTIVE**, the detached tunnel also survives closing the TUI.

The **Recent app launches** table lists the inference jobs tracked by this app,
not every cluster job. Select a row and press Enter or **Attach** (`a`) to wait
for readiness and connect it locally. **Close tunnel** (`c`) stops only the
managed SSH tunnel. Local endpoint health and the active API URL remain visible.
Scheduler details and logs continue to use the displayed
`slurm-launcher job-show JOB_ID` and `slurm-launcher job-log JOB_ID` commands;
the TUI does not duplicate generic Slurm inspection, logs, or cancellation.
