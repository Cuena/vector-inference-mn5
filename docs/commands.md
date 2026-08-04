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
cancel the job. Readiness is determined by the server health endpoint rather
than a log-message match.

## Tunnels

```bash
vec-inf-mn5 attach JOB_ID [--no-wait] [--port PORT] [--foreground]
vec-inf-mn5 tunnels
vec-inf-mn5 close-tunnel [JOB_ID]
```

`attach` waits for readiness and opens a background tunnel by default. It is
idempotent for the current healthy job. Attaching a different ready job replaces
the previous managed tunnel; a failed readiness check leaves the working tunnel
alone. Unless `--port` is explicit, the first free port starting at `local_port`
is selected and printed.

`tunnels` clears stale process records, probes the local health endpoint, and
prints the one authoritative local API URL. `close-tunnel` needs no job ID for
the normal single-tunnel case. These commands never cancel a Slurm job.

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
**TUNNEL ACTIVE**, the detached tunnel also survives closing the TUI. The TUI
does not provide generic Slurm status, logs, or cancellation panels.
