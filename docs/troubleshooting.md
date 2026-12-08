# Troubleshooting

Start with:

```bash
uv run vec-inf-mn5 doctor
```

Add `--model MODEL` to check that model's weights directory.

## Setup created YAML but did not finish

Setup writes local configuration before it synchronizes or runs diagnostics.
Keep that file, fix the reported problem, then run `uv run vec-inf-mn5 sync` and
`uv run vec-inf-mn5 doctor`. To configure without network access, use
`setup --no-sync --no-doctor`. See [onboarding](onboarding.md).

## SSH checks fail

Verify that your BSC account and SSH setup can reach the launch and transfer
hosts non-interactively:

```bash
ssh -o BatchMode=yes USER@alogin1.bsc.es true
ssh -o BatchMode=yes USER@transfer1.bsc.es true
```

`alogin4` is needed only when the initial setup or a dependency change must
create or update the remote Python environment.

The launcher does not modify `.ssh/config`, shell startup files, or remote
modules.

## Source fingerprint mismatch

Runtime source has changed since the last deployment. Launch synchronizes it
automatically; to deploy explicitly, run:

```bash
uv run vec-inf-mn5 sync
```

Synchronization refuses to delete from a non-empty remote directory unless it
contains the tool's checkout marker. Choose a fresh `remote_checkout` or inspect
the existing directory; do not add the marker to unrelated data.

## The job remains pending

Inspect the job with `slurm-launcher job-show JOB_ID` or `squeue` over SSH. A
wait timeout does not cancel the submission. You can attach later:

```bash
uv run vec-inf-mn5 attach JOB_ID
```

## Slurm runs but the server is not ready

Resolve and inspect the Slurm logs with `slurm-launcher`:

```bash
slurm-launcher job-show JOB_ID
slurm-launcher job-log JOB_ID
```

Without `slurm-launcher`, use `scontrol show job JOB_ID` to find the output paths
and inspect them directly on MN5.

## The local port is busy

The normal attach command chooses the next free loopback port automatically:

```bash
uv run vec-inf-mn5 attach JOB_ID
```

Use `tunnels` to see the selected endpoint and its health. Use `close-tunnel` to
stop the managed forward. This leaves the remote job running. Cancel jobs with
`scancel` on MN5.

## API authentication errors

Use the same `VEC_INF_API_KEY` value that was present when the job was
submitted:

```bash
curl -H "Authorization: Bearer $VEC_INF_API_KEY" \
  http://127.0.0.1:5678/v1/models
```
