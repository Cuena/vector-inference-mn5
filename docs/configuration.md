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
