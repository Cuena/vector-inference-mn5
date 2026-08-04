# Vector Inference for MareNostrum 5

This project provides a single local interface for deploying and operating
OpenAI-compatible inference servers on BSC MareNostrum 5.

## Quick start

```bash
uv sync --frozen
uv run vec-inf-mn5 setup --sync
uv run vec-inf-mn5 launch Llama-3.2-3B-Instruct --tunnel
```

The endpoint is then available at `http://127.0.0.1:5678/v1`. The Slurm job is
independent of the local tunnel: closing the terminal or tunnel does not cancel
the job.

Use these pages next:

- [Configuration](configuration.md) explains tracked defaults, local settings,
  derived paths, state, and environment variables.
- [Commands](commands.md) documents model launch and tunnel management.
- [Troubleshooting](troubleshooting.md) covers SSH, synchronization, queues,
  startup, and tunnels.
