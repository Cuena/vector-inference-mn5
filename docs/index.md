# Vector Inference for MareNostrum 5

Use `vec-inf-mn5` to deploy and operate inference servers on BSC MareNostrum 5.
The CLI and terminal interface share configuration, model launch and tunnel
management. Inference and benchmarks run inside Slurm compute allocations.

Start with [onboarding](onboarding.md) for prerequisites, installation, first
launch, sending a request and releasing the allocation.

- [Configuration](configuration.md): local settings, verified profiles, runtime
  paths, synchronization, state and authentication.
- [Commands](commands.md): CLI options, tunnels and the terminal interface.
- [Benchmarking](benchmarking.md): reproducible suites and experimental overrides.
- [Benchmark results](benchmark-results.md): retained trials and failures with
  workload provenance and comparison limits.
- [Troubleshooting](troubleshooting.md): SSH, setup, synchronization and readiness.
- [Contributing](contributing.md): local checks and architecture.

Per-model notes retain measured results and serving decisions. The dated
[experiment history](experiment-history.md) records earlier configurations and
image provenance separately from the current setup instructions.
