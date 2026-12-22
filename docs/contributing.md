# Contributing

Use Python 3.10 or newer and uv:

```bash
git clone https://github.com/Cuena/vector-inference-mn5.git
cd vector-inference-mn5
uv sync --frozen --group dev --group docs
```

Before submitting a change, run:

```bash
uv lock --check
uv run --no-sync ruff format --check .
uv run --no-sync ruff check .
uv run --no-sync mypy vec_inf/mn5
uv run --no-sync pytest
uv run --no-sync mkdocs build --strict
```

Use `uv run mkdocs serve` to preview the documentation. MkDocs is the sole docs
build system. Keep onboarding and the command reference aligned with Click help
and `site.yaml`; document the current catalog separately from dated experiment
records. The build includes linked benchmark JSON files and fails if referenced
evidence is missing. Ignored `docs/internal/` notes are excluded from the site.

Before model experiments, read the relevant notes and [AGENTS.md](https://github.com/Cuena/vector-inference-mn5/blob/main/AGENTS.md).
Run inference only in Slurm compute allocations, within the authorized budget.
Record changes, job IDs, results/failures, evidence paths, limitations and the
decision in the model notes. Keep trial overrides outside the verified serving
catalog. After archiving results or a new submission, run:

```bash
uv run python scripts/summarize_benchmarks.py
```

GitHub Actions runs these checks on pushes and pull requests. Orchestration
tests use fake remote runners, generated batch scripts executed against local
Slurm and container stubs, and loopback HTTP servers. Keep automated tests
independent of MN5 and get authorization before live-cluster validation.

The local CLI/TUI should call the shared `MN5Service` layer. SSH destinations,
subprocess execution, source deployment, state, model launch, and tunnels
each have a separate module under `vec_inf/mn5`.

The generic launcher under `vec_inf/client` is an internal remote implementation
detail. User-facing lifecycle changes belong in `vec_inf/mn5` and should not add
another entry point or helper script.
