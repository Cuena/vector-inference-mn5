# Contributing

Use Python 3.10 or newer and uv:

```bash
git clone git@github.com:Cuena/vector-inference-mn5.git
cd vector-inference-mn5
uv sync --frozen --group dev --group docs
```

Before submitting a change, run:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy vec_inf/mn5
uv run pytest
uv run mkdocs build --strict
```

Changes to orchestration should include unit tests with fake remote runners. Do
not make automated tests depend on MN5 connectivity, credentials, users' home
directories, or existing remote jobs. Keep live-cluster validation explicit and
manual.

The local CLI/TUI should call the shared `MN5Service` layer. SSH destinations,
subprocess execution, source deployment, state, model launch, and tunnels
each have a separate module under `vec_inf/mn5`.

The generic launcher under `vec_inf/client` is an internal remote implementation
detail. User-facing lifecycle changes belong in `vec_inf/mn5` and should not add
another entry point or helper script.
