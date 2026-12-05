# Contributing

Use a focused branch and keep each change traceable to a documented behavior. Preserve failed intervention tests and the frozen research aggregates.

```sh
uv sync --locked
uv run --frozen ruff check src tests examples tools research/*.py
uv run --frozen ruff format --check src tests examples tools research/*.py
uv run --frozen mypy src
uv run --frozen pytest -q --cov=tensor_harness_lab --cov-report=term-missing
```

Hardware-dependent checks use existing local snapshots. See the [compatibility matrix](docs/compatibility.md). Include the snapshot revision and numeric format in a hardware result. Keep package artefacts, generated traces, local checkpoints, credentials, and data outside the Git diff.

Use the issue forms for bugs and research questions. Report security issues through the private path in [SECURITY.md](SECURITY.md).
