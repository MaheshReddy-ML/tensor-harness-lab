# Contributing

Open work from a focused branch against `dev`. Promote verified changes from `dev` to `QA`, then use `QA` for production promotion. Follow the [QA and branch promotion guide](docs/qa.md). Preserve failed intervention tests and the frozen research aggregates.

```sh
uv sync --locked
uv run --frozen ruff check build_backend.py src tests examples tools research/*.py
uv run --frozen ruff format --check build_backend.py src tests examples tools research/*.py
uv run --frozen mypy src
uv run --frozen pytest -q --cov=tensor_harness_lab --cov-report=term-missing
```

The default build backend delegates to setuptools, normalizes source archive timestamps, permissions and ownership, and verifies every file payload. It uses SOURCE_DATE_EPOCH or zero. Compare builds under the same Python, build tools and environment. Run `uv build` in a clean checkout, then `python tools/check_sdist.py dist/*.tar.gz` to rebuild independently from the Git index and compare archive bytes. Stage intended changes first so both inputs agree.

CI installs the built wheel in a fresh environment and exercises all three CLI modes, export and rollback. The Python 3.12 job also checks installation from the source distribution. To reproduce it, run `uv build` followed by `uv run --frozen python tools/smoke_installed_wheel.py dist/*.whl` with one wheel in `dist/`.

Hardware-dependent checks use existing local snapshots. See the [compatibility matrix](docs/compatibility.md). Include the snapshot revision and numeric format in a hardware result. Keep package artefacts, generated traces, local checkpoints, credentials, and data outside the Git diff.

Use the issue forms for bugs and research questions. Report security issues through the private path in [SECURITY.md](SECURITY.md).

See the [development roadmap](docs/roadmap.md) for work that builds on the current CLI and research boundaries.
