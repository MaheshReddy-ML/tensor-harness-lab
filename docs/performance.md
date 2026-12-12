# Local performance and capability parity

The 1.2.1 import graph pulled in NumPy through the public SDK before any model or tensor request. An import trace attributed 21.4 of 39.1 ms inside the package import to NumPy. Load numerical libraries at the operations that use them, defer teacher, checkpoint and weight exports, and configure the campaign and repair parsers only on request. Retain the public optimizer function even when the submodule with the same name has been imported.

## First controlled comparison

These measurements isolate the loading change before the new commands. The baseline is the published 1.2.1 wheel. Both runs used clean virtual environments with NumPy 2.5.5 on an Apple M5, macOS 27.2.1 arm64 and CPython 3.14.6. Each row shows the median and observed range of five fresh processes in milliseconds. The clocks include interpreter startup. File caches were not flushed.

| Workload | 1.2.1 | Deferred imports |
|---|---:|---:|
| Import SDK | 56.5 (54.7–561.8) | 32.0 (31.3–40.9) |
| Construct a context policy | 58.6 (54.8–63.3) | 31.3 (30.8–32.5) |
| CLI help | 78.0 (74.5–387.9) | 45.7 (45.2–412.5) |
| Metadata-only dry run | 76.2 (75.2–77.8) | 46.2 (46.0–48.3) |
| Joint demo with weak edit | 146.4 (144.3–618.5) | 134.0 (132.7–966.8) |
| Completed report | 78.1 (77.1–83.5) | 47.8 (47.4–52.7) |

Median peak context RSS dropped from 32.4 to 22.8 MiB. The first demo took longer in this sample. It still exercises actual NumPy operations. The intermediate wheel grew from 93,329 to 93,891 bytes and the source archive from 379,028 to 386,925 bytes. Installed package RECORD sizes were 282,672 and 284,255 bytes. Ordinary pip installations still include one direct dependency, NumPy (20.7 MB here), so existing demos and WSP work on first use. MLX stays optional.

The unchanged harness-only, WSP-only and joint reports and resumed checkpoint identifiers matched by digest. A timed-out child exited 124. The controlled interruption before commit resumed successfully. No model loaded for the demo, local report, dry run or help. The [locked MLX comparison](../research/finish-results.md) loaded one student for 88 episodes. The measured share outside generation was below 0.1% inside those episodes. This excludes load, final scoring and disk writes and is not an end-to-end overhead bound. No model or KV cache was added.

## Reproduce

Build the checkout and measure the installed wheel with an isolated interpreter. Keep the baseline JSON outside the checkout. Repeat for a second wheel with `--compare /path/to/baseline.json` to fail on changed deterministic behavior. Archive sizes depend on included documentation and tests.

```sh
uv build
work="$(mktemp -d)"
uv venv "$work/venv" --python 3.14
uv pip install --python "$work/venv/bin/python" dist/*.whl
"$work/venv/bin/python" -I tools/profile_local.py dist/*.whl dist/*.tar.gz > "$work/profile.json"
```

## Context-only use

For a dependency-free Python workflow, place the trusted pure Python release wheel itself on the import path. Python can import this ZIP directly without installing the CLI or NumPy. Use a separate environment from a normal package installation.

```sh
PYTHONPATH="$(echo tensor_harness_lab-*-py3-none-any.whl)" python -S -c 'from tensor_harness_lab import Harness, answer; print(Harness().budget)'
```

This path supports text context management with a caller-supplied adapter. Install the normal wheel to use the CLI, tensor methods or optimization. The test suite exercises a complete text response with site packages disabled.
