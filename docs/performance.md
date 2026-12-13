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

## Integrated 1.3.0 candidate

Repeating the same five-process comparison after integrating the new commands gave the following results. The wheel was 105,870 bytes and installed package files totaled 321,602 bytes according to RECORD. NumPy remained the only direct core dependency. All three report digests and the resumed checkpoint matched 1.2.1.

| Workload | Median ms | Range ms |
|---|---:|---:|
| Import SDK | 31.3 | 30.9–40.1 |
| Context policy | 31.2 | 30.5–31.5 |
| CLI help | 47.5 | 46.9–456.2 |
| Metadata dry run | 47.9 | 47.4–49.3 |
| Starter pack validation | 49.9 | 48.7–52.6 |
| Joint demo | 132.8 | 132.7–865.1 |
| Completed report | 49.1 | 48.3–55.2 |

Pack validation used five separate `thlab pack validate cases.json` processes after creating the starter in a fresh pip environment. The first demo and help invocation still showed substantial startup variation. These figures describe a local run with warm filesystem caches and do not predict other machines.

## Post-1.4.0 development build

Compared with the archived 1.4.0 QA profile on the same M5, macOS arm64, Python 3.14.6 and NumPy 2.5.5. The comparison used a pre-release build with 1.4.0 metadata installed in a separate environment, before updating release documentation and version numbers. The table shows five-process medians in milliseconds with the development range. The two sessions were separate, with warm file caches. Small differences do not establish a speedup.

| Workload | 1.4.0 | Development | Range |
|---|---:|---:|---:|
| SDK import | 31.4 | 31.4 | 30.8–31.6 |
| Context policy | 31.2 | 30.8 | 30.6–31.1 |
| CLI help | 47.9 | 47.4 | 47.3–47.7 |
| Metadata dry run | 48.3 | 47.7 | 47.4–48.0 |
| Joint demo | 135.2 | 135.7 | 134.8–137.0 |
| Completed report | 49.1 | 49.0 | 48.4–49.5 |

The wheel grew from 109,987 to 114,396 bytes. The installed package grew from 333,146 to 347,266 bytes by RECORD. The three deterministic report digests and the resumed checkpoint identifier matched. The existing timeout and interruption checks passed. Starter pack preflight took a median 49.2 ms. The CPU experiment uses a separate environment. Its dependencies and model costs are excluded from these core measurements.

## 1.6 development audit

Compared [the starting revision](https://github.com/MaheshReddy-ML/tensor-harness-lab/commit/4278106) with [the final feature build](https://github.com/MaheshReddy-ML/tensor-harness-lab/commit/dc01648) before release metadata and documentation updates. Both wheels used 1.5.0 development metadata in separate virtual environments. The baseline includes the earlier opt-in citation renderer. Use `tools/profile_local.py` as described above. Each value is a five-process median in milliseconds with its range. The machine used Apple M5, macOS arm64, Python 3.14.6 and NumPy 2.5.5. Sessions were separate with warm file caches. Small differences are descriptive.

| Workload | Before | After |
|---|---:|---:|
| SDK import | 37.6 (37.1–38.3) | 35.6 (35.4–36.1) |
| Context policy | 36.2 (35.9–37.6) | 35.8 (35.4–36.3) |
| CLI help | 55.6 (54.8–56.8) | 55.0 (54.6–55.3) |
| Offline configuration preflight | 56.6 (55.8–57.4) | 55.3 (54.4–55.6) |
| Joint demo | 159.6 (157.2–160.2) | 156.0 (155.2–156.6) |
| Completed report | 58.1 (57.1–58.5) | 56.8 (56.4–57.5) |

The wheel grew from 116,839 to 119,762 bytes and the source archive from 442,790 to 460,823 bytes. Installed package bytes by RECORD rose from 353,722 to 363,954. NumPy remained the sole mandatory dependency at approximately 20.7 MB. Neither NumPy nor a native model runtime loaded on core import. Median import peak RSS was 22.72 MiB before and 22.70 MiB after. Starter pack preflight medians were 58.65 and 56.40 ms. The three offline demo report digests and resumed checkpoint identifiers matched. Both builds passed interrupted-run recovery and the installed terminal checks.

On an unchanged 256-case fixture with 512 saved episodes, five alternating command launches took a median 112.30 ms for the earlier report and 114.16 ms for the new check. The extra decision used identical paired aggregates without a model call or file change. On one real two-case starter pack, 10 generations occupied 8.983 of 8.988 seconds inside the four baseline episodes. This excludes loading, fingerprinting, writing and reporting. It does not establish a general overhead bound. Both policies share one student and a completed MLX resume verifies files without allocating weights.

## 1.7 development audit

Compare [1.6.0](https://github.com/MaheshReddy-ML/tensor-harness-lab/commit/bea4c14) with [the integrated features](https://github.com/MaheshReddy-ML/tensor-harness-lab/commit/73aedd2) before updating release metadata and documentation. Each used a separate installation with 1.6.0 package metadata, Python 3.14.6 and NumPy 2.5.5 on one Apple M5 Mac. The table shows five fresh process launches per command, with the median and range in milliseconds. Sessions ran separately with warm file caches. Small timing differences are descriptive.

| Workload | 1.6.0 | With evidence tools |
|---|---:|---:|
| SDK import | 35.2 (34.7–35.6) | 33.5 (33.0–34.8) |
| Context policy | 35.2 (34.7–35.7) | 33.3 (32.5–34.1) |
| CLI help | 53.8 (53.0–54.2) | 51.4 (50.3–52.2) |
| Configuration preflight | 54.7 (54.3–55.1) | 50.9 (50.8–57.1) |
| Joint demo | 154.2 (152.6–154.5) | 146.6 (145.4–148.1) |
| Completed report | 55.7 (55.5–57.0) | 52.4 (51.8–53.5) |

The wheel grew from 119,909 to 126,389 bytes. Installed package bytes by RECORD grew from 364,372 to 382,835. Source archives include the new protocol, analysis and aggregate results and grew from 462,655 to 501,268 bytes. NumPy 2.5.5 remained the sole mandatory dependency at about 20.7 MB. Only the two environment-specific NumPy entry scripts differed in RECORD. The import set, three offline report digests and resumed checkpoint identifier matched.

### Evidence checks

- On one valid four-split fixture with seven isolated defects, the 1.6.0 combination of individual labels and benchmark split checks rejected one. The [new preflight](evidence.md) rejected all seven. Both accepted the clean control. The added checks covered a case-only ID variant, undeclared source, normalized family and question collisions, numeric templates and repeated passages under new IDs. Both detected a missing excerpt.
- Across [six local captures](../research/independent-results.md), one dataset load and six offline replays took a median 20.83 ms in seven in-process runs. All 1,632 raw and rendered grades matched individual 1.6.0 checks. The CLI separately returned the same aggregate JSON. Input bytes and modification times stayed unchanged. This timing excludes model execution and process startup.
- On a separate synthetic 1,024-case capture, the first implementation took a median 27.44 ms. Reusing identical grades reduced that to 20.81 ms over five runs. A manual 1.6.0 loop without dataset and binding checks took 19.85 ms. These timings describe the cost of the added checks. They do not imply better student accuracy.
