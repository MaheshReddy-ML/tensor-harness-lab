<h1 align="center">Tensor Harness Lab</h1>

<p align="center">
  <a href="https://github.com/MaheshReddy-ML/tensor-harness-lab/releases/latest">Download</a> ·
  <a href="https://huggingface.co/spaces/Mahesh1718/tensor-harness-playground">Interactive demo</a> ·
  <a href="https://zenodo.org/records/24867717">Paper</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/guide.md">SDK & CLI</a> ·
  <a href="#measured-results">Research results</a> ·
  <a href="SECURITY.md">Security</a>
</p>

<p align="center">
  <a href="https://github.com/MaheshReddy-ML/tensor-harness-lab/actions/workflows/ci.yml"><img src="https://github.com/MaheshReddy-ML/tensor-harness-lab/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="docs/compatibility.md#linux-cpu-conformance"><img src="https://github.com/MaheshReddy-ML/tensor-harness-lab/actions/workflows/torch-cpu.yml/badge.svg?branch=QA&amp;event=push" alt="Latest Linux CPU conformance check on QA"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-517b9c" alt="Apache 2.0 license"></a>
  <a href="https://huggingface.co/spaces/Mahesh1718/tensor-harness-playground"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg" alt="Open the interactive playground on Hugging Face Spaces"></a>
  <a href="https://huggingface.co/datasets/Mahesh1718/tensor-harness-benchmarks"><img src="https://img.shields.io/badge/Hugging%20Face-Benchmarks-ffce45" alt="Browse benchmark data on Hugging Face"></a>
  <a href="https://huggingface.co/Mahesh1718/tensor-harness-qwen2.5-1.5b-wsp-delta"><img src="https://img.shields.io/badge/Hugging%20Face-Experimental%20WSP%20delta-ffce45" alt="Inspect the experimental Qwen2.5 1.5B weight delta"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-276e5d" alt="Python 3.11 and newer">
</p>

<a href="assets/workflow.png"><img src="assets/workflow.gif" alt="Animated workflow. A development-time teacher proposes a bounded tensor edit or a context policy. Paired evaluation gates both paths before the student runs independently." width="1200"></a>

[Still image](assets/workflow.png) · [Architecture](docs/architecture.md) · [Compatibility matrix](docs/compatibility.md)

Tensor Harness Lab tests changes to small language models. Compare two context policies on local tasks, inspect where answers lost evidence, or evaluate an experimental weight edit against matched controls. A teacher can propose a change during development. The deployed student runs independently.

**Try it in the browser.** [Change the context budget](https://huggingface.co/spaces/Mahesh1718/tensor-harness-playground) and check which supporting records survive. Then [inspect the recorded benchmarks](https://huggingface.co/datasets/Mahesh1718/tensor-harness-benchmarks). A shorter prompt can save tokens while losing correct answers.

## Quick start

Use Python 3.11–3.14 on macOS or Linux. Download the wheel from the [GitHub release](https://github.com/MaheshReddy-ML/tensor-harness-lab/releases/latest) and run these commands in its directory. Replace the example filename with the wheel you downloaded. The starter needs no API key or model download.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install ./tensor_harness_lab-1.7.0-py3-none-any.whl
thlab doctor
run_dir="$(mktemp -d)/trial"
thlab demo --mode joint --weak-edit --out "$run_dir" --format text
thlab inspect --checkpoints "$run_dir/checkpoints"
thlab report "$run_dir" --format markdown
```

The demo should accept the context policy and reject the weak weight edit. Run `thlab` in a terminal for an interactive session or `thlab --help` for the command list. Interactive progress uses stderr. Add `--no-animation` to disable motion or omit `--format text` for JSON.

### Check the published results

The starter uses an offline fixture. To verify the paper’s reported numbers, run the following from a source checkout with the virtual environment active.

```sh
python research/audit_locked_results.py research
```

This checks the frozen aggregates without downloading model weights or regenerating answers. Read the [study protocol](research/PROTOCOL.md) before comparing a new policy. For Python integration, [run the text adapter example](docs/sdk.md#text-inference) and replace its byte counter with your model’s tokenizer.

### Upgrade an existing installation

Check [supported releases and backports](SECURITY.md#supported-releases) and the target release notes first. Keep your existing environment, original runs and checkpoints intact. Use a new working directory and virtual environment for the quick start above. Test with fresh output paths before switching. For older research runs, check the [repair migration notes](docs/repair.md#upgrade-from-120) before resuming.

Version 1.7 adds an optional offline [evidence dataset](docs/evidence.md) and keeps the 1.6 model, harness, checkpoint and grading behavior. No migration is needed for this workflow. Finish interrupted optimizer and repair studies on their original version. New runs apply [stricter evidence checks](docs/architecture.md#promotion-and-statistics) and [repair protocol 3](docs/repair.md#promotion-in-16). For editable packs, use `thlab pack report RUN` to read older results. Resume with the original runtime or start a fresh comparison.

If an option such as `--format text` is missing, check which installation your shell selected.

```sh
command -v thlab
thlab --version
python -c 'from importlib.metadata import version; print(version("tensor-harness-lab"))'
thlab demo --help
```

When using a virtual environment, run its `bin/thlab` directly to avoid a stale executable on your PATH. Return to the previous environment if compatibility checks fail. Keep the original records separate from any new runs.

## Work in the terminal

Start `thlab` in a writable directory. No files are created until you choose an action. Try these commands one at a time.

```text
/doctor
/evidence
/demo trial-two
/report
/init cases.json
/validate
/compare comparison
/check
/report
/quit
```

Edit the JSON file before validating to use your own cases. The session remembers the last pack and result until you quit. Quote paths containing spaces. The default paths are `trial`, `cases.json` and `comparison`. Choose fresh paths for new work. Use `/resume FOLDER` to continue a matching fixture comparison after `/validate FILE`. The session uses the offline fixture. For local models, use the explicit commands below.

Type `/evidence` to replay a synthetic citation study without a model, or `/evidence study` for a [local capture](docs/evidence.md#replay-saved-replies). Use `/sources` or `/sources study` to check the same citations independently of the answers. Use `/report FOLDER` to inspect a saved context search, paired comparison or demo. Type `/help` for all commands. Where Python readline is available, Tab completes commands and Up recalls previous input. Ctrl-C cancels the current action and Ctrl-D at an empty prompt exits. Set `NO_COLOR=1` to omit colors or use `thlab --no-animation` for static output. Piping the bare command prints help and exits.

## Try your own cases

For **document answers**, check the four synthetic splits and compare saved replies before and after citation formatting. This example makes no model calls. Keep real data outside your checkout.

```sh
study="$(mktemp -d)/study"
thlab evidence init "$study" --format text
thlab evidence validate "$study/cases.json" --format text
thlab evidence replay "$study/cases.json" "$study/replies.json" --format text
```

In the current source checkout, add `--sources` to the replay command to
[check the cited documents](docs/evidence.md#measure-source-selection).
Look at the regression row. Its answer is wrong even though the cited source
is correct. The additional counts leave both grades unchanged.

For **ReAct tool use**, start a local task pack.

```sh
thlab pack init cases.json
thlab pack validate cases.json
thlab pack run cases.json --out comparison
thlab pack report comparison --format markdown
```

Use `thlab pack check comparison --format text` to [check for gains and regressions](docs/packs.md#check-for-improvement). The starter deliberately lacks validation and test cases, so the check exits with 1. The source checkout also flags new timeouts and per-case increases in invalid attempts or retries, even when the totals improve.

Edit the generated cases and run again in a fresh directory. The default student is an offline fixture. On Apple Silicon, install the wheel with `python -m pip install './tensor_harness_lab-1.7.0-py3-none-any.whl[mlx]'` and pass `--model /path/to/snapshot` to `pack run` for real text generation. Keep raw runs private.

| Goal | Guide |
| --- | --- |
| Check installation, snapshots or citations | [Diagnostics](docs/diagnostics.md) · [Compatibility](docs/compatibility.md) |
| Check labels and keep evaluation splits independent | [Evidence datasets](docs/evidence.md) |
| Try a pinned CPU snapshot with the SDK | [0.5B and 1.5B conformance](docs/compatibility.md#larger-cpu-profile) |
| Build a task set and understand regressions | [Packs](docs/packs.md) · [Paired reports](docs/paired.md) |
| Use context management from Python | [Text SDK](docs/sdk.md) · [Dependency-free imports](docs/performance.md#context-only-use) |
| Study adaptive ReAct | [Campaigns](docs/astra.md) · [Action replay](docs/repair.md) |
| Evaluate a teacher proposal and reversible tensor edits | [Architecture and controls](docs/architecture.md) · [Optimization guide](docs/guide.md) |

## Optimization modes

| Mode | What is compared |
| --- | --- |
| **Harness-only** | Original weights with candidate instructions or retention against the original harness |
| **WSP-only** · experimental | A bounded internal weight edit against original weights and two norm-matched random controls |
| **Joint** · experimental | The weight edit against the student running the accepted harness. A rejected edit leaves that harness active |

Use `thlab export` to copy an accepted overlay to a fresh directory. Deploy it with the matching base model using `thlab answer`. Use `thlab rollback` to restore an earlier accepted state. [Checkpoint guide](docs/guide.md#deployment-and-rollback)

## From proposal to deployment

```mermaid
flowchart LR
    R[Failed development action] --> C[Counterfactual replay]
    C --> T[Development teacher]
    T --> P[Bounded weight or harness proposal]
    P --> E[Paired validation and regression checks]
    E -->|Pass| A[Verified overlay]
    E -->|Fail| O[Prior checkpoint]
    A --> S[Independent student inference]
    O --> S
```

[Explore the ReAct loop, rollback and independent test](docs/architecture.md#repair-studies)

## Optional frozen-weight experiments

From a source checkout, [check development inputs](docs/rsi.md#check-development-inputs-before-search)
with `thlab rsi probe FILE --model MODEL`. By default this compares final prompt
tokens without generating answers. The [first pilot](research/rsi-results.md)
rejected all 18 proposals. Compactions were logged, yet test inputs stayed
identical. In an [annotated follow-up](research/pressure-results.md),
35 of 72 test inputs changed. Neither strategy passed screening.
[Compare guided and random search](docs/rsi.md) in a separate
local history with frozen weights.

## Measured results

In the [two-model evidence study](research/independent-results.md), adding a short example increased verified test answers from 1 to 14 of 48 on Qwen2.5 and from 3 to 12 on Qwen3 after citation rendering. On Qwen3 it lost five previously exact test answers and verified one fewer answer than the explicit JSON instruction. Both alternative prompts failed the preservation checks. **The default stays unchanged.**

On [60 new two-source questions and 24 regression cases](research/selection-results.md),
asking for source IDs first lost verified answers on both models. The
[offline diagnostics](docs/evidence.md#measure-source-selection) separate
source selection from answer quality.

The [independent action study](research/finish-results.md) retained the existing adaptive policy. Optional finish guidance reduced invalid generations by one on 32 confirmation cases. Verified successes stayed at six and retries stayed at three. No model update was promoted. [Engineering benchmarks](docs/performance.md) · [Roadmap](docs/roadmap.md)

The locked harness study evaluated 192 held-out questions on two unchanged Qwen models across four context budgets. Results are pooled over 384 item–model observations per policy.

| Policy | Exact | Input tokens per task | Logical tokens per exact answer |
| --- | ---: | ---: | ---: |
| Unmanaged | 43/384 | 6,517 | 58,477 |
| Bounded model-driven | 35/384 | 12,840 | 141,392 |
| BM25 | 37/384 | 6,493 | 67,730 |
| **Optimized harness** | **21/384** | **4,629** | **85,609** |
| Base instructions · secondary ablation | 38/384 | 4,639 | 47,185 |

The optimized harness used **64.0% less input than model-driven execution**, **29.0% less than unmanaged**, and **28.7% less than BM25**. Exact-match accuracy fell against all three. The base-instructions ablation shows instruction sensitivity at similar input cost. The separate locked weight-edit experiment tied the original at **44/96 exact and 25/96 grounded**. These results apply to the tested policies, models and workloads.

[Evidence and reproduction](research/README.md) · [All eight arms and confidence intervals](docs/harness_generalization.md) · [Citation](CITATION.cff)

[Preprint on Zenodo](https://zenodo.org/records/24867717) · [DOI 10.5281/zenodo.24867717](https://doi.org/10.5281/zenodo.24867717) · [Social preview](assets/social-preview.png)

Cite the paper for the experiments and record the exact software tag or commit for your own runs. The [citation formatting study](research/citation-results.md) is a later experiment, separate from the preprint.

## Develop

Run `python -m pip install -e '.[test]'` and `python -m pytest -q`. The core suite runs without MLX. See [contributing](CONTRIBUTING.md) for quality checks and a cached-model test. The repository uses [Apache-2.0](LICENSE).

Useful contributions include new task packs with clear redistribution rights, tokenizer budget tests and paired regressions that expose missing evidence. If the tools help your research, consider [starring the project](https://github.com/MaheshReddy-ML/tensor-harness-lab).
