<h1 align="center">Tensor Harness Lab</h1>

<p align="center">
  <a href="https://github.com/MaheshReddy-ML/tensor-harness-lab/releases/latest">Download</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/guide.md">SDK & CLI</a> ·
  <a href="#measured-results">Research results</a> ·
  <a href="SECURITY.md">Security</a>
</p>

<p align="center">
  <a href="https://github.com/MaheshReddy-ML/tensor-harness-lab/actions/workflows/ci.yml"><img src="https://github.com/MaheshReddy-ML/tensor-harness-lab/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-517b9c" alt="Apache 2.0 license"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-276e5d" alt="Python 3.11 and newer">
</p>

<a href="assets/workflow.png"><img src="assets/workflow.gif" alt="Animated workflow. A development-time teacher proposes a bounded tensor edit or a context policy. Paired evaluation gates both paths before the student runs independently." width="1200"></a>

[Still image](assets/workflow.png) · [Architecture](docs/architecture.md) · [Compatibility matrix](docs/compatibility.md)

Tensor Harness Lab compares context policies and experimental weight edits for small language models. A development-time teacher proposes a change. Paired evaluation checks accuracy, regressions, and input cost before promotion. The deployed student loads a verified overlay and runs independently.

**When to use it.** Compare context policies under a fixed budget, reproduce a saved result, or test a bounded weight edit against its controls. The included fixture gives a runnable example with no model download. [Workflow diagram](assets/workflow.png) · [Research report](research/REPORT.md)

**Experimental ReAct campaigns.** [Run a bounded teacher-guided trial](docs/astra.md), compare a policy and a sparse edit against matched controls, then evaluate the frozen student independently. The synthetic suite is separate from the published study.

Run `thlab` for a command guide. Use `thlab campaign status RUN` to see which changes improved answers, which checks failed and what they cost. This view runs without model weights.

**Reasoning and action repair.** [Replay a failed action](docs/repair.md), test targeted weight and harness changes against matched controls, and check the independent student. Start with `thlab repair --help`.

## Quick start

Use Python 3.11–3.14 on macOS or Linux for the tested core workflow. The optional MLX backend needs native Apple Silicon Python, local weights and the MLX extra. The demo and core check need no model download. This checkout includes `thlab report` and the experimental campaign module. For the stable package, see the [latest stable release](https://github.com/MaheshReddy-ML/tensor-harness-lab/releases/latest).

```sh
git clone https://github.com/MaheshReddy-ML/tensor-harness-lab.git
cd tensor-harness-lab
python -m venv .venv
. .venv/bin/activate
python -m pip install .
thlab doctor
run_dir="$(mktemp -d)/trial"
thlab demo --mode joint --weak-edit --out "$run_dir" --format text
thlab inspect --checkpoints "$run_dir/checkpoints"
thlab report "$run_dir" --format markdown
```

Run `thlab doctor --json` for a scriptable installation check. On Apple Silicon, `thlab doctor --model /path/to/snapshot` also loads a local snapshot and generates up to eight tokens. [Local readiness and limitations](docs/guide.md#local-readiness)

The fixture accepts the harness and rejects the weak tensor edit. The run records both decisions. Interactive terminals show live stages on stderr. The example prints a compact decision summary on stdout. Add `--no-animation` to turn them off or set `NO_COLOR=1` to keep the motion without color. Omit `--format text` for JSON output. To try a cached model, install the Apple Silicon extra with `python -m pip install '.[mlx]'` and follow the [local model example](docs/guide.md#local-mlx-example).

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

## Measured results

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

[Social preview](assets/social-preview.png)

## Develop

Run `python -m pip install -e '.[test]'` and `python -m pytest -q`. The core suite runs without MLX. See [contributing](CONTRIBUTING.md) for quality checks and a cached-model test. The repository uses [Apache-2.0](LICENSE).
