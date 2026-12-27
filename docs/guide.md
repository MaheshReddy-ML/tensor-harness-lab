# SDK, CLI and configuration

The wheel and source distribution are published as GitHub release assets. The core workflow assumes a POSIX host. The supported MLX runtime uses Apple Silicon.

## Local readiness

Use [metadata and citation checks](diagnostics.md) to check a local snapshot and checkpoint before loading weights, or to reject unknown source IDs and [check labeled excerpts](diagnostics.md#check-labeled-evidence-offline) in a student response.

Start with `thlab doctor`. It exercises a joint evaluation, retention of a successful harness, rejection of an ineffective edit and checkpoint rollback in a temporary directory. It reports whether the optional MLX packages are discoverable. The check works without a network connection after installation. Add `--json` for automation. A successful check exits with 0. A failed check exits with 2. A missing optional backend only fails when a model was requested.

On a native Apple Silicon Python installation with the MLX extra, run `thlab doctor --model "$MODEL"` to check local loading and short generation. Use a trusted built-in text-only Qwen2 or Qwen3 MLX snapshot. The command sets an 8 GiB MLX allocation limit. A successful check means that the tested prompt produced text. It gives no quality guarantee, sustained memory estimate or assurance that packed weights are editable.

| Environment | Scope |
| --- | --- |
| Linux and macOS with Python 3.11–3.14 | Core workflow, deterministic fixture, reports, checkpoint tools, trusted Python adapters |
| Apple Silicon macOS with MLX | Local inference and research with compatible snapshots. Dense floating-point projections only for edits |
| Native Windows | Unsupported POSIX locking and file operations. Use a Linux environment for the core. WSL has no MLX support here |
| Hosted or multi-user service | Outside the tested trust boundary. Keep stores private and serialize access to a student |

Use a new output directory for each run. Inspect a failure before resuming. If the model, inputs or protocol have changed, use a separate directory. For controlled local research, check out the release tag and run `uv sync --locked --extra mlx` on Apple Silicon, or `uv sync --locked` for the core. A normal pip install resolves compatible versions and may differ from this lock.

## Local MLX example

Install on Apple Silicon with `python -m pip install -e '.[mlx]'`. Select the directory containing the snapshot's `config.json`, tokenizer and safetensors files.

```sh
MODEL=/absolute/path/to/text-model-snapshot
thlab doctor --model "$MODEL"
scratch="$(mktemp -d)"
python examples/make_mlx_example.py "$MODEL" --small --out "$scratch/example"
thlab run "$scratch/example/config.json" --dry-run
thlab run "$scratch/example/config.json" --out "$scratch/run" --timeout 300
thlab inspect --checkpoints "$scratch/run/checkpoints"
```

The small fixture exercises scoring and intentionally falls short of the default promotion sample size. The dry-run report includes snapshot size and shows whether the validation split meets the gate’s sample minimum. It checks model configuration, tokenizer and shard presence. Native tensor loading, model behavior and runtime memory are exercised by the run itself. Omit `--small` for the larger synthetic workflow. Neither fixture estimates real-world capability. The built-in file teacher reads a checked-in or developer-authored local proposal. Set `teacher.kind` to `mlx` and provide a local Qwen snapshot to generate one proposal from development evidence.

## CLI

| Command | Purpose |
| --- | --- |
| `thlab demo --mode joint --weak-edit --out DIR` | Run deterministic software validation with an intentionally weak edit |
| `thlab evidence init DIR` | Create a [synthetic evidence study](evidence.md) and matching saved replies. |
| `thlab evidence validate FILE [--against PRIOR]` | Check sources, excerpts and split or study overlap. |
| `thlab evidence replay FILE REPLIES --format text` | [Compare raw and rendered answers](evidence.md#replay-saved-replies) with zero student calls. |
| `thlab pack check DIR --format text` | [Check verified gains and regressions](packs.md#check-for-improvement) on completed packs. Omit the format for JSON and CI. |
| `thlab run CONFIG --out DIR` | Evaluate one intervention |
| `thlab run CONFIG --dry-run` | Check split isolation, context budgets, local snapshot files and file-based proposal structure before loading models |
| `thlab run CONFIG --out DIR --resume` | Resume a recorded run with identical inputs |
| `thlab benchmark --model MODEL --checkpoints DIR --reference ID --tasks FILE --exclude DEV VAL REG --out DIR` | Paired comparison against a frozen candidate on an independent task file |
| `thlab report RUN_DIR [--format json\|markdown]` | Summarize a finished `run` or `demo` without loading a model |
| `thlab inspect --checkpoints DIR` | Verify and show the current overlay manifest |
| `thlab export --checkpoints DIR --out NEW_DIR` | Copy one verified overlay into a new local directory |
| `thlab answer QUESTION --model MODEL --checkpoints DIR --documents FILE` | Run student-only inference |
| `thlab rollback --checkpoints DIR [--version ID]` | Restore a prior compatible overlay |

`run --timeout SECONDS` supervises a local process. A deadline exits with code 124. Keyboard interruption exits with code 130. `run.json` records the most recent stage. Resume reuses completed arm ledgers and a valid saved proposal. An interrupted arm restarts in full. Use a fresh directory after changing configuration or repairing corruption. A completed resume returns the saved report. An explicit rollback remains in effect.

## Read decisions in the terminal

Use `thlab demo --out ./trial --weak-edit --format text` to see which checkpoint survived and why. The same option works for `run` after evaluation. Both keep JSON as the default for scripts. View [campaign comparisons](astra.md#read-a-campaign-without-loading-a-model) with `thlab campaign status RUN`.

The optimizer now guards correct validation cases and preserves grounded answers and valid response schemas on validation and regression splits. In joint mode a weight edit must preserve the accepted harness's unrelated gains. Numeric grading preserves punctuation in answers containing digits, including units, fractions and exponents. Start a fresh run directory when upgrading from 1.1.0. Older completed reports remain readable with `thlab report`, while earlier evaluation caches cannot be resumed under the new scoring rules.

## Share a completed run

```sh
thlab report "$scratch/run" --format markdown > run-summary.md
thlab report "$scratch/run" > run-summary.json
```

The JSON format is the default. It identifies the checkpoint selected at the end of evaluation and the currently active checkpoint. These can differ after rollback. The report shows which gate checks passed, paired effects, matched controls, answer accuracy, grounding and logical token cost. Tokens per correct answer are undefined when no answers were correct. Grounding is undefined for arms without annotated support.

Both views use the same allowlist. They omit prompts, model replies, teacher text, free-form errors, paths and tensor data. Older completed runs without a report digest are identified as legacy. An incomplete run, a mismatched digest or an unreadable checkpoint produces a command error. The command reads the saved run without resuming it or creating files.

## Configuration

Relative paths resolve against the configuration file. Configurations are trusted local inputs.

| Field | Purpose |
| --- | --- |
| `model.path` | Required local, text-only Qwen2 or Qwen3 snapshot |
| `model.thinking`, `model.memory_mib` | Chat template flag and optional MLX allocator guideline |
| `teacher` | `{"kind":"file","path":"proposal.json"}` or `mlx` with local path and optional bounded `max_tokens` |
| `splits` | Three JSON paths under `dev`, `validation`, and `regression` |
| `mode` | `harness-only`, `wsp-only`, or `joint` |
| `harness` | Baseline `retention`, `instruction`, `budget`, `generation_cap`, `document_cap`, `compaction_cap`, `student_actions` |
| `allowed` | Exact dense tensors and permitted column indices. A null column list permits choosing columns within global limits |
| `probes` | Optional probe IDs, projection modules, and development-only case-ID pairs |
| `limits` | Tensor interpreter size, operation, norm and entry bounds |
| `gate` | Minimum cases and gain, paired significance, maximum regressions, optional maximum input ratio |
| `teacher_retries` | Up to three retries. SDK providers must signal a transient `TeacherUnavailable` |

A task has `id`, `question`, `documents` and `answer`, with optional `support`, `group` and `budget`. Document IDs accept letters, digits, underscores and hyphens. Keep final cases outside this config. Supply development, validation and regression files to `benchmark --exclude` for an overlap check. Similar paraphrases and pretraining exposure require separate dataset review.

## Tensor programs and mode selection

A proposal is one JSON object with optional `harness`, `edits` and `rationale`. `harness` may set the instruction, retention rule, compaction cap and student-action budget. In WSP-only mode give a tensor allowlist and an `edits` array. In joint mode combine the two, and each stage must pass its relevant gate.

```json
{
  "edits": [
    {
      "op": "project_out",
      "tensor": "model.layers.7.mlp.down_proj.weight",
      "probe": "development-contrast",
      "count": 4,
      "strength": 0.5
    }
  ],
  "rationale": "Test a prespecified development contrast."
}
```

The probe requires a matching module and actual development case pairs. `rank_one` takes explicit `columns`, `left`, `right` and `strength`. Use `thlab demo --mode wsp-only` to execute a complete rank-one example with a small fixture. Dense edits and the prompt-based candidate gate are experimental. The interpreter does not grant filesystem or network capabilities to proposals.

## Python SDK

`Harness` configures context; `Task` describes one evaluation record. `evaluate`, `summarize`, `compare`, and `pareto` provide evaluation building blocks. `optimize` accepts an adapter, teacher, baseline, and three disjoint splits. `Checkpoints` manages overlay deployment. `Student` and `Teacher` are the extension protocols in `backend` and `teacher`.

```python
from pathlib import Path
from tensor_harness_lab import Checkpoints, MLXStudent, answer

student = MLXStudent(Path("/path/to/the/same/base/snapshot"))
store = Checkpoints(Path("student-export"))
with store.use(student) as policy:
    raw, visible, decisions, telemetry = answer(
        student, policy, "What code was approved?", {"record": "The approved code is X17."}
    )
```

SDK calls are synchronous. Implement deadlines and transport policy inside any custom provider, and use a stable `teacher_key` for resume. A backend instance with a temporary tensor overlay must be used serially.

## Deployment and rollback

```sh
thlab export --checkpoints "$scratch/run/checkpoints" --out "$scratch/student-export"
thlab answer 'What code was approved?' --model "$MODEL" \
  --checkpoints "$scratch/student-export" --documents examples/documents.json
thlab rollback --checkpoints "$scratch/run/checkpoints" --version ORIGINAL_ID
```

An export carries one overlay and a pointer. It requires the original base weights. Use the full run store for rollback history. Pass `--thinking` if the base was configured with thinking enabled. Keep exports local unless separately authorized to distribute the artifact.

## Measurement and troubleshooting

The gate uses paired exact-match wins and losses and unrelated regression loss counts. When annotations are present, [the same thresholds must hold after unsupported matches lose credit](architecture.md#promotion-and-statistics). Completed reports retain their original decisions. Finish interrupted optimization runs with the original version or use a fresh directory to apply the new rules. Resource summaries report logical tokens, calls, elapsed generation time, context utilization, and peak allocator memory where available. The observed validation frontier is descriptive. Bootstrap or clustered designs should be implemented by the researcher when the cases are dependent. The SDK's normal interval is descriptive and can be degenerate at a ceiling or with no discordant pairs.

- If a candidate fails the gate, inspect `report.json` and the recorded check results.
- If a snapshot fails to load, check that it uses a built-in text-only Qwen architecture and has its tokenizer and weights present locally.
- If MLX runs out of memory, select a smaller compatible snapshot, lower the context budget or apply a process deadline. The MLX allocator limit is a guideline.
- If resume refuses a run, verify its base, splits, teacher and configuration hashes. Start a fresh run for new inputs.
- If the candidate is quantized, use it for harness optimization or inference. Packed-weight mutation is unsupported.
