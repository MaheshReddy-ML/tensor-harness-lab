# Compare two ReAct policies on local cases

Start in a writable directory after installing the wheel. The starter uses an offline fixture that can read one key or request a simple addition. Both policies should retain one verified answer on each split. This checks the workflow without downloading a model.

```sh
thlab pack init examples.json
thlab pack validate examples.json
thlab pack run examples.json --out trial
thlab pack report trial --format markdown
```

For an actual comparison, edit the generated JSON and run validation again. With the MLX extra and a trusted local snapshot on Apple Silicon, add `--model` and choose a **fresh directory**. The CLI loads one student for both arms, alternates which policy goes first between cases and never consults a teacher or modifies weights.

```sh
thlab pack run examples.json --model "$MODEL" --out local-run --timeout 1800
thlab pack report local-run > aggregate.json
thlab pack report local-run --format markdown --show-dev
```

A timeout exits with 124 and interruption with 130. Once `local-run/pack.json` exists, repeat the same run command with `--resume`. The framework checks the pack, labels, policies, student fingerprint, adapter and runtime versions. Each completed episode is saved atomically. An interrupted episode starts again. A changed pack or model requires a fresh directory.

## Version 1 reference

| Field | Rule |
| --- | --- |
| `version` | Integer 1. Use a local JSON file up to 2 MiB. |
| `steps` | 1–8 actions per episode, including failed generations and a final answer. A verification turn needs an extra slot. |
| `context` | 512–2,048 tokens including 128 reserved for one response. The episode limit is 8,192 input and output tokens combined. |
| `tools` | Global permissions. List zero or more of `lookup` and `calculate` once each. The runtime checks permissions before dispatch. |
| `baseline`, `candidate` | Objects of [repair policy options](repair.md). For example, compare `{}` against `{"adaptive":true}`. Both use strict validation and shared step and token limits. |
| `scoring` | Choose `exact` or `verified` as the primary outcome. Reports always retain both measures. |
| `splits` | Nonempty lists named `dev` and `regression`. Optional `validation` and `test` lists also run when present. Maximum 256 cases overall. |

Each task needs a unique short `id` using ASCII letters, digits, underscores or hyphens, a family `category`, a `question`, a string `answer` and a `facts` object mapping local keys to strings. List required evidence keys in `required`. The task's `tools` list describes expected milestones, one lookup for each required key and at most one final calculation. These milestones are grading labels. Only top-level permissions authorize tools. The pack cannot execute external code or shell commands.

Exact scoring and the calculator milestone both compare against the trimmed answer label. For example, an observation of `7` matches a label of `" 7\n"`. It does not match `"-7"` or `"7.0"`. A verified answer must also retrieve all required keys and complete the specified calculation with the expected result. The student receives questions, keys and action history. The scorer alone gets the expected answer and required evidence. The report never deploys a candidate.

Validation checks split families, normalized questions and cross-split duplicates after masking numbers. It cannot detect every paraphrase or prove independence. Exact prompt fit is checked with the chosen tokenizer before the first generation. Keep runs private. A report excludes prompts, answers, tool arguments and IDs by default. `--show-dev` includes changed development IDs only. Review small-group aggregates before sharing. Digests detect accidental changes, and do not authenticate untrusted run directories.

## Check for improvement

Use `thlab pack check trial --format text` or `/check trial` in a terminal session. The check reads the sealed comparison and displays verified counts before and after, individual gains and losses, and reasons to keep the baseline. It never loads a model, regenerates episodes or deploys a policy. Keep using `pack report` for descriptive comparisons.

For CI, run `thlab pack check trial > check.json` and use the process exit code. The JSON includes `status`, `fixture`, `missing`, `no_gain`, `failures`, `max_cost_ratio` and the aggregate paired `splits`. The same data is available through `pack_check(Path("trial"))`. No case IDs are included.

| Status | Exit | Interpretation |
| --- | ---: | --- |
| `pass` | 0 | More verified successes on **both** validation and test, and every preservation check passed. |
| `hold` | 1 | A held-out split is absent, has no verified gain, or the run used the built-in fixture. |
| `fail` | 1 | A regression or a resource limit violation takes priority over a hold. |
| Input error | 2 | The comparison is missing, incomplete, inconsistent or unreadable. Check stderr and resume an interrupted run with its original inputs. |

The built-in offline fixture never qualifies for a pass. It runs deterministic Python code without model inference, so the check shows its times but ignores the wall-time threshold for that fixture only. It still checks quality and token costs. Use `pack run --model` or an SDK student to measure actual model behavior.

Every split must retain each exact, grounded, verified and completed case. Invalid action counts, pooled invalid rate and retries must not increase. The check also pairs each case by ID and task identity. It blocks an increase in invalid attempts or retries on any one case, or a new timeout. Resolving an error elsewhere cannot offset that loss. The failure reasons count affected cases without naming them. An executed invalid action or missing attempts blocks a pass. Each split allows up to 1.25 times baseline total tokens and summed episode time. Review timings on representative workloads because a small change in scheduling can dominate a tiny fixture. Improvements in exact answers alone never suffice, even on packs with `"scoring": "exact"`.

For example, if two validation answers improve but one previously verified answer loses its required lookup, the check fails despite the net gain. Reserve fresh families for validation and test. A pass only describes this particular sample. It does not establish statistical significance, independent sampling or generalization to other models.

The [compact history comparison](../research/tool-results.md) illustrates
the per-case rule. Total test retries fell by ten on Qwen3, yet one question
needed more retries and one previously verified answer was lost.

In the [installed precondition study](../research/precondition-results.md),
both models gained verified test answers. On Qwen2.5 the total number
of retries stayed at nine, masking increases on two questions.

## Python

```python
from pathlib import Path
from tensor_harness_lab.pack import load_pack, pack_check, pack_report, run_pack

path = Path("examples.json")
print(load_pack(path).summary())
output = Path("sdk-run")
run_pack(path, output)
print(pack_report(output)["splits"]["dev"]["verified"])
print(pack_check(output)["status"])
```

Pass `student=your_adapter` to use a trusted [student implementation](architecture.md), or `model=Path(...)` for local MLX. The adapter must fingerprint model, tokenizer and numeric settings consistently. The CLI supervises a subprocess for the whole-run deadline. SDK callers control their own process lifetime.

## What resume checks

A completed MLX resume streams the snapshot fingerprint and verifies the original runtime, pack and episode hashes without allocating model weights or generating again. Use `pack report` if you just want the saved results without the original snapshot. An unfinished MLX run loads one student and continues at the first missing episode. Structural preflight checks the declared limits offline. Tokenizer-aware checks run on the chosen adapter before its first generation.

Read the [paired report reference](paired.md) for diagnostic definitions and verification limits. IDs are hidden by default, including when exporting a report to JSON.
