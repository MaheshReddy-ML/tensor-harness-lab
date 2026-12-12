# Compare two student policies

Use one split at a time. Compare independently generated student episodes under the same model, scoring labels, tool permissions and budgets. Keep original task inputs, traces and arm files private. Rendering the comparison needs no student or teacher.

## Inspect a completed repair study

Compare any recorded arm with adaptive B. For example, compare proposal C on development and print a protected test summary as JSON.

```sh
thlab repair status "$RUN" --compare C --split dev --show-dev
thlab repair status "$RUN" --compare C --split test --json
```

The default split is dev. A development, validation or regression comparison requires a finished selection. A test comparison also needs a sealed final study. The reader verifies the selection and saved arm digests before projecting the results. It reads the existing records without changing them. `--show-dev` is refused outside development. Check small groups before sharing any aggregate data.

## Python

Given an initialized student and a list of ReAct tasks, this example compares the standard and adaptive policies on development data.

```python
from tensor_harness_lab.episode_report import paired_report, render_markdown
from tensor_harness_lab.episodes import step_accuracy
from tensor_harness_lab.react import Policy, run_task


def collect(student, tasks, policy):
    rows = []
    for task in tasks:
        row = run_task(student, task, policy, trace=True)
        row["step_accuracy"] = step_accuracy(task, row)
        rows.append(row)
    return rows


before = collect(student, development_tasks, Policy())
after = collect(student, development_tasks, Policy(adaptive=True))
print(render_markdown(paired_report(before, after, development=True)))
```

Each list must contain the same unique case IDs. Pairing checks the recorded task hash, category and role, handles shuffled rows, and rejects assisted runs and replayed prefixes. The task hash covers ID, question and facts. The caller must bind the scoring labels, model, permissions and budgets to the same protocol.

## Reading the report

- **Exact** measures the final answer. **Grounded** additionally requires each annotated lookup. **Verified** requires the observable tool milestones to be complete, including any required calculation. A matching answer without evidence can raise the exact score while verified success stays flat.
- **Retained**, **gained** and **lost** describe individual pairs. When a development case changes, its exact and verified deltas are +1 for a gain, −1 for a loss or zero for a tie. Diagnostics appear in baseline then candidate order.
- **Invalid rate** divides all invalid generations by all attempted actions. Rejected calls and invalid executions have separate counts. A retry is the action immediately after an error.
- **Cost per success** divides all tokens or elapsed episode seconds, including failures, by the number of verified successes. Tokens per completion also counts incomplete attempts in the numerator. A missing denominator gives JSON `null` and Markdown `n/a`.
- **Diagnostics** count affected episodes once per label. Labels can overlap. A parse failure, invalid tool or bad argument also counts as an invalid generation. Context loss indicates a previously included history item dropped from a prompt. Premature termination includes incomplete runs and answers submitted with required evidence missing. A wrong answer after a successful tool observation suggests checking how the observation was used. This flag alone cannot identify the cause.

## Sharing

Use `paired_report(before, after)` for aggregate JSON. It excludes identifiers, categories, generated text and free-form diagnostics. Use `development=True` only with trusted development cases. The SDK cannot infer a split from bare episode lists. Never enable case details for frozen or unrelated suites. Inspect aggregates for small groups before sharing. This report makes no deployment decision.
