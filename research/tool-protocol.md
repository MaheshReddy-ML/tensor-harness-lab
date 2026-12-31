# Does removing model summaries from tool history help?

Test one change to adaptive B. Omit previous summaries when building the next
prompt while retaining structured actions, arguments, observations and error
flags. This could prevent a mistaken summary from steering the next action
or discard a useful plan. It can affect the student only after the first step.

## Design frozen before inference

Use [this generated pack](tool_tasks.py) and [lock](tool-lock.json). The
coding assistant prepared 24 synthetic question families, with three instances
per family. The development and unrelated splits contain 12 cases each.
Validation and test contain 24 each, evenly divided between direct reads,
linked lookups, arithmetic and reading before a calculation. Use the normal
pack preflight and compare family names, IDs and question templates with the
108 repair and 36 smoke cases. The local preflight additionally checks the
44 private cases from the [previous confirmation](finish-protocol.md).
The 72 cases are new to this study. Repeated structures and small sample sizes
limit generalization. There is no claim of independent human annotation.

On Qwen2.5-1.5B BF16 and Qwen3-1.7B MLX 4-bit, compare the same six policies
on every case. Use standard ReAct, adaptive B, B with misplaced-answer
guidance, B with normalized observations, B with tool preconditions, and B
with compact history. The last arm is the sole candidate. Guidance reduced
invalid actions in [earlier development](../docs/action-study.md). Normalization
and preconditions tied for most verified development successes in that ablation.
Rotate execution order by case within each split so each policy occupies every
position equally often. Keep all arms, questions and criteria fixed throughout.
Use one unscored warm-up per model, no teacher, edits, assisted prefixes,
inference retries outside the policy, test-time selection or early pruning.

All arms have the same eight steps, 2,048 context tokens, 128 generated tokens
per action, 8,192 total tokens and existing 60-second episode deadline. Per
model cap the run at 432 episodes, 3,457 generation calls, 3,539,456 tokens,
5,400 wall seconds and 8 GiB MLX peak. Check the original model fingerprint
before and after. Save each result privately. A missing completion record
cannot qualify. No repeat on protected failures.

## Decisions

Use the unmodified grader. A verified episode requires an exact answer, every
required read and the required calculation, if any. For every model and every
control apply the [repair gates](../docs/repair.md) independently on each
split. Demand a strict verified gain on development, validation and test.
Preserve exact, grounded, completed and verified cases everywhere. Keep all
invalid generations, rejected calls and retries in the counts, including
malformed output. Do not execute invalid calls. When a comparator had errors,
require strictly lower pooled invalid rate and retry count on non-regression
splits where the respective measure was nonzero. Preserve unrelated outcomes.
Limit each split to 1.25 times each control's tokens, seconds and peak.

Also veto increases in invalid attempts or retries on any one paired case,
new timeouts, and increased repeated tool rejections. A repeated rejection
is the same parsed lookup or calculation with the same arguments immediately
after its rejection. It is an observable subset of unproductive retries.
Compare entire prompt-hash sequences to verify exposure. Report verified
counts by family, paired gains and losses, and a descriptive two-sided exact
sign test over non-tied family changes. A net improvement cannot erase a
failed guard. Even a pass needs independent review. Model defaults stay put.

## Reproduction

Use the Python and package versions, pinned local models and source commit
from the lock and result record. Set WORK to a fresh private directory outside
Git. The study needs MLX on Apple Silicon. Use a wall-time supervisor for long
native calls. The analysis reads only the completed captures and task pack.

```sh
python research/tool_tasks.py "$WORK/tasks.json"
thlab pack validate "$WORK/tasks.json"
python research/tool_study.py "$WORK" dense "$DENSE"
python research/tool_study.py "$WORK" packed "$PACKED"
python research/compare_tools.py "$WORK" > "$WORK/results.json"
```

A separate two-arm run of the generated pack through the ordinary CLI will
compare B with compact history only. It is unnecessary for reproducing the
six-arm analysis. Local timing and capture digests vary by run.
