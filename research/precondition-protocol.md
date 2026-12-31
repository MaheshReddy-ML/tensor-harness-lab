# Independent pack check for tool preconditions

In an [earlier development study](../docs/action-study.md), tool preconditions
and normalized observations each verified seven answers versus six for
adaptive B. Preconditions also caused more invalid actions. The
[six-policy study](tool-results.md) included this arm as a control and lost
its dense test receipt. Ask a separate question on entirely new cases.
Does the precondition reminder alone improve the ordinary adaptive policy
on both models while protecting its previous successes?

## Fixed before generation

Use the [generator](precondition_pack.py) and [runtime and model lock](precondition-lock.json).
The coding assistant wrote 32 synthetic families, with two examples per
family and opposite policy order within each pair. Each of the validation
and test sets has six direct reads, six linked reads, six calculations and
six calculations after lookup. Keep eight development and eight unrelated
cases. Exclude the earlier 108 repair, 36 smoke, 44 private finish study
and 72 compact-history cases by ID, family and numeric-template similarity.
The check cannot rule out semantic similarity.

Compare adaptive B with the same policy plus `preconditions=true`. This
reminds the student to check arguments, use known keys and avoid duplicate
actions. The controller, tool permissions, evaluator and model remain
fixed. Use both local MLX snapshots with thinking off, greedy decoding, no
teacher or edits, no external retries and no test-time selection. Alternate
which arm runs first as in the shipped pack workflow. No warm-up calls.
Each model has 128 episodes of at most eight steps each, 128 generated
tokens per step, context 2,048, total 8,192 tokens per episode, 60 seconds
per episode, 1,800 seconds per pack and the existing 8 GiB allocator limit.
Do not retry a failed test. A missing completion record precludes a claim.

## Decision

The [shipped check](../docs/packs.md#check-for-improvement) must pass on
each model independently. Require verified gains on both validation and
test, preserve exact, verified, grounded and completed cases throughout
and reject new timeouts and any case-level increases in invalid attempts
or retries. Preserve all existing resource limits and unrelated answers.
Report all failures and paired family sign tests. The family tests are
descriptive, with no pooled significance claim. This comparison isolates
a single setting against B. Even a pass would require separate confirmation
against the other controls before adoption.

## Reproduction

Build the wheel from the pre-inference revision. Use a fresh MLX environment
with the locked versions and a fresh private WORK directory. MODEL below
is set from the corresponding DENSE or PACKED snapshot. Each run saves only
to a new directory. A refusal by the evaluator exits with 1 and produces a
decision. Stop on any other nonzero status.

```sh
set -eu
umask 077
python research/precondition_pack.py "$WORK/tasks.json"
thlab --no-animation pack validate "$WORK/tasks.json"
for tag in dense packed; do
  MODEL="$DENSE"
  if [ "$tag" = packed ]; then MODEL="$PACKED"; fi
  thlab --no-animation pack run "$WORK/tasks.json" --out "$WORK/$tag" \
    --model "$MODEL" --timeout 1800 > "$WORK/$tag-run.json"
  thlab --no-animation pack report "$WORK/$tag" > "$WORK/$tag-report.json"
  thlab --no-animation pack check "$WORK/$tag" > "$WORK/$tag-check.json" || test "$?" = 1
done
python research/audit_preconditions.py "$WORK" > "$WORK/results.json"
```

Keep episodes, prompts, answers and identifiers local. The audit checks
the original pack, both seals, the measured model fingerprints, costs and
episode identities. Compare the aggregate decisions with the corresponding
CLI outputs. Timing and receipt hashes will vary on another run.
