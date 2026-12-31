# Does asking for sources first improve supported answers?

The previous [prompt comparison](independent-results.md) found exact answers
without the necessary citations. Test one change to the short example. Ask for
the minimal supporting ID list first, followed by the answer, within one JSON
response. Compare with the original instruction, explicit JSON instruction
and short answer-first example. Keep all four strings, snapshots, code hashes
and inputs fixed in [the lock](selection-lock.json). This compares a prompt as
a whole. Key order does not establish how the model reasoned.

## Data before generation

Use the [same licensed source revisions](independent-protocol.md), excluding
the previous 136 cases. Keep all passages, answers and individual outputs
private. The [selector](prepare_selection.py) uses a separate SHA-256 ordering
and checks overlap against the previous study before inference.

- Select 60 unused [HotpotQA](https://hotpotqa.github.io/) distractor questions.
  Use the [original crowd annotations](https://aclanthology.org/D18-1259/) for
  two supporting sentences in distinct articles. Check the indices and literal
  text, include one distractor, and balance its position within type and split.
  Exclude previous HotpotQA article titles, all SQuAD titles, repeated normalized
  titles, and previous or repeated two-word HotpotQA openings. Use six bridge
  and six yes/no comparisons for dev, 12 of each for validation and 12 of each
  for test. The student receives no supporting labels, counts or gold source IDs.
- Use 12 unrelated [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/)
  extractions from unused articles with at least three agreeing annotations
  and 12 unused [GSM8K](https://github.com/openai/grade-school-math) problems
  with four or five annotated calculations. Omit solutions. Check article,
  question, answer and passage mappings against the source files.
- HotpotQA and SQuAD use CC BY-SA 4.0. GSM8K uses the
  [MIT license](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/LICENSE).
  This uses the original human annotations with programmatic reconciliation.
  There is no new human adjudication. Short, filtered public examples can
  have annotation errors or prior training exposure. This is a local screen.

## Frozen run

Use the Qwen2.5-1.5B BF16 snapshot followed by Qwen3-1.7B MLX 4-bit. Keep
thinking disabled. Sort cases by the hash of `selection-order-v1/` and
case ID. Rotate arm order within split and task type. Each protected group
uses each order equally often. Check all final input lengths with a capture
adapter before generation. Require unchanged passages and no context actions.
Keep the previous lexical harness and generation cap of 80. One warm-up and
336 greedy replies per model. No retries, teachers, edits or tuning on results.
Per model allow 337 calls, 345,088 logical tokens, 1,800 wall seconds and
8 GiB peak MLX allocation. Stop if fingerprint, context or telemetry checks fail.
Include rendering in elapsed response costs. Report warm-up tokens separately.

## Analysis

Apply the unchanged raw and opt-in rendered graders to each reply. Record
trimmed exact, strictly verified, invalid, complete retained support, extra,
duplicate, missing, unknown and unreadable source lists as distinct outcomes.
Report key order as a descriptive check. A wrong answer can cite all required
documents. Do not substitute source counts for verified answers.

For each model and *each* comparator require strictly more verified answers on
both validation and test in both views. Across every protected split and task
type veto any lost exact, verified or complete-support success, new invalid
output, new extra citation, or total tokens, total seconds or maximum peak
above 1.25 times the comparator. Retention alone is sufficient on regression.
Compute paired changes per answer and descriptive two-sided exact sign tests
on non-tied family totals. Many contrasts and small groups limit inference.
Do not pool away losses. A passing result only justifies further review.

## Reproduce privately

From the locked commit and MLX environment, set SOURCE to the directory of
[prepared source files](independent-protocol.md), PREVIOUS to the prior
cases.json, and WORK to an empty private directory. Use the same Python and
package versions as the lock. Default collection only builds prompts. The
explicit flag performs local generation once, in a fresh per-model directory.
Do not repeat a failed holdout to select a new intervention.

```sh
python research/prepare_selection.py "$SOURCE" "$PREVIOUS" "$WORK/cases.json"
python research/selection_study.py "$WORK" dense "$DENSE"
python research/selection_study.py "$WORK" packed "$PACKED"
python research/selection_study.py "$WORK" dense "$DENSE" --collect
python research/selection_study.py "$WORK" packed "$PACKED" --collect
python research/compare_selection.py "$WORK" > "$WORK/results.json"
thlab evidence replay "$WORK/cases.json" "$WORK/dense/dense-source_first-replies.json" --sources --format text
```

Timing and capture digests vary by run. Keep the local receipts with the
original files. The comparison command checks file bindings before scoring.
