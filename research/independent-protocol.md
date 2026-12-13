# Can citation gains survive a change of data and model?

This replication follows the [short-answer study](shape-results.md). The question is whether a formatting change recovers verified answers without losing a single earlier success. Keep the three prior controls, the existing optional renderer and the original grader. Freeze this protocol, the [input and runtime hashes](independent-lock.json), [selection](prepare_independent.py) and [paired analysis](compare_independent.py) before generating validation, test or regression replies. This study makes no change to the shipped model, policy, tool use or default renderer.

## Scope and provenance

The operator approved local processing of openly licensed data and release of the method, hashes and aggregates. Keep examples, model replies, per-case scores, source IDs and local paths out of the repository. The three sources contain human-authored tasks outside this project. They may occur in a model's training corpus. Both reading sources draw on Wikipedia, and the subsets are shorter and cleaner than their parent benchmarks.

| Source | Local input and transformation | Role |
|---|---|---|
| Rajpurkar et al., [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/), CC BY-SA 4.0 | [Development JSON](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json) as `squad.json`. Require at least three matching answer annotations including start offsets. Add one other passage from the same article without the answer string. | 56 extraction questions, paired by article |
| Yang et al., [HotpotQA](https://hotpotqa.github.io/), CC BY-SA 4.0 | [Distractor validation Parquet](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor) as `hotpot.parquet`. Retain two distinct annotated articles and one distractor. Check both sentence indices. Require a literal bridge answer in a supporting sentence or a yes/no comparison. | 56 questions in pairs by task type and first two words, half of each type per split |
| Cobbe et al., [GSM8K](https://github.com/openai/grade-school-math), MIT | [Test JSONL](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl) as `gsm.jsonl`. Supply the story as a document and ask the final question. Grade against the final numeric label. Withhold solutions. | 24 arithmetic regression cases, grouped by two or three annotated calculations |

Use a private directory outside the checkout. With the pinned Parquet file there, convert it in source order with PyArrow 26.0.1 in a separate environment. No extra runtime dependency is required by the framework.

```python
import json
import pyarrow.parquet as pq

with open("hotpot.jsonl", "x", encoding="utf-8", newline="\n") as out:
    for batch in pq.ParquetFile("hotpot.parquet").iter_batches(batch_size=128):
        for record in batch.to_pylist():
            out.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
```

Run `python research/prepare_independent.py "$PRIVATE" "$PRIVATE/cases.json"` from the checkout on a Unix system. The selector verifies the three input digests, ranks by SHA-256 with the prefix `thlab-independent-v1/`, filters for short passages and allocates whole groups. It reserves SQuAD titles before HotpotQA selection, excludes reused articles and balances distractor positions before inference. Both reading sources contribute eight development cases, 24 validation and 24 test cases each. Each 24-case block has an equal number of distractors in every possible slot. No example value in the short prompt is a target answer or a document ID.

Reconcile all labels and supplied supporting text against the original annotations. Run [dataset preflight](../docs/evidence.md), check title separation across reading splits and compare normalized questions with the 196 available prior questions. These screens cannot exclude semantic overlap or guarantee annotation quality. This is a controlled sample of 136 tasks in 58 groups. It cannot estimate performance on the complete benchmarks.

## Pilot and locked collection

The dense model saw only the 16 development cases during selection. On those cases, the original prompt verified 0, the explicit JSON instruction 3 and the short example 6 after optional rendering. A new schema-only instruction verified 0 and produced 11 invalid replies. It failed the pilot rule in the lock. Drop that proposal before confirmation. Reuse the 48 incumbent development replies. Keep development scores out of all subsequent decisions.

Use local Qwen2.5-1.5B-Instruct BF16 followed by Qwen3-1.7B-MLX-4bit, thinking disabled, greedy decoding and an 8 GiB MLX limit. Warm up each process on an unrelated prompt. Order fresh cases by SHA-256 of `independent-schedule-v1/` followed by case ID. Rotate the three prompts cyclically within each source and split, starting with the default, instruction and short example. Every held-out block of 24 cases uses each order eight times. One call per case and prompt, no retries, teacher, edits or tool actions. The student receives only the instruction, question and documents. Use lexical retention, budget 1,024, document cap 320 and generation cap 80. Stop on passage loss, extra actions, budget or memory violation, or changed checkpoint fingerprint. Save complete cases locally before proceeding.

Use `answer_with_context(..., include_final_tokens=True)` and measure wall time before and after `render_citations` on that same reply. The dense pilot only has time through rendering. Count input plus reported output tokens. Re-encoding a reply at the cap cannot establish why it ended. Record 408 replies per model across the three controls. The 16 discarded pilot replies are separate. No tuning, relabeling or rerunning held-out failures.

## Paired decisions

Use exact trimmed, case-sensitive string or integer answers from parsed objects. Count an invalid reply when the existing citation format and visible-ID check fails. Verification also requires the complete annotated source set, no duplicates and every labeled excerpt in the retained context. These are literal checks. Entailment and arithmetic reasoning are outside their scope.

1. Compare the rendered short example with **each** rendered control and the explicit instruction with the rendered default. Require strictly more verified answers on both validation and test for **each model**. On each held-out split and each source within it, veto any lost exact or verified answer, any newly invalid reply or a total token or elapsed time ratio over 1.25.
2. Compare rendering with the original raw reply separately for all three prompts. Require the same quality and time checks across both models and no extra tokens or calls. This measures a formatting effect on the same generation. A failure retains opt-in use only.
3. Report retained, gained and lost cases. For descriptive uncertainty, sum paired changes within each family and apply a two-sided exact binomial sign test to non-tied families, returning 1 if all tie. Report family counts and individual losses even when they cancel. The grouped samples are small and comparisons are multiple. No significance-based selection or pooled override.
4. Compare batch replay with the 1.6.0 individual APIs for every raw and rendered grade. A disagreement blocks release of the replay feature. A prompt failing any guard remains excluded, even if it wins overall. A pass would support a new opt-in study only.

Recompute with `python research/compare_independent.py "$PRIVATE"`. The directory holds `cases.json` and, for each model and arm in the lock, `MODEL-ARM-replies.json` in the [offline replay format](../docs/evidence.md) and `MODEL-ARM-costs.json`. Each cost file binds `sha256`, `model` and `arm` to `rows` keyed by case ID. Each row records `input`, `output`, `calls`, peak GiB in `peak`, `raw_seconds` and total `seconds`. Actual times depend on the machine.
