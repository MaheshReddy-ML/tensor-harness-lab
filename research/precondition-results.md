# Tool preconditions improved test answers and failed the reliability checks

**Keep adaptive B.** Both models finished the new comparison. A reminder to
check arguments, use listed keys and avoid repeating actions raised verified
test answers from 2 to 6 on Qwen2.5 and from 5 to 10 on Qwen3. Neither model
lost a verified test answer. Both introduced more invalid attempts and retries
on individual test cases.

[Protocol](precondition-protocol.md) · [Study lock](precondition-lock.json) ·
[Aggregate checks](precondition-results.json) · [Offline audit](audit_preconditions.py)

## Paired outcomes

Read each arrow from adaptive B to B with preconditions. Development and
regression have eight cases each, validation and test 24 each. Gains and
losses refer to verified answers. Invalid counts include rejected attempts.

| Model and split | Exact | Verified | Gained / lost | Invalid | Retries | Tokens |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 development | 2 → 2 | 2 → 2 | 0 / 0 | 7 → 4 | 7 → 4 | 5,462 → 4,588 |
| Qwen2.5 validation | 5 → 5 | 5 → 5 | 0 / 0 | 22 → 23 | 18 → 21 | 16,342 → 15,307 |
| Qwen2.5 regression | 1 → 2 | 1 → 2 | 1 / 0 | 14 → 14 | 14 → 14 | 4,583 → 4,780 |
| Qwen2.5 test | 2 → 6 | 2 → 6 | 4 / 0 | 9 → 9 | 9 → 9 | 13,481 → 14,483 |
| Qwen3 development | 1 → 2 | 1 → 2 | 2 / 1 | 6 → 6 | 4 → 4 | 4,331 → 5,061 |
| Qwen3 validation | 7 → 9 | 4 → 9 | 5 / 0 | 11 → 6 | 10 → 6 | 10,512 → 12,029 |
| Qwen3 regression | 4 → 4 | 4 → 4 | 1 / 1 | 1 → 1 | 1 → 1 | 1,829 → 2,507 |
| Qwen3 test | 6 → 11 | 5 → 10 | 5 / 0 | 6 → 3 | 6 → 3 | 8,790 → 11,625 |

- Qwen2.5 showed no verified gain on validation. On test the pooled count
  stayed at nine retries, but two cases needed more attempts.
- Qwen3 lost one verified development answer and one unrelated success.
  Test retries halved overall while one case worsened. The candidate used
  1.32 times B's test tokens, above the 1.25 limit.
- No episode timed out or executed an invalid call. Each model's test
  comparison had a two-sided family sign p-value of 0.125. These small,
  synthetic sets provide no conclusive evidence of general improvement.

## Reproduction

Commit `7b98f14` froze the tasks, code, models and decision. The coding
assistant authored 32 new synthetic families and ran the installed CLI
without a teacher. Both models used the same 64 questions, disjoint from
260 earlier tool tasks under the ID, family and numeric-template checks.
No question from the interrupted [compact-history study](tool-results.md)
was rerun. This study tests a different intervention.

The dense model used 403 actions and 79,026 tokens across 128 episodes.
The packed model used 303 actions and 56,684 tokens across 128 episodes.
Peak MLX allocations were 3.14 and 1.22 GiB respectively. Each run's
offline report matched the original output. Both checks returned `fail`.
The independent read of each completion record reproduced every published
decision. These data are reserved for evaluation. Keep the reminder opt-in.
