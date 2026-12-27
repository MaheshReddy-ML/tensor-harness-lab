# Independent evidence study on two small models

**Keep the current instruction and optional renderer.** A short JSON example helped both models on extraction but lost earlier successes. On Qwen3 the example gained six verified test answers over the explicit JSON instruction and lost seven. A net score of −1 hides 13 changes. On the unrelated arithmetic cases, the same switch lost two verified answers and introduced 21 invalid replies.

[Protocol fixed before held-out generation](https://github.com/MaheshReddy-ML/tensor-harness-lab/commit/5e985e625d46af79354d1d84259a4ff77957d96c) · [Method and data sources](independent-protocol.md) · [Hashes](independent-lock.json) · [Full aggregate results](independent-results.json)

## What ran

The 136-case local study contained 16 development, 48 validation and 48 test questions drawn from SQuAD and HotpotQA, plus 24 unrelated arithmetic problems from GSM8K. Development results eliminated a new schema prompt before confirmation. It verified 0 of 16 cases and returned 11 invalid replies. Neither confirmation split was used to select or tune another prompt.

We compared three previously used instructions on Qwen2.5-1.5B-Instruct BF16 and Qwen3-1.7B-MLX-4bit. **Default** is the original instruction, **JSON** requests raw JSON explicitly and **Example** supplies a short answer and citation example. For each model the same 136 cases appeared under all three prompts. The 816 responses include 48 reused Qwen2.5 development responses and exclude the 16 rejected pilot responses. One call each, no teachers, retries, context actions, truncated documents or weight edits. Both checkpoint fingerprints matched before and after.

## Answer quality

Each cell shows **verified before → after rendering / exact after / invalid after**. A verified answer requires a case-sensitive match, the exact annotated citation set and all labeled excerpts in view. An invalid reply fails the citation format or visible-ID check. An exact answer can have invalid citations.

| Model | Split | Cases | Default | JSON | Example |
|---|---|---:|---:|---:|---:|
| Qwen2.5 | validation | 48 | 0 → 1 / 3 / 31 | 0 → 8 / 14 / 4 | 10 → 11 / 20 / 0 |
| Qwen2.5 | test | 48 | 0 → 1 / 10 / 32 | 1 → 9 / 15 / 1 | 14 → 14 / 20 / 1 |
| Qwen2.5 | regression | 24 | 0 → 0 / 0 / 23 | 0 → 1 / 1 / 0 | 0 → 0 / 1 / 4 |
| Qwen3 | validation | 48 | 2 → 4 / 7 / 31 | 6 → 6 / 11 / 11 | 12 → 12 / 15 / 4 |
| Qwen3 | test | 48 | 1 → 3 / 9 / 40 | 13 → 13 / 18 / 12 | 12 → 12 / 19 / 3 |
| Qwen3 | regression | 24 | 0 → 0 / 2 / 24 | 2 → 2 / 2 / 0 | 0 → 0 / 0 / 21 |

### Where the gains occurred

Each test subset has 24 cases. Counts below are verified answers after rendering.

| Model | Test source | Default | JSON | Example |
|---|---|---:|---:|---:|
| Qwen2.5 | SQuAD | 1 | 9 | 12 |
| Qwen2.5 | HotpotQA | 0 | 0 | 2 |
| Qwen3 | SQuAD | 3 | 12 | 11 |
| Qwen3 | HotpotQA | 0 | 1 | 1 |

The example gave six exact answers on Qwen2.5 and seven on Qwen3 for the two-source HotpotQA questions. Just two and one, respectively, passed the full evidence check. With the same prompt, 27 of the 48 Qwen2.5 test replies and 28 of the 48 Qwen3 replies had a valid citation format but the wrong answer. A formatting change alone cannot recover those answers.

## What blocked a change

For the example against each rendered reference, count a **lost** case whenever a previous success becomes a failure. New invalid counts track individual transitions even if the overall invalid count falls. Family signs and two-sided p values describe paired verified changes. See the [analysis code](compare_independent.py) for all comparisons, costs and rejection rules.

| Model | Split | Reference | Gained | Lost | Exact lost | New invalid | Families + / − / tied | p |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 | validation | Default | 10 | 0 | 1 | 0 | 9 / 0 / 15 | 0.003906 |
| Qwen2.5 | validation | JSON | 4 | 1 | 2 | 0 | 4 / 1 / 19 | 0.375 |
| Qwen2.5 | test | Default | 13 | 0 | 1 | 1 | 10 / 0 / 14 | 0.001953 |
| Qwen2.5 | test | JSON | 5 | 0 | 1 | 1 | 5 / 0 / 19 | 0.0625 |
| Qwen2.5 | regression | Default | 0 | 0 | 0 | 0 | 0 / 0 / 2 | 1 |
| Qwen2.5 | regression | JSON | 0 | 1 | 1 | 4 | 0 / 1 / 1 | 1 |
| Qwen3 | validation | Default | 10 | 2 | 2 | 1 | 9 / 1 / 14 | 0.02148 |
| Qwen3 | validation | JSON | 9 | 3 | 5 | 4 | 8 / 2 / 14 | 0.1094 |
| Qwen3 | test | Default | 10 | 1 | 5 | 0 | 8 / 1 / 15 | 0.03906 |
| Qwen3 | test | JSON | 6 | 7 | 10 | 3 | 5 / 5 / 14 | 1 |
| Qwen3 | regression | Default | 0 | 0 | 2 | 0 | 0 / 0 / 2 | 1 |
| Qwen3 | regression | JSON | 0 | 2 | 2 | 21 | 0 / 1 / 1 | 1 |

- **Example.** Qwen2.5 verified 14 test answers against nine with the explicit JSON instruction, but lost an exact answer and introduced one invalid reply. It also lost one verified validation answer and one verified arithmetic answer against that control. Qwen3 lost five exact test answers against the default. It fell behind the stronger JSON control on test.
- **JSON.** Relative to the default, Qwen2.5 gained seven verified validation answers but lost one exact answer and introduced one invalid reply. Qwen3 gained ten verified test answers and lost one exact arithmetic answer. Each loss vetoes the proposal.
- **Rendering.** Across the 720 non-development replies, the existing opt-in renderer recovered 20 verified answers on Qwen2.5 and four on Qwen3, with zero lost verified or exact answers and no new invalid replies. It changed no exact-answer counts and needed no new tokens or calls. It tied on some controls, including the example on both test runs, so it failed the uniform gain requirement. These recoveries are changes in citation formatting on fixed replies.

## Effort and parity

Each entry gives **input plus output tokens / wall seconds** through rendering. The measurements exclude loading, warm-up and scoring. No time or token ratio exceeded the 1.25 rejection threshold in the locked comparisons. Times were measured on one Apple M5 with 16 GiB and may differ on other machines.

| Model | Split | Cases | Default | JSON | Example |
|---|---|---:|---:|---:|---:|
| Qwen2.5 | validation | 48 | 19,027 / 94.55 | 18,214 / 53.51 | 17,570 / 29.76 |
| Qwen2.5 | test | 48 | 19,002 / 89.65 | 18,262 / 49.99 | 17,728 / 30.11 |
| Qwen2.5 | regression | 24 | 4,245 / 50.01 | 3,543 / 22.40 | 3,445 / 16.03 |
| Qwen3 | validation | 48 | 18,707 / 33.48 | 17,906 / 18.97 | 17,617 / 13.40 |
| Qwen3 | test | 48 | 19,167 / 36.16 | 17,977 / 18.00 | 17,748 / 13.18 |
| Qwen3 | regression | 24 | 4,202 / 18.38 | 3,378 / 6.85 | 3,375 / 5.58 |

Reported output tokens reached the 80-token cap on 70 of 120 non-development default calls for Qwen2.5 and 53 for Qwen3. With the example the corresponding counts were one and zero. A cap observation alone cannot identify the cause of a malformed reply. Retain the current budget.

The [offline evidence workflow](../docs/evidence.md#replay-saved-replies) matched 1,632 individual raw and rendered checks using the published 1.6.0 grader on the same six local captures. The installed CLI returned the same split aggregates. Replay changed no input bytes or timestamps and made no model calls.

## Limits and next decision

This is a selected subset of public, human-authored questions. It does not establish unseen pretraining, broad reasoning improvement or performance on the original full benchmarks. Labels were checked against source annotations. Exact matching misses valid paraphrases, evidence sets may omit alternatives, and a literal excerpt cannot establish entailment. Sign tests are descriptive, with no adjustment for multiple comparisons. Only two arithmetic groups were available. The model family, template and quantization differ together, so differences between models cannot be attributed to quantization.

A useful next test would separate source selection from answer correctness on fresh two-source families. Require gains over both controls, preserve earlier successes and include unrelated tasks. Keep these cases sealed against further tuning.
