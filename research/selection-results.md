# Listing sources first did not protect verified answers

**Keep the current instruction and renderer settings.** The new prompt failed
the paired checks on both students. On Qwen3, it lost all three verified test
answers from the short example. On Qwen2.5, rendering recovered two test
answers, but the new prompt lost the one success from the short example and
verified no raw test answers.

[Protocol](selection-protocol.md) · [Pre-inference commit](https://github.com/MaheshReddy-ML/tensor-harness-lab/commit/90f4b80add6052ef2072146f9e1bdee7f2a673d7) · [Lock](selection-lock.json) · [All counts, paired losses and vetoes](selection-results.json) · [Replay privately](../docs/evidence.md#measure-source-selection)

## Verified responses

Each cell gives **raw / rendered** verified counts on the same 24 questions.
The first three columns are existing controls. Each model saw 12 development
cases in addition to the three blocks below. Development outcomes were
excluded from all decisions.

| Student | Split | Original | Explicit JSON | Short example | Sources first |
|---|---|---:|---:|---:|---:|
| Qwen2.5 1.5B | Validation | 0 / 0 | 0 / 0 | 2 / 2 | 1 / 1 |
| Qwen2.5 1.5B | Test | 0 / 0 | 0 / 0 | 1 / 1 | 0 / 2 |
| Qwen2.5 1.5B | Regression | 0 / 1 | 0 / 4 | 4 / 4 | 3 / 4 |
| Qwen3 1.7B | Validation | 0 / 0 | 0 / 0 | 1 / 1 | 1 / 1 |
| Qwen3 1.7B | Test | 0 / 0 | 0 / 0 | 3 / 3 | 0 / 0 |
| Qwen3 1.7B | Regression | 1 / 1 | 4 / 4 | 6 / 6 | 2 / 2 |

## Where source selection and answering diverged

Each arrow goes from the short example to the source-first prompt after the
same optional rendering. Complete means exactly the annotated IDs, each
once, with every required excerpt retained. Extra means at least one ID beyond
the required set. Invalid measures the ordinary response format and visible-ID
check. Columns may overlap.

| Student | Split | Exact | Complete | Extra | Invalid | Verified gained / lost |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5 | Validation | 5 → 5 | 5 → 8 | 15 → 15 | 0 → 1 | 0 / 1 |
| Qwen2.5 | Test | 5 → 6 | 5 → 6 | 14 → 16 | 0 → 1 | 2 / 1 |
| Qwen2.5 | Regression | 6 → 6 | 16 → 10 | 4 → 6 | 4 → 8 | 2 / 2 |
| Qwen3 | Validation | 4 → 4 | 1 → 4 | 4 → 2 | 1 → 0 | 1 / 1 |
| Qwen3 | Test | 9 → 7 | 3 → 1 | 5 → 7 | 0 → 1 | 0 / 3 |
| Qwen3 | Regression | 6 → 7 | 12 → 4 | 12 → 20 | 12 → 20 | 0 / 4 |

Qwen2.5 lost one validation comparison answer. On test it exchanged one
comparison success for another and gained a bridge answer. Its reading
regression gains and losses cancelled. Qwen3 exchanged comparison successes
on validation, lost three comparisons on test and lost four unrelated reading
answers. Neither model verified an arithmetic regression case under either
of these two prompts. These are descriptive differences. The two-sided
family sign tests for the rendered test comparison gave 1.0 and 0.25
respectively. The small groups cannot support a population-level claim.

Qwen3 produced a strict object with citations first and an answer key on all
48 validation and test questions under the new instruction. Qwen2.5 did so
on eight. The corresponding short-example count was zero for each. This
measures output order only. It cannot identify internal reasoning order.

## Reproduction and boundaries

All 672 planned inputs retained every document. There were 674 calls including
two warm-ups, 240,720 logical tokens, and no breached cost guard. On Apple
Silicon with MLX, Qwen2.5 used 120,574 tokens over 389.68 wall seconds with
3.19 GiB peak allocation. Qwen3 used 120,146 over 145.16 seconds with 1.46 GiB
peak. Timing includes startup and prompt preflight.

The coding assistant implemented the runner, checked the source mappings,
ran both students locally and prepared this analysis. The original datasets
supply the human annotations. No new human review or inference teacher was
used. Public examples may be familiar to the models. Family and overlap
checks do not establish fresh training data. Exclude all 84 cases from
future selection. The [offline report](../docs/evidence.md#measure-source-selection)
can measure the distinction without changing model behavior.
