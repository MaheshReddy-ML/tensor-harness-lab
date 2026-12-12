# Development follow-up on action failures

These are development diagnostics for [issue 22](https://github.com/MaheshReddy-ML/tensor-harness-lab/issues/22) and [issue 24](https://github.com/MaheshReddy-ML/tensor-harness-lab/issues/24). No historical test row was used. All comparisons keep the original weights, greedy decoding, 128 tokens per action and at most eight steps. The experiments used local MLX on an Apple M5. They did not use a teacher during inference.

## Which change introduced calculator errors?

Use Qwen2.5-1.5B-Instruct BF16 at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. On the v1.2.0 evaluator, start from the adaptive policy B and change one option at a time. C is the original proposal combining the schema, observation normalization, feedback and preconditions. All 27 development cases were paired. Gains and losses refer to exact answers relative to B.

| Configuration | Exact | Verified | Completed | Invalid / attempts | Retries | Gains / losses |
|---|---:|---:|---:|---:|---:|---:|
| B | 10 | 6 | 25 | 14/77 | 12 | 0/0 |
| C | 8 | 5 | 26 | 93/138 | 92 | 4/6 |
| Schema only | 8 | 5 | 26 | 70/116 | 69 | 3/5 |
| Observation normalization only | 11 | 7 | 24 | 14/75 | 11 | 1/0 |
| Feedback only | 10 | 6 | 25 | 16/79 | 14 | 0/0 |
| Preconditions only | 10 | 7 | 26 | 18/78 | 17 | 3/3 |
| One retry | 10 | 6 | 22 | 11/71 | 6 | 0/0 |

The alternate schema alone reproduced the major failure. Both that arm and C emitted 15 actions with an observation field and 19 calculator attempts with a noninteger operand. B and observation normalization alone had zero of each. These counts can overlap with other schema errors. Observation normalization gained one answer but lost a completion and increased invalid rate. Limiting retries cut the number of retries in half at the cost of three completions. None of these changes qualified for promotion.

## Retry guidance after a misplaced answer

The patch includes an opt-in `RepairPolicy(adaptive=True, finish_feedback=True)`. It leaves generation alone until an attempted lookup or calculation contains an answer field, fails validation and the existing policy already requests a final answer. The prompt then names the finish action and requests a string answer. The harness never copies, coerces or executes the rejected value. All failed generations still count. A teacher may propose this option in the policy object.

The first exploratory retry variant omitted rejected fields from history and made performance worse. A second variant gave finish guidance after any rejection when the system requested a final answer. It lost a previously completed case. The narrower condition preserved every previously correct, grounded, verified and completed development case. Neither earlier variant ships. Reproduction uses the same 27 development cases and the 1.2.1 evaluator.

| Variant | Exact | Verified | Completed | Invalid / attempts | Retries | Total tokens |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive control | 10 | 6 | 25 | 14/77 | 12 | 14,610 |
| Omit rejected fields | 10 | 6 | 24 | 19/83 | 16 | 15,793 |
| Broad finish guidance | 11 | 6 | 26 | 13/77 | 12 | 14,833 |
| Misplaced answer only | 11 | 6 | 27 | 9/74 | 9 | 13,746 |

The single extra exact answer lacked the required evidence. Verified count stayed at six. The paired exact result had one gain, zero losses and a two-sided McNemar p-value of 1.0. Multiple designs were explored on these cases. The [new paired confirmation](../research/finish-results.md) failed the retry and verified gain thresholds. Keep this option off by default.

## Qwen3 chat formatting

Use Qwen3-1.7B-MLX-4bit at `21457c6f51ed54a7c16e988c0844db973815c137`. Its tokenizer template ignored the disabled thinking flag and ended at the bare assistant header. All four first responses under B exhausted 128 tokens before the thinking block ended. A 384-token diagnostic allowed two blocks to finish with JSON following them. The other two still hit the limit. The validator never strips model prose to execute embedded JSON.

For non-thinking Qwen3 only, the adapter now supplies an empty thinking block after a bare assistant header. It leaves completed templates and explicit thinking mode alone. Repeating the four-case transfer check with the original 128-token cap gave the following results.

| Policy | Original completions | Updated completions | Updated exact | Updated invalid / attempts |
|---|---:|---:|---:|---:|
| A | 0/4 | 3/4 | 3/4 | 0/9 |
| B | 0/4 | 3/4 | 2/4 | 3/11 |
| C | 0/4 | 2/4 | 2/4 | 9/15 |

The old runs produced 36 invalid generations, 32 at the cap. The updated runs had zero cap hits. The remaining failures included wrong arguments and malformed JSON. No invalid tool action executed. These four shared cases test compatibility and are too few to support general claims about reasoning.

## Reproduction and interpretation

For the first table, check out v1.2.0 and use the locked environment in the [repair guide](repair.md). Call `run_task(student, task, policy, trace=True)` on `repair_tasks.tasks("dev")`. Use `Policy(adaptive=True)` for B and `RepairPolicy(adaptive=True, **options)` for each intervention. Set just one of `schema`, `normalize`, `feedback`, `preconditions` to true or set `retry_limit=1`. Add `episodes.step_accuracy(task, row)` as the step_accuracy field and use `repair_stats.summarize` and `repair_stats.compare`. For Qwen3 use `thlab repair transfer MODEL NEW_RUN --source STUDY` with the sealed original example proposal and separate output directories for each version.

The follow-up changes are exploratory. Each of nine families supplies three cases. Results may depend on model revision and prompt order. Use independent, newly locked data for any future claim of improvement. No policy or weight edit was promoted.
