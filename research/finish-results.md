# Does misplaced-answer feedback transfer?

**Retain adaptive B.** The hint changed one confirmation trajectory. It yielded an extra completed but incorrect answer. The invalid rate fell from 4/96 to 3/96, yet both arms took three retries and verified six answers. The unrelated suite tied. F failed the predeclared gates and remains disabled by default. No new student checkpoint was promoted.

The [protocol](finish-protocol.md) and [lock](finish-lock.json) were pushed at [6267dee](https://github.com/MaheshReddy-ML/tensor-harness-lab/commit/6267dee) before opening the new results. This is a single teacher-free comparison on a local Apple M5 with Python 3.14.6, MLX 0.32.5 and mlx-lm 0.31.3. The model was Qwen2.5-1.5B-Instruct BF16 at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. We loaded the checkpoint once, verified its fingerprint before and after the run and made no weight writes. Each episode had the same eight-step, 128-token generation and 8,192-token total limits. The MLX allocation limit was 8 GiB.

## Previous evidence

The archived 1.2.0 study remains unchanged. Its saved final aggregates give standard, adaptive and rejected repair exact counts of 3, 9 and 4 out of 27, verified counts of 3, 5 and 4, invalid attempts of 32, 21 and 83, retries of 24, 21 and 82, and token totals of 17,593, 16,654 and 33,883. Episode time summed to 74.49, 86.53 and 125.99 seconds. The deployed choice was adaptive B. We did not use those final episodes to select the new flag.

The original [development ablation](../docs/action-study.md) used the same checkpoint and empty tensor maps. B and optional F retained the same six verified successes. F gained one exact answer with one of four required evidence milestones and terminated prematurely. Both had six cases with retries. F recovered one exact answer after an error, B recovered none.

## Matched results

| Split | Arm | Exact | Verified | Completed | Invalid / attempts | Rate | Rejected tools | Retries | Recovered / error cases |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| development | B | 10 | 6 | 25 | 14/77 | 18.2% | 14 | 12 | 0/6 |
| development | F | 11 | 6 | 27 | 9/74 | 12.2% | 9 | 9 | 1/6 |
| confirmation | B | 10 | 6 | 31 | 4/96 | 4.2% | 1 | 3 | 0/1 |
| confirmation | F | 10 | 6 | 32 | 3/96 | 3.1% | 1 | 3 | 0/1 |
| unrelated | B | 7 | 7 | 12 | 12/24 | 50.0% | 11 | 12 | 5/5 |
| unrelated | F | 7 | 7 | 12 | 12/24 | 50.0% | 11 | 12 | 5/5 |

No invalid action executed. Rejected tool counts include attempted tool names that failed validation. Invalid generations also include malformed output and rejected finishes.

| Split | Arm | Tokens | Per completion | Per verified | Seconds | Peak GiB | Non-generation time |
|---|---|---:|---:|---:|---:|---:|---:|
| development | B | 14,610 | 584.4 | 2435.0 | 69.70 | 3.09 | 0.06% |
| development | F | 13,746 | 509.1 | 2291.0 | 64.54 | 3.09 | 0.07% |
| confirmation | B | 17,195 | 554.7 | 2865.8 | 89.58 | 3.12 | 0.06% |
| confirmation | F | 17,194 | 537.3 | 2865.7 | 89.01 | 3.13 | 0.06% |
| unrelated | B | 3,680 | 306.7 | 525.7 | 16.83 | 3.05 | 0.07% |
| unrelated | F | 3,680 | 306.7 | 525.7 | 16.96 | 3.05 | 0.06% |

Non-generation time is the share of episode wall time outside the adapter generation timer. It includes prompt processing and trace checks and excludes model loading, final scoring, persistence and reporting. Peak memory is the maximum MLX allocator reading, separate from process RSS. Times have one observation per episode.

## Paired outcomes

Development retained 6 verified successes and gained 0 with 0 lost. Exact gains and losses were 1 and 0. The verified paired change has a 95% Hoeffding interval of [-52.3, 52.3] percentage points and two-sided exact McNemar p = 1.000. Paired prompts differed on 4 cases. 2 families changed on at least one outcome or cost count.

Confirmation retained 6 verified successes and gained 0 with 0 lost. Exact gains and losses were 0 and 0. The verified paired change has a 95% Hoeffding interval of [-48.0, 48.0] percentage points and two-sided exact McNemar p = 1.000. Paired prompts differed on one case. One family changed on at least one outcome or cost count.

The number of retries did not decrease and verified successes did not increase.

Unrelated retained 7 verified successes and gained 0 with 0 lost. Exact gains and losses were 0 and 0. The verified paired change has a 95% Hoeffding interval of [-78.4, 78.4] percentage points and two-sided exact McNemar p = 1.000. Paired prompts differed on 0 cases. No families changed on at least one outcome or cost count.

All unrelated regression checks passed.

The confirmation and regression templates are disjoint from each other and from the 108 repair items by category and question. This cannot exclude shared skills or pretraining exposure. A different historical ReAct suite also tested remainders. As an additional sensitivity check we excluded the entire related family from confirmation. The original locked comparison above remains primary.
On the remaining 28 cases, verified counts were 5 and 5, with no reduction in invalid rate or retries.

Interpret the paired intervals descriptively. Several cases share each family and there are few independent families. [Aggregate measurements](finish-results.json) omit every protected identifier, question and output. The private task file and runner are committed by hash only. An independent reader can check the arithmetic but cannot reconstruct these exact inputs from the public hashes.
