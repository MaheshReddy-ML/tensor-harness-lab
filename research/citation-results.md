# Can a different serialization recover explicit citations?

[Locked plan](citation-protocol.md) · [Pre-inference commit](https://github.com/MaheshReddy-ML/tensor-harness-lab/commit/f45d459) · [Aggregate counts and failure reasons](citation-results.json)

## Outcomes

| Split | Arm | Exact | Verified | Invalid | Tokens | Wall s |
|---|---|---:|---:|---:|---:|---:|
| development (8) | raw | 5 | 0 | 8 | 988 | 11.782 |
| development (8) | rendered | 5 | 3 | 4 | 988 | 11.782 |
| development (8) | instruction | 5 | 0 | 8 | 991 | 7.494 |
| confirmation (32) | raw | 11 | 0 | 32 | 4,160 | 51.562 |
| confirmation (32) | rendered | 11 | 7 | 17 | 4,160 | 51.564 |
| confirmation (32) | instruction | 15 | 0 | 32 | 3,941 | 30.374 |
| regression (12) | raw | 2 | 0 | 12 | 1,659 | 19.016 |
| regression (12) | rendered | 2 | 1 | 6 | 1,659 | 19.016 |
| regression (12) | instruction | 5 | 0 | 12 | 1,493 | 9.941 |
| local (8) | raw | 3 | 0 | 8 | 953 | 9.732 |
| local (8) | rendered | 3 | 2 | 3 | 953 | 9.733 |
| local (8) | instruction | 3 | 0 | 8 | 991 | 7.295 |

Each paired cell counts retained / gained / lost against the unmodified raw arm.

| Split | Comparison | Exact | Verified |
|---|---|---|---|
| development | rendered | 5 / 0 / 0 | 0 / 3 / 0 |
| development | instruction | 5 / 0 / 0 | 0 / 0 / 0 |
| confirmation | rendered | 11 / 0 / 0 | 0 / 7 / 0 |
| confirmation | instruction | 11 / 4 / 0 | 0 / 0 / 0 |
| regression | rendered | 2 / 0 / 0 | 0 / 1 / 0 |
| regression | instruction | 1 / 4 / 1 | 0 / 0 / 0 |
| local | rendered | 3 / 0 / 0 | 0 / 2 / 0 |
| local | instruction | 3 / 0 / 0 | 0 / 0 / 0 |

## Decision

**Offer [explicit rendering](../docs/diagnostics.md#replay-explicit-source-ids) as an option. Keep raw grading and prompts unchanged.** All 120 calls finished with unchanged passages and the original model fingerprint. One Apple M5 ran Qwen2.5-1.5B-Instruct BF16 with a peak MLX allocation of 2.98 GiB or less. The renderer reused each raw reply, adding zero model tokens and approximately 2.74 ms over all 60 cases (0.003% of raw wall time). These are single observations, excluding model loading.

Seven additional confirmation answers passed the same strict evidence check, across three of eight families. The paired two-sided family sign test gave p = 0.25. The local guide pack gained two verified answers. No split lost an exact or verified answer or increased invalid replies. These outcomes satisfy the predeclared rendering criteria. The raw baseline had zero verified answers, so retention of verified answers was vacuous. Tests separately check that valid replies remain unchanged.

On confirmation, 15 replies became structurally valid. Seven matched the labels and eight gave wrong answers. Fourteen replies remained malformed and three lacked citations. This isolates a representation problem for some replies. It does not demonstrate improved reasoning or solve missing evidence. The instruction-only arm raised exact answers to 15 but recovered no verified answers and lost a previously correct regression answer. Reject that change.

The guide questions came from public project documentation. There was no external customer workload. This study used new short passages and cannot rescore or replace the [earlier long-passage comparison](window-results.md). The public data support aggregate arithmetic checks. Individual inputs, replies and the local runner stay private. Next investigate incomplete responses separately from wrong source selection, with fresh examples and the same strict scorer.
