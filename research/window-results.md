# Does finding the passage before truncation improve cited answers?

[Locked protocol](window-protocol.md) at [f6a1990](https://github.com/MaheshReddy-ML/tensor-harness-lab/commit/f6a1990) · [Aggregate data](window-results.json)

One teacher-free comparison on a local M5 with Qwen2.5-1.5B-Instruct BF16. All 208 calls finished within budget and the model fingerprint matched before and after. The private rows and runner are bound by hash. The aggregate data permit arithmetic checks but cannot reproduce private inputs. No customer data were available.

| Split | Arm | Exact | Verified | Excerpt present | Invalid citations or JSON | Tokens | Wall s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| development (8) | prefix | 1 | 0 | 2 | 8 | 2,927 | 16.57 | 3.14 |
| development (8) | suffix | 0 | 0 | 2 | 8 | 2,974 | 17.09 | 3.14 |
| development (8) | window | 2 | 0 | 8 | 8 | 2,957 | 16.73 | 3.14 |
| development (8) | instruction | 0 | 0 | 8 | 8 | 2,441 | 2.31 | 3.14 |
| confirmation (32) | prefix | 6 | 0 | 8 | 32 | 11,667 | 62.68 | 3.14 |
| confirmation (32) | suffix | 1 | 0 | 8 | 32 | 11,803 | 66.06 | 3.14 |
| confirmation (32) | window | 9 | 0 | 29 | 32 | 11,745 | 64.84 | 3.14 |
| confirmation (32) | instruction | 0 | 0 | 29 | 32 | 9,763 | 9.48 | 3.14 |
| regression (12) | prefix | 2 | 0 | 12 | 12 | 1,703 | 19.39 | 2.96 |
| regression (12) | suffix | 2 | 0 | 12 | 12 | 1,703 | 19.32 | 2.96 |
| regression (12) | window | 2 | 0 | 12 | 12 | 1,703 | 19.18 | 2.96 |
| regression (12) | instruction | 0 | 0 | 12 | 11 | 1,148 | 3.32 | 2.96 |

## Retained, gained and lost answers

The three counts in each cell are retained / gained / lost. The two-sided sign test uses non-tied family totals of verified answers. It is descriptive, with few independent families and multiple comparisons.

| Split | Comparison | Exact | Verified | Family p |
|---|---|---|---|---:|
| development | prefix to window | 1 / 1 / 0 | 0 / 0 / 0 | 1 |
| development | suffix to window | 0 / 2 / 0 | 0 / 0 / 0 | 1 |
| development | window to instruction | 0 / 0 / 2 | 0 / 0 / 0 | 1 |
| confirmation | prefix to window | 6 / 3 / 0 | 0 / 0 / 0 | 1 |
| confirmation | suffix to window | 1 / 8 / 0 | 0 / 0 / 0 | 1 |
| confirmation | window to instruction | 0 / 0 / 9 | 0 / 0 / 0 | 1 |
| regression | prefix to window | 2 / 0 / 0 | 0 / 0 / 0 | 1 |
| regression | suffix to window | 2 / 0 / 0 | 0 / 0 / 0 | 1 |
| regression | window to instruction | 0 / 0 / 2 | 0 / 0 / 0 | 1 |

## Decision

**Keep the existing harness and prompt.** Selecting a window exposed the annotated passage in 29 of 32 confirmation cases compared with eight for either control. Exact answers rose from six for prefix and one for suffix to nine, with zero losses. Yet none of the 32 window responses passed strict citation validation. There were 29 malformed responses, two missing citation lists and one invalid citation. The required gain of four verified answers over each control was zero.

The window used 0.67% more tokens and 3.45% more wall time than prefix and 0.49% fewer tokens and 1.84% less time than suffix on confirmation. The unrelated split had identical primary counts and token use across these three arms. The cost and retention checks passed, but zero verified baseline successes make the verified retention check uninformative. Timing is a single observation per arm and case. Some development calls overlapped local checks.

The secondary instruction lost all nine exact confirmation answers and both exact regression answers. Its shorter responses do not justify changing the prompt. In development, examples included a fenced response with objects in the citation list and a response consisting only of a placeholder. Exact scoring can extract an answer from a larger response. Strict validation requires the whole reply to meet the schema.

Next isolate response formatting on fresh development families with fixed passages. Count malformed JSON, missing IDs, wrong answers and absent excerpts separately. Keep strict grading unchanged. Require a new lock and independent local data before reconsidering promotion. This comparison supplies no evidence for a weight change or a gain on tool-use tasks.
