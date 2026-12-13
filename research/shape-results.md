# Does a short JSON example improve answers with citations?

**Decision: reject the instruction change.** The candidate improved short passage extraction, but lost previously verified answers on unrelated questions and the local guide set. The default prompt, weights and grading stay unchanged.

[Pre-inference commit](https://github.com/MaheshReddy-ML/tensor-harness-lab/commit/ffee9fd76b1891109da31ea97785d9666a769eed) · [Protocol](shape-protocol.md) · [Hashes](shape-lock.json) · [Aggregate evidence](shape-results.json)

## Teacher-free results

Each of the 72 fresh questions received one answer from each of three instructions. All arms used the same Qwen2.5-1.5B-Instruct BF16 snapshot and the existing opt-in citation renderer. The instruction arm requested raw JSON without Markdown. The example arm asked for a short answer and showed the desired JSON structure. The checkpoint fingerprint matched before and after all 216 generations.

| Set | Instruction | Exact | Verified before rendering | Verified after rendering | Invalid after rendering | Total tokens | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|
| Confirmation (48) | Default | 24 | 1 | 18 | 17 | 5,654 | 75.51 |
| | Raw JSON request | 25 | 0 | 21 | 11 | 5,534 | 48.07 |
| | Example | 45 | 5 | 43 | 4 | 5,368 | 34.07 |
| Regression (12) | Default | 6 | 0 | 6 | 4 | 1,368 | 15.94 |
| | Raw JSON request | 6 | 0 | 6 | 1 | 1,449 | 12.26 |
| | Example | 4 | 1 | 4 | 0 | 1,391 | 8.34 |
| Local guides (12) | Default | 6 | 0 | 5 | 3 | 1,475 | 18.11 |
| | Raw JSON request | 5 | 0 | 4 | 3 | 1,546 | 14.21 |
| | Example | 9 | 0 | 7 | 2 | 1,449 | 8.79 |

## What changed case by case

Each row compares the example with one control. An answer lost on a protected case blocks promotion even if gains elsewhere are larger.

| Set | Control | Verified retained | Gained | Lost | Exact lost |
|---|---|---:|---:|---:|---:|
| Confirmation | Default | 18 | 25 | 0 | 0 |
| Confirmation | Raw JSON request | 21 | 22 | 0 | 0 |
| Regression | Default | 3 | 1 | 3 | 3 |
| Regression | Raw JSON request | 3 | 1 | 3 | 3 |
| Local guides | Default | 4 | 3 | 1 | 1 |
| Local guides | Raw JSON request | 3 | 4 | 1 | 1 |

On confirmation, 11 families improved and one tied against the default. Ten improved and two tied against the raw JSON request. Exploratory two-sided sign test p values were 0.00098 and 0.00195. Shared templates limit inference. On regression, every example reply had visible IDs after rendering, but eight answers were wrong. The guide questions also demonstrate why a net gain can hide a lost answer.

Only one of 216 generations reached the 80-token limit by the MLX adapter's re-encoded count. It was an unparsed default reply on a guide question. Eight more replies failed object parsing below the cap. A parseable fenced object can still fail strict validation. These results give little reason to increase generation limits for this workload.

The lock covers the script, data, parser, renderer and adapter versions. Only aggregates are public. The comparison used an Apple M5 on macOS arm64. Timings are single local observations per arm and case, with model loading excluded. No test case was used for a second selection. No improvement is claimed for other models or tasks.
