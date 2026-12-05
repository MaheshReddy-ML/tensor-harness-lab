# Held-out context-harness comparison

The locked evaluation uses 192 distinct questions, both cached text-only students, four assigned context budgets and eight matched policies. It comprises 3,072 item–model–policy evaluations. There are no runtime teacher calls or weight updates.

## Pooled outcomes

| Policy | Exact /384 | Grounded /384 | Full support | Mean input | Mean output | Total tokens per correct | Amortized s/task | Peak MLX GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmanaged | 43 | 2 | 86.3% | 6,517 | 31 | 58,477 | 2.08 | 10.05 |
| Automatic excerpts | 31 | 0 | 75.3% | 5,253 | 32 | 65,466 | 1.49 | 8.51 |
| Model-driven | 35 | 3 | 79.2% | 12,840 | 47 | 141,392 | 3.54 | 10.40 |
| Instructions only | 14 | 2 | 85.6% | 6,515 | 55 | 180,187 | 2.12 | 14.53 |
| Optimized | 21 | 4 | 97.5% | 4,629 | 53 | 85,609 | 1.28 | 7.81 |
| BM25 retrieval | 37 | 6 | 99.8% | 6,493 | 33 | 67,730 | 1.90 | 10.39 |
| Full budget | 16 | 2 | 99.4% | 6,501 | 52 | 157,281 | 1.92 | 12.62 |
| Base instructions | 38 | 3 | 97.9% | 4,639 | 31 | 47,185 | 1.32 | 7.81 |

## Matched differences in exact match

| Comparator | Pooled difference (pp) | Case-clustered 95% interval | Holm p, 0.5B / 1.7B |
| --- | ---: | ---: | ---: |
| Unmanaged | -5.73 | [-8.59, -2.86] | 0.0638 / 0.0676 |
| Automatic excerpts | -2.60 | [-5.73, +0.52] | 0.185 / 0.678 |
| Model-driven | -3.65 | [-6.77, -0.52] | 0.185 / 0.501 |
| BM25 retrieval | -4.17 | [-6.77, -1.56] | 0.0509 / 0.604 |
| Instructions only | +1.82 | [-0.26, +3.91] | Secondary ablation |
| Full budget | +1.30 | [-0.78, +3.39] | Secondary ablation |
| Base instructions | -4.43 | [-7.03, -1.82] | Secondary ablation |

Non-dominated pooled policies by observed exact count and total logical tokens: Unmanaged, Base instructions.

The optimized policy reduced input by 64.0% versus model-driven execution, 29.0% versus unmanaged execution and 28.7% versus BM25, with lower exact match than all three. The base-instructions ablation kept the lexical policy and 72% cap while restoring the standard answer prompt. It reached 38/384 at 4,639 input tokens per task and about 47,200 logical tokens per correct answer. It returned 325 schema-valid outputs versus 203 for the optimized prompt, and scored 3 versus 4 grounded exact answers. Prompt length can change which records fit. The ablation identifies instruction sensitivity and an observed pooled efficiency point. The frozen assessment leaves the original optimized arm as the primary intervention.

Usage counts are logical prompt tokens and re-encoded output tokens. Matched execution disables cross-request KV reuse; padding estimates bound potential additional exposure without measuring kernel work. Latency is amortized batched generation plus host policy construction. Allocator peak is not device-wide memory. Token F1 is an overlap measure. The arithmetic and bridge slices assess observable answers, not reasoning traces.

The evaluator tests a development-authored policy implemented in the separate research harness. The framework provides related deployment primitives and earlier integration tests. These findings do not extend to arbitrary datasets, non-Qwen families, or runtime teacher supervision. Per-run teacher token counts and billing are unavailable. The locked WSP results remain separate.

Detailed artifacts accompany the research manuscript. See the runtime amendment for the recovered 1.7B rows and the resulting limits on latency and memory comparisons.
