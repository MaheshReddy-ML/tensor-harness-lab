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

Usage counts are logical prompt tokens and re-encoded output tokens. Matched execution disables cross-request KV reuse; padding estimates bound potential additional exposure without measuring kernel work. Latency is amortized batched generation plus host policy construction. Allocator peak is not device-wide memory. Token F1 is an overlap measure. The arithmetic and bridge slices assess observable answers, not reasoning traces.

The evaluator tests a development-authored policy implemented in the separate research harness. The framework provides related deployment primitives and earlier integration tests. These findings do not extend to arbitrary datasets, non-Qwen families, or runtime teacher supervision. Per-run teacher token counts and billing are unavailable. The locked WSP results remain separate.

[Protocol](PROTOCOL.md) · [Aggregate results and intervals](results.json) · [CSV](results.csv) · [Vector figures](figures/)
\n## Interpretation and supplementary checks\n\nThe chosen optimized configuration reduces token consumption, but its paired exact accuracy relative to BM25 changes by -4.17 pp. The pooled frontier contains unmanaged, no_instructions. The base-prompt ablation and exact-response validity help distinguish retention from student response quality. The closed WSP result remains a separate negative finding. The runtime amendment records the 1.7B batching change, so high-budget latency and memory figures are descriptive.\n\nThe late-query barrier reuses 24 cases across both students. Scores out of 48 after the barrier are unmanaged 4, automatic 6, model_driven 2, instructions 0, optimized 0, bm25 1, no_trim 0, no_instructions 4.\n