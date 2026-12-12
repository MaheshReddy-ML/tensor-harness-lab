# Isolate response formatting when evidence is present

Pre-inference plan for [#49](https://github.com/MaheshReddy-ML/tensor-harness-lab/issues/49). A student can supply the exact answer and an explicit ID inside a JSON fence or a citation object that fails the wire format. Test representation separately from knowledge, retrieval and prompt changes. The [lock](citation-lock.json) binds the private inputs, generator and runner, and the public adapter, renderer and graders.

## Comparisons

- **Raw** uses the unchanged 1.5.0 lexical harness with fixed, short passages. Keep a 512-token budget, 220 tokens per document and an 80-token generation cap. No actions, eviction, truncation, teaching, retries or edits. Require exactly the original context after each call.
- **Rendered** is the primary paired replay of the same raw generation. Only serialize a complete JSON reply with explicit visible IDs. Check any supplied quote literally against its own retained source. Preserve the answer, citation count and order. Abstain on ambiguity. Strictly valid replies must be byte-identical. Never pass a label to the renderer.
- **Instruction** is a separate, unrendered generation. Append just “Output only raw JSON with citations as an array of ID strings, without Markdown.” Alternate generation order by row. This comparison cannot rescue a failed primary gate.

Use cached Qwen2.5-1.5B-Instruct BF16 on MLX, greedy decoding, 8 GiB ceiling, same fingerprint before and after and as the prior passage study. One raw and one instruction call per row. All arms use the unmodified strict citation and evidence checks. Count exact parsed answers separately, including integer conversion and trimmed case-sensitive comparison. Report invalid responses, verified answers, retained, gained and lost outcomes, rejection reasons, tokens and elapsed wall time. Charge replay for raw inference plus rendering. Timing is descriptive.

## Locked splits and decision

Eight new synthetic development cases, 32 new confirmation cases in eight families, 12 unrelated arithmetic, comparison and initials cases, and eight local questions with manually checked excerpts from the published 1.5.0 guides. Permission covers the local guide pack. It is separate from the synthetic data and supplies no evidence about customer workloads. Questions are disjoint from the two earlier citation comparisons. Half the cases include a distractor. Do not tune on these cases or publish individual records.

Require at least four extra verified confirmation answers across at least two families, a verified gain on the local pack, no exact or verified losses or increase in invalid replies in any split, identical generation tokens and at most 5% additional total wall time for replay. Report the two-sided sign test on non-tied confirmation family totals as exploratory. A passing result supports explicit opt-in rendering only. No default, model or scoring changes. Publish aggregate failures as well as successes.
