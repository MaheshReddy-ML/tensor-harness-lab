# Does a short JSON example improve answers with citations?

The [previous study](citation-results.md) recovered explicit citations from some replies. Before changing any token limit, test a separate instruction on fresh passages. This is a single-model comparison, with no weight edit or teacher during inference.

## Pilot and hypothesis

On 12 new development questions, the default instruction with the existing renderer had eight verified successes, three wrong answers and one unusable citation object. None reached 80 reported output tokens. The explicit instruction from the previous study verified five answers. Asking for the shortest answer with a concrete example verified eleven, with no loss against the default and 1,355 total tokens versus 1,445. This exploratory sample chose the candidate and is excluded from confirmation.

## Frozen design

Use local Qwen2.5-1.5B-Instruct BF16 on MLX, greedy decoding and the checkpoint revision in the [lock](shape-lock.json). Hold the 512-token lexical harness, 220-token document cap, 80-token generation cap and 8 GiB MLX limit fixed. No context actions, truncation of inputs, retries, weight edits or inference labels. Check original passage equality, exactly one call per arm and checkpoint fingerprint before and after. Warm up on a separate prompt. Shuffle cases once and rotate generation order through the three arms. Time each call through rendering.

1. **Default** uses the original answer instruction.
2. **Instruction** appends the raw JSON request from the [previous plan](citation-protocol.md).
3. **Example** uses the following instruction in place of the default.

```text
Answer with only the shortest exact answer and source IDs. Return raw JSON only, like {"answer":"blue","citations":["doc7"]}. Replace both example values. No Markdown.
```

Use the unchanged optional renderer on every arm. Also count unrendered verification and invalid format. Grade exact answers using the parsed answer, converted from an integer or trimmed string with case preserved. Require the existing strict evidence check for verification. Record invalid citation replies separately from wrong answers, complete citation sets and missing excerpts. Count unparsed replies at and below the cap. A cap hit is a length observation, without attributing the cause of a malformed reply.

## Data and decision

- Use 48 new short confirmation questions in 12 synthetic families and 12 unrelated subtraction, ordering and logic questions. Include 12 locally annotated extraction questions from four published v1.5.0 project guides. Verify every local passage against its tagged source. Keep rows, text and traces private. The guide set cannot establish customer performance.
- Half the questions include a distractor. Neither example value is a target answer or a source ID. Normalized questions must be unique and disjoint from the pilot and both prior passage datasets. Similar task patterns can still correlate outcomes.
- Against **each** rendered control, require at least six net verified confirmation gains across at least three families and a strict verified gain on the local set. Reject any lost exact or verified case, any increase in invalid citations, or a token or wall-time ratio above 1.25 in **any** split. Report a descriptive two-sided sign test over non-tied confirmation family totals. No reselection or tuning on these outcomes.
- A passing result would support an opt-in instruction on this narrow workload. Otherwise retain the current behavior and publish the failed checks. The default instruction, grader and checkpoint remain unchanged in either case.
