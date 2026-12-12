# Passage selection protocol

Freeze before any inference. The experiment tests whether a relevant sentence beyond the 220-token prefix is lost even when a citation points to a retained ID. This is a study of the document harness, separate from the frozen ReAct studies. The [lock](window-lock.json) binds the local rows and runner and the public implementation. No private case data will be published.

One cached Qwen2.5-1.5B-Instruct BF16 student on Apple Silicon, 8 GiB MLX ceiling, greedy, one generation of up to 80 tokens per arm, 512 tokens total, no teacher, retries or tensor writes. Check the student fingerprint before and after. Cycle the starting arm by row. Record wall time including selection, prompt and generation, token counts, invalid strict citation responses, exact answers and verified outcomes. Abort on budget violations or unexpected eviction.

Each of ten new synthetic retrieval families has four items with support inserted at four depths in 46 unrelated sentences. Two families are development only, eight are confirmation. Twelve unrelated short items cover counting, reversal and ordering. No customer-supplied data is included. Do not tune on these rows.

- Prefix uses the unchanged lexical harness and default instruction.
- Suffix uses the last 220 document tokens under the same policy.
- Window tests contiguous 220-token spans at stride 110 plus the last span. Pick the earliest maximum distinct non-stopword overlap with the question. Short documents stay intact.
- Instruction uses the same windows with the short-value JSON example from the previous citation study. This secondary comparison cannot substitute for the primary test.

Exact requires the expected case-sensitive string after trimming, including integer conversion. Verification also requires strict JSON, exactly the annotated IDs once each and every labeled excerpt in the corresponding final source. No label enters model selection or the prompt. Invalid means the existing strict citation check fails.

Window must beat **both** controls on confirmation by at least four verified cases with no exact or verified losses, no increase in invalid responses, at most 10% extra tokens and 25% extra wall time per cohort. Require no lost exact or verified answers or extra invalid responses on regression. Report the instruction comparison against Window separately. Use paired counts and two-sided exact sign tests over non-tied family totals. With eight families these are exploratory. Even a pass requires independent customer data before changing defaults.
