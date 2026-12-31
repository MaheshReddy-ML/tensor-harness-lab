# Development roadmap

## Evidence from the 1.3 development cycle

| Milestone | Verified scope | Remaining limit |
|---|---|---|
| [Editable packs](packs.md) | One JSON file, preflight, two independent policies, offline fixture or local model, interrupted-run recovery and private results | Only the existing lookup and calculator tools. Template overlap checks are heuristic. |
| [Paired comparisons](paired.md) | Changed development cases, retained and lost successes, action failures and costs. Other splits stay aggregate-only. | Symptoms such as a wrong answer after a tool read need a controlled replay to test causality. |
| [Independent validation](../research/finish-results.md) | 32 fresh confirmation cases and 12 unrelated cases. The candidate failed the retry and verified gain requirements. | Keep adaptive B. No new weights, combined proposal or default hint. |
| [Compatibility](compatibility.md) | Dense and packed MLX checks, custom adapter token and cache rules, inspection, fingerprinting and rollback | One native model backend. Packed weights remain inference-only. |
| [Startup](performance.md) | Deferred numerical imports, a text-only SDK contract and repeated installed-wheel profiling | Standard installs still use NumPy for the demo and numerical operations. |

## After 1.4.0

The 1.4.0 terminal added interactive commands, history and compact help. The next development cycle separates checks that make the framework easier to trust from changes that improve a student's answers. No model, weights, default instruction or retrieval policy changed in this cycle.

| Phase | Evidence in this checkout | Next decision |
|---|---|---|
| 1 · Verified answers | [Locked passage study](../research/window-results.md). Across 32 fresh confirmation cases, the best exact count rose from 6 to 9. Strictly verified answers stayed at zero. Twelve unrelated cases showed no primary losses. | Keep the original policy. The [separate format comparison](../research/citation-results.md) recovered seven verified answers on fresh short passages. |
| 2 · Source support | [Local evidence labels](diagnostics.md#check-labeled-evidence-offline) test the final retained excerpts, exact answer and complete citation set. The alternative instruction lost all nine exact answers. | Keep labels opt-in. Validate human annotations on a consented local pack. Literal matches alone cannot establish entailment. |
| 3 · Second backend | [Experimental PyTorch CPU adapter](compatibility.md#experimental-cpu-adapter) passed one local dense Qwen2.5-0.5B check with rollback. Core installs and CLI inference keep their existing dependencies. | The [Linux CPU check](compatibility.md#linux-cpu-conformance) also passed. Keep the adapter experimental and SDK-only pending independent quality measurements. |
| 4 · Adoption | [Installed-wheel comparison](performance.md#post-140-development-build) checks the 1.4.0 behavior, startup and recovery. | Retain the small core. Verify Python 3.11–3.14 and repeat clean wheel and source installs at each release. Review [supported versions and backports](../SECURITY.md#supported-releases) at each stable release. |

## 1.6 audit and adoption

| Change | Observed improvement | Boundary |
|---|---|---|
| [Promotion checks](architecture.md#promotion-and-statistics) | Rejected a 31-win intervention with no supported gains. A tied repair now keeps adaptive B. | No new student weights. Support is assessed using the supplied annotations. |
| [Local pack checks](packs.md#check-for-improvement) | A single check caught two gains hiding one loss and distinguished missing evidence. All 100 repeated fixture checks held after the timing fix. | This is an engineering check. It cannot prove statistical significance. |
| [Private diagnostics](diagnostics.md#report-the-diagnosis-without-response-text) | Separated 39 generic format failures into 30 fenced objects, eight unparsed replies below the cap and one at it. All 432 raw and rendered grades matched. | A cap observation cannot identify the cause of malformed text. |
| [CPU conformance](compatibility.md#linux-cpu-conformance) | Verified the same dense model revision on a second architecture with inference, cancellation and rollback. | One supported test snapshot. No CLI backend change. |

## 1.7 independent evaluation

| Work completed | Observed result | Decision |
|---|---|---|
| [Dataset preflight](evidence.md) | Rejected seven of seven isolated defects, up from one with the combined 1.6.0 checks. Both accepted the clean fixture. | Separate document studies from existing ReAct packs. Keep input permissions and semantic review with the operator. |
| [Offline replay](evidence.md#replay-saved-replies) | All 1,632 raw and rendered grades matched the prior individual grader across six local captures. Zero additional calls. | Use `/evidence` for a temporary example. Saved replies and context stay local. [Profile](performance.md#17-development-audit) |
| [External-data comparison](../research/independent-results.md) | Both prompt changes lost protected successes across two models. The short example verified 12 and 11 of 24 SQuAD cases, but only two and one of 24 HotpotQA cases. | Retain the original instruction. The existing renderer remains opt-in. Keep the 136 cases out of future tuning. |

## Next experiments

1. **Separate source selection from answering.** The [locked source-first comparison](../research/selection-results.md) used 60 new two-source questions and 24 unrelated cases. Both models lost verified answers. Keep the current instruction. Use [offline source counts](evidence.md#measure-source-selection) to distinguish complete evidence from correct answers. Require independent human review on fresh tasks before testing a separate retrieval step. Keep the correct IDs out of inference.
2. **Check tool use separately.** On [24 fresh ReAct families](../research/tool-results.md), compact history reduced Qwen3 test retries but lost a verified answer. The dense run lost five unrelated successes and stopped during test. A [complete precondition comparison](../research/precondition-results.md) on both models gained four and five verified test answers but introduced per-case regressions. Keep adaptive B. Test future proposals on fresh tasks with the same preservation and cost limits.
3. **Check CPU transfer.** The [two pinned CPU profiles](compatibility.md#larger-cpu-profile) passed inference, timing and memory checks, cancellation and rollback on macOS arm64 and Linux x86-64. Check quality on independent tasks before expanding the SDK-only adapter. Keep each numerical runtime and base in its own checkpoint store.

For each model-facing change require a verified gain over each strong control on validation and independent test, no lost exact or verified answer, no new invalid attempts, no extra retries and predefined token and latency bounds. Report losses by model and task family, even if the combined score rises. Keep the prior behavior when any check fails. For engineering changes record a measurable usability, integrity or efficiency improvement and recheck existing behavior.

## Parallel track · bounded recursive improvement

The three experiments above continue independently. The [architecture and repository
assessment](rsi.md) describe how an opt-in outer loop can use their measurements.
No model-facing default changes on the strength of a pilot.

| Phase | Research question and integration | Evidence needed to proceed |
|---|---|---|
| A · Frozen harness | Can development failures guide better retention and compaction choices than equally budgeted random search? Use the existing text harness, local evidence studies, unchanged weights and a separate run directory. | [Pilot protocol](../research/rsi-protocol.md). Track each generation, unchanged FIFO and lexical controls, validation, unrelated losses and one sealed test. Require fresh, independently reviewed tasks before a capability claim. |
| B · Cross-module | Do selection and adaptive reasoning interact? Use the source-selection results to design a separate study on fresh tool packs. Compare context alone, adaptive B alone, both and neither with equal student budgets. | Require gains over both components and strong controls, with no additional invalid actions, retries or lost successes. Test transfer on the independently qualified CPU backend. |
| C · Weight studies | Only after explicit human authorization, allow a bounded existing WSP proposal against the frozen Phase B policy. Compare unchanged, policy-only, edit-only, joint and two norm-matched random edits. | Require native restoration, a pinned dense base, unrelated retention and gains over all corresponding controls on independent tasks. Preserve prior overlays and test rollback before any activation. Packed weights stay read-only. |
| D · Meta-improvement | Does using earlier outcomes reduce the cost of finding a validated improvement on new studies? Freeze a selector, compare against the original selector, shuffled history and random search with matched budgets. | Hold out entire studies, count failed searches and report uncertainty across independent runs. Keep evaluation code, thresholds, budgets, permissions and approval outside the search space. This remains future work. |

A failed phase leaves the current student and ordinary research workflow available.
Each new phase needs a separate lock, fresh evaluation and an explicit decision to
enable its additional intervention types.

**First Phase A decision.** [Three local runs](../research/rsi-results.md)
completed with zero inherited changes from nine guided and nine random trials.
The diagnostic compactions left test prompts unchanged. Before another
evaluation, use new development material to check actual input changes,
citation validity and unrelated baseline successes. Keep Phase A open.

**Phase A development check.** The [input probe](rsi.md#check-development-inputs-before-search)
found four settings that changed all 12 deliberately crowded prompts and two
that changed none. Each fixed control verified 11 of 12 unrelated lookups and
zero of 12 paired-source answers. [Development results](../research/probe-results.md)
support checking source selection separately. Retain the current policies.

**Annotated Phase A decision.** On [three disjoint reading sets](../research/pressure-results.md),
35 of 72 diagnostic test comparisons changed the final input. Guided trials
verified 14 of 72 validation answers and random trials 13. All 18 proposals
failed screening. Keep the original parent. Independent review and a
preservation win on fresh cases remain prerequisites for Phase B.
