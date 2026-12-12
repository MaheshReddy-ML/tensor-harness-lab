# Development roadmap

## Evidence from the 1.3 development cycle

| Milestone | Verified scope | Remaining limit |
|---|---|---|
| [Editable packs](packs.md) | One JSON file, preflight, two independent policies, offline fixture or local model, interrupted-run recovery and private results | Only the existing lookup and calculator tools. Template overlap checks are heuristic. |
| [Paired comparisons](paired.md) | Changed development cases, retained and lost successes, action failures and costs. Other splits stay aggregate-only. | Symptoms such as a wrong answer after a tool read need a controlled replay to test causality. |
| [Independent validation](../research/finish-results.md) | 32 fresh confirmation cases and 12 unrelated cases. The candidate failed the retry and verified gain requirements. | Keep adaptive B. No new weights, combined proposal or default hint. |
| [Compatibility](compatibility.md) | Dense and packed MLX checks, custom adapter token and cache rules, inspection, fingerprinting and rollback | One native model backend. Packed weights remain inference-only. |
| [Startup](performance.md) | Deferred numerical imports, a text-only SDK contract and repeated installed-wheel profiling | Standard installs still use NumPy for the demo and numerical operations. |

## What to build next

1. **Raise verified success.** Test a new intervention only after stating the failure mechanism and locking new tasks. Include customer-supplied local packs with unrelated regression cases. Retain prior exact and verified successes, track latency and invalid attempts, and require gains over the strongest unedited controls. Do not tune on the published confirmation set.
2. **Improve evidence checks.** The [citation check](diagnostics.md) catches missing and invisible IDs. Test source sufficiency separately. A visible ID can accompany an unsupported claim. Compare candidate instructions with paired evidence labels before changing defaults.
3. **Qualify a second backend.** Reuse the [text protocol](sdk.md) and conformance tests. Establish token accounting, actual precision, cancellation, cache invalidation, memory behavior and overlay restoration on real hardware. Add a backend only after it passes.
4. **Keep local adoption inexpensive.** Compare release wheels with the archived profile and check the supported Python matrix. Continue to test recovery, provenance, redacted output and the original [completed-run report](guide.md#share-a-completed-run). Revisit distribution profiles only when measured installation savings justify their maintenance cost.
