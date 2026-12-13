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
| 3 · Second backend | [Experimental PyTorch CPU adapter](compatibility.md#experimental-cpu-adapter) passed one local dense Qwen2.5-0.5B check with rollback. Core installs and CLI inference keep their existing dependencies. | Repeat on Linux x86-64 before extending the matrix or adding a CLI selector. No CPU quality claim. |
| 4 · Adoption | [Installed-wheel comparison](performance.md#post-140-development-build) checks the 1.4.0 behavior, startup and recovery. | Retain the small core. Verify Python 3.11–3.14 and repeat clean wheel and source installs at each release. Review [supported versions and backports](../SECURITY.md#supported-releases) at each stable release. |

## Next experiment

1. **Keep the original instruction.** A [locked comparison of short answers](../research/shape-results.md) improved verified confirmation answers from 18 to 43 of 48 after opt-in rendering. Three regression successes and one local guide success were lost. Only one of 216 replies reached the generation limit. Retain existing caps and distinguish format failures from wrong answers in new workloads.
2. **Test independent data.** Obtain a consented local pack with new task families and unrelated regression cases. Check source labels and split overlap before locking the pack, code, strongest controls, thresholds and analysis. Keep private rows local. Do not reuse published confirmation tasks for tuning.
3. **Decide on evidence.** Run independent teacher-free comparisons. Require verified gains over each strong control, no lost exact or verified successes, no extra invalid attempts and bounded token and latency costs. Publish aggregate outcomes and rollback decisions, including failures. Treat tool-use transfer and weight changes as separate hypotheses.
