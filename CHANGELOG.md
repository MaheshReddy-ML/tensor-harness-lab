# Changelog

## Unreleased

- Inspect saved searches with [`/report`](docs/rsi.md#read-a-decision-and-restore-a-checkpoint) and compare citation sets with [`/sources`](docs/evidence.md#measure-source-selection) in narrow terminals (#96).

- Measure [source choice](docs/evidence.md#measure-source-selection) independently of answer correctness with `thlab evidence replay --sources` (#87). The [two-model study](research/selection-results.md) rejected the source-first prompt.

- Add a [pinned 1.5B CPU profile](docs/compatibility.md#larger-cpu-profile) behind an explicit SDK option and measure both CPU sizes against memory and latency bounds (#88).

- Block per-case increases in invalid attempts, retries and new timeouts in [`thlab pack check`](docs/packs.md#check-for-improvement) (#89). Previously passing packs can now fail when totals hid a regression. Stored episodes and descriptive reports are unchanged. See the [six-policy comparison and interruption audit](research/tool-results.md) (#95) and [two-model confirmation](research/precondition-results.md) (#99).

- Check final development inputs and fixed control results before spending a search budget with [`thlab rsi probe`](docs/rsi.md#check-development-inputs-before-search) (#85). The [annotated follow-up](research/pressure-results.md) found measurable input changes and rejected all proposals (#93).

## 1.7.0

- Publish a [locked two-model comparison](research/independent-results.md) on 136 independently sourced tasks. Both prompt changes lost protected answers. Retain existing model, harness and grading defaults. All 1,632 individual grades matched the 1.6.0 reference. See [installed measurements](docs/performance.md#17-development-audit).
- Compare raw and rendered grades in [one read-only replay](docs/evidence.md#replay-saved-replies) with `thlab evidence replay`, `/evidence` or Python. Keep replies and source IDs out of aggregate output.
- Validate [local evidence datasets](docs/evidence.md) offline, including label integrity and overlap across splits or against a prior study (#76).

## 1.6.0

- Keep default prompts, weights and generation caps after the [short answer study](research/shape-results.md) found losses on protected cases. Review the [audit and performance measurements](docs/performance.md#16-development-audit).
- Add [`thlab answer --diagnostics-only`](docs/diagnostics.md#report-the-diagnosis-without-response-text) to omit response text and IDs while distinguishing rejected fences and parse failures at or below the final generation cap.
- Add an isolated [Linux x86-64 CPU conformance workflow](docs/compatibility.md#linux-cpu-conformance) for one pinned dense Qwen snapshot. Core installations keep the same dependencies.
- Check saved local comparisons with [`thlab pack check`, `/check` or the Python SDK](docs/packs.md#check-for-improvement). Report held-out gains, lost cases and cost overruns without new inference. Exclude the built-in fixture from approval and treat its timings as descriptive (#71).
- Require optimizer gains to survive [support checks](docs/architecture.md#promotion-and-statistics), and require verified gains for [new repair studies](docs/repair.md#promotion-in-16) (#63). Earlier completed decisions stay readable. Finish interrupted runs with the original version.
- Apply generation cap and telemetry checks consistently to text inference, ReAct, the local teacher and the doctor probe (#62).
- Align calculator milestone scoring with trimmed final answers (#61). Read completed packs with `thlab pack report`. Use the original installation for interrupted studies or start a fresh run.
- Add optional [citation rendering](docs/diagnostics.md#replay-explicit-source-ids) to replay fenced JSON and explicit source objects without a retry. Keep the original reply and grade. The [locked comparison](research/citation-results.md) leaves the default prompt and strict grader unchanged (#49).

## 1.5.0

- Clarify [security maintenance and backports](SECURITY.md#supported-releases) and document side-by-side upgrades and CLI version checks (#44).
- Add optional [evidence labels](docs/diagnostics.md#check-labeled-evidence-offline) to check answers, complete citation sets and the exact excerpts retained in the final context.
- Keep model and harness defaults after [a locked comparison](research/window-results.md) found no gains in verified answers.
- Add an [experimental CPU SDK adapter](docs/compatibility.md#experimental-cpu-adapter) for one local Qwen2.5-0.5B snapshot, with isolated dependencies and a hardware check.

## 1.4.0

- Open a local terminal session with `thlab`. Use slash commands to run the offline demo, check the environment, edit and compare fixture packs, resume comparisons and read saved results.
- Add Tab completion and session history with Python readline, compact help for narrow screens and color-coded text decisions. Keep redirected help, explicit commands, JSON output and the student policy unchanged.

## 1.3.0

- Compare two student policies using `thlab pack` with local task files, split checks, explicit tool permissions, timeouts and resumable episode records.
- Inspect paired failures and evidence costs with `thlab repair status RUN --compare C`. Protected splits omit case IDs.
- Load context management without importing NumPy, teachers or weight operators. Add a typed `TextStudent` protocol, metadata-only doctor checks and optional answer citation validation (#32).
- Reject adapter token overruns (#35) and invalidate cached state when applying and restoring temporary weights (#36). Extend the repeatable MLX checks.
- Retain the accepted adaptive policy after [independent confirmation](research/finish-results.md) failed two gates. No weight edit or prompt change was promoted.

## 1.2.1

- Add `thlab doctor` for an offline installation and rollback check, plus optional short MLX generation. Catch invalid research stages and impossible case identifiers before inference.
- Respect disabled thinking in legacy Qwen3 chat templates. Separate formatting failures, invalid arguments, cap hits and tool rejection in traces and reports.
- Normalize source archive timestamps, ownership and modes during the build. Compare independent builds in CI and check file contents before packaging.
- Add opt-in finish guidance for misplaced answers and record the [development follow-up](docs/action-study.md). No new model or policy is promoted. [Review upgrade requirements](docs/repair.md#upgrade-from-120) before resuming earlier studies.

## 1.2.0

- Add the experimental `thlab repair` workflow with step replay, conditional action probes, reversible edits, matched controls, sealed decisions and read-only status.
- Separate assisted evidence from teacher-free comparisons on 108 synthetic cases. The initial weight and hybrid screens failed to improve verified success. No model update ships.

- Preserve correct validation cases, grounding and response validity. Compare joint edits with the active harness. Fix false numeric matches and isolate older scores.
- Require verified ReAct milestones and guard completions and invalid calls. Show held-out trade-offs separately.
- Add `thlab campaign`, read-only campaign status, per-episode progress, actionable errors and compact `demo` and `run` output.

## 1.1.0

- Add experimental ReAct campaigns with a manual or SDK teacher, bounded tools, development-only diagnosis, sparse WSP controls and independent student replay.
- Add 12 synthetic task families, paired metrics, regression and resource gates, integrity checks and a portable freeze manifest. No model weights are distributed.
- Include the reporting and reliability changes from 1.1.0rc1. Existing CLI commands and locked research aggregates are unchanged.

## 1.1.0rc1

- Add read-only JSON and Markdown summaries of completed local optimization runs. Summaries compare validation arms, promotion checks, control results, and token efficiency. They identify both the selected checkpoint and the current checkpoint after rollback.
- Keep raw prompts, responses, and teacher details out of shareable summaries. Verify report integrity for runs that record a digest and distinguish older supported records without one.
- Improve CLI preflight, completed-run recovery, checkpoint export durability, signed-decimal scoring, and exact paired p-values. Exercise all three CLI modes from clean wheel and source-distribution installs.
- Keep the frozen experimental results and the v1.0.0 stable release as separate records.

## 1.0.0

- Add fingerprinted, resumable local runs with complete-arm caches, atomic state, retryable teacher errors and CLI deadlines.
- Harden snapshot loading, strict proposal parsing, tensor permissions, overlay validation and checkpoint export.
- Add an optional input-token promotion limit, paired uncertainty summaries and a descriptive validation frontier.
- Document verified MLX support, unsupported model formats, credential handling and artifact limitations.
- Package sources and wheels with local checksums. Provide CI, reproduction tools, public aggregate research evidence and a separate compatibility matrix.

The public v1.0 series builds on the separately preserved 0.1.2 research companion. Existing aggregate results were carried forward unchanged.
