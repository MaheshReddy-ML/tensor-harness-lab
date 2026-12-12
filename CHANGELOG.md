# Changelog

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
