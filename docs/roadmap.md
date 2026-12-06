# Development roadmap

Tensor Harness Lab has a testable local workflow for evaluating and deploying a single teacher proposal. The locked study found token savings alongside an accuracy regression, and its internal weight edit tied the original model. The priorities below build on those results without changing the frozen experiments.

| Priority | What to add | Acceptance check |
| --- | --- | --- |
| 1 | A read-only `thlab report` command for a saved run, with a Markdown view and machine-readable output | Explain gate outcomes and controls. Show accuracy, grounding, and tokens per correct answer. Distinguish the selected candidate from the current checkpoint after rollback. Exclude raw prompts and model responses from shareable reports. |
| 2 | A tested custom-task example that a contributor can run end to end | A clean install starts from user-editable JSON, rejects overlapping splits, and reaches teacher-free deployment with the deterministic fixture. Explain how to repeat it with a cached MLX model. |
| 3 | A reproducible Apple Silicon smoke job and release attestations | Keep the default CI model-free. Pin and document the cached snapshot for hardware checks, run native BF16 edit/restore separately from quantized inference, and verify signed build provenance for release files. |
| 4 | An extensible retrieval-policy interface and a strong conventional baseline | Introduce a second policy implementation only after both policies pass the same token budgets, citation checks and immutable evaluation fixtures. Any new research claims require separately locked evaluation. |
| 5 | A second backend only after the adapter contract is exercised independently | Require parity on token accounting, temporary tensor restoration, checkpoint fingerprints and unsupported-format errors before advertising another backend. |

Keep packed quantized editing and additional teacher optimization rounds experimental. Prioritize observable diagnostics and repeatable installation ahead of an expanded model matrix.
