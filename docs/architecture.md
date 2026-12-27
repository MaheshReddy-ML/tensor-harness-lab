# Architecture and validation

## Local execution paths

```mermaid
flowchart LR
    T[Text adapter] --> H[Budgeted context] --> A[Answer and visible sources]
    P[Local pack] --> V[Check splits and permissions]
    V --> R[Independent ReAct episodes]
    R --> S[Private episode store]
    S --> C[Paired aggregate report]
    D[Completed repair study] --> C
```

The [text SDK](sdk.md) uses the supplied adapter directly. The [pack runner](packs.md) calls the same ReAct engine as the research workflow with explicit action permissions and a shared budget. It compares two policies without invoking a teacher, modifying weights or promoting a checkpoint. The original teacher proposal and evidence gates below remain available for optimization.

## Developer-controlled inputs

An experiment receives a student adapter, a baseline harness, development and validation tasks, a separate unrelated regression suite, a teacher and explicit tensor permissions. A run uses one proposal and a private output directory. The same run can resume complete arms under a matching fingerprint. Another development iteration uses a new run and records model, data and version hashes. Freeze all execution choices before constructing or opening an external final suite. The optimizer and teacher have no final set parameter.

The benchmark JSON is an array of records with `id`, `question`, `documents` (an object keyed by stable IDs), `answer`, optional `support` (an array of source IDs), optional `group`, and optional `budget`. Items already used in other supplied splits are rejected by case ID or question-and-documents fingerprint. This check does not establish semantic independence or detect pretraining overlap. Keep duplicate questions with different source streams visible in a separate audit.

## Modules

| Module | Responsibility |
| --- | --- |
| `backend` | Student protocol, native dtype preservation, text formatting, generation and last-position activation capture. |
| `teacher` | File and local MLX teachers with bounded evidence input. SDK adapter accepts other trusted teachers. |
| `weights` | Contrast collection, bounded tensor instructions, rank-one random controls and restoring model state after trials. |
| `harness` | FIFO or lexical retention, extractive compaction, optional student-requested archive retrieval and compaction, rendering and token accounting. |
| `benchmark` | Exact match, support visibility, citation counts, grounded accuracy, resources and paired exact comparisons. |
| `optimize` | Staged proposals, validation against the strongest accepted stage, unrelated regression gate and audit records. |
| `checkpoint` | Base-bound immutable overlay, integrity checking and atomic active-version pointer. |
| `evidence` | [Offline study validation](evidence.md), literal excerpt labels and split separation for document answers. |
| `cli` | Configuration, teacher-free inference, paired held-out benchmarks, inspection and rollback. |

A new adapter implements `Student`. Inference-only use requires tokenization, prompt construction, generation and a stable model-and-numeric-configuration fingerprint. Weight runs additionally require native snapshot/restore, a dense read view, a checked native write, and a module activation hook when contrast probes are used. The [experimental CPU adapter](compatibility.md#experimental-cpu-adapter) uses PyTorch and Transformers through the SDK. Adapters are trusted host code and must match the text-only research scope. MLX activation capture targets named projection submodules accepting one array. It records the input and output at the last token. Stateful adapters are used from one thread at a time.

## Teacher program schema and trust boundary

A proposal is one JSON object with optional `harness`, `edits` and `rationale`. The teacher sees bounded development traces, the intervention schema, allowlisted matrix summaries and aggregate contrast magnitudes. The host supplies identifiers and paired development case IDs in `probes`; the teacher can choose from those probes. The request includes development gold answers for failures. Validation, regression and final answers and unrestricted file paths are absent.

- `project_out` selects a named contrast, a permitted tensor, a number of columns, and a strength in (0,1]. Columns are ranked by absolute mean input-feature contrast. The output direction comes from the mean write contrast.
- `rank_one` specifies a permitted tensor, explicit columns and bounded left and right vectors with a strength in (0,1]. It writes the corresponding outer product.
- `harness` may propose retention, output instructions, extractive compaction length or the number of student actions. It cannot change the input budget, decode cap, model snapshot or document cap.

For example, with a developer-provided `tag-contrast` probe and appropriate column permissions:

```json
{
  "edits": [
    {"op": "project_out", "tensor": "model.layers.7.mlp.down_proj.weight",
     "probe": "tag-contrast", "count": 32, "strength": 0.5}
  ],
  "rationale": "Measure whether suppressing the observed write direction improves paired validation."
}
```

The tensor runtime is a closed declarative interpreter. Program inputs have no Python execution, imports, callbacks, loops, dynamic paths, filesystem access or network operations. Host-owned NumPy kernels receive bounded arrays only. Duplicate and unknown fields are rejected. Byte size, instruction count, total matrix read entries, column count, writes and perturbation norm are bounded. This is a language-level capability restriction. Python SDK teachers and adapters are trusted extensions. A caller that needs arbitrary teacher-authored Python would need an independently isolated executor. This release does not provide that feature. It also does not claim resilience to compromise of the host interpreter or its dependencies.

## Promotion and statistics

The default gate requires at least 32 validation cases, at least +1 absolute accuracy point, two-sided exact paired McNemar `p <= 0.05`, and no lost previously correct unrelated regression cases. Validation must retain previously correct answers. Both validation and unrelated cases must retain grounded answers and schema validity. A weight edit is measured against the active checkpoint after any accepted policy. For WSP the gate also requires strict net wins against both matched random controls. Controls are matched before native rounding. Runtime reports give actual stored change counts and native perturbation norms when the backend exposes them. These are operational promotion checks, not a confirmatory multiplicity procedure.

Starting in 1.6, if an exact match lacks annotated support, a second comparison gives that match zero credit. The candidate must meet the configured gain and paired significance requirements under both scores and beat each matched control on both. Unannotated tasks retain exact-match grading. When these scores can differ, the report includes support-adjusted comparisons alongside the original results. This check uses the benchmark's existing grounding rule. For a stricter citation set and passage check, see [evidence labels](diagnostics.md#check-labeled-evidence-offline).

- Harness-only compares the candidate with the original harness and weights.
- WSP-only holds the baseline harness fixed and compares original, target and two controls.
- Joint first tests harness changes, then compares the target and controls on whichever harness the first stage retained. The regression reference follows the accepted harness as well. If weight programming fails, the accepted harness becomes the deployable result.

All compared arms use the same case list, model and generation budgets. When student context actions are enabled, responses may select different context histories. Inference logs attribute actions to the harness or the student. Exact match is signed-integer aware. Grounded accuracy requires visible annotated support but accepts extra citations. Support visibility is measured at record level. Latency and peak allocator memory are local telemetry and output token counts are re-encoded by the tokenizer. The framework reports a descriptive paired normal interval. It does not implement the manuscript’s stratified bootstrap. Pin analysis requirements before evaluating a new protocol.

## Checkpoints and rollback

A checkpoint directory records the base fingerprint, harness settings, parent, and hashes for each changed tensor. The stored overlays hold the native-rounded values as portable float32 arrays. The same base and numerical settings are required when loading. Model files remain in the caller's immutable local snapshot. Checksum validation guards against accidental corruption and mismatch. It is not a digital signature for third-party checkpoints. The `CURRENT` pointer changes atomically after a successful write. SDK inference temporarily applies verified overlays and restores the resident model on exit. Direct source checkpoints are preserved, and the release includes no fine-tuned or edited model weights.

## Repair studies

```mermaid
flowchart TD
    R[Student reasons] --> A[Validate action and arguments]
    A --> O[Observe lookup, calculation or rejection]
    O --> U[Update bounded context]
    U --> R
    U -->|Development failure| L[Find earliest observable divergence]
    L --> P[Counterfactual replay and optional activation probes]
    P --> T[Teacher compares hypotheses]
    M[Experiment ledger] --> T
    T --> W[Targeted rank-one edit and random controls]
    T --> H[Harness repair]
    T --> J[Joint trial]
    T -->|Abstain| B[Keep accepted adaptive policy]
    W --> X[Isolated boundary replay and rollback]
    H --> X
    J --> X
    X --> M
    X --> S[Seal proposal and screen without teacher]
    S --> V[Paired development, validation and regression]
    V --> F[Lock selection and run fresh teacher-free test]
    F -->|Gate failure| B
    F -->|Pass| D[Independent student]
    B --> D
```

The [repair workflow](repair.md) reuses the ReAct loop, deterministic tool environment, sparse edit compiler and teacher adapters. The teacher is a file or trusted SDK provider. Development replay reconstructs a prefix at a completed step boundary. The original rollout can finish before that reconstruction. No external action is repeated. MLX uses fresh generation state and temporary hooks. The rank-one program uses the output contrast between two development prompts and up to four permitted input features. Two doses and two same-column random seeds test sensitivity. Native digests verify patch application and restoration.

The teacher never participates in comparison arms or fresh inference. Only the development branch of this diagram can request a proposal. Each patch is reapplied transiently from the measured program under the pinned base fingerprint. The active checkpoint in the separate optimization API is unaffected. A single-position activation replacement is a local diagnostic. Automatic attribution of hidden reasoning mechanisms and unconstrained online weight editing remain outside this workflow.

## Limitations

The released mechanism supports two numerical edit operators, short development contrasts, greedy text generation and local cached MLX snapshots. Advanced activation interchange, autonomous multi-round teacher search, hardware containment for arbitrary code, standalone model-weights export, general coding-agent tools, and PyTorch integration are outside this release. Case grouping and resource telemetry are available. Population-level statistical conclusions depend on independent data and adequate sample sizes. The research paper is a separate record of the experiments completed before the framework.

## Optional recursive experiments

[Bounded recursive improvement](rsi.md) uses the same text adapter, harness and
evidence grader. It has a separate research history and leaves optimization,
ReAct, repair and the active model checkpoint untouched.
