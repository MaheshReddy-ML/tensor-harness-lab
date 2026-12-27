# Bounded recursive improvement

**Question.** Can a small, frozen student answer more questions with complete
evidence when its next context policy depends on measurements from earlier
generations? The unit of change is a named policy in a private research run.
There is no training, code generation, external teacher or deployment step.

## Repository assessment

The starting point is the 1.7 development tree at `190097a`. The text SDK and
CLI already separate generation, context construction and grading. The portable
core has one numerical dependency. MLX is optional on Apple Silicon. The
[CPU adapter](compatibility.md) remains experimental and SDK-only. The existing
optimizer has one proposal per run. [Campaigns](astra.md) support multiple
teacher diagnoses and [repair](repair.md) supports bounded replay, screening and
a final freeze. Those workflows own their own checkpoints and protocols. There
is no need to change them to study a teacher-free, multi-generation search.

- In the [locked study](harness_generalization.md), optimized context cut mean
  input from 6,517 to 4,629 tokens and reduced exact answers from 43 to 21 of
  384. The separate frozen weight comparison tied at 44/96 exact and 25/96
  grounded. A low token count cannot override a lost answer.
- The earlier local joint pilot (`phase3_joint_wsp_context/REPORT.md` in the
  research archive) reached 8/16 exact versus 9/16 for the harness alone.
  Its validation gate failed and its final set was never generated. The local
  Phase 1 report also records locality losses for factual edits. Neither
  archive is a dependency or an input to this experiment.
- [Optional finish guidance](../research/finish-results.md) tied adaptive B on
  six verified answers in 32 confirmation cases. [Passage selection](../research/window-results.md)
  retained more excerpts without a verified gain. [Independent prompt tests](../research/independent-results.md)
  lost protected answers on two models. Prior cases stay out of this search.
- Fresh human-checked source selection, separate tool-use studies and broader
  CPU coverage remain open on the [same roadmap](roadmap.md). The pilot uses
  new generated examples and cannot complete any of those milestones.

## Components and boundaries

```mermaid
flowchart TB
    L6["6 · future selector research"] -. "new reviewed protocol only" .-> L2
    L5["5 · finite controller"] -->|"parent + development aggregates"| L2["2 · hypothesis and policy ID"]
    L2 -->|"closed menu"| L3["3 · budgeted trials"]
    L3 --> L0["0 · existing student and context harness"]
    L0 --> L1["1 · observations"]
    L1 --> L4["4 · independent grading and gates"]
    L4 -->|"validated parent or rejection"| L5
    L4 -->|"sealed test verdict"| H["Human review and local activation"]
    L3 --> J["Append-only run history"]
    L4 --> J
```

**Layer 0** runs independently. **Layer 1** records exact, fully verified and
invalid outcomes, evidence availability, failure diagnoses, actions, calls,
context use, input/output, processed tokens when available, latency and peak
memory. Paired retained and lost answers are behavioral retention measures.
Phase A uses one call and no reasoning tools. It cannot measure an internal
knowledge change. **Layer 2** sees only development summaries, attempted
policies and its current parent. It records the problem, evidence, intervention,
expected effect, risk, evaluation and budget. **Layer 3** runs the same student
and budgets for both strategies. **Layer 4** owns labels, split allocation,
grading, promotion and the final seal. **Layer 5** inherits a candidate only
after screening and cannot reopen discovery after test. **Layer 6** is a
research question for a future protocol.

```mermaid
sequenceDiagram
    participant O as Operator
    participant E as Trusted evaluator
    participant C as Controller
    participant S as Frozen student
    participant J as Journal
    O->>E: Private evidence file, local snapshot and limits
    E->>J: Lock protocol, fingerprints and budget
    E->>S: Development questions and passages only
    loop Authorized generations
        E->>C: Development aggregates and parent
        C->>E: Two allowlisted candidate IDs and hypotheses
        E->>S: Paired inputs, fixed prompt and caps
        E->>E: Grade development, fresh validation and regression
        E->>J: Outcomes, rejection reasons and inherited policies
    end
    E->>J: Seal finalists and stop reason
    E->>S: Test cases once per distinct policy
    E->>J: Aggregate comparisons and eligibility
    O->>J: Review exact digest before any local approval
```

## Module integration contract

Use a trusted host adapter for each new module. Expose versioned finite policies,
an initial policy, fixed controls, a bounded prediction function and a pure
proposal function over development observations. Keep the observation format
and paired evaluator independent of proposal logic. Version changes in task
semantics require a reviewed grader and a new protocol. Never load an adapter,
callback, instruction or path from a proposed policy.

| Existing or planned capability | Observe and vary | Immutable boundary and evaluation | What a later generation may inherit |
|---|---|---|---|
| Text student, MLX, CPU, future checkpoints | Token counts, throughput, memory, invalid outputs. Vary only the host-selected study condition. | Pin model, tokenizer, thinking mode, numeric runtime, prompt and decoding. Check fingerprint and adapter conformance separately. | A compatible policy ID. Never transfer a tensor overlay across bases. |
| Context, archive and source selection | Excerpts, evictions, compactions and verified citations. Vary retention and compaction now. Consider retrieval or allocation later. | Hold document order, window, action permission, labels and citation rules fixed. Compare FIFO, lexical and matched ablations. | Validated context settings. |
| Adaptive reasoning, ReAct, packs and paired reports | Milestones, steps, retries, verified successes and invalid actions. Later test depth, termination or evidence priority. | Keep tools, argument checks, per-step and cumulative caps, task hashes and grading protected. Compare standard and adaptive B on fresh families. | Only screened bounded flags. |
| Teacher-free adaptation, campaign and repair | Development failures, alternatives, attempt costs, replay and transfer. Later compare guided and unassisted proposals. | Assisted traces remain diagnostic. Exclude teacher, labels and replay from student evaluation. Keep existing attempt limits and final freezes. | Accepted policy and development evidence, never a teacher answer. |
| WSP, probes, optimizer, joint experiments and checkpoints | Locality, native changes, norms, rollback and interactions. Future explicit sparse operators only. | Preserve tensor permissions, restoration, unchanged and random controls. Test both components independently before a joint claim. | A separately approved base-bound overlay after Phase C. None in Phase A. |
| Evidence, benchmark, diagnostics, CLI, storage and future modules | Split quality, costs, diagnoses, aggregate differences and provenance. No tunable grading or infrastructure. | Private inputs and strict grading stay evaluator-owned. Test split rejection, timing, interruption, replay integrity and cold startup. | Only versioned evidence and compatible policy descriptions. |

## Interpretation and trust

Random search is ordinary hyperparameter optimization. An adaptive policy reacts
within a task. Self-reflection would require the student to critique its answer.
Evolutionary search would mutate or recombine a population. Here a fixed rule
selects a next trial from earlier evidence. A gain by one configuration is
evidence for that setting. A claim of progressive system improvement needs
replicated gains over strong, compute-matched controls across generations and
independent workloads. Improvement of the selector itself requires separate
held-out studies measuring discoveries per unit of compute.

The CLI runs local trusted code under a finite subprocess deadline. Its input
policy language contains no filesystem, network, code or tensor operation.
The proposer has no evaluation-data argument. This is a capability boundary
within reviewed Python code. It assumes the [local trust model](tensor-harness-lab-threat-model.md).
A malicious adapter, modified interpreter, privileged file writer, or operator
repeatedly testing the same data needs separate isolation and governance.
Use an external evaluator account for secret benchmarks. Hashes detect damage
relative to a trusted copy. Keep the final digest separately.
