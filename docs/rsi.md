# Bounded recursive improvement

**Question.** Can a small, frozen student answer more questions with complete
evidence when its next context policy depends on measurements from earlier
generations? The unit of change is a named policy in a private research run.
There is no training, code generation, external teacher or deployment step.

[Read the first generation log](../research/rsi-results.md) and the
[annotated follow-up](../research/pressure-results.md).
Guided and random trials each verified 3 of 72 validation answers, tying
both fixed controls. The original lexical parent survived all three rounds
in each run.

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
- The [same roadmap](roadmap.md) records the separate source, tool-use and
  CPU results. The first pilot used generated cases. The annotated follow-up
  uses new questions with upstream labels and still needs independent review
  for any capability claim.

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

## Check development inputs before search

`thlab rsi plan` checks structure and cost offline. With the MLX extra, use
`probe` to see whether compaction changes any final prompt tokens before
collecting answers. It loads a local snapshot and validates the whole dataset.
Only the dev rows reach the prompt builder. A development diagnostic has no
selection or approval path.

```sh
python research/probe_inputs.py "$PRIVATE/probe.json"
thlab rsi probe "$PRIVATE/probe.json" --model "$MODEL" --format text
thlab rsi probe "$PRIVATE/probe.json" --model "$MODEL" --check-controls --format text
```

Use a new path for the synthetic fixture. For real work, supply your own
[version 1 file](evidence.md) and use `--against PRIOR.json` to check overlap.
Up to 64 development rows are allowed. A probe compares all six settings to
the matching FIFO or lexical control, including changes at equal length.
Support gained or lost counts transitions in **all required excerpts present**
in the final context. It says nothing about the correctness of an answer.
If no inputs changed, inspect passage lengths and context pressure before
starting an expensive trial.

The default uses zero generations. `--check-controls` generates exactly two
fixed control replies per development case, at most 128 calls and 40,960
logical tokens. The CLI deadline is 900 seconds unless set with `--seconds`
(1 to 7,200). No files are written by the probe. The default JSON report
also includes the dataset and model fingerprints, per-category counts,
diagnoses, costs and input changes by number of required sources. Check
for successes on unrelated examples and missing evidence before freezing a
study. Keep development examples out of future protected sets.
[See the local probe results](../research/probe-results.md).

## Run and inspect the experiment

Use the source checkout containing this command. Planning, grading tests and
report inspection use the core install. Local inference requires Apple Silicon,
the MLX extra and a trusted local text checkpoint. There is no model download
or external service in this command. For the measured run, use the revision
and runtime in the [lock](../research/rsi-lock.json) at commit `0ceaee6`.

```sh
uv sync --locked --extra mlx --python 3.14
. .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B-MLX-4bit/snapshots/21457c6f51ed54a7c16e988c0844db973815c137"
PRIVATE="$(mktemp -d)/experiment"
python research/rsi_pilot.py "$PRIVATE"
thlab rsi plan "$PRIVATE/cases-17.json" --seed 17 --format text
for seed in 17 43 89; do
  thlab --no-animation rsi run "$PRIVATE/cases-$seed.json" --seed "$seed" \
    --model "$MODEL" --out "$PRIVATE/run-$seed" --format text || break
done
thlab rsi report "$PRIVATE/run-17" --format text
thlab rsi report "$PRIVATE/run-17" > "$PRIVATE/report-17.json"
```

Use `uv sync --locked` without the MLX extra on other machines. Run
`uv run --frozen pytest -q tests/test_rsi.py` for deterministic controls,
interruption, rollback and failure paths. Run
`uv run --frozen python research/audit_locked_results.py research` to verify
the original evidence without additional inference.

For a separate study, replace the generated file with a
[version 1 evidence dataset](evidence.md) and check usage permissions.
Use the same `--against PRIOR.json` on plan and run to exclude an earlier study.
Use at least two distinct validation families per generation. Confirm the
family assignments and unrelated tasks make scientific sense. Planning screens
structural overlap, not paraphrases, training exposure or false annotations.
Do not use any final study to choose another candidate or tune a threshold.
The operator controls access to the private inputs. The local study command
cannot prevent an operator from creating another run with the same data.

| Setting | Default | Limits and meaning |
|---|---:|---|
| `--generations` | 3 | 1–6. One distinct proposal per search per generation. |
| `--patience` | 3 | 1–6 consecutive rounds without either search advancing. |
| `--seed` | 17 | Unsigned 32-bit integer. Controls random search, validation-family order and within-case scheduling. |
| `--calls` | 512 | 1–16,384 physical calls including one unrelated warm-up. |
| `--tokens` | 163,840 | 1–5,242,880 logical input plus re-encoded output tokens. |
| `--seconds` | 900 | 1–7,200 wall seconds. CLI worker deadline includes loading. Direct SDK use can check only between calls. |

Planning reserves worst-case physical calls and the full window for each call.
The three-round example reserves 333 calls and 106,560 tokens per seed.
One cached measurement can serve both search strategies. Each trial is charged
the same logical candidate allowance over the same cases. Per-generation
`used` counts are cumulative physical costs. Do not sum them. Inference times
exclude prompt construction, unlike total wall time. MLX reports an allocator
peak and may lack processed-token counts. Missing processed counts remain null.
Missing required telemetry or an observed peak above 8 GiB aborts the run.

### Read a decision and restore a checkpoint

In an interactive session, use `/report "my study/run-101"` to see the stage,
active policy and number of rounds. For a sealed test, the summary identifies
diagnostic trials, approval status and costs. A verified prefix without a
test is marked incomplete. Use `/report` again for the last successful view.
This view cannot start inference, approve a trial or change a checkpoint.
Use `thlab rsi report RUN` for the complete journal summary and digest.

A policy name such as `lexical-32` means lexical retention and at most 32
tokens per compacted document. Zero disables compaction. For a given search,
read `generations[].strategies` for the parent, hypothesis, comparisons, all
reasons and inherited policy. Validation columns show strict verified counts
on a different block at each round. They are not a learning curve. Each
observation includes single-source and multiple-source summaries. Generated
text, private IDs, labels, questions and passages stay out of the run history.

The CLI takes an exclusive writer lock. It writes numbered, read-only JSON
events with a digest of the previous event and a digest of the current record.
A rejected trial keeps the previous parent. Completed rounds survive an
interruption. Inspect the saved prefix with `report`. No incomplete run can
be approved or automatically retried. Never resume discovery from a sealed test.
Keep the original directory and use a new study after a failed run. A hard kill
during loading can leave no journal. Compare the reported digest with a saved
external copy to detect removal of a valid suffix.

A passing final report only makes a policy **eligible for review**. The pilot is
too small to qualify. For a future eligible study, check every comparison,
source annotation and budget. An operator can then explicitly run
`thlab rsi approve RUN --digest REVIEWED_TEST_DIGEST`. To undo that local
choice use `thlab rsi rollback RUN --digest REVIEWED_APPROVAL_DIGEST`.
Both append records. The original policy and all trial evidence survive.
Approval is single-use and bound to the reviewed report. It depends on control
of the local account, not a remote identity or signature.

```python
from pathlib import Path
from tensor_harness_lab.rsi.study import restore

# student is the trusted MLXStudent for this experiment.
policy = restore(Path("RUN"), student.fingerprint(refresh=True))
```

This returns the run's active research harness for that base. Before approval
and after rollback it returns the initial lexical control. The ordinary
`Harness()`, optimization checkpoint store and installed model remain untouched.

### Code map

- [Read-only context and ReAct observations](sdk.md#observe-context-and-reasoning-policies-together)
  use one comparison schema. This reporting adapter was added after the pilot
  and has no path to proposal generation or approval.
- `rsi.policy.Module` defines the trusted integration surface. `Context` maps
  opaque IDs to frozen `Harness` values. `Search` accepts immutable
  `Development` summaries and advances on a host-owned validation decision.
- `rsi.experiment.prepare` and `Runner` partition cases, allocate costs and
  execute predictions. `rsi.evaluation` converts a prediction into a paired
  observation and applies the immutable gate. Only the host can grade.
- `rsi.study` connects the layers and seals the test. `rsi.journal` stores
  the history. A new integration must be reviewed and wired by the host.
  The only version eligible for approval here is `context-v1`.
