# Integrate the Python SDK

Use `Harness` and `answer` to run one question with your own text adapter. There is no teacher or optimizer call on this path. For a usage check without installing NumPy, see [context-only imports](performance.md#context-only-use).

## Text inference

The minimal `TextStudent` protocol has a context limit, encode and decode methods, a prompt builder and a generation method. This example uses UTF-8 bytes as tokens and returns a fixed answer to illustrate the interface. A real adapter must count its own tokenizer's tokens and use its own chat format.

```python
from collections.abc import Sequence
from tensor_harness_lab import Generation, Harness, TextStudent, answer, check_citations


class Example:
    context_limit = 1024

    def encode(self, text: str) -> list[int]:
        return list(text.encode())

    def decode(self, tokens: Sequence[int]) -> str:
        return bytes(tokens).decode(errors="replace")

    def prompt(self, system: str, user: str) -> list[int]:
        return self.encode(system + "\n" + user)

    def generate(self, tokens: list[int], cap: int) -> Generation:
        text = '{"answer":"blue","citations":["record"]}'
        output = self.encode(text)[:cap]
        return Generation(self.decode(output), len(output), 0.0)


student: TextStudent = Example()
raw, visible, decisions, usage = answer(
    student, Harness(retention="lexical"), "Which color?",
    {"record": "The recorded color is blue."},
)
assert check_citations(raw, visible) == "visible_ids"
assert usage["calls"] == 1
```

To run the same adapter across labeled cases, see [in-memory evaluation](evidence.md#collect-a-new-study-in-memory).

The returned tuple contains raw text, visible document IDs, context decisions and telemetry. The caller owns the adapter and its resources. Serialize calls to mutable adapters. `Harness` validates budgets at construction. `answer` raises `ValueError` when the prompt cannot fit or the adapter reports a generation beyond the cap. An invalid return type raises `TypeError`. ReAct, `LocalTeacher` and the optional doctor probe enforce the same `Generation` contract. Return text, an integer output count within the requested cap, finite nonnegative elapsed seconds, and, when measured, finite nonnegative peak GiB and an integer count of processed tokens. An invalid generation stops the call before the model can be graded. Keep raw text and private inputs out of shared logs. [Citation validation](diagnostics.md) checks IDs only.

## Choose the next layer

- **Paired tasks.** Use [local task packs](packs.md) to run bounded ReAct actions with the same SDK and CLI implementation. The adapter also needs a stable fingerprint tied to the model, numerical settings and tokenizer. Compare [independent student episodes](paired.md) before considering any intervention.
- **Model overlays.** Use `Checkpoints.use(student)` as a context manager with a matching fingerprint. Store dense snapshots at native precision. Use fresh inference state, or implement `invalidate_cache()` when the adapter reuses state. The tensor engine calls this hook after applying a nonempty patch and after restoration, including exceptional exits.
- **Optimization.** `Student` adds the full tensor and checkpoint contract to `TextStudent`. [The optimizer guide](guide.md) documents proposals and gates. [Teacher-guided repair](repair.md) remains experimental. No teacher runs during independent student inference.

## Local evidence labels

```python
from tensor_harness_lab.harness import EvidenceLabel, answer_with_context

documents = {"record": "The recorded color is blue."}
label = EvidenceLabel("blue", {"record": "color is blue"})
label.validate(documents)
raw, context, decisions, usage = answer_with_context(
    student, Harness(), "Which color?", documents
)
assert label.check(raw, context) == "matched_evidence"
```

This uses the text adapter above. The context dictionary contains private retained text from the final call, including any truncation, eviction, retrieval or compaction. Use it directly for grading and avoid logging it. Pass the original documents to `validate` before inference. Passing them to `check` in place of the retained context could credit evidence the student never received. The regular `answer` API continues to return only the visible IDs. See [evidence labels](diagnostics.md#check-labeled-evidence-offline) for the exact grading rules.

## Observe context and reasoning policies together

The [bounded experiment](rsi.md) and [paired ReAct packs](paired.md) expose
a common aggregate comparison for analysis. These readers check the saved
evidence and perform no generation, file writes or policy selection.

```python
from pathlib import Path
from tensor_harness_lab.observations import context_comparisons, react_comparisons

context = context_comparisons(Path("completed-context-run"))
reasoning = react_comparisons(Path("completed-pack-run"))
for row in context + reasoning:
    print(row["module"], row["split"], row["candidate"]["policy"],
          row["verified"], row["candidate"]["tokens_per_verified"])
```

Both views report paired exact and verified changes, failure diagnoses, token
costs, time scope, peak memory and available module-specific measurements.
Missing metrics and undefined costs per success are null. Pack rows expose
completed episodes, attempted and invalid actions and retries. They preserve
the fixture flag. Context rows report mean window utilization and use the
trial's parent as baseline during search and the initial lexical policy for
test. A diagnostic test trial has no promotion authority. Keep repeated
development and regression cases paired. Do not pool episode time with
inference time or equate the two verification rules. Only the operator sees
these tables. The proposer receives development observations separately.
