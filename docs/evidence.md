# Validate a local evidence dataset

Before a model sees any held-out question, check its label, sources and separation from development. This offline workflow is for document answers with citations. Use [editable packs](packs.md) for ReAct tool calls.

```sh
thlab evidence init study --format text
thlab evidence validate study/cases.json --format text
```

The starter creates a fresh directory with four synthetic cases and a matching [replay file](#replay-saved-replies). Replace them with data you are allowed to use. The command refuses to overwrite an existing directory. Keep the directory outside the checkout. A validation run reads only local files. It uses no model, teacher, network, checkpoint or optional dependencies.

Use `thlab evidence validate study/cases.json --against prior/cases.json` to check a second dataset, including same-named splits across studies. JSON is the default. A successful check exits 0 and reports only counts and a full SHA-256 digest of the file bytes. Text shows a digest prefix. Invalid inputs exit 2. A successful preflight establishes structural consistency. It cannot verify consent, semantic entailment or the absence of training contamination.

## File format

The version 1 UTF-8 JSON object has three fields.

| Field | Requirements |
|---|---|
| `version` | Integer `1` |
| `sources` | One to 64 source IDs. Each maps to a `revision` and `license` as nonempty strings up to 256 characters. Use a pinned revision or hash and an applicable license or permission reference. |
| `splits` | Nonempty `dev`, `validation`, `test` and `regression` arrays. Maximum 1,024 cases across the four splits and 8 MiB for the file. |

Each case has exactly these fields. This synthetic example illustrates a label with two required sources.

```json
{
  "id": "trip-1",
  "source": "timetable",
  "family": "connections",
  "question": "Which platform serves the onward train from Vale?",
  "documents": {
    "a": "The onward service from Vale is the Fern express.",
    "b": "The Fern express leaves from platform 6."
  },
  "answer": "6",
  "support": {"a": "from Vale is the Fern express", "b": "platform 6"}
}
```

Declare `timetable` in `sources`. Use ASCII letters, digits, underscores or hyphens for source and case IDs up to 80 characters and document IDs up to 48. Case IDs are unique ignoring case. Source declarations must be used. A family is a nonempty name up to 128 characters. Group correlated questions together, such as questions about one article. A support label maps every required document ID to a literal excerpt from that document. Check the [grading contract](diagnostics.md#check-labeled-evidence-offline) and have someone verify that the excerpts actually justify the answer.

The validator normalizes Unicode, case, whitespace and punctuation for overlap checks. A question cannot repeat. A family, a question template with digits replaced, or a whole passage including a distractor must stay in one split. These conservative checks may flag boilerplate and miss paraphrases. Review the data before freezing it. Original strings, source order and exact grading remain unchanged.

## Python

```python
from pathlib import Path
from tensor_harness_lab.evidence import load_evidence

study = load_evidence(Path("study/cases.json"))
print(study.summary())
for case in study.cases:
    question, documents = case.question, dict(case.documents)
    # Pass only question and documents to the student. Keep case.label for scoring.
```

Record the full digest before collecting responses. Freeze the model revision, harness, controls, code, split counts and rejection thresholds separately. A digest detects changes relative to a trusted copy. It does not authenticate authorship. Avoid publishing private hashes if they could identify sensitive data.

## Replay saved replies

Check a complete set of answers offline without running a model or changing a checkpoint. `init` includes synthetic replies with a formatting failure and a wrong answer. You can also enter `/evidence` in the interactive terminal for a temporary example, or `/evidence study` to read the two files in that directory.

```sh
thlab evidence replay study/cases.json study/replies.json --format text
```

The text view shows verified counts before and after [citation rendering](diagnostics.md#replay-explicit-source-ids), including gains and losses on the same replies. Omit `--format text` for aggregate JSON with exact, invalid and verified counts, [diagnoses](diagnostics.md#report-the-diagnosis-without-response-text), changed serializations and cap hits by split. Neither view includes answers, source IDs, case IDs, family names or passages. Exit 0 means the replay succeeded, even if an answer failed. Invalid evidence exits 2. This report makes no promotion decision.

For new cases replace the example capture completely. The version 1 replies file contains `sha256` from the dataset preflight and a `replies` object keyed by case ID. Include each case exactly once. Editing even whitespace in the dataset invalidates the binding. Maximum file size is 16 MiB. Each entry has four fields.

| Field | Meaning |
|---|---|
| `raw` | Original reply string, up to 65,536 characters. The original grader's 32,768-character limit still applies. |
| `context` | Map of actually retained IDs to the literal text seen by the student. An empty map is valid after full eviction. Each supplied passage must be an unchanged document or a contiguous substring. Rewritten or reordered excerpts require a separate evaluation. |
| `final_output_tokens` | Last call's nonnegative integer count, at most the cap. Do not substitute the total across calls. |
| `generation_cap` | Configured final limit, from 16 to 131,071 tokens. |

## Collect a new study in memory

Keep raw replies and context private. Use the final call's output count and actual retained passages for every observation.

For a **new** evaluation, decide on the policy and freeze your dataset first. The example below makes one generation per case using your local `student` adapter, then compares raw and rendered grades in memory. Start with the [fixed SDK example](sdk.md#text-inference) to exercise the interface without model weights. Its hard-coded citation will fail on the starter cases. Keep an existing capture for offline replay instead of generating again.

```python
from pathlib import Path
from tensor_harness_lab import Harness
from tensor_harness_lab.evidence import load_evidence, replay_evidence
from tensor_harness_lab.harness import answer_with_context

study = load_evidence(Path("study/cases.json"))
policy = Harness(retention="lexical", generation_cap=80)
observations = {}
for case in study.cases:
    raw, context, _, usage = answer_with_context(
        student, policy, case.question, dict(case.documents),
        include_final_tokens=True,
    )
    observations[case.id] = {
        "raw": raw,
        "context": context,
        "final_output_tokens": usage["final_output_tokens"],
        "generation_cap": policy.generation_cap,
    }

capture = {"version": 1, "sha256": study.sha256, "replies": observations}
summary = replay_evidence(study, capture)
print(summary["splits"]["test"]["verified"])
```

The adapter receives the question and documents. Keep labels and provenance out of the prompt. Binding a capture to a digest detects a mismatched dataset. It cannot prove that the supplied context is genuine or that the model was independent. Keep the model revision, harness, evaluation method and decision rules in a separate [experiment record](../research/independent-protocol.md).

### Measure source selection

An incorrect answer can cite all the right passages. Compare source choice
separately on the same local replies, without another model call.

```sh
thlab evidence replay study/cases.json study/replies.json --sources --format text
```

Inside `thlab`, use `/sources` for a temporary example or `/sources "my study"`
for a folder containing `cases.json` and `replies.json`. The view adapts to
narrow terminals. **IDs** counts exact citation sets, while **Full** also
requires all annotated excerpts. Use `/evidence` for verification alone.

Omit `--format text` for the counts in `splits.<split>.raw.sources` and
`splits.<split>.rendered.sources`. In Python, pass `sources=True` to
`replay_evidence`. The default report and verification rules stay unchanged.

| JSON field | Counts one reply when |
|---|---|
| `exact_ids` | The citation list names exactly the required IDs once each, in any order. |
| `complete` | The IDs match and all annotated excerpts are in the actual retained context. |
| `missing` | A readable list omits at least one required ID. |
| `extra` | A readable list names at least one ID outside the required set. |
| `duplicate` | A readable list repeats an ID. |
| `unknown` | A readable list names an ID outside the retained context. |
| `unreadable` | The reply lacks a nonempty list of nonblank ID strings in a strict JSON object within the grading limit. |

Counts can overlap. A missing document can produce both an exact set of IDs
and an unknown ID. An unreadable list is counted separately from missing IDs.
Source checks ignore the answer, even when it is absent. The ordinary
`invalid` and `verified` fields still apply to the whole response. In the
starter, the regression reply selects its complete evidence but answers
incorrectly. No individual source, question or reply is printed.
