# Validate a local evidence dataset

Before a model sees any held-out question, check its label, sources and separation from development. This offline workflow is for document answers with citations. Use [editable packs](packs.md) for ReAct tool calls.

```sh
thlab evidence init study --format text
thlab evidence validate study/cases.json --format text
```

The starter creates a fresh directory with four synthetic examples. Replace them with data you are allowed to use. The command refuses to overwrite an existing directory. Keep the directory outside the checkout. A validation run reads only local files. It uses no model, teacher, network, checkpoint or optional dependencies.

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
