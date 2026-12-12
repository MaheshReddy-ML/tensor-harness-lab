"""Issue 49. A representation change cannot invent sources or repair an answer."""

import json

import pytest

from tensor_harness_lab.harness import EvidenceLabel, check_citations

CONTEXT = {"log": "Metal: tin.", "note": "Shipment confirmed."}
LABEL = EvidenceLabel("tin", {"log": "Metal: tin."})


def render(raw):
    from tensor_harness_lab.citation_format import render_citations

    return render_citations(raw, CONTEXT)


def test_fenced_objects_strict_before_and_after():
    raw = '```json\n{"answer":"tin","citations":[{"source_id":"log","source":"Metal: tin."}]}\n```'
    assert LABEL.check(raw, CONTEXT) == "malformed_response"
    result = render(raw)
    assert json.loads(result) == {"answer": "tin", "citations": ["log"]}
    assert LABEL.check(result, CONTEXT) == "matched_evidence"
    assert render(result) == result
    assert LABEL.check(raw, CONTEXT) == "malformed_response"


@pytest.mark.parametrize(
    "citation",
    [{"source_id": "log"}, {"source_id": "log", "source_text": "tin."}, "log"],
)
def test_wrong_answer_stays_wrong(citation):
    raw = json.dumps({"answer": -17, "citations": [citation]})
    result = render(f"```\n{raw}\n```")
    assert LABEL.check(result, CONTEXT) == "wrong_answer"
    assert json.loads(result)["answer"] == -17


def test_preserve_all_ids_order_and_exact_answer():
    raw = '{"answer":" 007 ","citations":[{"source_id":"note"},{"source_id":"log"}]}'
    result = render(raw)
    assert json.loads(result) == {"answer": " 007 ", "citations": ["note", "log"]}
    assert (
        EvidenceLabel("007", {"log": "tin."}).check(result, CONTEXT) == "extra_citation"
    )


@pytest.mark.parametrize(
    "citations",
    [
        [{"source_id": "log", "source": "invented"}],
        [{"source_id": "log", "source": "Shipment confirmed."}],
        [{"source_id": "log", "source_text": " "}],
        [{"source_id": "log", "source": "tin.", "source_text": "tin."}],
        [{"source_id": "log", "id": "note"}],
        [{"source_id": "unknown"}],
        [{"source_id": 1}],
        [{"source_id": "log"}, {"source_id": "log"}],
        [{"source_id": "log"}, "note"],
        ["log", "log"],
        ["[log]"],
        [],
        None,
    ],
)
def test_ambiguous_or_unverifiable_citations_unchanged(citations):
    raw = "```json\n" + json.dumps({"answer": "tin", "citations": citations}) + "\n```"
    assert render(raw) == raw


@pytest.mark.parametrize(
    "raw",
    [
        '  { "answer": "tin", "citations":["log"] }\n',
        '{"answer":"tin","answer":"iron","citations":[{"source_id":"log"}]}',
        '{"answer":true,"citations":[{"source_id":"log"}]}',
        '{"answer":"tin","action":"get","citations":[{"source_id":"log"}]}',
        '```python\n{"answer":"tin","citations":["log"]}\n```',
        'Here is the answer: {"answer":"tin","citations":["log"]}',
        '```json\n{"answer":"tin","citations":["log"]}',
        '{"answer":"tin","citations":[{"source_id":"log"}]} ' + " " * 32768,
        "[" * 2000 + "]" * 2000,
    ],
)
def test_strict_or_unrecognized_replies_preserved(raw):
    assert render(raw) == raw
    assert check_citations(render(raw), tuple(CONTEXT)) == check_citations(
        raw, tuple(CONTEXT)
    )
