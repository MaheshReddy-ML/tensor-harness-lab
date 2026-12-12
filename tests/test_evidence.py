"""Evidence labels stay out of inference and check the actual retained passages."""

import json
import sys

import pytest

from tensor_harness_lab import Checkpoints, Generation, Harness, cli, harness
from tensor_harness_lab.demo import ToyStudent

RAW = '{"answer":"42","citations":["ref"]}'
DOCS = {"ref": "Long preamble. The witness saw 42 seals.", "other": "Weather."}


def test_visible_source_can_lose_evidence(monkeypatch):
    student = ToyStudent()
    prompts = []

    def generate(tokens, cap):
        prompts.append(student.decode(tokens))
        return Generation(RAW, 1, 0)

    monkeypatch.setattr(student, "generate", generate)
    label = harness.EvidenceLabel("42", {"ref": "42 seals"})
    label.validate(DOCS)
    raw, shown, _, usage = harness.answer_with_context(
        student, Harness(document_cap=14), "How many?", DOCS
    )
    assert usage["calls"] == len(prompts) == 1
    assert "42" not in prompts[0] and "seals" not in prompts[0]
    assert harness.check_citations(raw, tuple(shown)) == "visible_ids"
    assert label.check(raw, shown) == "missing_excerpt"
    assert label.check(raw, DOCS) == "matched_evidence"


@pytest.mark.parametrize(
    "raw,reason",
    [
        ('{"answer":42,"citations":["ref"]}', "matched_evidence"),
        ('{"answer":"042","citations":["ref"]}', "wrong_answer"),
        ('{"answer":"42","citations":["other"]}', "missing_support"),
        ('{"answer":"42","citations":["ref","other"]}', "extra_citation"),
        ('{"answer":"42","citations":["ref","ref"]}', "duplicate_citation"),
        ('{"answer":"42","citations":["fake"]}', "unknown_citation"),
        ("broken", "malformed_response"),
    ],
)
def test_label_scoring(raw, reason):
    assert harness.EvidenceLabel("42", {"ref": "42 seals"}).check(raw, DOCS) == reason


def test_all_sources_and_excerpts_required():
    label = harness.EvidenceLabel("42", {"ref": "42 seals", "other": "Weather."})
    assert label.check(RAW, DOCS) == "missing_support"
    raw = '{"answer":"42","citations":["other","ref"]}'
    assert (
        label.check(raw, {"other": "42 seals", "ref": "Weather."}) == "missing_excerpt"
    )
    assert label.check(raw, DOCS) == "matched_evidence"


@pytest.mark.parametrize(
    "label",
    [
        {"answer": True, "support": {"ref": "42"}},
        {"answer": "42", "support": {}},
        {"answer": "42", "support": {"absent": "42"}},
        {"answer": "42", "support": {"ref": " "}},
        {"answer": "42", "support": {"ref": "sensitive missing text"}},
        {"answer": "42", "support": {"ref": 4}},
        {"answer": "42", "support": {"ref": "42"}, "unexpected": "private"},
        None,
        {"answer": "42", "support": {"ref": "42 seals"}},
    ],
)
def test_cli_evidence_preflight(label, tmp_path, monkeypatch, capsys):
    student = ToyStudent()
    store = Checkpoints(tmp_path / "store")
    store.activate(store.save(student, Harness(document_cap=14), {}))
    docs = tmp_path / "docs.json"
    docs.write_text(json.dumps(DOCS))
    path = tmp_path / "label.json"
    path.write_text(json.dumps(label))
    loads = []
    monkeypatch.setattr(student, "generate", lambda *a: Generation(RAW, 1, 0))
    monkeypatch.setattr(cli, "MLXStudent", lambda *a, **kw: loads.append(1) or student)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "thlab",
            "answer",
            "Count?",
            "--model",
            str(tmp_path),
            "--documents",
            str(docs),
            "--checkpoints",
            str(store.root),
            "--evidence",
            str(path),
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    io = capsys.readouterr()
    assert "sensitive" not in io.err and "42 seals" not in io.out
    if label == {"answer": "42", "support": {"ref": "42 seals"}}:
        assert error.value.code == 1 and loads == [1]
        assert json.loads(io.out)["reason"] == "missing_excerpt"
        store.activate(store.save(student, Harness(), {}))
        cli.main()
        assert json.loads(capsys.readouterr().out)["evidence_matched"] is True
    else:
        assert error.value.code == 2 and not loads and not io.out
        assert "evidence" in io.err.lower() and "unrecognized arguments" not in io.err


def test_label_snapshots_support_and_prevents_empty_excerpts():
    support = {"ref": "42 seals"}
    label = harness.EvidenceLabel("42", support)
    support["ref"] = ""
    assert label.check(RAW, {"ref": "Long preamble."}) == "missing_excerpt"
