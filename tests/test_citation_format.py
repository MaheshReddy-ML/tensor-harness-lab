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


@pytest.mark.parametrize("check", ["--check-citations", "--evidence"])
@pytest.mark.parametrize("mode", ["raw", "render", "wrong_id", "missing_excerpt"])
def test_cli_citation_rendering_is_opt_in(tmp_path, capsys, monkeypatch, check, mode):
    import sys

    from tensor_harness_lab import Checkpoints, Generation, Harness, cli
    from tensor_harness_lab.demo import ToyStudent

    student = ToyStudent()
    store = Checkpoints(tmp_path / "store")
    policy = Harness(document_cap=8 if mode == "missing_excerpt" else 220)
    store.activate(store.save(student, policy, {}))
    docs = tmp_path / "documents.json"
    docs.write_text(json.dumps(CONTEXT))
    args = [
        "thlab",
        "answer",
        "Which metal?",
        "--model",
        str(tmp_path),
        "--checkpoints",
        str(store.root),
        "--documents",
        str(docs),
        check,
    ]
    if check == "--evidence":
        label = tmp_path / "label.json"
        label.write_text(
            json.dumps({"answer": "tin", "support": {"log": "Metal: tin."}})
        )
        args.append(str(label))
    if mode != "raw":
        args.append("--render-citations")
    ref = "unknown" if mode == "wrong_id" else "log"
    raw = (
        "```json\n"
        + json.dumps({"answer": "tin", "citations": [{"source_id": ref}]})
        + "\n```"
    )
    calls = []
    monkeypatch.setattr(
        student, "generate", lambda *args: calls.append(1) or Generation(raw, 8, 0)
    )
    monkeypatch.setattr(cli, "MLXStudent", lambda *a, **kw: student)
    monkeypatch.setattr(sys, "argv", args)
    failed = mode in {"raw", "wrong_id"} or (
        mode == "missing_excerpt" and check == "--evidence"
    )
    if failed:
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 1
    else:
        cli.main()
    out = json.loads(capsys.readouterr().out)
    assert calls == [1] and out["raw"] == raw
    if mode == "raw":
        assert "rendered" not in out and "raw_reason" not in out
    else:
        assert out["raw_reason"] == "malformed_response"
        assert out["rendered"] == render(raw)
    assert out["reason"] == (
        "malformed_response"
        if mode in {"raw", "wrong_id"}
        else "missing_excerpt"
        if failed
        else "matched_evidence"
        if check == "--evidence"
        else "visible_ids"
    )


def test_render_requires_a_check_before_model_loading(monkeypatch, capsys, tmp_path):
    import sys

    from tensor_harness_lab import cli

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "thlab",
            "answer",
            "Q",
            "--model",
            str(tmp_path),
            "--checkpoints",
            str(tmp_path),
            "--documents",
            str(tmp_path / "missing.json"),
            "--render-citations",
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "--render-citations requires" in capsys.readouterr().err
