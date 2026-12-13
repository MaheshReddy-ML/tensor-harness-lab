"""Evidence checks can omit raw text and still explain the failed boundary."""

import json
import sys

import pytest

from tensor_harness_lab import Checkpoints, Generation, Harness, cli
from tensor_harness_lab.demo import ToyStudent


def invoke(tmp_path, monkeypatch, capsys, replies, *, render=False, label=True):
    student = ToyStudent()
    policy = Harness(budget=1500, generation_cap=80, student_actions=len(replies) - 1)
    store = Checkpoints(tmp_path / "store")
    store.activate(store.save(student, policy, {}))
    docs = tmp_path / "documents.json"
    docs.write_text(json.dumps({"sensitive_id": "Private record: emerald."}))
    args = [
        "thlab",
        "answer",
        "Private question",
        "--model",
        str(tmp_path),
        "--checkpoints",
        str(store.root),
        "--documents",
        str(docs),
        "--diagnostics-only",
    ]
    if label:
        evidence = tmp_path / "label.json"
        evidence.write_text(
            json.dumps({"answer": "emerald", "support": {"sensitive_id": "emerald"}})
        )
        args.extend(["--evidence", str(evidence)])
    else:
        args.append("--check-citations")
    if render:
        args.append("--render-citations")
    calls = []

    def generate(tokens, cap):
        text, count = replies[len(calls)]
        calls.append(cap)
        return Generation(text, count, 0.1)

    monkeypatch.setattr(student, "generate", generate)
    monkeypatch.setattr(cli, "MLXStudent", lambda *a, **kw: student)
    monkeypatch.setattr(sys, "argv", args)
    try:
        cli.main()
        status = 0
    except SystemExit as exc:
        status = exc.code
    result = capsys.readouterr()
    assert not result.err and calls == [80] * len(replies)
    for marker in (
        "sensitive_id",
        "emerald",
        "Private",
    ):
        assert marker not in result.out
    payload = json.loads(result.out)
    assert not {"raw", "rendered", "visible", "decisions"}.intersection(payload)
    return status, payload


@pytest.mark.parametrize(
    ("text", "count", "reason", "kind"),
    [
        (
            '{"answer":"emerald","citations":[',
            80,
            "malformed_response",
            "unparsed_at_cap",
        ),
        (
            '{"answer":"emerald","citations":',
            12,
            "malformed_response",
            "unparsed_below_cap",
        ),
        (
            '{"answer":"emerald","citations":[]}',
            80,
            "missing_citations",
            "missing_citations",
        ),
        (
            '{"answer":"emerald","citations":["private"]}',
            12,
            "unknown_citation",
            "unknown_citation",
        ),
        (
            '{"answer":"none","citations":["sensitive_id"]}',
            13,
            "wrong_answer",
            "wrong_answer",
        ),
        (
            '```json\n{"answer":"emerald","citations":["sensitive_id"]}\n```',
            25,
            "malformed_response",
            "fenced_object",
        ),
    ],
)
def test_private_failure_diagnostics(
    tmp_path, monkeypatch, capsys, text, count, reason, kind
):
    status, result = invoke(tmp_path, monkeypatch, capsys, [(text, count)])
    assert status == 1 and result["reason"] == reason
    assert result["diagnosis"] == kind and not result["evidence_matched"]
    assert result["final_output_tokens"] == count and result["generation_cap"] == 80
    assert result["output_at_cap"] is (count == 80)


def test_only_last_generation_counts_toward_cap(tmp_path, monkeypatch, capsys):
    status, result = invoke(
        tmp_path,
        monkeypatch,
        capsys,
        [('{"action":"get","id":"sensitive_id"}', 55), ('{"answer":"emerald"', 25)],
        label=False,
    )
    assert status == 1 and not result["citation_ids_valid"]
    assert result["telemetry"]["output"] == 80
    assert (
        result["final_output_tokens"] == 25
        and result["diagnosis"] == "unparsed_below_cap"
    )


def test_private_rendering_preserves_both_grades(tmp_path, monkeypatch, capsys):
    raw = (
        '```json\n{"answer":"emerald","citations":[{"source_id":"sensitive_id"}]}\n```'
    )
    status, result = invoke(tmp_path, monkeypatch, capsys, [(raw, 80)], render=True)
    assert status == 0 and result["evidence_matched"]
    assert result["raw_reason"] == "malformed_response"
    assert result["diagnosis"] == result["reason"] == "matched_evidence"
    assert result["final_output_tokens"] == 80 and result["citation_rendered"]


def test_diagnostics_require_a_check_before_loading(monkeypatch, capsys):
    monkeypatch.setattr(cli, "MLXStudent", lambda *a, **kw: pytest.fail("loaded"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "thlab",
            "answer",
            "q",
            "--model",
            "m",
            "--checkpoints",
            "c",
            "--documents",
            "d",
            "--diagnostics-only",
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "--diagnostics-only requires" in capsys.readouterr().err


def test_final_call_telemetry_is_opt_in():
    from tensor_harness_lab.harness import answer_with_context

    args = ToyStudent(), Harness(), "Which?", {}
    raw, context, decisions, ordinary = answer_with_context(*args)
    original, passages, trace, detailed = answer_with_context(
        *args, include_final_tokens=True
    )
    assert (raw, context, decisions) == (original, passages, trace)
    assert detailed == ordinary | {"final_output_tokens": ordinary["output"]}
    assert "final_output_tokens" not in ordinary
    with pytest.raises(ValueError, match="boolean"):
        answer_with_context(*args, include_final_tokens=1)


def test_oversized_ambiguous_and_deep_replies():
    from tensor_harness_lab.citation_format import diagnose_citations

    def diagnosis(raw):
        return diagnose_citations(raw, "malformed_response", at_cap=False)

    assert diagnosis("x" * 32769) == "response_too_long"
    for raw in ('{"a":1,"a":1}', "[" * 2000, "```json\n[]\n```", "```json\n{\n```"):
        assert diagnosis(raw) == "unparsed_below_cap"
