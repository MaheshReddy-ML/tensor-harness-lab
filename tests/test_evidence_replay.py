"""Replay the final context exactly once without performing inference or writing rows."""

import json
import subprocess
import sys

import pytest

from tensor_harness_lab import cli
from tensor_harness_lab.evidence import load_evidence
from tensor_harness_lab.evidence_cli import _example
from tensor_harness_lab.harness import check_citations


@pytest.fixture
def files(tmp_path):
    root = tmp_path / "my private study"
    cases = _example(root)
    return load_evidence(cases), cases, root / "replies.json"


def invoke(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["thlab", "evidence", "replay", *map(str, args)])
    cli.main()
    return capsys.readouterr().out


def test_read_only_parity(files, monkeypatch, capsys):
    from tensor_harness_lab.evidence import replay_evidence

    def snapshot():
        return {p.name: p.read_bytes() for p in cases.parent.iterdir()}

    study, cases, replies = files
    before = snapshot()
    monkeypatch.setattr(cli, "MLXStudent", lambda *_: pytest.fail("inference"))
    result = replay_evidence(study, replies)
    assert json.loads(invoke(monkeypatch, capsys, cases, replies)) == result
    assert result["sha256"] == study.sha256
    assert result["cases"] == len(study.cases) == 4
    observed = json.loads(replies.read_text())
    assert replay_evidence(study, observed) == result
    assert list(result["splits"]) == ["dev", "validation", "test", "regression"]
    for row in study.cases:
        part = result["splits"][row.split]
        observation = observed["replies"][row.id]
        assert part["n"] == 1
        for key in ("raw", "rendered"):
            reply = observation["raw"]
            if key == "rendered":
                from tensor_harness_lab.citation_format import render_citations

                reply = render_citations(reply, observation["context"])
            expected = row.label.check(reply, observation["context"])
            assert part[key]["verified"] == int(expected == "matched_evidence")
            assert part[key]["invalid"] == int(
                check_citations(reply, tuple(observation["context"])) != "visible_ids"
            )
    assert result["splits"]["validation"]["verified"] == {
        "retained": 0,
        "gained": 1,
        "lost": 0,
    }
    assert result["splits"]["regression"]["rendered"]["verified"] == 0
    assert "green" not in json.dumps(result)
    text = invoke(monkeypatch, capsys, cases, replies, "--format", "text")
    assert "Evidence replay" in text and "Verified" in text
    assert "Cedar" not in text and "regression" in text
    assert snapshot() == before


@pytest.mark.parametrize(
    "field,new",
    [
        ("raw", None),
        ("raw", "x" * 65537),
        ("raw", "\ud800"),
        ("context", {"a": "\ud800"}),
        ("context", []),
        ("context", {"bad": "aka"}),
        ("context", {"a": "other"}),
        ("context", {"a": 1}),
        ("context", {"a": ""}),
        ("generation_cap", True),
        ("generation_cap", 0),
        ("generation_cap", 131072),
        ("final_output_tokens", -1),
        ("final_output_tokens", False),
        ("final_output_tokens", 99999),
        ("extra", "value"),
    ],
)
def test_invalid_replies_fail_privately(files, field, new, monkeypatch, capsys):
    _, cases, path = files
    output = json.loads(path.read_text())
    output["replies"]["colour"][field] = new
    path.write_text(json.dumps(output))
    with pytest.raises(SystemExit) as exc:
        invoke(monkeypatch, capsys, cases, path)
    stdio = capsys.readouterr()
    assert exc.value.code == 2 and not stdio.out
    assert not any(
        k in stdio.err for k in ("Traceback", "private", "colour", "green", "other")
    )


@pytest.mark.parametrize(
    "bad",
    ["missing", "more", "digest", "mapping", "header", "version", "drift", "duplicate"],
)
def test_binding_and_exact_coverage(files, bad):
    from tensor_harness_lab.evidence import replay_evidence

    study, cases, path = files
    output = json.loads(path.read_text())
    rows = output["replies"]
    if bad == "missing":
        del rows["colour"]
    elif bad == "more":
        rows["fresh"] = rows["colour"]
    elif bad == "digest":
        output["sha256"] = "0" * 64
    elif bad == "mapping":
        output["replies"] = []
    elif bad == "header":
        output["bonus"] = 1
    elif bad == "version":
        output["version"] = True
    elif bad == "drift":
        cases.write_bytes(cases.read_bytes() + b" ")
        study = load_evidence(cases)
    elif bad == "duplicate":
        path.write_text('{"version":1,' + json.dumps(output)[1:])
        with pytest.raises(ValueError):
            replay_evidence(study, path)
        return
    with pytest.raises(ValueError):
        replay_evidence(study, output)


def test_actual_context_and_parse_categories(files):
    from tensor_harness_lab.evidence import replay_evidence

    study, _, path = files
    output = json.loads(path.read_text())
    rows = output["replies"]
    rows["colour"]["context"]["a"] = "The gate"
    rows["place"]["context"] = {}
    rows["time"].update(raw='{"answer":', final_output_tokens=16, generation_cap=16)
    rows["addition"].update(raw="broken", final_output_tokens=9, generation_cap=16)
    parts = replay_evidence(study, output)["splits"]
    assert parts["dev"]["raw"]["diagnoses"] == {"missing_excerpt": 1}
    assert parts["dev"]["raw"]["exact"] == 1
    assert parts["validation"]["raw"]["diagnoses"] == {"fenced_object": 1}
    assert parts["validation"]["rendered"]["verified"] == 0
    assert parts["test"]["rendered"]["diagnoses"] == {"unparsed_at_cap": 1}
    assert parts["regression"]["raw"]["diagnoses"] == {"unparsed_below_cap": 1}


def test_no_file_creation_on_error(files):
    _, cases, path = files
    path.unlink()
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "tensor_harness_lab.cli",
            "evidence",
            "replay",
            cases,
            path,
        ],
        capture_output=True,
        check=False,
    )
    assert r.returncode == 2 and not r.stdout and b"Traceback" not in r.stderr
    assert list(path.parent.iterdir()) == [cases]


def test_maximum_width_numeric_columns_and_no_color(monkeypatch):
    from tensor_harness_lab import evidence_cli

    monkeypatch.setattr(evidence_cli, "interactive", lambda _: True)
    monkeypatch.setenv("NO_COLOR", "1")
    report = {
        "cases": 1024,
        "splits": {
            "validation": {
                "raw": {"verified": 1021},
                "rendered": {"verified": 1011},
                "verified": {"gained": 0, "lost": 10},
            }
        },
    }
    lines = evidence_cli.render_replay(report).splitlines()
    assert all(len(line) < 36 and "\x1b" not in line for line in lines)
    assert any("1021" in line and "1011" in line and "10" in line for line in lines)


def test_stale_or_noncontiguous_context_does_not_get_credit(files):
    from tensor_harness_lab.evidence import replay_evidence

    study, _, path = files
    saved = json.loads(path.read_text())
    row = saved["replies"]["colour"]
    row["context"] = {"a": "gate green"}
    with pytest.raises(ValueError, match="retained passages"):
        replay_evidence(study, saved)
    del row["context"]
    with pytest.raises(ValueError, match="context"):
        replay_evidence(study, saved)


def test_grade_only_changed_replies_twice(files, monkeypatch):
    from tensor_harness_lab.evidence import replay_evidence
    from tensor_harness_lab.harness import EvidenceLabel

    count = 0
    original = EvidenceLabel.check

    def checked(*args):
        nonlocal count
        count += 1
        return original(*args)

    monkeypatch.setattr(EvidenceLabel, "check", checked)
    study, _, path = files
    summary = replay_evidence(study, path)
    assert count == summary["cases"] + sum(
        part["changed"] for part in summary["splits"].values()
    )


def test_verified_reply_already_proves_valid_citations_and_answer(files, monkeypatch):
    from tensor_harness_lab import evidence

    study, _, path = files
    data = json.loads(path.read_text())
    for case in study.cases:
        data["replies"][case.id]["raw"] = json.dumps(
            {"answer": case.label.answer, "citations": list(case.label.support)}
        )

    def redundant(*args):
        pytest.fail("verified answer was parsed again")

    monkeypatch.setattr(evidence, "parse_object", redundant)
    monkeypatch.setattr(evidence, "check_citations", redundant)
    result = evidence.replay_evidence(study, data)
    for group in result["splits"].values():
        assert group["raw"]["exact"] == group["rendered"]["verified"] == 1
        assert group["raw"]["invalid"] == 0
