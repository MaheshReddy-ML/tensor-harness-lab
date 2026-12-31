"""Source selection and strict answer verification are distinct observations."""

import json
import subprocess
import sys

import pytest

from tensor_harness_lab import evidence
from tensor_harness_lab.evidence_cli import _example
from tensor_harness_lab.harness import EvidenceLabel


@pytest.mark.parametrize(
    "refs, expected",
    [
        (["a", "b"], {"exact_ids", "complete"}),
        (["b", "a"], {"exact_ids", "complete"}),
        (["a"], {"missing"}),
        (["a", "b", "c"], {"extra"}),
        (["x", "a"], {"missing", "extra", "unknown"}),
        (["b", "a", "a"], {"duplicate"}),
        (["c", "c"], {"missing", "duplicate", "extra"}),
        ([], {"unreadable"}),
        (None, {"unreadable"}),
        (["a", 42], {"unreadable"}),
        ([" "], {"unreadable"}),
        (["b", {"id": "a"}], {"unreadable"}),
    ],
)
def test_wrong_answer_still_measures_selection(refs, expected):
    label = EvidenceLabel("yes", {"a": "one", "b": "two"})
    context = {"a": "one", "b": "two", "c": "three"}
    raw = json.dumps({"answer": "no", "citations": refs})
    assert label.check(raw, context) != "matched_evidence"
    assert {
        k for k, v in evidence.source_selection(label, raw, context).items() if v
    } == expected


def test_support_and_output_shape_are_independent():
    label = EvidenceLabel("yes", {"a": "one"})
    raw = '{"citations":["a"]}'
    assert evidence.source_selection(label, raw, {"a": "one"})["complete"]
    assert label.check(raw, {"a": "one"}) == "missing_answer"
    truncated = evidence.source_selection(label, raw, {"a": "prefix"})
    assert truncated["exact_ids"] and not truncated["complete"]
    absent = evidence.source_selection(label, raw, {})
    assert absent["unknown"] and absent["exact_ids"] and not absent["complete"]
    for text in (
        raw + " " * 32768,
        '{"citations":["a"],"citations":["b"]}',
        "null",
        "[]",
        "invalid",
        "```json\n" + raw + "\n```",
    ):
        assert evidence.source_selection(label, text, {})["unreadable"]


def test_source_replay_is_optional_and_aggregate_only(tmp_path):
    path = _example(tmp_path / "private-dataset")
    saved = path.parent / "replies.json"
    original = saved.read_bytes()
    study = evidence.load_evidence(path)
    report = evidence.replay_evidence(study, saved, sources=True)
    with pytest.raises(ValueError, match="boolean"):
        evidence.replay_evidence(study, saved, sources=1)
    args = [
        sys.executable,
        "-m",
        "tensor_harness_lab.cli",
        "evidence",
        "replay",
        str(path),
        str(saved),
        "--sources",
    ]

    def invoke(*opts):
        return subprocess.run(
            [*args, *opts], check=False, capture_output=True, text=True, timeout=8
        )

    result = invoke()
    assert result.returncode == 0 and json.loads(result.stdout) == report
    text = invoke("--format", "text")
    assert (
        text.returncode == 0 and "Source" in text.stdout and "regression" in text.stdout
    )
    assert max(map(len, text.stdout.splitlines())) <= 56
    assert (
        "Cedar" not in result.stdout + text.stdout
        and "private-dataset" not in result.stdout + text.stdout
    )
    parts = report["splits"]
    assert parts["validation"]["raw"]["sources"]["unreadable"] == 1
    assert parts["validation"]["rendered"]["sources"]["complete"] == 1
    assert parts["regression"]["raw"]["verified"] == 0
    assert parts["regression"]["raw"]["sources"]["complete"] == 1
    for split in parts.values():
        for arm in ("raw", "rendered"):
            split[arm].pop("sources")
    assert report == evidence.replay_evidence(study, saved)
    assert original == saved.read_bytes()
    damaged = json.loads(original)
    damaged["sha256"] = "0" * 64
    saved.write_text(json.dumps(damaged))
    fail = invoke()
    assert (
        fail.returncode == 2
        and not fail.stdout
        and "private-dataset" not in fail.stderr
    )
