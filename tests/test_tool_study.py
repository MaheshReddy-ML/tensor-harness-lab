"""Design, checks and evidence boundaries of the frozen tool comparison."""

import json
from collections import Counter
from pathlib import Path

import pytest

from tensor_harness_lab import episodes
from tensor_harness_lab.astra import verified
from tensor_harness_lab.backend import Generation
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.react import run_task

RESEARCH = Path(__file__).resolve().parents[1] / "research"


@pytest.fixture
def design(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(RESEARCH))
    import tool_study
    import tool_tasks

    tool_tasks.prepare(tmp_path / "tasks.json")
    return tool_study.study(tmp_path)


def test_arm_positions_and_method_lock(design):
    from tool_study import schedule, sha

    lock, pack, arms = design
    for path, digest in lock["sha256"].items():
        if path.startswith("research/"):
            assert sha(RESEARCH.parent / path) == digest
    assert set(arms) == {
        "standard",
        "adaptive",
        "normalize",
        "finish_feedback",
        "preconditions",
        "compact",
    }
    assert lock["arms"]["adaptive"] | {"compact": True} == lock["arms"]["compact"]
    order = list(schedule(pack, arms))
    assert len(order) == 432
    assert len({(task.id, arm) for _, task, arm in order}) == 432
    positions = Counter((split, arm, i % 6) for i, (split, _, arm) in enumerate(order))
    assert len(positions) == 4 * 6 * 6
    for (split, _, _), n in positions.items():
        assert n == len(pack.splits[split]) // 6


def test_fixed_fixture_measures_exposure_without_changing_the_evaluator(design):
    from compare_tools import contrast
    from tool_study import check

    class Student(ToyStudent):
        def generate(self, tokens, cap):
            prompt = self.decode(tokens)
            message = (
                {"action": "lookup", "key": "dune"}
                if '"history":[]' in prompt
                else {"action": "finish", "answer": "53"}
            )
            raw = json.dumps(message | {"summary": "fixture"})
            return Generation(raw, len(raw), 0.1, 1)

    _, pack, arms = design
    task = pack.splits["dev"][0]
    rows = []
    student = Student()
    for arm in ("adaptive", "compact"):
        row = run_task(student, task, arms[arm], trace=True)
        row["step_accuracy"] = episodes.step_accuracy(task, row)
        row["verified"] = verified(row)
        row["seconds"] = 1.0
        assert row["verified"]
        check(row, task, arms[arm], student.fingerprint())
        rows.append(row)
    a, b = rows
    assert a["steps"][0]["prompt_hash"] == b["steps"][0]["prompt_hash"]
    assert a["steps"][1]["prompt_hash"] != b["steps"][1]["prompt_hash"]
    assert b["total_tokens"] < a["total_tokens"]
    assert contrast([b], [a], False)["vetoes"] == ["no verified gain over control"]
    with pytest.raises(ValueError, match="Invalid episode"):
        check(a, task, arms["compact"], student.fingerprint())


def test_repeated_rejection_requires_consecutive_identical_tool_errors(design):
    from compare_tools import repeated_errors

    issue = {"action": "lookup", "arguments": {"key": "a"}, "error": True}
    other = issue | {"arguments": {"key": "b"}}
    valid = issue | {"error": False}
    invalid = issue | {"action": "invalid"}
    assert (
        repeated_errors(
            {"steps": [issue, issue, valid, other, issue, invalid, invalid]}
        )
        == 1
    )
