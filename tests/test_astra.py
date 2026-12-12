import json

import pytest

from tensor_harness_lab.astra import discover, evaluate_frozen, parse_report, passes
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.teacher import Proposal

REPORT = {
    "case": "example",
    "step": 0,
    "cause": "planning",
    "hypotheses": ["No plan", "Lost context"],
    "experiment": "Compare planning to baseline",
    "confidence": 0.4,
    "harness": {"plan": True},
    "edits": [],
}


class Advisor:
    def __init__(self):
        self.calls = 0

    def propose(self, request):
        self.calls += 1
        assert not any("test" in x["id"] for x in request["trajectories"])
        return Proposal(
            json.dumps(dict(REPORT, case=request["trajectories"][0]["id"])),
            12,
            9,
            0.5,
            "fixture",
        )


def test_discovery_memory_and_freeze(tmp_path):
    student = ToyStudent()
    advisor = Advisor()
    request = discover(student, tmp_path)
    assert request["trajectories"]
    state = discover(student, tmp_path, advisor)
    assert not state["accepted"]
    assert state["attempts"][0]["cost"]["input_tokens"] == 12
    assert state["attempts"][0]["assisted"]
    state = discover(student, tmp_path, advisor)
    assert state["attempts"][-1]["reason"] == "duplicate"
    frozen = evaluate_frozen(student, tmp_path)
    assert frozen["selected"] == "original/react"
    assert evaluate_frozen(student, tmp_path) == frozen
    with pytest.raises(ValueError, match="frozen"):
        discover(student, tmp_path, advisor)
    assert advisor.calls == 2
    (tmp_path / "state.json").write_text("{}")
    with pytest.raises(ValueError, match="integrity"):
        evaluate_frozen(student, tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        {"step": -1},
        {"extra": "pass"},
        {"confidence": True},
        {"harness": {"plan": "answer"}},
        {"hypotheses": ["a", "a"]},
        {"case": "other"},
    ],
)
def test_invalid_reports(change):
    with pytest.raises(ValueError):
        parse_report(
            json.dumps(dict(REPORT, **change)), [{"id": "example", "steps": [{}]}]
        )


def test_selection():
    def arm(n, cost=1):
        return [
            {
                "id": str(i),
                "exact": i < n,
                "grounded": i < n,
                "completed": True,
                "invalid_calls": 0,
                "total_tokens": cost,
                "seconds": 1,
                "locality": i > 9,
            }
            for i in range(12)
        ]

    assert passes(arm(9), [arm(2), arm(3)])
    assert not passes(arm(9), [arm(2), arm(9)])
    assert not passes(arm(9, 5), [arm(1)])
    assert not passes(arm(1), [arm(0)])


def test_restricted_budget_counts_invalid_proposals(tmp_path):
    class Bad:
        def propose(self, request):
            return Proposal('{"cause":"bad"}')

    with pytest.raises(ValueError, match="fields"):
        discover(ToyStudent(), tmp_path, Bad(), mode="restricted")
    with pytest.raises(ValueError, match="remaining"):
        discover(ToyStudent(), tmp_path, Advisor(), mode="restricted")
    with pytest.raises(ValueError, match="configuration"):
        discover(ToyStudent(), tmp_path, Advisor())


def test_frozen_hybrid_reconstructed_without_teacher(tmp_path, monkeypatch):
    import numpy as np

    from tensor_harness_lab import astra
    from tensor_harness_lab.react import Task

    student = ToyStudent()

    def cases(split, seed):
        return [
            Task(
                f"{split}-{i}",
                "example",
                f"{split} task {i}",
                "yes",
                {},
                locality=i == 11,
            )
            for i in range(12)
        ]

    class Hybrid:
        def propose(self, request):
            assert all(r["id"].startswith("dev-") for r in request["trajectories"])
            edit = {
                "op": "rank_one",
                "tensor": "layer.weight",
                "columns": [0],
                "left": [1, 0],
                "right": [1],
                "strength": 0.1,
            }
            return Proposal(json.dumps(dict(REPORT, case="dev-0", edits=[edit])))

    def simulate(student, task, policy, mode):
        exact = bool(
            policy.plan and student.weight[0, 0] > 1.09 and student.weight[1, 0] == 1
        )
        return {
            "id": task.id,
            "category": task.category,
            "steps": [{}],
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "exact": exact,
            "grounded": exact,
            "completed": True,
            "invalid_calls": 0,
            "seconds": 1,
            "peak_gib": None,
            "status": "finished",
        }

    monkeypatch.setattr(astra, "suite", cases)
    monkeypatch.setattr(astra, "run_task", simulate)
    state = discover(student, tmp_path, Hybrid(), allowed={"layer.weight": [0]})
    assert state["accepted"]
    assert np.all(student.weight == 1)
    result = evaluate_frozen(student, tmp_path)
    assert result["selected"] == "targeted/optimized"
    assert len(result["metrics"]) == 16
    assert result["metrics"][result["selected"]]["exact"] == 12
    assert np.all(student.weight == 1)
    assert result["interaction_pp"] == 100
    assert state["attempts"][0]["validation"]["metrics"]["original/react"]["exact"] == 0


def test_teacher_free_inference_requires_freeze(tmp_path):
    from tensor_harness_lab.astra import run_independent
    from tensor_harness_lab.react import Task

    student = ToyStudent()
    discover(student, tmp_path)
    task = Task("private", "local", "What is unknown?", "unknown", {})
    with pytest.raises(ValueError, match="freeze"):
        run_independent(student, tmp_path, task)
    evaluate_frozen(student, tmp_path)
    result = run_independent(student, tmp_path, task)
    assert result["id"] == "private"
