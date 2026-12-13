"""Counterexamples for the v1.1.0 promotion gates."""

import importlib
from dataclasses import replace

import pytest

from tensor_harness_lab.astra import passes
from tensor_harness_lab.benchmark import Result
from tensor_harness_lab.optimize import Gate, decide


def cases():
    baseline = [
        Result(
            str(i),
            "group",
            i == 0,
            i == 0,
            int(i == 0),
            1,
            1,
            1,
            True,
            "",
            [],
            {"input": 10},
            512,
        )
        for i in range(32)
    ]
    wins = [replace(row, exact=True, grounded=True, hits=1) for row in baseline]
    return baseline, wins


@pytest.mark.parametrize(
    "lost", ["exact", "grounding", "schema", "regression_grounding"]
)
def test_validation_wins_cannot_mask_losses(lost):
    baseline, wins = cases()
    guard = baseline.copy()
    if lost == "regression_grounding":
        guard[0] = replace(guard[0], grounded=False, hits=0)
    elif lost == "schema":
        wins[1] = replace(wins[1], schema_ok=False, grounded=False, hits=0)
    else:
        wins[0] = replace(wins[0], exact=lost != "exact", grounded=False, hits=0)
    result = decide(baseline, wins, baseline, guard, [], Gate())
    assert not result["accepted"]


def test_strict_gain_still_passes():
    baseline, wins = cases()
    assert decide(baseline, wins, baseline, baseline, [], Gate())["accepted"]


def episodes(n):
    return [
        {
            "id": str(i),
            "locality": i >= 10,
            "exact": i < n,
            "grounded": i < n,
            "completed": True,
            "invalid_calls": 0,
            "seconds": 1,
            "total_tokens": 100,
        }
        for i in range(12)
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"invalid_calls": 3},
        {"completed": False},
        {"seconds": float("nan")},
        {"total_tokens": -100},
    ],
)
def test_react_rejects_worse_reliability_or_unmeasurable_costs(change):
    old, new = episodes(2), episodes(5)
    new[8].update(change)
    assert not passes(new, [old])


def test_weight_must_preserve_accepted_harness_regression_gain(tmp_path, monkeypatch):
    from tensor_harness_lab import optimize as optimize_run
    from tensor_harness_lab.benchmark import evaluate
    from tensor_harness_lab.demo import DemoTeacher, ToyStudent, cases
    from tensor_harness_lab.harness import Harness

    def simulate(student, policy, tasks):
        rows = evaluate(student, policy, tasks)
        if tasks[0].group == "regression":
            # The harness fixed this task, the subsequent edit breaks it again.
            rows[0] = replace(
                rows[0],
                exact=bool(policy.retention == "lexical" and student.weight[0, 0] == 1),
            )

        return rows

    monkeypatch.setattr(
        importlib.import_module("tensor_harness_lab.optimize"), "evaluate", simulate
    )
    report = optimize_run(
        ToyStudent(),
        DemoTeacher("joint"),
        Harness(budget=560),
        cases("dev", 8, "mixed"),
        cases("validation", 48, "mixed"),
        cases("regression", 12, "regression"),
        tmp_path / "run",
        mode="joint",
        allowed={"layer.weight": [0, 1]},
    )
    assert report["decisions"]["harness"]["accepted"]
    assert not report["decisions"]["weights"]["checks"]["regressions"]


def test_guessed_answer_does_not_count_as_verified_gain():
    old, new = episodes(2), episodes(4)
    new[3]["step_accuracy"] = 0
    assert not passes(new, [old])
    new[3]["step_accuracy"] = 1
    assert passes(new, [old])


@pytest.mark.parametrize("action", ["skipped", "invalid", "wrong", "valid"])
def test_calculator_milestones(action):
    from tensor_harness_lab.astra import verified
    from tensor_harness_lab.episodes import step_accuracy, suite

    task = next(t for t in suite("dev") if t.category == "tool_arguments")
    step = {
        "action": "calculate",
        "observation": "wrong" if action == "wrong" else task.answer,
        "error": action == "invalid",
    }
    row = {
        "exact": True,
        "grounded": True,
        "steps": [] if action == "skipped" else [step],
    }
    row["step_accuracy"] = step_accuracy(task, row)
    assert verified(row) == (action == "valid")


@pytest.mark.parametrize(("supported", "accepted"), [(0, False), (1, False), (6, True)])
def test_promotion_requires_effect_and_significance_with_support(supported, accepted):
    baseline, wins = cases()
    candidate = [
        b if i <= supported else replace(b, hits=0, grounded=False, submitted=0)
        for i, b in enumerate(wins)
    ]
    result = decide(baseline, candidate, baseline, baseline, [], Gate())
    assert result["effect"]["wins"] == 31
    assert result["accepted"] is accepted
    assert result["supported_effect"]["wins"] == supported
    assert result["checks"]["supported_gain"] is bool(supported)
    assert result["checks"]["supported_test"] is accepted


def test_control_must_be_beaten_on_supported_answers_too():
    baseline, wins = cases()
    candidate = wins[:7] + [replace(r, grounded=False, hits=0) for r in wins[7:]]
    control = wins[:7] + baseline[7:]
    result = decide(baseline, candidate, baseline, baseline, [control], Gate())
    assert result["checks"]["random_controls"]
    assert not result["checks"]["supported_controls"]
    assert not result["accepted"]


def test_unannotated_answers_still_use_exact_match():
    baseline, wins = cases()
    for arm in baseline, wins:
        arm[:] = [
            replace(r, expected=0, grounded=None, hits=0, submitted=0) for r in arm
        ]
    result = decide(baseline, wins, baseline, baseline, [], Gate())
    assert result["accepted"] and "supported_effect" not in result


def test_unsupported_gains_do_not_activate_a_checkpoint(tmp_path):
    from tensor_harness_lab import optimize
    from tensor_harness_lab.checkpoint import Checkpoints
    from tensor_harness_lab.demo import DemoTeacher, ToyStudent, cases
    from tensor_harness_lab.harness import Harness
    from tensor_harness_lab.reporting import render_markdown, summarize_run

    class NoCitations(ToyStudent):
        def generate(self, tokens, cap):
            response = super().generate(tokens, cap)
            text = response.text.replace('["source"]', "[]")
            return replace(response, text=text, output_tokens=len(text))

    path = tmp_path / "run"
    result = optimize(
        NoCitations(),
        DemoTeacher("harness-only"),
        Harness(budget=560),
        cases("dev", 8, "mixed"),
        cases("validation", 48, "mixed"),
        cases("regression", 12, "regression"),
        path,
        mode="harness-only",
    )
    assert Checkpoints(path / "checkpoints").active() == result["original"]
    summary = summarize_run(path)
    decision = summary["decisions"]["harness"]
    assert decision["effect"]["wins"] == 24
    assert decision["supported_effect"]["wins"] == 0
    assert not decision["accepted"]
    assert "Support-adjusted validation | 0 |" in render_markdown(summary)
