import json

import pytest

from tensor_harness_lab.episodes import compare, step_accuracy, suite, summarize


def test_reproducible_disjoint_episodes():
    seen, ids = set(), set()
    for split in ("dev", "validation", "test"):
        tasks = suite(split)
        assert tasks == suite(split, 42) != suite(split, 43)
        assert len(tasks) == len({t.category for t in tasks}) == 12
        assert sum(t.locality for t in tasks) == 2
        for task in tasks:
            assert task.id not in ids and task.question not in seen
            ids.add(task.id)
            seen.add(task.question)
            assert set(task.required) <= task.facts.keys()
            assert set(task.tools) <= {"lookup", "calculate"}
            assert not task.required or "lookup" in task.tools
            assert task.answer
    with pytest.raises(ValueError):
        suite("train")
    with pytest.raises(ValueError):
        suite("dev", True)


def row(name, exact, tool=False):
    return {
        "id": name,
        "category": "tools" if tool else "math",
        "exact": exact,
        "completed": True,
        "status": "finish",
        "input_tokens": 80,
        "output_tokens": 20,
        "seconds": 0.5,
        "peak_gib": None,
        "locality": not tool,
        "tool_dependent": tool,
        "steps": [],
    }


def test_aggregate_costs_and_only_eligible_rates():
    first = row("a", True)
    second = dict(
        row("b", False, True),
        recovered=False,
        tool_accuracy=0.5,
        peak_gib=1.5,
        invalid_calls=1,
    )
    summary = summarize([first, second])
    assert summary["accuracy"] == 0.5 and summary["completion_rate"] == 1
    assert summary["peak_gib"] == 1.5 and summary["total_tokens"] == 200
    assert summary["invalid_calls"] == 1 and summary["recovery_rate"] == 0
    assert summary["tool_accuracy"] == 0.5 and summary["evidence_recall"] is None
    assert summary["groups"]["standalone"]["exact"] == 1
    assert summary["groups"]["tool_dependent"]["accuracy"] == 0
    assert summary["categories"]["math"]["n"] == 1
    json.dumps(summary, allow_nan=False)


def test_paired_effect_is_directional_and_distinguishes_locality():
    old = [row("a", True), row("b", False, True), row("c", False, True)]
    new = [dict(r, exact=not r["exact"]) for r in reversed(old)]
    result = compare(new, old)
    assert result["wins"] == 2 and result["losses"] == result["locality_losses"] == 1
    assert result["regressions"] == ["a"]
    assert result["delta_pp"] == pytest.approx(100 / 3)
    assert result["groups"]["tool_dependent"]["delta_pp"] == 100
    low, high = result["paired_ci95_pp"]
    assert -100 <= low < 0 < result["delta_pp"] <= high <= 100
    assert compare(old, old)["paired_ci95_pp"][1] > 0


def test_refuse_unmatched_or_duplicated_cases():
    one = row("a", False)
    for changed in (
        {"id": "b"},
        {"category": "other"},
        {"locality": False},
        {"tool_dependent": True},
    ):
        with pytest.raises(ValueError):
            compare([one], [dict(one, **changed)])
    with pytest.raises(ValueError):
        compare([one, one], [one, one])
    with pytest.raises(ValueError):
        summarize([])


def test_score_only_verifiable_milestones_once():
    tasks = {task.category: task for task in suite("dev")}
    task = tasks["tool_selection"]
    assert step_accuracy(tasks["math"], {"steps": []}) is None
    lookup = {
        "action": "lookup",
        "arguments": {"key": task.required[0]},
        "error": False,
    }
    result = {"action": "calculate", "observation": task.answer, "error": False}
    assert (
        step_accuracy(task, {"steps": [lookup, lookup, dict(result, error=True)]})
        == 0.5
    )
    assert step_accuracy(task, {"steps": [lookup, result]}) == 1


def test_empty_tool_stratum_is_not_zero_performance():
    rows = [row("a", True)]
    assert summarize(rows)["groups"]["tool_dependent"]["accuracy"] is None
    assert compare(rows, rows)["groups"]["tool_dependent"]["paired_ci95_pp"] is None
