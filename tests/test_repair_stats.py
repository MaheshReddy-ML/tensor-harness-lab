"""Paired selection must not reward hidden performance or extra attempts."""

import pytest

from tensor_harness_lab.repair_stats import compare, failures, pareto, summarize


def row(name, correct=True, *, errors=0, seconds=1.0, calls=2):
    steps = [
        {
            "error": i < errors,
            "action": "lookup" if i < calls - 1 else "finish",
            "seconds": 0.05,
        }
        for i in range(calls)
    ]
    return {
        "id": str(name),
        "task_hash": str(name),
        "category": "example",
        "locality": False,
        "tool_dependent": True,
        "steps": steps,
        "attempted_actions": calls,
        "retries": errors,
        "raw_invalid": errors,
        "invalid_calls": errors,
        "rejected_calls": errors,
        "executed_invalid": 0,
        "completed": True,
        "exact": correct,
        "grounded": correct,
        "first_pass": correct and not errors,
        "step_accuracy": 1.0,
        "input_tokens": 80,
        "output_tokens": 20,
        "total_tokens": 100,
        "seconds": seconds,
        "peak_gib": None,
    }


def test_pool_attempts_not_episode_rates():
    summary = summarize([row(1, errors=1), row(2, calls=4)])
    assert summary["invalid_rate"] == pytest.approx(1 / 6)
    assert summary["attempted_actions"] == 6
    assert summary["first_pass"] == 1
    assert summary["verified"] == 2
    assert summary["argument_validity"] == 0.75
    assert summary["inference_seconds"] == pytest.approx(0.3)
    assert summary["seconds"] == 2
    assert summary["total_tokens"] == 200


def test_reverse_order_paired_counts_and_exact_test():
    before = [row(i, False) for i in range(6)]
    after = [row(i) for i in reversed(range(6))]
    delta = compare(after, before)
    assert delta["wins"] == 6 and delta["losses"] == 0
    assert delta["p"] == pytest.approx(2 / 64)
    assert delta["delta_pp"] == 100
    assert delta["paired_ci95_pp"][1] == 100
    assert compare(after, after)["p"] == 1
    assert compare(before, after)["losses"] == 6


@pytest.mark.parametrize(
    "change",
    [
        {"seconds": float("nan")},
        {"input_tokens": -10},
        {"retries": True},
        {"total_tokens": 101},
        {"attempted_actions": 0},
        {"raw_invalid": 5},
        {"step_accuracy": float("inf")},
        {"seconds": 10**400},
    ],
)
def test_measurements_fail_closed(change):
    with pytest.raises(ValueError):
        summarize([dict(row(1), **change)])


def test_require_exact_pairs_for_all_comparisons():
    with pytest.raises(ValueError):
        compare([row("a")], [dict(row("a"), task_hash="something else")])
    with pytest.raises(ValueError):
        failures([row(1), row(1)], [row(1), row(2)])
    with pytest.raises(ValueError):
        pareto({"A": [row(1)], "B": [row(2)]})


def test_harness_selection_and_cost_caps():
    baseline = [row("a", False, errors=1), row("b")]
    improved = [row("a"), row("b")]
    assert failures(improved, baseline) == []
    assert failures(baseline, baseline)
    assert failures(improved, improved, regression=True) == []
    assert failures(improved, improved, weight=True)
    assert failures(improved, baseline, weight=True) == []
    assert failures([row("a"), row("b", False)], baseline)
    assert failures([row("a"), dict(row("b"), grounded=False)], baseline)
    assert failures([row("a"), dict(row("b"), step_accuracy=0)], baseline)
    assert failures([row("a", seconds=2), row("b")], baseline)
    assert failures(
        [dict(row("a"), total_tokens=160, input_tokens=140), row("b")], baseline
    )
    assert failures(
        [row("a"), dict(row("b", False), completed=False)], baseline, regression=True
    )


def test_dilution_and_no_actions_cannot_create_improvement():
    baseline = [row(1, errors=1)]
    assert failures([row(1, errors=1, calls=5)], baseline)
    stopped = dict(row(1, False, calls=0), completed=False)
    assert summarize([stopped])["invalid_rate"] is None
    assert failures([stopped], [stopped])


def test_pareto_faster_is_not_always_more_accurate():
    arms = {"A": [row(1, False)], "B": [row(1)], "C": [row(1, False, seconds=0.5)]}
    assert pareto(arms) == ["B", "C"]


def test_correct_strings_without_tool_milestones_do_not_count_as_verified_wins():
    baseline = [row(i, False) for i in range(6)]
    new = [dict(row(i), step_accuracy=0.5) for i in range(6)]
    result = compare(new, baseline)
    assert result["wins"] == 6
    assert result["verified"]["wins"] == 0
    assert result["verified"]["p"] == 1.0
    assert failures(new, baseline, weight=True)


def test_diagnostic_replay_cannot_promote():
    baseline = [row(1, False, errors=1)]
    assert failures([dict(row(1), assisted=True)], baseline)
    replay = dict(row(1), replay_from=1)
    assert failures([replay], baseline)
    assert summarize([replay])["inference_seconds"] == 0.05


def test_real_trace_accounting_and_nonleaking_pairs():
    from tensor_harness_lab.demo import ToyStudent
    from tensor_harness_lab.episodes import step_accuracy
    from tensor_harness_lab.react import Policy, Task, run_task

    task = Task("toy", "math", "What is six doubled?", "12", {})
    result = run_task(ToyStudent(), task, Policy(adaptive=True), trace=True)
    result["step_accuracy"] = step_accuracy(task, result)
    scores = summarize([result])
    assert scores["attempted_actions"] == len(result["steps"]) > 0
    assert scores["raw_invalid"] == scores["attempted_actions"]
    assert scores["rejected_calls"] == scores["executed_invalid"] == 0
    assert failures([result], [result], regression=True) == []
    assert task.question not in str(compare([result], [result]))


def test_clean_tie_and_cheaper_mistakes_cannot_promote():
    clean = [row("x")]
    assert "no verified gain over control" in failures(clean, clean)
    assert failures(clean, clean, regression=True) == []
    assert failures([row("x", False)], [row("x", False, errors=1)])
