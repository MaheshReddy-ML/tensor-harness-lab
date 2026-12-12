"""Paired episode reports project only aggregate evidence by default."""

import json

import pytest

from tensor_harness_lab.backend import Generation
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.episode_report import paired_report, render_markdown
from tensor_harness_lab.episodes import step_accuracy
from tensor_harness_lab.react import Policy, Task, run_task

READ = {"action": "lookup", "key": "secret-key"}
DONE = {"action": "finish", "answer": "secret-answer"}


def episode(case, *actions, context=2048):
    task = Task(
        case,
        "secret-category",
        "Read the key.",
        "secret-answer",
        {"secret-key": "secret-answer"},
        ("secret-key",),
        ("lookup",),
    )
    student = ToyStudent()
    student.context_limit = context
    script = iter(actions)

    def generate(tokens, cap):
        step = next(script)
        raw = (
            json.dumps(dict(step, summary="secret-summary"))
            if isinstance(step, dict)
            else step
        )
        return Generation(raw, 10, 0.1)

    student.generate = generate
    row = run_task(student, task, Policy(max_steps=max(1, len(actions))), trace=True)
    row["step_accuracy"] = step_accuracy(task, row)
    return row


def test_pair_by_identity_and_distinguish_missing_verification():
    good = episode("secret-x", READ, DONE)
    missed = episode("secret-x", DONE)
    wrong = episode("secret-y", READ, dict(DONE, answer="no"))
    new = episode("secret-y", READ, DONE)
    kept = episode("secret-z", READ, DONE)
    arms = [good, wrong, kept], [new, kept, missed]
    report = paired_report(*arms)
    assert report["exact"] == {"retained": 2, "gained": 1, "lost": 0}
    assert report["verified"] == {"retained": 1, "gained": 1, "lost": 1}
    assert "secret" not in json.dumps(report) + render_markdown(report)
    assert "cases" not in report
    dev = paired_report(*arms, development=True)
    cases = {c["id"]: c for c in dev["cases"]}
    assert set(cases) == {"secret-x", "secret-y"}
    assert "missing_evidence" in cases["secret-x"]["candidate"]
    assert "verification_failure" in cases["secret-x"]["candidate"]
    assert "check_observation" in cases["secret-y"]["baseline"]
    assert "secret-x" in render_markdown(dev)
    assert "secret-summary" not in json.dumps(dev)


def test_nested_private_text_never_becomes_a_label():
    row = episode(
        "secret-id",
        "bad",
        {"action": "secret-tool"},
        dict(READ, key="wrong"),
        READ,
        READ,
        DONE,
    )
    row["steps"][1]["failure_detail"] = "secret-extension"
    row["steps"][-1]["context_removed"] = [0]
    report = paired_report([row], [row])
    assert "secret" not in json.dumps(report) + render_markdown(report)
    arm = report["candidate"]
    for reason in (
        "parse_error",
        "invalid_generation",
        "invalid_tool",
        "incorrect_arguments",
        "context_loss",
        "repetition",
    ):
        assert arm["diagnostics"][reason] == 1
    assert arm["invalid_rate"] == pytest.approx(3 / 6)
    assert arm["retries"] == 3
    assert arm["tokens_per_verified"] == row["total_tokens"]
    assert arm["seconds_per_verified"] == row["seconds"]


def test_budget_exhaustion_and_undefined_costs():
    stopped = episode("secret-budget", context=32)
    report = paired_report([stopped], [stopped])
    arm = report["candidate"]
    assert arm["diagnostics"]["premature_termination"] == 1
    assert (
        arm["invalid_rate"]
        is arm["seconds_per_verified"]
        is arm["tokens_per_verified"]
        is arm["tokens_per_completed"]
        is None
    )
    assert "n/a" in render_markdown(report)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "change",
    [
        {"seconds": float("nan")},
        {"total_tokens": -1},
        {"task_hash": "other"},
        {"assisted": True},
        {"replay_from": 1},
    ],
)
def test_refuse_invalid_pairs(change):
    row = episode("secret-id", READ, DONE)
    with pytest.raises(ValueError):
        paired_report([row], [dict(row, **change)])


def test_privacy_flag_must_be_boolean_and_terminal_ids_cannot_control_output():
    identifier = "x\n\x1b[31m`"
    before = [episode(identifier, DONE)]
    after = [episode(identifier, READ, DONE)]
    with pytest.raises(ValueError):
        paired_report(before, after, development="false")
    report = paired_report(before, after, development=True)
    text = render_markdown(report)
    assert "\x1b" not in text and r"x\n\x1b[31m\x60" in text


def test_reject_malformed_traces_without_repeating_private_input():
    row = episode("secret-id", READ, DONE)
    del row["steps"][0]["action"]
    with pytest.raises(ValueError, match="episode"):
        paired_report([row], [row])


def test_disjoint_failures_do_not_hide_cost_or_generate_non_finite_numbers():
    right = episode("first", READ, DONE)
    wrong = episode("second", DONE)
    report = paired_report([right, wrong], [wrong, right])
    arm = report["baseline"]
    assert arm["tokens_per_verified"] == right["total_tokens"] + wrong["total_tokens"]
    assert arm["tokens_per_completed"] == arm["tokens_per_verified"] / 2
    assert arm["seconds_per_verified"] == right["seconds"] + wrong["seconds"]
    mixed = paired_report([wrong], [wrong])
    assert mixed["candidate"]["tokens_per_verified"] is None
    assert mixed["candidate"]["tokens_per_completed"] == wrong["total_tokens"]
