import json

import pytest

from tensor_harness_lab.backend import Generation
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.react import Policy, Task, run_task


class Script(ToyStudent):
    def __init__(self, *actions):
        super().__init__()
        self.actions = iter(actions)
        self.prompts = []

    def generate(self, tokens, cap):
        self.prompts.append(self.decode(tokens))
        action = next(self.actions)
        text = action if isinstance(action, str) else json.dumps(action)
        assert len(text) <= cap
        return Generation(text, len(text), 0.1, 0.2)


LOOK = {"summary": "read", "action": "lookup", "key": "A"}
CALC = {"summary": "double", "action": "calculate", "a": 3, "op": "*", "b": 2}
END = {"summary": "done", "action": "finish", "answer": "6"}
CASE = Task(
    "t",
    "math",
    "Double A",
    "6",
    {"A": "3", "B": "hidden"},
    ("A",),
    ("lookup", "calculate"),
)


def test_observe_update_finish_and_account():
    student = Script(LOOK, CALC, END)
    result = run_task(student, CASE, Policy())
    assert result["grounded"] and result["exact"] and result["completed"]
    assert (
        result["tool_accuracy"]
        == result["evidence_recall"]
        == result["context_retention"]
        == 1
    )
    assert "hidden" not in str(student.prompts)
    assert result["input_tokens"] == sum(map(len, student.prompts))
    assert result["output_tokens"] == sum(len(json.dumps(a)) for a in (LOOK, CALC, END))
    assert result["steps"][1]["observation"] == "6"
    assert result["steps"][2]["retained"] == ["A"]
    assert result["peak_gib"] == 0.2
    assert result["recovered"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "bad",
    [
        dict(LOOK, key="missing"),
        dict(CALC, op="//", b=0),
        dict(CALC, a=True),
        dict(CALC, op="**"),
        dict(CALC, b=10**10),
        dict(LOOK, exec="ls"),
        dict(LOOK, action="shell"),
        '{"summary":"s","action":"lookup","key":"A","key":"B"}',
        "[]",
    ],
)
def test_recover_from_invalid_student_action(bad):
    student = Script(bad, LOOK, END)
    result = run_task(student, CASE, Policy())
    assert result["invalid_calls"] == 1 and result["recovered"]
    assert result["steps"][0]["error"] and result["grounded"]
    assert result["steps"][0]["observation"] in student.prompts[1]
    assert not run_task(Script(bad), CASE, Policy(recover=False))["completed"]


def test_bounded_loop_and_verification():
    result = run_task(Script(LOOK, LOOK, LOOK), CASE, Policy())
    assert result["status"] == "loop" and result["redundant_actions"] == 2
    assert result["repeated_summaries"] == 2 and not result["completed"]
    verified = run_task(
        Script(END, LOOK, END),
        CASE,
        Policy(verify=True, plan=True, compact=True, evidence_first=True),
    )
    assert verified["grounded"] and len(verified["steps"]) == 3
    assert run_task(Script(LOOK), CASE, Policy(max_steps=1))["status"] == "step_limit"


def test_direct_and_reasoning_have_no_access_to_tools():
    student = Script("6")
    result = run_task(student, CASE, Policy(), "direct")
    assert result["exact"] and result["premature"] and not result["grounded"]
    assert "hidden" not in student.prompts[0]
    assert not run_task(Script(LOOK), CASE, Policy(), "reasoning")["completed"]
    assert run_task(Script(END), CASE, Policy(), "reasoning")["exact"]
    assert run_task(
        Script({"answer": "6", "action": "finish"}), CASE, Policy(strict=False)
    )["exact"]


def test_context_limit_prevents_generation_and_never_leaks_gold():
    task = Task("x", "math", "Double A", "private-gold", CASE.facts)
    student = Script(END)
    result = run_task(student, task, Policy())
    assert not result["exact"] and "private-gold" not in str((result, student.prompts))
    student.context_limit = 128
    assert run_task(student, CASE, Policy())["status"] == "context_limit"


@pytest.mark.parametrize(
    "kwargs",
    [{"max_steps": 9}, {"max_steps": True}, {"recover": 1}, {"plan": "answer"}],
)
def test_untrusted_configuration(kwargs):
    with pytest.raises(ValueError):
        Policy(**kwargs)


def test_classify_tasks_and_keep_evidence_with_context_pressure():
    a = dict(CALC, a=1)
    b = dict(CALC, a=2)
    base = Script(LOOK, a, b, END)
    base.context_limit = 800  # Only two complete observations fit.
    result = run_task(base, CASE, Policy())
    assert result["tool_dependent"] and not result["locality"]
    assert result["context_retention"] == 0
    priority = Script(LOOK, a, b, END)
    priority.context_limit = base.context_limit
    kept = run_task(priority, CASE, Policy(evidence_first=True))
    assert kept["context_retention"] == 1


def test_cooperative_deadline(monkeypatch):
    clock = iter([0, 1, 62, 63])
    monkeypatch.setattr("tensor_harness_lab.react.monotonic", lambda: next(clock))
    late = run_task(Script(END), CASE, Policy())
    assert late["status"] == "timeout" and not late["exact"]


def test_exhaust_cumulative_budget():
    task = Task("t", "math", "a" * 900, "6", {})
    student = Script(*(dict(CALC, a=i) for i in range(8)))
    result = run_task(student, task, Policy())
    assert result["status"] == "token_limit"
    assert result["total_tokens"] <= 8192


def test_malformed_fields_cannot_break_trajectory_encoding():
    student = Script(
        r'{"summary":"\ud800","action":"lookup","key":"A"}', dict(LOOK, action=[]), END
    )
    result = run_task(student, CASE, Policy())
    assert result["invalid_calls"] == 2
    assert all(isinstance(s["action"], str) for s in result["steps"])
    json.dumps(result, ensure_ascii=False).encode()


def test_adaptive_action_menu():
    student = Script(CALC, CALC, END)
    result = run_task(
        student, Task("x", "math", "Double three", "6", {}), Policy(adaptive=True)
    )
    assert result["exact"]
    assert "lookup" not in student.prompts[0]
    assert "Submit" in student.prompts[-1]
