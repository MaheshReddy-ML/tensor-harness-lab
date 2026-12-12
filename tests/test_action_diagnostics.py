"""Action failures must be visible without trusting or exposing invalid output."""

from types import SimpleNamespace

import pytest

from tensor_harness_lab.backend import Generation, MLXStudent
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.react import Policy, Task, run_task
from tensor_harness_lab.repair import localize
from tensor_harness_lab.repair_stats import summarize

END = "<|im_start|>assistant\n"
EMPTY = "<think>\n\n</think>\n\n"


@pytest.mark.parametrize(
    "model,thinking,tail,expected",
    [
        ("qwen3", False, END, END + EMPTY),
        ("qwen3", False, END + EMPTY, END + EMPTY),
        ("qwen3", True, END, END),
        ("qwen2", False, END, END),
        ("qwen3", False, "other", "other"),
    ],
)
def test_qwen3_legacy_template(tmp_path, model, thinking, tail, expected):
    student = MLXStudent.__new__(MLXStudent)
    student.directory = tmp_path
    student.thinking = thinking
    student.architecture = model

    def template(messages, **options):
        assert options["enable_thinking"] == thinking
        return list(tail.encode())

    student.tokenizer = SimpleNamespace(
        apply_chat_template=template,
        encode=lambda x, **kw: list(x.encode()),
        decode=lambda x: bytes(x).decode(),
    )
    assert student.decode(student.prompt("system", "user")) == expected


@pytest.mark.parametrize(
    "raw,reason",
    [
        (
            '<think>private text</think>{"action":"finish","summary":"ok","answer":"x"}',
            "invalid_json",
        ),
        ("{", "invalid_json"),
        ('{"action":"lookup","key":"A"}', "missing_summary"),
        ('{"summary":"yes"}', "missing_action"),
        ('{"action":"calculate","summary":"s","a":"4","op":"*","b":2}', "operand_type"),
        (
            '{"action":"calculate","summary":"s","arguments":{},"observation":{"result":"4"}}',
            "history_fields",
        ),
    ],
)
def test_diagnostic_rejections(raw, reason):
    student = ToyStudent()
    student.generate = lambda *_: Generation(raw, 128, 0)
    row = run_task(
        student,
        Task("dev", "basic", "Read A", "x", {"A": "x"}),
        Policy(max_steps=1),
        trace=True,
    )
    step = row["steps"][0]
    assert step["failure_detail"] == reason and step["output_at_cap"]
    assert reason in localize(row)["events"][0]["kinds"]
    assert "private text" not in str(row)
    assert not step["executed"] and row["raw_invalid"] == 1
    assert row["rejected_calls"] == int(
        reason in {"operand_type", "history_fields", "missing_summary"}
    )
    assert row["executed_invalid"] == 0
    if reason == "invalid_json":
        assert "JSON" in step["observation"]
    row["step_accuracy"] = None
    metrics = summarize([row])
    assert metrics["failure_details"] == {reason: 1}
    assert metrics["invalid_at_cap"] == 1


def test_finish_feedback_keeps_the_trace_and_waits_until_final_submission():
    from tensor_harness_lab.react import RepairPolicy

    script = iter(
        [
            '{"action":"calculate","answer":4,"summary":"misplaced answer"}',
            '{"action":"finish","summary":"done","answer":"4"}',
        ]
    )
    prompts = []

    def generate(tokens, cap):
        prompts.append(student.decode(tokens))
        text = next(script)
        return Generation(text, len(text), 0.0)

    student = ToyStudent()
    student.generate = generate
    row = run_task(
        student,
        Task("dev", "math", "Two plus two?", "4", {}),
        RepairPolicy(adaptive=True, finish_feedback=True, max_steps=2),
        trace=True,
    )
    assert "Only finish" in prompts[1] and "Only finish" not in prompts[0]
    assert row["steps"][0]["arguments"]["answer"] == 4
    assert row["exact"] and not row["first_pass"] and row["retries"] == 1
    assert row["raw_invalid"] == row["rejected_calls"] == 1


def test_completed_legacy_response_is_replayable():
    student = ToyStudent()
    student.generate = lambda *_: Generation("no json", 2, 0.0)
    task = Task("case", "math", "What?", "x", {})
    row = run_task(student, task, Policy(max_steps=1), legacy_feedback=True, trace=True)
    assert row["steps"][0]["observation"] == "Include a brief summary."


def test_finish_feedback_does_not_redirect_unrelated_errors():
    from tensor_harness_lab.react import RepairPolicy, step_prompt

    student = ToyStudent()
    task = Task("case", "math", "What?", "4", {})
    for action in (
        '{"action":"invented","answer":"4","summary":"guess"}',
        '{"action":"calculate","a":"2","op":"+","b":2,"summary":"wrong type"}',
    ):
        student.generate = lambda *_args, raw=action: Generation(raw, len(raw), 0.0)
        policy = RepairPolicy(adaptive=True, max_steps=2, finish_feedback=True)
        row = run_task(student, task, policy, trace=True)
        assert "Only finish" not in student.decode(
            step_prompt(student, task, policy, row["steps"][:1])
        )
        assert row["raw_invalid"] == 2 and not row["completed"]


def test_qwen3_fingerprint_separates_prompt_modes(tmp_path):
    from hashlib import sha256

    student = MLXStudent.__new__(MLXStudent)
    student.architecture = "qwen3"
    student._fingerprint = None
    student.thinking = False
    student.directory = tmp_path
    old = sha256(b"mlx-lm:thinking=False\n").hexdigest()
    assert student.fingerprint(refresh=True) != old
    student.architecture = "qwen2"
    assert student.fingerprint(refresh=True) == old
