import json
from dataclasses import replace

import numpy as np
import pytest

from tensor_harness_lab import (
    Checkpoints,
    Harness,
    Limits,
    Task,
    answer,
    compare,
    evaluate,
)
from tensor_harness_lab.backend import Generation
from tensor_harness_lab.benchmark import verify_splits
from tensor_harness_lab.demo import DemoTeacher, ToyStudent, cases, run_demo
from tensor_harness_lab.optimize import optimize
from tensor_harness_lab.teacher import Proposal
from tensor_harness_lab.weights import (
    compile_edits,
    evidence,
    parse_program,
    temporary_patch,
)


@pytest.mark.parametrize("mode", ["harness-only", "wsp-only", "joint"])
def test_modes_teacher_free_inference_and_rollback(tmp_path, mode):
    out = tmp_path / "run"
    report = run_demo(out, mode)
    assert report["active"] != report["original"]
    assert all(d["accepted"] for d in report["decisions"].values())
    repo = Checkpoints(out / "checkpoints")
    fresh = ToyStudent()
    with repo.use(fresh) as policy:
        group = {"wsp-only": "sign", "harness-only": "lookup", "joint": "mixed"}[mode]
        assert all(x.exact for x in evaluate(fresh, policy, cases("future", 12, group)))
    np.testing.assert_array_equal(fresh.weight, np.ones((2, 2), np.float32))
    effective = repo.rollback(report["original"])
    assert repo.active() == effective == report["original"]


def test_failed_edit_preserves_accepted_harness(tmp_path):
    out = tmp_path / "joint"
    report = run_demo(out, weak=True)
    assert report["decisions"]["harness"]["accepted"]
    assert not report["decisions"]["weights"]["accepted"]
    repo = Checkpoints(out / "checkpoints")
    assert repo.inspect(repo.active())["tensors"] == {}
    assert (out / "targeted_validation.json").is_file()


@pytest.mark.parametrize(
    "text",
    [
        '{"edits":[],"edits":[]}',
        '{"exec":"import os"}',
        '{"harness":[]}',
        '{"edits":[{},{},{}]}',
        '{"rationale":"' + ("x" * 9000) + '"}',
        '["edits"]',
    ],
)
def test_reject_invalid_program(text):
    with pytest.raises(ValueError):
        parse_program(text, Limits())


def test_permission_norm_controls_restore_and_integrity(tmp_path):
    student = ToyStudent()
    program = parse_program(DemoTeacher("wsp-only").propose({}).text, Limits())
    for permission in ({}, {"layer.weight": [1]}):
        with pytest.raises(ValueError):
            compile_edits(student, program, permission, {}, Limits())
    with pytest.raises(ValueError):
        compile_edits(
            student, program, {"layer.weight": [0]}, {}, Limits(max_relative_norm=0.001)
        )
    patch, randoms, detail = compile_edits(
        student, program, {"layer.weight": [0]}, {}, Limits()
    )
    assert detail[0]["requested_entries"] == 2
    for variant in [patch, *randoms]:
        delta = variant["layer.weight"] - student.weight
        assert np.all(delta[:, 1] == 0)
        assert np.linalg.norm(delta) == pytest.approx(0.1, abs=1e-6)
    with pytest.raises(RuntimeError), temporary_patch(student, patch):
        assert student.weight[0, 0] > 1
        raise RuntimeError("rollback after failure")
    assert student.weight[0, 0] == 1
    repo = Checkpoints(tmp_path / "repo")
    version = repo.save(student, Harness(), patch)
    repo.activate(version)
    path = tmp_path / "repo" / version / "tensor-0.npy"
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        repo.inspect(version)


def test_contrast_projection_and_denied_probe():
    student = ToyStudent()
    tasks = cases("development", 3, "sign")
    trials = [
        {"id": "change", "module": "layer", "pairs": [[tasks[0].id, tasks[1].id]]}
    ]
    with pytest.raises(ValueError):
        evidence(student, trials, {}, tasks)
    bank = evidence(student, trials, {"layer.weight": [0]}, tasks)
    plan = {
        "edits": [
            {
                "op": "project_out",
                "tensor": "layer.weight",
                "probe": "change",
                "strength": 0.2,
                "count": 1,
            }
        ]
    }
    patch, _, _ = compile_edits(student, plan, {"layer.weight": [0]}, bank, Limits())
    assert patch["layer.weight"][0, 0] < student.weight[0, 0]
    assert np.array_equal(patch["layer.weight"][:, 1], student.weight[:, 1])


def test_context_budget_actions_and_no_gold_at_runtime():
    class ActionStudent(ToyStudent):
        def __init__(self):
            super().__init__()
            self.inputs = []

        def generate(self, tokens, cap):
            self.inputs.append(self.decode(tokens))
            if len(self.inputs) == 1:
                return Generation('{"action":"get","id":"old"}', 20, 0)
            return Generation('{"answer":"blue","citations":["old"]}', 20, 0)

    student = ActionStudent()
    docs = {"old": "blue." * 50, "fresh": "misc." * 50}
    raw, visible, actions, cost = answer(
        student, Harness(budget=620, student_actions=1), "Which color?", docs
    )
    assert "old" in visible
    assert {"actor": "student", "action": "get", "id": "old"} in actions
    assert "blue" in raw
    assert cost["input"] == sum(map(len, student.inputs))
    assert all(len(x) + 100 <= 620 for x in student.inputs)


def test_case_integrity_signed_values_and_pairs():
    task = Task("a", "a question", {}, "-2")
    with pytest.raises(ValueError):
        verify_splits((task,), (replace(task, id="b", answer="2"),))

    class Numeric(ToyStudent):
        def generate(self, tokens, cap):
            return Generation('{"answer":"2","citations":[]}', 12, 0)

    a = evaluate(Numeric(), Harness(), [task])
    b = evaluate(Numeric(), Harness(), [replace(task, answer="2")])
    assert compare(a, b)["wins"] == 1
    with pytest.raises(ValueError):
        compare(a, evaluate(Numeric(), Harness(), [replace(task, id="b")]))


def test_teacher_only_receives_development_and_gate_rejects_regressions(tmp_path):
    class HarmfulTeacher:
        def propose(self, request):
            opaque = json.dumps(request)
            assert (
                "validation-secret" not in opaque and "regression-secret" not in opaque
            )
            return Proposal('{"harness":{"instruction":"HARM"}}')

    class HarmfulStudent(ToyStudent):
        def generate(self, tokens, cap):
            raw = self.decode(tokens)
            answer = (
                "pass" if ("HARM" in raw) != ("regression-secret" in raw) else "fail"
            )
            return Generation(json.dumps({"answer": answer, "citations": []}), 16, 0)

    out = tmp_path / "test"
    report = optimize(
        HarmfulStudent(),
        HarmfulTeacher(),
        Harness(),
        (Task("dev", "development", {}, "pass"),),
        tuple(Task(f"v{i}", f"validation-secret {i}", {}, "pass") for i in range(48)),
        (Task("s", "regression-secret", {}, "pass"),),
        out,
        mode="harness-only",
    )
    assert not report["decisions"]["harness"]["accepted"]
    assert report["decisions"]["harness"]["checks"]["gain"]
    assert not report["decisions"]["harness"]["checks"]["regressions"]
