"""Regression tests for durable checkpoints and recorded teacher responses."""

import json
import os

import pytest

from tensor_harness_lab.checkpoint import Checkpoints
from tensor_harness_lab.demo import DemoTeacher, ToyStudent, cases
from tensor_harness_lab.harness import Harness
from tensor_harness_lab.optimize import optimize
from tensor_harness_lab.teacher import Proposal


def run(out, teacher, *, resume=False):
    return optimize(
        ToyStudent(),
        teacher,
        Harness(budget=560),
        cases("dev", 3, "lookup"),
        cases("validation", 32, "lookup"),
        cases("regression", 4, "regression"),
        out,
        mode="harness-only",
        teacher_key="local-fixture",
        resume=resume,
    )


def test_completed_resume_checks_current_checkpoint(tmp_path):
    out = tmp_path / "run"
    teacher = DemoTeacher("harness-only")
    report = run(out, teacher)
    store = Checkpoints(out / "checkpoints")

    store.rollback(report["original"])
    assert run(out, teacher, resume=True) == report
    assert store.active() == report["original"]

    manifest = store.root / report["original"] / "manifest.json"
    manifest.write_bytes(b"invalid checkpoint")
    with pytest.raises(ValueError, match="manifest checksum mismatch"):
        run(out, teacher, resume=True)


def test_completed_resume_reports_missing_checkpoint_pointer(tmp_path):
    out = tmp_path / "run"
    teacher = DemoTeacher("harness-only")
    run(out, teacher)

    (out / "checkpoints" / "CURRENT").unlink()
    with pytest.raises(FileNotFoundError, match="CURRENT"):
        run(out, teacher, resume=True)


def test_bad_proposal_metadata_does_not_discard_valid_candidate(tmp_path):
    class Teacher:
        def propose(self, request):
            return Proposal(
                '{"harness":{"retention":"lexical"}}',
                input_tokens=-1,
                output_tokens=True,
                seconds=float("nan"),
                teacher="fixture",
            )

    out = tmp_path / "run"
    teacher = Teacher()
    report = run(out, teacher)
    assert report["decisions"]["harness"]["accepted"]
    assert report["teacher"] == {
        "input_tokens": None,
        "output_tokens": None,
        "seconds": None,
        "teacher": "fixture",
    }
    assert run(out, teacher, resume=True) == report


def test_ill_formed_unicode_proposal_is_recorded_as_rejected(tmp_path):
    class Teacher:
        def propose(self, request):
            return Proposal('{"rationale":"' + chr(0xD800) + '"}', teacher="fixture")

    out = tmp_path / "run"
    report = run(out, Teacher())
    assert not report["decisions"]["program"]["accepted"]
    assert report["active"] == report["original"]

    saved = json.loads((out / "teacher.json").read_text())
    assert saved["proposal"]["text"] == ""


def test_export_rolls_back_if_copied_tensor_cannot_be_synced(tmp_path, monkeypatch):
    student = ToyStudent()
    store = Checkpoints(tmp_path / "checkpoints")
    version = store.save(student, Harness(), {"layer.weight": student.weight})
    store.activate(version)
    destination = tmp_path / "exported"
    tensor = destination / version / "tensor-0.npy"
    fsync = os.fsync

    def sync(fd):
        if tensor.exists() and os.path.samestat(tensor.stat(), os.fstat(fd)):
            raise OSError("could not sync copied tensor")
        fsync(fd)

    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(OSError, match="could not sync copied tensor"):
        store.export(destination)
    assert not destination.exists()
    assert store.active() == version
    assert store.inspect(version)["base"] == student.fingerprint()


def test_json_escape_does_not_deliver_invalid_text_to_candidate(tmp_path):
    class Teacher:
        def propose(self, request):
            return Proposal(
                r'{"harness":{"retention":"lexical","instruction":"\ud800"}}'
            )

    report = run(tmp_path / "run", Teacher())
    assert report["decisions"]["harness"] == {
        "accepted": False,
        "error": "Teacher instruction must be valid UTF-8",
    }
    assert report["active"] == report["original"]


def test_interruption_before_completion_stamp_reuses_ready_work(tmp_path, monkeypatch):
    from importlib import import_module

    controller = import_module("tensor_harness_lab.optimize")
    write_json = controller.write_json

    def interrupt(path, data):
        if path.name == "run.json" and data["stage"] == "complete":
            raise OSError("could not record completion")
        write_json(path, data)

    out = tmp_path / "run"
    monkeypatch.setattr(controller, "write_json", interrupt)
    with pytest.raises(OSError, match="could not record completion"):
        run(out, DemoTeacher("harness-only"))

    store = Checkpoints(out / "checkpoints")
    report = json.loads((out / "report.json").read_text())
    assert report["decisions"]["harness"]["accepted"]
    assert store.active() == report["active"]
    assert json.loads((out / "run.json").read_text())["stage"] == "committing"

    def unexpected_call(*args, **kwargs):
        pytest.fail("Resume recomputed durable work")

    monkeypatch.setattr(controller, "write_json", write_json)
    monkeypatch.setattr(controller, "evaluate", unexpected_call)
    teacher = DemoTeacher("harness-only")
    monkeypatch.setattr(teacher, "propose", unexpected_call)
    assert run(out, teacher, resume=True) == report
    assert store.active() == report["active"]
    assert json.loads((out / "run.json").read_text())["stage"] == "complete"


def test_previous_promotion_rule_only_allows_completed_replay(tmp_path, monkeypatch):
    import importlib

    module = importlib.import_module("tensor_harness_lab.optimize")
    digest = module.digest_json

    def previous_rules(data):
        if isinstance(data, dict) and data.get("schema") == 3 and "gate" in data:
            return digest(data | {"schema": 2})
        return digest(data)

    out = tmp_path / "run"
    teacher = DemoTeacher("harness-only")
    with monkeypatch.context() as legacy:
        legacy.setattr(module, "digest_json", previous_rules)
        original = run(out, teacher)
    assert run(out, teacher, resume=True) == original
    path = out / "run.json"
    state = json.loads(path.read_text())
    path.write_text(json.dumps(state | {"stage": "baseline"}))
    with pytest.raises(ValueError, match="fingerprint"):
        run(out, teacher, resume=True)
