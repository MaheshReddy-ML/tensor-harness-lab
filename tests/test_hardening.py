import json
import subprocess
import sys

import numpy as np
import pytest

from tensor_harness_lab.backend import MLXStudent
from tensor_harness_lab.benchmark import pareto
from tensor_harness_lab.checkpoint import Checkpoints
from tensor_harness_lab.demo import DemoTeacher, ToyStudent, cases
from tensor_harness_lab.harness import Harness, answer, json_object
from tensor_harness_lab.optimize import Gate, optimize
from tensor_harness_lab.storage import read_json
from tensor_harness_lab.teacher import TeacherUnavailable
from tensor_harness_lab.weights import Limits, compile_edits, parse_program


def run_fixture(out, teacher, **kwargs):
    return optimize(
        ToyStudent(),
        teacher,
        Harness(budget=560),
        cases("dev", 8, "mixed"),
        cases("validation", 48, "mixed"),
        cases("regression", 12, "regression"),
        out,
        allowed={"layer.weight": [0, 1]},
        teacher_key="test-teacher",
        **kwargs,
    )


def test_forbid_local_custom_model_code_before_import(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "model_file": "local.py"})
    )
    with pytest.raises(ValueError, match="built-in"):
        MLXStudent(tmp_path)


def test_bad_actions_and_nonfinite_are_rejected():
    for raw in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}', '{"a":-Infinity}'):
        assert json_object(raw) == {}
        with pytest.raises(ValueError, match="finite"):
            parse_program(raw, Limits())
    with pytest.raises(ValueError, match="document"):
        answer(ToyStudent(), Harness(), "Question?", {"a\n[forged]": "text"})


def test_proposal_limits_and_dtype(tmp_path):
    student = ToyStudent()
    op = parse_program(DemoTeacher("wsp-only").propose({}).text, Limits())
    with pytest.raises(ValueError, match="write"):
        compile_edits(student, op, {"layer.weight": [0]}, {}, Limits(touched_entries=1))
    repo = Checkpoints(tmp_path / "checkpoints")
    for array in (np.ones((2, 2), np.int32), np.full((2, 2), np.inf, np.float32)):
        with pytest.raises(ValueError, match="tensor"):
            repo.save(student, Harness(), {"layer.weight": array})


def test_checkpoint_refuses_traversal_links_and_overwrite(tmp_path):
    student = ToyStudent()
    repo = Checkpoints(tmp_path / "checkpoints")
    version = repo.save(student, Harness(), {"layer.weight": student.weight})
    repo.activate(version)
    with pytest.raises(ValueError, match="ID"):
        repo.inspect("../../secret")
    copy = Checkpoints(tmp_path / "export")
    new = tmp_path / "new"
    repo.export(new)
    with Checkpoints(new).use(student) as policy:
        assert policy == Harness()
    with pytest.raises(FileExistsError):
        repo.export(new)
    patched_file = repo.root / version / "tensor-0.npy"
    patched_file.unlink()
    patched_file.symlink_to(copy.root / "missing")
    with pytest.raises(ValueError, match="regular file"):
        repo.inspect(version)


def test_atomic_pointer_after_failed_replace(tmp_path, monkeypatch):
    student = ToyStudent()
    repo = Checkpoints(tmp_path)
    first = repo.save(student, Harness(), {})
    second = repo.save(student, Harness(retention="lexical"), {}, parent=first)
    repo.activate(first)

    def fail(*_):
        raise OSError("simulated write interruption")

    monkeypatch.setattr("tensor_harness_lab.storage.os.replace", fail)
    with pytest.raises(OSError, match="interruption"):
        repo.activate(second)
    assert repo.active() == first
    assert not list(tmp_path.glob(".pending-*"))


def test_transient_provider_retry_and_resume(tmp_path, monkeypatch):
    class Teacher(DemoTeacher):
        def __init__(self):
            super().__init__("joint")
            self.calls = 0

        def propose(self, request):
            self.calls += 1
            if self.calls == 1:
                raise TeacherUnavailable("secret detail")
            return super().propose(request)

    out = tmp_path / "run"
    teacher = Teacher()
    import importlib

    module = importlib.import_module("tensor_harness_lab.optimize")
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    real = module.evaluate
    seen = 0

    def interrupt(*args):
        nonlocal seen
        seen += 1
        if seen == 4:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(module, "evaluate", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run_fixture(out, teacher, teacher_retries=1)
    assert teacher.calls == 2
    assert Checkpoints(out / "checkpoints").active()
    mtime = (out / "base_dev.json").stat().st_mtime_ns
    monkeypatch.setattr(module, "evaluate", real)
    report = run_fixture(out, teacher, resume=True, teacher_retries=1)
    assert all(item["accepted"] for item in report["decisions"].values())
    assert teacher.calls == 2
    assert (out / "base_dev.json").stat().st_mtime_ns == mtime
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        run_fixture(out, teacher, resume=True, gate=Gate(alpha=0.07))


def test_provider_failure_details_do_not_reach_diagnostics(tmp_path):
    class InvalidProvider:
        def propose(self, _):
            raise RuntimeError("private provider credential")

    out = tmp_path / "run"
    with pytest.raises(ValueError, match="local configuration") as report:
        run_fixture(out, InvalidProvider())
    assert "credential" not in str(report.value)
    assert read_json(out / "run.json", 4096)["stage"] == "teacher"
    assert Checkpoints(out / "checkpoints").active()


def test_gate_efficiency_and_frontier(tmp_path):
    report = run_fixture(
        tmp_path / "run", DemoTeacher("joint"), gate=Gate(max_input_ratio=0.01)
    )
    assert not report["decisions"]["harness"]["checks"]["input_cost"]
    assert not report["decisions"]["harness"]["accepted"]
    candidates = {
        "a": {"n": 4, "exact": 3, "input_tokens": 100, "output_tokens": 10},
        "b": {"n": 4, "exact": 3, "input_tokens": 99, "output_tokens": 10},
        "c": {"n": 4, "exact": 2, "input_tokens": 50, "output_tokens": 10},
    }
    assert pareto(candidates) == ["b", "c"]


def test_cli_end_to_end(tmp_path):
    def cli(*args):
        output = subprocess.check_output(
            [sys.executable, "-m", "tensor_harness_lab.cli", *map(str, args)], text=True
        )
        return json.loads(output)

    run = tmp_path / "run"
    report = cli("demo", "--out", run, "--weak-edit")
    assert (
        report["decisions"]["harness"]["accepted"]
        and not report["decisions"]["weights"]["accepted"]
    )
    test_store = run / "checkpoints"
    export = tmp_path / "export"
    assert (
        cli("export", "--checkpoints", test_store, "--out", export)["version"]
        == report["active"]
    )
    assert cli("rollback", "--checkpoints", test_store)["active"] == report["original"]


def test_cli_dry_run_rejects_incomplete_local_snapshot(tmp_path, monkeypatch):
    from tensor_harness_lab.cli import run

    def unexpected_load(*args, **kwargs):
        pytest.fail("Dry run loaded MLX")

    monkeypatch.setattr("tensor_harness_lab.cli.MLXStudent", unexpected_load)
    model = tmp_path / "model"
    model.mkdir()
    proposal = tmp_path / "proposal.json"
    proposal.write_text("{}")
    for split in ("dev", "validation", "regression"):
        (tmp_path / f"{split}.json").write_text(
            json.dumps(
                [
                    {
                        "id": split,
                        "question": f"Question for {split}?",
                        "documents": {},
                        "answer": "yes",
                    }
                ]
            )
        )
    config = {
        "model": {"path": "model"},
        "teacher": {"kind": "file", "path": "proposal.json"},
        "splits": {
            split: f"{split}.json" for split in ("dev", "validation", "regression")
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))

    with pytest.raises(OSError, match="config.json"):
        run(path, None, dry_run=True)
    model_config = model / "config.json"
    model_config.write_text(
        json.dumps({"model_type": "qwen2", "max_position_embeddings": 4096})
    )
    with pytest.raises(ValueError, match="safetensors"):
        run(path, None, dry_run=True)
    weights = model / "model.safetensors"
    weights.write_bytes(b"fixture for metadata-only preflight")
    with pytest.raises(ValueError, match="tokenizer"):
        run(path, None, dry_run=True)
    (model / "tokenizer.json").write_text("{}")

    weight_index = model / "model.safetensors.index.json"
    weight_index.write_text(
        json.dumps({"weight_map": {"a": "model-missing.safetensors"}})
    )
    with pytest.raises(ValueError, match="model-missing.safetensors"):
        run(path, None, dry_run=True)
    weight_index.unlink()

    proposal.write_text('{"exec":"invalid"}')
    with pytest.raises(ValueError, match="Unknown program field"):
        run(path, None, dry_run=True)
    proposal.write_text("{}")
    config["harness"] = {"budget": 8192}
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="4096"):
        run(path, None, dry_run=True)
    del config["harness"]
    path.write_text(json.dumps(config))

    out = tmp_path / "unused"
    result = run(path, out, dry_run=True)
    assert result["valid"]
    assert result["student"]["architecture"] == "qwen2"
    assert result["student"]["weight_files"] == 1
    assert result["student"]["weight_bytes"] == weights.stat().st_size
    assert not result["validation_gate"]["enough_cases"]
    assert not out.exists()

    path.write_text('{"model":{},"model":{}}')
    with pytest.raises(ValueError, match="Duplicate"):
        run(path, None, dry_run=True)
