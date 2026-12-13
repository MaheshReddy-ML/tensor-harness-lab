"""Local adapter checks requiring neither MLX nor a model download."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tensor_harness_lab import (
    Checkpoints,
    Generation,
    Harness,
    LocalTeacher,
    MLXStudent,
    answer,
    doctor,
    react,
)
from tensor_harness_lab.demo import ToyStudent


def test_harness_rejects_adapter_overrun():
    student = ToyStudent()
    student.generate = lambda tokens, cap: Generation("answer", cap + 1, 0.0)
    with pytest.raises(ValueError, match="cap"):
        answer(student, Harness(), "Read the sign.", {})


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, TimeoutError])
def test_overlay_invalidates_cache_before_use_and_after_cancellation(
    tmp_path, interrupt
):
    class Cached(ToyStudent):
        cached = None

        def read(self):
            if self.cached is None:
                self.cached = float(self.weight[0, 0])
            return self.cached

        def invalidate_cache(self):
            self.cached = None

    student = Cached()
    checkpoints = Checkpoints(tmp_path)
    version = checkpoints.save(student, Harness(), {"layer.weight": student.weight * 2})
    assert student.read() == 1
    with pytest.raises(interrupt), checkpoints.use(student, version):
        assert student.read() == 2
        raise interrupt
    assert student.read() == 1


def test_mlx_generation_forwards_cap_and_releases_limit_after_interrupt(monkeypatch):
    student = MLXStudent.__new__(MLXStudent)
    student.memory_mib = 512
    limits = []
    student.mx = SimpleNamespace(
        set_memory_limit=lambda value: limits.append(value) or 1234,
        reset_peak_memory=lambda: None,
    )
    student.model = student.tokenizer = object()

    def generate(model, tokenizer, *, prompt, max_tokens, verbose):
        assert max_tokens == 7 and prompt == [22, 17]
        assert limits == [512 * 2**20]
        raise KeyboardInterrupt

    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(generate=generate))
    with pytest.raises(KeyboardInterrupt):
        student.generate([22, 17], 7)
    assert limits == [512 * 2**20, 1234]


@pytest.mark.parametrize(
    "name", ["tokenizer.json", "chat_template.jinja", "model.safetensors"]
)
def test_refreshed_snapshot_identity_rejects_old_overlay(tmp_path, name):
    student = MLXStudent.__new__(MLXStudent)
    student.directory = tmp_path
    student.architecture = "qwen2"
    student.thinking = False
    student._fingerprint = None
    path = tmp_path / name
    path.write_bytes(b"original")
    store = Checkpoints(tmp_path / "checkpoints")
    saved = store.save(student, Harness(), {})
    path.write_bytes(b"changed")
    student.fingerprint(refresh=True)
    with pytest.raises(ValueError, match="fingerprint"), store.use(student, saved):
        pytest.fail("accepted a stale overlay")


def test_reject_native_overflow_and_packed_edits_without_writing():
    student = MLXStudent.__new__(MLXStudent)
    student.mx = SimpleNamespace(
        bfloat16=object(),
        float16=np.float16,
        float32=np.float32,
        array=np.array,
        eval=lambda *args: None,
    )
    for dtype, message in [(np.float16, "overflow"), (np.uint32, "dense")]:
        original = np.ones((2, 2), dtype=dtype)
        student.model = SimpleNamespace(weight=original)
        with np.errstate(over="ignore"), pytest.raises(ValueError, match=message):
            student.store_tensor("weight", np.full((2, 2), 1e9, dtype=np.float32))
        assert student.model.weight is original


@pytest.mark.parametrize(
    ("response", "field"),
    [
        (None, "Generation"),
        (Generation(b"wrong", 1, 0.0), "text"),
        (Generation("{}", 129, 0.0), "cap"),
        (Generation("{}", 1, float("nan")), "seconds"),
        (Generation("{}", 1, 0.0, peak_gib=-1), "peak_gib"),
        (Generation("{}", 1, 0.0, processed_tokens=True), "processed_tokens"),
    ],
)
def test_reject_malformed_generations_before_consumption(response, field):
    student = ToyStudent()
    student.generate = lambda *_: response
    with pytest.raises((TypeError, ValueError), match=field):
        LocalTeacher(student, max_tokens=64).propose({})
    with pytest.raises((TypeError, ValueError), match=field):
        react.run_task(
            student, react.Task("x", "test", "What?", "1", {}), react.Policy()
        )


def test_local_teacher_uses_its_own_bound():
    student = ToyStudent()
    student.generate = lambda tokens, cap: Generation("{}", cap, 0.5)
    teacher = LocalTeacher(student, max_tokens=64)
    proposal = teacher.propose({})
    assert (proposal.text, proposal.output_tokens, proposal.seconds) == ("{}", 64, 0.5)
    student.generate = lambda tokens, cap: Generation("{}", cap + 1, 0.0)
    with pytest.raises(ValueError, match="cap"):
        teacher.propose({})


def test_doctor_rejects_overrun_before_passing_probe(tmp_path, monkeypatch):
    student = ToyStudent()
    student.architecture = "test"
    student.generate = lambda tokens, cap: Generation("private", cap + 1, 0.0)
    monkeypatch.setattr(doctor, "_mlx_status", lambda: "installed")
    monkeypatch.setattr(doctor, "MLXStudent", lambda *a, **kw: student)
    report = doctor.check("test", tmp_path)
    assert report["core"] == "passed" and not report["ok"]
    assert "cap" in report["error"] and "private" not in str(report)
