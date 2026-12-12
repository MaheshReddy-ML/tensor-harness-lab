import numpy as np
import pytest

from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.weights import Limits, compile_edits, temporary_patch


def test_patch_attempts_every_restore_after_one_raises():
    class Student:
        def __init__(self):
            self.values = {"first": 1, "second": 2}

        def snapshot_tensor(self, name):
            return self.values[name]

        def store_tensor(self, name, value):
            self.values[name] = value
            return {}

        def restore_tensor(self, name, snapshot):
            if name == "second":
                raise RuntimeError("adapter restore failed")
            self.values[name] = snapshot

    student = Student()
    with (
        pytest.raises(RuntimeError, match="restore failed"),
        temporary_patch(student, {"first": 3, "second": 4}),
    ):
        assert student.values["first"] == 3
    assert student.values["first"] == 1


def test_projection_declines_invalid_practice_features():
    program = {
        "edits": [
            {
                "op": "project_out",
                "tensor": "layer.weight",
                "probe": "signal",
                "count": 1,
                "strength": 0.1,
            }
        ]
    }
    features = np.array([np.nan, 1])
    direction = np.array([1, 1])
    with pytest.raises(ValueError, match="finite"):
        compile_edits(
            ToyStudent(),
            program,
            {"layer.weight": None},
            {"signal": ("layer", features, direction)},
            Limits(),
        )


def test_touched_entry_budget_is_checked_before_mathematical_write(monkeypatch):
    program = {
        "edits": [
            {
                "op": "rank_one",
                "tensor": "layer.weight",
                "columns": [0],
                "left": [1, 0],
                "right": [1],
                "strength": 0.1,
            }
        ]
    }

    def unexpected_outer(*args, **kwargs):
        pytest.fail("An over-budget edit allocated its update")

    monkeypatch.setattr(np, "outer", unexpected_outer)
    with pytest.raises(ValueError, match="write"):
        compile_edits(
            ToyStudent(),
            program,
            {"layer.weight": [0]},
            {},
            Limits(touched_entries=1),
        )


def test_declines_matched_controls_that_overflow_stored_precision():
    student = ToyStudent()
    student.weight[0, 0] = np.finfo(np.float32).max
    program = {
        "edits": [
            {
                "op": "project_out",
                "tensor": "layer.weight",
                "probe": "signal",
                "count": 1,
                "strength": 0.25,
            }
        ]
    }
    with (
        np.errstate(over="ignore"),
        pytest.raises(ValueError, match="Random control.*FP32"),
    ):
        compile_edits(
            student,
            program,
            {"layer.weight": [0]},
            {"signal": ("layer", np.array([1, 0]), np.array([1, 0]))},
            Limits(),
        )


def test_edit_checks_write_budget_before_materializing_a_dense_read(monkeypatch):
    student = ToyStudent()

    def unexpected_read(*args, **kwargs):
        pytest.fail("An over-budget edit materialized the original tensor")

    monkeypatch.setattr(student, "tensor", unexpected_read)
    program = {
        "edits": [
            {
                "op": "rank_one",
                "tensor": "layer.weight",
                "columns": [0],
                "left": [1, 0],
                "right": [1],
                "strength": 0.1,
            }
        ]
    }
    with pytest.raises(ValueError, match="write"):
        compile_edits(
            student, program, {"layer.weight": [0]}, {}, Limits(touched_entries=1)
        )


@pytest.mark.parametrize("shape", [(1, 1), (2, 8), (8, 2), (16, 16)])
def test_valid_edits_and_controls_remain_local_and_deterministic(shape):
    rng = np.random.default_rng(7301)
    student = ToyStudent()
    student.weight = rng.uniform(0.8, 1.2, size=shape).astype(np.float32)
    original = student.weight.copy()
    columns = sorted({0, shape[1] - 1})
    program = {
        "edits": [
            {
                "op": "rank_one",
                "tensor": "layer.weight",
                "columns": columns,
                "left": rng.uniform(0.3, 0.6, size=shape[0]).tolist(),
                "right": rng.uniform(-0.8, -0.4, size=len(columns)).tolist(),
                "strength": 0.2,
            }
        ]
    }
    params = (student, program, {"layer.weight": columns}, {}, Limits())
    target, controls, details = compile_edits(*params)
    second_target, second_controls, _ = compile_edits(*params)
    untouched = sorted(set(range(shape[1])) - set(columns))
    np.testing.assert_array_equal(student.weight, original)
    for result, repeated in zip(
        [target, *controls], [second_target, *second_controls], strict=True
    ):
        candidate = result["layer.weight"]
        np.testing.assert_array_equal(candidate, repeated["layer.weight"])
        np.testing.assert_array_equal(candidate[:, untouched], original[:, untouched])
        delta = candidate.astype(np.float64) - original
        assert np.linalg.norm(delta) == pytest.approx(
            details[0]["pre_rounding_norm"], abs=5e-7
        )
