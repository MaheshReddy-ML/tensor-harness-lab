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
