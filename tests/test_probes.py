import json
from types import SimpleNamespace

import numpy as np
import pytest

from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.probes import checked_patch, compile_trial, inspect_student

NAME = "layer.weight"
ALLOWED = {NAME: [0]}
DEV = [
    SimpleNamespace(id=str(i), question=f"Query {i}", facts={}, answer="hidden")
    for i in range(2)
]
EDIT = {"op": "project_out", "tensor": NAME, "probe": NAME, "count": 1, "strength": 0.1}


class Instrumented(ToyStudent):
    def __init__(self):
        super().__init__()
        self.invalidations = 0

    def logits(self, tokens):
        return self.weight[:, 0] * np.array([1, 2])

    def invalidate_cache(self):
        self.invalidations += 1


def test_inspect_without_disclosing_labels():
    student = Instrumented()
    result = inspect_student(student, ALLOWED, DEV)
    assert "hidden" not in json.dumps(result, allow_nan=False)
    assert result["logits"][0]["token_id"] == 1
    layer = result["tensors"][NAME]
    assert layer["activation_delta"] > 0
    assert layer["logit_delta"] > 0
    assert layer["probe"] == NAME
    assert student.invalidations == 2
    assert (student.weight == 1).all()
    assert inspect_student(ToyStudent(), ALLOWED, DEV)["logits"] is None


def test_checkpoint_controls_and_rollback():
    student = Instrumented()
    assert compile_trial(student, {}, DEV, []) == ({"original": {}}, [])
    patches, detail = compile_trial(student, ALLOWED, DEV, [EDIT])
    assert set(patches) == {"original", "targeted", "random-6741", "random-98821"}
    assert detail[0]["columns"] == [0]
    for name, patch in patches.items():
        if name == "original":
            continue
        with (
            pytest.raises(RuntimeError, match="aborted"),
            checked_patch(student, patch) as records,
        ):
            record = records[NAME]
            assert record["changed"] == 2
            assert record["percent_of_tensor"] == 50
            assert record["frobenius"] == pytest.approx(detail[0]["pre_rounding_norm"])
            assert record["original_digest"] != record["digest"]
            assert (student.weight[:, 1] == 1).all()
            raise RuntimeError("aborted")
        assert (student.weight == 1).all()
    assert student.invalidations == 6


def test_refuse_nonpermitted_edits_before_probing():
    with pytest.raises(ValueError):
        compile_trial(ToyStudent(), {}, DEV, [EDIT])
    with pytest.raises(ValueError):
        inspect_student(ToyStudent(), {"_private.weight": None}, DEV)
    with pytest.raises(ValueError):
        compile_trial(ToyStudent(), ALLOWED, DEV[:1], [EDIT])


def test_corruption_is_detected_on_restore():
    class Damaged(ToyStudent):
        def restore_tensor(self, name, snapshot):
            pass

        def store_tensor(self, name, value):
            record = super().store_tensor(name, value)
            self.weight = value
            return record

    student = Damaged()
    with (
        pytest.raises(RuntimeError, match="rollback"),
        checked_patch(student, {NAME: student.weight * 1.01}),
    ):
        pass


def test_silent_adapter_corruption_is_rejected():
    class Wrong(ToyStudent):
        def store_tensor(self, name, value):
            record = super().store_tensor(name, value)
            self.weight[0, 0] += 0.01
            return record

    student = Wrong()
    with (
        pytest.raises(RuntimeError, match="digest"),
        checked_patch(student, {NAME: student.weight * 1.01}),
    ):
        pytest.fail("damaged patch must not execute")
    assert (student.weight == 1).all()


def test_invalid_column_blocked_before_activation():
    class Strict(ToyStudent):
        def activation(self, *args):
            pytest.fail("probe exceeded permission")

    with pytest.raises(ValueError, match="dimensions"):
        inspect_student(Strict(), {NAME: [2]}, DEV)


def test_adapter_cannot_change_unrequested_entries():
    class Overreach(ToyStudent):
        def store_tensor(self, name, value):
            changed = value.copy()
            changed[1, 1] += 0.01
            return super().store_tensor(name, changed)

    student = Overreach()
    patches, _ = compile_trial(student, ALLOWED, DEV, [EDIT])
    with (
        pytest.raises(RuntimeError, match="outside"),
        checked_patch(student, patches["targeted"]),
    ):
        pytest.fail("must stop before evaluation")
    assert (student.weight == 1).all()
