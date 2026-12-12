import json

import pytest

from tensor_harness_lab.checkpoint import Checkpoints
from tensor_harness_lab.demo import DemoTeacher, ToyStudent, cases
from tensor_harness_lab.harness import Harness
from tensor_harness_lab.optimize import optimize
from tensor_harness_lab.storage import strict_json


@pytest.mark.parametrize("value", ["1e309", "-1e309", '{"value":1e309}'])
def test_strict_json_rejects_overflowing_exponents(value):
    with pytest.raises(ValueError, match="Non-finite JSON numbers"):
        strict_json(value)


def test_checkpoint_save_propagates_directory_sync_error(tmp_path, monkeypatch):
    repo = Checkpoints(tmp_path / "checkpoints")
    student = ToyStudent()
    original = repo.save(student, Harness(), {})
    repo.activate(original)
    proposed = Harness(retention="lexical")

    def sync_failure(_):
        raise OSError("directory sync failed")

    monkeypatch.setattr("tensor_harness_lab.checkpoint.sync_directory", sync_failure)
    # A retry can find the already-renamed directory. It still must report a failed sync.
    for _ in range(2):
        with pytest.raises(OSError, match="directory sync failed"):
            repo.save(student, proposed, {}, parent=original)
    assert repo.active() == original


def test_completed_run_rejects_corrupted_report(tmp_path):
    out = tmp_path / "run"
    args = (
        ToyStudent(),
        DemoTeacher("harness-only"),
        Harness(budget=560),
        cases("dev", 3, "lookup"),
        cases("validation", 32, "lookup"),
        cases("regression", 4, "regression"),
        out,
    )
    kwargs = {"mode": "harness-only", "teacher_key": "local-demo"}
    report = optimize(*args, **kwargs)
    assert report["decisions"]["harness"]["accepted"]

    repo = Checkpoints(out / "checkpoints")
    repo.rollback(report["original"])
    assert optimize(*args, **kwargs, resume=True) == report
    assert repo.active() == report["original"]

    state_path = out / "run.json"
    completed_state = json.loads(state_path.read_text())
    missing_hash = dict(completed_state)
    missing_hash.pop("report_sha256")
    state_path.write_text(json.dumps(missing_hash))
    with pytest.raises(ValueError, match="Completed run report failed integrity check"):
        optimize(*args, **kwargs, resume=True)
    state_path.write_text(json.dumps({**missing_hash, "schema": 1}))
    assert optimize(*args, **kwargs, resume=True) == report
    state_path.write_text(json.dumps(completed_state))

    path = out / "report.json"
    modified = json.loads(path.read_text())
    modified["decisions"]["harness"]["accepted"] = False
    path.write_text(json.dumps(modified))

    with pytest.raises(ValueError, match="Completed run report failed integrity check"):
        optimize(*args, **kwargs, resume=True)
    assert repo.active() == report["original"]
