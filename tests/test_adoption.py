"""Check the first run, missing prerequisites and invalid user inputs."""

import json
import subprocess
import sys

import pytest

from tensor_harness_lab import repair
from tensor_harness_lab.demo import ToyStudent


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-m", "tensor_harness_lab.cli", *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=12,
    )


def test_incorrect_boundary_never_generates(tmp_path):
    student = ToyStudent()
    repair.lock(student, tmp_path, {})
    student.generate = lambda *_: pytest.fail("Unnecessary inference")
    for case, step in [
        ("unknown", 0),
        (repair.tasks("dev")[0].id, -1),
        (repair.tasks("dev")[0].id, 8),
    ]:
        with pytest.raises(ValueError, match="boundary"):
            repair.diagnose(student, tmp_path, case, step)
    assert not (tmp_path / "dev-B.json").exists()


@pytest.mark.parametrize(
    "stage,options,hint",
    [
        ("diagnose", ["--case", "absent", "--step", "0"], "boundary"),
        ("evaluate", [], "nominate"),
        ("screen", [], "nominate"),
        ("freeze", [], "evaluate"),
    ],
)
def test_preflight_before_loading_model(tmp_path, stage, options, hint):
    d = tmp_path / "study with spaces"
    repair.lock(ToyStudent(), d, {})
    result = invoke("repair", stage, str(tmp_path), str(d), *options)
    assert result.returncode == 2 and not result.stdout
    assert hint in result.stderr and "config.json" not in result.stderr
    assert not (d / "dev-B.json").exists()


def test_doctor(tmp_path):
    result = invoke("doctor", "--json")
    assert result.returncode == 0 and not result.stderr
    data = json.loads(result.stdout)
    assert data["ok"] and data["core"] == "passed"
    missing = invoke("doctor", "--model", str(tmp_path / "missing"), "--json")
    assert missing.returncode == 2 and not missing.stderr
    assert not json.loads(missing.stdout)["ok"]
    assert not (tmp_path / "missing").exists()


def test_report_missing_extra_without_loading(tmp_path, monkeypatch):
    from tensor_harness_lab import doctor

    monkeypatch.setattr(doctor, "_mlx_status", lambda: "Install MLX")
    monkeypatch.setattr(
        doctor, "MLXStudent", lambda *_a, **_kw: pytest.fail("loaded model")
    )
    data = doctor.check("test", tmp_path)
    assert data["core"] == "passed" and not data["ok"]
    assert "Install MLX" in doctor.render(data)


def test_repair_rejects_missing_or_bad_proposal_before_model(tmp_path):
    d = tmp_path / "study"
    repair.lock(ToyStudent(), d, {})
    report = tmp_path / "bad.json"
    report.write_text("[]")
    result = invoke(
        "repair",
        "nominate",
        str(tmp_path),
        str(d),
        "--case",
        repair.tasks("dev")[0].id,
        "--step",
        "0",
        "--report",
        str(report),
    )
    assert result.returncode == 2 and "JSON object" in result.stderr
    assert not (d / "ledger.json").exists()


def test_legacy_protocol_does_not_mix_feedback(tmp_path):
    from tensor_harness_lab.astra import _save

    student = ToyStudent()
    original = repair.lock(student, tmp_path, {})
    _save(tmp_path / "protocol.json", dict(original, version=1))
    with pytest.raises(ValueError, match="protocol"):
        repair.observe(student, tmp_path)
