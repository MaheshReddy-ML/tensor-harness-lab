import pytest

from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.repair import localize, lock, observe


def test_lock_before_discovery(tmp_path):
    model = ToyStudent()
    with pytest.raises(FileNotFoundError):
        observe(model, tmp_path)
    protocol = lock(model, tmp_path, {})
    assert set(protocol["datasets"]) == {"dev", "validation", "test", "regression"}
    assert lock(model, tmp_path, {}) == protocol
    with pytest.raises(ValueError):
        lock(model, tmp_path, {"layer.weight": [0]})
    rows = observe(model, tmp_path)
    assert len(rows) == 27
    assert len(localize(rows[0])["events"]) >= 1
    assert observe(model, tmp_path) == rows


def test_counterfactual_direction_is_bounded():
    from tensor_harness_lab.backend import array_digest
    from tensor_harness_lab.counterfactual import compile_patches, projection
    from tensor_harness_lab.probes import checked_patch

    student = ToyStudent()
    original = array_digest(student.weight)
    allowed = {"layer.weight": [0]}
    op = projection(
        student, allowed, "layer.weight", ([3, 2], [1, 0]), ([1, 2], [1, 1]), 0.05
    )
    assert op["columns"] == [0]
    patches, detail = compile_patches(student, allowed, op)
    assert len(patches) == 4 and detail[0]["pre_rounding_norm"] > 0
    with checked_patch(student, patches["targeted"]):
        assert array_digest(student.weight) != original
    assert array_digest(student.weight) == original


def test_reject_invented_tensor_and_scale():
    from tensor_harness_lab.counterfactual import projection

    for name, scale in [("secret", 0.05), ("layer.weight", 1.0)]:
        with pytest.raises(ValueError):
            projection(
                ToyStudent(),
                {"layer.weight": None},
                name,
                ([3, 2], [1, 0]),
                ([1, 2], [1, 1]),
                scale,
            )


def test_untrusted_programs(tmp_path):
    from tensor_harness_lab.repair import diagnose, nominate
    from tensor_harness_lab.teacher import FileTeacher

    student = ToyStudent()
    lock(student, tmp_path, {})
    rows = observe(student, tmp_path)
    case = rows[0]["id"]
    d = diagnose(student, tmp_path, case, 0)
    assert d["stable"] and d["replays"]["schema"]["row"]["assisted"]
    path = tmp_path / "bad.json"
    path.write_text('{"python":"unsafe"}')
    with pytest.raises(ValueError):
        nominate(student, tmp_path, case, 0, FileTeacher(path))


def _study(path, weight=False, policy=True):
    import json

    from tensor_harness_lab.repair import nominate
    from tensor_harness_lab.teacher import FileTeacher

    student = ToyStudent()
    lock(student, path, {"layer.weight": None} if weight else {})
    case = observe(student, path)[1]["id"]
    proposal = {
        "case": case,
        "step": 0,
        "cause": "tool",
        "hypotheses": ["Invalid fields", "Prompt drift"],
        "confidence": 0.3,
        "experiment": "Replay",
        "policy": {"schema": True} if policy else {},
        "tensor": "layer.weight" if weight else None,
        "dose": 0.025 if weight else None,
        "benefit": "Validity",
        "cost": "Tokens",
        "risk": "Regression",
    }
    file = path / "proposal.json"
    file.write_text(json.dumps(proposal))
    nominate(student, path, case, 0, FileTeacher(file))
    return student


def test_screen_and_freeze(tmp_path):
    from tensor_harness_lab import repair as r

    student = _study(tmp_path)
    with pytest.raises(FileNotFoundError):
        r.freeze(student, tmp_path)
    assert set(r.screen(student, tmp_path)["metrics"]) == {"A", "B", "C"}
    with pytest.raises(ValueError):
        r.diagnose(student, tmp_path, "repair-dev-wages-0", 0)
    assert r.evaluate(student, tmp_path)["selected"] == "B"
    assert not list(tmp_path.glob("test-*"))
    result = r.freeze(student, tmp_path)
    assert result["deployed"] == "B" and result["metrics"]["B"]["n"] == 27
    student.generate = lambda *_: pytest.fail("Reused final test")
    assert result == r.freeze(student, tmp_path)
    (tmp_path / "test-B.json").write_text("{}")
    with pytest.raises(ValueError):
        r.freeze(student, tmp_path)


def test_weight_screen_rolls_back(tmp_path):
    from tensor_harness_lab import repair as r

    student = _study(tmp_path, True)
    screen = r.screen(student, tmp_path)
    assert set(screen["metrics"]) == {
        "A",
        "B",
        "C",
        "D",
        "E6741",
        "E98821",
        "F",
        "G6741",
        "G98821",
    }
    assert screen["failures"]["F"] and screen["failures"]["D"]
    assert (student.weight == 1).all()


@pytest.mark.parametrize("regress", [False, True])
def test_only_an_independent_gain_can_ship(tmp_path, monkeypatch, regress):
    from tensor_harness_lab import repair as r
    from tensor_harness_lab.backend import Generation
    from tensor_harness_lab.teacher import FileTeacher

    student = _study(tmp_path)
    # Controlled student can follow the new schema. The baseline emits malformed JSON.
    old_generate = student.generate

    def generate(tokens, cap):
        if "Return only one JSON object" in student.decode(tokens):
            return Generation(
                '{"summary":"ready","action":"finish","answer":"yes"}', 8, 0.0
            )
        return old_generate(tokens, cap)

    student.generate = generate
    # Recompute baseline with same invalid action behavior even after switching fixtures.
    monkeypatch.setattr(
        FileTeacher, "propose", lambda *_: pytest.fail("teacher during evaluation")
    )
    assert r.evaluate(student, tmp_path)["selected"] == "C"
    if regress:
        student.generate = old_generate
    final = r.freeze(student, tmp_path)
    assert final["deployed"] == ("B" if regress else "C")
    fresh = r.independent(
        student, tmp_path, r.Task("fresh", "other", "Are you ready?", "yes", {})
    )
    assert fresh["exact"] is not regress


def test_cli_status_and_corruption(tmp_path, capsys, monkeypatch):
    import json
    import sys

    from tensor_harness_lab import repair as r
    from tensor_harness_lab.cli import main

    student = _study(tmp_path, policy=False)
    assert r.evaluate(student, tmp_path)["selected"] == "B"
    monkeypatch.setattr(
        sys, "argv", ["thlab", "repair", "status", str(tmp_path), "--json"]
    )
    main()
    output = capsys.readouterr()
    assert json.loads(output.out)["next"] == "freeze" and not output.err
    assert "question" not in output.out and "hypotheses" not in output.out
    monkeypatch.setattr(sys, "argv", sys.argv[:-1])
    main()
    assert "Next  thlab repair freeze" in capsys.readouterr().out
    (tmp_path / "validation-B.json").write_text("{}")
    with pytest.raises(ValueError):
        r.freeze(student, tmp_path)
    assert not (tmp_path / "seal.json").exists()


def test_mid_arm_failure_restores_weight_and_resumes(tmp_path):
    from tensor_harness_lab import repair as r

    student = _study(tmp_path, True, False)
    generate = student.generate

    def fail(tokens, cap):
        if (student.weight != 1).any():
            raise RuntimeError("adapter stopped")
        return generate(tokens, cap)

    student.generate = fail
    with pytest.raises(RuntimeError, match="adapter stopped"):
        r.screen(student, tmp_path)
    assert (student.weight == 1).all()
    student.generate = generate
    assert r.screen(student, tmp_path)["failures"]["D"]
    assert (student.weight == 1).all()


def test_budget_and_transfer(tmp_path):
    from tensor_harness_lab import repair as r
    from tensor_harness_lab.teacher import FileTeacher

    primary = tmp_path / "primary"
    student = _study(primary)
    case = r.tasks("dev")[1].id
    for message in ("Duplicate", "budget"):
        with pytest.raises(ValueError, match=message):
            r.nominate(
                student, primary, case, 0, FileTeacher(primary / "proposal.json")
            )
    other = tmp_path / "other"
    student = _study(other)
    r.screen(student, other)
    with pytest.raises(ValueError):
        r.transfer(student, tmp_path / "secondary", other)
    student.fingerprint = lambda: "different"
    report = r.transfer(student, tmp_path / "secondary", other)
    assert report["native"] == {a: {} for a in "ABC"}


def test_comparison_protects_frozen_rows(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from tensor_harness_lab import cli, repair

    student = _study(tmp_path)
    repair.evaluate(student, tmp_path)
    repair.freeze(student, tmp_path)
    argv = [
        "thlab",
        "repair",
        "status",
        str(tmp_path),
        "--compare",
        "C",
        "--split",
        "test",
        "--json",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    raw = capsys.readouterr().out
    assert "repair-test-" not in raw and "cases" not in json.loads(raw)
    assert json.loads(raw)["candidate"]["n"] == 27
    argv.append("--show-dev")
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2 and not capsys.readouterr().out
    argv[-3] = "dev"
    cli.main()
    assert "cases" in json.loads(capsys.readouterr().out)
    argv.pop()
    argv[-2] = "test"
    (tmp_path / "test-B.json").write_text("{}")
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2 and not capsys.readouterr().out


@pytest.mark.parametrize("tie", ["validation", "test"])
def test_tied_repair_keeps_adaptive_baseline(tmp_path, monkeypatch, tie):
    from tensor_harness_lab import repair as r
    from tensor_harness_lab.backend import Generation

    student = _study(tmp_path)
    original = student.generate
    same = False

    def generate(tokens, cap):
        if same or "Return only one JSON object" in student.decode(tokens):
            return Generation(
                '{"summary":"ready","action":"finish","answer":"yes"}', 8, 0.0
            )
        return original(tokens, cap)

    student.generate = generate
    arm = r._arm

    def paired(student, directory, protocol, split, *args, **kwargs):
        nonlocal same
        same = split == tie
        return arm(student, directory, protocol, split, *args, **kwargs)

    monkeypatch.setattr(r, "_arm", paired)
    assert r.evaluate(student, tmp_path)["selected"] == (
        "B" if tie == "validation" else "C"
    )
    assert r.freeze(student, tmp_path)["deployed"] == "B"
    assert (
        "no verified gain over control"
        in r._load(tmp_path / f"{'final' if tie == 'test' else tie}.json")["failures"][
            "C"
        ]
    )


@pytest.mark.parametrize("legacy", [1, 2])
def test_old_repair_locks_are_read_only_after_completion(tmp_path, legacy):
    from tensor_harness_lab import repair as r

    student = ToyStudent()
    protocol = r.lock(student, tmp_path, {})
    assert protocol["version"] == 3
    protocol["version"] = legacy
    del protocol["design"]["gain"]
    r._save(tmp_path / "protocol.json", protocol)
    with pytest.raises(ValueError, match="protocol"):
        r.observe(student, tmp_path)
    r._save(tmp_path / "final.json", {})
    assert r._check(student, tmp_path) == protocol
