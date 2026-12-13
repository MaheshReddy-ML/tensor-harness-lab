"""Local paired studies use the same execution boundary as research runs."""

import json
import subprocess
import sys

import pytest

from tensor_harness_lab import pack, react
from tensor_harness_lab.backend import Generation
from tensor_harness_lab.demo import ToyStudent


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "tensor_harness_lab.cli", "pack", *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.fixture
def starter(tmp_path):
    path = tmp_path / "starter.json"
    pack.init_pack(path)
    return path


@pytest.mark.parametrize(
    "change",
    [
        {"version": True},
        {"version": 2},
        {"scoring": "eval"},
        {"tools": []},
        {"tools": ["shell"]},
        {"context": 128},
        {"steps": True},
        {"steps": 1},
        {"candidate": {"max_steps": 5}},
        {"candidate": {"strict": False}},
        {"secret": "value"},
    ],
)
def test_invalid_contract(starter, change):
    raw = json.loads(starter.read_text())
    starter.write_text(json.dumps(raw | change))
    with pytest.raises(ValueError):
        pack.load_pack(starter)


@pytest.mark.parametrize(
    "field", ["id", "category", "question", "required", "tools", "answer"]
)
def test_invalid_cases(starter, field):
    raw = json.loads(starter.read_text())
    old = raw["splits"]["dev"][0]
    new = raw["splits"]["regression"][0]
    new[field] = {
        "id": old["id"],
        "category": old["category"].upper(),
        "question": "  " + old["question"].upper() + "!!",
        "required": ["absent"],
        "tools": ["shell"],
        "answer": False,
    }[field]
    starter.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        pack.load_pack(starter)


def test_template_overlap(starter):
    raw = json.loads(starter.read_text())
    raw["splits"]["dev"][0]["question"] = "Read log 112"
    raw["splits"]["regression"][0]["question"] = "Read log 993"
    starter.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="overlap"):
        pack.load_pack(starter)


def test_denial_before_dispatch(monkeypatch):
    def reject(*_):
        pytest.fail("unauthorized call reached the executor")

    monkeypatch.setattr(react, "_act", reject)
    student = ToyStudent()
    student.generate = lambda *_: Generation(
        '{"action":"calculate","summary":"try","a":1,"b":2,"op":"+"}', 60, 0
    )
    task = react.Task("x", "test", "add", "3", {})
    row = react.run_task(
        student, task, react.Policy(max_steps=1), trace=True, permissions=frozenset()
    )
    assert row["raw_invalid"] == row["rejected_calls"] == 1
    assert row["steps"][0]["failure_detail"] == "permission"
    assert not row["steps"][0]["executed"]
    assert not react.run_task(student, task, react.Policy(), context_limit=256)["steps"]


def test_interruption_integrity_and_resume(starter, tmp_path):
    root = tmp_path / "private trial"

    class Interrupt(ToyStudent):
        calls = 0

        def generate(self, *args):
            self.calls += 1
            if self.calls == 2:
                raise KeyboardInterrupt
            return Generation(
                '{"action":"finish","summary":"done","answer":"none"}', 54, 0
            )

    student = Interrupt()
    with pytest.raises(KeyboardInterrupt):
        pack.run_pack(starter, root, student=student)
    with pytest.raises(ValueError):
        pack.run_pack(starter, root, student=ToyStudent(), resume=True)
    report = pack.run_pack(starter, root, student=student, resume=True)
    assert student.calls == 1 + 2 * sum(
        len(v) for v in json.loads(starter.read_text())["splits"].values()
    )
    assert pack.run_pack(starter, root, student=student, resume=True) == report
    raw = json.loads(starter.read_text())
    raw["splits"]["dev"][0]["answer"] = "changed"
    starter.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        pack.run_pack(starter, root, student=student, resume=True)
    next(root.glob("episode-*.json")).write_text("{}")
    with pytest.raises(ValueError):
        pack.pack_report(root)


def test_cli_roundtrip_and_privacy(starter, tmp_path):
    root = tmp_path / "run"
    raw = json.loads(starter.read_text())
    raw["splits"]["dev"][0]["id"] = "dev-private"
    raw["splits"]["regression"][0]["id"] = "protected-private"
    starter.write_text(json.dumps(raw))
    assert cli("init", starter).returncode == 2
    assert cli("validate", starter).returncode == 0
    timed = cli("run", starter, "--out", root, "--timeout", "0.001")
    assert timed.returncode == 124 and not timed.stdout
    run = cli("run", starter, "--out", root)
    assert run.returncode == 0, run.stderr
    assert "private" not in run.stdout
    assert json.loads(cli("report", root).stdout) == json.loads(run.stdout)
    report = cli("report", root, "--show-dev", "--format", "markdown")
    assert report.returncode == 0 and "protected-private" not in report.stdout
    assert cli("run", starter, "--out", root).returncode == 2
    assert cli("run", starter, "--out", root, "--resume").stdout == run.stdout


def test_synthetic_fixture_scores_and_tamper(starter, tmp_path):
    from tensor_harness_lab.astra import _load, _save

    root = tmp_path / "local"
    report = pack.run_pack(starter, root)
    for split in ("dev", "regression"):
        assert report["splits"][split]["verified"] == {
            "retained": 1,
            "lost": 0,
            "gained": 0,
        }
    first = root / "episode-0000.json"
    envelope = _load(first)
    envelope["row"]["exact"] = False
    _save(first, envelope)
    with pytest.raises(ValueError):
        pack.pack_report(root)


def test_missing_snapshot_no_output(starter, tmp_path):
    with pytest.raises((OSError, ValueError)):
        pack.run_pack(starter, tmp_path / "run", model=tmp_path / "missing")
    assert not (tmp_path / "run").exists()


def test_invalid_budget_before_inference(starter, tmp_path):
    raw = json.loads(starter.read_text())
    raw["splits"]["regression"][0]["question"] = "a" * 5000
    starter.write_text(json.dumps(raw))
    student = ToyStudent()
    student.generate = lambda *_: pytest.fail("No episodes should have started")
    with pytest.raises(ValueError, match="context"):
        pack.run_pack(starter, tmp_path / "trial", student=student)


def test_reject_invalid_text(starter):
    raw = json.loads(starter.read_text())
    raw["splits"]["dev"][0]["question"] = "\ud800"
    starter.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        pack.load_pack(starter)


def test_missing_earlier_episode_fails_closed(starter, tmp_path):
    root = tmp_path / "trial"
    pack.run_pack(starter, root)
    (root / "complete.json").unlink()
    (root / "episode-0000.json").unlink()
    with pytest.raises(ValueError, match="sequence"):
        pack.run_pack(starter, root, resume=True)


def test_scorer_and_tool_contract(starter, tmp_path):
    raw = json.loads(starter.read_text())
    raw["scoring"] = "exact"
    starter.write_text(json.dumps(raw))

    class Guess(ToyStudent):
        def generate(self, *args):
            return Generation(
                '{"action":"finish","summary":"done","answer":"317"}', 53, 0
            )

    result = pack.run_pack(starter, tmp_path / "trial", student=Guess())
    assert result["primary"] == "exact"
    assert result["splits"]["dev"]["baseline"]["exact"] == 1
    assert result["splits"]["dev"]["baseline"]["verified"] == 0


def test_full_permissions_preserve_real_prompts():
    class Capture(ToyStudent):
        def generate(self, tokens, cap):
            self.last = tokens
            return Generation('{"action":"finish","summary":"ok","answer":"1"}', 53, 0)

    student = Capture()
    task = react.Task("k", "math", "How many?", "1", {})
    policy = react.RepairPolicy(adaptive=True)
    react.run_task(student, task, policy)
    prompt = student.last
    react.run_task(
        student, task, policy, permissions=frozenset({"lookup", "calculate"})
    )
    assert student.last == prompt


def test_completed_mlx_resume_only_hashes_snapshot(starter, tmp_path, monkeypatch):
    from tensor_harness_lab import backend

    model = tmp_path / "snapshot"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen2"}')
    (model / "tokenizer.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"offline fixture")
    root = tmp_path / "check"
    calls = []

    class Local(ToyStudent):
        def __init__(self, path, **kwargs):
            super().__init__()
            calls.append(path)

        def fingerprint(self):
            return backend.snapshot_fingerprint(model, "qwen2")

    monkeypatch.setattr(backend, "MLXStudent", Local)
    monkeypatch.setattr(pack, "version", lambda name: "test")
    original = pack.run_pack(starter, root, model=model)
    assert pack.run_pack(starter, root, model=model, resume=True) == original
    (model / "tokenizer.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="checkpoint"):
        pack.run_pack(starter, root, model=model, resume=True)
    assert calls == [model]


@pytest.mark.parametrize(("label", "expected"), [(" 7\n", 1), ("  -7 ", 0), ("7.0", 0)])
def test_calculator_milestones_match_trimmed_final_grading(
    starter, tmp_path, label, expected
):
    raw = json.loads(starter.read_text())
    raw["splits"]["regression"][0]["answer"] = label
    starter.write_text(json.dumps(raw))
    root = tmp_path / "scoring"
    report = pack.run_pack(starter, root)
    for arm in ("baseline", "candidate"):
        score = report["splits"]["regression"][arm]
        assert score["verified"] == score["exact"] == expected
    assert pack.pack_report(root) == report
    assert pack.run_pack(starter, root, resume=True) == report


def test_old_pack_scores_remain_readable_but_cannot_be_mixed(
    starter, tmp_path, monkeypatch
):
    current = pack.version
    root = tmp_path / "old"
    monkeypatch.setattr(
        pack,
        "version",
        lambda name: "old" if name == "tensor-harness-lab" else current(name),
    )
    report = pack.run_pack(starter, root)
    monkeypatch.setattr(pack, "version", current)
    assert pack.pack_report(root) == report
    (root / "complete.json").unlink()
    (root / "episode-0003.json").unlink()
    with pytest.raises(ValueError, match="runtime"):
        pack.run_pack(starter, root, resume=True)
    assert not (root / "episode-0003.json").exists()
