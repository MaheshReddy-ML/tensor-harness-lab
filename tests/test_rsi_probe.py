"""The development probe can observe a policy, never promote it."""

import argparse
import json
import subprocess
import sys

import pytest

from tensor_harness_lab import Generation
from tensor_harness_lab.rsi import cli, probe
from tensor_harness_lab.rsi.policy import Context


class Student:
    context_limit = 4096

    def __init__(self):
        self.prompts = []
        self.calls = 0
        self.changed = False

    def fingerprint(self, *, refresh=False):
        return ("b" if refresh and self.changed else "a") * 64

    def encode(self, text):
        return list(text.encode())

    def decode(self, tokens):
        return bytes(tokens).decode()

    def prompt(self, system, user):
        self.prompts.append(user)
        # One token per character of the document region, plus a fixed prefix.
        return [0] * 144 + self.encode(user.split("\n", 1)[1].split("\nArchived")[0])

    def generate(self, tokens, cap):
        self.calls += 1
        return Generation('{"answer":"lime","citations":["a"]}', 13, 0.1, 1.25)


@pytest.fixture
def student(monkeypatch):
    instance = Student()
    monkeypatch.setattr(probe, "MLXStudent", lambda *a, **kw: instance)
    monkeypatch.setattr(
        probe, "inspect_mlx_snapshot", lambda _: {"context_limit": 4096}
    )
    return instance


def data(tmp_path, count=2):
    splits = {}
    for split in ("dev", "validation", "test", "regression"):
        splits[split] = [
            {
                "id": f"PrivateID-{split}-{i}",
                "question": f"Which hue marks the {split} crate {i}?",
                "source": "crates",
                "family": f"Crate {split}",
                "documents": {"a": f"Crate {split} {i} is lime."},
                "answer": "lime",
                "support": {"a": "lime"},
            }
            for i in range(count if split == "dev" else 1)
        ]
    path = tmp_path / "study.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "sources": {"crates": {"license": "local", "revision": "1"}},
                "splits": splits,
            }
        )
    )
    return path


def test_no_generation_or_holdout_prompts_by_default(student, tmp_path):
    path = data(tmp_path)
    contents = path.read_bytes()
    report = probe.probe(path, tmp_path)
    assert report["development"] == 2 and report["used"]["calls"] == 0
    assert set(report["candidates"]) == set(Context.candidates)
    assert report["controls"] is None and student.calls == 0
    assert all(row["changed"] == 0 for row in report["candidates"].values())
    assert all("dev crate" in text for text in student.prompts)
    for output in (cli.render(report), json.dumps(report)):
        assert not any(s in output for s in ("lime", "crate", "PrivateID", str(path)))
    assert "No candidate changed" in cli.render(report)
    assert path.read_bytes() == contents and list(tmp_path.iterdir()) == [path]


def test_pressure_and_support_are_measured_separately(student, tmp_path):
    path = data(tmp_path)
    doc = json.loads(path.read_bytes())
    first, second = doc["splits"]["dev"]
    first["documents"] = {"a": "lime. " + "x" * 78, "b": "b" * 48}
    second["documents"] = {"a": "x" * 78 + " lime.", "b": "b" * 49}
    second["support"]["b"] = "bbb"
    path.write_text(json.dumps(doc))
    report = probe.probe(path, tmp_path, check_controls=True)
    for name, row in report["candidates"].items():
        assert row["control"] == name.split("-")[0] + "-0"
        assert row["changed"] == 2
        assert row["support_gained"] == 1 and row["support_lost"] == 0
    assert report["used"]["calls"] == student.calls == 4
    for metrics in report["controls"].values():
        assert metrics["invalid"] == 2
        assert metrics["exact"] == 2 and metrics["verified"] == 0
        assert metrics["categories"]["multiple"]["n"] == 1
    assert "No verified" in cli.render(report)
    assert "multiple" in cli.render(report) and "single" in cli.render(report)


def test_equal_length_different_token_sequences_count(student, tmp_path):
    path = data(tmp_path, 1)
    doc = json.loads(path.read_bytes())
    doc["splits"]["dev"][0]["documents"] = {"a": "lime. " + "x" * 78, "b": "b" * 48}
    path.write_text(json.dumps(doc))
    original = student.prompt

    def padded(system, user):
        tokens = original(system, user)
        return tokens if len(tokens) > 256 else tokens + [0] * (256 - len(tokens))

    student.prompt = padded
    report = probe.probe(path, tmp_path)
    assert report["candidates"]["fifo-16"]["changed"] == 1


def test_worker_reports_only_fixed_control_scores(student, tmp_path, capsys):
    parser = argparse.ArgumentParser()
    cli.configure(parser)
    argv = [
        "probe",
        str(data(tmp_path)),
        "--model",
        str(tmp_path),
        "--check-controls",
        "--no-animation",
    ]
    cli.execute(parser, parser.parse_args(argv), argv, worker=True)
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert captured.err == ""
    assert set(report["controls"]) == set(Context.controls)
    assert student.calls == 4 and all("dev crate" in p for p in student.prompts)
    assert all(m["verified"] == 2 for m in report["controls"].values())
    assert "2/2" in cli.render(report)


def test_fingerprint_or_missing_telemetry_fails(student, tmp_path):
    path = data(tmp_path)
    student.changed = True
    with pytest.raises(ValueError, match="snapshot"):
        probe.probe(path, tmp_path)
    student.changed = False
    student.generate = lambda tokens, cap: Generation("", 0, 1)
    with pytest.raises(ValueError, match="telemetry"):
        probe.probe(path, tmp_path, check_controls=True)


def test_reject_before_model_load(tmp_path, monkeypatch):
    def unexpected(*args, **kw):
        pytest.fail("opened the snapshot before data and bounds checks")

    monkeypatch.setattr(probe, "inspect_mlx_snapshot", unexpected)
    path = data(tmp_path, 65)
    with pytest.raises(ValueError, match="64"):
        probe.probe(path, tmp_path)
    with pytest.raises(ValueError, match="seconds"):
        probe.probe(path, tmp_path, seconds=0)
    with pytest.raises(ValueError, match="overlap"):
        probe.probe(path, tmp_path, against=path)
    with pytest.raises(ValueError, match="boolean"):
        probe.probe(path, tmp_path, check_controls=1)
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "tensor_harness_lab.cli",
            "rsi",
            "probe",
            str(path),
            "--model",
            str(tmp_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert run.returncode == 2 and "64" in run.stderr and not run.stdout


def test_deadline_cannot_suggest_a_saved_run(tmp_path, monkeypatch, capsys):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("probe", 1)

    monkeypatch.setattr(cli.subprocess, "call", timeout)
    parser = argparse.ArgumentParser()
    cli.configure(parser)
    args = ["probe", str(data(tmp_path)), "--model", str(tmp_path), "--no-animation"]
    with pytest.raises(SystemExit) as error:
        cli.execute(parser, parser.parse_args(args), args)
    assert error.value.code == 124
    err = capsys.readouterr().err
    assert "deadline" in err and "report" not in err


def test_compaction_can_lose_a_required_excerpt(student, tmp_path):
    path = data(tmp_path, 1)
    doc = json.loads(path.read_bytes())
    # The oldest passage normally leaves, retaining both later documents. A
    # shorter first passage can instead leave the second to be truncated.
    row = doc["splits"]["dev"][0]
    row["documents"] = {"f": "hue " + "q" * 76, "a": "x" * 55 + " lime.", "b": "b" * 39}
    path.write_text(json.dumps(doc))
    report = probe.probe(path, tmp_path)
    assert report["candidates"]["lexical-16"]["support_lost"] == 1
    assert report["candidates"]["lexical-16"]["changed_by_support"] == {
        "single": 1,
        "multiple": 0,
    }


def test_recorded_development_probe_is_reproducible_without_model():
    import hashlib
    from pathlib import Path
    from runpy import run_path

    root = Path(__file__).resolve().parents[1] / "research"
    fixture = run_path(str(root / "probe_inputs.py"))["fixture"]()
    result = json.loads((root / "probe-results.json").read_bytes())
    assert (
        hashlib.sha256((json.dumps(fixture, indent=2) + "\n").encode()).hexdigest()
        == result["sha256"]
    )
    assert (
        result["fingerprint"]
        == json.loads((root / "rsi-lock.json").read_bytes())["model"]["fingerprint"]
    )
    assert len(fixture["splits"]["dev"]) == result["development"] == 24
    assert (
        result["used"]["calls"]
        == sum(m["calls"] for m in result["controls"].values())
        == 48
    )
    assert (
        result["used"]["tokens"]
        == sum(m["input"] + m["output"] for m in result["controls"].values())
        == 7682
    )
    assert set(result["candidates"]) == set(Context.candidates)
    for policy, table in result["candidates"].items():
        different = 0 if policy.endswith("-48") else 12
        assert table["changed_by_support"] == {"single": 0, "multiple": different}
        assert table["changed"] == different and table["support_lost"] == 0
        assert table["support_gained"] == (
            0 if not different else 8 if policy.startswith("fifo") else 4
        )
    for policy, stats in result["controls"].items():
        assert stats["categories"]["single"] == {
            "n": 12,
            "exact": 12,
            "verified": 11,
            "invalid": 1,
            "missing_evidence": 0,
        }
        multiple = stats["categories"]["multiple"]
        assert (multiple["n"], multiple["exact"], multiple["verified"]) == (12, 8, 0)
        assert multiple["invalid"] == (policy == "lexical-0")
