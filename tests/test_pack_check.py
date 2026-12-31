"""Read-only improvement checks against complete, paired private packs."""

import json
import subprocess
import sys
from contextlib import nullcontext

import pytest

from tensor_harness_lab import pack
from tensor_harness_lab.backend import Generation
from tensor_harness_lab.demo import ToyStudent


def trial(tmp_path, monkeypatch, *, missing=(), change="gain", fixture=False):
    path = tmp_path / "task file.json"
    pack.init_pack(path)
    data = json.loads(path.read_text())
    data.update(scoring="exact", candidate={"plan": True})
    data["splits"] = {
        name: [
            {
                "id": f"private-{name}-{word}",
                "category": f"private-{name}",
                "question": f"Private question {name} {word}?",
                "answer": "green",
                "facts": {},
            }
            for word in ("north", "east", "south")
        ]
        for name in ("dev", "validation", "test", "regression")
        if name not in missing
    }
    if change == "guesses":
        for task in data["splits"]["validation"]:
            task.update(facts={"key": "green"}, tools=["lookup"], required=["key"])
    path.write_text(json.dumps(data))

    class Student(ToyStudent):
        def generate(self, tokens, cap):
            prompt = self.decode(tokens)
            candidate = "Plan the next subgoal" in prompt
            if (
                change == "shifted"
                and '"history":[]' in prompt
                and ("east" if candidate else "south") in prompt
            ):
                return Generation("invalid", 7, 0.1)
            success = "north" in prompt or (candidate and change != "tie")
            if candidate and change == "loss" and "regression north" in prompt:
                success = False
            if candidate and change == "test tie" and "test " in prompt:
                success = "north" in prompt
            raw = json.dumps(
                {
                    "summary": "private",
                    "action": "finish",
                    "answer": "green" if success else "amber",
                }
            )
            return Generation(raw, len(raw), 0.1)

    generate = pack.run_task

    def measured(student, task, policy, **kwargs):
        row = generate(student, task, policy, **kwargs)
        # Control elapsed time so scheduler jitter cannot change a test decision.
        row["seconds"] = 1.0
        if change == "timeout" and task.locality and "south" in task.question:
            row.update(
                status="timeout" if policy.plan else "step_limit",
                completed=False,
                exact=False,
                grounded=False,
                first_pass=False,
                answer=None,
            )
        if policy.plan and task.locality:
            if change == "boundary":
                row["seconds"] = 1.25
            if change == "latency":
                row["seconds"] = 1.26
            if change == "tokens":
                row["total_tokens"] += 300
                row["input_tokens"] += 300
            if change == "error":
                row["steps"][0]["error"] = True
                row["invalid_calls"] = row["raw_invalid"] = row["retries"] = 1
            if change == "empty" and "east" in task.question:
                row.update(
                    steps=[],
                    attempted_actions=0,
                    completed=False,
                    exact=False,
                    grounded=False,
                    first_pass=False,
                )
            if change == "completion" and "north" in task.question:
                row["completed"] = False
        return row

    monkeypatch.setattr(pack, "run_task", measured)
    directory = tmp_path / "saved trials"
    student = Student()
    if fixture:
        simulated = pack._fixture()
        simulated.generate = student.generate
        student = simulated
    report = pack.run_pack(path, directory, student=student)
    assert pack.pack_report(directory) == report
    return directory


def command(directory, *flags):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "tensor_harness_lab.cli",
            "pack",
            "check",
            directory,
            *flags,
        ],
        check=False,
        text=True,
        capture_output=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    ("change", "missing", "expected", "reason"),
    [
        ("gain", (), "pass", None),
        ("tie", (), "hold", "validation"),
        ("guesses", (), "hold", "validation"),
        ("boundary", (), "pass", None),
        ("test tie", (), "hold", "test"),
        ("gain", ("test",), "hold", "test"),
        ("gain", ("validation", "test"), "hold", "validation"),
        ("loss", (), "fail", "verified loss"),
        ("latency", (), "fail", "seconds limit"),
        ("tokens", (), "fail", "total_tokens limit"),
        ("error", (), "fail", "more raw invalid actions"),
        ("shifted", (), "fail", "invalid attempts increased on 1 case"),
        ("timeout", (), "fail", "new timeout on 1 case"),
        ("completion", (), "fail", "completed loss"),
        ("empty", (), "fail", "missing attempts"),
    ],
)
def test_check_saved_evidence(tmp_path, monkeypatch, change, missing, expected, reason):
    directory = trial(tmp_path, monkeypatch, missing=missing, change=change)
    before = {f.name: f.read_bytes() for f in directory.iterdir()}
    monkeypatch.setattr(
        pack, "run_task", lambda *_a, **_kw: pytest.fail("regenerated a case")
    )
    result = pack.pack_check(directory)
    assert result["status"] == expected
    if reason:
        assert reason in json.dumps(
            result["failures"]
            if expected == "fail"
            else result["missing"] + result["no_gain"]
        )
    if change == "shifted":
        for name, split in result["splits"].items():
            assert split["verified"] == {"gained": 2, "lost": 0, "retained": 1}
            assert "retries increased on 1 case" in result["failures"][name]
            for field in ("raw_invalid", "retries", "invalid_rate"):
                assert split["baseline"][field] == split["candidate"][field]
    if change == "guesses":
        pair = result["splits"]["validation"]
        assert pair["exact"]["gained"] == 2 and pair["verified"]["gained"] == 0
    if change == "loss":
        assert result["splits"]["regression"]["verified"] == {
            "gained": 2,
            "lost": 1,
            "retained": 0,
        }
    completed = command(directory)
    assert completed.returncode == (0 if expected == "pass" else 1)
    assert json.loads(completed.stdout) == result
    assert "private" not in completed.stdout.lower() and not completed.stderr
    assert before == {f.name: f.read_bytes() for f in directory.iterdir()}


def test_check_text_and_incomplete_pack(tmp_path, monkeypatch):
    directory = trial(tmp_path, monkeypatch)
    result = command(directory, "--format", "text")
    assert result.returncode == 0 and "PASS" in result.stdout
    assert "private" not in result.stdout.lower() and "\x1b" not in result.stdout
    complete = directory / "complete.json"
    complete.unlink()
    incomplete = command(directory)
    assert (
        incomplete.returncode == 2
        and not incomplete.stdout
        and "Incomplete pack" in incomplete.stderr
    )
    complete.write_text("{}")
    with pytest.raises(ValueError):
        pack.pack_check(directory)


@pytest.mark.parametrize(
    ("change", "status"),
    [("gain", "hold"), ("latency", "hold"), ("loss", "fail"), ("tokens", "fail")],
)
def test_fixture_is_ineligible_and_clock_is_descriptive(
    tmp_path, monkeypatch, change, status
):
    directory = trial(tmp_path, monkeypatch, change=change, fixture=True)
    saved = pack.pack_report(directory)
    result = pack.pack_check(directory)
    assert result["status"] == status and result["fixture"]
    assert not result["missing"] and not result["no_gain"]
    assert result["splits"] == saved["splits"] and "fixture" not in saved
    if change == "latency":
        assert result["splits"]["regression"]["candidate"]["seconds"] > 3.75
        assert not result["failures"]


@pytest.mark.parametrize(
    ("change", "status"), [("gain", 0), ("latency", 1), ("tie", 1)]
)
def test_check_entrypoint_keeps_adapter_limits(
    tmp_path, monkeypatch, capsys, change, status
):
    from tensor_harness_lab import cli

    directory = trial(tmp_path, monkeypatch, change=change)
    args = ["thlab", "pack", "check", str(directory)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) if status else nullcontext() as error:
        cli.main()
    assert not status or error.value.code == status
    result = json.loads(capsys.readouterr().out)
    assert result == pack.pack_check(directory) and not result["fixture"]
    args.extend(["--format", "text"])
    with pytest.raises(SystemExit) if status else nullcontext() as error:
        cli.main()
    text = capsys.readouterr().out
    assert result["status"].upper() in text
    if change == "latency":
        assert "exceeds 1.25x" in text
    elif change == "tie":
        assert "No verified gain" in text
    else:
        assert "Both held-out splits improved" in text


def test_reliability_deltas_match_by_identity_and_do_not_cancel():
    from tensor_harness_lab.repair_stats import paired_regressions

    def row(key, invalid, retries, status="finished"):
        return {
            "id": key,
            "task_hash": key,
            "category": "read",
            "tool_dependent": True,
            "locality": False,
            "raw_invalid": invalid,
            "retries": retries,
            "status": status,
        }

    baseline = [row("one", 3, 3), row("two", 1, 0), row("three", 1, 1, "timeout")]
    candidate = [row("three", 0, 0, "timeout"), row("one", 0, 0), row("two", 2, 1)]
    assert paired_regressions(candidate, baseline) == {
        "invalid": 1,
        "retries": 1,
        "timeouts": 0,
    }
    assert paired_regressions(list(reversed(baseline)), baseline) == dict.fromkeys(
        ("invalid", "retries", "timeouts"), 0
    )
    candidate[2]["id"] = "three"
    with pytest.raises(ValueError, match="matching"):
        paired_regressions(candidate, baseline)
