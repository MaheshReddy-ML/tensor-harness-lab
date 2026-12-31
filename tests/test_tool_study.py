"""Design, checks and evidence boundaries of the frozen tool comparison."""

import json
from collections import Counter
from pathlib import Path

import pytest

from tensor_harness_lab import episodes
from tensor_harness_lab.astra import verified
from tensor_harness_lab.backend import Generation
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.react import run_task

RESEARCH = Path(__file__).resolve().parents[1] / "research"


@pytest.fixture
def design(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(RESEARCH))
    import tool_study
    import tool_tasks

    tool_tasks.prepare(tmp_path / "tasks.json")
    return tool_study.study(tmp_path)


def test_arm_positions_and_method_lock(design):
    from tool_study import schedule, sha

    lock, pack, arms = design
    for path, digest in lock["sha256"].items():
        if path.startswith("research/"):
            assert sha(RESEARCH.parent / path) == digest
    assert set(arms) == {
        "standard",
        "adaptive",
        "normalize",
        "finish_feedback",
        "preconditions",
        "compact",
    }
    assert lock["arms"]["adaptive"] | {"compact": True} == lock["arms"]["compact"]
    order = list(schedule(pack, arms))
    assert len(order) == 432
    assert len({(task.id, arm) for _, task, arm in order}) == 432
    positions = Counter((split, arm, i % 6) for i, (split, _, arm) in enumerate(order))
    assert len(positions) == 4 * 6 * 6
    for (split, _, _), n in positions.items():
        assert n == len(pack.splits[split]) // 6


def test_fixed_fixture_measures_exposure_without_changing_the_evaluator(design):
    from compare_tools import contrast
    from tool_study import check

    class Student(ToyStudent):
        def generate(self, tokens, cap):
            prompt = self.decode(tokens)
            message = (
                {"action": "lookup", "key": "dune"}
                if '"history":[]' in prompt
                else {"action": "finish", "answer": "53"}
            )
            raw = json.dumps(message | {"summary": "fixture"})
            return Generation(raw, len(raw), 0.1, 1)

    _, pack, arms = design
    task = pack.splits["dev"][0]
    rows = []
    student = Student()
    for arm in ("adaptive", "compact"):
        row = run_task(student, task, arms[arm], trace=True)
        row["step_accuracy"] = episodes.step_accuracy(task, row)
        row["verified"] = verified(row)
        row["seconds"] = 1.0
        assert row["verified"]
        check(row, task, arms[arm], student.fingerprint())
        rows.append(row)
    a, b = rows
    assert a["steps"][0]["prompt_hash"] == b["steps"][0]["prompt_hash"]
    assert a["steps"][1]["prompt_hash"] != b["steps"][1]["prompt_hash"]
    assert b["total_tokens"] < a["total_tokens"]
    assert contrast([b], [a], False)["vetoes"] == ["no verified gain over control"]
    with pytest.raises(ValueError, match="Invalid episode"):
        check(a, task, arms["compact"], student.fingerprint())


def test_repeated_rejection_requires_consecutive_identical_tool_errors(design):
    from compare_tools import repeated_errors

    issue = {"action": "lookup", "arguments": {"key": "a"}, "error": True}
    other = issue | {"arguments": {"key": "b"}}
    valid = issue | {"error": False}
    invalid = issue | {"action": "invalid"}
    assert (
        repeated_errors(
            {"steps": [issue, issue, valid, other, issue, invalid, invalid]}
        )
        == 1
    )


def test_interrupted_study_excludes_the_entire_unfinished_split(design, tmp_path):
    from audit_tools import interrupted
    from tool_study import LOCK, schedule, sha

    from tensor_harness_lab.storage import digest_json, write_json

    class Simple(ToyStudent):
        def fingerprint(self):
            return lock["models"]["dense"]["fingerprint"]

        def generate(self, tokens, cap):
            raw = '{"action":"finish","answer":"22","summary":"fixture"}'
            return Generation(raw, len(raw), 0.1, 1)

    lock, pack, arms = design
    start = {"model": "dense", "lock": sha(LOCK), "warmup": {"calls": 1, "tokens": 10}}
    folder = tmp_path / "dense"
    folder.mkdir()
    write_json(folder / "start.json", start)
    hashes = []
    count = len(pack.splits["dev"]) * len(arms) + 2
    for i, (_, task, arm) in enumerate(list(schedule(pack, arms))[:count]):
        row = run_task(Simple(), task, arms[arm], trace=True)
        row["step_accuracy"] = episodes.step_accuracy(task, row)
        row["verified"] = verified(row)
        row["seconds"] = 1.0
        write_json(folder / f"episode-{i:04}.json", row)
        hashes.append(digest_json(row))
    pin = {
        "model": "dense",
        "lock": sha(LOCK),
        "start": digest_json(start),
        "count": count,
        "digest": digest_json(hashes),
    }
    result = interrupted(tmp_path, pin)
    assert result["rejected"] and not result["complete"]
    assert set(result["splits"]) == {"dev"}
    assert result["used"]["calls"] == 1 + count
    assert result["excluded_splits"] == ["regression", "test", "validation"]
    assert not (folder / "complete.json").exists()
    with pytest.raises(ValueError, match="digest"):
        interrupted(tmp_path, pin | {"digest": "other"})
    with pytest.raises(ValueError, match="Wrong interrupted"):
        interrupted(tmp_path, pin | {"start": "other"})
    (folder / "complete.json").write_text("{}")
    with pytest.raises(ValueError, match="Wrong interrupted"):
        interrupted(tmp_path, pin)
    (folder / "complete.json").unlink()
    last = folder / f"episode-{count - 1:04}.json"
    last.write_text((folder / "episode-0000.json").read_text())
    with pytest.raises(ValueError, match="Invalid episode"):
        interrupted(tmp_path, pin)
    last.unlink()
    with pytest.raises(ValueError, match="noncontiguous"):
        interrupted(tmp_path, pin)


def test_recorded_results_preserve_partial_status_and_pair_totals(design):
    from tool_study import LOCK, sha

    _, pack, arms = design
    results = json.loads((RESEARCH / "tool-results.json").read_bytes())
    pin = json.loads((RESEARCH / "tool-partial.json").read_bytes())
    dense, packed = results["dense"], results["packed"]
    receipt = packed["receipt"]
    assert packed["complete"] and not dense["complete"]
    assert set(packed["splits"]) == set(pack.splits)
    assert set(dense["splits"]) == set(pack.splits) - {"test"}
    assert dense["excluded_splits"] == ["test"]
    assert dense["recorded"] == pin["count"] == 323 < dense["planned"] == 432
    assert receipt["lock"] == pin["lock"] == sha(LOCK)
    assert 0 < receipt["wall_seconds"] <= 5400
    for model in (dense, packed):
        assert model["rejected"]
        totals = Counter()
        for split, result in model["splits"].items():
            scores = result["scores"]
            assert set(scores) == set(arms)
            for score in scores.values():
                assert score["n"] == len(pack.splits[split])
                assert score["verified"] == sum(score["families"].values())
                assert 0 <= score["verified"] <= score["exact"] <= score["n"]
                assert score["executed_invalid"] == score["timeouts"] == 0
                assert 0 < score["peak_gib"] <= 8
                totals.update(
                    calls=score["attempted_actions"], tokens=score["total_tokens"]
                )
            assert set(result["comparisons"]) == set(arms) - {"compact"}
            for control, row in result["comparisons"].items():
                for metric in ("exact", "verified"):
                    pairs = row[metric]
                    assert pairs["lost"] + pairs["retained"] == scores[control][metric]
                    assert (
                        pairs["gained"] + pairs["retained"] == scores["compact"][metric]
                    )
                assert 0 <= row["different_prompts"] <= scores[control]["n"]
                for key, n in row["reliability"].items():
                    assert bool(n) == ("case increase in " + key in row["vetoes"])
        if model["complete"]:
            assert totals + Counter(receipt["warmup"]) == receipt["used"]
        else:
            assert all(model["used"][k] > v for k, v in totals.items())
    test = packed["splits"]["test"]["comparisons"]["adaptive"]
    assert test["verified"]["gained"] == 3 and test["verified"]["lost"] == 1
    assert "verified loss" in test["vetoes"]
    assert test["reliability"] == {"invalid": 1, "retries": 1, "timeouts": 0}
