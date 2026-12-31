"""Protected feedback, reproducibility, limits and rollback without model downloads."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from tensor_harness_lab import Generation, Harness
from tensor_harness_lab.rsi import journal, study
from tensor_harness_lab.rsi.cli import render
from tensor_harness_lab.rsi.evaluation import RULES, compare, failures, observe
from tensor_harness_lab.rsi.experiment import plan, prepare
from tensor_harness_lab.rsi.policy import (
    Context,
    Development,
    Limits,
    Prediction,
    Search,
)
from tensor_harness_lab.storage import run_lock

ROOT = Path(__file__).resolve().parents[1]
generate = run_path(str(ROOT / "research/rsi_pilot.py"))["generate"]


class Student:
    context_limit = 4096

    def __init__(self, *args, **kwargs):
        self.prompts = []
        self.changed = False
        self.peak = 1
        self.calls = 0

    def fingerprint(self, *, refresh=False):
        return ("b" if refresh and self.changed else "a") * 64

    def encode(self, text):
        return list(text.encode())

    def decode(self, tokens):
        return bytes(tokens).decode()

    def prompt(self, system, user):
        self.prompts.append(user)
        return self.encode(system + user)

    def generate(self, tokens, cap):
        self.calls += 1
        return Generation("no", 2, 1, self.peak)


@pytest.fixture
def student(monkeypatch):
    model = Student()
    monkeypatch.setattr(study, "MLXStudent", lambda *a, **kw: model)
    monkeypatch.setattr(
        study, "inspect_mlx_snapshot", lambda _: {"context_limit": 4096}
    )
    return model


def dataset(tmp_path, n=8):
    path = tmp_path / "study.json"
    cases = {
        split: [
            {
                "id": f"privateID-{split}-{i}",
                "source": "records",
                "family": f"privateFamily-{split}-{i}",
                "question": f"privateQ {split} {i}?",
                "documents": {"a": f"part {split} {i}"},
                "support": {"a": f"part {split} {i}"},
                "answer": "protectedAnswer",
            }
            for i in range(n)
        ]
        for split in ("dev", "validation", "regression", "test")
    }
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "sources": {
                    "records": {"revision": "privateVersion", "license": "internal"}
                },
                "splits": cases,
            }
        )
    )
    return path


def prediction(correct, *, context=None):
    return Prediction(
        json.dumps(
            {"answer": "protectedAnswer" if correct else "other", "citations": ["a"]}
        ),
        context if context is not None else {"a": "part dev 0"},
        [],
        {
            "calls": 1,
            "input": 150,
            "output": 10,
            "peak": 1,
            "seconds": 1,
            "processed_tokens": 157,
            "context_utilization": 150 / 320,
        },
    )


def improving(self, student, policy, question, documents):
    return prediction(policy == "lexical-32", context=documents)


def test_preflight_rejects_overlap_and_budgets_before_model(tmp_path, monkeypatch):
    path = dataset(tmp_path)
    monkeypatch.setattr(
        study, "MLXStudent", lambda *a, **kw: pytest.fail("loaded model")
    )
    monkeypatch.setattr(
        study, "inspect_mlx_snapshot", lambda _: pytest.fail("opened model")
    )
    for limits in (Limits(calls=1), Limits(tokens=1), Limits(generations=6)):
        with pytest.raises(ValueError, match="Reserve|families"):
            study.run(path, tmp_path / "run", tmp_path, limits=limits)
    assert not (tmp_path / "run").exists()
    with pytest.raises(ValueError, match="overlap"):
        plan(path, against=path)
    raw = json.loads(path.read_bytes())
    raw["splits"]["test"][0]["question"] = "privateQ dev 4?"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="overlap"):
        plan(path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"calls": False},
        {"tokens": 10**20},
        {"generations": 7},
        {"generations": 0},
        {"patience": -1},
        {"seconds": float("nan")},
        {"seconds": 7201},
    ],
)
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        Limits(**kwargs)


def test_phase_a_menu_cannot_change_evaluation():
    module = Context()
    original = module.harness(module.initial)
    for name in module.controls + module.candidates:
        policy = module.harness(name)
        assert replace(policy, retention="lexical", compaction_cap=0) == original
    assert original.student_actions == 0 and original.generation_cap == 64
    assert (
        original.instruction
        == json.loads((ROOT / "research/independent-lock.json").read_bytes())[
            "controls"
        ]["shape"]
    )
    with pytest.raises(TypeError):
        RULES["minimum_cases"] = 1
    for unknown in ("../test", "lexical-4096", "lexical-16; python", "weights"):
        with pytest.raises(ValueError, match="Unknown"):
            module.harness(unknown)
    assert Harness().retention == "fifo"


def test_decisions_use_only_dev_summaries_and_never_repeat():
    module = Context()
    start = Development("lexical-0", 10, 8, 1, 0, 9, 1800)
    search = Search(start)
    assert search.next(module, None).intervention == "lexical-16"
    assert (
        Search(replace(start, missing_evidence=1)).next(module, None).intervention
        == "lexical-32"
    )
    search = search.advance(replace(start, policy="lexical-16", invalid=2), False)
    assert search.parent == start
    assert search.next(module, None).intervention == "lexical-48"
    for seed in (17, 43, 89, None):
        state = Search(start)
        for _ in module.candidates:
            choice = state.next(module, seed)
            state = state.advance(replace(start, policy=choice.intervention), False)
        assert {t.policy for t in state.trials} == set(module.candidates)


def test_matched_gains_cannot_conceal_losses_or_invalids(tmp_path):
    blocks, _ = prepare(dataset(tmp_path), Limits(), 17, Context())
    yes = observe(blocks["dev"][0], prediction(True), 320, 64)
    no = observe(blocks["dev"][0], prediction(False), 320, 64)
    assert yes.verified and yes.exact and not no.verified
    hidden = observe(blocks["dev"][0], prediction(True, context={"a": "part"}), 320, 64)
    assert hidden.missing and hidden.exact and not hidden.verified
    a = [yes, replace(no, case="2"), replace(no, case="3")]
    b = [replace(no, invalid=True), replace(yes, case="2"), replace(yes, case="3")]
    pair = compare(a, b)
    assert pair["verified"] == {"gained": 2, "lost": 1, "retained": 0}
    assert pair["gain_pp"] > 0
    assert failures(pair, "validation") == [
        "verified loss",
        "exact loss",
        "new invalid response",
    ]
    assert failures(compare(a, a), "regression") == []
    assert "no verified gain" in failures(compare(a, a), "validation")
    for field, value, reason in [
        ("seconds", 1.26, "seconds"),
        ("peak", 1.26, "peak_gib"),
        ("inputs", 200, "tokens"),
    ]:
        assert f"{reason} limit" in failures(
            compare([no], [replace(yes, **{field: value})]), "test"
        )
    for before, after in [([], []), ([yes, yes], [no, no]), (a, b[::-1]), (a, b[:2])]:
        with pytest.raises(ValueError):
            compare(before, after)


def test_private_inputs_and_tied_results_cannot_promote(tmp_path, student):
    path, out = dataset(tmp_path), tmp_path / "run"
    result = study.run(path, out, tmp_path, limits=Limits(patience=1))
    assert result == study.report(out)
    assert result["seal"]["stop"] == "plateau limit"
    assert len(result["generations"]) == 1
    assert not result["eligible"] and result["active"] == "lexical-0"
    assert result["seal"]["guided"]["diagnostic"]
    assert student.calls == result["test"]["used"]["calls"]
    assert "protectedAnswer" not in "".join(student.prompts)
    assert "privateFamily" not in "".join(student.prompts)
    for text in (
        json.dumps(result),
        render(result),
        "".join(p.read_text() for p in out.glob("*.json")),
    ):
        assert all(
            word not in text
            for word in (
                "protectedAnswer",
                "privateQ",
                "privateFamily",
                "privateID",
                "privateVersion",
            )
        )
    assert "diagnostic only" in render(result)
    assert not (out.stat().st_mode & 0o077)
    assert all(p.stat().st_mode & 0o777 == 0o400 for p in out.glob("*.json"))
    with pytest.raises(ValueError, match="ineligible"):
        study.review(out, digest=result["digest"])
    with pytest.raises(FileExistsError):
        study.run(path, out, tmp_path)
    with pytest.raises(ValueError, match="already exists"):
        journal.append(out, [], "lock", {})
    assert student.calls == result["test"]["used"]["calls"]


def test_inheritance_approval_and_rollback_require_exact_review(
    tmp_path, student, monkeypatch
):
    path, out = dataset(tmp_path, n=64), tmp_path / "run"
    monkeypatch.setattr(Context, "predict", improving)
    result = study.run(
        path, out, tmp_path, limits=Limits(generations=2, calls=2048, tokens=655360)
    )
    first, second = result["generations"]
    assert first["strategies"]["guided"]["inherited"] == "lexical-32"
    assert second["strategies"]["guided"]["parent"] == "lexical-32"
    assert second["strategies"]["guided"]["reasons"]
    assert result["eligible"] and result["active"] == "lexical-0"
    assert result["seal"]["guided"]["generation"] == 1
    assert result["test"]["guided"]["lexical-0"]["families"]["sign_p"] < 0.05
    assert study.restore(out, "a" * 64).compaction_cap == 0
    with pytest.raises(ValueError, match="digest"):
        study.review(out, digest="old")
    with pytest.raises(ValueError, match="base"):
        study.restore(out, "b" * 64)
    with run_lock(out), pytest.raises(ValueError, match="Another process"):
        study.review(out, digest=result["digest"])
    old = {p: p.read_bytes() for p in out.glob("*.json")}
    approved = study.review(out, digest=result["digest"])
    assert study.restore(out, "a" * 64).compaction_cap == 32
    with pytest.raises(ValueError, match="digest"):
        study.review(out, digest=result["digest"], rollback=True)
    assert (
        study.review(out, digest=approved["digest"], rollback=True)["active"]
        == "lexical-0"
    )
    assert study.restore(out, "a" * 64).compaction_cap == 0
    assert all(path.read_bytes() == original for path, original in old.items())


def test_small_sample_and_independent_test_veto(tmp_path, student, monkeypatch):
    path, out = dataset(tmp_path), tmp_path / "run"

    def test_regression(self, student, policy, question, documents):
        if "test" in question:
            return prediction(policy == "fifo-0", context=documents)
        return improving(self, student, policy, question, documents)

    monkeypatch.setattr(Context, "predict", test_regression)
    result = study.run(path, out, tmp_path)
    assert result["seal"]["guided"]["generation"] == 1
    assert not result["eligible"]
    assert any("insufficient cases" in r for r in result["test"]["reasons"])
    assert "test/fifo-0: verified loss" in result["test"]["reasons"]
    assert [e["kind"] for e in journal.read(out)][-2:] == ["seal", "test"]


def test_interrupted_run_keeps_prefix_without_retry_or_promotion(
    tmp_path, student, monkeypatch
):
    path, out = dataset(tmp_path), tmp_path / "run"

    def interrupt(self, student, policy, question, documents):
        if policy in self.candidates:
            raise KeyboardInterrupt()
        return improving(self, student, policy, question, documents)

    monkeypatch.setattr(Context, "predict", interrupt)
    with pytest.raises(KeyboardInterrupt):
        study.run(path, out, tmp_path)
    report = study.report(out)
    assert not report["eligible"] and report["failed"]["error"] == "KeyboardInterrupt"
    assert report["pending"]["number"] == 1
    assert report["test"] is None
    with pytest.raises(ValueError, match="ineligible"):
        study.review(out, digest=report["digest"])


def test_changed_fingerprint_and_excess_memory_abort(tmp_path, student):
    path, out = dataset(tmp_path), tmp_path / "run"
    student.changed = True
    with pytest.raises(ValueError, match="identity"):
        study.run(path, out, tmp_path)
    assert study.report(out)["stage"] == "failed"
    student.peak = 9
    with pytest.raises(ValueError, match="memory"):
        study.run(path, tmp_path / "too-big", tmp_path)
    assert study.report(tmp_path / "too-big")["failed"]["used"]["calls"] == 1


@pytest.mark.parametrize("damage", ["modify", "delete", "link"])
def test_journal_rejects_damage(tmp_path, student, damage):
    path, out = dataset(tmp_path), tmp_path / "run"
    study.run(path, out, tmp_path)
    record = out / "0002.json"
    record.chmod(0o600)
    if damage == "modify":
        record.write_text(record.read_text().replace("lexical-0", "fifo-0"))
    else:
        record.unlink()
        if damage == "link":
            record.symlink_to(out / "0001.json")
    with pytest.raises(ValueError):
        study.report(out)


def test_offline_cli_and_worker_preflight(tmp_path):
    path = dataset(tmp_path)
    cmd = [sys.executable, "-m", "tensor_harness_lab.cli", "rsi"]
    plan_result = subprocess.run(
        [*cmd, "plan", str(path)], text=True, capture_output=True, check=True
    )
    assert json.loads(plan_result.stdout) == plan(path)
    assert plan_result.stderr == ""
    failed = subprocess.run(
        [
            *cmd,
            "run",
            str(path),
            "--out",
            str(tmp_path / "new"),
            "--model",
            str(tmp_path / "missing"),
            "--calls",
            "2",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert failed.returncode == 2
    assert "Reserve" in failed.stderr and failed.stdout == ""
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("seed", [17, 43, 89])
def test_pilot_is_reproducible_and_family_disjoint(tmp_path, seed):
    path = tmp_path / "study.json"
    data = generate(seed)
    assert data == generate(seed)
    path.write_text(json.dumps(data, indent=2) + "\n")
    blocks, lock = prepare(path, Limits(), seed, Context())
    assert lock["reserved"] == {"calls": 333, "tokens": 106560}
    assert lock["data"]["cases"] == {
        "dev": 8,
        "validation": 24,
        "test": 12,
        "regression": 8,
    }
    seen = set()
    for block, cases in blocks.items():
        families = {c.family for c in cases}
        assert not families.intersection(seen)
        seen.update(families)
        if block.startswith("validation"):
            assert (
                len(cases) == 8 and sum(len(c.label.support) == 2 for c in cases) == 4
            )


def test_prompt_diagnostic_never_requests_an_answer(tmp_path, student):
    diagnostic = run_path(str(ROOT / "research/rsi_prompts.py"))["compare_prompts"]
    path = dataset(tmp_path)
    result = study.run(path, tmp_path / "run", tmp_path, limits=Limits(patience=1))
    blocks, _ = prepare(path, Limits(), 17, Context())
    arms = result["test"]["observations"]
    calls = student.calls
    different = diagnostic(student, blocks["test"], arms)
    assert not any(different.values())
    arms["lexical-0"]["input"] += 1
    with pytest.raises(ValueError, match="reconstruction"):
        diagnostic(student, blocks["test"], arms)
    assert student.calls == calls


def test_random_tie_blocks_an_otherwise_successful_study(
    tmp_path, student, monkeypatch
):
    path = dataset(tmp_path, n=32)
    monkeypatch.setattr(Context, "predict", improving)
    # Seed 43 draws lexical-32 by round three. Each block needs 32 cases.
    data = json.loads(path.read_bytes())
    data["splits"]["validation"] = json.loads(dataset(tmp_path, n=96).read_bytes())[
        "splits"
    ]["validation"]
    path.write_text(json.dumps(data))
    result = study.run(
        path,
        tmp_path / "run",
        tmp_path,
        seed=43,
        limits=Limits(calls=2048, tokens=655360),
    )
    assert result["seal"]["random"]["selected"] == "lexical-32"
    assert "test/lexical-32: no verified gain" in result["test"]["reasons"]
    assert not result["eligible"]


def test_timeout_leaves_no_eligible_result(tmp_path, student, monkeypatch):
    from tensor_harness_lab.rsi import experiment

    current = [0.0]

    def measured(*args):
        current[0] += 5
        return Generation("ok", 1, 1, 1)

    monkeypatch.setattr(student, "generate", measured)
    monkeypatch.setattr(experiment.time, "monotonic", lambda: current[0])
    with pytest.raises(TimeoutError, match="deadline"):
        study.run(
            dataset(tmp_path), tmp_path / "run", tmp_path, limits=Limits(seconds=2)
        )
    assert student.calls == 0
    interrupted = study.report(tmp_path / "run")
    assert interrupted["failed"]["used"]["calls"] == 1
    assert not interrupted["eligible"] and interrupted["test"] is None


def test_read_only_context_and_reasoning_observations(tmp_path, student):
    from tensor_harness_lab import pack
    from tensor_harness_lab.observations import context_comparisons, react_comparisons

    path, out = dataset(tmp_path), tmp_path / "study"
    result = study.run(path, out, tmp_path, limits=Limits(patience=1))
    calls = student.calls
    starter, episodes = tmp_path / "pack.json", tmp_path / "episodes"
    pack.init_pack(starter)
    pack.run_pack(starter, episodes)
    before = {
        p: p.stat().st_mtime_ns for d in (out, episodes) for p in d.glob("*.json")
    }
    context = context_comparisons(out)
    react = react_comparisons(episodes)
    assert student.calls == calls
    assert len(context) == 8 and len(react) == 2
    assert react[0].keys() == context[0].keys()
    assert react[0]["candidate"].keys() == context[0]["candidate"].keys()
    assert all(row["fixture"] and row["timing"] == "episode" for row in react)
    assert all(row["candidate"]["attempted_actions"] > 0 for row in react)
    assert all(not row["fixture"] and row["timing"] == "inference" for row in context)
    assert all(row["candidate"]["mean_utilization"] > 0 for row in context)
    assert context[-2]["verified"] == result["test"]["guided"]["lexical-0"]["verified"]
    assert all(row["diagnostic"] for row in context if row["split"] == "test")
    assert "privateID" not in json.dumps(context) and "locker" not in json.dumps(react)
    assert all(p.stat().st_mtime_ns == t for p, t in before.items())
    (episodes / "episode-0000.json").unlink()
    with pytest.raises(ValueError):
        react_comparisons(episodes)


def test_workbench_reads_sealed_run_without_retesting(tmp_path, student, capsys):
    from tensor_harness_lab.workbench import _report

    directory = tmp_path / "search"
    result = study.run(
        dataset(tmp_path), directory, tmp_path, limits=Limits(patience=1)
    )
    calls = student.calls
    _report(directory)
    text = capsys.readouterr().out
    assert "Frozen context search" in text
    assert "Approval blocked" in text and "lexical-0" in text
    assert "diagnostic" in text.lower() and "private" not in text
    assert student.calls == calls and study.report(directory) == result
