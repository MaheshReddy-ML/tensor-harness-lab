"""Offline checks for the second, annotated Phase A experiment."""

import json
from pathlib import Path

import pytest

from tensor_harness_lab.backend import file_digest
from tensor_harness_lab.rsi.policy import Context

RESEARCH = Path(__file__).resolve().parents[1] / "research"
LOCK = json.loads((RESEARCH / "pressure-lock.json").read_bytes())


@pytest.fixture(autouse=True)
def research_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(RESEARCH))


def test_frozen_design_and_selector():
    from prepare_pressure import SEEDS, hotpot_rows

    assert tuple(map(str, SEEDS)) == tuple(LOCK["seeds"])
    assert len({p["data"]["sha256"] for p in LOCK["seeds"].values()}) == 3
    for name, digest in LOCK["sha256"].items():
        assert file_digest(RESEARCH / name) == digest

    class Earlier:
        cases = ()

    example = {
        "question": "Which city?",
        "context": {
            "title": ["x", "y", "z", "w"],
            "sentences": [["a" * k] for k in (123, 240, 358, 359)],
        },
    }
    (row,) = hotpot_rows([json.dumps(example)], Earlier())
    assert row["context"]["title"] == ["x", "y", "z"]
    example["context"]["title"][-1] = "x"
    assert list(hotpot_rows([json.dumps(example)], Earlier())) == []


@pytest.mark.parametrize("multiple", [False, True])
def test_rotation_preserves_every_label(multiple):
    from prepare_pressure import distribute

    entries = [
        {
            "documents": {"a": "one", "b": "two", "c": "three"},
            "support": {"a": "one", "c": "three"} if multiple else {"b": "two"},
        }
        for _ in range(3)
    ]
    distribute(entries, 1)
    for i, row in enumerate(entries, 1):
        assert row["documents"][f"s{i % 3}"] == "two"
        assert sorted(row["documents"].values()) == ["one", "three", "two"]
        assert all(
            row["documents"][key] == text for key, text in row["support"].items()
        )
        assert len(row["support"]) == 1 + multiple


@pytest.fixture
def probes():
    return {
        seed: {
            "module": Context.version,
            "sha256": pin["data"]["sha256"],
            "fingerprint": LOCK["model"]["fingerprint"],
            "development": 8,
            "used": {"calls": 16},
            "candidates": {
                c: {"changed": 2 if i < 2 else 1}
                for i, c in enumerate(Context.candidates)
            },
            "controls": {
                c: {"calls": 8, "n": 8, "verified": int(seed == "211")}
                for c in Context.controls
            },
        }
        for seed, pin in LOCK["seeds"].items()
    }


def test_stop_on_weak_exposure_or_absent_control_successes(probes):
    from audit_pressure import ready

    ready(probes, LOCK)
    probes["211"]["controls"]["lexical-0"]["verified"] = 0
    with pytest.raises(ValueError, match="No verified"):
        ready(probes, LOCK)
    probes["307"]["candidates"][Context.candidates[0]]["changed"] = 1
    with pytest.raises(ValueError, match="Too few"):
        ready(probes, LOCK)


def test_require_complete_matched_probes(probes):
    from audit_pressure import ready

    probes["101"]["sha256"] = probes["211"]["sha256"]
    with pytest.raises(ValueError, match="Unexpected"):
        ready(probes, LOCK)
    del probes["101"]
    with pytest.raises(ValueError, match="Missing"):
        ready(probes, LOCK)


def test_search_costs_gates_and_final_prompt_differences():
    from audit_pressure import ready
    from audit_rsi import check_pair

    from tensor_harness_lab.rsi.evaluation import failures

    saved = json.loads((RESEARCH / "pressure-results.json").read_bytes())
    ready(saved["probes"], LOCK)
    keys = LOCK["seeds"].keys()
    assert saved["runs"].keys() == saved["changed"].keys() == keys
    assert sum(p["used"]["calls"] for p in saved["probes"].values()) == 48
    changed = 0
    for seed, run in saved["runs"].items():
        records, test = run["records"], run["test"]
        assert test["fingerprint"] == LOCK["model"]["fingerprint"]
        assert test["reasons"] and run["seal"]["stop"] == "plateau limit"
        assert records.keys() == saved["changed"][seed].keys()
        for metric, limit in (("calls", 333), ("tokens", 106560)):
            total = sum(
                stats[metric] for block in records.values() for stats in block.values()
            )
            assert total + run["warmup"][metric] == test["used"][metric] <= limit
        for label, block in records.items():
            counts = saved["changed"][seed][label]
            assert set(counts) == block.keys() - set(Context.controls)
            for policy, n in counts.items():
                assert 0 <= n <= block[policy]["n"]
                if label == "dev":
                    assert n == saved["probes"][seed]["candidates"][policy]["changed"]
                if label == "test":
                    changed += n
            for stats in block.values():
                assert stats["calls"] == stats["n"] == (12 if label == "test" else 8)
                assert stats["tokens"] == stats["input"] + stats["output"]
                assert 0 < stats["peak_gib"] <= 8
                assert stats["verified"] == stats["diagnoses"].get(
                    "matched_evidence", 0
                )
        assert len(run["trials"]) == 6
        for trial in run["trials"]:
            assert trial["parent"] == trial["inherited"] == "lexical-0"
            reasons = []
            for split, pairs in trial["pairs"].items():
                key = f"validation-{trial['round']}" if split == "validation" else split
                assert set(pairs) == set(Context.controls)
                for control, comparison in pairs.items():
                    check_pair(
                        comparison, records[key][control], records[key][trial["policy"]]
                    )
                    reasons.extend(
                        f"{split}/{control}: {r}" for r in failures(comparison, split)
                    )
            assert reasons and reasons == trial["reasons"]
        for strategy in ("guided", "random"):
            attempts = [t["policy"] for t in run["trials"] if t["strategy"] == strategy]
            assert len(set(attempts)) == 3
            assert (
                run["seal"][strategy]["diagnostic"]
                == test["tested"][strategy]
                == attempts[-1]
            )
            assert run["seal"][strategy]["selected"] == "lexical-0"
            for control, comparison in test[strategy].items():
                check_pair(
                    comparison, records["test"][control], records["test"][attempts[-1]]
                )
        check_pair(
            test["guided_vs_random_trial"],
            records["test"][test["tested"]["random"]],
            records["test"][test["tested"]["guided"]],
        )
    assert changed == 35
