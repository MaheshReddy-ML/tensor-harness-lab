"""Check frozen selection controls and prevent gains from masking lost cases."""

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(RESEARCH))
    import compare_selection

    return compare_selection


def test_method_lock_and_blind_prompts():
    lock = json.loads((RESEARCH / "selection-lock.json").read_bytes())
    old = json.loads((RESEARCH / "independent-lock.json").read_bytes())
    assert lock["previous"] == old["data"]["sha256"] != lock["data"]["sha256"]
    assert lock["models"] == old["models"] and lock["policy"] == old["policy"]
    assert len(lock["arms"]) == 4
    for key, value in old["controls"].items():
        assert lock["arms"][key] == value
    assert not any(
        f"s{i}" in prompt for prompt in lock["arms"].values() for i in range(3)
    )
    for path, sha in lock["sha256"].items():
        if path.startswith("research/"):
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == sha


def test_source_order(comparison):
    assert comparison.source_first('{"citations":["b"],"answer":"yes"}')
    assert not comparison.source_first('{"answer":"yes","citations":["b"]}')
    assert not comparison.source_first('{"citations":[]}')
    assert not comparison.source_first("invalid")


@pytest.mark.parametrize(
    ("metric", "transition"),
    [
        ("verified", "lost"),
        ("exact", "lost"),
        ("invalid", "gained"),
        ("complete", "lost"),
        ("extra", "gained"),
    ],
)
def test_each_loss_vetoes_a_net_win(comparison, metric, transition):
    paired = {
        arm: {
            k: {"lost": 0, "gained": 2 if k == "verified" else 0}
            for k in ("verified", "exact", "invalid", "complete", "extra")
        }
        for arm in ("raw", "rendered")
    }
    cost = {"tokens": 100, "seconds": 10, "peak": 1}
    assert comparison.vetoes("validation", cost, cost, paired) == []
    for key, value in cost.items():
        assert comparison.vetoes("test", cost | {key: 2 * value}, cost, paired) == [key]
    paired["rendered"][metric][transition] = 1
    assert comparison.vetoes("regression", cost, cost, paired)
    assert comparison.vetoes("test", cost, cost, paired)


def test_published_paired_counts_costs_and_vetoes(comparison):
    lock = json.loads((RESEARCH / "selection-lock.json").read_bytes())
    baseline = ("default", "instruction", "shape")
    results = json.loads((RESEARCH / "selection-results.json").read_bytes())
    assert results.keys() == lock["models"].keys()
    for model, run in results.items():
        receipt = run["receipt"]
        assert receipt["model"] == model
        assert (
            receipt["lock"]
            == hashlib.sha256(
                (RESEARCH / "selection-lock.json").read_bytes()
            ).hexdigest()
        )
        assert len(receipt["files"]) == 8 and receipt["calls"] == 337
        assert 0 < receipt["wall_seconds"] <= 1800
        totals = receipt["warmup_tokens"]
        for split, n in lock["data"]["cases"].items():
            group = run["samples"][split]
            assert group["n"] == n
            totals += sum(v["tokens"] for v in group["arms"].values())
            if split == "dev":
                continue
            parts = [
                sample
                for name, sample in run["samples"].items()
                if name.startswith(split + "-")
            ]
            assert [p["n"] for p in parts] == [12, 12]
            for arm, metrics in group["arms"].items():
                for view in ("raw", "rendered"):
                    for metric, value in metrics[view].items():
                        assert value == sum(p["arms"][arm][view][metric] for p in parts)
        assert totals == receipt["tokens"] <= 345088
        for name, sample in run["samples"].items():
            arms = sample["arms"]
            assert arms.keys() == lock["arms"].keys()
            assert set(sample["pairs"]) == set(baseline)
            for metrics in arms.values():
                assert 0 < metrics["peak"] <= 8 and metrics["seconds"] > 0
                for view in ("raw", "rendered"):
                    grades = metrics[view]
                    assert 0 <= grades["verified"] <= grades["exact"] <= sample["n"]
                    assert (
                        grades["verified"]
                        <= grades["complete"]
                        <= grades["exact_ids"]
                        <= sample["n"]
                    )
                    assert grades["invalid"] + grades["verified"] <= sample["n"]
            for arm, pair in sample["pairs"].items():
                for view in ("raw", "rendered"):
                    for metric, delta in pair[view].items():
                        before = arms[arm][view][metric]
                        after = arms["source_first"][view][metric]
                        assert delta["gained"] - delta["lost"] == after - before
                        assert (
                            0 <= delta["lost"] <= before
                            and 0 <= delta["gained"] <= after
                        )
                        if metric == "verified":
                            assert delta["retained"] + delta["lost"] == before
                            assert 0 <= delta["p"] <= 1
                if name != "dev":
                    assert pair["vetoes"] == comparison.vetoes(
                        name, arms["source_first"], arms[arm], pair
                    )
        assert run["rejected"] and run["samples"]["test"]["pairs"]["shape"]["vetoes"]
        test = run["samples"]["test"]["pairs"]["shape"]["rendered"]["verified"]
        assert (test["gained"], test["lost"]) == (
            (2, 1) if model == "dense" else (0, 3)
        )
