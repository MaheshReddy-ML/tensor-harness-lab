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
