"""Reconcile aggregate evidence from the locked passage comparison."""

import math
from pathlib import Path

import pytest

from tensor_harness_lab.storage import read_json


@pytest.mark.parametrize(
    "split,n", [("development", 8), ("confirmation", 32), ("regression", 12)]
)
def test_window_aggregates(split, n):
    root = Path(__file__).resolve().parents[1] / "research"
    data = read_json(root / "window-results.json", 65536)[split]
    assert data["n"] == n
    for values in data["arms"].values():
        assert sum(values["reasons"].values()) == n
        assert values["reasons"].get("matched_evidence", 0) == values["verified"]
        assert 0 <= values["verified"] <= min(values["exposed"], values["exact"]) <= n
        assert 0 < values["tokens"] <= n * 512
        assert 0 < values["peak"] <= 8
    for pair, stats in data["paired"].items():
        before, after = (data["arms"][arm] for arm in pair.split(" to "))
        for k in ("exact", "verified"):
            counts = stats[k]
            assert counts["retained"] + counts["lost"] == before[k]
            assert counts["retained"] + counts["gained"] == after[k]
            assert sum(counts.values()) <= n
        diffs = stats["family_deltas"]
        assert len(diffs) == n // 4 and all(abs(d) <= 4 for d in diffs)
        assert sum(diffs) == after["verified"] - before["verified"]
        wins = sum(x > 0 for x in diffs)
        losses = sum(x < 0 for x in diffs)
        m = wins + losses
        expected = min(
            1, 2 * sum(math.comb(m, i) for i in range(min(wins, losses) + 1)) / 2**m
        )
        assert stats["sign_p"] == expected
