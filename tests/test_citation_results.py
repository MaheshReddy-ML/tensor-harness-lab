"""Audit the published aggregate paired counts without accessing private rows."""

import math
from pathlib import Path

from tensor_harness_lab.storage import read_json


def test_citation_replay_aggregates():
    root = Path(__file__).resolve().parents[1]
    data = read_json(root / "research/citation-results.json", 65536)
    assert {k: v["n"] for k, v in data.items()} == {
        "development": 8,
        "confirmation": 32,
        "regression": 12,
        "local": 8,
    }
    for split, group in data.items():
        n = group["n"]
        arms = group["arms"]
        assert set(arms) == {"raw", "rendered", "instruction"}
        for result in arms.values():
            assert sum(result["reasons"].values()) == n
            assert result["verified"] == result["reasons"].get("matched_evidence", 0)
            assert 0 <= result["verified"] <= result["exact"] <= n
            assert result["invalid"] == sum(
                count
                for reason, count in result["reasons"].items()
                if reason
                in {
                    "missing_citations",
                    "invalid_citation",
                    "unknown_citation",
                    "missing_answer",
                    "malformed_response",
                }
            )
            assert 0 < result["tokens"] <= 512 * n
        for name in ("rendered", "instruction"):
            pair = group["pairs"][name]
            for field in ("exact", "verified"):
                r = pair[field]
                assert r["retained"] + r["lost"] == arms["raw"][field]
                assert r["retained"] + r["gained"] == arms[name][field]
                assert sum(r.values()) <= n
            if split == "confirmation":
                diff = pair["family_deltas"]
                assert len(diff) == 8 and max(map(abs, diff)) <= 4
                assert (
                    sum(diff) == pair["verified"]["gained"] - pair["verified"]["lost"]
                )
                wins = sum(x > 0 for x in diff)
                losses = sum(x < 0 for x in diff)
                m = wins + losses
                assert pair["sign_p"] == min(
                    1,
                    2
                    * sum(math.comb(m, j) for j in range(min(wins, losses) + 1))
                    / 2**m,
                )
        assert arms["raw"]["tokens"] == arms["rendered"]["tokens"]
        assert group["changed"] == arms["raw"]["invalid"] - arms["rendered"]["invalid"]
        assert (
            abs(
                arms["rendered"]["seconds"]
                - arms["raw"]["seconds"]
                - group["overhead_ms"] / 1000
            )
            < 0.000002
        )
