"""Reconcile the published outcomes with the preregistered paired gates."""

import hashlib
import json
import math
from pathlib import Path


def test_short_answer_outcomes_match_locked_decision():
    research = Path(__file__).resolve().parents[1] / "research"
    lock = json.loads((research / "shape-lock.json").read_text())
    protocol = research / "shape-protocol.md"
    assert (
        hashlib.sha256(protocol.read_bytes()).hexdigest()
        == lock["sha256"]["research/shape-protocol.md"]
    )
    data = json.loads((research / "shape-results.json").read_text())
    failures = []
    assert data["snapshot_unchanged"]
    for split, n in (("confirmation", 48), ("regression", 12), ("local", 12)):
        sample = data["comparisons"][split]
        arms = sample["arms"]
        assert set(arms) == {"default", "instruction", "shape"}
        for arm in arms.values():
            assert arm["n"] == sum(arm["status"].values()) == n
            assert arm["verified"] == arm["status"].get("matched_evidence", 0)
            assert 0 <= arm["verified"] <= arm["exact"] <= n
            assert arm["verified"] + arm["invalid"] <= n
            assert (
                arm["raw_verified"] <= arm["verified"]
                and arm["invalid"] <= arm["raw_invalid"] <= n
            )
            assert 0 <= arm["unparsed_at_cap"] <= arm["cap"] <= n
            assert arm["unparsed_below_cap"] + arm["unparsed_at_cap"] <= arm["invalid"]
            assert 0 < arm["seconds"] < math.inf
            assert arm["input"] + arm["output"] == arm["total_tokens"] <= 512 * n
            assert arm["cap"] * 80 <= arm["output"] <= 80 * n
        new = arms["shape"]
        for key in ("default", "instruction"):
            old = arms[key]
            pair = sample["against"][key]
            for metric in ("exact", "verified"):
                counts = pair[metric]
                assert counts["retained"] + counts["lost"] == old[metric]
                assert counts["retained"] + counts["gained"] == new[metric]
                assert min(counts.values()) >= 0 and sum(counts.values()) <= n
                if counts["lost"]:
                    failures.append(f"{split}/{key}/{metric} loss")
            for metric, limit in (
                ("invalid", 1),
                ("total_tokens", 1.25),
                ("seconds", 1.25),
            ):
                if new[metric] > limit * old[metric]:
                    failures.append(f"{split}/{key}/{metric} limit")
            gain = new["verified"] - old["verified"]
            if split == "confirmation":
                sign = pair["family_sign"]
                matches = sign["wins"] + sign["losses"]
                assert matches + sign["ties"] == 12
                tail = min(sign["wins"], sign["losses"])
                assert sign["p"] == min(
                    1,
                    2
                    * sum(math.comb(matches, k) for k in range(tail + 1))
                    / 2**matches,
                )
                if gain < 6 or sign["wins"] < 3:
                    failures.append(f"{split}/{key}/minimum gain")
            if split == "local" and gain <= 0:
                failures.append(f"{split}/{key}/minimum gain")
    assert failures == data["failures"]
    assert data["eligible"] is (not failures)
