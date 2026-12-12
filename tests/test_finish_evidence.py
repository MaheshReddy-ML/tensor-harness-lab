"""Reconcile the published aggregate evidence without opening protected cases."""

from dataclasses import asdict
from pathlib import Path

import pytest

from tensor_harness_lab.react import Policy, RepairPolicy
from tensor_harness_lab.storage import read_json

ROOT = Path(__file__).resolve().parents[1] / "research"


def test_only_finish_guidance_changed():
    lock = read_json(ROOT / "finish-lock.json", 4096)
    assert lock["arms"]["B"] == asdict(Policy(adaptive=True))
    assert lock["arms"]["F"] == asdict(
        RepairPolicy(adaptive=True, finish_feedback=True)
    )
    assert lock["teacher_calls"] == 0


@pytest.mark.parametrize(
    "split,n", [("development", 27), ("confirmation", 32), ("unrelated", 12)]
)
def test_paired_finish_evidence(split, n):
    data = read_json(ROOT / "finish-results.json", 32768)[split]
    for key in ("exact", "verified"):
        paired = data[key]
        assert data["B"][key] == paired["retained"] + paired["losses"]
        assert data["F"][key] == paired["retained"] + paired["wins"]
    for arm in ("B", "F"):
        row = data[arm]
        assert (
            row["n"] == n and row["verified"] <= row["exact"] <= row["completed"] <= n
        )
        assert row["rejected_calls"] <= row["raw_invalid"] <= row["attempted_actions"]
        assert row["executed_invalid"] == 0
        assert row["invalid_rate"] == row["raw_invalid"] / row["attempted_actions"]
        for key in ("completed", "verified"):
            expected = row["total_tokens"] / row[key] if row[key] else None
            assert row[f"tokens_per_{key}"] == expected
