"""Machine-check the public generation log without re-running inference."""

import hashlib
import json
from pathlib import Path
from runpy import run_path

import pytest

from tensor_harness_lab.rsi.experiment import plan
from tensor_harness_lab.storage import digest_json

RESEARCH = Path(__file__).resolve().parents[1] / "research"


def artifact(name):
    return json.loads((RESEARCH / f"rsi-{name}.json").read_bytes())


def test_protocol_and_seeded_inputs_are_reproducible(tmp_path):
    lock = artifact("lock")
    for name, expected in lock["sha256"].items():
        if name.startswith("research/"):
            assert (
                hashlib.sha256((RESEARCH.parent / name).read_bytes()).hexdigest()
                == expected
            )
    generate = run_path(str(RESEARCH / "rsi_pilot.py"))["generate"]
    for seed, expected in lock["seeds"].items():
        path = tmp_path / "cases.json"
        path.write_text(json.dumps(generate(int(seed)), indent=2) + "\n")
        current = plan(path, seed=int(seed))
        assert current["data"] == expected["data"]
        assert digest_json(current) == expected["plan_digest"]


def test_generation_log_and_public_counts():
    runs = artifact("results")
    audit = run_path(str(RESEARCH / "audit_rsi.py"))["audit"]
    assert audit(runs) == (723, 167594)
    for strategy, validation_exact, logical_tokens in (
        ("guided", 37, 46134),
        ("random", 40, 46135),
    ):
        validation, exposure, diagnostic = [], [], []
        for run in runs.values():
            for trial in run["trials"]:
                if trial["strategy"] != strategy:
                    continue
                policy = trial["policy"]
                val = run["records"][f"validation-{trial['round']}"][policy]
                validation.append(val)
                exposure.extend(
                    [
                        val,
                        run["records"]["dev"][policy],
                        run["records"]["regression"][policy],
                    ]
                )
            diagnostic.append(run["records"]["test"][run["test"]["tested"][strategy]])
        assert sum(s["calls"] for s in exposure) == 216
        assert sum(s["tokens"] for s in exposure) == logical_tokens
        assert sum(s["verified"] for s in validation) == 3
        assert sum(s["exact"] for s in validation) == validation_exact
        assert sum(s["exact"] for s in diagnostic) == 19
        assert sum(s["verified"] for s in diagnostic) == 1
        assert sum(s["diagnoses"]["unknown_citation"] for s in diagnostic) == 33
        assert sum(s["tokens"] for s in diagnostic) == 9597
    runs["17"]["test"]["used"]["calls"] -= 1
    with pytest.raises(AssertionError):
        audit(runs)


def test_post_hoc_exposure_denominators():
    changes, runs = artifact("prompt-changes"), artifact("results")
    totals = {}
    for seed, blocks in changes.items():
        assert blocks.keys() == runs[seed]["records"].keys()
        for name, counts in blocks.items():
            arms = runs[seed]["records"][name]
            assert counts.keys() == arms.keys() - {"fifo-0", "lexical-0"}
            group = name.split("-")[0]
            counter = totals.setdefault(group, [0, 0, 0])
            for policy, different in counts.items():
                assert 0 <= different <= arms[policy]["n"]
                counter[0] += arms[policy]["n"]
                counter[1] += different
                counter[2] += arms[policy]["compactions"]
    assert totals == {
        "dev": [104, 4, 212],
        "validation": [128, 5, 261],
        "regression": [104, 0, 0],
        "test": [72, 0, 144],
    }
