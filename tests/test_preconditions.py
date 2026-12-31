"""Reproduce the installed pack design and check its control boundary offline."""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

from tensor_harness_lab.backend import file_digest
from tensor_harness_lab.pack import load_pack, run_pack
from tensor_harness_lab.storage import digest_json

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "research/precondition-lock.json").read_bytes())


def test_rebuild_disjoint_balanced_pairs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "research"))
    from precondition_pack import prepare

    for path, digest in LOCK["sha256"].items():
        if path.startswith("research/"):
            assert file_digest(ROOT / path) == digest
    file = tmp_path / "tasks.json"
    prepare(file)
    assert file_digest(file) == LOCK["tasks"]
    pack = load_pack(file)
    assert digest_json(asdict(pack)) == LOCK["pack"]
    assert asdict(pack.baseline) | {"preconditions": True} == asdict(pack.candidate)
    assert pack.baseline.adaptive and not pack.baseline.preconditions
    for name, rows in pack.splits.items():
        assert all(
            a.category == b.category for a, b in zip(rows[::2], rows[1::2], strict=True)
        )
        if name in ("test", "validation"):
            assert Counter(tuple(r.tools) for r in rows) == {
                ("lookup",): 6,
                ("lookup", "lookup"): 6,
                ("calculate",): 6,
                ("lookup", "calculate"): 6,
            }
    with pytest.raises(FileExistsError):
        prepare(file)


def test_offline_fixture_cannot_substitute_for_locked_model(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "research"))
    from audit_preconditions import audit_run
    from precondition_pack import prepare

    file = tmp_path / "tasks.json"
    prepare(file)
    folder = tmp_path / "fixture"
    run_pack(file, folder)
    with pytest.raises(ValueError, match="Unexpected model"):
        audit_run(folder, load_pack(file), LOCK["models"]["dense"], LOCK["runtime"])


def test_confirmations_match_task_counts_pairs_and_pack_decision():
    results = json.loads((ROOT / "research/precondition-results.json").read_bytes())
    assert set(results) == set(LOCK["models"]) == {"dense", "packed"}
    assert len({r["receipt"]["episodes"] for r in results.values()}) == 2
    for result in results.values():
        decision, extra = result["decision"], result["diagnostics"]
        assert not decision["fixture"] and not decision["missing"]
        assert (
            decision["splits"].keys()
            == extra.keys()
            == {"dev", "validation", "regression", "test"}
        )
        no_gain = []
        for split, record in decision["splits"].items():
            old, new = record["baseline"], record["candidate"]
            n = 24 if split in ("test", "validation") else 8
            for arm in old, new:
                assert arm["n"] == n
                assert 0 <= arm["verified"] <= arm["exact"] <= n
                assert arm["executed_invalid"] == 0
                assert n <= arm["attempted_actions"] <= n * 8
                assert 0 < arm["total_tokens"] <= n * 8192
                assert 0 < arm["peak_gib"] <= 8
            for metric in "verified", "exact":
                pair = record[metric]
                assert old[metric] == pair["retained"] + pair["lost"]
                assert new[metric] == pair["retained"] + pair["gained"]
            families = extra[split]["verified"]
            assert all(families[k] == v for k, v in record["verified"].items())
            assert sum(families[k] for k in ("positive", "negative", "tied")) == n // 2
            assert 0 < families["p"] <= 1
            if split in ("validation", "test") and new["verified"] <= old["verified"]:
                no_gain.append(split)
            if (
                any(extra[split]["paired_increases"].values())
                or record["verified"]["lost"]
                or record["exact"]["lost"]
            ):
                assert decision["failures"][split]
        assert no_gain == decision["no_gain"]
        expected = "fail" if decision["failures"] else "hold" if no_gain else "pass"
        assert expected == decision["status"]
