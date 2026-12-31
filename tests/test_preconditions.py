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
