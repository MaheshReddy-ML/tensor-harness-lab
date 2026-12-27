"""Reconcile the frozen external-data replication without loading any private rows."""

import hashlib
import json
import math
import runpy
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[1] / "research"
ARMS = ("default", "instruction", "shape")


def read(name):
    return json.loads((RESEARCH / f"independent-{name}.json").read_bytes())


def test_external_data_provenance_and_intervention_boundary():
    lock, result = read("lock"), read("results")
    for name, digest in lock["sha256"].items():
        if name.startswith("research/"):
            assert (
                hashlib.sha256((RESEARCH.parent / name).read_bytes()).hexdigest()
                == digest
            )
    assert lock["source_sha256"] == runpy.run_path(
        str(RESEARCH / "prepare_independent.py")
    )["DIGESTS"] | {"hotpot.parquet": lock["source_sha256"]["hotpot.parquet"]}
    assert result["sha256"] == lock["data"]["sha256"] == lock["pilot"]["sha256"]
    assert result["pilot"]["eligible"] is False
    assert result["pilot"]["arms"]["schema"]["verified"] == 0
    assert result["pilot"]["arms"]["schema"]["n"] == 16
    assert set(result["models"]) == set(lock["models"]) == {"dense", "packed"}
    assert result["reference"] == {
        "version": "1.6.0",
        "individual_grades": 1632,
        "differences": 0,
    }
    for model, config in lock["models"].items():
        check = result["collection"][model]
        assert check["snapshot"] == config["fingerprint"]
        assert check["fresh"] + check["reused_dev"] == 136
        assert check["reused_dev"] == (16 if model == "dense" else 0)
        assert len(check["outputs"]) == 6 and all(
            len(h) == 64 for h in check["outputs"].values()
        )


def check_pairs(sample):
    arms = sample["arms"]
    assert set(arms) == set(ARMS)
    names = {"shape_vs_default", "shape_vs_instruction", "instruction_vs_default"}
    assert set(sample["pairs"]) == names | {f"{a}_vs_{a}_raw" for a in ARMS}
    for name, metrics in sample["pairs"].items():
        candidate, control = name.split("_vs_")
        before = arms[control.removesuffix("_raw")][
            "raw" if control.endswith("_raw") else "rendered"
        ]
        after = arms[candidate]["rendered"]
        assert set(metrics) == {"exact", "verified", "invalid"}
        for field, pair in metrics.items():
            assert pair["lost"] + pair["retained"] == before[field]
            assert pair["gained"] + pair["retained"] == after[field]
            assert pair["gained"] + pair["lost"] + pair["retained"] <= sample["n"]
            pos, neg = pair["positive"], pair["negative"]
            assert 0 <= pos <= pair["gained"] and 0 <= neg <= pair["lost"]
            assert pos + neg + pair["tied"] == sample["families"]
            tail = sum(math.comb(pos + neg, k) for k in range(min(pos, neg) + 1))
            assert pair["p"] == min(1, 2 * tail / 2 ** (pos + neg))


def test_external_pairs_costs_and_source_totals():
    for name, model in read("results")["models"].items():
        groups = model["samples"]
        assert len(groups) == 10
        for split, n in {
            "dev": 16,
            "validation": 48,
            "test": 48,
            "regression": 24,
        }.items():
            group = groups[split]
            assert group["n"] == n
            assert group["families"] == (2 if split == "regression" else n // 2)
            for arm, totals in group["arms"].items():
                replay = model["replay"][arm][split]
                assert replay["n"] == totals["calls"] == n
                assert 0 <= replay["at_cap"] * 80 <= totals["output"] <= n * 80
                assert 0 <= replay["changed"] <= n
                assert 0 < totals["input"] <= (1024 - 80) * n
                assert 0 < totals["peak"] <= 8
                if (name, split) == ("dense", "dev"):
                    assert totals["raw_seconds"] is None
                else:
                    assert 0 < totals["raw_seconds"] <= totals["seconds"] < math.inf
                pair = group["pairs"][f"{arm}_vs_{arm}_raw"]["verified"]
                assert replay["verified"] == {
                    k: pair[k] for k in ("lost", "retained", "gained")
                }
                for view in ("raw", "rendered"):
                    diagnoses = replay[view]["diagnoses"]
                    assert sum(diagnoses.values()) == n
                    assert (
                        diagnoses.get("matched_evidence", 0) == totals[view]["verified"]
                    )
                    assert 0 <= totals[view]["verified"] <= totals[view]["exact"] <= n
                    assert totals[view]["invalid"] + totals[view]["verified"] <= n
                    for metric, count in totals[view].items():
                        assert replay[view][metric] == count
                        if split != "regression":
                            blocks = [
                                groups[f"{split}_{s}"] for s in ("squad", "hotpot")
                            ]
                            assert all(
                                block["n"] == n // 2 and block["families"] == n // 4
                                for block in blocks
                            )
                            assert (
                                sum(b["arms"][arm][view][metric] for b in blocks)
                                == count
                            )
        for group in groups.values():
            check_pairs(group)


def test_external_decisions_follow_frozen_criteria():
    reject = runpy.run_path(str(RESEARCH / "compare_independent.py"))[
        "rejection_reasons"
    ]
    data = read("results")
    for model in data["models"].values():
        assert model["rejected_by"] == reject(model["samples"])
    # Passing a descriptive screen would still require independent prospective work.
    assert data["default_changed"] is False


def test_published_quality_table_matches_named_controls():
    # Keep the two prompts distinct even when generated in a different order.
    table = (
        (RESEARCH / "independent-results.md")
        .read_text()
        .split("## Answer quality")[1]
        .split("###")[0]
    )
    lines = [line for line in table.splitlines() if line.startswith("|")]
    assert lines[0].endswith("| Default | JSON | Example |")
    expected = []
    for name, model in read("results")["models"].items():
        label = {"dense": "Qwen2.5", "packed": "Qwen3"}[name]
        for split in ("validation", "test", "regression"):
            sample = model["samples"][split]
            fields = [label, split, str(sample["n"])]
            for key in ARMS:
                arm = sample["arms"][key]
                after = arm["rendered"]
                fields.append(
                    f"{arm['raw']['verified']} → {after['verified']} / {after['exact']} / {after['invalid']}"
                )
            expected.append("| " + " | ".join(fields) + " |")
    assert lines[2:] == expected
