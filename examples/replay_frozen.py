"""Read-only verification and reaggregation of the adjacent research archive."""

import argparse
import json
import subprocess
from pathlib import Path


def checked_manifest(base, file):
    subprocess.run(
        ["shasum", "-a", "256", "-c", str(file)],
        cwd=base,
        stdout=subprocess.DEVNULL,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    root = args.project.resolve()
    phase = root / "phase3_joint_wsp_context"
    final = phase / "final_refinement"
    checked_manifest(phase, final / "historical.sha256")
    checked_manifest(final, final / "freeze.sha256")
    checked_manifest(final, final / "final_data.sha256")
    original = json.loads((phase / "runs/validation_analysis.json").read_text())
    assert not original["promote_final"]
    recorded = json.loads((final / "runs/final_summary.json").read_text())
    maps = {}
    for arm, result in recorded["arms"].items():
        rows = [
            json.loads(line)
            for line in (final / "runs" / f"final_{arm}.jsonl").read_text().splitlines()
        ]
        by_id = {row["id"]: row for row in rows}
        assert len(rows) == len(by_id) == result["n"] == 96
        assert sum(row["correct"] for row in rows) == result["correct"]
        assert sum(row["grounded"] for row in rows) == result["grounded"]
        maps[arm] = by_id
    reference = maps["original"]
    for vector in maps.values():
        assert reference.keys() == vector.keys()
        assert all(
            reference[key]["input_tokens"] == r["input_tokens"]
            and reference[key]["budget"] == r["budget"]
            for key, r in vector.items()
        )
    assert all(
        reference[key]["correct"] == r["correct"] for key, r in maps["targeted"].items()
    )
    source = root / "weight_space/reproduction/mit_exp8/exact_release/summary.json"
    mit = json.loads(source.read_text())["arms"]
    context = json.loads(
        (root / "nvidia_context_management/runs/summary.json").read_text()
    )["budgets"]
    print(
        json.dumps(
            {
                "phase1_archived_math500": {
                    k: v["math500_archive_reaggregation"]["ok"] for k, v in mit.items()
                },
                "phase2_exact": {
                    k: {arm: r["correct"] for arm, r in v["arms"].items()}
                    for k, v in context.items()
                },
                "phase3_pilot_gate": original["promote_final"],
                "phase3_final_exact": {
                    k: v["correct"] for k, v in recorded["arms"].items()
                },
                "phase3_primary": recorded["targeted_minus"]["original"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
