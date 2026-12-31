"""Verify the two installed pack runs and compute paired, aggregate evidence."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from compare_independent import pair
from tool_study import check

from tensor_harness_lab import repair_stats
from tensor_harness_lab.astra import _load
from tensor_harness_lab.pack import load_pack, pack_check
from tensor_harness_lab.storage import digest_json

ROOT = Path(__file__).resolve().parent


def audit_run(path, pack, model, runtime):
    manifest = _load(path / "pack.json")
    if (
        manifest["checkpoint"] != model["fingerprint"]
        or manifest["runtime"] != runtime
        or manifest["pack"] != digest_json(asdict(pack))
        or manifest["cases"] != pack.summary()["cases"]
        or manifest["adapter"] != "tensor_harness_lab.backend.MLXStudent"
    ):
        raise ValueError("Unexpected model, runtime or task pack")
    outcome = pack_check(path)
    if outcome["fixture"] or outcome["missing"]:
        raise ValueError("Incomplete study or fixture")
    index = 0
    diagnostics = {}
    for name in manifest["cases"]:
        control, trial = [], []
        for i, task in enumerate(pack.splits[name]):
            arms = ((control, pack.baseline), (trial, pack.candidate))
            for rows, policy in arms if i % 2 == 0 else reversed(arms):
                row = _load(path / f"episode-{index:04}.json")["row"]
                check(row, task, policy, manifest["checkpoint"])
                rows.append(row)
                index += 1
        diagnostics[name] = {
            "paired_increases": repair_stats.paired_regressions(trial, control),
            "timeouts": [
                sum(r["status"] == "timeout" for r in arm) for arm in (control, trial)
            ],
            "verified": pair(
                [r["category"] for r in control],
                [r["verified"] for r in control],
                [r["verified"] for r in trial],
            ),
        }
    return {
        "decision": outcome,
        "diagnostics": diagnostics,
        "receipt": _load(path / "complete.json"),
    }


def audit(folder):
    lock = json.loads((ROOT / "precondition-lock.json").read_bytes())
    pack = load_pack(folder / "tasks.json")
    if digest_json(asdict(pack)) != lock["pack"]:
        raise ValueError("Unexpected pack")
    return {
        name: audit_run(folder / name, pack, model, lock["runtime"])
        for name, model in lock["models"].items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2, allow_nan=False))
