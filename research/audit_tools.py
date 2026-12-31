"""Audit the interrupted comparison without resuming or scoring partial splits."""

import argparse
import json
from pathlib import Path

from compare_tools import summarize
from tool_study import LOCK, check, read, schedule, sha, study

from tensor_harness_lab import repair_stats
from tensor_harness_lab.storage import digest_json, read_regular_json


def interrupted(root, pin):
    """Validate all recorded effort, but release only complete, matched splits."""
    lock, pack, policies = study(root)
    model = pin["model"]
    base = lock["models"][model]["fingerprint"]
    folder = root / model
    start = read_regular_json(folder / "start.json", 16384)
    order = list(schedule(pack, policies))
    count = pin["count"]
    if (
        (folder / "complete.json").exists()
        or (folder / "complete.json").is_symlink()
        or start["model"] != model
        or sha(LOCK) != start["lock"]
        or pin["lock"] != start["lock"]
        or digest_json(start) != pin["start"]
        or not 0 < count < len(order)
        or sorted(p.name for p in folder.glob("episode-*.json"))
        != [f"episode-{i:04}.json" for i in range(count)]
    ):
        raise ValueError("Wrong interrupted run or noncontiguous episode set")
    used = start["warmup"].copy()
    if used["calls"] != 1 or not 0 < used["tokens"] <= 512:
        raise ValueError("Invalid warm-up")
    hashes = []
    groups = {}
    for i, (name, task, arm) in enumerate(order[:count]):
        row = read_regular_json(folder / f"episode-{i:04}.json", 1 << 20)
        check(row, task, policies[arm], base)
        repair_stats._validate(row)
        hashes.append(digest_json(row))
        used["calls"] += len(row["steps"])
        used["tokens"] += row["total_tokens"]
        groups.setdefault(name, {}).setdefault(arm, []).append(row)
    if digest_json(hashes) != pin["digest"]:
        raise ValueError("Interrupted capture differs from its recorded digest")
    missing = {split for split, _, _ in order[count:]}
    for split in missing:
        groups.pop(split, None)
    summary = summarize(groups)
    return {
        "complete": False,
        "rejected": True,
        "recorded": count,
        "planned": len(order),
        "used": used,
        "excluded_splits": sorted(missing),
        "splits": summary["splits"],
    }


def audit(root):
    pin = json.loads(LOCK.with_name("tool-partial.json").read_bytes())
    dense = interrupted(root, pin)
    groups, receipt = read(root, "packed")
    packed = summarize(groups) | {"complete": True, "receipt": receipt}
    return {"dense": dense, "packed": packed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
