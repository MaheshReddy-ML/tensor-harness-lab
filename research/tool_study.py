"""Single-change, teacher-free history comparison on independent ReAct families."""

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from tensor_harness_lab import MLXStudent, episodes
from tensor_harness_lab.astra import verified
from tensor_harness_lab.backend import generate_checked
from tensor_harness_lab.pack import load_pack
from tensor_harness_lab.react import RepairPolicy, run_task
from tensor_harness_lab.storage import digest_json, read_regular_json, write_json

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "research/tool-lock.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def study(root):
    lock = json.loads(LOCK.read_bytes())
    path = root / "tasks.json"
    if sha(path) != lock["pack"]:
        raise ValueError("Unexpected task pack")
    pack = load_pack(path)
    policies = {k: RepairPolicy(**p) for k, p in lock["arms"].items()}
    if (
        pack.baseline != policies["adaptive"]
        or pack.candidate != policies["compact"]
        or pack.summary() != lock["summary"]
    ):
        raise ValueError("Wrong study controls or task counts")
    return lock, pack, policies


def schedule(pack, policies):
    arms = list(policies)
    for split in ("dev", "validation", "regression", "test"):
        for i, task in enumerate(pack.splits[split]):
            j = i % len(arms)
            for arm in arms[j:] + arms[:j]:
                yield split, task, arm


def check(row, task, policy, base):
    if (
        row["id"] != task.id
        or row["category"] != task.category
        or row["locality"] != task.locality
        or row["task_hash"] != digest_json([task.id, task.question, task.facts])
        or row["policy_hash"] != digest_json(asdict(policy))
        or row["checkpoint_hash"] != base
        or row["replay_from"]
        or row.get("assisted")
        or row["step_accuracy"] != episodes.step_accuracy(task, row)
        or row["verified"] != verified(row)
        or not 0 < len(row["steps"]) <= 8
        or not 0 < row["total_tokens"] <= 8192
        or row["peak_gib"] is None
        or not 0 < row["peak_gib"] <= 8
        or any(
            step["output_tokens"] > 128 or step["input_tokens"] + 128 > 2048
            for step in row["steps"]
        )
    ):
        raise ValueError("Invalid episode identity, effort, grading or memory")
    if row["retries"] != sum(r["error"] for r in row["steps"][:-1]):
        raise ValueError("Retry count does not match action history")


def collect(root, model, path):
    start = time.monotonic()
    lock, pack, policies = study(root)
    if any(sha(ROOT / p) != h for p, h in lock["sha256"].items()):
        raise ValueError("Method changed")
    if sys.version.split()[0] != lock["python"] or any(
        version(k) != v for k, v in lock["packages"].items()
    ):
        raise ValueError("Unexpected runtime")
    student = MLXStudent(path, thinking=False, memory_mib=8192)
    base = student.fingerprint()
    if base != lock["models"][model]["fingerprint"]:
        raise ValueError("Unexpected model")
    out = root / model
    out.mkdir(mode=0o700)
    warm = student.prompt("Reply briefly.", "Name a fruit.")
    if len(warm) + 8 > 512:
        raise ValueError("Unexpected warm-up size")
    result = generate_checked(student, warm, 8)
    if result.peak_gib is None or not 0 < result.peak_gib <= 8:
        raise ValueError("Warm-up memory")
    used = {"calls": 1, "tokens": len(warm) + result.output_tokens}
    receipt = {"lock": sha(LOCK), "model": model, "warmup": used.copy()}
    write_json(out / "start.json", receipt)
    hashes = []
    for i, (split, task, arm) in enumerate(schedule(pack, policies)):
        if (
            time.monotonic() - start >= 5400
            or used["calls"] + 8 > 3457
            or used["tokens"] + 8192 > 3539456
        ):
            raise ValueError("Study budget exhausted")
        row = run_task(
            student,
            task,
            policies[arm],
            trace=True,
            context_limit=pack.context,
            permissions=frozenset(pack.tools),
        )
        row["step_accuracy"] = episodes.step_accuracy(task, row)
        row["verified"] = verified(row)
        check(row, task, policies[arm], base)
        used["calls"] += len(row["steps"])
        used["tokens"] += row["total_tokens"]
        write_json(out / f"episode-{i:04}.json", row)
        hashes.append(digest_json(row))
        if (i + 1) % 36 == 0:
            print(model, split, i + 1, "episodes", used, flush=True)
    if student.fingerprint(refresh=True) != base or time.monotonic() - start >= 5400:
        raise ValueError("Changed snapshot or elapsed budget")
    write_json(
        out / "complete.json",
        receipt
        | {
            "used": used,
            "episodes": digest_json(hashes),
            "wall_seconds": time.monotonic() - start,
        },
    )


def read(root, model):
    lock, pack, policies = study(root)
    out = root / model
    receipt = read_regular_json(out / "complete.json", 16384)
    start = read_regular_json(out / "start.json", 16384)
    if (
        receipt["lock"] != sha(LOCK)
        or receipt["model"] != model
        or any(receipt[k] != v for k, v in start.items())
    ):
        raise ValueError("Wrong lock or capture")
    hashes = []
    groups = {split: {a: [] for a in policies} for split in pack.splits}
    used = receipt["warmup"].copy()
    if used["calls"] != 1 or not 0 < used["tokens"] <= 512:
        raise ValueError("Invalid warm-up")
    for i, (split, task, arm) in enumerate(schedule(pack, policies)):
        row = read_regular_json(out / f"episode-{i:04}.json", 1 << 20)
        check(row, task, policies[arm], lock["models"][model]["fingerprint"])
        used["calls"] += len(row["steps"])
        used["tokens"] += row["total_tokens"]
        hashes.append(digest_json(row))
        groups[split][arm].append(row)
    if (
        len(list(out.glob("episode-*.json"))) != len(hashes)
        or receipt["episodes"] != digest_json(hashes)
        or used != receipt["used"]
        or not 0 < receipt["wall_seconds"] <= 5400
    ):
        raise ValueError("Changed episodes or cost")
    return groups, receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", choices=("dense", "packed"))
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    collect(args.directory, args.model, args.snapshot)
