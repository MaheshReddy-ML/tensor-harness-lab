"""Check development readiness and export only aggregate, sealed observations."""

import argparse
import json
from pathlib import Path

from audit_rsi import collect
from rsi_prompts import compare_prompts

from tensor_harness_lab.backend import MLXStudent, file_digest
from tensor_harness_lab.rsi.experiment import prepare, provenance
from tensor_harness_lab.rsi.policy import Context, Limits
from tensor_harness_lab.storage import digest_json

ROOT = Path(__file__).resolve().parent


def ready(probes, lock):
    """Decide once on all seeds, without selecting a candidate or looking at test."""
    if probes.keys() != lock["seeds"].keys():
        raise ValueError("Missing development probe")
    for seed, pin in lock["seeds"].items():
        p = probes[seed]
        n = pin["data"]["cases"]["dev"]
        if (
            p["module"] != Context.version
            or p["fingerprint"] != lock["model"]["fingerprint"]
            or p["sha256"] != pin["data"]["sha256"]
            or p["development"] != n
            or p["used"]["calls"] != 2 * n
            or set(p["candidates"]) != set(Context.candidates)
            or set(p["controls"] or {}) != set(Context.controls)
            or any(c["n"] != n or c["calls"] != n for c in p["controls"].values())
        ):
            raise ValueError("Unexpected development probe")
        if sum(r["changed"] >= 2 for r in p["candidates"].values()) < 2:
            raise ValueError("Too few settings change development inputs")
    for policy in Context.controls:
        if not any(p["controls"][policy]["verified"] > 0 for p in probes.values()):
            raise ValueError("No verified development successes for a fixed control")


def inspect(directory, *, preflight=False):
    lock = json.loads((ROOT / "pressure-lock.json").read_bytes())
    if any(
        file_digest(ROOT / name) != digest for name, digest in lock["sha256"].items()
    ):
        raise ValueError("The study files differ from their lock")
    if preflight and provenance() != lock["runtime"]:
        raise ValueError("Use the locked runtime for inference")
    blocks = {}
    for seed, pin in lock["seeds"].items():
        blocks[seed], plan = prepare(
            directory / f"cases-{seed}.json", Limits(), int(seed), Context()
        )
        if digest_json(plan) != pin["plan_digest"] or plan["data"] != pin["data"]:
            raise ValueError("Unexpected data or split plan")
    return lock, blocks


def read_probes(directory, lock):
    probes = {
        s: json.loads((directory / f"probe-{s}.json").read_bytes())
        for s in lock["seeds"]
    }
    ready(probes, lock)
    return probes


def export(directory, *, model=None):
    lock, blocks = inspect(directory)
    probes = read_probes(directory, lock)
    runs = collect(directory, lock)
    evidence = {"probes": probes, "runs": runs}
    if model is None:
        return evidence
    student = MLXStudent(model, thinking=False, memory_mib=8192)
    if student.fingerprint() != lock["model"]["fingerprint"]:
        raise ValueError("Wrong tokenizer snapshot")
    evidence["changed"] = {
        seed: {
            block: compare_prompts(student, blocks[seed][block], arms)
            for block, arms in run["records"].items()
        }
        for seed, run in runs.items()
    }
    if student.fingerprint(refresh=True) != lock["model"]["fingerprint"]:
        raise ValueError("Snapshot changed during input audit")
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--check-probes", action="store_true")
    mode.add_argument("--export", type=Path, metavar="MODEL")
    args = parser.parse_args()
    if args.preflight or args.check_probes:
        lock, _ = inspect(args.directory, preflight=True)
        if args.check_probes:
            read_probes(args.directory, lock)
        print(
            "Development controls passed."
            if args.check_probes
            else "Plans and runtime match."
        )
    elif args.export:
        print(
            json.dumps(
                export(args.directory, model=args.export), indent=2, allow_nan=False
            )
        )
    else:
        saved = json.loads((ROOT / "pressure-results.json").read_bytes())
        del saved["changed"]
        if saved != export(args.directory):
            raise SystemExit("Private journals differ from published aggregates")
        print("Matched the development probes and all sealed run aggregates.")
