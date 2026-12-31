"""Collect the locked source-first study locally. No downloads or default changes."""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from rsi_prompts import Capture

from tensor_harness_lab import Harness, MLXStudent
from tensor_harness_lab.backend import generate_checked
from tensor_harness_lab.citation_format import render_citations
from tensor_harness_lab.evidence import load_evidence
from tensor_harness_lab.harness import answer_with_context
from tensor_harness_lab.storage import write_json

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "research/selection-lock.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def family(case):
    return case.family.split("-")[1] if case.source == "hotpot" else case.source


def schedule(cases, arms):
    """Rotate arms independently inside each split and task type."""

    def order(case):
        return hashlib.sha256(("selection-order-v1/" + case.id).encode()).digest()

    offsets = Counter()
    for case in sorted(cases, key=order):
        group = case.split, family(case)
        i = offsets[group] % len(arms)
        offsets[group] += 1
        yield case, arms[i:] + arms[:i]


def locked_study(root):
    lock = json.loads(LOCK.read_bytes())
    study = load_evidence(root / "cases.json")
    if study.summary() != lock["data"]:
        raise ValueError("Expected the frozen selection dataset")
    return lock, study


def predict(student, policy, question, docs):
    raw, context, actions, m = answer_with_context(
        student, policy, question, docs, include_final_tokens=True
    )
    if (
        actions
        or context != docs
        or m["calls"] != 1
        or m["input"] + policy.generation_cap > policy.budget
    ):
        raise ValueError("Unexpected context loss, action or budget")
    return raw, m


def collect(root, model, path, *, check_only):
    start = time.monotonic()
    lock, study = locked_study(root)
    for name, sha in lock["sha256"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Method changed in {name}")
    if sys.version.split()[0] != lock["python"] or any(
        version(k) != v for k, v in lock["packages"].items()
    ):
        raise ValueError("Use the locked Python and runtime versions")
    snapshot = lock["models"][model]
    settings = Harness(**lock["policy"])
    policies = {k: replace(settings, instruction=v) for k, v in lock["arms"].items()}
    student = MLXStudent(path, thinking=False, memory_mib=8192)
    if student.fingerprint() != snapshot["fingerprint"]:
        raise ValueError("Snapshot mismatch")
    inputs = []
    for case in study.cases:
        for policy in policies.values():
            capture = Capture(student)
            _, m = predict(capture, policy, case.question, dict(case.documents))
            inputs.append(m["input"])
    print(model, len(inputs), "intact prompts, maximum input", max(inputs), flush=True)
    if check_only:
        return

    out = root / model
    out.mkdir(mode=0o700)
    warm = student.prompt("Answer briefly.", "Name a fruit.")
    if len(warm) + 8 > settings.budget:
        raise ValueError("Warm-up exceeds window")
    w = generate_checked(student, warm, 8)
    if w.peak_gib is None or not 0 < w.peak_gib <= 8:
        raise ValueError("Warm-up memory")
    replies = {a: {} for a in policies}
    costs = {a: {} for a in policies}
    calls, tokens = 1, len(warm) + w.output_tokens
    for i, (case, arms) in enumerate(schedule(study.cases, list(policies)), 1):
        for arm in arms:
            if (
                calls >= 337
                or tokens + settings.budget > 345088
                or time.monotonic() - start >= 1800
            ):
                raise ValueError("Study budget exhausted")
            docs = dict(case.documents)
            t = time.monotonic()
            raw, m = predict(student, policies[arm], case.question, docs)
            before = time.monotonic() - t
            render_citations(raw, docs)
            seconds = time.monotonic() - t
            if (
                m["peak"] is None
                or not 0 < m["peak"] <= 8
                or m["output"] != m["final_output_tokens"]
            ):
                raise ValueError("Invalid study telemetry")
            calls += 1
            tokens += m["input"] + m["output"]
            replies[arm][case.id] = {
                "raw": raw,
                "context": docs,
                "generation_cap": settings.generation_cap,
                "final_output_tokens": m["output"],
            }
            costs[arm][case.id] = {
                k: m[k] for k in ("input", "output", "calls", "peak")
            } | {"raw_seconds": before, "seconds": seconds}
        if i % 12 == 0:
            print(
                model, i, "complete cases", calls, "calls", tokens, "tokens", flush=True
            )
    if (
        student.fingerprint(refresh=True) != snapshot["fingerprint"]
        or time.monotonic() - start >= 1800
    ):
        raise ValueError("Changed snapshot or exceeded deadline")
    for arm in policies:
        write_json(
            out / f"{model}-{arm}-replies.json",
            {"version": 1, "sha256": study.sha256, "replies": replies[arm]},
        )
        write_json(
            out / f"{model}-{arm}-costs.json",
            {"sha256": study.sha256, "model": model, "arm": arm, "rows": costs[arm]},
        )
    receipt = {
        "model": model,
        "lock": digest(LOCK),
        "files": {p.name: digest(p) for p in sorted(out.glob("*.json"))},
        "calls": calls,
        "tokens": tokens,
        "warmup_tokens": len(warm) + w.output_tokens,
        "wall_seconds": time.monotonic() - start,
    }
    write_json(out / "receipt.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=("dense", "packed"))
    parser.add_argument("snapshot", type=Path)
    parser.add_argument(
        "--collect",
        action="store_true",
        help="explicitly enable local inference in a new directory",
    )
    args = parser.parse_args()
    collect(args.root, args.model, args.snapshot, check_only=not args.collect)
