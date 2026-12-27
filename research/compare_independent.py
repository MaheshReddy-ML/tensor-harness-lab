"""Recompute aggregate paired checks from private, local captures of the locked study."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from tensor_harness_lab.citation_format import render_citations
from tensor_harness_lab.evidence import load_evidence, replay_evidence
from tensor_harness_lab.harness import check_citations, parse_object

ARMS = ("default", "instruction", "shape")
MODELS = ("dense", "packed")


def pair(families, old, new):
    """Compare paired answers and run a descriptive sign test over family totals."""
    effects = Counter()
    gained = lost = retained = 0
    for family, before, after in zip(families, old, new, strict=True):
        retained += before and after
        gained += after and not before
        lost += before and not after
        effects[family] += int(after) - int(before)
    pos = sum(x > 0 for x in effects.values())
    neg = sum(x < 0 for x in effects.values())
    n = pos + neg
    tail = sum(math.comb(n, i) for i in range(min(pos, neg) + 1))
    return {
        "retained": retained,
        "gained": gained,
        "lost": lost,
        "positive": pos,
        "negative": neg,
        "tied": len(effects) - n,
        "p": min(1.0, 2 * tail / 2**n),
    }


def grade(case, reply, context):
    value = (parse_object(reply) or {}).get("answer")
    return {
        "exact": type(value) in (str, int)
        and str(value).strip() == case.label.answer.strip(),
        "verified": case.label.check(reply, context) == "matched_evidence",
        "invalid": check_citations(reply, tuple(context)) != "visible_ids",
    }


def read_capture(root, study, model, arm):
    stem = root / f"{model}-{arm}"
    saved = json.loads(Path(f"{stem}-replies.json").read_bytes())
    counts = replay_evidence(study, saved)["splits"]
    cost = json.loads(Path(f"{stem}-costs.json").read_bytes())
    if (
        cost["sha256"] != study.sha256
        or cost["model"] != model
        or cost["arm"] != arm
        or cost["rows"].keys() != saved["replies"].keys()
    ):
        raise ValueError("Cost file does not match capture")
    rows = {}
    for case in study.cases:
        data = saved["replies"][case.id]
        raw, ctx = data["raw"], data["context"]
        m = cost["rows"][case.id]
        sec, before = m["seconds"], m["raw_seconds"]
        if (
            ctx != case.documents
            or data["generation_cap"] != 80
            or not 0 < sec < math.inf
            or not 0 < m["peak"] <= 8
            or m["calls"] != 1
            or not 0 < m["input"] <= 944
            or m["output"] != data["final_output_tokens"]
        ):
            raise ValueError("Invalid context, effort or memory")
        if before is None:
            if (model, case.split) != ("dense", "dev"):
                raise ValueError("Missing raw latency")
        elif not 0 < before <= sec:
            raise ValueError("Invalid raw latency")
        rows[case.id] = (
            grade(case, raw, ctx),
            grade(case, render_citations(raw, ctx), ctx),
            m,
        )
    return rows, counts


def group(cases, records):
    families = [row.family for row in cases]
    views, totals = {}, {}
    for arm in ARMS:
        raw, rendered, effort = zip(
            *(records[arm][row.id] for row in cases), strict=True
        )
        views[arm] = rendered
        views[f"{arm}_raw"] = raw
        seconds = sum(r["seconds"] for r in effort)
        before = [r["raw_seconds"] for r in effort]
        totals[arm] = {
            "raw": {k: sum(r[k] for r in raw) for k in raw[0]},
            "rendered": {k: sum(r[k] for r in rendered) for k in rendered[0]},
            "input": sum(r["input"] for r in effort),
            "output": sum(r["output"] for r in effort),
            "calls": sum(r["calls"] for r in effort),
            "peak": max(r["peak"] for r in effort),
            "seconds": seconds,
            "raw_seconds": None if None in before else sum(before),
        }
    comparisons = {}
    for candidate, baseline in (
        ("shape", "default"),
        ("shape", "instruction"),
        ("instruction", "default"),
        *((a, f"{a}_raw") for a in ARMS),
    ):
        comparisons[f"{candidate}_vs_{baseline}"] = {
            metric: pair(
                families,
                [r[metric] for r in views[baseline]],
                [r[metric] for r in views[candidate]],
            )
            for metric in ("verified", "exact", "invalid")
        }
    return {
        "n": len(cases),
        "families": len(set(families)),
        "arms": totals,
        "pairs": comparisons,
    }


def rejection_reasons(samples):
    """A single loss vetoes a prompt even when the total improves."""
    failures = {"shape": [], "instruction": [], "render": []}
    for name, sample in samples.items():
        if name.startswith("dev"):
            continue
        for comparison, metrics in sample["pairs"].items():
            candidate, reference = comparison.split("_vs_")
            render = reference.endswith("_raw")
            arm = sample["arms"][candidate]
            base = sample["arms"][reference.removesuffix("_raw")]
            elapsed = base["raw_seconds"] if render else base["seconds"]
            delta = metrics["verified"]["gained"] - metrics["verified"]["lost"]
            checks = {
                "verified gain": name in ("validation", "test") and delta <= 0,
                "verified loss": metrics["verified"]["lost"] > 0,
                "exact loss": metrics["exact"]["lost"] > 0,
                "new invalid": metrics["invalid"]["gained"] > 0,
                "tokens": arm["input"] + arm["output"]
                > (1 if render else 1.25) * (base["input"] + base["output"]),
                "time": arm["seconds"] > 1.25 * elapsed,
            }
            causes = [key for key, failed in checks.items() if failed]
            if causes:
                failures["render" if render else candidate].append(
                    [name, comparison, causes]
                )
    return failures


def analyze(root):
    study = load_evidence(root / "cases.json")
    lock = json.loads(Path(__file__).with_name("independent-lock.json").read_bytes())
    if study.summary() != lock["data"]:
        raise ValueError("Expected the frozen study")
    results = {}
    for model in MODELS:
        records, replay, samples = {}, {}, {}
        for arm in ARMS:
            records[arm], replay[arm] = read_capture(root, study, model, arm)
        for split in study.summary()["cases"]:
            cases = [r for r in study.cases if r.split == split]
            samples[split] = group(cases, records)
            if split != "regression":
                for source in ("squad", "hotpot"):
                    samples[f"{split}_{source}"] = group(
                        [r for r in cases if r.source == source], records
                    )
            for arm in ARMS:
                for version in ("raw", "rendered"):
                    for key, value in samples[split]["arms"][arm][version].items():
                        if replay[arm][split][version][key] != value:
                            raise ValueError("Batch and individual grades diverge")
        results[model] = {
            "samples": samples,
            "replay": replay,
            "rejected_by": rejection_reasons(samples),
        }
    return {"sha256": study.sha256, "models": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(
        json.dumps(
            analyze(parser.parse_args().directory), sort_keys=True, allow_nan=False
        )
    )
