"""Recompute paired selection and response measurements from the private captures."""

import argparse
import json
from pathlib import Path

from compare_independent import pair, read_capture
from selection_study import LOCK, digest, family, locked_study

from tensor_harness_lab.citation_format import render_citations
from tensor_harness_lab.evidence import replay_evidence, source_selection
from tensor_harness_lab.storage import strict_json


def source_first(raw):
    try:
        obj = strict_json(raw)
    except ValueError:
        return False
    return isinstance(obj, dict) and "answer" in obj and next(iter(obj)) == "citations"


def measure(root, study, model, arm):
    saved = json.loads((root / f"{model}-{arm}-replies.json").read_bytes())
    summary = replay_evidence(study, saved, sources=True)["splits"]
    records, _ = read_capture(root, study, model, arm)
    for c in study.cases:
        reply = saved["replies"][c.id]
        raw, context = reply["raw"], reply["context"]
        before, after, cost = records[c.id]
        if cost["raw_seconds"] is None:
            raise ValueError("Missing latency")
        for scores, text in ((before, raw), (after, render_citations(raw, context))):
            scores.update(
                source_selection(c.label, text, context),
                citations_first=source_first(text),
            )
            if scores["verified"] and not scores["complete"]:
                raise ValueError("Verification requires complete source support")
    for split, rows in summary.items():
        for i, name in enumerate(("raw", "rendered")):
            counts = rows[name]
            for k, v in counts["sources"].items():
                if v != sum(
                    records[c.id][i][k] for c in study.cases if c.split == split
                ):
                    raise ValueError("Source counts disagree with offline replay")
    return records


def vetoes(name, trial, base, paired):
    required = name in ("validation", "test")
    reasons = []
    for view in ("raw", "rendered"):
        p = paired[view]
        if required and p["verified"]["gained"] <= p["verified"]["lost"]:
            reasons.append(view + " no verified gain")
        for k in ("verified", "exact", "complete"):
            if p[k]["lost"]:
                reasons.append(view + " lost " + k)
        for k in ("invalid", "extra"):
            if p[k]["gained"]:
                reasons.append(view + " new " + k)
    for k in ("tokens", "seconds", "peak"):
        if trial[k] > 1.25 * base[k]:
            reasons.append(k)
    return reasons


def compare(name, cases, records):
    families = [c.family for c in cases]
    totals, rows = {}, {}
    for arm, values in records.items():
        raw, rendered, cost = zip(*(values[c.id] for c in cases), strict=True)
        rows[arm] = {"raw": raw, "rendered": rendered}
        totals[arm] = {
            "tokens": sum(m["input"] + m["output"] for m in cost),
            "seconds": sum(m["seconds"] for m in cost),
            "peak": max(m["peak"] for m in cost),
        }
        for view, grades in rows[arm].items():
            totals[arm][view] = {k: sum(r[k] for r in grades) for k in grades[0]}
    pairs = {}
    for arm, control in rows.items():
        if arm == "source_first":
            continue
        p = {}
        for view, baseline in control.items():
            p[view] = {}
            for metric in ("verified", "exact", "invalid", "complete", "extra"):
                effect = pair(
                    families,
                    [r[metric] for r in baseline],
                    [r[metric] for r in rows["source_first"][view]],
                )
                p[view][metric] = (
                    effect
                    if metric == "verified"
                    else {k: effect[k] for k in ("gained", "lost")}
                )
        if name != "dev":
            p["vetoes"] = vetoes(name, totals["source_first"], totals[arm], p)
        pairs[arm] = p
    return {
        "n": len(cases),
        "families": len(set(families)),
        "arms": totals,
        "pairs": pairs,
    }


def analyze(root):
    lock, study = locked_study(root)
    groups = {}
    for case in study.cases:
        groups.setdefault(case.split, []).append(case)
        if case.split != "dev":
            groups.setdefault(case.split + "-" + family(case), []).append(case)
    result = {}
    for model in lock["models"]:
        folder = root / model
        receipt = json.loads((folder / "receipt.json").read_bytes())
        files = {p.name: digest(p) for p in folder.glob(f"{model}-*.json")}
        if (
            receipt["model"] != model
            or receipt["lock"] != digest(LOCK)
            or files != receipt["files"]
            or len(files) != 8
        ):
            raise ValueError("Wrong model, lock or changed capture")
        records = {arm: measure(folder, study, model, arm) for arm in lock["arms"]}
        samples = {k: compare(k, cases, records) for k, cases in groups.items()}
        total = sum(
            samples[k]["arms"][arm]["tokens"]
            for k in ("dev", "validation", "test", "regression")
            for arm in records
        )
        if not (
            receipt["calls"] == 1 + len(records) * len(study.cases) == 337
            and 0 < receipt["warmup_tokens"] <= 1024
            and total + receipt["warmup_tokens"] == receipt["tokens"] <= 345088
            and 0 < receipt["wall_seconds"] <= 1800
        ):
            raise ValueError("Study totals outside the frozen limits")
        rejected = any(
            p["vetoes"]
            for n, s in samples.items()
            if n != "dev"
            for p in s["pairs"].values()
        )
        result[model] = {"samples": samples, "receipt": receipt, "rejected": rejected}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(analyze(parser.parse_args().root), indent=2, allow_nan=False))
