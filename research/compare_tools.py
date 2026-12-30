"""Audit paired ReAct behavior from sealed episodes without printing case details."""

import argparse
import json
from pathlib import Path

from compare_independent import pair
from tool_study import read, study

from tensor_harness_lab import repair_stats
from tensor_harness_lab.astra import verified


def repeated_errors(row):
    """Count adjacent rejections with identical parsed tool and argument tuples."""
    return sum(
        new["error"]
        and old["error"]
        and new["action"] in ("lookup", "calculate")
        and (old["action"], old["arguments"]) == (new["action"], new["arguments"])
        for old, new in zip(row["steps"], row["steps"][1:], strict=False)
    )


def totals(rows):
    summary = repair_stats.summarize(rows)
    names = (
        "n",
        "exact",
        "verified",
        "completed",
        "grounded",
        "attempted_actions",
        "raw_invalid",
        "invalid_rate",
        "rejected_calls",
        "executed_invalid",
        "retries",
        "total_tokens",
        "seconds",
        "peak_gib",
    )
    return {k: summary[k] for k in names} | {
        "repeated_rejections": sum(map(repeated_errors, rows)),
        "timeouts": sum(row["status"] == "timeout" for row in rows),
        "families": {
            cat: sum(verified(r) for r in rows if r["category"] == cat)
            for cat in sorted({r["category"] for r in rows})
        },
    }


def contrast(candidate, control, regression):
    flags = repair_stats.failures(candidate, control, regression=regression)
    reliability = repair_stats.paired_regressions(candidate, control)
    flags.extend(
        "case increase in " + key for key, value in reliability.items() if value
    )
    if max(r["peak_gib"] for r in candidate) > 1.25 * max(
        r["peak_gib"] for r in control
    ):
        flags.append("peak memory")
    if sum(map(repeated_errors, candidate)) > sum(map(repeated_errors, control)):
        flags.append("repeated rejections")
    pairs = repair_stats._pairs(candidate, control)
    family = [a["category"] for a, _ in pairs]
    return {
        "vetoes": flags,
        "reliability": reliability,
        "verified": pair(
            family, [verified(b) for _, b in pairs], [verified(a) for a, _ in pairs]
        ),
        "exact": pair(
            family, [b["exact"] for _, b in pairs], [a["exact"] for a, _ in pairs]
        ),
        "different_prompts": sum(
            [s["prompt_hash"] for s in a["steps"]]
            != [s["prompt_hash"] for s in b["steps"]]
            for a, b in pairs
        ),
    }


def summarize(groups):
    results = {}
    rejected = False
    for name, arms in groups.items():
        scores = {arm: totals(rows) for arm, rows in arms.items()}
        comparisons = {
            arm: contrast(arms["compact"], rows, name == "regression")
            for arm, rows in arms.items()
            if arm != "compact"
        }
        if any(c["vetoes"] for c in comparisons.values()):
            rejected = True
        results[name] = {"scores": scores, "comparisons": comparisons}
    return {"splits": results, "rejected": rejected}


def analyze(root):
    lock, _, _ = study(root)
    results = {}
    for model in lock["models"]:
        groups, receipt = read(root, model)
        results[model] = summarize(groups) | {"receipt": receipt}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(analyze(parser.parse_args().root), indent=2, allow_nan=False))
