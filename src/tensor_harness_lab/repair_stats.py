"""Paired descriptive repair statistics and prespecified screening rules."""

import math
from collections import Counter
from sys import float_info

from . import episodes
from .astra import verified

MAX_COST_RATIO = 1.25
_COUNTS = (
    "attempted_actions",
    "raw_invalid",
    "rejected_calls",
    "executed_invalid",
    "retries",
)
_QUALITY = ("exact", "grounded", "completed", "verified")


def _measurement(value: object, limit: float = float_info.max) -> bool:
    return (type(value) is float or type(value) is int) and 0 <= value <= limit


def _validate(row: dict) -> None:
    if (
        any(
            type(row.get(key)) is not int or row[key] < 0
            for key in (
                *_COUNTS,
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "invalid_calls",
            )
        )
        or any(
            type(row.get(key)) is not bool
            for key in (
                "exact",
                "grounded",
                "completed",
                "first_pass",
                "locality",
                "tool_dependent",
            )
        )
        or row["total_tokens"] != row["input_tokens"] + row["output_tokens"]
        or row["raw_invalid"] != row["invalid_calls"]
        or row["attempted_actions"] != len(row["steps"])
        or row["raw_invalid"] != sum(s["error"] for s in row["steps"])
        or row["rejected_calls"] + row["executed_invalid"] > row["raw_invalid"]
        or row["retries"] > row["raw_invalid"]
        or not _measurement(row.get("seconds"))
        or any(not _measurement(s.get("seconds")) for s in row["steps"])
        or (row["peak_gib"] is not None and not _measurement(row["peak_gib"]))
        or any(
            row.get(k) is not None and not _measurement(row[k], 1)
            for k in (
                "step_accuracy",
                "tool_accuracy",
                "evidence_recall",
                "context_retention",
            )
        )
        or "step_accuracy" not in row
        or not row.get("task_hash")
    ):
        raise ValueError("Invalid repair telemetry")


def summarize(rows: list[dict]) -> dict:
    """Pool invalid attempts across all generations, including malformed finishes."""
    for row in rows:
        _validate(row)
    summary = episodes.summarize(rows)
    for key in _COUNTS:
        summary[key] = sum(r[key] for r in rows)
    n = summary["attempted_actions"]
    summary["invalid_rate"] = summary["raw_invalid"] / n if n else None
    steps = [s for r in rows for s in r["steps"]]
    if steps and all("failure_detail" in s for s in steps):
        summary["failure_details"] = dict(
            Counter(s["failure_detail"] for s in steps if s["error"])
        )
        summary["invalid_at_cap"] = sum(
            s["error"] and s["output_at_cap"] for s in steps
        )
    summary["verified"] = sum(map(verified, rows))
    summary["first_pass"] = sum(r["first_pass"] for r in rows)
    summary["first_pass_rate"] = summary["first_pass"] / len(rows)
    # Reconstructed prefix costs count for the policy budget, not fresh inference.
    summary["inference_seconds"] = sum(
        s["seconds"] for r in rows for s in r["steps"][r.get("replay_from", 0) :]
    )
    if not all(math.isfinite(summary[k]) for k in ("seconds", "inference_seconds")):
        raise ValueError("Invalid aggregate latency")
    tools = [
        s for r in rows for s in r["steps"] if s["action"] in ("lookup", "calculate")
    ]
    summary["argument_validity_n"] = len(tools)
    summary["argument_validity"] = (
        sum(not s["error"] for s in tools) / len(tools) if tools else None
    )
    return summary


def _pairs(candidate: list[dict], baseline: list[dict]) -> list[tuple[dict, dict]]:
    """Validate task identity, allowing shuffled rows but no duplicate pairs."""
    old = {r["id"]: r for r in baseline}
    if (
        not old
        or len(old) != len(baseline)
        or len(old) != len(candidate)
        or set(old) != {r["id"] for r in candidate}
    ):
        raise ValueError("Expected nonempty matching unique task IDs")
    pairs = [(r, old[r["id"]]) for r in candidate]
    if any(
        a[k] != b[k]
        for a, b in pairs
        for k in ("task_hash", "category", "tool_dependent", "locality")
    ):
        raise ValueError("Task content or role changed between arms")
    return pairs


def paired_regressions(candidate: list[dict], baseline: list[dict]) -> dict[str, int]:
    """Count case-level reliability losses in validated, matched episodes."""
    pairs = _pairs(candidate, baseline)
    return {
        "invalid": sum(new["raw_invalid"] > old["raw_invalid"] for new, old in pairs),
        "retries": sum(new["retries"] > old["retries"] for new, old in pairs),
        "timeouts": sum(
            new["status"] == "timeout" and old["status"] != "timeout"
            for new, old in pairs
        ),
    }


def _contrast(candidate: list[dict], baseline: list[dict]) -> dict:
    pairs = _pairs(candidate, baseline)
    result = episodes.compare(candidate, baseline)
    wins, losses = result["wins"], result["losses"]
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    result["p"] = min(1.0, (2 * tail) / (1 << n))
    result["gains"] = [a["id"] for a, b in pairs if a["exact"] and not b["exact"]]
    return result


def compare(candidate: list[dict], baseline: list[dict]) -> dict:
    """Exact two-sided McNemar p and paired Hoeffding CI, exploratory across arms."""
    before, after = summarize(baseline), summarize(candidate)
    result = _contrast(candidate, baseline)
    result["verified"] = _contrast(
        [dict(row, exact=verified(row)) for row in candidate],
        [dict(row, exact=verified(row)) for row in baseline],
    )
    result["changes"] = {
        key: after[key] - before[key]
        for key in (
            "first_pass",
            "verified",
            "completed",
            "raw_invalid",
            "retries",
            "total_tokens",
            "seconds",
        )
    }
    return result


def pareto(arms: dict[str, list[dict]]) -> list[str]:
    """Maximize exact answers while minimizing token use, time and invalid rate."""
    if not arms:
        return []
    reference = next(iter(arms.values()))
    scores = {}
    for name, rows in arms.items():
        _pairs(rows, reference)
        s = summarize(rows)
        if s["invalid_rate"] is not None:
            scores[name] = (
                -s["exact"],
                s["total_tokens"],
                s["seconds"],
                s["invalid_rate"],
            )
    return [
        name
        for name, x in scores.items()
        if not any(
            y != x and all(a <= b for a, b in zip(y, x, strict=True))
            for y in scores.values()
        )
    ]


def failures(
    candidate: list[dict],
    baseline: list[dict],
    *,
    regression: bool = False,
    weight: bool = False,
) -> list[str]:
    """Only unassisted, complete paired rollouts can promote a candidate."""
    pairs = _pairs(candidate, baseline)
    new, old = summarize(candidate), summarize(baseline)
    if any(r.get("assisted") or r.get("replay_from") for r in (*candidate, *baseline)):
        return ["diagnostic or assisted evidence"]
    if any(s["invalid_rate"] is None for s in (new, old)):
        return ["missing attempts"]
    failed = []
    for field in _QUALITY:
        if any(
            (verified(b) and not verified(a))
            if field == "verified"
            else (b[field] and not a[field])
            for a, b in pairs
        ):
            failed.append(f"{field} loss")
    if new["executed_invalid"]:
        failed.append("invalid call executed")
    if new["raw_invalid"] > old["raw_invalid"]:
        failed.append("more raw invalid actions")
    for key in ("invalid_rate", "retries"):
        if new[key] > old[key] or (
            not regression and not weight and old[key] > 0 and new[key] == old[key]
        ):
            failed.append(f"{key} threshold")
    for key in ("seconds", "total_tokens"):
        if new[key] > MAX_COST_RATIO * old[key]:
            failed.append(f"{key} limit")
    if not regression and new["verified"] <= old["verified"]:
        failed.append("no verified gain over control")
    return failed
