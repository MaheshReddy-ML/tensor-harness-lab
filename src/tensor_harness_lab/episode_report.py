"""Read-only comparisons of two complete, independent ReAct arms."""

from collections import Counter

from . import repair_stats
from .astra import verified


def _diagnostics(row: dict) -> set[str]:
    """Count each observable symptom at most once per episode."""
    labels = set()
    observed = False
    for step in row["steps"]:
        if step["error"]:
            labels.add("invalid_generation")
            if step.get("failure_detail") in ("invalid_json", "invalid_encoding"):
                labels.add("parse_error")
            if step.get("error_kind") == "tool":
                labels.add("invalid_tool")
            if step.get("error_kind") in ("arguments", "unknown_key"):
                labels.add("incorrect_arguments")
        elif step["action"] in ("lookup", "calculate"):
            observed = True
        if step.get("context_removed"):
            labels.add("context_loss")
        if step.get("repeated"):
            labels.add("repetition")
    if row.get("premature") or (
        row.get("evidence_recall") is not None and row["evidence_recall"] < 1
    ):
        labels.add("missing_evidence")
    if row.get("premature") or not row["completed"]:
        labels.add("premature_termination")
    if row["completed"] and not row["exact"]:
        labels.add("incorrect_answer")
        if observed:
            labels.add("check_observation")
    if row["exact"] and not verified(row):
        labels.add("verification_failure")
    return labels


def _arm(rows: list[dict]) -> dict:
    stats = repair_stats.summarize(rows)
    # Do not copy categories, arbitrary error details or nested comparison IDs.
    arm = {
        k: stats[k]
        for k in (
            "n",
            "exact",
            "grounded",
            "verified",
            "completed",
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
    }
    for metric, denominator in (
        ("tokens", "verified"),
        ("seconds", "verified"),
        ("tokens", "completed"),
    ):
        value = arm["total_tokens" if metric == "tokens" else metric]
        count = arm[denominator]
        arm[f"{metric}_per_{denominator}"] = value / count if count else None
    counts = Counter(k for r in rows for k in _diagnostics(r))
    arm["diagnostics"] = dict(sorted(counts.items()))
    return arm


def paired_report(
    baseline: list[dict], candidate: list[dict], *, development: bool = False
) -> dict:
    """Project a single matched split. Only trusted development runs may opt into IDs."""
    if type(development) is not bool:
        raise ValueError("Expected a boolean development flag")
    try:
        pairs = repair_stats._pairs(candidate, baseline)
        report: dict = {"baseline": _arm(baseline), "candidate": _arm(candidate)}
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed episode trace") from exc
    if any(r.get("assisted") or r.get("replay_from") for pair in pairs for r in pair):
        raise ValueError(
            "Expected independent episodes without assisted or replayed steps"
        )
    for name, score in (("exact", lambda row: row["exact"]), ("verified", verified)):
        retained = sum(score(old) and score(new) for new, old in pairs)
        report[name] = {
            "retained": retained,
            "gained": report["candidate"][name] - retained,
            "lost": report["baseline"][name] - retained,
        }
    if development:
        report["cases"] = [
            {
                "id": old["id"],
                "exact": int(new["exact"]) - int(old["exact"]),
                "verified": int(verified(new)) - int(verified(old)),
                "baseline": sorted(_diagnostics(old)),
                "candidate": sorted(_diagnostics(new)),
            }
            for new, old in pairs
            if old["exact"] != new["exact"] or verified(old) != verified(new)
        ]
    return report


def _cell(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def render_markdown(report: dict) -> str:
    """Render only fields from paired_report for a terminal or Markdown file."""
    lines = ["| Metric | Baseline | Candidate |", "| --- | ---: | ---: |"]
    before, after = report["baseline"], report["candidate"]
    for key in before:
        if key != "diagnostics":
            lines.append(
                f"| {key.replace('_', ' ')} | {_cell(before[key])} | {_cell(after[key])} |"
            )
    left, right = before["diagnostics"], after["diagnostics"]
    for key in sorted(left.keys() | right.keys()):
        lines.append(
            f"| Cases with {key.replace('_', ' ')} | {left.get(key, 0)} | {right.get(key, 0)} |"
        )
    for name in ("exact", "verified"):
        d = report[name]
        lines.append(
            f"\n**{name.title()}** {d['retained']} retained, {d['gained']} gained, {d['lost']} lost"
        )
    for case in report.get("cases", []):
        identifier = case["id"].encode("unicode_escape").decode().replace("`", r"\x60")
        reasons = [", ".join(case[k]) or "none" for k in ("baseline", "candidate")]
        lines.append(
            f"\n- `{identifier}` exact {case['exact']:+}, verified {case['verified']:+}. {reasons[0]} → {reasons[1]}"
        )
    return "\n".join(lines)
