"""Read only campaign aggregates. No model, teacher or run lock required."""

import math
import textwrap
from pathlib import Path

from .astra import BASE, _load, _seal, gate_failures, verified

_TARGETS = (BASE, "original/optimized", "targeted/react", "targeted/optimized")
_REASONS = (
    "dev rejected",
    "validation rejected",
    "accepted",
    "abstained",
    "interrupted",
    "duplicate",
)


def _scores(rows: list[dict]) -> dict:
    seconds = sum(row["seconds"] for row in rows)
    if not math.isfinite(seconds):
        raise ValueError("Invalid timing")
    return {
        "n": len(rows),
        "exact": sum(int(row["exact"]) for row in rows),
        "verified": sum(verified(row) for row in rows),
        "completed": sum(int(row["completed"]) for row in rows),
        "invalid": sum(int(row["invalid_calls"]) for row in rows),
        "tokens": sum(int(row["total_tokens"]) for row in rows),
        "seconds": round(seconds, 2),
    }


def status(directory: Path) -> dict:
    path = directory / "state.json"
    if not path.is_file():
        raise ValueError(
            "No campaign state found. Run thlab campaign inspect MODEL RUN first."
        )
    state = _load(path)
    sealed = directory / "freeze.json"
    test = directory / "test.json"
    manifest = _seal(state)
    if sealed.exists() and _load(sealed) != manifest:
        raise ValueError("Frozen state changed")
    if manifest["selected"] not in _TARGETS:
        raise ValueError("Unknown selected arm")
    report = {
        "stage": "sealed" if sealed.exists() else "development",
        "selected": manifest["selected"],
        "baseline": _scores(state["baseline"]),
        "attempts": [],
        "comparisons": [],
    }

    def comparison(label, result, target, controls):
        if target not in _TARGETS:
            raise ValueError("Unknown comparison arm")
        rows = result["rows"]
        warnings = {}
        for key in controls:
            if key not in _TARGETS and key not in {
                f"random-{seed}/{mode}"
                for seed in (6741, 98821)
                for mode in ("react", "optimized")
            }:
                raise ValueError("Unknown control")
            failures = gate_failures(rows[target], rows[key])
            if failures:
                warnings[key] = failures
        report["comparisons"].append(
            {
                "label": label,
                "target": target,
                "before": _scores(rows[BASE]),
                "after": _scores(rows[target]),
                "review": warnings,
            }
        )

    for index, attempt in enumerate(state["attempts"], 1):
        reason = attempt["reason"]
        report["attempts"].append(reason if reason in _REASONS else "failed")
        for split in ("dev", "validation"):
            if split in attempt:
                comparison(
                    f"Trial {index} / {split}",
                    attempt[split],
                    attempt["candidate"],
                    attempt["controls"],
                )
    if test.exists():
        result = _load(test)
        if (
            not sealed.exists()
            or result["state"] != manifest["state"]
            or result["selected"] != manifest["selected"]
        ):
            raise ValueError("Frozen result mismatch")
        report["stage"] = "frozen"
        if result["selected"] == BASE:
            report["frozen_baseline"] = _scores(result["rows"][BASE])
        else:
            comparison("Frozen test", result, result["selected"], [BASE])
    return report


def render(report: dict, width: int = 80) -> str:
    def counts(row):
        return f"{row['exact']}/{row['n']} exact, {row['verified']} verified, {row['invalid']} invalid calls"

    lines = [
        f"Tensor Harness Lab  /  {report['stage']}",
        f"Selected  {report['selected']}",
        "Development baseline  " + counts(report["baseline"]),
    ]
    for i, reason in enumerate(report["attempts"], 1):
        lines.append(f"Trial {i}  {reason}")
    for pair in report["comparisons"]:
        lines.extend(["", pair["label"] + "  /  " + pair["target"]])
        if width >= 68:
            lines.append(
                "            Exact  Verified  Done  Invalid    Tokens   Seconds"
            )
            for title, key in (("Standard", "before"), ("Candidate", "after")):
                r = pair[key]
                exact = f"{r['exact']}/{r['n']}"
                lines.append(
                    f"{title:<10}{exact:>7}{r['verified']:>10}{r['completed']:>6}{r['invalid']:>9}{r['tokens']:>10,}{r['seconds']:>10.2f}"
                )
        else:
            for key in (
                "exact",
                "verified",
                "completed",
                "invalid",
                "tokens",
                "seconds",
            ):
                lines.append(
                    f"{key.title():<11} {pair['before'][key]} -> {pair['after'][key]}"
                )
        for control, failures in pair["review"].items():
            lines.append(f"Review vs {control}")
            lines.extend("  - " + reason for reason in failures)
    if "frozen_baseline" in report:
        lines.extend(["", "Frozen baseline  " + counts(report["frozen_baseline"])])
    lines.extend(["", "Review uses current checks. Saved decisions are unchanged."])
    return "\n".join(
        textwrap.fill(line, width=max(16, width), replace_whitespace=False)
        if len(line) > width
        else line
        for line in lines
    )
