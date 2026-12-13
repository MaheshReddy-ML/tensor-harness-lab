"""Read-only, shareable views of completed optimization runs."""

import re
import shlex
from pathlib import Path
from sys import float_info, maxsize

from .checkpoint import Checkpoints
from .optimize import MODES
from .storage import digest_json, read_regular_json

_SHA256 = re.compile(r"[0-9a-f]{64}")
_ARMS = {
    "base_dev": "Original · development",
    "base_validation": "Original · validation",
    "base_regression": "Original · regression",
    "harness_validation": "Harness candidate · validation",
    "harness_regression": "Harness candidate · regression",
    "targeted_validation": "Weight candidate · validation",
    "targeted_regression": "Weight candidate · regression",
    "random_1_validation": "Random control 1 · validation",
    "random_2_validation": "Random control 2 · validation",
}
_DECISIONS = {"program": "Proposal", "harness": "Harness", "weights": "Weight edit"}
_CHECKS = {
    "sample": "Minimum validation size",
    "gain": "Minimum accuracy gain",
    "paired_test": "Paired significance threshold",
    "regressions": "Regression limit",
    "random_controls": "Matched random controls",
    "input_cost": "Input token limit",
}
_OPTIONAL_CHECKS = {
    "validation_retained": "Previously correct validation answers retained",
    "grounding_retained": "Grounded answers retained",
    "schema_retained": "Valid responses retained",
    "supported_gain": "Minimum gain with annotated support",
    "supported_test": "Paired significance with annotated support",
    "supported_controls": "Matched controls with annotated support",
}


def _object(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise TypeError(f"The {label} must be an object")
    return value


def _sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"The {label} must be a SHA-256 identifier")
    return value


def _count(value: object, label: str) -> int:
    if type(value) is not int or not 0 <= value <= maxsize:
        raise ValueError(f"The {label} must be a nonnegative integer")
    return value


def _number(value: object, label: str, low: float, high: float) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not low <= value <= high
    ):
        raise ValueError(f"The {label} is outside its numerical range")
    return float(value)


def _boolean(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"The {label} must be a boolean")
    return value


def _arm(value: object) -> dict:
    data = _object(_object(value, "arm").get("summary"), "arm summary")
    n = _count(data.get("n"), "case count")
    exact = _count(data.get("exact"), "exact count")
    grounded = _count(data.get("grounded"), "grounded count")
    eligible = _count(data.get("grounding_eligible"), "grounding-eligible count")
    if not (grounded <= min(exact, eligible) and max(exact, eligible) <= n):
        raise ValueError("Evaluation counts exceed their denominators")
    input_tokens = _count(data.get("input_tokens"), "input token count")
    output_tokens = _count(data.get("output_tokens"), "output token count")
    logical_tokens = input_tokens + output_tokens
    return {
        "n": n,
        "exact": exact,
        "grounded": grounded,
        "grounding_eligible": eligible,
        "accuracy": exact / n if n else None,
        "grounding_rate": grounded / eligible if eligible else None,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "logical_tokens": logical_tokens,
        "tokens_per_correct": logical_tokens / exact if exact else None,
    }


def _contrast(value: object) -> dict:
    data = _object(value, "paired comparison")
    interval = data.get("paired_normal_ci95_pp")
    if interval is not None:
        if not isinstance(interval, list) or len(interval) != 2:
            raise ValueError("Invalid paired confidence interval")
        interval = [
            _number(x, "confidence interval endpoint", -100, 100) for x in interval
        ]
        if interval[0] > interval[1]:
            raise ValueError("Invalid paired confidence interval")
    ratio = data.get("input_ratio")
    return {
        "wins": _count(data.get("wins"), "paired win count"),
        "losses": _count(data.get("losses"), "paired loss count"),
        "delta_pp": _number(data.get("delta_pp"), "paired accuracy change", -100, 100),
        "exact_p": _number(data.get("exact_p"), "paired p-value", 0, 1),
        "input_ratio": _number(ratio, "input token ratio", 0, float_info.max)
        if ratio is not None
        else None,
        "paired_normal_ci95_pp": interval,
    }


def _decision(value: object) -> dict:
    data = _object(value, "intervention decision")
    accepted = _boolean(data.get("accepted"), "decision verdict")
    if "checks" not in data and not accepted:
        # The optimizer records free-form errors before a candidate is evaluated.
        return {"accepted": False, "reason": "rejected_before_evaluation"}
    checks = _object(data.get("checks"), "gate checks")
    regression = data.get("regression")
    controls = data.get("controls")
    if not isinstance(controls, list) or len(controls) > 2:
        raise ValueError("Invalid matched-control comparisons")
    evidence = {}
    if "supported_effect" in data:
        matched = data.get("supported_controls")
        if not isinstance(matched, list) or len(matched) != len(controls):
            raise ValueError("Invalid support-adjusted control comparisons")
        evidence = {
            "supported_effect": _contrast(data["supported_effect"]),
            "supported_controls": [_contrast(item) for item in matched],
        }
    return {
        **evidence,
        "accepted": accepted,
        "checks": {
            name: _boolean(checks.get(name), "gate check")
            for name in (*_CHECKS, *_OPTIONAL_CHECKS)
            if name in _CHECKS or name in checks
        },
        "effect": _contrast(data.get("effect")),
        "regression": _contrast(regression) if regression is not None else None,
        "controls": [_contrast(control) for control in controls],
    }


def _gate(value: object) -> dict:
    data = _object(value, "gate configuration")
    ratio = data.get("max_input_ratio")
    return {
        "min_cases": _count(data.get("min_cases"), "minimum case count"),
        "min_gain_pp": _number(data.get("min_gain_pp"), "minimum gain", 0, 100),
        "alpha": _number(data.get("alpha"), "significance threshold", 0, 1),
        "max_regressions": _count(data.get("max_regressions"), "maximum regressions"),
        "max_input_ratio": _number(ratio, "maximum input ratio", 0, 10)
        if ratio is not None
        else None,
    }


def summarize_run(run_dir: Path) -> dict:
    """Validate a completed optimizer run and project its shareable aggregates."""
    state = _object(read_regular_json(run_dir / "run.json", 4096), "run state")
    version = state.get("schema")
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Unsupported run state schema")
    if state.get("stage") != "complete":
        raise ValueError("Reporting requires a completed optimization run")

    raw = _object(
        read_regular_json(run_dir / "report.json", 2 * 1024 * 1024), "optimizer report"
    )
    legacy = version == 1 and "report_sha256" not in state
    if not legacy:
        expected = _sha256(state.get("report_sha256"), "report digest")
        if digest_json(raw) != expected:
            raise ValueError("Completed optimizer report checksum mismatch")

    schema = raw.get("schema")
    if type(schema) is not int or schema != 1:
        raise ValueError("Unsupported optimizer report schema")
    mode = raw.get("mode")
    if mode not in MODES:
        raise ValueError("Invalid optimization mode in report")

    original = _sha256(raw.get("original"), "original checkpoint")
    selected = _sha256(raw.get("active"), "selected checkpoint")
    base = _sha256(raw.get("base"), "model fingerprint")
    checkpoints = Checkpoints(run_dir / "checkpoints", create=False)
    active = checkpoints.active()
    for version_id in dict.fromkeys((original, selected, active)):
        if checkpoints.inspect(version_id)["base"] != base:
            raise ValueError("Report and checkpoint base model do not match")

    decisions = _object(raw.get("decisions"), "report decisions")
    arms = _object(raw.get("arms"), "report arms")
    return {
        "schema": 1,
        "mode": mode,
        "source_integrity": "legacy" if legacy else "verified",
        "original_checkpoint": original,
        "selected_checkpoint": selected,
        "active_checkpoint": active,
        "selection_active": selected == active,
        "gate": _gate(raw.get("gate")),
        "decisions": {
            name: _decision(decisions[name]) for name in _DECISIONS if name in decisions
        },
        "arms": {name: _arm(arms[name]) for name in _ARMS if name in arms},
    }


def _display(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def render_markdown(summary: dict) -> str:
    """Render a summary returned by summarize_run."""
    gate = summary["gate"]
    lines = [
        "# Tensor Harness Lab run report",
        "",
        f"- Mode `{summary['mode']}`",
        (
            "- Verified report checksum"
            if summary["source_integrity"] == "verified"
            else "- Legacy report without a saved checksum"
        ),
        f"- Original checkpoint `{summary['original_checkpoint']}`",
        f"- Selected checkpoint `{summary['selected_checkpoint']}`",
        f"- Current checkpoint `{summary['active_checkpoint']}`",
    ]
    if not summary["selection_active"]:
        lines.append("- The current checkpoint differs from the selected checkpoint.")
    lines.extend(
        (
            "",
            "## Intervention decisions",
            "",
            (
                f"Gate requires at least {gate['min_cases']} validation cases, "
                f"a gain of at least {gate['min_gain_pp']:.4g} pp, "
                f"paired p ≤ {gate['alpha']:.6g}, and at most {gate['max_regressions']} regressions. "
                f"Maximum input ratio is {_display(gate['max_input_ratio'], '.4g')}."
            ),
        )
    )
    if not summary["decisions"]:
        lines.extend(("", "No intervention decisions recorded."))
    for name, decision in summary["decisions"].items():
        verdict = "accepted" if decision["accepted"] else "rejected"
        lines.extend(("", f"### {_DECISIONS[name]} · {verdict}", ""))
        if decision.get("reason") == "rejected_before_evaluation":
            lines.append("Rejected before paired evaluation.")
            continue
        for check, passed in decision["checks"].items():
            lines.append(
                f"- {(_CHECKS | _OPTIONAL_CHECKS)[check]} {'passed' if passed else 'failed'}"
            )
        lines.extend(
            (
                "",
                "| Comparison | Wins | Losses | Change (pp) | Approx. 95% CI (pp) | Exact p | Input token ratio |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            )
        )
        comparisons = [
            ("Validation", decision["effect"]),
            ("Support-adjusted validation", decision.get("supported_effect")),
            *(
                (f"Support-adjusted control {index}", control)
                for index, control in enumerate(
                    decision.get("supported_controls", []), 1
                )
            ),
            ("Regression", decision["regression"]),
            *(
                (f"Random control {index}", control)
                for index, control in enumerate(decision["controls"], 1)
            ),
        ]
        for label, effect in comparisons:
            if effect is not None:
                ci = effect["paired_normal_ci95_pp"]
                ci_text = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci is not None else "n/a"
                lines.append(
                    f"| {label} | {effect['wins']} | {effect['losses']} | "
                    f"{effect['delta_pp']:+.2f} | {ci_text} | {effect['exact_p']:.6g} | "
                    f"{_display(effect['input_ratio'], '.4g')} |"
                )

    lines.extend(("", "## Evaluation arms", ""))
    if summary["arms"]:
        lines.extend(
            (
                "| Arm | Cases | Exact | Accuracy | Grounded / eligible | Grounding rate | Input tokens | Output tokens | Logical tokens | Tokens per correct |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            )
        )
        for name, arm in summary["arms"].items():
            lines.append(
                f"| {_ARMS[name]} | {arm['n']} | {arm['exact']} | "
                f"{_display(arm['accuracy'], '.1%')} | "
                f"{arm['grounded']} / {arm['grounding_eligible']} | "
                f"{_display(arm['grounding_rate'], '.1%')} | "
                f"{arm['input_tokens']} | {arm['output_tokens']} | {arm['logical_tokens']} | "
                f"{_display(arm['tokens_per_correct'], '.1f')} |"
            )
    else:
        lines.append("No evaluation arms recorded.")
    return "\n".join(lines) + "\n"


def render_decisions(report: dict, directory: Path, *, terminal: bool = False) -> str:
    """Compact, allowlisted terminal view of a completed optimization."""
    from .terminal import AMBER, LAVENDER, TEAL, paint

    title = "Tensor Harness Lab  /  Validation"
    lines = [paint(title, LAVENDER) if terminal else title, ""]
    labels = _CHECKS | _OPTIONAL_CHECKS
    for key, title in _DECISIONS.items():
        if key not in report["decisions"]:
            continue
        decision = _decision(report["decisions"][key])
        outcome = "accepted" if decision["accepted"] else "rejected"
        effect = decision.get("effect")
        verdict = f"{title} {outcome}"
        if terminal:
            color = TEAL if decision["accepted"] else AMBER
            lines.append(paint(verdict, color))
        else:
            lines.append(verdict)
        if effect:
            lines.append(
                f"  {effect['delta_pp']:+.2f} pp   {effect['wins']} wins   {effect['losses']} losses"
            )
            for check, passed in decision["checks"].items():
                if not passed:
                    lines.append("  Failed  " + labels[check])
        else:
            lines.append("  Proposal rejected before evaluation")
    selected = _sha256(report["active"], "selected checkpoint")
    lines.extend(["", f"Selected checkpoint  {selected[:12]}"])
    if str(directory).isprintable():
        lines.append(
            f"Full report  thlab report {shlex.quote(str(directory))} --format markdown"
        )
    if terminal:
        return "\n".join("  " + line if line else "" for line in lines)
    return "\n".join(lines)
