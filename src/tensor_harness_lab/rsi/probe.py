"""Development-only checks for final input exposure before a frozen search."""

from __future__ import annotations

import time
from pathlib import Path

from ..backend import Generation, MLXStudent, TextStudent, inspect_mlx_snapshot
from ..evidence import EvidenceCase, load_evidence
from .evaluation import RULES
from .experiment import Runner
from .policy import Context, Limits


class _Capture:
    """Render through the real harness but intercept the one final generation."""

    def __init__(self, student: TextStudent):
        self.context_limit = student.context_limit
        self.encode = student.encode
        self.decode = student.decode
        self.prompt = student.prompt
        self.tokens: tuple[int, ...] | None = None

    def generate(self, tokens: list[int], cap: int) -> Generation:
        if self.tokens is not None:
            raise ValueError("Probe requires a single final prompt")
        self.tokens = tuple(tokens)
        return Generation("", 0, 0)


def _input(
    module: Context, student: TextStudent, case: EvidenceCase, policy: str
) -> tuple[tuple[int, ...], bool]:
    capture = _Capture(student)
    prediction = module.predict(capture, policy, case.question, dict(case.documents))
    if not capture.tokens:
        raise ValueError("Missing final prompt")
    complete = all(
        excerpt in prediction.context.get(key, "")
        for key, excerpt in case.label.support.items()
    )
    return capture.tokens, complete


def probe(
    path: Path,
    model: Path,
    *,
    against: Path | None = None,
    check_controls: bool = False,
    seconds: int = 900,
) -> dict:
    """Compare prompt tokens on dev only. Never score or select a candidate."""
    start = time.monotonic()
    if type(check_controls) is not bool:
        raise ValueError("check_controls must be a boolean")
    module = Context()
    maximum = 64 * len(module.controls)
    limits = Limits(calls=maximum, tokens=maximum * module.window, seconds=seconds)
    study = load_evidence(path, against=against)
    dev = [case for case in study.cases if case.split == "dev"]
    if len(dev) > 64:
        raise ValueError("Probe accepts at most 64 development cases")
    if int(inspect_mlx_snapshot(model)["context_limit"]) < module.window:
        raise ValueError("Snapshot cannot fit the context policy")
    student = MLXStudent(
        model, thinking=False, memory_mib=int(RULES["memory_gib"]) * 1024
    )
    fingerprint = student.fingerprint()
    runner = Runner(module, student, {"dev": dev}, limits, 17, start)
    candidates: dict[str, dict] = {
        name: {
            "control": name.split("-")[0] + "-0",
            "changed": 0,
            "changed_by_support": {"single": 0, "multiple": 0},
            "support_gained": 0,
            "support_lost": 0,
        }
        for name in module.candidates
    }
    for case in dev:
        runner.check_time()
        controls = {p: _input(module, student, case, p) for p in module.controls}
        for policy, row in candidates.items():
            runner.check_time()
            original, before = controls[row["control"]]
            trial, after = _input(module, student, case, policy)
            if trial != original:
                category = "single" if len(case.label.support) == 1 else "multiple"
                row["changed"] += 1
                row["changed_by_support"][category] += 1
            row["support_gained"] += after and not before
            row["support_lost"] += before and not after
    measurements = (
        runner.measure("dev", set(module.controls)) if check_controls else None
    )
    if fingerprint != student.fingerprint(refresh=True):
        raise ValueError("The snapshot changed during the development probe")
    runner.check_time()
    return {
        "module": module.version,
        "sha256": study.sha256,
        "fingerprint": fingerprint,
        "development": len(dev),
        "candidates": candidates,
        "controls": measurements,
        "used": runner.costs(),
    }


def render_probe(result: dict) -> str:
    n = result["development"]
    lines = [
        f"Development only  {n} cases",
        "Policy       Changed inputs    Support gained / lost",
    ]
    for name, row in result["candidates"].items():
        lines.append(
            f"{name:<12} {row['changed']:>4}/{n:<4}          "
            f"{row['support_gained']:>4} / {row['support_lost']}"
        )
    if not any(row["changed"] for row in result["candidates"].values()):
        lines.append(
            "No candidate changed a final input. Review the development cases."
        )
    if result["controls"] is None:
        lines.append("No generations. Use --check-controls to measure fixed controls.")
    else:
        lines.append("Control       Verified   Exact   Invalid")
        for name, values in result["controls"].items():
            lines.append(
                f"{name:<12} {values['verified']:>4}/{n:<4} "
                f"{values['exact']:>5}   {values['invalid']:>7}"
            )
            for category, counts in values["categories"].items():
                lines.append(
                    f"  {category:<10} {counts['verified']:>4}/{counts['n']:<4} "
                    f"{counts['exact']:>5}   {counts['invalid']:>7}"
                )
            if not values["verified"]:
                lines.append(f"No verified successes to protect for {name}.")
        lines.append(
            f"Used {result['used']['calls']} calls and {result['used']['tokens']} tokens."
        )
    return "\n".join(lines)
