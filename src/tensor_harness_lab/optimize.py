"""One auditable proposal per run, and independent deployment of accepted state."""

from __future__ import annotations

import math
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

from .backend import MLXStudent, Student, array_digest
from .benchmark import Result, Task, compare, evaluate, pareto, summarize, verify_splits
from .harness import Harness
from .storage import digest_json, read_json, redact, run_lock, write_json

if TYPE_CHECKING:
    from .teacher import Proposal, Teacher
    from .weights import Limits

MODES = ("harness-only", "wsp-only", "joint")


@dataclass(frozen=True)
class Gate:
    min_cases: int = 32
    min_gain_pp: float = 1.0
    alpha: float = 0.05
    max_regressions: int = 0
    max_input_ratio: float | None = None

    def __post_init__(self):
        if type(self.min_cases) is not int or not 1 <= self.min_cases <= 100000:
            raise ValueError("Invalid minimum validation size")
        if (
            type(self.min_gain_pp) not in (int, float)
            or type(self.alpha) not in (int, float)
            or not 0 < self.min_gain_pp <= 100
            or not 0 < self.alpha <= 1
        ):
            raise ValueError("Invalid gain or significance threshold")
        if type(self.max_regressions) is not int or self.max_regressions < 0:
            raise ValueError("Invalid regression threshold")
        if self.max_input_ratio is not None and (
            type(self.max_input_ratio) not in (int, float)
            or not 0 < self.max_input_ratio <= 10
        ):
            raise ValueError("Invalid maximum input ratio")


def _unsupported(row: Result) -> bool:
    return row.exact and row.expected > 0 and row.grounded is not True


def _supported(rows):
    """Count an exact answer only when its annotated evidence was also credited."""
    return [replace(row, exact=False) if _unsupported(row) else row for row in rows]


def decide(baseline, candidate, regression_base, regression, controls, gate):
    delta = compare(baseline, candidate)
    r = compare(regression_base, regression) if regression else None
    controls = tuple(controls)
    control_results = [compare(c, candidate) for c in controls]
    # Compare with the active checkpoint on both splits, case by case.
    paired = [
        *zip(baseline, candidate, strict=True),
        *zip(regression_base, regression, strict=True),
    ]
    checks = {
        "validation_retained": delta["losses"] == 0,
        "grounding_retained": all(
            a.grounded is not True or b.grounded is True for a, b in paired
        ),
        "schema_retained": all(not a.schema_ok or b.schema_ok for a, b in paired),
        "sample": len(candidate) >= gate.min_cases,
        "gain": delta["delta_pp"] >= gate.min_gain_pp,
        "paired_test": delta["exact_p"] <= gate.alpha,
        "regressions": r is None or r["losses"] <= gate.max_regressions,
        "random_controls": all(x["wins"] > x["losses"] for x in control_results),
        "input_cost": gate.max_input_ratio is None
        or (
            delta["input_ratio"] is not None
            and delta["input_ratio"] <= gate.max_input_ratio
        ),
    }
    # Preserve the original exact comparisons. Add a second paired test only
    # when removing unsupported matches could change the decision.
    evidence = {}
    if any(
        _unsupported(row) for rows in (baseline, candidate, *controls) for row in rows
    ):
        credited = _supported(candidate)
        effect = compare(_supported(baseline), credited)
        matched = [compare(_supported(c), credited) for c in controls]
        checks["supported_gain"] = effect["delta_pp"] >= gate.min_gain_pp
        checks["supported_test"] = effect["exact_p"] <= gate.alpha
        if matched:
            checks["supported_controls"] = all(x["wins"] > x["losses"] for x in matched)
        evidence = {"supported_effect": effect, "supported_controls": matched}
    return {
        **evidence,
        "accepted": all(checks.values()),
        "checks": checks,
        "effect": delta,
        "regression": r,
        "controls": control_results,
    }


def validate_proposal(text: str, limits: Limits, mode: str) -> dict:
    from .weights import parse_program

    plan = parse_program(text, limits)
    if mode == "wsp-only" and plan.get("harness"):
        raise ValueError("WSP-only mode cannot change the harness")
    if mode == "harness-only" and plan.get("edits"):
        raise ValueError("Harness-only mode cannot change weights")
    return plan


def _recordable_proposal(proposal: Proposal, program_bytes: int) -> Proposal:
    from .teacher import Proposal

    text = proposal.text
    teacher = (
        redact(proposal.teacher)[:160]
        if isinstance(proposal.teacher, str)
        else "unspecified"
    )
    try:
        valid_text = (
            isinstance(text, str)
            and len(text) <= program_bytes
            and len(text.encode()) <= program_bytes
            and text == redact(text)
        )
    except UnicodeEncodeError:
        valid_text = False
    if not valid_text:
        text, teacher = "", "rejected-proposal"

    # Telemetry is optional. An unusable measurement should not discard a valid plan.
    input_tokens, output_tokens = (
        count if type(count) is int and 0 <= count <= sys.maxsize else None
        for count in (proposal.input_tokens, proposal.output_tokens)
    )
    seconds = proposal.seconds
    if not (
        (type(seconds) is int and 0 <= seconds <= sys.maxsize)
        or (type(seconds) is float and seconds >= 0 and math.isfinite(seconds))
    ):
        seconds = None
    return Proposal(text, input_tokens, output_tokens, seconds, teacher)


def candidate_harness(baseline: Harness, changes: dict) -> Harness:
    fields = {"instruction", "retention", "compaction_cap", "student_actions"}
    if set(changes) - fields:
        raise ValueError("Teacher cannot override numeric inference budgets")
    candidate = replace(baseline, **changes)
    try:
        candidate.instruction.encode()
    except UnicodeEncodeError as exc:
        raise ValueError("Teacher instruction must be valid UTF-8") from exc
    return candidate


def optimize(
    student: Student,
    teacher: Teacher,
    baseline: Harness,
    dev: Sequence[Task],
    validation: Sequence[Task],
    regression: Sequence[Task],
    out: Path,
    *,
    mode: str = "joint",
    allowed: dict | None = None,
    probes: Sequence[dict] = (),
    limits: Limits | None = None,
    gate: Gate | None = None,
    resume: bool = False,
    teacher_key: str | None = None,
    teacher_retries: int = 0,
    on_stage: Callable[[str], None] | None = None,
) -> dict:
    """Evaluate a single proposal. Resume reuses complete, fingerprinted arms."""
    if type(teacher_retries) is not int or not 0 <= teacher_retries <= 3:
        raise ValueError("teacher_retries must be between 0 and 3")
    if resume and not teacher_key:
        raise ValueError("Resume requires a stable teacher_key")
    if not resume:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    elif not (out / "run.json").is_file():
        raise ValueError("No recorded optimization state to resume")
    with run_lock(out):
        return _optimize(
            student,
            teacher,
            baseline,
            dev,
            validation,
            regression,
            out,
            mode,
            allowed,
            probes,
            limits,
            gate,
            resume,
            teacher_key,
            teacher_retries,
            on_stage,
        )


def _optimize(
    student,
    teacher,
    baseline,
    dev,
    validation,
    regression,
    out,
    mode,
    allowed,
    probes,
    limits,
    gate,
    resume,
    teacher_key,
    teacher_retries,
    on_stage,
):
    import numpy as np

    from .checkpoint import Checkpoints
    from .teacher import Proposal, TeacherUnavailable
    from .weights import (
        Limits,
        compile_edits,
        evidence,
        temporary_patch,
        validate_permissions,
    )

    limits = Limits() if limits is None else limits
    gate = Gate() if gate is None else gate
    if mode not in MODES:
        raise ValueError("Invalid optimization mode")
    if not dev or not validation or not regression:
        raise ValueError(
            "Development, validation and unrelated regression tasks are required"
        )
    verify_splits(dev, validation, regression)
    allowed = {} if allowed is None else allowed
    validate_permissions(allowed, probes)
    fingerprint = student.fingerprint()
    splits = {
        key: {
            "size": len(rows),
            "sha256": digest_json(
                [{**asdict(t), "documents": list(t.documents.items())} for t in rows]
            ),
        }
        for key, rows in (
            ("dev", dev),
            ("validation", validation),
            ("regression", regression),
        )
    }
    # Bind the scoring and promotion rules separately from the run file format.
    protocol = {
        "schema": 3,
        "base": fingerprint,
        "teacher": teacher_key,
        "mode": mode,
        "baseline": asdict(baseline),
        "allowed": allowed,
        "probes": probes,
        "limits": asdict(limits),
        "gate": asdict(gate),
        "splits": splits,
    }
    identity = digest_json(protocol)
    state_path = out / "run.json"
    if resume:
        previous = read_json(state_path, 4096)
        if not isinstance(previous, dict) or previous.get("schema") not in (1, 2):
            raise ValueError("Invalid run state")
        if previous.get("identity") != identity and not (
            previous.get("stage") == "complete"
            and previous.get("identity") == digest_json(protocol | {"schema": 2})
        ):
            raise ValueError("Run fingerprint mismatch. Use a new output directory")
        if previous.get("stage") == "complete":
            report = read_json(out / "report.json", 2 * 1024 * 1024)
            previous_hash = previous.get("report_sha256")
            if not isinstance(report, dict) or (
                (previous["schema"] == 2 or previous_hash is not None)
                and previous_hash != digest_json(report)
            ):
                raise ValueError("Completed run report failed integrity check")
            checkpoint_root = out / "checkpoints"
            if not checkpoint_root.is_dir():
                raise FileNotFoundError("Completed run checkpoint directory is missing")
            checkpoints = Checkpoints(checkpoint_root)
            if checkpoints.inspect(checkpoints.active())["base"] != fingerprint:
                raise ValueError("Active checkpoint requires a different base model")
            return report

    def stage(name, **metadata):
        write_json(
            state_path, {"schema": 2, "identity": identity, "stage": name, **metadata}
        )
        if on_stage is not None:
            on_stage(name)

    stage("baseline")
    repo = Checkpoints(out / "checkpoints")
    base_version = repo.save(student, baseline, {})
    if not (repo.root / "CURRENT").exists():
        repo.activate(base_version)
    selected = base_version
    active = baseline
    ledger = {}
    rows_dir = out / "cache"
    rows_dir.mkdir(mode=0o700, exist_ok=True)

    def arm(name, policy, split, patch=None, tasks=None):
        stage(f"evaluate:{name}:{split}")
        key = f"{name}_{split}"
        bound = digest_json(
            [
                identity,
                key,
                asdict(policy),
                {name: array_digest(value) for name, value in (patch or {}).items()},
            ]
        )
        record_path = rows_dir / f"{key}.json"
        if resume and record_path.exists():
            record = read_json(record_path, 256 * 1024 * 1024)
            payload = record["payload"]
            if record["key"] != bound or record["sha256"] != digest_json(payload):
                raise ValueError("Completed evaluation cache failed integrity check")
            rows = [Result(**row) for row in payload["rows"]]
            records = payload["weights"]
        else:
            with temporary_patch(student, patch or {}) as records:
                rows = evaluate(student, policy, tasks)
            payload = {"rows": [asdict(row) for row in rows], "weights": records}
            write_json(
                record_path,
                {"key": bound, "sha256": digest_json(payload), "payload": payload},
            )
        if not (out / f"{key}.json").exists():
            write_json(out / f"{key}.json", payload["rows"])
        ledger[key] = {"summary": summarize(rows), "weights": records}
        return rows

    development = arm("base", baseline, "dev", tasks=dev)
    bank = evidence(student, probes, allowed, dev) if mode != "harness-only" else {}
    request = {
        "mode": mode,
        "baseline_harness": asdict(baseline),
        "allowed_tensors": {},
        "contrast_probes": {},
        "limits": asdict(limits),
        "response_schema": {
            "harness": {
                "retention": "fifo or lexical",
                "instruction": "text",
                "compaction_cap": "int",
                "student_actions": "int",
            },
            "edits": [
                {
                    "op": "project_out",
                    "tensor": "permitted matrix",
                    "probe": "listed contrast",
                    "count": 4,
                    "strength": 0.5,
                },
                {
                    "op": "rank_one",
                    "tensor": "permitted matrix",
                    "columns": [0],
                    "left": [1.0],
                    "right": [1.0],
                    "strength": 0.1,
                },
            ],
            "rationale": "short explanation",
        },
        "development_failures": [
            {"question": t.question[:300], "gold": t.answer[:120], "raw": r.raw[:240]}
            for t, r in islice(
                ((t, r) for t, r in zip(dev, development, strict=True) if not r.exact),
                8,
            )
        ],
    }
    if mode != "harness-only":
        total_preview_entries = 0
        for name, cols in allowed.items():
            native = student.snapshot_tensor(name)
            view = {"shape": list(native.shape), "columns": cols}
            size = int(np.prod(native.shape))
            if (
                len(native.shape) == 2
                and total_preview_entries + size <= limits.matrix_entries
            ):
                total_preview_entries += size
                columns = (
                    list(range(min(native.shape[1], 4))) if cols is None else cols[:4]
                )
                if all(type(c) is int and 0 <= c < native.shape[1] for c in columns):
                    matrix = student.tensor(name)
                    view["sample"] = {
                        "columns": columns,
                        "first_rows": matrix[:4, columns].tolist(),
                    }
            request["allowed_tensors"][name] = view
        request["contrast_probes"] = {
            k: {
                "module": v[0],
                "input_norm": float((v[1] @ v[1]) ** 0.5),
                "write_norm": float((v[2] @ v[2]) ** 0.5),
            }
            for k, v in bank.items()
        }
    request["development_failures"] = [
        {key: redact(value) for key, value in trace.items()}
        for trace in request["development_failures"]
    ]
    # The caller owns custom provider transport. The built-ins never use a network API.
    stage("teacher")
    request_key = digest_json([identity, request])
    teacher_path = out / "teacher.json"
    if resume and teacher_path.is_file():
        saved = read_json(teacher_path, 128 * 1024)
        if (
            saved["request"] != request_key
            or digest_json(saved["proposal"]) != saved["sha256"]
        ):
            raise ValueError("Saved teacher proposal failed integrity check")
        proposal = Proposal(**saved["proposal"])
    else:
        write_json(out / "teacher_request.json", request)
        for attempt in range(teacher_retries + 1):
            try:
                proposal = teacher.propose(request)
                break
            except TeacherUnavailable:
                if attempt == teacher_retries:
                    raise ValueError(
                        "Teacher unavailable. Resume with the same run configuration"
                    ) from None
                time.sleep(0.25 * 2**attempt)
            except Exception:  # noqa: BLE001 - provider errors can contain sensitive traces
                raise ValueError(
                    "Teacher failed. Check its local configuration and permissions"
                ) from None
        if not isinstance(proposal, Proposal):
            raise ValueError("Teacher must return a Proposal")
        proposal = _recordable_proposal(proposal, limits.program_bytes)
        record = asdict(proposal)
        write_json(
            teacher_path,
            {"request": request_key, "proposal": record, "sha256": digest_json(record)},
        )
    base_val = arm("base", baseline, "validation", tasks=validation)
    base_reg = arm("base", baseline, "regression", tasks=regression)
    active_val, active_reg = base_val, base_reg
    decisions = {}
    try:
        plan = validate_proposal(proposal.text, limits, mode)
    except ValueError as exc:
        plan = {}
        decisions["program"] = {"accepted": False, "error": str(exc)}
    if plan.get("harness"):
        try:
            proposed = candidate_harness(active, plan["harness"])
        except (TypeError, ValueError) as exc:
            decisions["harness"] = {"accepted": False, "error": str(exc)}
        else:
            candidate = arm("harness", proposed, "validation", tasks=validation)
            guard = arm("harness", proposed, "regression", tasks=regression)
            decision = decide(base_val, candidate, base_reg, guard, [], gate)
            decisions["harness"] = decision
            if decision["accepted"]:
                active, active_val, active_reg = proposed, candidate, guard
                selected = repo.save(student, active, {}, parent=base_version)
                stage("harness-validated")
                repo.activate(selected)
    weights = {}
    if plan.get("edits"):
        try:
            patch, randoms, details = compile_edits(
                student, plan, allowed, bank, limits
            )
        except (KeyError, TypeError, ValueError) as exc:
            decisions["weights"] = {"accepted": False, "error": str(exc)}
        else:
            candidate = arm("targeted", active, "validation", patch, validation)
            guard = arm("targeted", active, "regression", patch, regression)
            controls = [
                arm(f"random_{i}", active, "validation", r, validation)
                for i, r in enumerate(randoms, 1)
            ]
            decision = decide(active_val, candidate, active_reg, guard, controls, gate)
            decisions["weights"] = decision
            weights = {"operations": details, "control_seeds": [6741, 98821]}
            if decision["accepted"]:
                with temporary_patch(student, patch):
                    rounded = {key: student.tensor(key) for key in patch}
                selected = repo.save(student, active, rounded, parent=selected)
    current_base = (
        student.fingerprint(refresh=True)
        if isinstance(student, MLXStudent)
        else student.fingerprint()
    )
    if current_base != fingerprint:
        raise RuntimeError("Checkpoint base changed during optimization")
    report = {
        "schema": 1,
        "mode": mode,
        "decisions": decisions,
        "weight_program": weights,
        "gate": asdict(gate),
        "original": base_version,
        "active": selected,
        "base": fingerprint,
        "arms": ledger,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "splits": splits,
        "teacher": {k: v for k, v in asdict(proposal).items() if k != "text"},
        "validation_frontier": pareto(
            {
                key: value["summary"]
                for key, value in ledger.items()
                if key.endswith("_validation")
            }
        ),
    }
    stage("committing")
    write_json(out / "report.json", report)
    repo.activate(selected)
    stage("complete", report_sha256=digest_json(report))
    return report
