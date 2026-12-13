"""Locked, teacher-free comparisons and diagnostic replays on isolated ReAct tasks."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

from . import repair_stats as stats
from .astra import _load, _save, verified
from .backend import Student
from .counterfactual import compile_patches
from .episodes import step_accuracy
from .probes import checked_patch
from .react import Policy, RepairPolicy, Task, run_task
from .repair_tasks import manifest, tasks
from .storage import digest_json, run_lock
from .teacher import Teacher
from .weights import validate_permissions

Record = dict[str, Any]
Progress = Callable[[str], None] | None
ADAPTIVE = Policy(adaptive=True)
SEEDS = (6741, 98821)
SCREEN = 4
SPLITS = ("dev", "validation", "regression", "test")


def _protocol(student: Student, allowed: dict) -> Record:
    validate_permissions(allowed, [])
    if len(allowed) > 4:
        raise ValueError("At most four probe matrices")
    return {
        "version": 3,
        "checkpoint": student.fingerprint(),
        "adapter": type(student).__name__,
        "runtime": {
            pkg: version(pkg)
            for pkg in (
                ("mlx", "mlx-lm", "transformers", "numpy")
                if hasattr(student, "mx")
                else ("numpy",)
            )
        },
        "allowed": allowed,
        "datasets": manifest(),
        "adaptive": digest_json(asdict(ADAPTIVE)),
        "sizes": {s: len(tasks(s)) for s in SPLITS},
        "seeds": list(SEEDS),
        "design": {
            "screen": SCREEN,
            "teacher_calls": 2,
            "alpha": 0.05,
            "interval": "paired Hoeffding 95%",
            "test": "two-sided exact McNemar, descriptive",
            "max_cost_ratio": 1.25,
            "primary": "verified successes vs B, retain exact, grounded and completed cases; reduce invalid rate and retries",
            "gain": "strict verified gain over B on development, validation and test",
            "weight": "strict verified gain over same-policy unchanged and both random controls",
            "final": "A/B/C plus surviving weight families, one locked pass; no reselection",
        },
    }


def lock(student: Student, directory: Path, allowed: dict) -> Record:
    """Pin all four splits before collecting any failure traces."""
    with run_lock(directory):
        path = directory / "protocol.json"
        data = _protocol(student, allowed)
        if path.exists():
            if _load(path) != data:
                raise ValueError("Protocol changed. Start a new study.")
        else:
            if any(p.name != ".lock" for p in directory.iterdir()):
                raise ValueError("Use a fresh private directory")
            _save(path, data)
        return data


def _check(student, directory):
    data = _load(directory / "protocol.json")
    expected = _protocol(student, data["allowed"])
    if data["version"] in (1, 2) and (directory / "final.json").is_file():
        expected["version"] = data["version"]
        del expected["design"]["gain"]
    if data != expected:
        raise ValueError(
            "Checkpoint, runtime, dataset or protocol differs from lock. Use a new study directory."
        )
    return data


def _episode(
    student: Student, task: Task, policy: Policy, prefix=None, *, legacy_feedback=False
) -> Record:
    row = run_task(
        student,
        task,
        policy,
        trace=True,
        prefix=prefix,
        legacy_feedback=legacy_feedback,
    )
    row["step_accuracy"] = step_accuracy(task, row)
    row["verified"] = verified(row)
    return row


def _arm(
    student,
    directory,
    protocol,
    split,
    policy,
    arm,
    tensors,
    limit=None,
    progress: Progress = None,
):
    """Only resume a complete, validated prefix from this exact condition."""
    cases = tasks(split)
    identity = digest_json([protocol, split, asdict(policy), arm, tensors])
    path = directory / f"{split}-{arm}.json"
    rows: list[Record] = []
    if path.exists():
        data = _load(path)
        if (
            data["identity"] != identity
            or data["tensors"] != tensors
            or data["policy"] != asdict(policy)
        ):
            raise ValueError("Arm configuration mismatch")
        rows = data["rows"]
        if any(
            r["condition"] != identity
            or r["policy_hash"] != digest_json(asdict(policy))
            or r["checkpoint_hash"] != protocol["checkpoint"]
            for r in rows
        ) or [r["id"] for r in rows] != [t.id for t in cases[: len(rows)]]:
            raise ValueError("Arm task mismatch")
    if (
        split == "test"
        and (directory / "final.json").exists()
        and len(rows) != len(cases)
    ):
        raise ValueError("Missing frozen episode")
    for task in cases[:limit][len(rows) :]:
        if progress:
            progress(f"{split} {arm}  {len(rows) + 1}/{limit or len(cases)}")
        row = _episode(student, task, policy)
        row["condition"] = identity
        rows.append(row)
        _save(
            path,
            {
                "identity": identity,
                "policy": asdict(policy),
                "tensors": tensors,
                "rows": rows,
            },
        )
    return rows[:limit]


def localize(row: Record, task: Task | None = None) -> Record:
    """Observable discrepancies, never semantic claims about hidden states."""
    events = []
    for i, step in enumerate(row["steps"]):
        kinds = []
        if task and i < len(task.tools) and step["action"] != task.tools[i]:
            kinds.append("tool sequence divergence")
        if (
            task
            and step["action"] == "calculate"
            and not step["error"]
            and "calculate" in task.tools
            and step["observation"] != task.answer
        ):
            kinds.append("calculation differs from target")
        if step["error"]:
            kinds.append(step.get("error_kind") or "invalid")
            if step.get("failure_detail") and step["failure_detail"] not in kinds:
                kinds.append(step["failure_detail"])
        if step.get("repeated"):
            kinds.append("repetition")
            if i and row["steps"][i - 1]["error"]:
                kinds.append("unrevised rejection")
        if i and set(row["steps"][i - 1]["retained"]) - set(step["retained"]):
            kinds.append("context loss")
        if i == len(row["steps"]) - 1:
            if row["premature"]:
                kinds.append("missing evidence")
            if not row["completed"]:
                kinds.append(row["status"])
            elif not row["exact"]:
                kinds.append("wrong conclusion")
                if any(
                    not prior["error"] and prior["action"] in ("lookup", "calculate")
                    for prior in row["steps"][:i]
                ):
                    kinds.append("check observation interpretation")
            elif not row["verified"]:
                kinds.append("unverified milestone")
        if kinds:
            events.append(
                {
                    "step": i,
                    "kinds": kinds,
                    "action": step["action"],
                    "rejected": step["error"],
                }
            )
    return {
        "id": row["id"],
        "earliest": events[0]["step"] if events else None,
        "events": events,
        "source": "runtime"
        if row["status"] in ("timeout", "token_limit", "context_limit")
        else "unresolved",
    }


def observe(
    student: Student, directory: Path, progress: Progress = None
) -> list[Record]:
    with run_lock(directory):
        protocol = _check(student, directory)
        if any(
            (directory / f"{name}.json").exists()
            for name in ("candidate", "selection", "seal", "source")
        ):
            raise ValueError("Study sealed")
        rows = _arm(
            student, directory, protocol, "dev", ADAPTIVE, "B", {}, progress=progress
        )
        _save(
            directory / "failures.json",
            {
                "cases": [
                    localize(r, t) for r, t in zip(rows, tasks("dev"), strict=True)
                ]
            },
        )
        return rows


def development_boundary(case: str, index: int) -> int:
    target = next((i for i, t in enumerate(tasks("dev")) if t.id == case), None)
    if target is None or type(index) is not int or not 0 <= index < ADAPTIVE.max_steps:
        raise ValueError(
            "Unknown development boundary. Choose a case and zero-based step from failures.json."
        )
    return target


def diagnose(
    student: Student, directory: Path, case: str, index: int, progress: Progress = None
) -> Record:
    """Return a development-only diagnostic packet for a manual or SDK teacher."""
    from .counterfactual import probe, replays

    target = development_boundary(case, index)
    with run_lock(directory):
        protocol = _check(student, directory)
        if any(
            (directory / f"{name}.json").exists()
            for name in ("candidate", "selection", "seal", "source")
        ):
            raise ValueError("Study sealed")
        rows = _arm(
            student, directory, protocol, "dev", ADAPTIVE, "B", {}, progress=progress
        )
        dev = tasks("dev")
        if index >= len(rows[target]["steps"]):
            raise ValueError("Unknown development boundary")
        path = directory / f"diagnostic-{target}-{index}.json"
        task, row = dev[target], rows[target]
        identity = digest_json([protocol, row, index])
        if not localize(row, task)["events"]:
            raise ValueError("No observable failure")
        if path.exists():
            report = _load(path)
            if report["identity"] != identity:
                raise ValueError("Diagnostic identity mismatch")
            return report
        if len(list(directory.glob("diagnostic-*.json"))) >= 4:
            raise ValueError("Diagnostic budget exhausted")
        if progress:
            progress("Checking action token sensitivity")
        probes = probe(
            student, protocol["allowed"], task, row["steps"][:index], ADAPTIVE
        )
        if progress:
            progress("Replaying development boundary")
        controls = replays(student, task, row, index, ADAPTIVE, _episode)
        report = {
            "identity": identity,
            "case": case,
            "step": index,
            "question": task.question,
            "original": row,
            "probes": probes,
            "replays": controls,
            "stable": not controls["unchanged"]["changed"],
            "observed": localize(row, task),
            "checkpoint": protocol["checkpoint"],
        }
        _save(path, report)
        return report


def _parse(text: str, diagnostic: Record):
    import json

    from .astra import parse_report
    from .storage import strict_json

    if len(text.encode()) > 8192:
        raise ValueError("Oversized diagnosis")
    report = strict_json(text)
    if not isinstance(report, dict) or set(report) != {
        "case",
        "step",
        "cause",
        "hypotheses",
        "confidence",
        "experiment",
        "policy",
        "tensor",
        "dose",
        "benefit",
        "cost",
        "risk",
    }:
        raise ValueError("Invalid intervention fields")
    if not all(
        isinstance(report[k], str) and 0 < len(report[k].strip()) <= 512
        for k in ("benefit", "cost", "risk")
    ):
        raise ValueError("Explain benefit, cost and regression risk")
    core = {
        k: report[k]
        for k in ("case", "step", "cause", "hypotheses", "confidence", "experiment")
    }
    parse_report(json.dumps(dict(core, harness={}, edits=[])), [diagnostic["original"]])
    if report["step"] != diagnostic["step"] or not diagnostic["stable"]:
        raise ValueError("No matching stable replay")
    policy = report["policy"]
    if not isinstance(policy, dict) or not set(policy) <= {
        "schema",
        "normalize",
        "feedback",
        "finish_feedback",
        "preconditions",
        "retry_limit",
        "plan",
        "compact",
        "evidence_first",
        "verify",
    }:
        raise ValueError("Invalid repair policy")
    parsed = RepairPolicy(adaptive=True, **policy)
    changed = parsed != RepairPolicy(adaptive=True)
    operation = None
    name = report["tensor"]
    if name is not None:
        if not isinstance(name, str) or name not in diagnostic["probes"]["layers"]:
            raise ValueError("Unprobed tensor")
        doses = diagnostic["probes"]["layers"][name]["doses"]
        operation = next(
            (d["operation"] for d in doses if d["dose"] == report["dose"]), None
        )
        if operation is None:
            raise ValueError("Unprobed dose")
    elif report["dose"] is not None:
        raise ValueError("Dose requires a tensor")
    strategy = (
        ("hybrid" if changed else "wsp")
        if operation
        else ("harness" if changed else "none")
    )
    return {
        "strategy": strategy,
        "report": report,
        "policy": asdict(parsed) if changed else None,
        "operation": operation,
    }


def nominate(
    student: Student,
    directory: Path,
    case: str,
    index: int,
    teacher: Teacher,
    progress: Progress = None,
) -> Record:
    """The teacher chooses a measured operation. No arbitrary vectors or prompts."""
    diagnostic = diagnose(student, directory, case, index, progress)
    with run_lock(directory):
        protocol = _check(student, directory)
        if (directory / "candidate.json").exists() or (
            directory / "screen.json"
        ).exists():
            raise ValueError("Interventions locked")
        path = directory / "ledger.json"
        ledger = _load(path) if path.exists() else {"attempts": []}
        attempts = ledger["attempts"]
        if len(attempts) >= protocol["design"]["teacher_calls"]:
            raise ValueError("Teacher budget exhausted")
        memory = [
            {k: r.get(k) for k in ("report", "status", "effect")} for r in attempts
        ]
        attempt: Record = {
            "status": "interrupted",
            "diagnostic": digest_json(diagnostic),
        }
        attempts.append(attempt)
        _save(path, ledger)
        try:
            proposal = teacher.propose(
                {
                    "development": deepcopy(diagnostic),
                    "memory": deepcopy(memory),
                    "budget_remaining": protocol["design"]["teacher_calls"]
                    - len(attempts),
                }
            )
            attempt["cost"] = {
                "teacher": proposal.teacher,
                "seconds": proposal.seconds,
                "input_tokens": proposal.input_tokens,
                "output_tokens": proposal.output_tokens,
            }
            attempt.update(_parse(proposal.text, diagnostic))
            key = digest_json([attempt["operation"], attempt["policy"]])
            if any(a.get("key") == key for a in attempts[:-1]):
                raise ValueError("Duplicate intervention")
            attempt["key"] = key
            if attempt["strategy"] == "none":
                attempt["status"] = "abstained"
                return attempt
            policy = (
                RepairPolicy(**attempt["policy"]) if attempt["policy"] else ADAPTIVE
            )
            patches, _ = compile_patches(
                student, protocol["allowed"], attempt["operation"]
            )
            task = next(t for t in tasks("dev") if t.id == case)
            original = diagnostic["original"]
            _save(path, ledger)
            with checked_patch(student, patches.get("targeted", {})) as record:
                replay = _episode(student, task, policy, original["steps"][:index])
                attempt["tensor_record"] = record
                attempt["assisted"] = dict(replay, assisted=True)
                attempt["effect"] = {
                    "verified": int(replay["verified"]) - int(original["verified"]),
                    "raw_invalid": replay["raw_invalid"] - original["raw_invalid"],
                }
            attempt["status"] = "nominated"
        except Exception as exc:
            attempt["status"] = "rejected " + type(exc).__name__
            raise
        finally:
            _save(path, ledger)
        return attempt


def _pin(path: Path, data: Record) -> Record:
    if path.exists():
        if _load(path) != data:
            raise ValueError(f"Locked {path.stem} changed")
    else:
        _save(path, data)
    return data


def _candidate(directory: Path, protocol: Record, *, seal=False) -> Record:
    ledger = _load(directory / "ledger.json")
    attempt = ledger["attempts"][-1]
    if attempt["status"] not in ("nominated", "abstained"):
        raise ValueError("No completed proposal")
    if attempt["diagnostic"] not in {
        digest_json(_load(p)) for p in directory.glob("diagnostic-*.json")
    }:
        raise ValueError("Missing nomination evidence")
    stamp = {"protocol": digest_json(protocol), "ledger": digest_json(ledger)}
    path = directory / "candidate.json"
    if seal:
        _pin(path, stamp)
    elif _load(path) != stamp:
        raise ValueError("Candidate changed")
    return attempt


def _condition(arm: str, attempt: Record) -> tuple[Policy, str]:
    if arm == "A":
        return Policy(), "original"
    policy = RepairPolicy(**attempt["policy"]) if arm[0] in "CFG" else ADAPTIVE
    if arm[0] in "EG":
        return policy, "random-" + arm[1:]
    return policy, "targeted" if arm in ("D", "F") else "original"


def _controls(arm: str) -> list[str]:
    if arm == "D":
        return ["B", *(f"E{s}" for s in SEEDS)]
    if arm == "F":
        return ["C", "D", *(f"G{s}" for s in SEEDS)]
    return []


def _report(rows: dict[str, list[Record]], regression: bool = False) -> Record:
    comparisons = {}
    rejected = {}
    for arm, data in rows.items():
        if arm == "B":
            continue
        comparisons[arm + "-B"] = stats.compare(data, rows["B"])
        # D may be present only as the component control of a surviving F.
        if arm not in ("C", "D", "F") or (
            arm == "D" and not all(c in rows for c in _controls("D"))
        ):
            continue
        errors = stats.failures(data, rows["B"], regression=regression)
        for other in _controls(arm):
            comparisons[arm + "-" + other] = stats.compare(data, rows[other])
            errors.extend(
                f"vs {other} {e}"
                for e in stats.failures(
                    data, rows[other], weight=True, regression=regression
                )
            )
        rejected[arm] = errors
    return {
        "metrics": {arm: stats.summarize(data) for arm, data in rows.items()},
        "comparisons": comparisons,
        "failures": rejected,
        "pareto": stats.pareto(rows),
        "rows": {arm: digest_json(data) for arm, data in rows.items()},
    }


def _batch(
    student,
    directory,
    protocol,
    attempt,
    split,
    arms,
    progress,
    *,
    screening=False,
    records=None,
):
    operation = attempt["operation"] if "D" in arms else None
    patches, _ = compile_patches(student, protocol["allowed"], operation)
    rows = {}
    native = {}
    for arm in arms:
        policy, key = _condition(arm, attempt)
        with checked_patch(student, patches[key]) as tensors:
            if key == "targeted" and tensors != attempt["tensor_record"]:
                raise ValueError("Intervention changed after nomination")
            if records is not None and tensors != records[arm]:
                raise ValueError("Control drift")
            native[arm] = tensors
            rows[arm] = _arm(
                student,
                directory,
                protocol,
                split,
                policy,
                arm,
                tensors,
                limit=SCREEN if screening else None,
                progress=progress,
            )
    return dict(
        _report(rows, split == "regression"), native=native, proposal=attempt["key"]
    )


def screen(student: Student, directory: Path, progress: Progress = None) -> Record:
    """Seal discovery before comparing both weight families with their controls."""
    with run_lock(directory):
        protocol = _check(student, directory)
        attempt = _candidate(directory, protocol, seal=True)
        arms = ["A", "B"]
        if attempt["policy"]:
            arms.append("C")
        if attempt["operation"]:
            arms.extend(["D", *_controls("D")[1:]])
            if attempt["policy"]:
                arms.extend(["F", *_controls("F")[2:]])
        report = _batch(
            student, directory, protocol, attempt, "dev", arms, progress, screening=True
        )
        return _pin(directory / "screen.json", report)


def evaluate(student: Student, directory: Path, progress: Progress = None) -> Record:
    """Evaluate screen survivors. Select once, without access to final outcomes."""
    screened = screen(student, directory, progress)
    with run_lock(directory):
        protocol = _check(student, directory)
        attempt = _candidate(directory, protocol)
        finalists = ["C"] if attempt["policy"] else []
        for arm in ("D", "F"):
            if screened["failures"].get(arm) == []:
                finalists.append(arm)
        arms = list(
            dict.fromkeys(
                ["B", *finalists, *(c for a in finalists for c in _controls(a))]
            )
        )
        reports = {}
        for split in ("dev", "validation", "regression"):
            names = ["A", *arms] if split == "dev" else arms
            report = _batch(
                student,
                directory,
                protocol,
                attempt,
                split,
                names,
                progress,
                records=screened["native"],
            )
            reports[split] = _pin(directory / f"{split}.json", report)
        eligible = [
            a for a in finalists if all(not r["failures"][a] for r in reports.values())
        ]
        val = reports["validation"]["metrics"]

        def rank(a):
            return (
                val[a]["verified"],
                val[a]["exact"],
                -val[a]["raw_invalid"],
                -val[a]["total_tokens"],
            )

        selected = max(eligible, key=rank, default="B")
        return _pin(
            directory / "selection.json",
            {
                "selected": selected,
                "finalists": finalists,
                "arms": ["A", *arms],
                "screen": digest_json(screened),
                "reports": {k: digest_json(v) for k, v in reports.items()},
                "candidate": digest_json(_load(directory / "candidate.json")),
            },
        )


def _selection(directory: Path) -> Record:
    selection = _load(directory / "selection.json")
    for name, expected in {
        "candidate": selection["candidate"],
        "screen": selection["screen"],
        **selection["reports"],
    }.items():
        data = _load(directory / f"{name}.json")
        if name != "candidate":
            split = "dev" if name == "screen" else name
            for arm, expected_rows in data["rows"].items():
                rows = _load(directory / f"{split}-{arm}.json")["rows"]
                if (
                    digest_json(rows[:SCREEN] if name == "screen" else rows)
                    != expected_rows
                ):
                    raise ValueError("Selection traces changed")
        if expected != digest_json(data):
            raise ValueError("Selection evidence changed")
    return selection


def freeze(student: Student, directory: Path, progress: Progress = None) -> Record:
    """One teacher-free test. A failed selection always falls back to B."""
    with run_lock(directory):
        protocol = _check(student, directory)
        attempt = _candidate(directory, protocol)
        selection = _selection(directory)
        path = directory / "final.json"
        if path.exists():
            return _final(directory, selection)
        if not (directory / "seal.json").exists() and any(
            directory.glob("test-*.json")
        ):
            raise ValueError("Unsealed test data")
        _pin(directory / "seal.json", {"selection": digest_json(selection)})
        report = _batch(
            student,
            directory,
            protocol,
            attempt,
            "test",
            selection["arms"],
            progress,
            records=_load(directory / "screen.json")["native"],
        )
        arm = selection["selected"]
        report.update(
            selection=digest_json(selection),
            selected=arm,
            deployed="B" if report["failures"].get(arm) else arm,
        )
        return _pin(path, report)


def _final(directory: Path, selection: Record) -> Record:
    result = _load(directory / "final.json")
    if result["selection"] != digest_json(selection) or _load(
        directory / "seal.json"
    ) != {"selection": result["selection"]}:
        raise ValueError("Frozen selection changed")
    for arm in selection["arms"]:
        if (
            digest_json(_load(directory / f"test-{arm}.json")["rows"])
            != result["rows"][arm]
        ):
            raise ValueError("Frozen results changed")
    return result


def independent(student: Student, directory: Path, task: Task) -> Record:
    """Execute only the frozen decision on fresh data. Never call a teacher."""
    with run_lock(directory):
        protocol = _check(student, directory)
        attempt = _candidate(directory, protocol)
        final = _final(directory, _selection(directory))
        arm = final["deployed"]
        policy, key = _condition(arm, attempt)
        operation = attempt["operation"] if key == "targeted" else None
        patches, _ = compile_patches(student, protocol["allowed"], operation)
        with checked_patch(student, patches[key]) as record:
            if record != final["native"][arm]:
                raise ValueError("Deployment patch drift")
            return _episode(
                student, task, policy, legacy_feedback=protocol["version"] == 1
            )


def transfer(
    student: Student, directory: Path, source: Path, progress: Progress = None
) -> Record:
    """Measure a locked harness on a second checkpoint. Never import its weights."""
    primary = _load(source / "protocol.json")
    attempt = _candidate(source, primary)
    if not attempt["policy"] or primary["checkpoint"] == student.fingerprint():
        raise ValueError("Transfer needs a locked harness and a different student")
    protocol = lock(student, directory, {})
    with run_lock(directory):
        _pin(
            directory / "source.json",
            {"checkpoint": primary["checkpoint"], "proposal": attempt["key"]},
        )
        report = _batch(
            student,
            directory,
            protocol,
            attempt,
            "dev",
            ["A", "B", "C"],
            progress,
            screening=True,
        )
        return _pin(directory / "transfer.json", report)
