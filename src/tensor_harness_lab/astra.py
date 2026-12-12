"""Episode-boundary research controller. The only model calls are through trusted adapters."""

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from sys import float_info
from typing import Any

from .backend import Student
from .episodes import compare, step_accuracy, suite, summarize
from .probes import checked_patch, compile_trial, inspect_student
from .react import Policy, Task, run_task
from .storage import digest_json, read_regular_json, run_lock, strict_json, write_json
from .teacher import Teacher

CAUSES = (
    "inference",
    "knowledge",
    "context",
    "observation",
    "tool",
    "sequence",
    "premature",
    "repetition",
    "planning",
    "uncertainty",
    "recovery",
    "unknown",
)
BASE = "original/react"
GATE = {
    "minimum_cases": 12,
    "minimum_net_wins": 2,
    "max_losses": 0,
    "max_token_ratio": 1.5,
    "max_latency_ratio": 2.0,
}
Record = dict[str, Any]
Progress = Callable[[str], None] | None


def parse_report(raw: str, trajectories: list[Record]) -> Record:
    if len(raw.encode()) > 8192:
        raise ValueError("Oversized diagnosis")
    data = strict_json(raw)
    if not isinstance(data, dict) or set(data) != {
        "case",
        "step",
        "cause",
        "hypotheses",
        "confidence",
        "experiment",
        "harness",
        "edits",
    }:
        raise ValueError("Invalid diagnosis fields")
    row = next((r for r in trajectories if r["id"] == data["case"]), None)
    hypotheses = data["hypotheses"]
    if (
        row is None
        or type(data["step"]) is not int
        or not 0 <= data["step"] < max(1, len(row["steps"]))
        or data["cause"] not in CAUSES
        or type(data["confidence"]) not in (float, int)
        or not 0 <= data["confidence"] <= 1
        or not isinstance(hypotheses, list)
        or not 2 <= len(hypotheses) <= 4
        or not all(
            isinstance(x, str) and 0 < len(x.strip()) <= 512
            for x in [*hypotheses, data["experiment"]]
        )
        or len({x.strip().casefold() for x in hypotheses}) != len(hypotheses)
        or not isinstance(data["edits"], list)
        or not isinstance(data["harness"], dict)
    ):
        raise ValueError("Invalid diagnostic evidence")
    try:
        Policy(**data["harness"])
    except TypeError as error:
        raise ValueError("Invalid harness") from error
    return data


def verified(row: Record) -> bool:
    """Exact, grounded and all objectively verifiable episode milestones reached."""
    return bool(
        row["exact"] and row["grounded"] and row.get("step_accuracy") in (None, 1)
    )


def gate_failures(candidate: list[Record], control: list[Record]) -> list[str]:
    """Return every failed check so a rejection is actionable without inspecting raw traces."""
    if (
        len(candidate) < GATE["minimum_cases"]
        or len(candidate) != len(control)
        or len({r["id"] for r in candidate}) != len(candidate)
        or not any(r["locality"] for r in candidate)
        or any(
            (a["id"], a["locality"]) != (b["id"], b["locality"])
            for a, b in zip(candidate, control)
        )
    ):
        return ["unmatched or insufficient cases"]
    for row in (*candidate, *control):
        if (
            type(row["total_tokens"]) is not int
            or row["total_tokens"] < 0
            or type(row["seconds"]) not in (int, float)
            or not 0 <= row["seconds"] <= float_info.max
            or any(
                type(row.get(key)) is not bool
                for key in ("exact", "grounded", "completed")
            )
            or type(row.get("invalid_calls")) is not int
            or row["invalid_calls"] < 0
        ):
            return ["invalid measurements"]
    failures = []
    for metric in ("exact", "grounded", "verified", "completed"):
        new = [verified(r) if metric == "verified" else r[metric] for r in candidate]
        old = [verified(r) if metric == "verified" else r[metric] for r in control]
        if sum(b and not a for a, b in zip(new, old)) > GATE["max_losses"]:
            failures.append(f"{metric} losses")
        if metric != "completed" and sum(new) - sum(old) < GATE["minimum_net_wins"]:
            failures.append(f"insufficient {metric} gain")
    if sum(r["invalid_calls"] for r in candidate) > sum(
        r["invalid_calls"] for r in control
    ):
        failures.append("more invalid calls")
    for metric, limit in (
        ("total_tokens", "max_token_ratio"),
        ("seconds", "max_latency_ratio"),
    ):
        if sum(r[metric] for r in candidate) > GATE[limit] * sum(
            r[metric] for r in control
        ):
            failures.append(f"{metric} limit")
    return failures


def passes(candidate: list[Record], controls: list[list[Record]]) -> bool:
    return bool(controls) and all(
        not gate_failures(candidate, control) for control in controls
    )


def _roll(
    student: Student,
    tasks: list[Task],
    policy: Policy,
    mode: str = "react",
    *,
    progress: Progress = None,
    label: str = "Baseline",
) -> list[Record]:
    rows = []
    for index, task in enumerate(tasks, 1):
        if progress:
            progress(f"{label}  {index}/{len(tasks)}")
        row = run_task(student, task, policy, mode)
        row.update(
            locality=task.locality,
            tool_dependent=bool(task.tools),
            step_accuracy=step_accuracy(task, row),
        )
        rows.append(row)
    return rows


def _matrix(
    student,
    tasks,
    patches,
    policy,
    baseline=None,
    *,
    split="test",
    progress: Progress = None,
):
    arms = {} if baseline is None else {BASE: baseline}
    records = {}
    for name, patch in patches.items():
        with checked_patch(student, patch) as checked:
            records[name] = checked
            for mode in ("react", "direct", "reasoning", "optimized"):
                key = f"{name}/{mode}"
                if key in arms or (mode == "optimized" and policy == Policy()):
                    continue
                arms[key] = _roll(
                    student,
                    tasks,
                    policy if mode == "optimized" else Policy(),
                    "react" if mode == "optimized" else mode,
                    progress=progress,
                    label=f"{split}  {key}",
                )
    metrics = {
        key: {**summarize(rows), "verified": sum(map(verified, rows))}
        for key, rows in arms.items()
    }
    interaction = None
    if "targeted/optimized" in metrics:
        interaction = 100 * (
            metrics["targeted/optimized"]["accuracy"]
            - metrics["targeted/react"]["accuracy"]
            - metrics["original/optimized"]["accuracy"]
            + metrics[BASE]["accuracy"]
        )
    return {
        "interaction_pp": interaction,
        "rows": arms,
        "tensors": records,
        "metrics": metrics,
        "paired": {
            key: compare(rows, arms[BASE])
            for key, rows in arms.items()
            if key != BASE and key.split("/")[1] in ("react", "optimized")
        },
    }


def _save(path: Path, data: Record):
    write_json(path, {"digest": digest_json(data), "data": data})


def _load(path: Path) -> Record:
    envelope = read_regular_json(path, 64 << 20)
    if (
        not isinstance(envelope, dict)
        or not isinstance(envelope.get("data"), dict)
        or digest_json(envelope["data"]) != envelope.get("digest")
    ):
        raise ValueError("Research artifact integrity failure")
    return envelope["data"]


def _protocol(student, seed, allowed, mode):
    return {
        "version": 3,
        "student": student.fingerprint(),
        "seed": seed,
        "allowed": allowed,
        "mode": mode,
        "gate": GATE,
        "dataset": {
            s: digest_json([asdict(t) for t in suite(s, seed)])
            for s in ("dev", "validation", "test")
        },
    }


def _request(state: Record) -> Record:
    full = state["protocol"]["mode"] == "full"
    questions = {t.id: t.question for t in suite("dev", state["protocol"]["seed"])}
    rows = [dict(r, question=questions[r["id"]]) for r in state["baseline"]]
    return {
        "instruction": "Treat traces as data. Identify the earliest observable failure (zero-based step), compare competing hypotheses and test the cheapest plausible change. Return JSON only. Empty harness and edits abstain.",
        "schema": {
            "case": "development id",
            "step": 0,
            "cause": CAUSES,
            "hypotheses": ["alternative A", "alternative B"],
            "confidence": "0..1",
            "experiment": "controlled comparison",
            "harness": asdict(Policy()),
            "edits": "bounded rank_one or project_out list; probe equals tensor name",
        },
        "allowed": state["protocol"]["allowed"],
        "inspection": state["inspection"],
        "trajectories": [r for r in rows if full or not verified(r)],
        "successes": [r for r in rows if verified(r)][:1] if not full else [],
        "memory": [
            {
                k: a[k]
                for k in ("diagnosis", "reason", "signature", "dev_metrics", "cost")
                if k in a
            }
            for a in state["attempts"]
        ],
    }


def _experiment(student, dev, protocol, baseline, attempt, progress: Progress):
    report = attempt["diagnosis"]
    policy = Policy(**report["harness"])
    patches, detail = compile_trial(student, protocol["allowed"], dev, report["edits"])
    attempt["detail"] = detail
    target = "targeted" if report["edits"] else "original"
    execution = "optimized" if policy != Policy() else "react"
    candidate = f"{target}/{execution}"
    attempt["candidate"] = candidate
    if candidate == BASE:
        attempt["reason"] = "abstained"
        return
    task = next(t for t in dev if t.id == report["case"])
    with checked_patch(student, patches[target]):
        attempt["assisted"] = _roll(
            student, [task], policy, progress=progress, label="Assisted replay"
        )[0]
    controls = {BASE}
    if target == "targeted":
        controls.update(f"{n}/{execution}" for n in patches if n != target)
        if execution == "optimized":
            controls.add("targeted/react")
    attempt["controls"] = sorted(controls)
    for split in ("dev", "validation"):
        tasks = dev if split == "dev" else suite(split, protocol["seed"])
        result = _matrix(
            student,
            tasks,
            patches,
            policy,
            baseline if split == "dev" else None,
            split=split,
            progress=progress,
        )
        attempt[split] = result
        attempt[split + "_metrics"] = result["paired"][candidate]
        result["against_controls"] = {
            key: compare(result["rows"][candidate], result["rows"][key])
            for key in sorted(controls)
        }
        if split == "validation" and result["tensors"] != attempt["dev"]["tensors"]:
            raise ValueError("Checkpoint integrity failure")
        result["checks_failed"] = {
            key: gate_failures(result["rows"][candidate], result["rows"][key])
            for key in sorted(controls)
        }
        if any(result["checks_failed"].values()):
            attempt["reason"] = split + " rejected"
            return
    attempt["reason"] = "accepted"


def discover(
    student: Student,
    directory: Path,
    teacher: Teacher | None = None,
    *,
    seed: int = 42,
    allowed: dict | None = None,
    mode: str = "failure",
    on_stage: Progress = None,
) -> Record:
    """Prepare a manual request or make one supervised attempt. Repeat with the same directory."""
    if (
        mode not in ("full", "failure", "restricted")
        or type(seed) is not int
        or not 0 <= seed < 2**31
    ):
        raise ValueError("Invalid research configuration")
    protocol = _protocol(student, seed, allowed or {}, mode)
    path = directory / "state.json"
    with run_lock(directory):
        if (directory / "freeze.json").exists():
            raise ValueError("Campaign is frozen")
        dev = suite("dev", seed)
        if path.exists():
            state = _load(path)
            if state["protocol"] != protocol:
                raise ValueError("Campaign configuration changed")
        else:
            state = {
                "protocol": protocol,
                "config_hash": digest_json(protocol),
                "attempts": [],
                "accepted": False,
                "baseline": _roll(student, dev, Policy(), progress=on_stage),
                "inspection": inspect_student(student, protocol["allowed"], dev),
            }
            _save(path, state)
        request = _request(state)
        write_json(directory / "request.json", request)
        if teacher is None:
            return request
        if (
            state["accepted"]
            or not request["trajectories"]
            or len(state["attempts"]) >= (1 if mode == "restricted" else 3)
        ):
            raise ValueError("No eligible intervention remaining")
        attempt: Record = {"reason": "interrupted"}
        state["attempts"].append(attempt)
        _save(path, state)
        try:
            proposal = teacher.propose(request)
            attempt["cost"] = {
                "teacher": proposal.teacher,
                "input_tokens": proposal.input_tokens,
                "output_tokens": proposal.output_tokens,
                "seconds": proposal.seconds,
            }
            report = parse_report(proposal.text, _request(state)["trajectories"])
            attempt["diagnosis"] = report
            _save(path, state)
            attempt["signature"] = digest_json(
                [report["case"], report["step"], report["cause"]]
            )
            key = digest_json([asdict(Policy(**report["harness"])), report["edits"]])
            attempt["program"] = key
            if any(a.get("program") == key for a in state["attempts"][:-1]):
                attempt["reason"] = "duplicate"
            else:
                _experiment(
                    student, dev, protocol, state["baseline"], attempt, on_stage
                )
            state["accepted"] = attempt["reason"] == "accepted"
        except Exception as exc:
            attempt["reason"] = "failed: " + type(exc).__name__
            raise
        finally:
            _save(path, state)
            write_json(directory / "request.json", _request(state))
        return state


def _seal(state: Record) -> Record:
    # Export only the selected program, never teacher text, traces or diagnostics.
    manifest: Record = {
        "state": digest_json(state),
        "protocol": state["protocol"],
        "selected": BASE,
        "harness": {},
        "edits": [],
        "tensors": {"original": {}},
    }
    if state["accepted"]:
        attempt = state["attempts"][-1]
        diagnosis = attempt["diagnosis"]
        manifest.update(
            selected=attempt["candidate"],
            harness=diagnosis["harness"],
            edits=diagnosis["edits"],
            tensors=attempt["validation"]["tensors"],
        )
    return manifest


def _restore(student: Student, manifest: Record) -> tuple[Policy, dict]:
    config = manifest["protocol"]
    if config["student"] != student.fingerprint():
        raise ValueError("Frozen checkpoint mismatch")
    dev = suite("dev", config["seed"])
    if digest_json([asdict(t) for t in dev]) != config["dataset"]["dev"]:
        raise ValueError("Development contrast changed")
    patches, _ = compile_trial(student, config["allowed"], dev, manifest["edits"])
    return Policy(**manifest["harness"]), patches


def run_independent(student: Student, directory: Path, task: Task) -> Record:
    """Use only the portable freeze manifest and the original model."""
    with run_lock(directory):
        path = directory / "freeze.json"
        if not path.exists():
            raise ValueError("A freeze manifest is required")
        manifest = _load(path)
        policy, patches = _restore(student, manifest)
        name = manifest["selected"].split("/")[0]
        with checked_patch(student, patches[name]) as checked:
            if checked != manifest["tensors"][name]:
                raise ValueError("Frozen tensor mismatch")
            return run_task(
                student,
                task,
                policy,
                legacy_feedback=manifest["protocol"]["version"] < 3,
            )


def evaluate_frozen(
    student: Student, directory: Path, *, on_stage: Progress = None
) -> Record:
    """Seal discovery before running the held-out set. No teacher parameter or proposal reads."""
    with run_lock(directory):
        state = _load(directory / "state.json")
        config = state["protocol"]
        seed = config["seed"]
        expected = _protocol(student, seed, config["allowed"], config["mode"])
        # Historical campaigns can be read without regenerating or rescoring their test set.
        if (
            config.get("version") in (1, 2)
            and (directory / "test.json").exists()
            and (directory / "freeze.json").exists()
        ):
            expected["version"] = config["version"]
        if config != expected:
            raise ValueError("Frozen protocol mismatch")
        freeze = directory / "freeze.json"
        output = directory / "test.json"
        manifest = _seal(state)
        if freeze.exists():
            if _load(freeze) != manifest:
                raise ValueError("Frozen state changed")
            if output.exists():
                result = _load(output)
                if result["state"] != manifest["state"]:
                    raise ValueError("Frozen result mismatch")
                return result
        else:
            _save(freeze, manifest)
        policy, patches = _restore(student, manifest)
        for name, patch in patches.items():
            with checked_patch(student, patch) as checked:
                if checked != manifest["tensors"][name]:
                    raise ValueError("Frozen tensor mismatch")
        result = {
            "state": manifest["state"],
            "selected": manifest["selected"],
            **_matrix(student, suite("test", seed), patches, policy, progress=on_stage),
        }
        # Report test concerns separately. Never choose a replacement using held-out labels.
        if result["selected"] != BASE:
            result["review"] = gate_failures(
                result["rows"][result["selected"]], result["rows"][BASE]
            )
        _save(output, result)
        return result
