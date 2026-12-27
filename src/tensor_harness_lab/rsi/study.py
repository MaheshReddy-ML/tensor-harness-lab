"""Finite experiment orchestration. Only a policy ID crosses into execution."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from ..backend import MLXStudent, inspect_mlx_snapshot
from ..harness import Harness
from ..storage import run_lock
from . import journal
from .evaluation import RULES, compare, development, failures
from .experiment import Runner, prepare, provenance
from .policy import DEFAULT_LIMITS, Context, Limits, Search


def _pairs(runner: Runner, block: str, candidate: str, controls: set[str]) -> dict:
    return {
        p: compare(runner.cache[block, p], runner.cache[block, candidate])
        for p in sorted(controls)
    }


def _reasons(split: str, pairs: dict, *, confirm: bool = False) -> list[str]:
    return [
        f"{split}/{policy}: {reason}"
        for policy, pair in pairs.items()
        for reason in failures(pair, split, confirm=confirm)
    ]


def _round(
    runner: Runner,
    number: int,
    searches: dict[str, Search],
    seed: int,
    commit: Callable[[dict], None],
) -> tuple[dict, dict[str, Search]]:
    module = runner.module
    fixed = set(module.controls)
    proposals = {
        name: search.next(module, seed if name == "random" else None)
        for name, search in searches.items()
    }
    policies = (
        fixed
        | {s.parent.policy for s in searches.values()}
        | {h.intervention for h in proposals.values()}
    )
    blocks = {
        "dev": "dev",
        "validation": f"validation-{number}",
        "regression": "regression",
    }
    calls = sum(len(runner.blocks[k]) for k in blocks.values())
    plans = {
        name: {
            "parent": searches[name].parent.policy,
            "hypothesis": {
                **asdict(hypothesis),
                "evaluation": "Paired development, fresh validation and unrelated regression under rule set 1.",
                "candidate_budget": {"calls": calls, "tokens": calls * module.window},
            },
        }
        for name, hypothesis in proposals.items()
    }
    commit({"number": number, "strategies": plans})
    observations = {
        split: runner.measure(key, policies) for split, key in blocks.items()
    }
    next_searches = {}
    records = {}
    for name, search in searches.items():
        hypothesis = proposals[name]
        trial = hypothesis.intervention
        parent = search.parent.policy
        pairs = {
            split: _pairs(runner, key, trial, fixed | {parent})
            for split, key in blocks.items()
        }
        reasons = [
            r for split, results in pairs.items() for r in _reasons(split, results)
        ]
        measured = development(trial, runner.cache["dev", trial])
        updated = search.advance(measured, not reasons)
        next_searches[name] = updated
        records[name] = {
            **plans[name],
            "pairs": pairs,
            "reasons": reasons,
            "inherited": updated.parent.policy,
        }
    return {
        "number": number,
        "strategies": records,
        "observations": observations,
        "used": runner.costs(),
    }, next_searches


def _selection(rounds: list[dict], name: str) -> dict:
    for row in reversed(rounds):
        trial = row["strategies"][name]
        if not trial["reasons"]:
            return {
                "selected": trial["inherited"],
                "generation": row["number"],
                "parent": trial["parent"],
                "diagnostic": None,
            }
    last = rounds[-1]["strategies"][name]
    return {
        "selected": last["parent"],
        "generation": 0,
        "parent": last["parent"],
        "diagnostic": last["hypothesis"]["intervention"],
    }


def _test(runner: Runner, seal: dict) -> dict:
    arms = {
        name: seal[name]["diagnostic"] or seal[name]["selected"]
        for name in ("guided", "random")
    }
    fixed = set(runner.module.controls)
    prior = seal["guided"]["parent"]
    observed = runner.measure("test", fixed | set(arms.values()) | {prior})
    return {
        "observations": observed,
        "tested": arms,
        "guided": _pairs(
            runner, "test", arms["guided"], fixed | {prior, seal["random"]["selected"]}
        ),
        "random": _pairs(runner, "test", arms["random"], fixed),
        "guided_vs_random_trial": compare(
            runner.cache["test", arms["random"]], runner.cache["test", arms["guided"]]
        ),
    }


def _decision(lock: dict, rounds: list[dict], seal: dict, test: dict) -> list[str]:
    """Recompute eligibility at review time. Diagnostic outcomes can never qualify."""
    if (
        lock["rules"] != RULES
        or lock["module"] != Context.version
        or test["fingerprint"] != lock["fingerprint"]
        or any(seal[name] != _selection(rounds, name) for name in ("guided", "random"))
    ):
        raise ValueError("Protocol, selection or model identity changed")
    selection = seal["guided"]
    if not selection["generation"]:
        return ["No guided trial passed screening. Test comparison is diagnostic only."]
    trial = rounds[selection["generation"] - 1]["strategies"]["guided"]
    controls = set(Context.controls) | {selection["parent"]}
    if (
        selection["selected"] not in Context.candidates
        or test["tested"]["guided"] != selection["selected"]
        or trial["hypothesis"]["intervention"] != selection["selected"]
        or test["guided"].keys() != controls | {seal["random"]["selected"]}
        or any(
            trial["pairs"][s].keys() != controls
            for s in ("dev", "validation", "regression")
        )
    ):
        raise ValueError("Missing paired controls or mismatched finalist")
    return [
        *_reasons("dev", trial["pairs"]["dev"]),
        *_reasons("validation", trial["pairs"]["validation"], confirm=True),
        *_reasons("regression", trial["pairs"]["regression"]),
        *_reasons("test", test["guided"], confirm=True),
    ]


def _execute(
    runner: Runner,
    directory: Path,
    lock: dict,
    refresh: Callable[[], str],
    progress: Callable[[str], None] | None,
) -> None:
    log: list[dict] = []
    journal.append(directory, log, "lock", lock)
    rounds: list[dict] = []
    try:
        if progress:
            progress("baseline")
        journal.append(directory, log, "warmup", runner.warmup())
        initial = runner.module.initial
        runner.measure("dev", set(runner.module.controls))
        base = Search(development(initial, runner.cache["dev", initial]))
        searches = {"guided": base, "random": base}
        plateau = 0
        stop = "generation limit"
        for number in range(1, runner.limits.generations + 1):
            if progress:
                progress(f"Generation {number} of {runner.limits.generations}")
            row, searches = _round(
                runner,
                number,
                searches,
                lock["seed"],
                lambda proposal: journal.append(directory, log, "proposal", proposal),
            )
            journal.append(directory, log, "generation", row)
            rounds.append(row)
            if all(v["reasons"] for v in row["strategies"].values()):
                plateau += 1
            else:
                plateau = 0
            if plateau >= runner.limits.patience:
                stop = "plateau limit"
                break
        seal = {"stop": stop, **{name: _selection(rounds, name) for name in searches}}
        journal.append(directory, log, "seal", seal)
        if progress:
            progress("Sealed test")
        test = _test(runner, seal)
        test["fingerprint"] = refresh()
        runner.check_time()
        test["used"] = runner.costs()
        test["reasons"] = _decision(lock, rounds, seal, test)
        journal.append(directory, log, "test", test)
    except (Exception, KeyboardInterrupt) as exc:
        journal.append(
            directory,
            log,
            "failed",
            {"error": type(exc).__name__, "used": runner.costs()},
        )
        raise


def run(
    path: Path,
    directory: Path,
    model: Path,
    *,
    limits: Limits = DEFAULT_LIMITS,
    seed: int = 17,
    against: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Run once, in a fresh directory. CLI also supervises hard wall time."""
    start = time.monotonic()
    module = Context()
    blocks, lock = prepare(path, limits, seed, module, against)
    if int(inspect_mlx_snapshot(model)["context_limit"]) < module.window:
        raise ValueError("Snapshot context is too small")
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    with run_lock(directory):
        if progress:
            progress("loading-student")
        student = MLXStudent(
            model, thinking=False, memory_mib=int(RULES["memory_gib"]) * 1024
        )
        lock.update(fingerprint=student.fingerprint(), runtime=provenance())
        runner = Runner(module, student, blocks, limits, seed, start)
        _execute(
            runner, directory, lock, lambda: student.fingerprint(refresh=True), progress
        )
    return report(directory)


def _review(log: list[dict]) -> dict:
    events = {e["kind"]: e["data"] for e in log}
    lock = events["lock"]
    rounds = [e["data"] for e in log if e["kind"] == "generation"]
    proposals = [e["data"] for e in log if e["kind"] == "proposal"]
    for i, row in enumerate(rounds):
        if (
            proposals[i]["number"] != i + 1
            or row["number"] != i + 1
            or any(
                row["strategies"][name][key] != proposals[i]["strategies"][name][key]
                for name in ("guided", "random")
                for key in ("parent", "hypothesis")
            )
        ):
            raise ValueError("Trial disagrees with the recorded proposal")
    test = events.get("test")
    if test is not None and test["reasons"] != _decision(
        lock, rounds, events["seal"], test
    ):
        raise ValueError("Recorded test verdict disagrees with the protected evaluator")
    if "approve" in events and (
        test is None
        or test["reasons"]
        or events["approve"]["policy"] != events["seal"]["guided"]["selected"]
    ):
        raise ValueError("Approval disagrees with the protected evaluator")
    return {
        "stage": log[-1]["kind"],
        "warmup": events.get("warmup"),
        "pending": proposals[-1] if len(proposals) > len(rounds) else None,
        "digest": log[-1]["digest"],
        "active": events["approve"]["policy"]
        if log[-1]["kind"] == "approve"
        else lock["initial"],
        "eligible": test is not None and not test["reasons"],
        "lock": lock,
        "generations": rounds,
        "seal": events.get("seal"),
        "test": test,
        "failed": events.get("failed"),
    }


def report(directory: Path) -> dict:
    """Read the verified prefix, even after an interruption. Never re-run test."""
    return _review(journal.read(directory))


def review(directory: Path, *, digest: str, rollback: bool = False) -> dict:
    """Operator-only, one local approval and optional restoration of the original."""
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Expected an existing run directory")
    with run_lock(directory):
        log = journal.read(directory)
        result = _review(log)
        if result["digest"] != digest:
            raise ValueError("Review the current experiment digest first")
        if rollback:
            if result["stage"] != "approve":
                raise ValueError("No active approval to roll back")
            policy = result["lock"]["initial"]
        else:
            if result["stage"] != "test" or not result["eligible"]:
                raise ValueError("This experiment is ineligible for approval")
            policy = result["seal"]["guided"]["selected"]
        journal.append(
            directory, log, "rollback" if rollback else "approve", {"policy": policy}
        )
        return _review(log)


def restore(directory: Path, fingerprint: str) -> Harness:
    """Restore the active research policy only for its measured base."""
    result = report(directory)
    if result["lock"]["fingerprint"] != fingerprint:
        raise ValueError("Mismatched base fingerprint")
    module = Context()
    if result["lock"]["module"] != module.version or result["lock"]["policies"][
        result["active"]
    ] != module.configuration(result["active"]):
        raise ValueError("The active policy changed since measurement")
    return module.harness(result["active"])
