"""Aggregate-only views for operators. Never import saved results into search."""

from pathlib import Path
from typing import TypedDict


class Arm(TypedDict):
    policy: str
    n: int
    exact: int
    verified: int
    tokens: int
    tokens_per_verified: float | None
    seconds: float
    peak_gib: float | None
    mean_utilization: float | None
    diagnoses: dict[str, int]
    completed: int | None
    attempted_actions: int | None
    raw_invalid: int | None
    retries: int | None


class Comparison(TypedDict):
    module: str
    split: str
    generation: int | None
    strategy: str
    timing: str
    fixture: bool
    diagnostic: bool
    baseline: Arm
    candidate: Arm
    exact: dict[str, int]
    verified: dict[str, int]


def _arm(policy: str, row: dict) -> Arm:
    return {
        "policy": policy,
        "n": row["n"],
        "exact": row["exact"],
        "verified": row["verified"],
        "tokens": row["tokens"] if "tokens" in row else row["total_tokens"],
        "tokens_per_verified": row["tokens_per_verified"],
        "seconds": row["seconds"],
        "peak_gib": row["peak_gib"],
        "mean_utilization": row.get("mean_utilization"),
        "diagnoses": row["diagnoses"] if "diagnoses" in row else row["diagnostics"],
        "completed": row.get("completed"),
        "attempted_actions": row.get("attempted_actions"),
        "raw_invalid": row.get("raw_invalid"),
        "retries": row.get("retries"),
    }


def react_comparisons(directory: Path) -> list[Comparison]:
    """Recheck independent pack episodes without revealing case IDs or source text."""
    from .pack import pack_check

    checked = pack_check(directory)
    return [
        Comparison(
            module="react-pack-v1",
            split=split,
            generation=None,
            strategy="paired",
            timing="episode",
            fixture=checked["fixture"],
            diagnostic=False,
            baseline=_arm("baseline", pair["baseline"]),
            candidate=_arm("candidate", pair["candidate"]),
            exact=pair["exact"],
            verified=pair["verified"],
        )
        for split, pair in checked["splits"].items()
    ]


def context_comparisons(directory: Path) -> list[Comparison]:
    """Compare against each parent, then the initial control on sealed test."""
    from .rsi.study import report

    result = report(directory)
    if not result["test"]:
        raise ValueError("A completed context experiment is required")
    rows: list[Comparison] = []

    def add(name, generation, split, arms, control, policy, pair, diagnostic=False):
        rows.append(
            Comparison(
                module=result["lock"]["module"],
                split=split,
                generation=generation,
                strategy=name,
                timing="inference",
                fixture=False,
                diagnostic=diagnostic,
                baseline=_arm(control, arms[control]),
                candidate=_arm(policy, arms[policy]),
                exact=pair["exact"],
                verified=pair["verified"],
            )
        )

    for row in result["generations"]:
        for strategy, trial in row["strategies"].items():
            parent = trial["parent"]
            for split, arms in row["observations"].items():
                add(
                    strategy,
                    row["number"],
                    split,
                    arms,
                    parent,
                    trial["hypothesis"]["intervention"],
                    trial["pairs"][split][parent],
                )
    test = result["test"]
    initial = result["lock"]["initial"]
    for strategy, policy in test["tested"].items():
        selection = result["seal"][strategy]
        add(
            strategy,
            selection["generation"] or len(result["generations"]),
            "test",
            test["observations"],
            initial,
            policy,
            test[strategy][initial],
            selection["diagnostic"] is not None,
        )
    return rows
