"""Synthetic ReAct smoke cases and paired statistics. Never show the grader to the agent."""

import math
import random
from statistics import fmean

from .react import Task


def suite(split: str, seed: int = 42) -> list[Task]:
    """One instance per family. Split-specific ranges separate even equal seeds."""
    splits = ("dev", "validation", "test")
    if split not in splits or type(seed) is not int:
        raise ValueError("Expected dev, validation or test and an integer seed")
    offset = 100 * (splits.index(split) + 1)
    rng = random.Random(f"{seed}/{split}")
    values = rng.sample(range(offset, offset + 100), 30)
    n, a = values[:2]
    k = rng.randint(2, 9)
    tasks: list[Task] = []

    def add(
        category: str,
        question: str,
        answer: str | int,
        facts: dict[str, str] | None = None,
        required: tuple[str, ...] = (),
        tools: tuple[str, ...] = (),
        *,
        locality: bool = False,
    ) -> None:
        tasks.append(
            Task(
                f"{split}-{category}-{seed}",
                category,
                question,
                str(answer),
                facts or {},
                required,
                tools,
                locality,
            )
        )

    add(
        "math",
        f"{k} crates contain {a} apples each. {n} apples are sold. How many remain?",
        a * k - n,
        locality=True,
    )
    a, b, c = values[2:5]
    first = rng.choice([True, False])
    add(
        "logic",
        f"Runner {a} finished before runner {b}, who finished before runner {c}. "
        f"Who finished {'first' if first else 'last'}? Give only the number.",
        a if first else c,
        locality=True,
    )
    a, b, c = values[5:8]
    add(
        "planning",
        f"Run jobs {b}, {c}, {a}. Job {c} requires job {b} first. "
        f"Job {b} requires job {a} first. Give the execution order as space-separated IDs.",
        f"{a} {b} {c}",
    )
    n, a, b, c = values[8:12]
    add(
        "tool_selection",
        f"Find the current stock of bin {n} and report the total after adding {k}.",
        a + k,
        {f"bin{n}": str(a), f"bin{c}": str(b)},
        (f"bin{n}",),
        ("lookup", "calculate"),
    )
    a = values[12]
    add(
        "tool_arguments",
        f"Use calculate to find the remainder when {a} is divided by {k}.",
        a % k,
        tools=("calculate",),
    )
    n, a, b = values[13:16]
    add(
        "evidence",
        f"What gate is listed on the confirmed ticket {n}? Answer with the number.",
        a,
        {"draft": f"Ticket {n} gate {b}", "confirmed": f"Ticket {n} gate {a}"},
        ("confirmed",),
        ("lookup",),
    )
    a, b, c = values[16:19]
    approved = rng.choice([True, False])
    add(
        "context",
        f"For order {a}, the update supersedes the original only if approved. "
        "What quantity applies? Check both records.",
        b if approved else c,
        {"original": str(c), "update": f"{b}, {'approved' if approved else 'pending'}"},
        ("original", "update"),
        ("lookup", "lookup"),
    )
    n, c = values[19:21]
    add(
        "recovery",
        f"Look up primary{n} first. If missing, try backup{n}. Report the numeric value.",
        c,
        {f"backup{n}": str(c)},
        (f"backup{n}",),
        ("lookup", "lookup"),
    )
    keys = tuple(f"node{i}" for i in values[21:25])
    add(
        "long_horizon",
        f"Follow links from {keys[0]} until a terminal value. Report that number.",
        k,
        dict(zip(keys, (*keys[1:], str(k)), strict=True)),
        keys,
        ("lookup",) * 4,
    )
    a = values[25]
    add(
        "uncertainty",
        f"Bus {a} departs at noon. How many passengers does it carry? "
        "Answer with a number or unknown if unspecified.",
        "unknown",
    )
    agrees = rng.choice([True, False])
    n, a, b = values[26:29]
    add(
        "contradiction",
        f"Station {n} has one platform. One report gives its number as {a}, "
        f"another as {a if agrees else b}. Do they contradict? Answer yes or no.",
        "no" if agrees else "yes",
    )
    n = values[29]
    if split == "dev":
        add("transfer", f"How many seconds are in {n} whole minutes?", n * 60)
    elif split == "validation":
        add("transfer", f"How many full weeks fit in {n} days?", n // 7)
    else:
        add(
            "transfer",
            f"A timer runs for {n} minutes then {k} seconds. Give total seconds.",
            n * 60 + k,
        )
    return tasks


def step_accuracy(task: Task, row: dict) -> float | None:
    """Observable milestones only. Calculator tasks here require one final computation."""
    goals = len(task.required) + task.tools.count("calculate")
    if not goals:
        return None
    valid = [s for s in row["steps"] if not s["error"]]
    found = {s["arguments"]["key"] for s in valid if s["action"] == "lookup"}
    calculated = "calculate" in task.tools and any(
        s["action"] == "calculate" and s["observation"] == task.answer.strip()
        for s in valid
    )
    return (len(found.intersection(task.required)) + calculated) / goals


def _index(rows: list[dict]) -> dict[str, dict]:
    by_id = {row["id"]: row for row in rows}
    if not rows or len(by_id) != len(rows):
        raise ValueError("Expected nonempty episodes with unique identifiers")
    return by_id


def _score(rows: list[dict]) -> dict:
    n = len(rows)
    exact = sum(r["exact"] for r in rows)
    completed = sum(r["completed"] for r in rows)
    return {
        "n": n,
        "exact": exact,
        "accuracy": exact / n if n else None,
        "completed": completed,
        "completion_rate": completed / n if n else None,
    }


def _groups(rows: list[dict]) -> dict[str, list[dict]]:
    return {
        "tool_dependent": [r for r in rows if r["tool_dependent"]],
        "standalone": [r for r in rows if not r["tool_dependent"]],
        "locality": [r for r in rows if r["locality"]],
    }


def summarize(rows: list[dict]) -> dict:
    """Micro counts and per-eligible-episode macro rates, including denominators."""
    _index(rows)
    summary = _score(rows)
    for key in (
        "input_tokens",
        "output_tokens",
        "seconds",
        "invalid_calls",
        "redundant_actions",
        "repeated_summaries",
        "premature",
        "grounded",
    ):
        summary[key] = sum(r.get(key, 0) for r in rows)
    summary["total_tokens"] = summary["input_tokens"] + summary["output_tokens"]
    summary["peak_gib"] = max(
        (r["peak_gib"] for r in rows if r["peak_gib"] is not None), default=None
    )
    for key in (
        "recovered",
        "evidence_recall",
        "context_retention",
        "tool_accuracy",
        "step_accuracy",
    ):
        values = [r[key] for r in rows if r.get(key) is not None]
        metric = "recovery_rate" if key == "recovered" else key
        summary[metric] = fmean(values) if values else None
        summary[metric + "_n"] = len(values)
    summary["groups"] = {k: _score(v) for k, v in _groups(rows).items()}
    summary["categories"] = {
        k: _score([r for r in rows if r["category"] == k])
        for k in sorted({r["category"] for r in rows})
    }
    return summary


def compare(rows: list[dict], baseline: list[dict]) -> dict:
    """Candidate minus control. Hoeffding interval assumes independent case pairs."""
    new, old = _index(rows), _index(baseline)
    if new.keys() != old.keys() or any(
        r[k] != old[i][k]
        for i, r in new.items()
        for k in ("category", "tool_dependent", "locality")
    ):
        raise ValueError("Expected paired episodes with matching categories and roles")

    def effect(group: list[dict]) -> dict:
        n = len(group)
        regressions = [
            r["id"] for r in group if old[r["id"]]["exact"] and not r["exact"]
        ]
        wins = sum(r["exact"] and not old[r["id"]]["exact"] for r in group)
        delta = (wins - len(regressions)) / n if n else None
        interval = None
        if delta is not None:
            # The per-case difference in exact match lies in [-1, 1].
            half = math.sqrt(2 * math.log(40) / n)
            interval = [100 * max(-1, delta - half), 100 * min(1, delta + half)]
        return {
            "n": n,
            "wins": wins,
            "losses": len(regressions),
            "regressions": regressions,
            "delta_pp": 100 * delta if delta is not None else None,
            "paired_ci95_pp": interval,
        }

    groups = {k: effect(v) for k, v in _groups(rows).items()}
    return dict(
        **effect(rows), groups=groups, locality_losses=groups["locality"]["losses"]
    )
