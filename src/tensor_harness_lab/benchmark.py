"""Paired benchmark and regression accounting."""

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from unicodedata import decimal

from .harness import Harness, Telemetry, answer, json_object, validate_context_input
from .storage import read_bytes, redact, strict_json, write_json


@dataclass(frozen=True)
class Task:
    id: str
    question: str
    documents: dict[str, str]
    answer: str
    support: tuple[str, ...] = ()
    group: str = "primary"
    budget: int | None = None

    def __post_init__(self):
        if not all(
            isinstance(x, str) and x.strip()
            for x in (self.id, self.question, self.answer, self.group)
        ):
            raise ValueError("id, question, answer and group must be nonempty strings")
        validate_context_input(self.question, self.documents)
        if self.budget is not None and (
            type(self.budget) is not int or not 32 <= self.budget <= 131072
        ):
            raise ValueError("Invalid per-task budget")
        if (
            not isinstance(self.support, (tuple, list))
            or not all(isinstance(key, str) for key in self.support)
            or not set(self.support) <= self.documents.keys()
        ):
            raise ValueError("Support must contain existing source IDs")

    def identity(self):
        return hashlib.sha256(
            json.dumps([self.question, self.documents], sort_keys=True).encode()
        ).hexdigest()


def load_tasks_with_digest(path: Path) -> tuple[tuple[Task, ...], str]:
    """Return the validated tasks and checksum of the same source bytes."""
    payload = read_bytes(path, 64 * 1024 * 1024)
    raw = strict_json(payload)
    if not isinstance(raw, list) or not raw:
        raise ValueError("A benchmark must contain a nonempty list of tasks")
    if len(raw) > 100000 or any(not isinstance(row, dict) for row in raw):
        raise ValueError("Expected at most 100,000 task objects")
    tasks = tuple(Task(**row) for row in raw)
    verify_splits(tasks)
    return tasks, hashlib.sha256(payload).hexdigest()


def load_tasks(path: Path) -> tuple[Task, ...]:
    return load_tasks_with_digest(path)[0]


def verify_splits(*splits):
    ids: set[str] = set()
    content: set[str] = set()
    for split in splits:
        current_ids = {x.id for x in split}
        current_content = {x.identity() for x in split}
        if (
            len(current_ids) != len(split)
            or len(current_content) != len(split)
            or current_ids & ids
            or current_content & content
        ):
            raise ValueError(
                "Split case IDs and question/document pairs must be unique"
            )
        ids |= current_ids
        content |= current_content


def norm(value):
    text = str(value).strip().casefold()
    if any(ch.isdecimal() for ch in text):
        # Keep punctuation in numeric expressions, units and identifiers.
        # Removing it can turn a negative into a positive or change an exponent.
        number = text.replace("−", "-")
        if not number.isascii():
            number = "".join(
                str(decimal(ch)) if ch.isdecimal() else ch for ch in number
            )
        if re.fullmatch(r"[+-]?[0-9]+", number):
            digits = number.lstrip("+-").lstrip("0")
            return ("-" if number.startswith("-") else "") + digits if digits else "0"
        if re.fullmatch(r"[+-]?[0-9]*\.[0-9]+", number):
            return number.removeprefix("+")
        return " ".join(number.split())
    return " ".join(re.findall(r"\w+", text))


@dataclass(frozen=True)
class Result:
    id: str
    group: str
    exact: bool
    grounded: bool | None
    hits: int
    expected: int
    submitted: int
    visible: int
    schema_ok: bool
    raw: str
    decisions: list
    telemetry: Telemetry
    budget: int


def evaluate(student, harness: Harness, tasks):
    outputs = []
    for task in tasks:
        policy = (
            replace(harness, budget=task.budget) if task.budget is not None else harness
        )
        raw, sources, decisions, telemetry = answer(
            student, policy, task.question, task.documents
        )
        obj = json_object(raw)
        pred, keys = obj.get("answer"), obj.get("citations")
        valid_answer = isinstance(pred, (str, int)) and type(pred) is not bool
        normalized = norm(pred) if valid_answer else ""
        correct = bool(normalized) and normalized == norm(task.answer)
        refs = (
            {str(k) for k in keys if type(k) in (str, int)}
            if isinstance(keys, list)
            else set()
        )
        support = set(task.support)
        hits = len(support & set(sources) & refs)
        outputs.append(
            Result(
                task.id,
                task.group,
                correct,
                correct and hits == len(support) if support else None,
                hits,
                len(support),
                len(refs),
                len(support & set(sources)),
                valid_answer and isinstance(keys, list),
                redact(raw),
                decisions,
                telemetry,
                policy.budget,
            )
        )
    return outputs


def summarize(rows):
    groups = Counter(row.group for row in rows)
    exact_by_group = Counter(row.group for row in rows if row.exact)
    peaks = [r.telemetry["peak"] for r in rows if r.telemetry["peak"] is not None]
    return {
        "n": len(rows),
        "exact": sum(r.exact for r in rows),
        "grounded": sum(r.grounded is True for r in rows),
        "grounding_eligible": sum(r.grounded is not None for r in rows),
        "support_hits": sum(r.hits for r in rows),
        "support_expected": sum(r.expected for r in rows),
        "support_visible": sum(r.visible for r in rows),
        "citations_submitted": sum(r.submitted for r in rows),
        "schema_accepted": sum(r.schema_ok for r in rows),
        "input_tokens": sum(r.telemetry["input"] for r in rows),
        "output_tokens": sum(r.telemetry["output"] for r in rows),
        "seconds": sum(r.telemetry["seconds"] for r in rows),
        "inference_calls": sum(r.telemetry.get("calls", 0) for r in rows),
        "mean_peak_context_utilization": (
            sum(r.telemetry.get("context_utilization", 0) for r in rows) / len(rows)
            if rows
            else None
        ),
        "processed_tokens": (
            sum(r.telemetry["processed_tokens"] for r in rows)
            if rows
            and all(r.telemetry.get("processed_tokens") is not None for r in rows)
            else None
        ),
        "peak_gib": max(peaks, default=None),
        "actions": dict(
            Counter(
                f"{event['actor']}.{event['action']}"
                for r in rows
                for event in r.decisions
            )
        ),
        "groups": {
            g: {"n": n, "correct": exact_by_group[g]} for g, n in sorted(groups.items())
        },
    }


def compare(old, new):
    matched = [(a, b) for a, b in zip(old, new, strict=True)]
    if not matched or any(
        (a.id, a.group, a.budget) != (b.id, b.group, b.budget) for a, b in matched
    ):
        raise ValueError("Benchmark arms must pair on case, group and budget")
    if len({a.id for a, _ in matched}) != len(matched):
        raise ValueError("Paired case IDs must be unique")
    wins = sum(b.exact and not a.exact for a, b in matched)
    losses = sum(a.exact and not b.exact for a, b in matched)
    n = wins + losses
    if not n or wins == losses:
        p = 1.0
    else:
        # Accumulate the exact binomial counts before rounding the final ratio.
        tail = min(wins, losses)
        term = tail_count = math.comb(n, tail)
        for k in range(tail, 0, -1):
            term = term * k // (n - k + 1)
            tail_count += term
        p = min(1.0, tail_count / (1 << (n - 1)))
    differences = [int(b.exact) - int(a.exact) for a, b in matched]
    average = (wins - losses) / len(matched)
    if len(matched) > 1:
        se = math.sqrt(
            sum((value - average) ** 2 for value in differences)
            / (len(matched) * (len(matched) - 1))
        )
        interval = [
            100 * max(-1, average - 1.96 * se),
            100 * min(1, average + 1.96 * se),
        ]
    else:
        interval = None
    old_input = sum(a.telemetry["input"] for a, _ in matched)
    new_input = sum(b.telemetry["input"] for _, b in matched)
    return {
        "wins": wins,
        "losses": losses,
        "delta_pp": 100 * (wins - losses) / len(matched),
        "exact_p": p,
        "input_ratio": new_input / old_input if old_input else None,
        "paired_normal_ci95_pp": interval,
    }


def dump_results(path, rows):
    write_json(path, [asdict(r) for r in rows])


def pareto(summaries: dict[str, dict]) -> list[str]:
    """Observed frontier for exact count and total logical tokens on matched cases."""
    if len({s["n"] for s in summaries.values()}) > 1:
        raise ValueError("Pareto summaries must describe equally sized matched arms")
    scores = {
        name: (s["exact"], s["input_tokens"] + s["output_tokens"])
        for name, s in summaries.items()
    }
    return [
        name
        for name, (k, t) in scores.items()
        if not any(a >= k and b <= t and (a > k or b < t) for a, b in scores.values())
    ]
