"""Protected scoring and acceptance rules. No policy can provide its own scores."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType

from ..citation_format import diagnose_citations
from ..evidence import EvidenceCase, _key
from ..harness import check_citations, parse_object
from .policy import Development, Prediction

RULES = MappingProxyType(
    {
        "version": 1,
        "maximum_cost_ratio": 1.25,
        "minimum_cases": 32,
        "minimum_gain_pp": 1,
        "maximum_family_p": 0.05,
        "memory_gib": 8,
    }
)


@dataclass(frozen=True)
class Observation:
    # These pairing keys never leave the evaluator.
    case: str
    family: str
    category: str
    exact: bool
    verified: bool
    invalid: bool
    missing: bool
    diagnosis: str
    evictions: int
    compactions: int
    inputs: int
    outputs: int
    utilization: float
    processed: int | None
    seconds: float
    peak: float


def observe(
    case: EvidenceCase, prediction: Prediction, window: int, output_cap: int
) -> Observation:
    raw, context, t = prediction.raw, prediction.context, prediction.usage
    peak = t["peak"]
    if (
        t["calls"] != 1
        or not 0 < t["input"] <= window - output_cap
        or not 0 <= t["output"] <= output_cap
        or not 0 < t["context_utilization"] <= 1
        or peak is None
        or not 0 < peak <= RULES["memory_gib"]
        or not 0 < t["seconds"] <= 7200
    ):
        raise ValueError("Missing telemetry or observation outside the trial limits")
    reason = case.label.check(raw, context)
    value = (parse_object(raw) or {}).get("answer")
    actions = Counter(a["action"] for a in prediction.actions)
    return Observation(
        case.id,
        _key(case.family),
        "single" if len(case.label.support) == 1 else "multiple",
        type(value) in (str, int) and str(value).strip() == case.label.answer.strip(),
        reason == "matched_evidence",
        check_citations(raw, tuple(context)) != "visible_ids",
        any(text not in context.get(k, "") for k, text in case.label.support.items()),
        diagnose_citations(raw, reason, at_cap=t["output"] == output_cap),
        actions["evict"],
        actions["compact"],
        t["input"],
        t["output"],
        t["context_utilization"],
        t["processed_tokens"],
        t["seconds"],
        peak,
    )


def development(policy: str, rows: Sequence[Observation]) -> Development:
    return Development(
        policy,
        len(rows),
        sum(r.missing for r in rows),
        sum(r.verified for r in rows),
        sum(r.invalid for r in rows),
        sum(r.evictions for r in rows),
        sum(r.inputs + r.outputs for r in rows),
    )


def summarize(rows: Sequence[Observation]) -> dict:
    def counts(group):
        return {
            "n": len(group),
            "exact": sum(r.exact for r in group),
            "verified": sum(r.verified for r in group),
            "invalid": sum(r.invalid for r in group),
            "missing_evidence": sum(r.missing for r in group),
        }

    tokens = sum(r.inputs + r.outputs for r in rows)
    verified = sum(r.verified for r in rows)
    return {
        **counts(rows),
        "families": len({r.family for r in rows}),
        "categories": {
            key: counts([r for r in rows if r.category == key])
            for key in sorted({r.category for r in rows})
        },
        "diagnoses": dict(Counter(r.diagnosis for r in rows)),
        "evictions": sum(r.evictions for r in rows),
        "compactions": sum(r.compactions for r in rows),
        "calls": len(rows),
        "input": sum(r.inputs for r in rows),
        "output": sum(r.outputs for r in rows),
        "tokens": tokens,
        "tokens_per_verified": tokens / verified if verified else None,
        "mean_utilization": sum(r.utilization for r in rows) / len(rows),
        "processed_tokens": (
            None
            if any(r.processed is None for r in rows)
            else sum(r.processed or 0 for r in rows)
        ),
        "seconds": sum(r.seconds for r in rows),
        "peak_gib": max(r.peak for r in rows),
    }


def compare(before: Sequence[Observation], after: Sequence[Observation]) -> dict:
    if not before or len({r.case for r in before}) != len(before):
        raise ValueError("Expected nonempty unique case pairs")
    changes: Counter[str] = Counter()
    for a, b in zip(before, after, strict=True):
        if (a.case, a.family, a.category) != (b.case, b.family, b.category):
            raise ValueError("Mismatched case pairs")
        changes[a.family] += int(b.verified) - int(a.verified)
    positive = sum(v > 0 for v in changes.values())
    negative = sum(v < 0 for v in changes.values())
    n = positive + negative
    tail = sum(math.comb(n, i) for i in range(min(positive, negative) + 1))

    def transitions(field: str) -> dict:
        pairs = [(getattr(a, field), getattr(b, field)) for a, b in zip(before, after)]
        return {
            "retained": sum(a and b for a, b in pairs),
            "gained": sum(b and not a for a, b in pairs),
            "lost": sum(a and not b for a, b in pairs),
        }

    old, new = summarize(before), summarize(after)
    return {
        "n": len(before),
        "verified": transitions("verified"),
        "exact": transitions("exact"),
        "new_invalid": transitions("invalid")["gained"],
        "gain_pp": 100 * sum(changes.values()) / len(before),
        "families": {
            "positive": positive,
            "negative": negative,
            "tied": len(changes) - n,
            "sign_p": min(1.0, (2 * tail) / (1 << n)),
        },
        "ratios": {k: new[k] / old[k] for k in ("tokens", "seconds", "peak_gib")},
    }


def failures(pair: dict, split: str, *, confirm: bool = False) -> list[str]:
    reasons = []
    for metric in ("verified", "exact"):
        if pair[metric]["lost"]:
            reasons.append(f"{metric} loss")
    if pair["new_invalid"]:
        reasons.append("new invalid response")
    for metric in ("tokens", "seconds", "peak_gib"):
        if not 0 < pair["ratios"][metric] <= RULES["maximum_cost_ratio"]:
            reasons.append(f"{metric} limit")
    if split != "regression" and pair["gain_pp"] <= 0:
        reasons.append("no verified gain")
    if confirm:
        if pair["n"] < RULES["minimum_cases"]:
            reasons.append("insufficient cases")
        if pair["gain_pp"] < RULES["minimum_gain_pp"]:
            reasons.append("minimum gain")
        if pair["families"]["sign_p"] > RULES["maximum_family_p"]:
            reasons.append("family sign test")
    return reasons
