"""Phase A policy space. The search API has no student, task, label or run handle."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, replace
from typing import Protocol

from ..backend import TextStudent
from ..harness import Harness, Telemetry, answer_with_context


@dataclass(frozen=True)
class Limits:
    generations: int = 3
    patience: int = 3
    calls: int = 512
    tokens: int = 163840
    seconds: int = 900

    def __post_init__(self) -> None:
        for key, maximum in (
            ("generations", 6),
            ("patience", 6),
            ("calls", 16384),
            ("tokens", 5242880),
            ("seconds", 7200),
        ):
            value = getattr(self, key)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{key} must be an integer from 1 to {maximum}")


DEFAULT_LIMITS = Limits()


@dataclass(frozen=True)
class Development:
    policy: str
    n: int
    missing_evidence: int
    verified: int
    invalid: int
    evictions: int
    tokens: int


@dataclass(frozen=True)
class Hypothesis:
    problem: str
    evidence: tuple[Development, ...]
    intervention: str
    expected: str
    risk: str


@dataclass(frozen=True)
class Prediction:
    raw: str
    context: dict[str, str]
    actions: list[dict]
    usage: Telemetry


class Module(Protocol):
    """Trusted, versioned integration for evidence tasks. Policies are opaque IDs."""

    version: str
    controls: tuple[str, ...]
    initial: str
    candidates: tuple[str, ...]
    window: int
    output_cap: int

    def configuration(self, policy: str) -> dict: ...

    def propose(
        self, parent: Development, trials: tuple[Development, ...]
    ) -> Hypothesis: ...

    def predict(
        self,
        student: TextStudent,
        policy: str,
        question: str,
        documents: dict[str, str],
    ) -> Prediction: ...


class Context:
    version = "context-v1"
    controls: tuple[str, ...] = ("fifo-0", "lexical-0")
    initial = "lexical-0"
    candidates = tuple(
        f"{rule}-{cap}" for rule in ("lexical", "fifo") for cap in (16, 32, 48)
    )
    window = 320
    output_cap = 64
    _base = Harness(
        budget=window,
        generation_cap=output_cap,
        document_cap=128,
        instruction=(
            "Answer with only the shortest exact answer and source IDs. Return raw JSON only, "
            'like {"answer":"blue","citations":["doc7"]}. Replace both example values. No Markdown.'
        ),
    )

    def harness(self, policy: str) -> Harness:
        if policy not in self.controls + self.candidates:
            raise ValueError("Unknown context policy")
        rule, cap = policy.split("-")
        return replace(self._base, retention=rule, compaction_cap=int(cap))

    def configuration(self, policy: str) -> dict:
        return asdict(self.harness(policy))

    def predict(self, student, policy, question, documents) -> Prediction:
        return Prediction(
            *answer_with_context(student, self.harness(policy), question, documents)
        )

    def propose(
        self, parent: Development, trials: tuple[Development, ...]
    ) -> Hypothesis:
        """Prefer one-axis changes. React to evidence loss and over-compression."""
        remaining = [p for p in self.candidates if p not in {t.policy for t in trials}]
        previous = trials[-1] if trials else parent
        rule = self.harness(parent.policy).retention
        if previous.invalid > parent.invalid or previous.verified < parent.verified:
            problem = "The last trial lost verified answers or returned more invalid responses."
            cap = 48
        elif previous.missing_evidence and previous.evictions:
            problem = "Eviction and missing support co-occur on development cases."
            cap = 16 if previous.missing_evidence * 2 >= previous.n else 32
        elif previous.missing_evidence:
            problem = "Support is missing even without evictions in the last trial."
            cap = 48
        else:
            problem = "All excerpts survived. Test whether shorter context reduces cost without losing answers."
            cap = 32

        def priority(policy: str) -> tuple[int, bool]:
            h = self.harness(policy)
            return abs(h.compaction_cap - cap), h.retention != rule

        choice = min(remaining, key=priority)
        return Hypothesis(
            problem,
            (parent, *trials),
            choice,
            "Retain relevant sentences under pressure and raise verified answers within budget.",
            "Sentence ranking may discard a bridge fact or truncate an exact excerpt.",
        )


@dataclass(frozen=True)
class Search:
    """One strategy's entire input. No validation or test observations enter it."""

    parent: Development
    trials: tuple[Development, ...] = ()

    def next(self, module: Module, seed: int | None) -> Hypothesis:
        if seed is None:
            proposal = module.propose(self.parent, self.trials)
        else:
            # A fixed permutation makes choices independent of screening outcomes.
            order = random.Random(seed).sample(
                module.candidates, len(module.candidates)
            )
            proposal = Hypothesis(
                "Does feedback improve on uniform search without replacement?",
                (self.parent, *self.trials),
                order[len(self.trials)],
                "Estimate gains achievable with an equal number of random trials.",
                "A sampled setting may lose evidence or spend more tokens.",
            )
        if proposal.intervention not in module.candidates or any(
            t.policy == proposal.intervention for t in self.trials
        ):
            raise ValueError("Expected a fresh allowlisted intervention")
        return proposal

    def advance(self, trial: Development, accepted: bool) -> Search:
        return Search(trial if accepted else self.parent, (*self.trials, trial))
