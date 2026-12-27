"""Host-owned data, scheduling and resource accounting for frozen policy trials."""

from __future__ import annotations

import platform
import random
import time
from collections import defaultdict
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

from ..backend import TextStudent, file_digest, generate_checked
from ..evidence import EvidenceCase, _key, load_evidence
from ..storage import digest_json
from .evaluation import RULES, Observation, observe, summarize
from .policy import DEFAULT_LIMITS, Context, Limits, Module

Blocks = dict[str, list[EvidenceCase]]


def prepare(
    path: Path, limits: Limits, seed: int, module: Module, against: Path | None = None
) -> tuple[Blocks, dict]:
    """Validate and reserve the entire worst-case study before allocating weights."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected a 32-bit unsigned seed")
    if limits.generations > len(set(module.candidates)):
        raise ValueError("Not enough distinct interventions")
    study = load_evidence(path, against=against)
    blocks: Blocks = defaultdict(list)
    families: Blocks = defaultdict(list)
    for case in study.cases:
        if case.split == "validation":
            families[_key(case.family)].append(case)
        else:
            blocks[case.split].append(case)
    if len(families) < 2 * limits.generations:
        raise ValueError("Provide at least two validation families per generation")

    # Keep related examples together. Round-robin within source-count strata.
    order = sorted(
        families,
        key=lambda f: (len(families[f][0].label.support), digest_json([seed, f])),
    )
    for i, family in enumerate(order):
        blocks[f"validation-{1 + i % limits.generations}"].extend(families[family])

    fixed = len(module.controls)
    # Two independent searches, one proposal each. In validation each may also
    # have its own incumbent. Final test adds at most one prior guided parent.
    maximum = (
        1  # Unrelated warm-up.
        + (fixed + 2 * limits.generations)
        * (len(blocks["dev"]) + len(blocks["regression"]))
        + (fixed + 4) * sum(map(len, families.values()))
        + (fixed + 3) * len(blocks["test"])
    )
    if maximum > limits.calls or maximum * module.window > limits.tokens:
        raise ValueError(
            f"Reserve at least {maximum} calls and {maximum * module.window} tokens"
        )
    return dict(blocks), {
        "protocol": 1,
        "module": module.version,
        "initial": module.initial,
        "controls": list(module.controls),
        "policies": {
            p: module.configuration(p) for p in module.controls + module.candidates
        },
        "data": study.summary(),
        "seed": seed,
        "blocks": {name: len(cases) for name, cases in blocks.items()},
        "limits": asdict(limits),
        "reserved": {"calls": maximum, "tokens": maximum * module.window},
        "rules": dict(RULES),
    }


def plan(
    path: Path,
    limits: Limits = DEFAULT_LIMITS,
    seed: int = 17,
    against: Path | None = None,
) -> dict:
    return prepare(path, limits, seed, Context(), against)[1]


def provenance() -> dict:
    root = Path(__file__).resolve().parents[1]
    files = [
        *sorted((root / "rsi").glob("*.py")),
        *(
            root / name
            for name in (
                "backend.py",
                "harness.py",
                "citation_format.py",
                "evidence.py",
                "storage.py",
            )
        ),
    ]
    versions: dict[str, str | None] = {}
    for package in (
        "tensor-harness-lab",
        "mlx",
        "mlx-lm",
        "numpy",
        "transformers",
        "tokenizers",
    ):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "code": {str(p.relative_to(root)): file_digest(p) for p in files},
    }


class Runner:
    """Only this trusted host receives private cases. Cache within a run only."""

    def __init__(
        self,
        module: Module,
        student: TextStudent,
        blocks: Blocks,
        limits: Limits,
        seed: int,
        start: float,
    ):
        self.module = module
        self.student = student
        self.blocks = blocks
        self.limits = limits
        self.rng = random.Random(seed)
        self.start = start
        self.calls = self.tokens = 0
        self.cache: dict[tuple[str, str], list[Observation]] = {}

    def costs(self) -> dict:
        return {
            "calls": self.calls,
            "tokens": self.tokens,
            "wall_seconds": time.monotonic() - self.start,
        }

    def check_time(self) -> None:
        if time.monotonic() - self.start >= self.limits.seconds:
            raise TimeoutError("Experiment deadline reached")

    def warmup(self) -> dict:
        self.check_time()
        prompt = self.student.prompt("Answer briefly.", "Name a fruit.")
        if len(prompt) + 8 > self.module.window:
            raise ValueError("Warm-up exceeds the context window")
        self.calls += 1
        reply = generate_checked(self.student, prompt, 8)
        self.tokens += len(prompt) + reply.output_tokens
        if reply.peak_gib is None or not 0 < reply.peak_gib <= RULES["memory_gib"]:
            raise ValueError("Missing or excessive warm-up memory")
        return {
            "calls": 1,
            "tokens": self.tokens,
            "seconds": reply.seconds,
            "peak_gib": reply.peak_gib,
        }

    def measure(self, block: str, policies: set[str]) -> dict:
        fresh = sorted(p for p in policies if (block, p) not in self.cache)
        if fresh:
            for policy in fresh:
                if policy not in self.module.controls + self.module.candidates:
                    raise ValueError("Policy outside frozen menu")
                self.cache[block, policy] = []
            for case in self.blocks[block]:
                self.rng.shuffle(fresh)
                for policy in fresh:
                    self.check_time()
                    if (
                        self.calls >= self.limits.calls
                        or self.tokens + self.module.window > self.limits.tokens
                    ):
                        raise ValueError("Experiment budget exhausted")
                    self.calls += 1
                    reply = self.module.predict(
                        self.student, policy, case.question, dict(case.documents)
                    )
                    row = observe(
                        case, reply, self.module.window, self.module.output_cap
                    )
                    self.tokens += row.inputs + row.outputs
                    self.check_time()
                    self.cache[block, policy].append(row)
        return {p: summarize(self.cache[block, p]) for p in sorted(policies)}
