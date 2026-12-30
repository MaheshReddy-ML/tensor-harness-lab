"""Versioned local paired ReAct studies. No downloads, teachers or tensor writes."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from .react import RepairPolicy, Task, _prepare, run_task
from .storage import digest_json, read_regular_json, run_lock

if TYPE_CHECKING:
    from .backend import Student

_SPLITS = ("dev", "validation", "regression", "test")
_FIXTURE_CHECKPOINT = digest_json("pack-fixture-v1")


@dataclass(frozen=True)
class Pack:
    context: int
    tools: tuple[str, ...]
    scoring: str
    baseline: RepairPolicy
    candidate: RepairPolicy
    splits: dict[str, tuple[Task, ...]]

    def summary(self) -> dict:
        return {
            "cases": {k: len(v) for k, v in self.splits.items()},
            "primary": self.scoring,
            "context": self.context,
            "steps": self.baseline.max_steps,
            "tools": list(self.tools),
        }


def init_pack(path: Path) -> None:
    """Write an editable starter without replacing an existing file."""
    example = {
        "version": 1,
        "context": 2048,
        "steps": 4,
        "tools": ["lookup", "calculate"],
        "scoring": "verified",
        "baseline": {},
        "candidate": {"adaptive": True},
        "splits": {
            "dev": [
                {
                    "id": "locker",
                    "category": "retrieval",
                    "question": "Read the locker code.",
                    "answer": "317",
                    "facts": {"code": "317"},
                    "required": ["code"],
                    "tools": ["lookup"],
                }
            ],
            "regression": [
                {
                    "id": "total",
                    "category": "addition",
                    "question": "Use calculate for 3 + 4.",
                    "answer": "7",
                    "facts": {},
                    "tools": ["calculate"],
                }
            ],
        },
    }
    with path.open("x", encoding="utf8") as handle:
        json.dump(example, handle, indent=2)
        handle.write("\n")


def _policy(raw: dict, steps: int) -> RepairPolicy:
    if (
        not isinstance(raw, dict)
        or "max_steps" in raw
        or raw.get("strict", True) is not True
    ):
        raise ValueError("Use shared steps and strict policy validation")
    try:
        return RepairPolicy(max_steps=steps, **raw)
    except TypeError as exc:
        raise ValueError("Unknown policy field") from exc


def _normalized(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+", folded)) or folded.strip()


def load_pack(path: Path) -> Pack:
    """Validate structure, family separation and budgets without loading a student."""
    raw = read_regular_json(path, 2 << 20)
    # Reject escaped lone surrogates before formatting model prompts.
    json.dumps(raw, ensure_ascii=False).encode("utf8")
    required = {
        "version",
        "steps",
        "context",
        "tools",
        "scoring",
        "baseline",
        "candidate",
        "splits",
    }
    if (
        not isinstance(raw, dict)
        or set(raw) != required
        or type(raw["version"]) is not int
        or raw["version"] != 1
    ):
        raise ValueError(
            "Expected a version 1 pack. Use thlab pack init FILE for a template."
        )
    context, steps, tools, splits = (
        raw[k] for k in ("context", "steps", "tools", "splits")
    )
    if type(context) is not int or not 512 <= context <= 2048:
        raise ValueError(
            "Choose a context of 512 to 2048 tokens including 128 reserved for generation"
        )
    if raw["scoring"] not in ("exact", "verified"):
        raise ValueError("Scoring must be exact or verified")
    if (
        not isinstance(tools, list)
        or any(t not in ("lookup", "calculate") for t in tools)
        or len(set(tools)) != len(tools)
    ):
        raise ValueError("Use distinct permissions from lookup and calculate")
    before, after = (_policy(raw[key], steps) for key in ("baseline", "candidate"))
    if not isinstance(splits, dict) or not {
        "dev",
        "regression",
    } <= splits.keys() <= set(_SPLITS):
        raise ValueError("Include dev and regression, optionally validation and test")
    seen: set[str] = set()
    families: dict[str, str] = {}
    questions: set[str] = set()
    templates: dict[str, str] = {}
    result: dict[str, tuple[Task, ...]] = {}
    for split in _SPLITS:
        if split not in splits:
            continue
        rows = splits[split]
        if not isinstance(rows, list) or not rows or len(rows) + len(seen) > 256:
            raise ValueError(
                "Each split must be nonempty with at most 256 tasks overall"
            )
        cases = []
        for item in rows:
            try:
                task = Task(locality=split == "regression", **item)
            except TypeError as exc:
                raise ValueError(f"Invalid task fields in {split}") from exc
            if (
                not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", task.id)
                or task.id.casefold() in seen
            ):
                raise ValueError(
                    "Use unique short alphanumeric task IDs with hyphens or underscores"
                )
            seen.add(task.id.casefold())
            if families.setdefault(_normalized(task.category), split) != split:
                raise ValueError("Task family overlap between splits")
            question = _normalized(task.question)
            template = re.sub(r"\d+", "#", question)
            if question in questions or templates.setdefault(template, split) != split:
                raise ValueError(
                    "Question or numeric template overlap. Use distinct cases."
                )
            questions.add(question)
            if not set(task.tools) <= set(tools) or (
                task.facts and "lookup" not in tools
            ):
                raise ValueError("Task requires a disabled tool")
            if (
                len(task.required) != task.tools.count("lookup")
                or task.tools.count("calculate") > 1
                or len(task.tools) + 1 + int(before.verify or after.verify) > steps
            ):
                raise ValueError(
                    "Match lookup milestones to required evidence and reserve steps to finish"
                )
            cases.append(task)
        result[split] = tuple(cases)
    return Pack(context, tuple(tools), raw["scoring"], before, after, result)


def _fixture():
    from .backend import Generation
    from .demo import ToyStudent

    class Example(ToyStudent):
        def fingerprint(self):
            return _FIXTURE_CHECKPOINT

        def generate(self, tokens, cap):
            prompt = json.loads(self.decode(tokens).split("\n")[-1])
            history = prompt["history"]
            if history:
                call = {"action": "finish", "answer": history[-1]["observation"]}
            elif prompt["keys"]:
                call = {"action": "lookup", "key": prompt["keys"][0]}
            elif match := re.search(
                r"\b(\d{1,9})\s*\+\s*(\d{1,9})\b", prompt["question"]
            ):
                call = {
                    "action": "calculate",
                    "a": int(match[1]),
                    "op": "+",
                    "b": int(match[2]),
                }
            else:
                call = {"action": "finish", "answer": "unknown"}
            text = json.dumps(dict(summary="fixture", **call))[:cap]
            return Generation(text, len(text), 0.0)

    return Example()


def _episodes(
    directory: Path,
    protocol: dict,
    *,
    show_dev: bool = False,
    check: bool = False,
    pack: Pack | None = None,
    student: Student | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    from . import repair_stats
    from .astra import _load, _save, verified
    from .episode_report import paired_report
    from .episodes import step_accuracy

    lock = digest_json(protocol)
    finished = directory / "complete.json"
    complete = finished.exists()
    reports = {}
    failures = {}
    # Match the original sealed identity without instantiating a student.
    fixture = (
        protocol.get("checkpoint") == _FIXTURE_CHECKPOINT
        and protocol.get("adapter") == f"{__name__}._fixture.<locals>.Example"
    )
    checksums: list[str] = []
    if (
        protocol["primary"] not in ("exact", "verified")
        or protocol["version"] != 1
        or not isinstance(protocol["cases"], dict)
        or not {"dev", "regression"} <= protocol["cases"].keys() <= set(_SPLITS)
        or any(type(n) is not int or n < 1 for n in protocol["cases"].values())
        or sum(protocol["cases"].values()) > 256
    ):
        raise ValueError("Invalid pack manifest")
    files = sorted(directory.glob("episode-*.json"))
    count = sum(protocol["cases"].values())
    if len(files) > 2 * count or any(
        f.name != f"episode-{i:04}.json" for i, f in enumerate(files)
    ):
        raise ValueError("Invalid saved episode sequence")
    for split, n in protocol["cases"].items():
        baseline: list[dict] = []
        candidate: list[dict] = []
        for i in range(n):
            arms = [("baseline", baseline), ("candidate", candidate)]
            for name, rows in arms if i % 2 == 0 else reversed(arms):
                path = directory / f"episode-{len(checksums):04}.json"
                identity = digest_json([lock, split, i, name])
                if len(checksums) < len(files):
                    data = _load(path)
                    if data["identity"] != identity:
                        raise ValueError(
                            "Saved episode does not match this pack or condition"
                        )
                    row = data["row"]
                else:
                    if complete or pack is None or student is None:
                        raise ValueError(
                            "Missing episode. Check the run or resume an incomplete pack."
                        )
                    if progress:
                        progress(f"{split} {name} {i + 1}/{n}")
                    task = pack.splits[split][i]
                    policy = pack.baseline if name == "baseline" else pack.candidate
                    row = run_task(
                        student,
                        task,
                        policy,
                        trace=True,
                        context_limit=pack.context,
                        permissions=frozenset(pack.tools),
                    )
                    row["step_accuracy"] = step_accuracy(task, row)
                    row["verified"] = verified(row)
                    if row["checkpoint_hash"] != protocol["checkpoint"]:
                        raise ValueError("Student changed during the run")
                    _save(path, {"identity": identity, "row": row})
                rows.append(row)
                checksums.append(digest_json(row))
        reports[split] = paired_report(
            baseline, candidate, development=show_dev and split == "dev"
        )
        if check:
            # Apply preservation and cost limits to every split. Require
            # verified gains separately on validation and test only.
            issues = repair_stats.failures(candidate, baseline, regression=True)
            regressions = repair_stats.paired_regressions(candidate, baseline)
            for key, reason in (
                ("invalid", "invalid attempts increased"),
                ("retries", "retries increased"),
                ("timeouts", "new timeout"),
            ):
                count = regressions[key]
                if count:
                    issues.append(
                        f"{reason} on {count} case{'s' if count != 1 else ''}"
                    )
            # The fixture measures Python dispatch and scheduling, with no inference.
            if fixture and "seconds limit" in issues:
                issues.remove("seconds limit")
            if "missing attempts" not in issues and any(
                not row["attempted_actions"] for row in (*baseline, *candidate)
            ):
                issues.append("missing attempts")
            if issues:
                failures[split] = issues
    seal = {"lock": lock, "episodes": digest_json(checksums)}
    if complete:
        if _load(finished) != seal:
            raise ValueError("Pack completion record mismatch")
    elif pack is not None:
        _save(finished, seal)
    else:
        raise ValueError("Incomplete pack. Resume the run first.")
    if check:
        required = ("validation", "test")
        missing = [s for s in required if s not in reports]
        no_gain = [
            s
            for s in required
            if s in reports
            and reports[s]["candidate"]["verified"]
            <= reports[s]["baseline"]["verified"]
        ]
        status = "hold" if fixture or missing or no_gain else "pass"
        return {
            "status": "fail" if failures else status,
            "fixture": fixture,
            "max_cost_ratio": repair_stats.MAX_COST_RATIO,
            "missing": missing,
            "no_gain": no_gain,
            "failures": failures,
            "splits": reports,
        }
    return {"primary": protocol["primary"], "splits": reports}


def run_pack(
    path: Path,
    directory: Path,
    *,
    student: Student | None = None,
    model: Path | None = None,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Compare both policies on the same student. Resume only matching saved episodes."""
    from .astra import _load, _save

    pack = load_pack(path)
    if type(resume) is not bool:
        raise ValueError("Expected a boolean resume flag")
    if model is not None and student is not None:
        raise ValueError("Choose a model or a student adapter")
    protocol = pack.summary() | {"version": 1, "pack": digest_json(asdict(pack))}
    manifest = directory / "pack.json"
    if directory.is_symlink() or directory.exists() != resume:
        raise ValueError(
            "Choose a fresh output directory or use --resume for the same run"
        )
    old = _load(manifest) if resume else None
    if old is not None and old["pack"] != protocol["pack"]:
        raise ValueError("Pack changed. Start a new run.")
    packages = ["numpy", "tensor-harness-lab"]
    if model is not None or hasattr(student, "mx"):
        packages.extend(("mlx", "mlx-lm", "transformers"))
    if model is not None:
        from .backend import MLXStudent, inspect_mlx_snapshot, snapshot_fingerprint

        metadata = inspect_mlx_snapshot(model)
        if int(metadata["context_limit"]) < pack.context:
            raise ValueError("Pack context exceeds model capacity")
        if old is not None:
            # An unchanged completed run needs file verification, not native model allocation.
            expected = protocol | {
                "runtime": {name: version(name) for name in packages},
                "adapter": MLXStudent.__module__ + "." + MLXStudent.__qualname__,
                "checkpoint": snapshot_fingerprint(
                    model, str(metadata["architecture"])
                ),
            }
            if old != expected:
                raise ValueError(
                    "Pack checkpoint, adapter or runtime changed. Start a new run."
                )
            if (directory / "complete.json").exists():
                with run_lock(directory):
                    if _load(manifest) != expected:
                        raise ValueError("Pack manifest changed")
                    return _episodes(directory, expected)
        if progress:
            progress("loading-student")
        student = MLXStudent(model, memory_mib=8192)
    elif student is None:
        student = _fixture()
    if student.context_limit < pack.context:
        raise ValueError("Pack exceeds student context. Lower the context budget.")
    protocol.update(
        checkpoint=student.fingerprint(),
        adapter=type(student).__module__ + "." + type(student).__qualname__,
        runtime={name: version(name) for name in packages},
    )
    if old is None:
        # Final tokenizer-aware check before generating the first episode.
        for split in pack.splits.values():
            for task in split:
                for policy in (pack.baseline, pack.candidate):
                    tokens, _, _, limit = _prepare(
                        student,
                        task,
                        policy,
                        "react",
                        [],
                        context_limit=pack.context,
                        permissions=frozenset(pack.tools),
                    )
                    if len(tokens) > limit:
                        raise ValueError("Initial prompt exceeds pack context")
    with run_lock(directory):
        if old is not None:
            if old != protocol or _load(manifest) != protocol:
                raise ValueError(
                    "Pack checkpoint, adapter or runtime changed. Start a new run."
                )
        else:
            if any(f.name != ".lock" for f in directory.iterdir()):
                raise ValueError("Use an empty private directory")
            _save(manifest, protocol)
        return _episodes(
            directory, protocol, pack=pack, student=student, progress=progress
        )


def pack_report(directory: Path, *, show_dev: bool = False) -> dict:
    """Project a completed study to aggregates, optionally listing development changes."""
    from .astra import _load

    if type(show_dev) is not bool:
        raise ValueError("Expected a boolean development flag")
    return _episodes(directory, _load(directory / "pack.json"), show_dev=show_dev)


def pack_check(directory: Path) -> dict:
    """Screen a sealed comparison for held-out improvement. Never deploy or rerun."""
    from .astra import _load

    return _episodes(directory, _load(directory / "pack.json"), check=True)
