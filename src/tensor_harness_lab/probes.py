"""Development-only measurements and transient, verified WSP trials.

Adapters must be exclusively owned by the caller and either use fresh KV
state per invocation (MLX) or implement invalidate_cache().
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np

from .backend import Student, array_digest
from .benchmark import Task as EvidenceTask
from .weights import (
    Limits,
    compile_edits,
    evidence,
    temporary_patch,
    validate_permissions,
)

if TYPE_CHECKING:
    from .react import Task


def _contrasts(
    student: Student, allowed: dict, tasks: list[Task], names: list[str]
) -> dict:
    if not names or len(tasks) < 2:
        return {}
    dev = [EvidenceTask(t.id, t.question, t.facts, "unused") for t in tasks[:2]]
    probes = [
        {
            "id": name,
            "module": name.removesuffix(".weight"),
            "pairs": [[dev[0].id, dev[1].id]],
        }
        for name in names
    ]
    validate_permissions(allowed, probes)
    return evidence(student, probes, allowed, dev)


def compile_trial(
    student: Student, allowed: dict, tasks: list[Task], edits: list
) -> tuple[dict[str, dict], list]:
    """Reuse existing bounds, sparse operators and same-column norm controls."""
    validate_permissions(allowed, [])
    limits = Limits()
    if not isinstance(edits, list) or len(edits) > limits.operations:
        raise ValueError("Invalid edits")
    if not edits:
        return {"original": {}}, []
    names = [
        n
        for n in allowed
        if any(
            isinstance(op, dict)
            and op.get("op") == "project_out"
            and op.get("tensor") == n
            for op in edits
        )
    ]
    bank = _contrasts(student, allowed, tasks, names)
    seeds = (6741, 98821)
    target, controls, detail = compile_edits(
        student, {"edits": edits}, allowed, bank, limits, seeds
    )
    patches = {"original": {}, "targeted": target}
    for seed, patch in zip(seeds, controls, strict=True):
        patches[f"random-{seed}"] = patch
    return patches, detail


def _parameters(student: Student) -> int | None:
    count = getattr(student, "parameter_count", None)
    return int(count()) if count else None


@contextmanager
def checked_patch(
    student: Student, patch: dict[str, np.ndarray]
) -> Iterator[dict[str, dict]]:
    """Apply a compiled patch between complete rollouts. Fail closed on drift."""
    if not patch:
        yield {}
        return
    invalidate = getattr(student, "invalidate_cache", None)
    total = _parameters(student)
    before = {name: student.tensor(name).copy() for name in patch}
    original = {name: array_digest(value) for name, value in before.items()}
    try:
        with temporary_patch(student, patch) as stored:
            if invalidate:
                invalidate()
            records = {}
            for name, base in before.items():
                actual = student.tensor(name)
                digest = array_digest(actual)
                if (
                    digest != stored[name].get("digest")
                    or actual.shape != base.shape
                    or not np.isfinite(actual).all()
                ):
                    raise RuntimeError("Stored tensor digest or shape mismatch")
                if np.any((base == patch[name]) & (actual != base)):
                    raise RuntimeError("Changes outside proposed sparse patch")
                changed = int(np.count_nonzero(actual != base))
                if not changed:
                    raise ValueError("No change after native rounding")
                records[name] = {
                    "dtype": stored[name]["dtype"],
                    "original_digest": original[name],
                    "digest": digest,
                    "frobenius": float(np.linalg.norm(actual - base)),
                    "changed": changed,
                    "percent_of_tensor": 100 * changed / base.size,
                    "percent_of_model": 100 * changed / total if total else None,
                }
            yield records
            for name, record in records.items():
                if array_digest(student.tensor(name)) != record["digest"]:
                    raise RuntimeError("Tensor changed during evaluation")
    finally:
        if invalidate:
            invalidate()
        for name, digest in original.items():
            if array_digest(student.tensor(name)) != digest:
                raise RuntimeError(f"Tensor rollback failed for {name}")


def _logits(student: Student, tokens: list[int]) -> np.ndarray | None:
    read = getattr(student, "logits", None)
    if not read:
        return None
    values = np.asarray(read(tokens), dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Invalid logit vector")
    return values


def inspect_student(
    student: Student, allowed: dict, tasks: list[Task]
) -> dict[str, Any]:
    """Report activation contrasts and causal single-column logit sensitivity.

    The intervention scales one authorized column down by 1%. The measured
    L2 logit shift is descriptive, not evidence of capability localization.
    """
    validate_permissions(allowed, [])
    if not tasks:
        raise ValueError("Development task required")
    tensors: dict[str, dict] = {}
    for name, columns in allowed.items():
        native = student.snapshot_tensor(name)
        shape = native.shape
        if (
            len(shape) != 2
            or not 0 < math.prod(shape) <= Limits().matrix_entries
            or (columns and max(columns) >= shape[1])
        ):
            raise ValueError("Invalid probe dimensions")
        info = tensors[name] = {
            "shape": list(shape),
            "dtype": str(getattr(native, "dtype", "unknown")),
            "columns": columns,
        }
    tokens = student.prompt("Read the evidence and answer.", tasks[0].question)
    if len(tokens) > min(2048, student.context_limit):
        raise ValueError("Inspection prompt too long")
    base = _logits(student, tokens)
    top = None
    if base is not None:
        probs = np.exp(base - np.max(base))
        probs /= probs.sum()
        top = [
            {
                "token_id": int(i),
                "logit": float(base[i]),
                "probability": float(probs[i]),
            }
            for i in np.argsort(-base)[:5]
        ]
    bank = (
        _contrasts(student, allowed, tasks, list(allowed))
        if callable(getattr(student, "activation", None))
        else {}
    )
    for name, info in tensors.items():
        columns = allowed[name]
        if name in bank:
            _, features, direction = bank[name]
            info.update(
                probe=name,
                activation_delta=float(np.linalg.norm(direction)),
                input_delta=float(np.linalg.norm(features)),
            )
        if base is not None and (columns is None or columns):
            column = columns[0] if columns else 0
            value = student.tensor(name).copy()
            if np.any(value[:, column]):
                value[:, column] *= 0.99
                with checked_patch(student, {name: value}):
                    shifted = _logits(student, tokens)
                    if shifted is None or shifted.shape != base.shape:
                        raise ValueError("Inconsistent probe logits")
                    info.update(
                        column=column, logit_delta=float(np.linalg.norm(shifted - base))
                    )
    return {
        "architecture": getattr(student, "architecture", type(student).__name__),
        "context_limit": student.context_limit,
        "parameters": _parameters(student),
        "tensors": tensors,
        "logits": top,
    }
