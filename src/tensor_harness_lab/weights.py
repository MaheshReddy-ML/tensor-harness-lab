"""Closed tensor instruction set. Program values are data, never Python."""

from __future__ import annotations

import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from .storage import strict_json


@dataclass(frozen=True)
class Limits:
    operations: int = 2
    columns: int = 64
    matrix_entries: int = 24_000_000
    touched_entries: int = 200_000
    max_relative_norm: float = 0.25
    program_bytes: int = 8192

    def __post_init__(self):
        ceilings = {
            "operations": 8,
            "columns": 512,
            "matrix_entries": 32_000_000,
            "touched_entries": 2_000_000,
            "program_bytes": 32768,
        }
        for field, high in ceilings.items():
            value = getattr(self, field)
            if type(value) is not int or not 1 <= value <= high:
                raise ValueError(f"Invalid {field} limit")
        if (
            type(self.max_relative_norm) not in (int, float)
            or not 0 < self.max_relative_norm <= 1
        ):
            raise ValueError("Invalid relative norm limit")


def parse_program(raw, limits: Limits):
    if not isinstance(raw, str) or len(raw.encode()) > limits.program_bytes:
        raise ValueError("Teacher response exceeds the program size limit")

    try:
        value = strict_json(raw)
    except ValueError:
        raise ValueError("Expected one valid finite JSON program") from None
    if not isinstance(value, dict) or set(value) - {"harness", "edits", "rationale"}:
        raise ValueError("Unknown program field")
    if "rationale" in value and not isinstance(value["rationale"], str):
        raise ValueError("Rationale must be text")
    ops = value.get("edits", [])
    if not isinstance(ops, list) or len(ops) > limits.operations:
        raise ValueError("Invalid operation count")
    if "harness" in value and not isinstance(value["harness"], dict):
        raise ValueError("Harness proposal must be an object")
    return value


def validate_permissions(allowed: dict, probes) -> None:
    if (
        not isinstance(allowed, dict)
        or len(allowed) > 16
        or any(
            not isinstance(name, str)
            or not name
            or len(name) > 160
            or any(not part or part.startswith("_") for part in name.split("."))
            or (
                cols is not None
                and (
                    not isinstance(cols, list)
                    or len(cols) > 512
                    or any(type(column) is not int or column < 0 for column in cols)
                    or len(set(cols)) != len(cols)
                )
            )
            for name, cols in allowed.items()
        )
    ):
        raise ValueError("Expected an explicit tensor-to-column permission map")
    if not isinstance(probes, (list, tuple)) or len(probes) > 8:
        raise ValueError("Expected at most eight development contrast probes")
    for probe in probes:
        if (
            not isinstance(probe, dict)
            or set(probe) != {"id", "module", "pairs"}
            or not isinstance(probe["id"], str)
            or not isinstance(probe["module"], str)
            or f"{probe['module']}.weight" not in allowed
            or not isinstance(probe["pairs"], list)
            or not 1 <= len(probe["pairs"]) <= 16
            or any(
                not isinstance(pair, (tuple, list))
                or len(pair) != 2
                or not all(isinstance(case, str) for case in pair)
                for pair in probe["pairs"]
            )
        ):
            raise ValueError("Invalid development contrast probe")


def evidence(student, probes, allowed, dev):
    """Capture bounded mean last-position activation contrasts on development."""
    import numpy as np

    cases = {row.id: row for row in dev}
    bank = {}
    samples = {}
    if len(probes) > 8:
        raise ValueError("At most eight contrast probes")
    for probe in probes:
        key, module = probe["id"], probe["module"]
        if key in bank or f"{module}.weight" not in allowed:
            raise ValueError("Duplicate probe ID or module outside tensor permissions")
        pairs = probe["pairs"]
        if not 1 <= len(pairs) <= 16:
            raise ValueError("Contrast probes require 1 to 16 development pairs")
        inputs, outputs = [], []
        for left, right in pairs:
            a, b = cases[left], cases[right]

            def sample(row, module):
                key = (row.id, module)
                if key not in samples:
                    text = row.question + "\n" + "\n".join(row.documents.values())
                    tokens = student.prompt("Read the evidence and answer.", text)
                    if len(tokens) > min(2048, student.context_limit):
                        raise ValueError("Contrast prompt exceeds its token limit")
                    samples[key] = student.activation(module, tokens)
                return samples[key]

            af, aw = sample(a, module)
            bf, bw = sample(b, module)
            inputs.append(bf - af)
            outputs.append(bw - aw)
        bank[key] = (module, np.mean(inputs, axis=0), np.mean(outputs, axis=0))
    return bank


def _checked_columns(columns, permission, size, limits):
    if not isinstance(columns, list) or not 1 <= len(columns) <= limits.columns:
        raise ValueError("Invalid column count")
    if any(type(c) is not int or not 0 <= c < size for c in columns) or len(
        set(columns)
    ) != len(columns):
        raise ValueError("Invalid column selection")
    if permission is not None and not set(columns) <= set(permission):
        raise ValueError("Column outside explicit tensor permission")
    return columns


def _finite_fp32(values: np.ndarray, label: str) -> np.ndarray:
    import numpy as np

    with np.errstate(over="ignore", invalid="ignore"):
        stored = values.astype(np.float32)
    if not np.isfinite(stored).all():
        raise ValueError(f"{label} overflows FP32")
    return stored


def compile_edits(student, program, allowed, bank, limits: Limits, seeds=(6741, 98821)):
    """Compile a short patch and same-column, pre-rounding norm controls."""
    import numpy as np

    edits = {}
    controls: list[dict[str, np.ndarray]] = [{} for _ in seeds]
    detail: list[dict] = []
    touched = 0
    read = 0
    operations = program.get("edits", [])
    if not isinstance(operations, list) or len(operations) > limits.operations:
        raise ValueError("Invalid operation count")
    for op in operations:
        if not isinstance(op, dict) or not isinstance(op.get("tensor"), str):
            raise TypeError("A tensor operation must name its tensor")
        tensor = op["tensor"]
        if tensor not in allowed or tensor in edits:
            raise ValueError(
                "Tensor is outside explicit permissions or already targeted"
            )
        if any(part.startswith("_") for part in tensor.split(".")):
            raise ValueError("Private tensor paths are forbidden")
        native = student.snapshot_tensor(tensor)
        shape = native.shape
        read += math.prod(shape)
        if len(shape) != 2 or read > limits.matrix_entries:
            raise ValueError("Matrix exceeds its read limit")
        scale = op.get("strength")
        if (
            not isinstance(scale, (int, float))
            or isinstance(scale, bool)
            or not 0 < scale <= 1
        ):
            raise ValueError("Invalid edit strength")
        if op.get("op") == "project_out" and set(op) == {
            "op",
            "tensor",
            "probe",
            "count",
            "strength",
        }:
            probe = op["probe"]
            if not isinstance(probe, str) or probe not in bank:
                raise ValueError("Unknown contrast probe")
            module, features, direction = bank[probe]
            if (
                tensor != f"{module}.weight"
                or features.shape != (shape[1],)
                or direction.shape != (shape[0],)
            ):
                raise ValueError("Contrast probe does not match the permitted matrix")
            if not np.isfinite(features).all() or not np.isfinite(direction).all():
                raise ValueError("Contrast probe must contain finite values")
            count = op["count"]
            if type(count) is not int or not 1 <= count <= limits.columns:
                raise ValueError("Invalid contrast column count")
            eligible = (
                list(range(shape[1]))
                if allowed[tensor] is None
                else list(allowed[tensor])
            )
            if not all(type(i) is int and 0 <= i < shape[1] for i in eligible):
                raise ValueError("Invalid tensor permission")
            columns = sorted(eligible, key=lambda i: (-abs(float(features[i])), i))[
                :count
            ]
            if len(columns) != count:
                raise ValueError("Requested more columns than tensor permissions allow")
            _checked_columns(columns, allowed[tensor], shape[1], limits)
            length = np.linalg.norm(direction.astype(np.float64))
            if not np.isfinite(length) or length == 0:
                raise ValueError("Contrast direction has no finite signal")
            u = direction.astype(np.float64) / length
        elif op.get("op") == "rank_one" and set(op) == {
            "op",
            "tensor",
            "columns",
            "left",
            "right",
            "strength",
        }:
            columns = _checked_columns(op["columns"], allowed[tensor], shape[1], limits)
            for field, size in (("left", shape[0]), ("right", len(columns))):
                data = op[field]
                if (
                    not isinstance(data, list)
                    or len(data) != size
                    or any(
                        type(v) not in (int, float) or not -1 <= v <= 1 for v in data
                    )
                ):
                    raise ValueError("Invalid bounded rank-one vector")
        else:
            raise ValueError("Unsupported tensor instruction or unknown argument")

        touched += shape[0] * len(columns)
        if touched > limits.touched_entries:
            raise ValueError("Edit exceeds write limit")
        weight = student.tensor(tensor)
        if (
            weight.shape != tuple(shape)
            or weight.dtype != np.float32
            or not np.isfinite(weight).all()
        ):
            raise ValueError("Adapter must return a finite FP32 representation")
        selected = weight[:, columns].astype(np.float64)
        if op["op"] == "project_out":
            delta = -scale * np.outer(u, u @ selected)
        else:
            delta = scale * np.outer(op["left"], op["right"])
        magnitude = float(np.linalg.norm(delta))
        if (
            not 0
            < magnitude
            <= limits.max_relative_norm * float(np.linalg.norm(selected))
        ):
            raise ValueError("Edit exceeds the relative-norm limit, or is zero")
        new = weight.copy()
        new[:, columns] = _finite_fp32(selected + delta, "Edit")
        edits[tensor] = new
        for seed, patch in zip(seeds, controls, strict=True):
            rng = np.random.default_rng([seed, len(detail)])
            a, b = rng.normal(size=shape[0]), rng.normal(size=len(columns))
            candidate = weight.copy()
            random_delta = magnitude * np.outer(
                a / np.linalg.norm(a), b / np.linalg.norm(b)
            )
            candidate[:, columns] = _finite_fp32(
                selected + random_delta, "Random control"
            )
            patch[tensor] = candidate
        detail.append(
            {
                "tensor": tensor,
                "columns": columns,
                "requested_entries": int(delta.size),
                "pre_rounding_norm": magnitude,
            }
        )
    return edits, controls, detail


@contextmanager
def temporary_patch(student, patch):
    records = {}
    invalidate = getattr(student, "invalidate_cache", None) if patch else None
    with ExitStack() as restore:
        if invalidate is not None:
            # First in, last out. Clear even when a write or rollback raises.
            restore.callback(invalidate)
        for name, value in patch.items():
            original = student.snapshot_tensor(name)
            restore.callback(student.restore_tensor, name, original)
            records[name] = student.store_tensor(name, value)
        if invalidate is not None:
            invalidate()
        yield records
