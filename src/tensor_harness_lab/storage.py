"""Bounded JSON and atomic files for local run state."""

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def strict_json(text: str | bytes) -> Any:
    def pairs(fields: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in fields:
            if key in result:
                raise ValueError("Duplicate JSON field")
            result[key] = value
        return result

    def constant(_: str) -> None:
        raise ValueError("Non-finite JSON numbers are forbidden")

    def finite_float(literal: str) -> float:
        value = float(literal)
        if not math.isfinite(value):
            constant(literal)
        return value

    try:
        return json.loads(
            text,
            object_pairs_hook=pairs,
            parse_constant=constant,
            parse_float=finite_float,
        )
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("Invalid JSON encoding or nesting") from exc


def read_bytes(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File exceeds its size limit")
    return data


def read_json(path: Path, limit: int) -> Any:
    return strict_json(read_bytes(path, limit))


def digest_json(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, data: bytes) -> None:
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path: Path, data: Any) -> None:
    atomic_write(path, (json.dumps(data, allow_nan=False, indent=2) + "\n").encode())


@contextmanager
def run_lock(directory: Path) -> Iterator[None]:
    """Keep two optimization processes from writing the same run directory."""
    import fcntl

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(directory / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another process owns this run directory") from None
        yield
    finally:
        os.close(fd)


def redact(text: str) -> str:
    """Scrub recognizable credentials before writing diagnostic text."""
    import re

    for name, value in os.environ.items():
        if (
            re.search(r"(^|_)(TOKEN|API_KEY|SECRET|PASSWORD)($|_)", name, re.IGNORECASE)
            and len(value) >= 8
        ):
            text = text.replace(value, "[redacted]")
    return re.sub(
        r"\b(?:gh[pousr]_[A-Za-z0-9_]{12,}|github_pat_[A-Za-z0-9_]{12,}|"
        r"sk-[A-Za-z0-9_-]{12,}|AKIA[A-Z0-9]{16})\b|"
        r"(?i:bearer\s+)[A-Za-z0-9._~-]{8,}",
        "[redacted]",
        text,
    )
