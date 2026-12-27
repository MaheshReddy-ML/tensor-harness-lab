"""Private, append-only records. Assume a trusted local filesystem and operator."""

from __future__ import annotations

from pathlib import Path

from ..storage import digest_json, read_regular_json, write_json


def append(directory: Path, log: list[dict], kind: str, data: dict) -> None:
    """The caller holds the run lock. Publish a full record or leave the prior prefix."""
    path = directory / f"{len(log):04}.json"
    if path.exists() or path.is_symlink():
        raise ValueError("An experiment record already exists")
    entry = {
        "index": len(log),
        "previous": log[-1]["digest"] if log else None,
        "kind": kind,
        "data": data,
    }
    entry["digest"] = digest_json(entry)
    write_json(path, entry)
    path.chmod(0o400)
    log.append(entry)


def read(directory: Path) -> list[dict]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Expected a private experiment directory")
    paths = sorted(directory.glob("*.json"))
    if not 1 <= len(paths) <= 18:
        raise ValueError("Missing or excessive experiment records")
    log: list[dict] = []
    following = {
        "start": {"lock"},
        "lock": {"warmup", "failed"},
        "warmup": {"proposal", "failed"},
        "proposal": {"generation", "failed"},
        "generation": {"proposal", "seal", "failed"},
        "seal": {"test", "failed"},
        "test": {"approve"},
        "approve": {"rollback"},
    }
    for i, path in enumerate(paths):
        entry = read_regular_json(path, 2 << 20)
        if (
            path.name != f"{i:04}.json"
            or not isinstance(entry, dict)
            or entry.keys() != {"index", "previous", "kind", "data", "digest"}
            or entry["index"] != i
            or not isinstance(entry["data"], dict)
            or not isinstance(entry["kind"], str)
            or entry["kind"]
            not in following.get(log[-1]["kind"] if log else "start", set())
            or entry["previous"] != (log[-1]["digest"] if log else None)
            or entry["digest"]
            != digest_json({k: v for k, v in entry.items() if k != "digest"})
        ):
            raise ValueError("Experiment history is incomplete or damaged")
        log.append(entry)
    return log
