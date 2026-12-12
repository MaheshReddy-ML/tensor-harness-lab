"""Content-addressed local checkpoint overlays with an atomic active pointer."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from .backend import Student, array_digest, file_digest
from .harness import Harness
from .storage import (
    atomic_write,
    digest_regular_file,
    read_regular_bytes,
    strict_json,
    sync_directory,
)
from .weights import temporary_patch

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_TENSOR = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.]{0,159}\Z")
_MAX_ARRAY_BYTES = 128 * 1024 * 1024
_MAX_MANIFEST_BYTES = 32768


def _hash_id(value: object) -> bool:
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def _tensor_name(name: str) -> bool:
    return _TENSOR.fullmatch(name) is not None and all(
        p and not p.startswith("_") for p in name.split(".")
    )


class Checkpoints:
    def __init__(self, root: Path, *, create: bool = True):
        self.root = root
        if create:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.is_symlink():
            raise ValueError("Checkpoint root must be a real directory")
        if not self.root.is_dir():
            raise FileNotFoundError("Checkpoint directory is missing or invalid")

    def save(
        self,
        student: Student,
        harness: Harness,
        patch: dict[str, np.ndarray],
        *,
        parent: str | None = None,
    ) -> str:
        import numpy as np

        base = student.fingerprint()
        if not _hash_id(base) or (
            parent is not None and self.inspect(parent)["base"] != base
        ):
            raise ValueError("Invalid or incompatible parent fingerprint")
        if len(patch) > 8 or sum(v.nbytes for v in patch.values()) > _MAX_ARRAY_BYTES:
            raise ValueError("Checkpoint patch exceeds storage limits")
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            staged = Path(directory) / "checkpoint"
            staged.mkdir(mode=0o700)
            entries = {}
            for i, (name, value) in enumerate(sorted(patch.items())):
                if (
                    not _tensor_name(name)
                    or value.ndim != 2
                    or value.dtype != np.float32
                    or value.shape != student.snapshot_tensor(name).shape
                    or not np.isfinite(value).all()
                ):
                    raise ValueError("Invalid checkpoint tensor")
                key = f"tensor-{i}.npy"
                with (staged / key).open("wb") as handle:
                    np.save(handle, value, allow_pickle=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                entries[name] = {
                    "file": key,
                    "sha256": file_digest(staged / key),
                    "value": array_digest(value),
                }
            meta = {
                "format": 1,
                "base": base,
                "harness": asdict(harness),
                "tensors": entries,
                "parent": parent,
            }
            data = json.dumps(meta, sort_keys=True, indent=2, allow_nan=False).encode()
            version = hashlib.sha256(data).hexdigest()
            atomic_write(staged / "manifest.json", data)
            target = self.root / version
            if not target.exists():
                try:
                    staged.rename(target)
                except OSError:
                    if not target.is_dir():
                        raise
            sync_directory(self.root)
            self.inspect(version)
            return version

    def inspect(self, version: str) -> dict:
        if not _hash_id(version):
            raise ValueError("Invalid checkpoint ID")
        path = self.root / version
        if path.is_symlink():
            raise ValueError("Symbolic links are forbidden in checkpoint overlays")
        data = read_regular_bytes(path / "manifest.json", _MAX_MANIFEST_BYTES)
        if hashlib.sha256(data).hexdigest() != version:
            raise ValueError("Checkpoint manifest checksum mismatch")
        manifest = strict_json(data)
        if (
            not isinstance(manifest, dict)
            or set(manifest) != {"format", "base", "parent", "harness", "tensors"}
            or type(manifest["format"]) is not int
            or manifest["format"] != 1
            or not _hash_id(manifest["base"])
            or (manifest["parent"] is not None and not _hash_id(manifest["parent"]))
            or not isinstance(manifest["tensors"], dict)
            or len(manifest["tensors"]) > 8
            or not isinstance(manifest["harness"], dict)
        ):
            raise ValueError("Invalid checkpoint manifest")
        try:
            Harness(**manifest["harness"])
        except (TypeError, ValueError):
            raise ValueError("Invalid checkpoint harness") from None
        used = set()
        length = 0
        for tensor, entry in manifest["tensors"].items():
            if (
                not _tensor_name(tensor)
                or not isinstance(entry, dict)
                or set(entry) != {"file", "sha256", "value"}
                or not isinstance(entry["file"], str)
                or not re.fullmatch(r"tensor-[0-9]+\.npy", entry["file"])
                or not _hash_id(entry["sha256"])
                or not _hash_id(entry["value"])
                or entry["file"] in used
            ):
                raise ValueError("Invalid checkpoint tensor metadata")
            name = entry["file"]
            digest, size = digest_regular_file(
                path / name, _MAX_ARRAY_BYTES + 8192 - length
            )
            if digest != entry["sha256"]:
                raise ValueError("Checkpoint tensor checksum mismatch")
            length += size
            used.add(name)
        return manifest

    def active(self) -> str:
        try:
            version = (
                read_regular_bytes(self.root / "CURRENT", 65).decode("ascii").strip()
            )
        except FileNotFoundError:
            raise FileNotFoundError("Checkpoint CURRENT pointer is missing") from None
        except UnicodeDecodeError:
            raise ValueError("Invalid checkpoint pointer") from None
        if not _hash_id(version):
            raise ValueError("Invalid checkpoint pointer")
        return version

    def activate(self, version: str) -> None:
        self.inspect(version)
        atomic_write(self.root / "CURRENT", (version + "\n").encode())

    def rollback(self, version: str | None = None) -> str:
        active = self.inspect(self.active())
        destination = version or active["parent"]
        if not destination or self.inspect(destination)["base"] != active["base"]:
            raise ValueError("Requested rollback has no compatible checkpoint")
        self.activate(destination)
        return destination

    def export(self, destination: Path, version: str | None = None) -> str:
        """Copy one verified overlay and pointer into a new, local directory."""
        version = version or self.active()
        meta = self.inspect(version)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Export destination must be new")
        destination.mkdir(mode=0o700)
        try:
            target = destination / version
            target.mkdir(mode=0o700)
            files = [
                "manifest.json",
                *(entry["file"] for entry in meta["tensors"].values()),
            ]
            for name in files:
                with (
                    (self.root / version / name).open("rb") as source,
                    (target / name).open("wb") as copied,
                ):
                    shutil.copyfileobj(source, copied)
                    copied.flush()
                    os.fsync(copied.fileno())
            sync_directory(target)
            Checkpoints(destination).activate(version)
            sync_directory(destination.parent)
        except BaseException:
            shutil.rmtree(destination)
            raise
        return version

    @contextmanager
    def use(self, student: Student, version: str | None = None) -> Iterator[Harness]:
        import numpy as np

        version = version or self.active()
        meta = self.inspect(version)
        if meta["base"] != student.fingerprint():
            raise ValueError("Checkpoint requires a different base model fingerprint")
        tensors = {}
        for name, entry in meta["tensors"].items():
            path = self.root / version / entry["file"]
            value = np.load(
                path, allow_pickle=False, mmap_mode="r", max_header_size=1024
            )
            native = student.snapshot_tensor(name)
            if (
                value.ndim != 2
                or value.dtype != np.float32
                or tuple(value.shape) != tuple(native.shape)
                or not np.isfinite(value).all()
                or array_digest(value) != entry["value"]
            ):
                raise ValueError("Decoded checkpoint tensor mismatch")
            tensors[name] = value
        with temporary_patch(student, tensors) as recorded:
            if any(
                r["digest"] != meta["tensors"][name]["value"]
                for name, r in recorded.items()
            ):
                raise ValueError("Applying checkpoint changed stored numerical values")
            yield Harness(**meta["harness"])
