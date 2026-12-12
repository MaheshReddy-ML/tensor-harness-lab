"""Delegate PEP 517 to setuptools and normalize the source archive it emits."""

import gzip
import hashlib
import os
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory


def __getattr__(name):
    # Keep wheel, editable, metadata and requirement hooks from setuptools.
    from setuptools import build_meta

    return getattr(build_meta, name)


def normalize(source: Path, target: Path, epoch: int) -> None:
    """Retain source contents and remove machine-specific archive metadata."""
    with (
        tarfile.open(source, "r:gz") as original,
        target.open("wb") as output,
        gzip.GzipFile(fileobj=output, filename="", mode="wb", mtime=epoch) as stream,
        tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as archive,
    ):
        for member in sorted(original, key=lambda item: item.name):
            if not (member.isfile() or member.isdir()):
                raise ValueError("Unexpected source archive entry")
            payload = original.extractfile(member) if member.isfile() else None
            member.mtime = epoch
            member.pax_headers.clear()
            member.uid = member.gid = 0
            member.uname = member.gname = ""
            member.mode = 0o755 if member.isdir() or member.mode & 0o111 else 0o644
            archive.addfile(member, payload)


def _files(path: Path):
    with tarfile.open(path, "r:gz") as tar:
        return sorted(
            (m.name, hashlib.file_digest(tar.extractfile(m), "sha256").digest())
            for m in tar
            if m.isfile()
        )


def build_sdist(sdist_directory, config_settings=None):
    from setuptools import build_meta

    epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "0"))
    if not 0 <= epoch <= 0xFFFFFFFF:
        raise ValueError("SOURCE_DATE_EPOCH must fit a gzip timestamp")
    with TemporaryDirectory(dir=sdist_directory) as work:
        filename = build_meta.build_sdist(work, config_settings)
        source = Path(work) / filename
        target = Path(work) / "normalized.tar.gz"
        normalize(source, target, epoch)
        if _files(source) != _files(target):
            raise ValueError(
                "Source distribution contents changed during normalization"
            )
        target.replace(Path(sdist_directory) / filename)
        return filename
