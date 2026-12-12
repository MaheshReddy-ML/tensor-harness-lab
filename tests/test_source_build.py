"""Check payload preservation and byte identity without requiring a model."""

import io
import tarfile
from pathlib import Path
from runpy import run_path

import pytest


def test_canonical_source_archives(tmp_path):
    normalize = run_path(str(Path(__file__).resolve().parents[1] / "build_backend.py"))[
        "normalize"
    ]
    outputs = []
    for n in (1, 2):
        src = tmp_path / f"in{n}.tar.gz"
        out = tmp_path / f"out{n}.tar.gz"
        with tarfile.open(src, "w:gz") as tar:
            for name in ["a", "b"] if n == 1 else ["b", "a"]:
                entry = tarfile.TarInfo(name)
                entry.uid = n
                entry.uname = f"user{n}"
                entry.mtime = n + 0.25
                entry.size = 1
                tar.addfile(entry, io.BytesIO(name.encode()))
        normalize(src, out, 123)
        outputs.append(out.read_bytes())
        with tarfile.open(out) as tar:
            assert tar.getnames() == ["a", "b"]
            for member in tar:
                assert member.mtime == 123 and member.uid == member.gid == 0
                assert not member.uname and not member.gname
                assert tar.extractfile(member).read() == member.name.encode()
    assert outputs[0] == outputs[1]


def test_reject_nonregular_sdist_entries(tmp_path):
    normalize = run_path(str(Path(__file__).resolve().parents[1] / "build_backend.py"))[
        "normalize"
    ]
    src = tmp_path / "input.tar.gz"
    with tarfile.open(src, "w:gz") as tar:
        link = tarfile.TarInfo("alias")
        link.type = tarfile.SYMTYPE
        link.linkname = "target"
        tar.addfile(link)
    with pytest.raises(ValueError):
        normalize(src, tmp_path / "out.tar.gz", 0)
