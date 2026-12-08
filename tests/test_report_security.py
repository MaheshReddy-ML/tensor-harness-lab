"""File-type and size checks for saved-run artifacts."""

import os
import subprocess
import sys

import pytest

from tensor_harness_lab.checkpoint import Checkpoints
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.harness import Harness
from tensor_harness_lab.storage import read_json


def test_report_reads_only_regular_bounded_files(tmp_path):
    from tensor_harness_lab.storage import read_regular_bytes, read_regular_json

    path = tmp_path / "report.json"
    path.write_bytes(b'{"ok":true}')
    size = path.stat().st_size
    assert read_regular_json(path, size) == {"ok": True}

    with pytest.raises(ValueError, match="size limit"):
        read_regular_bytes(path, size - 1)
    with pytest.raises(ValueError, match="size limit"):
        read_regular_bytes(path, -1)
    with pytest.raises(ValueError, match="regular file"):
        read_regular_bytes(tmp_path, size)
    with pytest.raises(FileNotFoundError, match="^Artifact file is missing$"):
        read_regular_json(tmp_path / "private-path.json", size)

    link = tmp_path / "linked.json"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="regular file"):
        read_regular_json(link, size)
    assert read_json(link, size) == {"ok": True}


def test_bounded_read_checks_bytes_even_if_file_growth_follows_stat(
    tmp_path, monkeypatch
):
    from tensor_harness_lab.storage import read_regular_bytes

    path = tmp_path / "changing.json"
    path.write_bytes(b"123")
    fstat = os.fstat
    old_stat = path.stat()

    def fstat_before_growth(fd):
        result = fstat(fd)
        if os.path.samestat(result, old_stat):
            path.write_bytes(b"123456")
        return result

    monkeypatch.setattr(os, "fstat", fstat_before_growth)
    with pytest.raises(ValueError, match="size limit"):
        read_regular_bytes(path, 3)


def test_checkpoint_open_without_create_never_creates_missing_directory(tmp_path):
    path = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="Checkpoint directory"):
        Checkpoints(path, create=False)
    assert not path.exists()

    store = Checkpoints(path)
    version = store.save(ToyStudent(), Harness(), {})
    store.activate(version)
    stamp = (path / "CURRENT").stat().st_mtime_ns
    assert Checkpoints(path, create=False).active() == version
    assert (path / "CURRENT").stat().st_mtime_ns == stamp

    alias = tmp_path / "alias"
    alias.symlink_to(path, target_is_directory=True)
    with pytest.raises(ValueError, match="real directory"):
        Checkpoints(alias, create=False)


@pytest.mark.parametrize("kind", ["report", "CURRENT", "manifest", "tensor"])
def test_artifact_reads_reject_fifos_without_blocking(tmp_path, kind):
    store = Checkpoints(tmp_path / "checkpoints")
    student = ToyStudent()
    version = store.save(student, Harness(), {"layer.weight": student.weight})
    store.activate(version)
    target = {
        "report": tmp_path / "report.json",
        "CURRENT": store.root / "CURRENT",
        "manifest": store.root / version / "manifest.json",
        "tensor": store.root / version / "tensor-0.npy",
    }[kind]
    target.unlink(missing_ok=True)
    os.mkfifo(target)

    script = """\
import sys
from pathlib import Path
from tensor_harness_lab.checkpoint import Checkpoints

root, kind, version, target = sys.argv[1:]
try:
    if kind == "report":
        from tensor_harness_lab.storage import read_regular_json
        read_regular_json(Path(target), 1024)
    elif kind == "CURRENT":
        Checkpoints(Path(root), create=False).active()
    else:
        Checkpoints(Path(root), create=False).inspect(version)
except ValueError as exc:
    assert "regular file" in str(exc)
else:
    raise AssertionError("Nonregular artifact was accepted")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(store.root), kind, version, str(target)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_pointer_and_manifest_reject_symlinks_to_valid_bytes(tmp_path):
    store = Checkpoints(tmp_path / "checkpoints")
    version = store.save(ToyStudent(), Harness(), {})
    store.activate(version)
    pointer = store.root / "CURRENT"
    pointer_target = tmp_path / "pointer.txt"
    pointer.rename(pointer_target)
    pointer.symlink_to(pointer_target)
    with pytest.raises(ValueError, match="regular file"):
        store.active()

    manifest = store.root / version / "manifest.json"
    manifest_target = tmp_path / "manifest.json"
    manifest.rename(manifest_target)
    manifest.symlink_to(manifest_target)
    with pytest.raises(ValueError, match="regular file"):
        store.inspect(version)
