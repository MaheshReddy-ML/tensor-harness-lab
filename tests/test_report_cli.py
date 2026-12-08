import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tensor_harness_lab.cli", *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_report_cli_tracks_rollback_and_leaves_run_contents_intact(tmp_path):
    run_dir = tmp_path / "saved run"
    demo = cli("demo", "--mode", "joint", "--weak-edit", "--out", run_dir)
    assert demo.returncode == 0, demo.stderr
    selected = json.loads(demo.stdout)
    rolled_back = cli(
        "rollback",
        "--checkpoints",
        run_dir / "checkpoints",
        "--version",
        selected["original"],
    )
    assert rolled_back.returncode == 0, rolled_back.stderr
    before = {
        file.relative_to(run_dir): (file.read_bytes(), file.stat().st_mtime_ns)
        for file in run_dir.rglob("*")
        if file.is_file()
    }

    result = cli("report", run_dir)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    summary = json.loads(result.stdout)
    assert summary["selected_checkpoint"] == selected["active"]
    assert summary["active_checkpoint"] == selected["original"]
    assert summary["decisions"]["harness"]["accepted"]
    assert not summary["decisions"]["weights"]["accepted"]

    markdown = cli("report", run_dir, "--format", "markdown")
    assert markdown.returncode == 0, markdown.stderr
    assert markdown.stderr == ""
    assert "harness" in markdown.stdout.lower()
    assert "rejected" in markdown.stdout.lower()
    assert selected["original"] in markdown.stdout
    assert {
        file.relative_to(run_dir): (file.read_bytes(), file.stat().st_mtime_ns)
        for file in run_dir.rglob("*")
        if file.is_file()
    } == before


def test_report_cli_missing_run_fails_cleanly_without_creating_it(tmp_path):
    absent = tmp_path / "absent"
    result = cli("report", absent)
    assert result.returncode == 2
    assert not result.stdout and result.stderr.startswith("thlab:")
    assert "Traceback" not in result.stderr
    assert not absent.exists()


def test_cli_version_comes_from_installed_metadata():
    result = cli("--version")
    assert result.returncode == 0
    assert result.stdout.strip() == f"thlab {version('tensor-harness-lab')}"
