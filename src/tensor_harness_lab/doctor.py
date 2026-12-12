"""Offline installation and optional local MLX inference smoke check."""

import os
import platform
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from .backend import MLXStudent
from .checkpoint import Checkpoints
from .demo import run_demo
from .storage import redact


def _mlx_status() -> str:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return "MLX needs native Apple Silicon Python on macOS. The core demo runs without MLX."
    if not all(find_spec(pkg) for pkg in ("mlx", "mlx_lm")):
        return "Install MLX from the checkout with python -m pip install '.[mlx]'"
    return "installed"


def check(version: str, model: Path | None = None) -> dict:
    report: dict = {
        "ok": False,
        "version": version,
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.machine()}",
        "core": "pending",
        "mlx": _mlx_status(),
    }
    try:
        if os.name != "posix":
            raise ValueError("Use Linux, macOS or WSL for POSIX file locking.")
        with TemporaryDirectory(prefix="thlab check ") as work:
            run = Path(work) / "demo"
            trial = run_demo(run, weak=True)
            store = Checkpoints(run / "checkpoints", create=False)
            if not (
                trial["decisions"]["harness"]["accepted"]
                and not trial["decisions"]["weights"]["accepted"]
                and store.active() == trial["active"]
                and store.rollback() == trial["original"]
            ):
                raise ValueError("Local optimization or checkpoint rollback failed")
        report["core"] = "passed"
        if model is not None:
            if not model.is_dir():
                raise ValueError(
                    "Model snapshot not found. Use a directory containing config.json and weights."
                )
            if report["mlx"] != "installed":
                raise ValueError(report["mlx"])
            student = MLXStudent(model, memory_mib=8192)
            prompt = student.prompt("Reply briefly.", "Say hello.")
            if len(prompt) + 8 > student.context_limit:
                raise ValueError("Smoke prompt exceeds model context limit")
            response = student.generate(prompt, 8)
            if not response.text.strip():
                raise ValueError("Model returned no text for the smoke prompt")
            report["model"] = {
                "architecture": student.architecture,
                "inference": "passed",
                "tokens": response.output_tokens,
            }
        report["ok"] = True
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        OverflowError,
    ) as exc:
        report["error"] = redact(str(exc)).encode("unicode_escape").decode()
        if report["core"] == "pending":
            report["core"] = "failed"
    return report


def render(report: dict) -> str:
    lines = [
        f"Tensor Harness Lab {report['version']}  /  Python {report['python']}  /  {report['system']}",
        f"Core demo and rollback  {report['core']}",
        f"MLX  {report['mlx']}",
    ]
    if "model" in report:
        lines.append(f"Local inference  passed ({report['model']['architecture']})")
    if not report["ok"]:
        if report["error"] != report["mlx"]:
            lines.append(f"Check failed  {report['error']}")
    elif "model" not in report:
        lines.append("Try  thlab demo --weak-edit --out ./trial --format text")
    return "\n".join(lines)
