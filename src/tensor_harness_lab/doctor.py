"""Offline installation and optional local MLX inference smoke check."""

import os
import platform
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from .backend import (
    MLXStudent,
    generate_checked,
    inspect_mlx_snapshot,
    snapshot_fingerprint,
)
from .checkpoint import Checkpoints
from .harness import Harness
from .storage import read_json, redact


def _mlx_status() -> str:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return "MLX needs native Apple Silicon Python on macOS. The core demo runs without MLX."
    if not all(find_spec(pkg) for pkg in ("mlx", "mlx_lm")):
        return "Install MLX from the checkout with python -m pip install '.[mlx]'"
    return "installed"


def _precision(path: Path) -> str:
    config = read_json(path / "config.json", 1024 * 1024)
    packed = config.get("quantization")
    if packed is None:
        packed = config.get("quantization_config")
    if packed is not None:
        bits = packed.get("bits") if isinstance(packed, dict) else None
        if type(bits) is not int or bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError(
                "Unrecognized packed precision. Check snapshot quantization bits."
            )
        return f"packed {bits}-bit"
    dtype = config.get("dtype")
    if dtype is None:
        dtype = config.get("torch_dtype")
    if dtype is None:
        return "unspecified"
    if dtype not in ("bfloat16", "float16", "float32"):
        raise ValueError(
            "Unsupported declared precision. Use a compatible text snapshot."
        )
    return f"dense {dtype}"


def _inspect(path: Path, checkpoints: Path | None, thinking: bool) -> dict:
    meta = inspect_mlx_snapshot(path)
    result = {**meta, "precision": _precision(path), "inference": "skipped"}
    if checkpoints is not None:
        store = Checkpoints(checkpoints, create=False)
        manifest = store.inspect(store.active())
        if manifest["base"] != snapshot_fingerprint(
            path, str(meta["architecture"]), thinking=thinking
        ):
            raise ValueError(
                "Checkpoint fingerprint mismatch. Use the original snapshot and thinking mode."
            )
        budget = Harness(**manifest["harness"]).budget
        if budget > int(meta["context_limit"]):
            raise ValueError("Checkpoint budget exceeds model context limit.")
        result.update(checkpoint="matched", budget=budget)
    return result


def check(
    version: str,
    model: Path | None = None,
    *,
    inspect_model: Path | None = None,
    checkpoints: Path | None = None,
    thinking: bool = False,
) -> dict:
    """Run the core fixture, optional MLX smoke, or metadata-only inspection."""
    report: dict = {
        "ok": False,
        "version": version,
        "python": platform.python_version(),
        "python_tested": (3, 11) <= sys.version_info[:2] <= (3, 14),
        "mlx_memory_limit_mib": 8192,
        "numpy_available": find_spec("numpy") is not None,
        "system": f"{platform.system()} {platform.machine()}",
        "core": "pending",
        "mlx": _mlx_status(),
    }
    try:
        if os.name != "posix":
            raise ValueError("Use Linux, macOS or WSL for POSIX file locking.")
        report["free_bytes"] = shutil.disk_usage(".").free
        try:
            pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and size > 0:
                report["physical_memory_bytes"] = pages * size
        except (AttributeError, OSError, ValueError):
            pass
        if model is not None and inspect_model is not None:
            raise ValueError("Choose either --model or --inspect-model.")
        if checkpoints is not None and inspect_model is None:
            raise ValueError("Pair --checkpoints with --inspect-model.")
        if thinking and checkpoints is None:
            raise ValueError("Use --thinking with --inspect-model and --checkpoints.")
        if inspect_model is not None:
            report["core"] = "skipped"
            report["model"] = _inspect(inspect_model, checkpoints, thinking)
            report["ok"] = True
            return report
        from .demo import run_demo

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
            student = MLXStudent(model, memory_mib=report["mlx_memory_limit_mib"])
            prompt = student.prompt("Reply briefly.", "Say hello.")
            if len(prompt) + 8 > student.context_limit:
                raise ValueError("Smoke prompt exceeds model context limit")
            response = generate_checked(student, prompt, 8)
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
    if not report.get("numpy_available", True):
        lines.append("Install the core package with NumPy to run the demo.")
    if not report.get("python_tested", True):
        lines.append("Use Python 3.11–3.14 for tested core compatibility.")
    if "free_bytes" in report:
        lines.append(f"Free disk here  {report['free_bytes'] / 2**30:.1f} GiB")
    if "physical_memory_bytes" in report:
        lines.append(
            f"Physical memory  {report['physical_memory_bytes'] / 2**30:.1f} GiB total"
        )
    if report.get("model", {}).get("inference") == "skipped":
        meta = report["model"]
        lines.append(
            f"Metadata only  {meta['architecture']} · {meta['precision']} · {meta['context_limit']} context tokens · {meta['weight_bytes']} bytes"
        )
        if "checkpoint" in meta:
            lines.append(f"Checkpoint  matched · {meta['budget']} tokens")
    elif "model" in report:
        lines.append(f"Local inference  passed ({report['model']['architecture']})")
    if not report["ok"]:
        if report["error"] != report["mlx"]:
            lines.append(f"Check failed  {report['error']}")
    elif "model" not in report:
        lines.append("Try  thlab demo --weak-edit --out ./trial --format text")
    return "\n".join(lines)
