"""Exercise the packaged CLI in a clean environment from a wheel or sdist."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def smoke(artifact: Path) -> None:
    artifact = artifact.resolve(strict=True)
    if not artifact.is_file() or not artifact.name.endswith((".whl", ".tar.gz")):
        raise ValueError("Specify a built wheel or source distribution")
    with TemporaryDirectory(prefix="thlab-package-") as directory:
        root = Path(directory)
        environment = root / "venv"
        subprocess.run(
            ["uv", "venv", "--python", sys.executable, environment], check=True
        )
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                environment / "bin" / "python",
                artifact,
            ],
            check=True,
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        entrypoint = environment / "bin" / "thlab"
        for command, action in (
            ("campaign", "status"),
            ("repair", "status"),
            ("rsi", "probe"),
        ):
            subprocess.run(
                [entrypoint, command, action, "--help"],
                cwd=root,
                env=env,
                check=True,
                capture_output=True,
            )
        # The optional CPU adapter needs its pins even when built from an sdist.
        manifest = "qwen2.5-1.5b.sha256"
        installed = subprocess.run(
            [
                environment / "bin" / "python",
                "-c",
                (
                    "from importlib.resources import files; import sys; "
                    "sys.stdout.buffer.write((files('tensor_harness_lab') / sys.argv[1]).read_bytes())"
                ),
                manifest,
            ],
            check=False,
            cwd=root,
            env=env,
            capture_output=True,
        )
        source = Path(__file__).resolve().parents[1] / "src" / "tensor_harness_lab"
        if installed.returncode or installed.stdout != (source / manifest).read_bytes():
            raise RuntimeError(
                "Installed CPU manifest is missing or differs from the source"
            )
        store = root / "joint" / "checkpoints"

        def cli(*args: str | Path, expected: int = 0) -> dict:
            completed = subprocess.run(
                [entrypoint, "--no-animation", *args],
                cwd=root,
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            if completed.returncode != expected:
                raise RuntimeError(
                    f"Unexpected CLI status {completed.returncode} for {args[0]} {completed.stderr}"
                )
            return json.loads(completed.stdout)

        if not cli("doctor", "--json")["ok"]:
            raise RuntimeError("Installed environment failed the local check")
        evidence = root / "private study"
        summary = cli("evidence", "init", evidence)
        if (
            sum(summary["cases"].values()) != 4
            or cli("evidence", "validate", evidence / "cases.json") != summary
        ):
            raise RuntimeError("Installed evidence dataset failed preflight")
        replay = (
            "evidence",
            "replay",
            evidence / "cases.json",
            evidence / "replies.json",
        )
        playback = cli(*replay)
        if (
            playback["sha256"] != summary["sha256"]
            or playback["splits"]["validation"]["verified"]["gained"] != 1
            or playback["splits"]["regression"]["rendered"]["verified"] != 0
        ):
            raise RuntimeError("Installed evidence replay disagrees with the fixture")
        annotated = cli(*replay, "--sources")
        rows = annotated["splits"]
        if (
            rows["validation"]["raw"]["sources"]["unreadable"] != 1
            or rows["validation"]["rendered"]["sources"]["complete"] != 1
            or rows["regression"]["raw"]["sources"]["complete"] != 1
        ):
            raise RuntimeError("Installed source counts disagree with the fixture")
        for row in rows.values():
            for view in ("raw", "rendered"):
                del row[view]["sources"]
        if annotated != playback:
            raise RuntimeError("Source diagnostics changed the existing replay grades")
        # Exercise the optional planner without installing MLX or using a model.
        study = json.loads((evidence / "cases.json").read_bytes())
        study["splits"]["validation"].append(
            {
                "id": "fruit",
                "source": "example",
                "family": "fruit",
                "question": "Which fruit was picked?",
                "documents": {"b": "A pear was picked."},
                "answer": "pear",
                "support": {"b": "A pear was picked."},
            }
        )
        search = root / "search.json"
        search.write_text(json.dumps(study))
        planned = cli("rsi", "plan", search, "--generations", "1")
        if planned["blocks"]["validation-1"] != 2 or planned["module"] != "context-v1":
            raise RuntimeError("Installed frozen-context planner failed")
        pack = root / "editable cases.json"
        output = root / "local pack"
        cli("pack", "init", pack)
        if not cli("pack", "validate", pack)["valid"]:
            raise RuntimeError("Installed starter pack failed preflight")
        run = ("pack", "run", pack, "--out", output)
        paired = cli(*run)
        check = cli("pack", "check", output, expected=1)
        if (
            not check["fixture"]
            or check["status"] != "hold"
            or check["missing"] != ["validation", "test"]
            or check["splits"] != paired["splits"]
        ):
            raise RuntimeError("Starter comparison lacks held-out evidence")
        if (
            cli(*run, "--resume") != paired
            or cli("pack", "report", output) != paired
            or any(
                split["verified"]["retained"] != 1 or "cases" in split
                for split in paired["splits"].values()
            )
        ):
            raise RuntimeError("Pack resume or private comparison failed")
        for mode, intervention in (
            ("harness-only", "harness"),
            ("wsp-only", "weights"),
        ):
            mode_report = cli("demo", "--mode", mode, "--out", root / mode)
            if (
                set(mode_report["decisions"]) != {intervention}
                or not mode_report["decisions"][intervention]["accepted"]
            ):
                raise RuntimeError(
                    f"Packaged CLI made an unexpected decision in {mode} mode"
                )

        trial = cli("demo", "--mode", "joint", "--weak-edit", "--out", root / "joint")
        if (
            not trial["decisions"]["harness"]["accepted"]
            or trial["decisions"]["weights"]["accepted"]
        ):
            raise RuntimeError("Packaged CLI did not retain only the accepted harness")

        exported = root / "export"
        cli("export", "--checkpoints", store, "--out", exported)
        overlay = cli("inspect", "--checkpoints", exported)
        if overlay["version"] != trial["active"] or overlay["tensors"]:
            raise RuntimeError(
                "Export did not preserve the accepted harness with original weights"
            )
        if cli("rollback", "--checkpoints", store)["active"] != trial["original"]:
            raise RuntimeError("Packaged CLI did not restore the original checkpoint")
        report = cli("report", root / "joint")
        if (
            report["selected_checkpoint"] != trial["active"]
            or report["active_checkpoint"] != trial["original"]
        ):
            raise RuntimeError(
                "Packaged report did not distinguish selection from rollback"
            )
    print(f"{artifact.name} passed the installed CLI checks in all three modes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    smoke(parser.parse_args().artifact)
