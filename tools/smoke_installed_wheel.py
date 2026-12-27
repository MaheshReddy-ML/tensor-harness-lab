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
        for command in ("campaign", "repair"):
            subprocess.run(
                [entrypoint, command, "status", "--help"],
                cwd=root,
                env=env,
                check=True,
                capture_output=True,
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
        playback = cli(
            "evidence", "replay", evidence / "cases.json", evidence / "replies.json"
        )
        if (
            playback["sha256"] != summary["sha256"]
            or playback["splits"]["validation"]["verified"]["gained"] != 1
            or playback["splits"]["regression"]["rendered"]["verified"] != 0
        ):
            raise RuntimeError("Installed evidence replay disagrees with the fixture")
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
