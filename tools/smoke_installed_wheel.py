"""Exercise the packaged CLI in a clean environment from its built wheel."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def smoke(wheel: Path) -> None:
    wheel = wheel.resolve(strict=True)
    if wheel.suffix != ".whl":
        raise ValueError("Specify a built .whl file")
    with TemporaryDirectory(prefix="thlab-wheel-") as directory:
        root = Path(directory)
        environment = root / "venv"
        subprocess.run(
            ["uv", "venv", "--python", sys.executable, environment], check=True
        )
        subprocess.run(
            ["uv", "pip", "install", "--python", environment / "bin" / "python", wheel],
            check=True,
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        entrypoint = environment / "bin" / "thlab"
        store = root / "run" / "checkpoints"

        def cli(*args: str | Path) -> dict:
            completed = subprocess.run(
                [entrypoint, "--no-animation", *args],
                cwd=root,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            return json.loads(completed.stdout)

        trial = cli("demo", "--mode", "joint", "--weak-edit", "--out", root / "run")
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
    print(
        "Installed wheel passed the CLI demo, export, inspection and rollback checks."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    smoke(parser.parse_args().wheel)
