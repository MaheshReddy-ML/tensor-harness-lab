"""Rebuild the indexed source in a fresh directory and check archive bytes."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    archive = parser.parse_args().archive.resolve(strict=True)
    with TemporaryDirectory() as temp:
        subprocess.run(
            ["git", "checkout-index", "--all", f"--prefix={temp}{os.sep}"], check=True
        )
        subprocess.run(["uv", "build", "--sdist"], cwd=temp, check=True)
        rebuilt = Path(temp) / "dist" / archive.name
        with archive.open("rb") as a, rebuilt.open("rb") as b:
            digest = hashlib.file_digest(a, "sha256").hexdigest()
            if digest != hashlib.file_digest(b, "sha256").hexdigest():
                raise SystemExit(
                    "Source distributions differ. Check for unstaged files or build tool changes."
                )
        print(f"Identical source builds  {digest}")


if __name__ == "__main__":
    main()
