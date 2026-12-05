"""Verify a release directory's SHA256SUMS without executing its contents."""

import argparse
import hashlib
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    manifest = root / "SHA256SUMS"
    rows = manifest.read_text().splitlines()
    if not rows:
        raise SystemExit("Empty checksum manifest")
    seen = set()
    for row in rows:
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_.-]+)", row)
        if match is None or match[2] in {".", "..", "SHA256SUMS"} or match[2] in seen:
            raise SystemExit("Invalid checksum manifest")
        path = root / match[2]
        seen.add(match[2])
        if path.is_symlink() or not path.is_file():
            raise SystemExit(f"Missing or unsafe artifact: {match[2]}")
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != match[1]:
            raise SystemExit(f"Checksum mismatch: {path.name}")
        print(f"{path.name}: OK")


if __name__ == "__main__":
    main()
