"""Offline evidence commands. Keep private study content out of terminal output."""

import argparse
import json
import sys
from pathlib import Path

from .evidence import load_evidence
from .storage import write_json
from .terminal import TEAL, interactive, paint


def configure(parser: argparse.ArgumentParser) -> None:
    stages = parser.add_subparsers(dest="stage", required=True)
    start = stages.add_parser(
        "init", help="create a new directory of synthetic examples"
    )
    start.add_argument("directory", type=Path)
    validate = stages.add_parser("validate", help="check labels and split separation")
    validate.add_argument("dataset", type=Path)
    validate.add_argument(
        "--against", type=Path, help="also exclude overlap with a prior dataset"
    )
    for sub in (start, validate):
        sub.add_argument("--format", choices=("json", "text"), default="json")


def _example(directory: Path) -> Path:
    directory.mkdir(mode=0o700)
    path = directory / "cases.json"
    splits = {}
    for split, family, question, text, answer in (
        ("dev", "colour", "Which colour is the gate?", "The gate is green.", "green"),
        (
            "validation",
            "place",
            "Where did the train stop?",
            "The train stopped at Cedar.",
            "Cedar",
        ),
        ("test", "time", "When do the doors open?", "Doors open at noon.", "noon"),
        (
            "regression",
            "addition",
            "How many cups in total?",
            "Two red cups and three blue cups.",
            "5",
        ),
    ):
        splits[split] = [
            {
                "id": family,
                "source": "example",
                "family": family,
                "question": question,
                "documents": {"a": text},
                "answer": answer,
                "support": {"a": text},
            }
        ]
    write_json(
        path,
        {
            "version": 1,
            "sources": {
                "example": {"license": "Apache-2.0", "revision": "synthetic-1"}
            },
            "splits": splits,
        },
    )
    return path


def _summary(result: dict) -> str:
    title = "Evidence validated"
    if interactive(sys.stdout):
        title = paint(title, TEAL)
    cases = result["cases"]
    source_label = "source" if result["sources"] == 1 else "sources"
    lines = [
        f"  {title}",
        f"  {sum(cases.values())} cases   {result['sources']} {source_label}",
        "",
        "  Split        Cases  Families",
    ]
    for name, n in cases.items():
        lines.append(f"  {name:<11} {n:>5} {result['families'][name]:>9}")
    lines += ["", f"  SHA-256  {result['sha256'][:16]}", "  Full digest in JSON output"]
    return "\n".join(lines)


def execute(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        if args.stage == "init":
            study = load_evidence(_example(args.directory))
        else:
            study = load_evidence(args.dataset, against=args.against)
        result = study.summary()
    except FileExistsError:
        parser.error("Directory already exists. Choose a new directory.")
    except OSError:
        parser.error("Cannot access the study. Check the path and file permissions.")
    except ValueError as exc:
        parser.error(str(exc))
    if args.format == "text":
        print(_summary(result))
        if args.stage == "init":
            print("  Edit cases.json to begin.")
    else:
        print(json.dumps(result, indent=2))
