"""Offline evidence commands. Keep private study content out of terminal output."""

import argparse
import json
import shutil
import sys
from pathlib import Path

from .evidence import load_evidence, replay_evidence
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
    replay = stages.add_parser(
        "replay", help="grade saved replies without generating again"
    )
    replay.add_argument("dataset", type=Path)
    replay.add_argument("replies", type=Path)
    replay.add_argument(
        "--sources",
        action="store_true",
        help="measure source selection even when the answer is wrong",
    )
    for sub in (start, validate, replay):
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
    study = load_evidence(path)
    responses = {
        "colour": '{"answer":"green","citations":["a"]}',
        "place": '```json\n{"answer":"Cedar","citations":["a"]}\n```',
        "time": '{"answer":"noon","citations":[{"source_id":"a"}]}',
        "addition": '{"answer":6,"citations":["a"]}',
    }
    replies = {
        row.id: {
            "raw": responses[row.id],
            "context": dict(row.documents),
            "generation_cap": 80,
            "final_output_tokens": 16,
        }
        for row in study.cases
    }
    write_json(
        directory / "replies.json",
        {"version": 1, "sha256": study.sha256, "replies": replies},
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


def render_replay(result: dict) -> str:
    title = "Evidence replay"
    if interactive(sys.stdout):
        title = paint(title, TEAL)
    lines = [
        f"  {title}",
        f"  {result['cases']} cases   0 new calls",
        "",
        f"  {'Verified':<10} {'Raw':>4} {'After':>5} {'+':>4} {'-':>4}",
    ]
    for key, part in result["splits"].items():
        pair = part["verified"]
        lines.append(
            f"  {key:<10} {part['raw']['verified']:>4} {part['rendered']['verified']:>5}"
            f" {pair['gained']:>4} {pair['lost']:>4}"
        )
    lines.extend(["", "  After = rendered citations", "  + gained    - lost"])
    if any("sources" in part["raw"] for part in result["splits"].values()):
        compact = interactive(sys.stdout) and shutil.get_terminal_size().columns < 56
        lines.extend(["", "  Source selection by reply"])
        if not compact:
            lines.append("  Split      View   IDs  Full Miss Extra  Dup  Unk  Bad")
        for split, row in result["splits"].items():
            for arm, title in (("raw", "Raw"), ("rendered", "After")):
                c = row[arm]["sources"]
                if compact:
                    lines.extend(
                        [
                            f"  {split}  {title}",
                            f"    IDs {c['exact_ids']}   Full {c['complete']}",
                            f"    Miss {c['missing']}   Extra {c['extra']}",
                            f"    Dup {c['duplicate']}   Unk {c['unknown']}",
                            f"    Bad {c['unreadable']}",
                        ]
                    )
                else:
                    lines.append(
                        f"  {split:<10} {title:<5} {c['exact_ids']:>4} {c['complete']:>4} {c['missing']:>4} {c['extra']:>5} {c['duplicate']:>4} {c['unknown']:>4} {c['unreadable']:>4}"
                    )
        lines.extend(
            [
                "  IDs = exact citation set",
                "  Full = IDs and excerpts match",
                "  Dup = repeated ID",
                "  Unk = ID outside context",
                "  Bad = unreadable list",
                "  Defects can overlap",
            ]
        )
    return "\n".join(lines)


def execute(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        if args.stage == "init":
            result = load_evidence(_example(args.directory)).summary()
        elif args.stage == "replay":
            result = replay_evidence(
                load_evidence(args.dataset), args.replies, sources=args.sources
            )
        else:
            result = load_evidence(args.dataset, against=args.against).summary()
    except FileExistsError:
        parser.error("Directory already exists. Choose a new directory.")
    except OSError:
        parser.error("Cannot access the study. Check the path and file permissions.")
    except ValueError as exc:
        parser.error(str(exc))
    if args.format == "text":
        print(render_replay(result) if args.stage == "replay" else _summary(result))
        if args.stage == "init":
            print("  Created two example files")
            print("  cases.json and replies.json")
    else:
        print(json.dumps(result, indent=2))
