"""Write a complete, synthetic MLX harness optimization example."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from tensor_harness_lab import Task


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def dataset(split, count):
    rows = []
    rng = random.Random(f"thlab:mlx-demo:{split}")
    for i, code in enumerate(rng.sample(range(10000, 99999), count)):
        name = f"project {split}-{i}"
        answer = f"VL{code}"
        docs = {"record": f"The approved inventory code for {name} is {answer}."}
        docs.update(
            {
                f"bulletin-{j}": (
                    f"Bulletin {j} lists general maintenance, scheduled audits, revised travel paperwork and archive inspections. "
                    "This bulletin covers routine administration and has no inventory approval. "
                )
                * 4
                for j in range(18)
            }
        )
        rows.append(
            Task(
                f"{split}-{i}",
                f"What is the approved inventory code for {name}?",
                docs,
                answer,
                ("record",),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--small",
        action="store_true",
        help="Write four validation items for a quick check; the normal gate refuses to promote it",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for split, count in (
        ("dev", 4),
        ("validation", 4 if args.small else 32),
        ("heldout", 16),
    ):
        write(
            args.out / f"{split}.json", [asdict(row) for row in dataset(split, count)]
        )
    write(
        args.out / "regression.json",
        [
            asdict(
                Task(
                    f"r-{i}",
                    f"Which label is listed for alpha-{i}?",
                    {"a": f"The label for alpha-{i} is item-{i}."},
                    f"item-{i}",
                    ("a",),
                    group="regression",
                )
            )
            for i in range(8)
        ],
    )
    write(
        args.out / "proposal.json",
        {
            "harness": {"retention": "lexical"},
            "rationale": "The original early evidence is dropped under FIFO.",
        },
    )
    write(
        args.out / "config.json",
        {
            "model": {"path": str(args.model.resolve())},
            "mode": "harness-only",
            "teacher": {"kind": "file", "path": "proposal.json"},
            "harness": {
                "budget": 640,
                "generation_cap": 80,
                "instruction": 'Return {"answer":"short value","citations":["source-id"]}.',
            },
            "splits": {
                split: f"{split}.json" for split in ("dev", "validation", "regression")
            },
        },
    )


if __name__ == "__main__":
    main()
