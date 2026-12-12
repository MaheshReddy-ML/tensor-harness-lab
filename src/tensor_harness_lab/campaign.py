"""Run an isolated local research stage with a wall-clock deadline."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .astra import discover, evaluate_frozen
from .backend import MLXStudent
from .teacher import FileTeacher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "trial", "freeze"))
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--tensor", action="append", default=[])
    parser.add_argument(
        "--mode", choices=("full", "failure", "restricted"), default="failure"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.stage == "trial") != (args.report is not None):
        parser.error("--report is required only for a trial")
    if not 1 <= args.seconds <= 86400 or len(args.tensor) > 4:
        parser.error("Choose 1..86400 seconds and at most four tensors")
    if not args.worker:
        try:
            code = subprocess.call(
                [
                    sys.executable,
                    "-m",
                    "tensor_harness_lab.campaign",
                    *sys.argv[1:],
                    "--worker",
                ],
                timeout=args.seconds,
            )
        except subprocess.TimeoutExpired:
            parser.exit(124, "Research deadline exceeded\n")
        raise SystemExit(code)
    student = MLXStudent(args.model, memory_mib=8192)
    if args.stage == "freeze":
        result = evaluate_frozen(student, args.directory)
        print(
            json.dumps(
                {
                    "selected": result["selected"],
                    "metrics": result["metrics"][result["selected"]],
                }
            )
        )
    else:
        state = discover(
            student,
            args.directory,
            FileTeacher(args.report) if args.report else None,
            seed=args.seed,
            mode=args.mode,
            allowed=dict.fromkeys(args.tensor),
        )
        print(
            state["attempts"][-1]["reason"]
            if args.report
            else args.directory / "request.json"
        )


if __name__ == "__main__":
    main()
