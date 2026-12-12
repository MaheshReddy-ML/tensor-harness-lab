"""Run a teacher-guided research stage or review its saved outcomes."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from .astra import discover, evaluate_frozen
from .backend import MLXStudent
from .campaign_status import render, status
from .storage import read_regular_json, redact
from .teacher import FileTeacher
from .terminal import TerminalProgress


def configure(parser: argparse.ArgumentParser) -> None:
    parser.description = __doc__
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, description in (
        ("inspect", "run a baseline and prepare a development request"),
        ("trial", "test a JSON proposal against paired controls"),
        ("freeze", "seal discovery and run the teacher-free test"),
        ("status", "review a saved campaign without loading weights"),
    ):
        stage = stages.add_parser(name, help=description, description=description)
        if name != "status":
            stage.add_argument("model", type=Path, help="local MLX snapshot directory")
            stage.add_argument(
                "--seconds",
                type=int,
                default=900,
                help="stage deadline in seconds (default 900)",
            )
            stage.add_argument(
                "--no-animation",
                action="store_true",
                default=argparse.SUPPRESS,
                help="disable live progress",
            )
            stage.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
        stage.add_argument("directory", type=Path, help="private campaign directory")
        if name == "status":
            stage.add_argument(
                "--json", action="store_true", help="print aggregate JSON"
            )
        if name == "trial":
            stage.add_argument(
                "--report", type=Path, required=True, help="teacher diagnosis JSON"
            )
        if name != "status":
            # Older module invocations may repeat the discovery flags on freeze.
            stage.add_argument(
                "--tensor",
                action="append",
                default=[],
                help="permit a dense matrix (repeat up to four times)",
            )
            stage.add_argument(
                "--mode",
                choices=("full", "failure", "restricted"),
                default="failure",
                help="teacher access (default failure)",
            )
            stage.add_argument(
                "--seed", type=int, default=42, help="dataset seed (default 42)"
            )


def _run(args, progress):
    with progress.activity(f"Campaign / {args.stage}") as update:
        if update:
            update("loading-student")
        student = MLXStudent(args.model, memory_mib=8192)
        if args.stage == "freeze":
            result = evaluate_frozen(student, args.directory, on_stage=update)
            selected = result["selected"]
            output = json.dumps(
                {"selected": selected, "metrics": result["metrics"][selected]}
            )
        else:
            state = discover(
                student,
                args.directory,
                FileTeacher(args.report) if args.stage == "trial" else None,
                seed=args.seed,
                mode=args.mode,
                allowed=dict.fromkeys(args.tensor),
                on_stage=update,
            )
            output = (
                state["attempts"][-1]["reason"]
                if args.stage == "trial"
                else str(args.directory / "request.json")
            )
    if progress.enabled:
        progress.complete("Campaign saved")
        print(
            render(status(args.directory), shutil.get_terminal_size().columns),
            file=sys.stderr,
        )
    print(output)


def execute(
    parser: argparse.ArgumentParser, args: argparse.Namespace, argv: list[str]
) -> None:
    try:
        if args.stage == "status":
            report = status(args.directory)
            print(
                json.dumps(report, indent=2)
                if args.json
                else render(report, shutil.get_terminal_size().columns)
            )
            return
        disabled = getattr(args, "no_animation", False)
        if not args.worker:
            if not 1 <= args.seconds <= 86400:
                parser.error("Choose a deadline between 1 and 86400 seconds")
            command = [
                sys.executable,
                "-m",
                "tensor_harness_lab.campaign",
                *argv,
                "--worker",
            ]
            if disabled and "--no-animation" not in argv:
                command.append("--no-animation")
            code = subprocess.call(command, timeout=args.seconds)
            raise SystemExit(code if code >= 0 else 128 - code)
        if args.stage == "trial":
            if not args.report.is_file():
                parser.error("Missing teacher report. Supply --report FILE.json.")
            if not isinstance(read_regular_json(args.report, 8192), dict):
                parser.error("Expected a JSON object in the teacher report.")
        if args.stage in ("inspect", "trial") and (
            len(args.tensor) > 4 or not 0 <= args.seed < 2**31
        ):
            parser.error("Choose at most four tensors and a seed in 0..2147483647.")
        if not args.model.is_dir():
            parser.error(
                "Model snapshot not found. Use the local directory containing config.json and weights."
            )
        if args.stage == "freeze" and not (args.directory / "state.json").is_file():
            parser.error("Run campaign inspect before freezing.")
        if args.stage != "freeze" and (args.directory / "freeze.json").exists():
            parser.error("Campaign is frozen. Use thlab campaign status RUN.")
        _run(args, TerminalProgress(disabled=disabled))
    except subprocess.TimeoutExpired:
        parser.exit(
            124,
            "thlab: research deadline exceeded. Check campaign status before retrying.\n",
        )
    except KeyboardInterrupt:
        parser.exit(130, "thlab: interrupted. Check campaign status before retrying.\n")
    except ImportError:
        parser.exit(
            2,
            "thlab: MLX dependencies unavailable. On Apple Silicon run uv sync --locked --extra mlx.\n",
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        OverflowError,
    ) as exc:
        parser.exit(2, f"thlab: {redact(str(exc))}\n")


def main():
    parser = argparse.ArgumentParser(prog="thlab campaign")
    configure(parser)
    execute(parser, parser.parse_args(), sys.argv[1:])


if __name__ == "__main__":
    main()
