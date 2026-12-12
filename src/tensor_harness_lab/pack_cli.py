"""Create, validate and compare private local ReAct packs."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


def configure(parser: argparse.ArgumentParser) -> None:
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, description in (
        ("init", "write an editable starter file"),
        ("validate", "check cases, splits and budgets offline"),
        ("run", "compare both policies on a fixture or local model"),
        ("report", "read a completed comparison without loading weights"),
    ):
        p = stages.add_parser(name, help=description, description=description)
        p.add_argument("directory" if name == "report" else "file", type=Path)
        if name == "run":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument(
                "--model",
                type=Path,
                help="local MLX snapshot (default is the starter fixture)",
            )
            p.add_argument("--resume", action="store_true")
            p.add_argument(
                "--timeout", type=float, default=1800, help="wall seconds, default 1800"
            )
            p.add_argument(
                "--no-animation", action="store_true", default=argparse.SUPPRESS
            )
        if name == "report":
            p.add_argument(
                "--show-dev",
                action="store_true",
                help="include changed development IDs",
            )
            p.add_argument("--format", choices=("json", "markdown"), default="json")


def execute(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    argv: list[str],
    *,
    worker: bool = False,
) -> None:
    from . import pack
    from .storage import redact
    from .terminal import TerminalProgress

    result: dict
    try:
        if args.stage == "init":
            pack.init_pack(args.file)
            result = {"created": str(args.file)}
        elif args.stage == "validate":
            result = {"valid": True, **pack.load_pack(args.file).summary()}
        elif args.stage == "report":
            result = pack.pack_report(args.directory, show_dev=args.show_dev)
            if args.format == "markdown":
                from .episode_report import render_markdown

                print(f"# Local comparison ({result['primary']})")
                for name, summary in result["splits"].items():
                    print(f"\n## {name}\n\n" + render_markdown(summary))
                return
        else:
            if not math.isfinite(args.timeout) or not 0 < args.timeout <= 86400:
                raise ValueError("Choose a timeout over 0 and at most 86400 seconds")
            disabled = getattr(args, "no_animation", False)
            if not worker:
                cmd = [sys.executable, "-m", "tensor_harness_lab.pack_cli", *argv]
                if disabled and "--no-animation" not in argv:
                    cmd.append("--no-animation")
                status = subprocess.call(cmd, timeout=args.timeout)
                raise SystemExit(status if status >= 0 else 128 - status)
            progress = TerminalProgress(disabled=disabled)
            with progress.activity("Local comparison") as update:
                result = pack.run_pack(
                    args.file,
                    args.out,
                    model=args.model,
                    resume=args.resume,
                    progress=update,
                )
        print(json.dumps(result, indent=2))
    except subprocess.TimeoutExpired:
        parser.exit(
            124, "thlab: pack timed out. Use --resume if a pack manifest was saved.\n"
        )
    except KeyboardInterrupt:
        parser.exit(
            130, "thlab: interrupted. Use --resume if a pack manifest was saved.\n"
        )
    except ImportError as exc:
        parser.exit(
            2, f"thlab: {redact(str(exc))!a}. Run thlab doctor to check dependencies.\n"
        )
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
        OverflowError,
    ) as exc:
        parser.exit(2, f"thlab: {redact(str(exc))!a}. Check thlab pack --help.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="thlab pack")
    configure(parser)
    execute(parser, parser.parse_args(), sys.argv[1:], worker=True)
