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
        ("check", "check improvements and regressions in a completed pack"),
    ):
        p = stages.add_parser(name, help=description, description=description)
        p.add_argument(
            "directory" if name in ("report", "check") else "file", type=Path
        )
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
        if name == "check":
            p.add_argument("--format", choices=("json", "text"), default="json")
        if name == "report":
            p.add_argument(
                "--show-dev",
                action="store_true",
                help="include changed development IDs",
            )
            p.add_argument("--format", choices=("json", "markdown"), default="json")


def render_check(result: dict) -> str:
    """Render a compact verdict without prompts, generated text or case names."""
    import shutil
    import textwrap

    from .terminal import AMBER, LAVENDER, TEAL, interactive, paint

    tty = interactive(sys.stdout)
    width = max(24, shutil.get_terminal_size().columns - 1) if tty else 80
    compact = width < 48
    passed = result["status"] == "pass"
    verdict = result["status"].upper()
    if tty:
        verdict = paint(verdict, TEAL if passed else AMBER)
    title = "Pack check" if compact else "Local improvement check"
    header = (
        "  Verified       + / -"
        if compact
        else "  Verified       Before    After   Gained  Lost"
    )
    lines = [f"  {verdict}  {title}", "", paint(header, LAVENDER) if tty else header]

    def detail(message):
        lines.extend(
            textwrap.wrap(
                message, width, initial_indent="    ", subsequent_indent="      "
            )
        )

    for name, pair in result["splits"].items():
        left, right = pair["baseline"], pair["candidate"]
        delta = pair["verified"]
        n = left["n"]
        before, after = f"{left['verified']}/{n}", f"{right['verified']}/{n}"
        gained, lost = delta["gained"], delta["lost"]
        if compact:
            lines.append(f"  {name:<11} +{gained} / -{lost}")
            detail(f"{before} to {after}")
        else:
            lines.append(f"  {name:<12}{before:>9}{after:>9}{gained:>9}{lost:>6}")
        for issue in result["failures"].get(name, []):
            if issue in ("total_tokens limit", "seconds limit"):
                key = issue.split()[0]
                unit = "tokens" if key == "total_tokens" else "seconds"
                issue = f"{unit} {left[key]:.4g} to {right[key]:.4g} exceeds {result['max_cost_ratio']}x"
            detail("! " + issue.replace("_", " "))
    lines.append("")
    if result["fixture"]:
        detail("Fixture only. Use --model or an SDK student for evidence.")
    if result["missing"]:
        detail("Missing splits    " + ", ".join(result["missing"]))
    if result["no_gain"]:
        detail("No verified gain  " + ", ".join(result["no_gain"]))
    if result["failures"] or result["no_gain"]:
        detail("Keep the baseline. Review the paired report.")
    if result["missing"]:
        detail("Add fresh held-out cases and use a new run folder.")
    if passed:
        detail("Both held-out splits improved. No deployment changes.")
    return "\n".join(lines)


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
        elif args.stage == "check":
            result = pack.pack_check(args.directory)
            print(
                render_check(result)
                if args.format == "text"
                else json.dumps(result, indent=2)
            )
            if result["status"] != "pass":
                raise SystemExit(1)
            return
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
