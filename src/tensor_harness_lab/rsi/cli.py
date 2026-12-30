"""Local research CLI. The parent supervises the MLX worker's wall time."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from ..storage import redact
from ..terminal import TerminalProgress
from . import study
from .experiment import plan
from .policy import DEFAULT_LIMITS, Limits
from .probe import probe, render_probe


def configure(parser: argparse.ArgumentParser) -> None:
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, help_text in (
        ("plan", "validate data and reserve worst-case costs offline"),
        ("probe", "compare final development inputs before search"),
        ("run", "start a fresh frozen-weight MLX experiment"),
        ("report", "verify and read a private run without inference"),
        ("approve", "activate an eligible policy within this research run"),
        ("rollback", "restore this run's initial policy"),
    ):
        p = stages.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--format", choices=("json", "text"), default="json")
        if name in ("plan", "probe", "run"):
            p.add_argument("file", type=Path, help="version 1 evidence dataset")
            p.add_argument(
                "--against", type=Path, help="exclude an earlier evidence dataset"
            )
            if name == "probe":
                p.add_argument(
                    "--check-controls",
                    action="store_true",
                    help="generate two fixed control answers per development case",
                )
                p.add_argument("--seconds", type=int, default=DEFAULT_LIMITS.seconds)
            else:
                p.add_argument("--seed", type=int, default=17)
                for key, value in asdict(DEFAULT_LIMITS).items():
                    p.add_argument(
                        f"--{key}", type=int, default=value, help=f"default {value}"
                    )
            if name == "run":
                p.add_argument(
                    "--out", type=Path, required=True, help="new private directory"
                )
            if name in ("run", "probe"):
                p.add_argument(
                    "--model", type=Path, required=True, help="local MLX snapshot"
                )
                p.add_argument(
                    "--no-animation", action="store_true", default=argparse.SUPPRESS
                )
        else:
            p.add_argument("directory", type=Path)
            if name != "report":
                p.add_argument("--digest", required=True, help="reviewed report digest")


def render(result: dict) -> str:
    if "candidates" in result:
        return render_probe(result)
    if "reserved" in result:
        costs = result["reserved"]
        return (
            f"Validated {sum(result['blocks'].values())} cases. "
            f"Reserve {costs['calls']} calls and {costs['tokens']} tokens.\n"
            f"Dataset  {result['data']['sha256']}"
        )
    lines = [
        "Frozen context search",
        "Round  Strategy  Policy      Validation  Decision",
    ]
    for row in result["generations"]:
        for name, trial in row["strategies"].items():
            policy = trial["hypothesis"]["intervention"]
            metrics = row["observations"]["validation"][policy]
            score = f"{metrics['verified']}/{metrics['n']}"
            verdict = "rejected" if trial["reasons"] else "inherited"
            lines.append(
                f"{row['number']:>5}  {name:<8}  {policy:<11} {score:<11} {verdict}"
            )
            if trial["reasons"]:
                lines.append(f"       {trial['reasons'][0]}")
    if result["seal"]:
        lines.append(f"Stopped at {result['seal']['stop']}.")
    if result["test"]:
        test = result["test"]
        lines.append("Test     Policy          Verified   Exact    Tokens")
        for policy, metrics in test["observations"].items():
            verified = f"{metrics['verified']}/{metrics['n']}"
            lines.append(
                f"         {policy:<14}  {verified:>6}    {metrics['exact']:>4}    {metrics['tokens']:>6}"
            )
        lines.append(
            f"Used {test['used']['calls']} calls and {test['used']['tokens']} tokens."
        )
        for name in ("guided", "random"):
            if result["seal"][name]["diagnostic"]:
                lines.append(f"{name.capitalize()} test trial is diagnostic only.")
        if test["reasons"]:
            lines.append("Approval blocked. " + test["reasons"][0])
        elif result["stage"] == "test":
            lines.append("Eligible for human review.")
    else:
        lines.append("Incomplete experiment. Approval blocked.")
    lines.extend(
        [
            f"Stage    {result['stage']}",
            f"Active   {result['active']}",
            f"Digest   {result['digest']}",
        ]
    )
    return "\n".join(lines)


def execute(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    argv: list[str],
    *,
    worker: bool = False,
) -> None:
    try:
        if args.stage in ("plan", "probe", "run"):
            limits = Limits(
                **{
                    key: getattr(args, key, default)
                    for key, default in asdict(DEFAULT_LIMITS).items()
                }
            )
            if args.stage == "plan":
                result = plan(args.file, limits, args.seed, args.against)
            elif not worker:
                cmd = [sys.executable, "-m", "tensor_harness_lab.rsi.cli", *argv]
                if (
                    getattr(args, "no_animation", False)
                    and "--no-animation" not in argv
                ):
                    cmd.append("--no-animation")
                status = subprocess.call(cmd, timeout=limits.seconds)
                raise SystemExit(status if status >= 0 else 128 - status)
            elif args.stage == "probe":
                with TerminalProgress(disabled=args.no_animation).activity(
                    "Checking development inputs"
                ):
                    result = probe(
                        args.file,
                        args.model,
                        against=args.against,
                        check_controls=args.check_controls,
                        seconds=args.seconds,
                    )
            else:
                with TerminalProgress(disabled=args.no_animation).activity(
                    "Frozen context search"
                ) as progress:
                    result = study.run(
                        args.file,
                        args.out,
                        args.model,
                        limits=limits,
                        seed=args.seed,
                        against=args.against,
                        progress=progress,
                    )
        elif args.stage == "report":
            result = study.report(args.directory)
        else:
            result = study.review(
                args.directory, digest=args.digest, rollback=args.stage == "rollback"
            )
        print(
            render(result)
            if args.format == "text"
            else json.dumps(result, indent=2, allow_nan=False)
        )
    except (subprocess.TimeoutExpired, TimeoutError):
        if args.stage == "probe":
            parser.exit(
                124, "thlab: Development probe deadline reached. No run was created.\n"
            )
        parser.exit(
            124,
            "thlab: RSI deadline reached. Inspect the saved records with rsi report.\n",
        )
    except KeyboardInterrupt:
        parser.exit(130, "thlab: RSI experiment interrupted. No automatic restart.\n")
    except (
        ValueError,
        TypeError,
        OSError,
        KeyError,
        ImportError,
        RuntimeError,
        OverflowError,
    ) as exc:
        parser.exit(2, f"thlab: {redact(str(exc))!a}. Check thlab rsi --help.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="thlab rsi")
    configure(parser)
    parser.set_defaults(no_animation=False)
    execute(parser, parser.parse_args(), sys.argv[1:], worker=True)
