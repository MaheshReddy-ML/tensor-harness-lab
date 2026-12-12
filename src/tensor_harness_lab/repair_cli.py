"""Investigate failed actions, compare repairs and freeze an independent student."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import repair
from .astra import _load
from .backend import MLXStudent
from .storage import digest_json, read_regular_json, redact
from .teacher import FileTeacher
from .terminal import TerminalProgress

STAGES = {
    "lock": "pin the local model, splits and tensor permissions",
    "observe": "collect development failures",
    "diagnose": "replay one development boundary with controlled changes",
    "nominate": "validate a teacher proposal and run an assisted replay",
    "screen": "seal the proposal and compare matched controls",
    "evaluate": "compare finalists on development, validation and regression",
    "freeze": "run the locked teacher-free test once",
    "transfer": "check a sealed harness on another model in a fresh run",
    "status": "read saved progress and decisions without loading a model",
}


def configure(parser: argparse.ArgumentParser) -> None:
    parser.description = __doc__
    parser.epilog = "Start with thlab repair lock MODEL RUN. Use thlab repair status RUN between stages."
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, help_text in STAGES.items():
        p = stages.add_parser(name, help=help_text, description=help_text)
        if name != "status":
            p.add_argument("model", type=Path, help="local MLX snapshot")
            p.add_argument(
                "--seconds",
                type=int,
                default=1800,
                help="stage deadline (default 1800 seconds)",
            )
            p.add_argument(
                "--no-animation", action="store_true", default=argparse.SUPPRESS
            )
        p.add_argument("directory", type=Path, help="private run directory")
        if name == "status":
            p.add_argument("--json", action="store_true")
            p.add_argument(
                "--compare", metavar="ARM", help="compare a saved arm with adaptive B"
            )
            p.add_argument(
                "--split", choices=("dev", "validation", "regression", "test")
            )
            p.add_argument(
                "--show-dev",
                action="store_true",
                help="include changed development IDs only",
            )
        if name == "lock":
            p.add_argument(
                "--tensor",
                action="append",
                default=[],
                help="permit a dense projection (repeat up to four times)",
            )
        if name in ("diagnose", "nominate"):
            p.add_argument(
                "--case", required=True, help="development case ID in failures.json"
            )
            p.add_argument(
                "--step", type=int, required=True, help="zero-based action index"
            )
        if name == "nominate":
            p.add_argument(
                "--report", required=True, type=Path, help="bounded proposal JSON"
            )
        if name == "transfer":
            p.add_argument(
                "--source", required=True, type=Path, help="sealed primary study"
            )


def comparison(
    directory: Path, arm: str, split: str, *, show_dev: bool = False
) -> dict:
    """Read a complete study without exposing case identifiers from held-out splits."""
    from .episode_report import paired_report

    if split not in ("dev", "validation", "regression", "test") or (
        show_dev and split != "dev"
    ):
        raise ValueError("Case details require the dev split")
    if arm == "B" or not arm.isascii() or not arm.isalnum():
        raise ValueError("Choose a saved comparison arm other than B")
    selection = repair._selection(directory)
    if split == "test":
        report = repair._final(directory, selection)
    else:
        report = _load(directory / f"{split}.json")
        if digest_json(report) != selection["reports"][split]:
            raise ValueError("Comparison evidence changed")

    def rows(name):
        if name not in report["rows"]:
            raise ValueError("Arm unavailable on this split. Check repair status.")
        data = _load(directory / f"{split}-{name}.json")["rows"]
        if digest_json(data) != report["rows"][name]:
            raise ValueError("Comparison traces changed")
        return data

    return paired_report(rows("B"), rows(arm), development=show_dev)


def status(directory: Path) -> dict:
    if not (directory / "protocol.json").is_file():
        raise ValueError("Start with thlab repair lock MODEL RUN")
    protocol = _load(directory / "protocol.json")
    report: dict = {
        "checkpoint": protocol["checkpoint"],
        "next": "observe",
        "attempts": 0,
        "results": {},
        "failures": {},
    }
    for name, following in (
        ("source", "transfer"),
        ("failures", "diagnose"),
        ("ledger", "screen"),
        ("candidate", "screen"),
        ("screen", "evaluate"),
        ("selection", "freeze"),
        ("final", None),
        ("transfer", None),
    ):
        if (directory / f"{name}.json").exists():
            data = _load(directory / f"{name}.json")
            report["next"] = following
            if name == "failures" and any(directory.glob("diagnostic-*.json")):
                report["next"] = "nominate"
            if name == "ledger":
                report["attempts"] = len(data["attempts"])
                if data["attempts"][-1]["status"] not in ("abstained", "nominated"):
                    report["next"] = (
                        "nominate" if report["attempts"] < 2 else "budget exhausted"
                    )
            if name == "selection":
                report["selected"] = repair._selection(directory)["selected"]
            if name == "final":
                report["deployed"] = repair._final(
                    directory, repair._selection(directory)
                )["deployed"]
    for name in ("screen", "dev", "validation", "regression", "final", "transfer"):
        if (directory / f"{name}.json").exists():
            result = _load(directory / f"{name}.json")
            report["failures"][name] = result["failures"]
            report["results"][name] = {
                arm: {
                    k: m[k]
                    for k in (
                        "n",
                        "exact",
                        "verified",
                        "raw_invalid",
                        "attempted_actions",
                        "rejected_calls",
                        "executed_invalid",
                        "invalid_at_cap",
                        "failure_details",
                        "retries",
                        "total_tokens",
                        "seconds",
                    )
                    if k in m
                }
                for arm, m in result["metrics"].items()
            }
    report["progress"] = {}
    for split in repair.SPLITS:
        for path in sorted(directory.glob(f"{split}-*.json")):
            report["progress"][path.stem] = len(_load(path)["rows"])
    return report


def render(report: dict, width: int = 80) -> str:
    lines = [
        f"Repair  /  {report['checkpoint'][:12]}  /  {report['attempts']} proposals"
    ]
    for split, arms in report["results"].items():
        lines.append(split.upper())
        lines.append("Arm      Exact   Verified  Invalid  Retries  Tokens    Time")
        for name, m in arms.items():
            lines.append(
                f"{name:8} {m['exact']:2}/{m['n']:<2} {m['verified']:5}     {m['raw_invalid']:3}/{m['attempted_actions']:<3} {m['retries']:5} {m['total_tokens']:8} {m['seconds']:6.1f}s"
            )
            if m.get("failure_details"):
                details = ", ".join(
                    f"{reason} {count}"
                    for reason, count in sorted(m["failure_details"].items())
                )
                lines.append(f"  {details}")
                lines.append(
                    f"  At cap {m['invalid_at_cap']}  Tool calls rejected {m['rejected_calls']}  Invalid executed {m['executed_invalid']}"
                )
        for arm, errors in report["failures"][split].items():
            if errors:
                lines.append(
                    f"  {arm} failed  "
                    + ", ".join(errors[:2])
                    + (f" (+{len(errors) - 2})" if len(errors) > 2 else "")
                )
    for label, count in report["progress"].items():
        split, arm = label.split("-", 1)
        if not any(
            row.get(arm, {}).get("n") == count
            for key, row in report["results"].items()
            if key in (split, "final" if split == "test" else "screen", "transfer")
        ):
            lines.append(f"{label}  {count} episode{'s' if count != 1 else ''} saved")
    if "selected" in report:
        lines.append(f"Selected  {report['selected']}")
    if "deployed" in report:
        lines.append(f"Independent student  {report['deployed']}")
    if report["next"]:
        lines.append(
            "Next  "
            + ("thlab repair " if report["next"] in STAGES else "")
            + report["next"]
        )
    return "\n".join(
        safe
        if len(safe) <= width
        else safe[: max(0, width - 3)] + "." * min(3, max(1, width))
        for line in lines
        for safe in [line.encode("unicode_escape").decode()]
    )


def _run(args):
    progress = TerminalProgress(disabled=getattr(args, "no_animation", False))
    d = args.directory
    with progress.activity(f"Repair / {args.stage}") as update:
        if update:
            update("loading-student")
        m = MLXStudent(args.model, memory_mib=8192)
        if args.stage == "lock":
            repair.lock(m, d, dict.fromkeys(args.tensor))
        elif args.stage == "diagnose":
            repair.diagnose(m, d, args.case, args.step, update)
        elif args.stage == "nominate":
            repair.nominate(
                m, d, args.case, args.step, FileTeacher(args.report), update
            )
        elif args.stage == "transfer":
            repair.transfer(m, d, args.source, update)
        else:
            getattr(repair, args.stage)(m, d, update)
    progress.complete("Repair stage saved")
    return status(d)


def execute(parser, args, argv, *, worker=False):
    try:
        if args.stage == "status":
            if args.compare is not None:
                from .episode_report import render_markdown

                split = args.split or "dev"
                paired = comparison(
                    args.directory, args.compare, split, show_dev=args.show_dev
                )
                paired.update(split=split, arm=args.compare)
                print(
                    json.dumps(paired, indent=2)
                    if args.json
                    else f"## {split} · B vs {args.compare}\n\n"
                    + render_markdown(paired)
                )
                return
            if args.show_dev or args.split:
                parser.error("Use --compare ARM with --split or --show-dev")
            report = status(args.directory)
            print(
                json.dumps(report, indent=2)
                if args.json
                else render(report, shutil.get_terminal_size().columns)
            )
            return
        if not 1 <= args.seconds <= 86400:
            parser.error("Choose a deadline between 1 and 86400 seconds")
        if not args.model.is_dir():
            parser.error("Model snapshot not found. Supply a local MLX directory.")
        if (
            args.stage not in ("lock", "transfer")
            and not (args.directory / "protocol.json").is_file()
        ):
            parser.error("Start with thlab repair lock MODEL RUN")
        if args.stage in ("diagnose", "nominate"):
            repair.development_boundary(args.case, args.step)
        if args.stage in ("observe", "diagnose", "nominate") and any(
            (args.directory / f"{name}.json").exists()
            for name in ("candidate", "selection", "seal", "source")
        ):
            parser.error("Study sealed. Use thlab repair status RUN.")
        if args.stage == "lock":
            if len(args.tensor) > 4 or len(args.tensor) != len(set(args.tensor)):
                parser.error("Choose up to four distinct projection tensors.")
            repair.validate_permissions(dict.fromkeys(args.tensor), [])
        if args.stage == "transfer" and not (args.source / "candidate.json").is_file():
            parser.error(
                "Seal a source proposal with thlab repair screen MODEL RUN first."
            )
        if (
            args.stage in ("screen", "evaluate")
            and not (args.directory / "ledger.json").is_file()
        ):
            parser.error("Run thlab repair nominate before screening or evaluation.")
        if args.stage == "freeze" and not (args.directory / "selection.json").is_file():
            parser.error("Run thlab repair evaluate before freezing.")
        if args.stage == "nominate" and not args.report.is_file():
            parser.error("Supply a teacher proposal with --report FILE.json")
        if args.stage == "nominate" and not isinstance(
            read_regular_json(args.report, 8192), dict
        ):
            parser.error("Expected a JSON object in the teacher report.")
        if worker:
            result = _run(args)
            if sys.stderr.isatty():
                print(
                    render(result, shutil.get_terminal_size().columns), file=sys.stderr
                )
            print(json.dumps(result))
            return
        cmd = [sys.executable, "-m", "tensor_harness_lab.repair_cli", *argv]
        if args.no_animation and "--no-animation" not in argv:
            cmd.append("--no-animation")
        code = subprocess.call(cmd, timeout=args.seconds)
        raise SystemExit(code if code >= 0 else 128 - code)
    except subprocess.TimeoutExpired:
        parser.exit(
            124,
            "thlab: stage deadline exceeded. Check thlab repair status RUN before resuming.\n",
        )
    except KeyboardInterrupt:
        parser.exit(130, "thlab: interrupted. Check thlab repair status RUN.\n")
    except ImportError:
        parser.exit(
            2,
            "thlab: install MLX on Apple Silicon with uv sync --locked --extra mlx.\n",
        )
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
        OverflowError,
        IndexError,
    ) as exc:
        parser.exit(2, f"thlab: {redact(str(exc))!a}. Check thlab repair status RUN.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="thlab repair")
    configure(parser)
    execute(parser, parser.parse_args(), sys.argv[1:], worker=True)
