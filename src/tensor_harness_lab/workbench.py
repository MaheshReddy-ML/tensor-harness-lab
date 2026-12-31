"""A local terminal session for the offline demo and editable task packs."""

import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from .terminal import AMBER, LAVENDER, TEAL, TerminalProgress, paint, supports_symbols

_COMMANDS = {
    "/demo": ("[folder]", "Run the offline demo", "Run demo"),
    "/doctor": ("", "Check installation and rollback", "Check setup"),
    "/init": ("[file]", "Create an editable task pack", "Create pack"),
    "/validate": ("[file]", "Check cases and budgets", "Check pack"),
    "/compare": ("[folder]", "Compare policies on the fixture", "Run pack"),
    "/resume": ("[folder]", "Continue a fixture comparison", "Resume pack"),
    "/check": ("[folder]", "Check held-out improvement", "Check gains"),
    "/evidence": ("[folder]", "Replay saved citation checks", "Replay cites"),
    "/sources": ("[folder]", "Check cited sources offline", "Check cites"),
    "/report": ("[folder]", "Review a saved result", "Read result"),
    "/help": ("", "Show commands", "Commands"),
    "/quit": ("", "Close this session", "Exit"),
}


def _editing() -> bool:
    try:
        import readline
    except ImportError:
        return False

    def complete(text: str, index: int) -> str | None:
        if readline.get_begidx():
            return None
        matches = [name + " " for name in _COMMANDS if name.startswith(text)]
        return matches[index] if index < len(matches) else None

    readline.set_completer_delims(" \t")
    readline.set_completer(complete)
    if (
        "libedit" in (readline.__doc__ or "")
        or getattr(readline, "backend", "") == "editline"
    ):
        readline.parse_and_bind("bind ^I rl_complete")
    else:
        readline.parse_and_bind("tab: complete")
    return True


def _home(version: str, editing: bool, symbols: bool) -> None:
    width = min(76, shutil.get_terminal_size().columns - 1)
    rule = "─" if symbols else "-"
    logo = "◢◤" if symbols else "//"
    brand = "Tensor Harness Lab" if width >= 24 else "thlab"
    suffix = f"   v{version}"
    print()
    print(
        "  "
        + paint(logo, TEAL)
        + "  "
        + paint(brand, LAVENDER)
        + (suffix if width >= 6 + len(brand + suffix) else "")
    )
    print(paint("  " + rule * (width - 3), TEAL))
    if width >= 48:
        print("  Local session    Start with /demo or /init")
    for name, (arg, description, short) in _COMMANDS.items():
        if name in ("/demo", "/init", "/help"):
            print()
        key = paint(f"{name:<11}", TEAL)
        if width >= 58:
            detail = f"{arg:<11} {description}"
        elif width >= 27:
            detail = short
        else:
            detail = ""
        print(f"  {key} {detail}".rstrip())
    if editing and width >= 47:
        print("\n  Tab completes commands    Up recalls input")
    print()


def _comparison(result: dict) -> None:
    score = result["primary"]
    print(paint(f"  Local comparison  /  {score}", LAVENDER))
    print("  Baseline to candidate")
    arrow = "→" if supports_symbols(sys.stdout) else "->"
    for name, pair in result["splits"].items():
        before, after = pair["baseline"], pair["candidate"]
        n = before["n"]
        counts = pair[score]
        print(f"\n  {name:<12} {before[score]}/{n} {arrow} {after[score]}/{n}")
        print(
            f"  {counts['retained']} retained  {paint(str(counts['gained']) + ' gained', TEAL)}  {paint(str(counts['lost']) + ' lost', AMBER if counts['lost'] else TEAL)}"
        )
        print(f"  Tokens  {before['total_tokens']:,} {arrow} {after['total_tokens']:,}")


def _path(text: str) -> Path:
    if not text.isprintable() or not text.strip() or text.startswith("-"):
        raise ValueError("Use a printable path. Prefix a leading dash with ./")
    path = Path(text).expanduser()
    if not str(path).isprintable():
        raise ValueError("Use a printable path.")
    if str(path).startswith("-"):
        return path.absolute()
    return path


def _search_report(directory: Path) -> None:
    """Summarize a verified journal without replaying test or offering activation."""
    from .rsi.policy import Context
    from .rsi.study import report

    result = report(directory)
    active = result["active"]
    if active not in Context.controls + Context.candidates:
        raise ValueError("Unknown context policy in saved run")
    print(paint("  Frozen context search", LAVENDER))
    print(f"  Stage   {result['stage']}")
    print(f"  Active  {active}")
    print(f"  Rounds  {len(result['generations'])}")
    test = result["test"]
    if test is None:
        print("  Incomplete. Approval blocked.")
        return
    for name in ("guided", "random"):
        if result["seal"][name]["diagnostic"]:
            print(f"  {name.capitalize()} trial is diagnostic")
    if result["stage"] == "rollback":
        print("  Original policy restored.")
    elif result["stage"] == "approve":
        print("  Local approval recorded.")
    elif result["eligible"]:
        print("  Eligible for human review.")
    else:
        print("  Approval blocked.")
    used = test["used"]
    print(f"  Calls   {int(used['calls']):,}")
    print(f"  Tokens  {int(used['tokens']):,}")


def _report(directory: Path) -> None:
    if (directory / "pack.json").is_file():
        from .pack import pack_report

        _comparison(pack_report(directory))
        print(
            "\n  thlab pack report "
            + shlex.quote(str(directory))
            + " --format markdown"
        )
    elif (directory / "0000.json").is_file() and not (directory / "run.json").is_file():
        _search_report(directory)
    else:
        from .reporting import render_decisions, summarize_run

        summary = summarize_run(directory)
        print(
            render_decisions(
                {
                    "active": summary["selected_checkpoint"],
                    "decisions": summary["decisions"],
                },
                directory,
                terminal=True,
            )
        )
        if summary["source_integrity"] == "legacy":
            print("  Legacy report without a verified checksum.")
        if not summary["selection_active"]:
            print("  Current checkpoint differs from this selection.")


def _compare(pack_file: Path, out: Path, resume: bool, disabled: bool) -> bool:
    args = ["pack", "run", str(pack_file), "--out", str(out)]
    if disabled:
        args.append("--no-animation")
    if resume:
        args.append("--resume")
    # Keep the same subprocess deadline and cancellation behavior as pack run.
    run = subprocess.run(
        [sys.executable, "-P", "-m", "tensor_harness_lab.cli", *args],
        stdout=subprocess.PIPE,
        check=False,
    )
    if run.returncode:
        return False
    _comparison(json.loads(run.stdout))
    return True


def session(version: str, disabled: bool) -> None:
    from .storage import redact

    symbols = supports_symbols(sys.stdout)
    editing = _editing()
    progress = TerminalProgress(disabled)
    pack_file = Path("cases.json")
    comparison = Path("comparison")
    last: Path | None = None
    _home(version, editing, symbols)
    while True:
        try:
            words = shlex.split(input("  › " if symbols else "  > "))
            if not words:
                continue
            command = words[0]
            if command not in _COMMANDS:
                raise ValueError("Unknown command. Type /help for the list.")
            argument = _COMMANDS[command][0]
            if len(words) > 2 or (not argument and len(words) > 1):
                raise ValueError(f"Use {command} {argument}".rstrip())
            path = _path(words[1]) if len(words) > 1 else None
            if command == "/quit":
                return
            if command == "/help":
                _home(version, editing, symbols)
                continue
            if command == "/doctor":
                from .doctor import check, render

                report = check(version)
                print(render(report))
                if report["ok"]:
                    print(paint("  Ready for /demo", TEAL))
            elif command == "/demo":
                from .demo import run_demo
                from .reporting import render_decisions

                out = path or Path("trial")
                if out.exists():
                    raise ValueError(
                        "Folder already exists. Use /report or /demo with a new folder."
                    )
                print(f"  Saving the demo in {out}")
                with progress.activity("Offline demo") as stage:
                    result = run_demo(out, weak=True, on_stage=stage)
                print(render_decisions(result, out, terminal=True))
                last = out
                print("  Use /report to review this run.")
            elif command in ("/init", "/validate"):
                from .pack import init_pack, load_pack

                file = path or pack_file
                if command == "/init":
                    init_pack(file)
                    print(paint("  Pack ready", TEAL) + f"  {file}")
                    print("  Edit the file, then use /validate.")
                else:
                    info = load_pack(file).summary()
                    print(
                        paint("  Valid", TEAL)
                        + f"  {sum(info['cases'].values())} cases  /  {info['steps']} steps  /  {info['context']} tokens"
                    )
                    print(f"  Use /compare to run both policies on {file}.")
                pack_file = file
            elif command in ("/compare", "/resume"):
                out = path or comparison
                if command == "/compare" and out.exists():
                    raise ValueError(
                        "Folder already exists. Use /resume or /compare with a new folder."
                    )
                print(f"  Fixture   {pack_file}   /   Output   {out}", flush=True)
                comparison = out
                if not _compare(pack_file, out, command == "/resume", disabled):
                    continue
                print(f"\n  Saved  {out}    /report to review    /check for gains")
                last = out
            elif command == "/check":
                from .pack import pack_check
                from .pack_cli import render_check

                target = path or comparison
                if not (target / "pack.json").is_file():
                    raise ValueError("Use /check PACK_FOLDER or start with /compare.")
                print(render_check(pack_check(target)))
                comparison = last = target
            elif command in ("/evidence", "/sources"):
                from tempfile import TemporaryDirectory

                from .evidence import load_evidence, replay_evidence
                from .evidence_cli import _example, render_replay

                if path is None:
                    with TemporaryDirectory() as tmp:
                        cases = _example(Path(tmp) / "example")
                        result = replay_evidence(
                            load_evidence(cases),
                            cases.parent / "replies.json",
                            sources=command == "/sources",
                        )
                    print("  Synthetic example")
                else:
                    if not all(
                        (path / name).is_file()
                        for name in ("cases.json", "replies.json")
                    ):
                        raise ValueError("Need cases.json + replies.json")
                    result = replay_evidence(
                        load_evidence(path / "cases.json"),
                        path / "replies.json",
                        sources=command == "/sources",
                    )
                print(render_replay(result))
            elif command == "/report":
                directory = path or last
                if directory is None:
                    raise ValueError("Use /report FOLDER or start with /demo.")
                _report(directory)
                if (directory / "pack.json").is_file():
                    comparison = directory
                last = directory
            print()
        except EOFError:
            print()
            return
        except KeyboardInterrupt:
            print("\n  Cancelled. Use /quit to leave.\n")
        except FileExistsError:
            print("  File already exists. Use /validate FILE or /init with a new file.")
        except (
            ValueError,
            RuntimeError,
            TypeError,
            KeyError,
            ImportError,
            OverflowError,
            OSError,
        ) as exc:
            print(
                paint("  ! ", AMBER)
                + redact(str(exc)).encode("unicode_escape").decode()
            )
