"""Command line entry point."""

import argparse
import json
import math
import subprocess
import sys
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

from .backend import MLXStudent, file_digest, inspect_mlx_snapshot
from .benchmark import (
    compare,
    dump_results,
    evaluate,
    load_tasks,
    load_tasks_with_digest,
    summarize,
    verify_splits,
)
from .checkpoint import Checkpoints
from .harness import EvidenceLabel, Harness, answer_with_context, validate_context_input
from .optimize import MODES, Gate, candidate_harness, optimize, validate_proposal
from .storage import digest_json, read_json, redact, write_json
from .teacher import FileTeacher, LocalTeacher, Teacher
from .terminal import TerminalProgress, interactive
from .weights import Limits, validate_permissions


def _fields(value, required, optional, area):
    if (
        not isinstance(value, dict)
        or not required <= value.keys()
        or value.keys() - required - optional
    ):
        raise ValueError(f"Invalid {area} configuration")


def _read_config(path: Path):
    spec = read_json(path, 128 * 1024)
    _fields(
        spec,
        {"model", "teacher", "splits"},
        {
            "mode",
            "harness",
            "gate",
            "allowed",
            "probes",
            "limits",
            "teacher_retries",
        },
        "optimization",
    )
    _fields(spec["model"], {"path"}, {"thinking", "memory_mib"}, "model")
    if type(spec["model"].get("thinking", False)) is not bool or (
        "memory_mib" in spec["model"]
        and (
            type(spec["model"]["memory_mib"]) is not int
            or not 512 <= spec["model"]["memory_mib"] <= 262144
        )
    ):
        raise ValueError("Invalid model settings")
    if not isinstance(spec["teacher"], dict):
        raise TypeError("Invalid teacher configuration")
    kind = spec["teacher"].get("kind")
    if kind not in ("mlx", "file"):
        raise ValueError("Teacher must be a local file or MLX model")
    _fields(
        spec["teacher"],
        {"kind", "path"},
        {"max_tokens", "name"} if kind == "mlx" else set(),
        "teacher",
    )
    teacher_budget = spec["teacher"].get("max_tokens", 640)
    if type(teacher_budget) is not int or not 64 <= teacher_budget <= 2048:
        raise ValueError("Invalid teacher token limit")
    _fields(spec["splits"], {"dev", "validation", "regression"}, set(), "splits")
    if spec.get("mode", "joint") not in MODES:
        raise ValueError("Invalid optimization mode")
    if (
        type(spec.get("teacher_retries", 0)) is not int
        or not 0 <= spec.get("teacher_retries", 0) <= 3
    ):
        raise ValueError("Invalid teacher retry count")

    def resolve(raw):
        if not isinstance(raw, str) or not raw or len(raw) > 4096:
            raise ValueError("Expected a local filesystem path")
        return (path.parent / raw).resolve(strict=True)

    return spec, resolve


def _require_fresh_output(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output path already exists: {path}")


def _open_checkpoints(path: Path) -> Checkpoints:
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {path}")
    return Checkpoints(path, create=False)


def run(
    config_path: Path,
    out: Path | None,
    *,
    dry_run: bool = False,
    resume: bool = False,
    on_stage: Callable[[str], None] | None = None,
):
    spec, resolve = _read_config(config_path)
    harness = Harness(**spec.get("harness", {}))
    limits = Limits(**spec.get("limits", {}))
    gate = Gate(**spec.get("gate", {}))
    names = ("dev", "validation", "regression")
    splits = tuple(load_tasks(resolve(spec["splits"][key])) for key in names)
    verify_splits(*splits)
    model_path = resolve(spec["model"]["path"])
    teacher_path = resolve(spec["teacher"]["path"])
    mode = spec.get("mode", "joint")
    allowed = spec.get("allowed", {})
    probes = spec.get("probes", [])
    validate_permissions(allowed, probes)
    if dry_run:
        student = inspect_mlx_snapshot(model_path)
        context_limit = int(student["context_limit"])
        budgets = {harness.budget} | {
            task.budget for split in splits for task in split if task.budget is not None
        }
        if max(budgets) > context_limit:
            raise ValueError(
                f"Task or harness budget exceeds student context limit ({context_limit})"
            )
        if min(budgets) <= harness.generation_cap:
            raise ValueError("Task budget must be larger than the generation cap")
        teacher_kind = spec["teacher"]["kind"]
        result = {
            "valid": True,
            "mode": mode,
            "teacher": teacher_kind,
            "sizes": dict(zip(names, map(len, splits), strict=True)),
            "student": student,
            "validation_gate": {
                "minimum_cases": gate.min_cases,
                "enough_cases": len(splits[1]) >= gate.min_cases,
            },
        }
        if teacher_kind == "file":
            proposal = FileTeacher(teacher_path).propose({})
            plan = validate_proposal(proposal.text, limits, mode)
            if plan.get("harness"):
                candidate_harness(harness, plan["harness"])
        else:
            result["teacher_snapshot"] = inspect_mlx_snapshot(teacher_path)
        return result
    if out is None:
        raise ValueError("--out is required for an optimization run")
    if resume:
        if not (out / "run.json").is_file():
            raise ValueError("No recorded optimization state to resume")
    else:
        _require_fresh_output(out)
    if on_stage is not None:
        on_stage("loading-student")
    model = MLXStudent(
        model_path,
        thinking=spec["model"].get("thinking", False),
        memory_mib=spec["model"].get("memory_mib"),
    )
    opts = spec["teacher"]
    teacher: Teacher
    if opts["kind"] == "file":
        teacher = FileTeacher(teacher_path)
        teacher_revision = file_digest(teacher_path)
    else:
        if on_stage is not None:
            on_stage("loading-teacher")
        adapter = MLXStudent(teacher_path, memory_mib=spec["model"].get("memory_mib"))
        teacher = LocalTeacher(
            adapter, opts.get("max_tokens", 640), opts.get("name", "local-mlx")
        )
        teacher_revision = adapter.fingerprint()
    teacher_key = digest_json([opts, teacher_revision, spec["model"].get("memory_mib")])
    return optimize(
        model,
        teacher,
        harness,
        splits[0],
        splits[1],
        splits[2],
        out,
        mode=mode,
        allowed=allowed,
        probes=probes,
        limits=limits,
        gate=gate,
        resume=resume,
        teacher_key=teacher_key,
        teacher_retries=spec.get("teacher_retries", 0),
        on_stage=on_stage,
    )


def benchmark(args, *, on_stage: Callable[[str], None] | None = None):
    _require_fresh_output(args.out)
    if on_stage is not None:
        on_stage("loading-benchmark")
    cases, tasks_sha256 = load_tasks_with_digest(args.tasks)
    if args.exclude:
        verify_splits(*(load_tasks(p) for p in args.exclude), cases)
    checkpoint = _open_checkpoints(args.checkpoints)
    manifest = checkpoint.inspect(args.reference)
    target = args.candidate or checkpoint.active()
    if (
        target != args.reference
        and checkpoint.inspect(target)["base"] != manifest["base"]
    ):
        raise ValueError("Benchmark checkpoints must share the same base model")
    student = MLXStudent(args.model, thinking=args.thinking)
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for label, version in (("reference", args.reference), ("candidate", target)):
        if on_stage is not None:
            on_stage(label)
        with checkpoint.use(student, version) as policy:
            results[label] = evaluate(student, policy, cases)
        dump_results(args.out / f"{label}.json", results[label])
    report = {
        "base": manifest["base"],
        "reference": args.reference,
        "candidate": target,
        "tasks_sha256": tasks_sha256,
        "arms": {k: summarize(v) for k, v in results.items()},
        "contrast": compare(results["reference"], results["candidate"]),
    }
    write_json(args.out / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(
        prog="thlab",
        description="Tensor Harness Lab  /  Compare student behavior and keep verified improvements.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Open the local session with thlab in a terminal.\n\nTry a local example without a model download\n  thlab demo --out ./trial --weak-edit --format text\n  thlab report ./trial --format markdown\n\nExplore teacher-guided research\n  thlab campaign --help",
    )
    try:
        installed_version = package_version("tensor-harness-lab")
    except PackageNotFoundError:
        installed_version = "(uninstalled source tree)"
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {installed_version}"
    )
    parser.add_argument(
        "--no-animation", action="store_true", help="disable animated terminal progress"
    )
    subs = parser.add_subparsers(dest="command", required=True)
    doctor = subs.add_parser(
        "doctor", help="check the installation, rollback and optional local inference"
    )
    model_checks = doctor.add_mutually_exclusive_group()
    model_checks.add_argument(
        "--model",
        type=Path,
        help="load a local MLX snapshot and generate up to eight tokens",
    )
    model_checks.add_argument(
        "--inspect-model",
        type=Path,
        help="inspect local snapshot metadata without loading MLX",
    )
    doctor.add_argument(
        "--checkpoints",
        type=Path,
        help="verify active overlay against --inspect-model by hashing the snapshot",
    )
    doctor.add_argument(
        "--thinking",
        action="store_true",
        help="compare --checkpoints with thinking enabled",
    )
    doctor.add_argument(
        "--json", action="store_true", help="print machine-readable diagnostics"
    )
    descriptions = {
        "demo": "try a synthetic optimization without downloading weights",
        "run": "evaluate a teacher proposal from a configuration file",
        "benchmark": "compare two checkpoints on the same cases",
        "answer": "ask the active student using local documents",
        "inspect": "show checkpoint details and lineage",
        "rollback": "restore a previously saved checkpoint",
        "export": "copy a verified checkpoint to a new directory",
    }
    commands = {
        name: subs.add_parser(name, help=text, description=text)
        for name, text in descriptions.items()
    }
    rsi_parser = subs.add_parser(
        "rsi", help="compare bounded frozen-weight context searches"
    )
    evidence_parser = subs.add_parser(
        "evidence", help="check labeled document studies offline"
    )
    pack_parser = subs.add_parser(
        "pack", help="create, validate and compare editable local ReAct tasks"
    )
    repair_parser = subs.add_parser(
        "repair", help="diagnose failures and test weight and harness repairs"
    )
    campaign_parser = subs.add_parser(
        "campaign", help="inspect, test and freeze a ReAct intervention"
    )
    # Load the research-specific subparsers only for their commands.
    selected_command = next(
        (arg for arg in sys.argv[1:] if not arg.startswith("-")), None
    )
    if selected_command == "rsi":
        from .rsi import cli as rsi_cli

        rsi_cli.configure(rsi_parser)
    if selected_command == "evidence":
        from . import evidence_cli

        evidence_cli.configure(evidence_parser)
    if selected_command == "pack":
        from . import pack_cli

        pack_cli.configure(pack_parser)
    if selected_command == "repair":
        from . import repair_cli

        repair_cli.configure(repair_parser)
    if selected_command == "campaign":
        from . import campaign

        campaign.configure(campaign_parser)
    report = subs.add_parser("report", help="summarize a completed run for sharing")
    report.add_argument("run_directory", type=Path)
    report.add_argument("--format", choices=("json", "markdown"), default="json")
    for name in ("run", "demo", "benchmark", "answer"):
        commands[name].add_argument(
            "--no-animation",
            action="store_true",
            default=argparse.SUPPRESS,
            help="disable animated terminal progress",
        )
    for name in ("demo", "run"):
        commands[name].add_argument(
            "--format",
            choices=("json", "text"),
            default="json",
            help="choose compact terminal text or JSON (default)",
        )
    config = commands["run"]
    config.add_argument("config", type=Path)
    config.add_argument("--out", type=Path)
    config.add_argument("--dry-run", action="store_true")
    config.add_argument("--resume", action="store_true")
    config.add_argument(
        "--timeout", type=float, help="wall-clock seconds for the run subprocess"
    )
    demo = commands["demo"]
    demo.add_argument("--out", type=Path, required=True)
    demo.add_argument("--mode", choices=MODES, default="joint")
    demo.add_argument(
        "--weak-edit",
        action="store_true",
        help="demonstrate rejection of an ineffective edit",
    )
    for name in ("benchmark", "answer", "rollback", "inspect", "export"):
        commands[name].add_argument("--checkpoints", type=Path, required=True)
    for name in ("benchmark", "answer"):
        commands[name].add_argument("--model", type=Path, required=True)
        commands[name].add_argument("--thinking", action="store_true")
    bench = commands["benchmark"]
    bench.add_argument("--reference", required=True)
    bench.add_argument("--candidate")
    bench.add_argument("--tasks", type=Path, required=True)
    bench.add_argument("--exclude", type=Path, nargs="+")
    bench.add_argument("--out", type=Path, required=True)
    commands["answer"].add_argument("question")
    checks = commands["answer"].add_mutually_exclusive_group()
    checks.add_argument(
        "--evidence",
        type=Path,
        metavar="LABEL.json",
        help="check the answer and retained excerpts against a local evidence label",
    )
    checks.add_argument(
        "--check-citations",
        action="store_true",
        help="require JSON and nonempty citations to visible IDs, exit 1 on rejection",
    )
    commands["answer"].add_argument(
        "--render-citations",
        action="store_true",
        help="grade a separate rendering of explicit source IDs with --evidence or --check-citations",
    )
    commands["answer"].add_argument(
        "--diagnostics-only",
        action="store_true",
        help="omit reply, IDs and decisions and explain the citation check using final-call usage",
    )
    commands["answer"].add_argument("--documents", type=Path, required=True)
    for name in ("rollback", "inspect", "export"):
        commands[name].add_argument("--version")
    commands["export"].add_argument("--out", type=Path, required=True)
    if sys.argv[1:] in ([], ["--no-animation"]):
        if sys.stdin.isatty() and interactive(sys.stdout):
            from .workbench import session

            session(installed_version, disabled=len(sys.argv) > 1)
        else:
            parser.print_help()
        return
    args = parser.parse_args()
    if args.command == "answer" and not (
        args.check_citations or args.evidence is not None
    ):
        if args.render_citations:
            parser.error("--render-citations requires --evidence or --check-citations")
        if args.diagnostics_only:
            parser.error("--diagnostics-only requires --evidence or --check-citations")
    if args.command == "doctor":
        from .doctor import check, render

        try:
            result = check(
                installed_version,
                args.model,
                inspect_model=args.inspect_model,
                checkpoints=args.checkpoints,
                thinking=args.thinking,
            )
        except KeyboardInterrupt:
            parser.exit(130, "thlab: local check interrupted.\n")
        print(json.dumps(result) if args.json else render(result))
        if not result["ok"]:
            raise SystemExit(2)
        return
    if args.command == "rsi":
        rsi_cli.execute(parser, args, sys.argv[sys.argv.index("rsi") + 1 :])
        return
    if args.command == "evidence":
        evidence_cli.execute(parser, args)
        return
    if args.command == "pack":
        pack_cli.execute(parser, args, sys.argv[sys.argv.index("pack") + 1 :])
        return
    if args.command == "repair":
        repair_cli.execute(parser, args, sys.argv[sys.argv.index("repair") + 1 :])
        return
    if args.command == "campaign":
        campaign.execute(parser, args, sys.argv[sys.argv.index("campaign") + 1 :])
        return
    progress = TerminalProgress(disabled=args.no_animation)
    try:
        if args.command == "report":
            from .reporting import render_markdown, summarize_run

            result = summarize_run(args.run_directory)
            if args.format == "markdown":
                print(render_markdown(result).rstrip("\n"))
                return
        elif args.command == "demo":
            from .demo import run_demo

            with progress.activity(f"{args.mode} demo") as stage:
                full = run_demo(args.out, args.mode, args.weak_edit, on_stage=stage)
            if args.format == "text":
                from .reporting import render_decisions

                print(
                    render_decisions(full, args.out, terminal=interactive(sys.stdout))
                )
                return
            progress.decisions(full)
            result = {k: full[k] for k in ("original", "active", "decisions")}
        elif args.command == "run":
            if args.timeout is not None:
                if not math.isfinite(args.timeout) or not 0 < args.timeout <= 86400:
                    raise ValueError("--timeout must be between 0 and 86400 seconds")
                command = [
                    sys.executable,
                    "-m",
                    "tensor_harness_lab.cli",
                    "run",
                    str(args.config),
                ]
                if args.out is not None:
                    command += ["--out", str(args.out)]
                if args.format == "text":
                    command.extend(["--format", "text"])
                if args.resume:
                    command.append("--resume")
                if args.dry_run:
                    command.append("--dry-run")
                if args.no_animation:
                    command.append("--no-animation")
                try:
                    status = subprocess.run(
                        command, timeout=args.timeout, check=False
                    ).returncode
                    raise SystemExit(status if status >= 0 else 128 - status)
                except subprocess.TimeoutExpired:
                    progress.clear()
                    parser.exit(
                        124, "thlab: run timed out. Completed stages can be resumed.\n"
                    )
            if args.dry_run:
                result = run(args.config, args.out, dry_run=True, resume=args.resume)
            else:
                with progress.activity("Optimization") as stage:
                    full = run(
                        args.config, args.out, resume=args.resume, on_stage=stage
                    )
                if args.format == "text":
                    from .reporting import render_decisions

                    print(
                        render_decisions(
                            full, args.out, terminal=interactive(sys.stdout)
                        )
                    )
                    return
                progress.decisions(full)
                result = {k: full[k] for k in ("original", "active", "decisions")}
        elif args.command == "benchmark":
            with progress.activity("Paired benchmark") as stage:
                result = benchmark(args, on_stage=stage)
            progress.complete("Benchmark complete")
        else:
            repo = _open_checkpoints(args.checkpoints)
            if args.command == "rollback":
                result = {"active": repo.rollback(args.version)}
            elif args.command == "export":
                result = {"version": repo.export(args.out, args.version)}
            elif args.command == "inspect":
                version = args.version or repo.active()
                result = {"version": version, **repo.inspect(version)}
            else:
                documents = read_json(args.documents, 8 * 1024 * 1024)
                validate_context_input(args.question, documents)
                label = None
                if args.evidence is not None:
                    spec = read_json(args.evidence, 8 * 1024 * 1024)
                    if not isinstance(spec, dict) or spec.keys() != {
                        "answer",
                        "support",
                    }:
                        raise ValueError("Expected evidence fields answer and support")
                    label = EvidenceLabel(**spec)
                    label.validate(documents)
                with progress.activity("Student inference") as stage:
                    if stage is not None:
                        stage("loading-student")
                    student = MLXStudent(args.model, thinking=args.thinking)
                    with repo.use(student) as harness:
                        if stage is not None:
                            stage("answering")
                        raw, context, decisions, telemetry = answer_with_context(
                            student,
                            harness,
                            args.question,
                            documents,
                            include_final_tokens=args.diagnostics_only,
                        )
                if args.diagnostics_only:
                    result = {"telemetry": telemetry}
                else:
                    result = {
                        "raw": redact(raw),
                        "visible": tuple(context),
                        "decisions": decisions,
                        "telemetry": telemetry,
                    }
                if args.check_citations or label is not None:
                    from .harness import check_citations

                    def grade(reply: str) -> str:
                        if label is not None:
                            return label.check(reply, context)
                        return check_citations(reply, tuple(context))

                    reply = raw
                    if args.render_citations:
                        from .citation_format import render_citations

                        reply = render_citations(raw, context)
                        result["raw_reason"] = grade(raw)
                        if args.diagnostics_only:
                            result["citation_rendered"] = reply != raw
                        else:
                            result["rendered"] = redact(reply)
                    reason = grade(reply)
                    if args.diagnostics_only:
                        from .citation_format import diagnose_citations

                        final = telemetry.pop("final_output_tokens")
                        cap = harness.generation_cap
                        result.update(
                            diagnosis=diagnose_citations(
                                reply, reason, at_cap=final == cap
                            ),
                            final_output_tokens=final,
                            generation_cap=cap,
                            output_at_cap=final == cap,
                        )
                    if label is not None:
                        passed = reason == "matched_evidence"
                        result.update(evidence_matched=passed, reason=reason)
                    else:
                        passed = reason == "visible_ids"
                        result.update(citation_ids_valid=passed, reason=reason)
                    if not passed:
                        progress.complete("Answer rejected")
                        print(json.dumps(result, indent=2))
                        raise SystemExit(1)
                progress.complete("Answer ready")
    except KeyboardInterrupt:
        parser.exit(130, "thlab: interrupted. Completed stages can be resumed.\n")
    except ImportError as exc:
        parser.exit(
            2,
            f"thlab: {redact(str(exc))}. Run thlab doctor to check the local runtime.\n",
        )
    except (
        ValueError,
        TypeError,
        OSError,
        KeyError,
        RuntimeError,
        OverflowError,
    ) as exc:
        parser.exit(2, f"thlab: {redact(str(exc))}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
