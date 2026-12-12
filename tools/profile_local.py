"""Profile an installed release from a clean POSIX venv.

Run its Python with -I, this script, the wheel and sdist. Only the wheel
needs to be installed. Timings include subprocess startup, not installation.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter


def distribution(values):
    return {
        "first": values[0],
        "min": min(values),
        "median": median(values),
        "max": max(values),
    }


def preflight_fixture(root):
    """One record per split and metadata placeholders. Never load weights."""
    model = root / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen2"}')
    (model / "tokenizer.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"metadata only")
    (root / "proposal.json").write_text("{}")
    splits = {}
    for name in ("dev", "validation", "regression"):
        splits[name] = name + ".json"
        row = {
            "id": name,
            "question": f"Question {name}?",
            "documents": {},
            "answer": "yes",
        }
        (root / splits[name]).write_text(json.dumps([row]))
    config = {
        "model": {"path": "model"},
        "teacher": {"kind": "file", "path": "proposal.json"},
        "splits": splits,
    }
    path = root / "config.json"
    path.write_text(json.dumps(config))
    return path


def recover(root):
    from tensor_harness_lab import Harness, optimize
    from tensor_harness_lab.demo import DemoTeacher, ToyStudent, cases

    def interrupt(stage):
        if stage == "committing":
            raise KeyboardInterrupt

    args = (
        ToyStudent(),
        DemoTeacher("harness-only"),
        Harness(budget=560),
        *(
            cases(split, n, "lookup")
            for split, n in (("dev", 3), ("validation", 32), ("regression", 4))
        ),
        root / "resume",
    )
    settings = {"teacher_key": "fixture", "mode": "harness-only"}
    try:
        optimize(*args, on_stage=interrupt, **settings)
    except KeyboardInterrupt:
        pass
    else:
        raise RuntimeError("Interruption was not exercised")
    start = perf_counter()
    result = optimize(*args, resume=True, **settings)
    elapsed = perf_counter() - start
    if result != optimize(*args, resume=True, **settings):
        raise RuntimeError("Completed resume diverged")
    return elapsed * 1000, result["active"]


def profile(root, count):
    times, parity = {}, {}
    exe = Path(sys.executable)
    cli = exe.with_name("thlab")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    config = preflight_fixture(root)

    def timed(name, *cmd, status=0):
        start = perf_counter()
        p = subprocess.run(
            cmd,
            check=False,
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        times.setdefault(name, []).append((perf_counter() - start) * 1000)
        if p.returncode != status:
            raise RuntimeError(f"{name} exited {p.returncode}: {p.stderr}")
        return p.stdout

    rss = {"import": [], "context": []}
    imported = {}
    for i in range(count):
        for name, snippet in (
            ("import", "import tensor_harness_lab"),
            ("context", "from tensor_harness_lab import Harness, answer; Harness()"),
        ):
            output = timed(
                name,
                exe,
                "-I",
                "-c",
                snippet
                + """
import sys, resource
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
print(*sorted(m for m in sys.modules if m.startswith('tensor_harness_lab') or m in ('numpy','mlx','mlx_lm')))
""",
            )
            mem, modules = output.splitlines()
            rss[name].append(int(mem) / (2**20 if sys.platform == "darwin" else 1024))
            imported[name] = modules.split()
        timed("help", cli, "--help")
        if not json.loads(timed("preflight", cli, "run", config, "--dry-run"))["valid"]:
            raise RuntimeError("Preflight failed")
        out = f"trial {i}"
        timed("demo", cli, "demo", "--weak-edit", "--out", out)
        report = json.loads(timed("report", cli, "report", out))
        if i == 0:
            parity["joint"] = report
        elif report != parity["joint"]:
            raise RuntimeError("Nondeterministic demo report")

    for mode in ("harness-only", "wsp-only"):
        timed(mode, cli, "demo", "--mode", mode, "--out", mode)
        parity[mode] = json.loads(timed(mode + "_report", cli, "report", mode))
    timed("timeout", cli, "run", config, "--dry-run", "--timeout", "0.001", status=124)
    elapsed, parity["resumed_checkpoint"] = recover(root)
    times["resume"] = [elapsed]
    return {
        "ms": {k: distribution(v) for k, v in times.items()},
        "peak_rss_mib": {k: distribution(v) for k, v in rss.items()},
        "imported": imported,
        "parity": {
            k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
            for k, v in parity.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("sdist", type=Path)
    parser.add_argument(
        "--repeat", type=int, default=5, help="fresh processes per main measurement"
    )
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix or args.repeat < 1 or not sys.flags.isolated:
        parser.error("Use an isolated venv python -I and positive repeat count")
    sizes = {
        f"{d.name}=={d.version}": sum(f.size or 0 for f in d.files or ())
        for d in distributions()
    }
    with TemporaryDirectory() as directory:
        result = profile(Path(directory), args.repeat)
    result.update(
        system=platform.platform(),
        python=platform.python_version(),
        installed_record_bytes=sizes,
        wheel_bytes=args.wheel.stat().st_size,
        sdist_bytes=args.sdist.stat().st_size,
        repeat=args.repeat,
    )
    print(json.dumps(result, indent=2))
    if (
        args.compare
        and result["parity"] != json.loads(args.compare.read_text())["parity"]
    ):
        raise SystemExit("Deterministic capability parity failed")


if __name__ == "__main__":
    main()
