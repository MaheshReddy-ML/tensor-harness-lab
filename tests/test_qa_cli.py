"""Regressions for metadata checks, benchmark lineage, and terminal output."""

import json
import sys
from argparse import Namespace
from hashlib import sha256
from io import StringIO
from os import terminal_size

import pytest

from tensor_harness_lab import cli, terminal
from tensor_harness_lab.backend import inspect_mlx_snapshot
from tensor_harness_lab.checkpoint import Checkpoints
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.harness import Harness


def snapshot(directory):
    directory.mkdir()
    (directory / "config.json").write_text('{"model_type":"qwen2"}')
    (directory / "model.safetensors").write_bytes(b"fixture")
    (directory / "tokenizer.json").write_text("{}")


@pytest.mark.parametrize("component", ["dangling_shard", "empty_tokenizer"])
def test_preflight_rejects_unusable_snapshot_components(tmp_path, component):
    model = tmp_path / "model"
    snapshot(model)
    if component == "dangling_shard":
        (model / "model-00002-of-00002.safetensors").symlink_to(model / "missing")
        message = "safetensors"
    else:
        (model / "tokenizer.json").write_text("")
        message = "tokenizer"
    with pytest.raises(ValueError, match=message):
        inspect_mlx_snapshot(model)


@pytest.mark.parametrize(
    ("harness", "message"),
    [
        ({"budget": 8192}, "numeric inference budgets"),
        ({"retention": "unknown"}, "retention"),
    ],
)
def test_preflight_rejects_harness_proposals_run_cannot_apply(
    tmp_path, harness, message
):
    snapshot(tmp_path / "model")
    for split in ("dev", "validation", "regression"):
        (tmp_path / f"{split}.json").write_text(
            json.dumps(
                [
                    {
                        "id": split,
                        "question": f"Question for {split}?",
                        "documents": {},
                        "answer": "yes",
                    }
                ]
            )
        )
    (tmp_path / "proposal.json").write_text(json.dumps({"harness": harness}))
    spec = {
        "model": {"path": "model"},
        "teacher": {"kind": "file", "path": "proposal.json"},
        "splits": {
            name: f"{name}.json" for name in ("dev", "validation", "regression")
        },
    }
    config = tmp_path / "config.json"
    config.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match=message):
        cli.run(config, None, dry_run=True)


def test_benchmark_report_hashes_the_actual_input_evaluated(tmp_path, monkeypatch):
    student = ToyStudent()
    checkpoints = Checkpoints(tmp_path / "checkpoints")
    version = checkpoints.save(student, Harness(), {})
    dataset = tmp_path / "tasks.json"
    initial_input = b'[{"id":"a","question":"A question?","documents":{},"answer":"A"}]'
    dataset.write_bytes(initial_input)
    args = Namespace(
        checkpoints=checkpoints.root,
        model=tmp_path / "model",
        thinking=False,
        tasks=dataset,
        exclude=None,
        reference=version,
        candidate=version,
        out=tmp_path / "output",
    )
    original_evaluate = cli.evaluate

    def evaluate_after_file_change(student, policy, cases):
        dataset.write_text("[]")
        return original_evaluate(student, policy, cases)

    monkeypatch.setattr(cli, "MLXStudent", lambda *args, **kwargs: student)
    monkeypatch.setattr(cli, "evaluate", evaluate_after_file_change)
    report = cli.benchmark(args)
    assert report["tasks_sha256"] == sha256(initial_input).hexdigest()


def test_benchmark_rejects_mismatched_base_before_loading_model(tmp_path, monkeypatch):
    class OtherStudent(ToyStudent):
        def fingerprint(self):
            return "a" * 64

    checkpoints = Checkpoints(tmp_path / "checkpoints")
    reference = checkpoints.save(ToyStudent(), Harness(), {})
    candidate = checkpoints.save(OtherStudent(), Harness(), {})
    dataset = tmp_path / "tasks.json"
    dataset.write_text(
        '[{"id":"a","question":"A question?","documents":{},"answer":"A"}]'
    )
    args = Namespace(
        checkpoints=checkpoints.root,
        model=tmp_path / "model",
        thinking=False,
        tasks=dataset,
        exclude=None,
        reference=reference,
        candidate=candidate,
        out=tmp_path / "output",
    )

    def unexpected_load(*args, **kwargs):
        pytest.fail("Mismatched checkpoints triggered MLX loading")

    monkeypatch.setattr(cli, "MLXStudent", unexpected_load)
    with pytest.raises(ValueError, match="same base model"):
        cli.benchmark(args)
    assert not args.out.exists()


def test_narrow_terminal_progress_does_not_wrap(monkeypatch):
    class Terminal(StringIO):
        def isatty(self):
            return True

        def fileno(self):
            return 0

    stream = Terminal()
    monkeypatch.setattr(sys, "stderr", stream)
    monkeypatch.setattr(
        terminal.os, "get_terminal_size", lambda fd: terminal_size((5, 24))
    )
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "1")
    with terminal.TerminalProgress().activity("Demo") as progress:
        assert progress is not None
        progress("teacher")
    status_lines = stream.getvalue().split("\r\x1b[2K")[1:-1]
    assert status_lines and all(0 < len(line) < 5 for line in status_lines)
