"""Exercise early CLI failure paths and the local adapter without MLX hardware."""

import json
import signal
import subprocess
import sys
from argparse import Namespace
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from tensor_harness_lab import cli
from tensor_harness_lab.backend import MLXStudent
from tensor_harness_lab.checkpoint import Checkpoints
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.harness import Harness


def unexpected_model(*args, **kwargs):
    pytest.fail("Invalid CLI input allocated a model")


def run_config(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "proposal.json").write_text("{}")
    names = ("dev", "validation", "regression")
    for name in names:
        (tmp_path / f"{name}.json").write_text(
            json.dumps(
                [{"id": name, "question": name, "documents": {}, "answer": "yes"}]
            )
        )
    config = tmp_path / "run.json"
    config.write_text(
        json.dumps(
            {
                "model": {"path": "model"},
                "teacher": {"kind": "file", "path": "proposal.json"},
                "splits": {name: f"{name}.json" for name in names},
            }
        )
    )
    return config


@pytest.mark.parametrize("resume", [False, True])
def test_run_checks_destination_before_loading_model(tmp_path, monkeypatch, resume):
    config = run_config(tmp_path)
    output = tmp_path / "existing"
    output.mkdir()
    monkeypatch.setattr(cli, "MLXStudent", unexpected_model)

    if resume:
        with pytest.raises(ValueError, match="state to resume"):
            cli.run(config, output, resume=True)
    else:
        with pytest.raises(FileExistsError, match="already exists"):
            cli.run(config, output)


def test_benchmark_checks_destination_before_loading_model(tmp_path, monkeypatch):
    store = Checkpoints(tmp_path / "checkpoints")
    original = store.save(ToyStudent(), Harness(), {})
    dataset = tmp_path / "tasks.json"
    dataset.write_text(
        '[{"id":"test","question":"Test?","documents":{},"answer":"yes"}]'
    )
    output = tmp_path / "existing"
    output.mkdir()
    monkeypatch.setattr(cli, "MLXStudent", unexpected_model)

    with pytest.raises(FileExistsError, match="already exists"):
        cli.benchmark(
            Namespace(
                checkpoints=store.root,
                model=tmp_path / "model",
                thinking=False,
                reference=original,
                candidate=original,
                tasks=dataset,
                exclude=None,
                out=output,
            )
        )


def test_answer_validates_documents_before_loading_model(tmp_path, monkeypatch, capsys):
    store = Checkpoints(tmp_path / "checkpoints")
    original = store.save(ToyStudent(), Harness(), {})
    store.activate(original)
    documents = tmp_path / "documents.json"
    documents.write_text('{"document":[1]}')
    monkeypatch.setattr(cli, "MLXStudent", unexpected_model)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "thlab",
            "answer",
            "Which?",
            "--checkpoints",
            str(store.root),
            "--documents",
            str(documents),
            "--model",
            str(tmp_path / "model"),
        ],
    )

    with pytest.raises(SystemExit) as raised:
        cli.main()
    assert raised.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "Invalid document" in captured.err


def test_inspecting_missing_store_does_not_create_it(tmp_path, monkeypatch):
    missing = tmp_path / "misspelled"
    monkeypatch.setattr(
        sys, "argv", ["thlab", "inspect", "--checkpoints", str(missing)]
    )
    with pytest.raises(SystemExit) as raised:
        cli.main()
    assert raised.value.code == 2
    assert not missing.exists()


def test_timeout_wrapper_propagates_signal_as_shell_status(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["thlab", "run", "run.json", "--timeout", "1"])
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess([], -signal.SIGTERM),
    )

    with pytest.raises(SystemExit) as raised:
        cli.main()
    assert raised.value.code == 128 + signal.SIGTERM


def test_load_rejects_missing_shards_before_importing_mlx(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"qwen2"}')
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(ValueError, match="safetensors"):
        MLXStudent(tmp_path)


def test_unknown_tensor_is_reported_as_a_configuration_error():
    student = MLXStudent.__new__(MLXStudent)
    student.model = SimpleNamespace(layer=SimpleNamespace())
    with pytest.raises(ValueError, match="missing"):
        student.snapshot_tensor("missing")


@pytest.mark.parametrize("failed", [False, True])
def test_activation_obeys_memory_limit_and_restores_resources(monkeypatch, failed):
    mlx = ModuleType("mlx")
    monkeypatch.setattr(mlx, "nn", SimpleNamespace(Module=object), raising=False)
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    expected = 512 * 2**20
    previous = 900 * 2**20
    current = previous

    def set_memory_limit(limit):
        nonlocal current
        old, current = current, limit
        return old

    class Model:
        def __init__(self):
            self.layer = lambda value: 2 * value

        def named_modules(self):
            return [("layer", self.layer)]

        def __call__(self, _):
            assert current == expected
            self.layer(np.array([[[1.0]]]))
            if failed:
                raise RuntimeError("model failed")

    student = MLXStudent.__new__(MLXStudent)
    student.memory_mib = 512
    student.model = Model()
    student.mx = SimpleNamespace(
        set_memory_limit=set_memory_limit,
        eval=lambda *a: None,
        array=np.asarray,
        float32=np.float32,
    )
    original = student.model.layer

    if failed:
        with pytest.raises(RuntimeError, match="model failed"):
            student.activation("layer", [0])
    else:
        before, after = student.activation("layer", [0])
        np.testing.assert_array_equal(before, [1.0])
        np.testing.assert_array_equal(after, [2.0])
    assert current == previous
    assert student.model.layer is original
