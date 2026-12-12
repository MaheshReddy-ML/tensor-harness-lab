"""Admission checks run without installing optional ML libraries."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tensor_harness_lab.torch_cpu import TorchCPUStudent


@pytest.mark.parametrize(
    "change",
    [
        {"model_type": "qwen3"},
        {"quantization_config": {}},
        {"num_hidden_layers": 32},
        {"hidden_size": True},
        {"max_position_embeddings": -1},
        {"auto_map": {}},
        {"vocab_size": 9999999999},
        {"num_attention_heads": 0},
    ],
)
def test_reject_incompatible_snapshot_before_loading(tmp_path, change):
    cfg = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "tie_word_embeddings": True,
        "max_position_embeddings": 32768,
        "hidden_size": 896,
        "intermediate_size": 4864,
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
    }
    (tmp_path / "config.json").write_text(json.dumps({**cfg, **change}))
    with pytest.raises(ValueError, match="Qwen2"):
        TorchCPUStudent(tmp_path)


@pytest.mark.parametrize("timeout", [False, 0, -1, float("inf"), float("nan")])
def test_cpu_timeout_preflight(tmp_path, timeout):
    with pytest.raises(ValueError, match="timeout"):
        TorchCPUStudent(tmp_path, timeout=timeout)


def test_cpu_import_is_lightweight():
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run(
        [
            sys.executable,
            "-IS",
            "-c",
            f"import sys; sys.path.insert(0,{str(src)!r}); from tensor_harness_lab.torch_cpu import TorchCPUStudent; assert not {{'torch','transformers','numpy','mlx'}} & sys.modules.keys()",
        ],
        check=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    "missing", ["tokenizer.json", "model.safetensors", "tokenizer_config.json"]
)
def test_incomplete_snapshot(tmp_path, missing):
    from tensor_harness_lab.torch_cpu import _CONFIG

    (tmp_path / "config.json").write_text(json.dumps(_CONFIG))
    for name in ["tokenizer.json", "model.safetensors", "tokenizer_config.json"]:
        if name != missing:
            (tmp_path / name).write_bytes(b"{}")
    with pytest.raises(ValueError, match="single local"):
        TorchCPUStudent(tmp_path)


@pytest.mark.parametrize(
    "extra",
    [
        "adapter_config.json",
        "model.safetensors.index.json",
        "second.safetensors",
        "pytorch_model.bin",
    ],
)
def test_ambiguous_snapshot(tmp_path, extra):
    from tensor_harness_lab.torch_cpu import _CONFIG

    (tmp_path / "config.json").write_text(json.dumps(_CONFIG))
    for name in ["tokenizer.json", "model.safetensors", "tokenizer_config.json", extra]:
        (tmp_path / name).write_bytes(b"{}")
    with pytest.raises(ValueError, match="single local"):
        TorchCPUStudent(tmp_path)


def test_cpu_fingerprint_binds_engine_tokenizer_and_weights(tmp_path):
    student = TorchCPUStudent.__new__(TorchCPUStudent)
    student.directory = tmp_path
    student._runtime = "test"
    student._fingerprint = None
    keys = {student.fingerprint()}
    for name in ("tokenizer.json", "chat_template.jinja", "model.safetensors"):
        (tmp_path / name).write_bytes(b"changed")
        keys.add(student.fingerprint(refresh=True))
    student._runtime = "different precision"
    keys.add(student.fingerprint(refresh=True))
    assert len(keys) == 5


@pytest.mark.parametrize("eos", [151643, 151645])
def test_greedy_cache_is_local_and_end_token_counted(monkeypatch, eos):
    from contextlib import nullcontext
    from threading import Event
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    student = TorchCPUStudent.__new__(TorchCPUStudent)
    student._threads = 4
    student._stop = {151643, 151645}
    student.timeout = 60
    student.cancel = Event()
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            get_num_threads=lambda: 4,
            tensor=lambda x, **kw: x,
            long=int,
            inference_mode=nullcontext,
        ),
    )
    student.tokenizer = SimpleNamespace(decode=lambda ids, **kw: repr(ids))
    calls = []

    def forward(*, input_ids, use_cache, cache, logits_to_keep):
        calls.append(cache)
        logits = MagicMock()
        logits.__getitem__.return_value.argmax.return_value.item.return_value = (
            17 if cache is None else eos
        )
        return SimpleNamespace(cache="first", logits=logits)

    student.model = forward
    first = student.generate([1, 2], 4)
    assert (first.text, first.output_tokens, first.processed_tokens) == ("[17]", 2, 3)
    assert student.generate([1, 2], 1).text == "[17]"
    assert calls == [None, "first", None]
    student.cancel.set()
    with pytest.raises(InterruptedError):
        student.generate([1], 1)
    assert len(calls) == 3
