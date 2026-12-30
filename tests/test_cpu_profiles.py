"""Check both CPU shape profiles and larger snapshot pins before torch imports."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tensor_harness_lab import torch_cpu as cpu


def make_large(root):
    shape = cpu._CONFIG | {
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 28,
        "num_attention_heads": 12,
    }
    (root / "config.json").write_text(json.dumps(shape))
    for name in (
        "generation_config.json",
        "merges.txt",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    ):
        (root / name).write_text("dummy")
    return shape


def test_no_implicit_large_snapshot_or_profile_mix(tmp_path):
    shape = make_large(tmp_path)
    with pytest.raises(ValueError, match="0.5B"):
        cpu.TorchCPUStudent(tmp_path)
    with pytest.raises(ValueError, match="profile"):
        cpu.TorchCPUStudent(tmp_path, profile="auto")
    for key in (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
    ):
        (tmp_path / "config.json").write_text(
            json.dumps(shape | {key: cpu._CONFIG[key]})
        )
        with pytest.raises(ValueError, match="1.5B"):
            cpu.TorchCPUStudent(tmp_path, profile="1.5B")


def test_complete_pin_before_optional_imports(tmp_path, monkeypatch):
    make_large(tmp_path)
    with pytest.raises(ValueError, match="pinned"):
        cpu.TorchCPUStudent(tmp_path, profile="1.5B")
    manifest = Path(cpu.__file__).with_name("qwen2.5-1.5b.sha256")
    wanted = {
        name: sha
        for sha, name in (line.split() for line in manifest.read_text().splitlines())
    }
    assert len(wanted) == 7 and all(len(h) == 64 for h in wanted.values())
    assert (
        wanted["model.safetensors"]
        == "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
    )
    monkeypatch.setattr(cpu, "file_digest", lambda path: wanted[path.name])
    cpu._validate(tmp_path, "1.5B")
    for name in wanted:
        monkeypatch.setattr(
            cpu,
            "file_digest",
            lambda path, n=name: "changed" if path.name == n else wanted[path.name],
        )
        with pytest.raises(ValueError, match="pinned"):
            cpu._validate(tmp_path, "1.5B")
    monkeypatch.setattr(cpu, "file_digest", lambda path: wanted[path.name])
    for extra in (
        "extra.safetensors",
        "adapter_config.json",
        "chat_template.jinja",
        "pytorch_model.bin",
        "tokenizer.model",
    ):
        path = tmp_path / extra
        path.write_bytes(b"unexpected")
        with pytest.raises(ValueError):
            cpu._validate(tmp_path, "1.5B")
        path.unlink()
    (tmp_path / "vocab.json").unlink()
    with pytest.raises(ValueError, match="pinned"):
        cpu._validate(tmp_path, "1.5B")


@pytest.mark.parametrize("layers", [24, 28])
def test_down_projection_is_limited_to_loaded_geometry(layers):
    student = cpu.TorchCPUStudent.__new__(cpu.TorchCPUStudent)
    student.model = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=layers),
        get_parameter=lambda name: name,
    )
    allowed = f"model.layers.{layers - 1}.mlp.down_proj.weight"
    assert student._parameter(allowed) == allowed
    for number in (-1, layers, "07", "1.0", "2x", 100000):
        with pytest.raises(ValueError, match="projection"):
            student._parameter(f"model.layers.{number}.mlp.down_proj.weight")
    with pytest.raises(ValueError, match="projection"):
        student._parameter("model.layers.7.mlp.up_proj.weight")
