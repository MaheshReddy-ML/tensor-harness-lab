"""Exercise optional answer checks and metadata-only local diagnostics."""

import hashlib
import json
import sys

import pytest

from tensor_harness_lab import Checkpoints, Generation, Harness, cli, doctor
from tensor_harness_lab.demo import ToyStudent


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("not JSON", "malformed_response"),
        ('{"answer":"x","answer":"y","citations":["item"]}', "malformed_response"),
        ('{"answer":"","citations":["item"]}', "missing_answer"),
        ('{"answer":true,"citations":["item"]}', "missing_answer"),
        ('{"answer":"blue","citations":[]}', "missing_citations"),
        ('{"answer":"blue","citations":[{}]}', "invalid_citation"),
        ('{"answer":"blue","citations":["item","source-id"]}', "unknown_citation"),
        ('{"answer":0,"citations":["item"]}', "visible_ids"),
    ],
)
def test_answer_check_opt_in(raw, expected, tmp_path, monkeypatch, capsys):
    student = ToyStudent()
    calls = []

    def generate(tokens, cap):
        calls.append(1)
        return Generation(raw, 1, 0)

    monkeypatch.setattr(student, "generate", generate)
    monkeypatch.setattr(cli, "MLXStudent", lambda *a, **kw: student)
    store = Checkpoints(tmp_path / "store")
    store.activate(store.save(student, Harness(), {}))
    docs = tmp_path / "docs.json"
    docs.write_text('{"item":"The recorded color is blue."}')
    argv = [
        "thlab",
        "answer",
        "Color?",
        "--model",
        str(tmp_path),
        "--documents",
        str(docs),
        "--checkpoints",
        str(store.root),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    original = json.loads(capsys.readouterr().out)
    assert original["raw"] == raw and "citation_ids_valid" not in original
    argv.append("--check-citations")
    if expected == "visible_ids":
        cli.main()
    else:
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 1
    checked = json.loads(capsys.readouterr().out)
    assert checked == {
        **original,
        "citation_ids_valid": expected == "visible_ids",
        "reason": expected,
    }
    assert len(calls) == 2


def snapshot(root, **extra):
    model = root / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3", **extra}))
    (model / "model.safetensors").write_bytes(b"fixture")
    (model / "tokenizer.json").write_text("{}")
    return model


def test_metadata_only(tmp_path, monkeypatch, capsys):
    model = snapshot(tmp_path, quantization={"bits": 4})
    for attr in ("demo.run_demo", "doctor.MLXStudent"):
        monkeypatch.setattr(
            f"tensor_harness_lab.{attr}",
            lambda *a, **kw: pytest.fail("unexpected expensive check"),
        )
    monkeypatch.setattr(
        sys, "argv", ["thlab", "doctor", "--inspect-model", str(model), "--json"]
    )
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["model"]["precision"] == "packed 4-bit"
    assert result["model"]["inference"] == "skipped"
    assert "inference  passed" not in doctor.render(result)
    assert result["free_bytes"] >= 0 and "python_tested" in result


def test_active_overlay_metadata(tmp_path):
    model = snapshot(tmp_path, torch_dtype="bfloat16")
    # Independently compute the existing disabled-thinking Qwen3 base identity.
    digest = hashlib.sha256(b"mlx-lm:thinking=False\nqwen3-nonthinking-v2\n")
    for p in sorted(model.iterdir()):
        digest.update(
            f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode()
        )
    student = ToyStudent()
    student.fingerprint = digest.hexdigest
    store = Checkpoints(tmp_path / "store")
    store.activate(store.save(student, Harness(), {}))

    def check(**kw):
        return doctor.check("test", inspect_model=model, checkpoints=store.root, **kw)

    result = check()
    assert result["ok"] and result["model"]["checkpoint"] == "matched"
    assert result["model"]["precision"] == "dense bfloat16"
    assert "fingerprint" in check(thinking=True)["error"]
    (model / "tokenizer.json").write_text("changed")
    assert "fingerprint" in check()["error"]


def test_invalid_precision_and_pairing(tmp_path):
    model = snapshot(tmp_path, dtype="float128")
    result = doctor.check("test", inspect_model=model)
    assert not result["ok"] and "precision" in result["error"]
    assert not doctor.check("test", checkpoints=tmp_path)["ok"]
    assert not doctor.check("test", model, inspect_model=model)["ok"]


@pytest.mark.parametrize(
    "fields", [{"quantization": {}}, {"quantization": {"bits": True}}, {"dtype": ""}]
)
def test_bad_precision_declaration(fields, tmp_path):
    result = doctor.check("test", inspect_model=snapshot(tmp_path, **fields))
    assert not result["ok"] and "precision" in result["error"]


def test_check_budget_before_loading(tmp_path):
    from tensor_harness_lab.backend import snapshot_fingerprint

    model = snapshot(tmp_path, max_position_embeddings=512)
    student = ToyStudent()
    student.fingerprint = lambda: snapshot_fingerprint(model, "qwen3")
    store = Checkpoints(tmp_path / "store")
    store.activate(store.save(student, Harness(budget=1024), {}))
    result = doctor.check("test", inspect_model=model, checkpoints=store.root)
    assert not result["ok"] and "budget" in result["error"]
