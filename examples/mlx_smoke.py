"""Verify text generation, optional native edits, and teacher-free reload on a local snapshot."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from tensor_harness_lab import (
    Checkpoints,
    Harness,
    MLXStudent,
    Task,
    evaluate,
    summarize,
)
from tensor_harness_lab.weights import temporary_patch


def check_generation(model):
    sample = "Café — 青"
    tokens = model.encode(sample)
    if model.decode(tokens) != sample or model.encode(sample) != tokens:
        raise RuntimeError("Tokenizer round trip or repeat encoding failed")
    prompt = model.prompt("Answer in one word.", "Repeat the word blue.")
    if not prompt or len(prompt) + 8 > model.context_limit:
        raise RuntimeError("Invalid chat prompt size")
    output = model.generate(prompt, 8)
    if not output.text.strip() or not 0 < output.output_tokens <= 8:
        raise RuntimeError("Missing text or generation cap exceeded")
    return output.text


def check_packed(model, name):
    # Check the requested matrix exists. A typo cannot count as rejecting a packed weight.
    owner, field = model._parent(name)
    matrix = getattr(owner, field)
    if matrix.ndim != 2 or matrix.dtype != model.mx.uint32:
        raise RuntimeError("Expected a packed uint32 projection")
    try:
        model.snapshot_tensor(name)
    except ValueError as exc:
        if "dense floating-point matrix" not in str(exc):
            raise
        return
    raise RuntimeError("Packed weights must not be editable")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument(
        "--tensor", help="Dense projection weight to probe and roundtrip"
    )
    weights.add_argument(
        "--packed-tensor", help="Packed projection to check for edit rejection"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model = MLXStudent(args.model, memory_mib=8192)
    original = model.fingerprint()
    initial = check_generation(model)
    if args.packed_tensor:
        check_packed(model, args.packed_tensor)
    repo = Checkpoints(args.out / "checkpoints")
    policy = Harness(
        budget=512,
        generation_cap=80,
        instruction='Return {"answer":"short value","citations":["source-id"]}. Use only string source IDs.',
    )
    tasks = (
        Task(
            "color",
            "Which color is recorded?",
            {"a": "The recorded color is blue."},
            "blue",
            ("a",),
        ),
        Task(
            "code",
            "What is the approved code?",
            {"b": "The approved code is X17."},
            "X17",
            ("b",),
        ),
    )
    baseline = repo.save(model, policy, {})
    chosen = baseline
    probe = None
    if args.tensor:
        prompt = model.prompt("Read the evidence.", "The record is blue.")
        features, write = model.activation(args.tensor.removesuffix(".weight"), prompt)
        dtype = model.snapshot_tensor(args.tensor).dtype
        before = model.tensor(args.tensor)
        after = before.copy()
        after[0, 0] += 0.01
        with temporary_patch(model, {args.tensor: after}) as stored:
            rounded = model.tensor(args.tensor)
            if (
                stored[args.tensor]["changed"] != 1
                or model.snapshot_tensor(args.tensor).dtype != dtype
            ):
                raise RuntimeError("Expected one changed value at native precision")
            probe = {
                "features": list(features.shape),
                "write": list(write.shape),
                "stored": stored[args.tensor],
            }
        np.testing.assert_array_equal(model.tensor(args.tensor), before)
        chosen = repo.save(model, policy, {args.tensor: rounded}, parent=baseline)
    repo.activate(chosen)
    with repo.use(model, baseline) as h:
        reference = evaluate(model, h, tasks)
    with repo.use(model) as h:
        candidate = evaluate(model, h, tasks)
    if args.tensor:
        np.testing.assert_array_equal(model.tensor(args.tensor), before)
        if repo.rollback() != baseline or repo.active() != baseline:
            raise RuntimeError("Rollback failed")
    if (
        model.fingerprint(refresh=True) != original
        or check_generation(model) != initial
    ):
        raise RuntimeError(
            "Model fingerprint or greedy generation changed after reload"
        )
    result = {
        "base": original,
        "checks": {
            "roundtrip": True,
            "generation_cap": 8,
            "packed_rejected": args.packed_tensor,
        },
        "reference": summarize(reference),
        "candidate": summarize(candidate),
        "probe": probe,
        "rows": {
            "reference": [asdict(r) for r in reference],
            "candidate": [asdict(r) for r in candidate],
        },
    }
    (args.out / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: result[k] for k in ("reference", "candidate", "probe", "checks")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
