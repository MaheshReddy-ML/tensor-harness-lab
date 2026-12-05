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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--tensor", help="Dense projection weight to probe and roundtrip"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model = MLXStudent(args.model)
    original = model.fingerprint()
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
        before = model.tensor(args.tensor)
        after = before.copy()
        after[0, 0] += 0.01
        with temporary_patch(model, {args.tensor: after}) as stored:
            rounded = model.tensor(args.tensor)
            assert stored[args.tensor]["changed"] == 1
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
        assert repo.rollback() == baseline
    result = {
        "base": original,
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
            {k: result[k] for k in ("reference", "candidate", "probe")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
