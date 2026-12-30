"""Run the experimental CPU adapter checks against a trusted local snapshot."""

import argparse
import hashlib
import json
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np
import torch
from mlx_smoke import check_generation

from tensor_harness_lab import Checkpoints, Harness, answer
from tensor_harness_lab.torch_cpu import TorchCPUStudent
from tensor_harness_lab.weights import temporary_patch


def verify(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--profile", choices=("0.5B", "1.5B"), default="0.5B")
    args = parser.parse_args()
    width, hidden, limit_mib = {
        "0.5B": (4864, 896, 5120),
        "1.5B": (8960, 1536, 11264),
    }[args.profile]
    torch.set_num_threads(4)
    cancel = Event()
    student = TorchCPUStudent(args.model, profile=args.profile, cancel=cancel)
    base = student.fingerprint()
    initial = check_generation(student)
    tokens = student.prompt("Reply briefly.", "What is 2+2?")
    result = student.generate(tokens, 12)
    verify(
        "blue" in initial.casefold() and "4" in result.text, "Unexpected fixture answer"
    )
    verify(0 < result.seconds <= 60, "Generation outside the latency limit")
    verify(
        result.output_tokens == len(student.encode(result.text)) + 1,
        "Expected visible answer plus a stop token",
    )
    verify(
        result.processed_tokens == len(tokens) + result.output_tokens - 1,
        "Cache accounting failed",
    )
    verify(student.generate(tokens, 1).output_tokens == 1, "Single token cap failed")
    for size, error in [
        (student.context_limit, ValueError),
        (1, InterruptedError),
        (2, TimeoutError),
    ]:
        cancel.clear()
        if error is InterruptedError:
            cancel.set()
        if error is TimeoutError:
            student.timeout = 1e-9
        try:
            student.generate(tokens, size)
        except error:
            pass
        else:
            raise RuntimeError(f"Expected {error.__name__}")
    student.timeout = 60
    hook = student.model.register_forward_hook(lambda *_: cancel.set())
    try:
        try:
            student.generate(tokens, 1)
        except InterruptedError:
            pass
        else:
            raise RuntimeError("Post-forward cancellation failed")
    finally:
        hook.remove()
        cancel.clear()
    name = "model.layers.7.mlp.down_proj.weight"
    module = name.removesuffix(".weight")
    before = student.tensor(name)
    x, y = student.activation(module, tokens)
    verify(
        x.shape == (width,)
        and y.shape == (hidden,)
        and before.shape == (hidden, width)
        and before.dtype == np.float32,
        "Unexpected activation or precision",
    )
    after = before.copy()
    after[0, int(np.abs(x).argmax())] += 1
    try:
        with temporary_patch(student, {name: after}) as records:
            verify(records[name]["changed"] == 1, "Expected one edited value")
            verify(student.activation(module, tokens)[1][0] != y[0], "Stale activation")
            student.generate(tokens, 2)
            raise InterruptedError("Exercise exceptional restore")
    except InterruptedError as exc:
        if str(exc) != "Exercise exceptional restore":
            raise
    np.testing.assert_array_equal(student.tensor(name), before)
    np.testing.assert_array_equal(student.activation(module, tokens)[1], y)
    with TemporaryDirectory() as directory:
        repo = Checkpoints(Path(directory))
        policy = Harness(budget=512, generation_cap=32)
        original = repo.save(student, policy, {})
        overlay = repo.save(student, policy, {name: after}, parent=original)
        repo.activate(overlay)
        with repo.use(student) as active:
            np.testing.assert_array_equal(student.tensor(name), after)
            _, _, _, usage = answer(
                student, active, "Which color?", {"a": "The color is blue."}
            )
            verify(
                usage["calls"] == 1 and 0 < usage["output"] <= 32,
                "Invalid token accounting",
            )
        np.testing.assert_array_equal(student.tensor(name), before)
        verify(
            repo.rollback() == original and repo.active() == original, "Rollback failed"
        )
    verify(
        check_generation(student) == initial
        and student.fingerprint(refresh=True) == base,
        "Restoration failed",
    )
    repeat = student.generate(tokens, 12)
    verify(
        repeat.text == result.text
        and repeat.output_tokens == result.output_tokens
        and 0 < repeat.seconds <= 60,
        "Output or latency check failed after rollback",
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = peak / (2**20 if sys.platform == "darwin" else 1024)
    verify(
        0 < mib < limit_mib,
        f"Process RSS {mib:.1f} MiB exceeds the {limit_mib} MiB guard",
    )
    print(
        json.dumps(
            {
                "base": base,
                "profile": args.profile,
                "dtype": str(before.dtype),
                "shape": list(before.shape),
                "output_sha256": hashlib.sha256(
                    json.dumps([initial, result.text]).encode()
                ).hexdigest(),
                "seconds": [round(r.seconds, 4) for r in (result, repeat)],
                "stop_inclusive_tokens": result.output_tokens,
                "roundtrip": True,
                "peak_process_mib": round(mib, 1),
                "limit_mib": limit_mib,
            }
        )
    )


if __name__ == "__main__":
    main()
