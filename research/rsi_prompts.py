"""Post hoc input audit of observed policies. Never call the student's generator."""

import argparse
import json
from pathlib import Path

from tensor_harness_lab.backend import Generation, MLXStudent
from tensor_harness_lab.rsi.experiment import prepare
from tensor_harness_lab.rsi.policy import Context, Limits
from tensor_harness_lab.storage import digest_json

ROOT = Path(__file__).resolve().parent


class Capture:
    """Use the exact snapshot tokenizer and prompt builder, with no decoding run."""

    def __init__(self, student):
        self.context_limit = student.context_limit
        self.encode = student.encode
        self.decode = student.decode
        self.prompt = student.prompt
        self.inputs = []

    def generate(self, tokens, cap):
        self.inputs.append(tokens)
        return Generation("", 0, 0)


def compare_prompts(student, cases, arms):
    prompts = {}
    for policy, measurements in arms.items():
        capture = Capture(student)
        compactions = evictions = 0
        for case in cases:
            prediction = Context().predict(
                capture, policy, case.question, dict(case.documents)
            )
            compactions += sum(a["action"] == "compact" for a in prediction.actions)
            evictions += sum(a["action"] == "evict" for a in prediction.actions)
        if (
            len(capture.inputs) != measurements["calls"]
            or sum(map(len, capture.inputs)) != measurements["input"]
            or (compactions, evictions)
            != (measurements["compactions"], measurements["evictions"])
        ):
            raise ValueError(
                "Prompt reconstruction differs from the recorded measurements"
            )
        prompts[policy] = capture.inputs
    counts = {}
    for policy, inputs in prompts.items():
        if policy.endswith("-0"):
            continue
        control = policy.split("-")[0] + "-0"
        counts[policy] = sum(
            a != b for a, b in zip(inputs, prompts[control], strict=True)
        )
    return counts


def audit(model: Path, directory: Path) -> dict:
    lock = json.loads((ROOT / "rsi-lock.json").read_bytes())
    runs = json.loads((ROOT / "rsi-results.json").read_bytes())
    student = MLXStudent(model, thinking=False, memory_mib=8192)
    if student.fingerprint() != lock["model"]["fingerprint"]:
        raise ValueError("Unexpected snapshot")
    output = {}
    for seed, run in runs.items():
        path = directory / f"cases-{seed}.json"
        blocks, plan = prepare(path, Limits(), int(seed), Context())
        if digest_json(plan) != lock["seeds"][seed]["plan_digest"]:
            raise ValueError("Unexpected pilot data or split plan")
        output[seed] = {
            block: compare_prompts(student, blocks[block], arms)
            for block, arms in run["records"].items()
        }
    if student.fingerprint(refresh=True) != lock["model"]["fingerprint"]:
        raise ValueError("Snapshot changed")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.model, args.directory), indent=2))
