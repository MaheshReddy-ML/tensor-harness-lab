"""Synthetic plumbing checks. Results illustrate framework semantics only."""

import hashlib
import json
import re

import numpy as np

from .backend import Generation, array_digest
from .benchmark import Task
from .harness import Harness
from .optimize import Gate, optimize
from .teacher import Proposal


class ToyStudent:
    context_limit = 4096

    def __init__(self):
        self.weight = np.ones((2, 2), dtype=np.float32)

    def fingerprint(self):
        return hashlib.sha256(b"tensor-harness-lab-toy-v1").hexdigest()

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, tokens):
        return "".join(chr(c) for c in tokens)

    def prompt(self, system, user):
        return self.encode(system + "\n" + user)

    def tensor(self, name):
        return self.snapshot_tensor(name).copy()

    def snapshot_tensor(self, name):
        if name != "layer.weight":
            raise ValueError("Unknown toy tensor")
        return self.weight

    def restore_tensor(self, name, snapshot):
        self.snapshot_tensor(name)
        self.weight = snapshot

    def store_tensor(self, name, value):
        before = self.snapshot_tensor(name)
        new = value.astype(np.float32, copy=True)
        self.restore_tensor(name, new)
        return {
            "dtype": "float32",
            "changed": int(np.count_nonzero(before != new)),
            "digest": array_digest(new),
        }

    def activation(self, module, tokens):
        if module != "layer":
            raise ValueError("Unknown toy module")
        x = np.array([float(sum(tokens) % 17), 1], dtype=np.float32)
        return x, self.weight @ x

    def generate(self, tokens, cap):
        text = self.decode(tokens)
        question = next(
            (line for line in text.splitlines() if line.startswith("Question: ")), ""
        )
        code = re.search(r"\[(source)\] (.+?) has code ([A-Z0-9]+)", text)
        if code and code[2] in question:
            payload = {"answer": code[3], "citations": [code[1]]}
        elif "Read the sign" in question:
            payload = {
                "answer": "yes" if self.weight[0, 0] > 1.08 else "no",
                "citations": [],
            }
        else:
            payload = {"answer": "unknown", "citations": []}
        raw = json.dumps(payload)
        return Generation(raw[:cap], min(len(raw), cap), 0.0)


class DemoTeacher:
    def __init__(self, mode, weak=False):
        self.mode = mode
        self.weak = weak

    def propose(self, request):
        plan: dict[str, object] = {
            "rationale": "Synthetic policy retention and bounded matrix update"
        }
        if self.mode != "wsp-only":
            plan["harness"] = {"retention": "lexical"}
        if self.mode != "harness-only":
            plan["edits"] = [
                {
                    "op": "rank_one",
                    "tensor": "layer.weight",
                    "columns": [int(self.weak)],
                    "left": [1, 0],
                    "right": [1],
                    "strength": 0.1,
                }
            ]
        return Proposal(json.dumps(plan), teacher="synthetic-fixture")


def cases(split, n, kind):
    tasks = []
    for i in range(n):
        name = f"object-{split}-{i}"
        docs = {
            "source": f"{name} has code Z{i}.",
            **{f"noise{j}": "A general historical bulletin. " * 3 for j in range(9)},
        }
        if (kind == "mixed" and i % 2 == 0) or kind == "sign":
            tasks.append(Task(name, f"Read the sign for {name}.", {}, "yes"))
        elif kind == "regression":
            tasks.append(
                Task(
                    name,
                    f"What is the status for {name}?",
                    {},
                    "unknown",
                    group="regression",
                )
            )
        else:
            tasks.append(
                Task(name, f"What is the code for {name}?", docs, f"Z{i}", ("source",))
            )
    return tuple(tasks)


def run_demo(out, mode="joint", weak=False, *, on_stage=None):
    student = ToyStudent()
    kind = (
        "lookup"
        if mode == "harness-only"
        else ("sign" if mode == "wsp-only" else "mixed")
    )
    result = optimize(
        student,
        DemoTeacher(mode, weak),
        Harness(budget=560),
        cases("dev", 8, kind),
        cases("validation", 48, kind),
        cases("regression", 12, "regression"),
        out,
        mode=mode,
        allowed={"layer.weight": [0, 1]},
        gate=Gate(),
        on_stage=on_stage,
    )
    return result
