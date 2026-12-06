import hashlib
import json
from dataclasses import asdict

import pytest

from tensor_harness_lab.backend import Generation
from tensor_harness_lab.benchmark import Task, compare, evaluate, norm
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.harness import Harness, answer


def test_unsupported_context_action_is_counted_and_answer_can_recover():
    class ActionStudent(ToyStudent):
        replies = iter(
            [
                '{"action": "retrieve", "id": "source"}',
                '{"answer":"blue","citations":["source"]}',
            ]
        )

        def generate(self, tokens, cap):
            return Generation(next(self.replies), 12, 0)

    task = Task("color", "Which color?", {"source": "blue"}, "blue", ("source",))
    (row,) = evaluate(ActionStudent(), Harness(student_actions=1), [task])

    assert row.exact and row.grounded
    assert row.telemetry["calls"] == 2
    assert {"actor": "student", "action": "invalid", "id": None} in row.decisions


def test_archived_ids_cannot_exhaust_the_answer_context():
    docs = {f"archive_{index:03d}_" + "x" * 36: "Noise." * 55 for index in range(24)}
    docs["source"] = "The correct color is blue."
    policy = Harness(budget=500, generation_cap=64)
    _, sources, _, telemetry = answer(ToyStudent(), policy, "Which color?", docs)

    assert "source" in sources
    assert telemetry["input"] + policy.generation_cap <= policy.budget


@pytest.mark.parametrize(
    "question, documents",
    [
        ("x" * 65537, {}),
        ("Which color?", {str(i): "" for i in range(257)}),
        ("Which color?", {"source": "x" * 2_000_001}),
    ],
)
def test_dataset_rejects_inputs_that_the_harness_cannot_serve(question, documents):
    with pytest.raises(ValueError, match="Question|document"):
        Task("color", question, documents, "blue")


def test_signed_integer_normalization_does_not_parse_unbounded_integers():
    assert norm("+" + "0" * 5000 + "17") == "17"
    assert norm("-" + "٠" * 5000 + "١٧") == "-17"
    assert norm("-000") == "0"


def test_duplicate_case_ids_cannot_contribute_twice_to_paired_effect():
    (row,) = evaluate(
        ToyStudent(), Harness(), [Task("one", "Which value?", {}, "unknown")]
    )
    with pytest.raises(ValueError, match="unique"):
        compare([row, row], [row, row])


def test_task_digest_matches_the_bytes_that_were_validated(tmp_path):
    from tensor_harness_lab.benchmark import load_tasks_with_digest

    task = Task("color", "Which color?", {"source": "blue"}, "blue")
    path = tmp_path / "cases.json"
    payload = json.dumps([asdict(task)], indent=2).encode()
    path.write_bytes(payload)

    (loaded,), digest = load_tasks_with_digest(path)

    assert loaded.id == task.id
    assert digest == hashlib.sha256(payload).hexdigest()
    path.write_text(json.dumps([asdict(task), asdict(task)]))
    with pytest.raises(ValueError, match="unique"):
        load_tasks_with_digest(path)
