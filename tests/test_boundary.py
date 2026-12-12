import json
from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from tensor_harness_lab import react
from tensor_harness_lab.backend import Generation
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.react import Policy, RepairPolicy, Task, run_task, step_prompt
from tensor_harness_lab.storage import digest_json


class Script(ToyStudent):
    def __init__(self, *actions):
        super().__init__()
        self.actions = iter(actions)
        self.prompts = []

    def generate(self, tokens, cap):
        self.prompts.append(tokens)
        raw = next(self.actions)
        text = raw if isinstance(raw, str) else json.dumps(raw)
        return Generation(text, len(text), 0.4, 1.1)


TASK = Task(
    "dev-1",
    "example",
    "Read A.",
    "silver",
    {"A": "silver", "B": "gold"},
    ("A",),
    ("lookup",),
)
READ = {"summary": "read", "action": "lookup", "key": "A"}
BAD = dict(READ, key="C")
FINISH = {"summary": "report", "action": "finish", "answer": "silver"}


def test_replay_preserves_environment_and_does_not_repeat_prefix(monkeypatch):
    policy = Policy(adaptive=True)
    source = Script(READ, FINISH)
    result = run_task(source, TASK, policy, trace=True)
    prefix = result["steps"][:1]
    snap = deepcopy(prefix)
    new = Script(FINISH)
    assert step_prompt(new, TASK, policy, prefix) == source.prompts[1]
    real = react._act

    def guard(task, action, args, react):
        assert action == "finish"
        return real(task, action, args, react)

    monkeypatch.setattr(react, "_act", guard)
    restored = run_task(new, TASK, policy, prefix=prefix, trace=True)
    assert (
        restored["replay_from"] == 1 and restored["grounded"] and restored["first_pass"]
    )
    assert len(new.prompts) == 1 and new.prompts[0] == source.prompts[1]
    assert prefix == snap and restored["total_tokens"] == result["total_tokens"]
    assert restored["policy_hash"] == digest_json(asdict(policy))
    assert restored["steps"][1]["context_added"] == [0]
    assert restored["steps"][1]["prompt_hash"] == digest_json(source.prompts[1])
    assert restored["steps"][1]["seconds"] == 0.4
    assert restored["steps"][1]["retained"] == ["A"]


def test_replay_rejects_divergent_state():
    source = run_task(Script(READ, BAD, FINISH), TASK, Policy(), trace=True)
    prefix = source["steps"]
    for wrong in (
        prefix,
        prefix[1:2],
        [dict(prefix[0], observation="fake")],
        prefix[:1] * 2,
    ):
        with pytest.raises(ValueError):
            run_task(Script(), TASK, Policy(), prefix=wrong)
    with pytest.raises(ValueError):
        step_prompt(
            Script(), replace(TASK, facts={"A": "changed"}), Policy(), prefix[:1]
        )


def test_controlled_repair_prompt_and_retry_outcomes():
    original = run_task(Script(BAD, READ, FINISH), TASK, Policy(), trace=True)
    policy = RepairPolicy(
        schema=True, normalize=True, feedback=True, preconditions=True, compact=True
    )
    prefix = original["steps"][:1]
    student = Script(READ, FINISH)
    patched = run_task(student, TASK, policy, trace=True, prefix=prefix)
    assert (
        patched["raw_invalid"] == patched["rejected_calls"] == patched["retries"] == 1
    )
    assert patched["recovered"] and not patched["first_pass"]
    assert patched["steps"][0]["error_kind"] == "unknown_key"
    assert patched["steps"][1]["retry"] and patched["steps"][1]["compacted"] == [0]
    assert "rejection" in student.decode(student.prompts[0])
    assert patched["executed_invalid"] == 0
    assert patched["attempted_actions"] == 3 and patched["exact"]


def test_early_stops_and_raw_action_accounting():
    row = run_task(
        Script("garbage", BAD), TASK, RepairPolicy(retry_limit=1), trace=True
    )
    assert (
        row["status"] == "retry_limit"
        and row["raw_invalid"] == 2
        and row["rejected_calls"] == 1
    )
    assert row["steps"][0]["error_kind"] == "schema"
    assert row["retries"] == 1 and not row["first_pass"]
    empty = Script()
    empty.context_limit = 64
    row = run_task(empty, TASK, Policy(), trace=True)
    assert (
        row["status"] == "context_limit"
        and row["attempted_actions"] == row["retries"] == 0
    )


@pytest.mark.parametrize(
    "bad",
    [{"retry_limit": True}, {"retry_limit": 9}, {"schema": 1}, {"feedback": "secret"}],
)
def test_strict_schema(bad):
    with pytest.raises(ValueError):
        RepairPolicy(**bad)


def test_prefix_rejects_wrong_model_and_exhausted_budget():
    policy = Policy(adaptive=True)
    original = run_task(Script(READ, FINISH), TASK, policy, trace=True)
    prefix = original["steps"][:1]

    class Mismatch(Script):
        def fingerprint(self):
            return "changed"

    with pytest.raises(ValueError, match="boundary"):
        run_task(Mismatch(), TASK, policy, prefix=prefix)
    with pytest.raises(ValueError, match="budget"):
        run_task(Script(), TASK, replace(policy, max_steps=1), prefix=prefix)
    limited = Script()
    limited.context_limit = 128
    with pytest.raises(ValueError, match="context"):
        step_prompt(limited, TASK, policy, prefix)
    row = run_task(limited, TASK, policy, prefix=prefix)
    assert row["status"] == "context_limit" and row["replay_from"] == 1
    assert row["total_tokens"] == prefix[0]["input_tokens"] + prefix[0]["output_tokens"]


def test_replay_preserves_verification_and_repeat_counters():
    policy = Policy(verify=True)
    source = run_task(Script(FINISH, READ, FINISH), TASK, policy, trace=True)
    replay = run_task(Script(FINISH), TASK, policy, prefix=source["steps"][:2])
    assert replay["grounded"] and replay["steps"][2]["repeated"]
    assert replay["steps"][2]["terminal"] == "finished"
    assert replay["redundant_actions"] == 1
    assert replay["steps"][2]["prompt_hash"] == source["steps"][2]["prompt_hash"]


def test_original_policy_hash_and_prompt_parity():
    policy = Policy(adaptive=True)
    assert (
        digest_json(asdict(policy))
        == "2f18039682e8eb86ef87f82aaa596bb2b16195f224d1d66c33054e55f9bd27f1"
    )
    plain = Script(READ, BAD, FINISH)
    traced = Script(READ, BAD, FINISH)
    run_task(plain, TASK, policy)
    run_task(traced, TASK, policy, trace=True)
    assert plain.prompts == traced.prompts


def test_reject_invalid_telemetry_before_saving_trace():
    class Malformed(Script):
        def generate(self, tokens, cap):
            return Generation("{}", 1, float("nan"))

    with pytest.raises(ValueError, match="telemetry"):
        run_task(Malformed(), TASK, Policy(), trace=True)
