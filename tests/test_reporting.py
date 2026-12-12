import json
from pathlib import Path

import pytest

from tensor_harness_lab.checkpoint import Checkpoints
from tensor_harness_lab.demo import ToyStudent, run_demo
from tensor_harness_lab.harness import Harness
from tensor_harness_lab.reporting import render_markdown, summarize_run
from tensor_harness_lab.storage import digest_json, read_json, write_json


@pytest.fixture
def ready_run(tmp_path):
    path = tmp_path / "run"
    run_demo(path, weak=True)
    return path


def _state(path: Path):
    return read_json(path / "run.json", 4096)


def _report(path: Path):
    return read_json(path / "report.json", 2 * 1024 * 1024)


def _replace_report(path: Path, data: dict) -> None:
    write_json(path / "report.json", data)
    write_json(path / "run.json", {**_state(path), "report_sha256": digest_json(data)})


def test_summary_preserves_decisions_controls_and_aggregate_denominators(ready_run):
    record = _report(ready_run)
    summary = summarize_run(ready_run)
    assert summary["schema"] == 1
    assert summary["mode"] == "joint"
    assert summary["source_integrity"] == "verified"
    assert (
        summary["selected_checkpoint"]
        == summary["active_checkpoint"]
        == record["active"]
    )
    assert summary["original_checkpoint"] == record["original"]
    assert summary["selection_active"] is True
    assert summary["decisions"]["harness"]["accepted"] is True
    assert summary["decisions"]["weights"]["accepted"] is False
    assert summary["decisions"]["weights"]["checks"]["gain"] is False
    assert len(summary["decisions"]["weights"]["controls"]) == 2
    baseline = summary["arms"]["base_validation"]
    saved = record["arms"]["base_validation"]["summary"]
    assert baseline["n"] == saved["n"]
    assert baseline["accuracy"] == saved["exact"] / saved["n"]
    assert baseline["grounding_rate"] == saved["grounded"] / saved["grounding_eligible"]
    assert baseline["logical_tokens"] == saved["input_tokens"] + saved["output_tokens"]
    assert baseline["tokens_per_correct"] is None
    assert "Random control 1" in render_markdown(summary)


def test_report_after_rollback_distinguishes_selected_and_active_without_writes(
    ready_run,
):
    record = _report(ready_run)
    Checkpoints(ready_run / "checkpoints").rollback(record["original"])
    files = {p: p.read_bytes() for p in ready_run.rglob("*") if p.is_file()}
    time_stats = {p: p.stat().st_mtime_ns for p in files}
    summary = summarize_run(ready_run)
    assert summary["selected_checkpoint"] == record["active"]
    assert summary["active_checkpoint"] == record["original"]
    assert summary["selection_active"] is False
    assert "differs" in render_markdown(summary)
    assert files == {p: p.read_bytes() for p in ready_run.rglob("*") if p.is_file()}
    assert time_stats == {p: p.stat().st_mtime_ns for p in files}


def test_legacy_runs_can_be_reported_without_claiming_digest_verification(ready_run):
    state = _state(ready_run)
    state["schema"] = 1
    del state["report_sha256"]
    write_json(ready_run / "run.json", state)
    summary = summarize_run(ready_run)
    assert summary["source_integrity"] == "legacy"
    assert "Legacy" in render_markdown(summary)


def test_missing_modern_digest_fails_closed(ready_run):
    state = _state(ready_run)
    del state["report_sha256"]
    write_json(ready_run / "run.json", state)
    with pytest.raises(ValueError, match="report digest"):
        summarize_run(ready_run)


def test_report_hash_mismatch_fails_closed(ready_run):
    record = _report(ready_run)
    record["mode"] = "harness-only"
    write_json(ready_run / "report.json", record)
    with pytest.raises(ValueError, match="checksum"):
        summarize_run(ready_run)


def test_incomplete_run_cannot_be_reported(ready_run):
    write_json(ready_run / "run.json", {**_state(ready_run), "stage": "committing"})
    with pytest.raises(ValueError, match="completed"):
        summarize_run(ready_run)


def test_reports_do_not_copy_unrecognized_or_source_private_fields(ready_run):
    marker = "PRIVATE_SOURCE_TEXT"
    record = _report(ready_run)
    record["teacher"] = {"teacher": marker}
    record["environment"] = {"path": marker}
    record["arms"]["base_dev"]["summary"]["groups"] = {marker: {"n": 8, "correct": 0}}
    record["arms"][marker] = {"summary": {"n": 8}}
    record["decisions"][marker] = {"accepted": True}
    record["decisions"]["harness"]["checks"][marker] = False
    record["decisions"]["program"] = {"accepted": False, "error": marker}
    record["weight_program"] = {"operations": [{"tensor": marker}]}
    _replace_report(ready_run, record)
    summary = summarize_run(ready_run)
    assert summary["decisions"]["program"]["reason"] == "rejected_before_evaluation"
    assert marker not in json.dumps(summary)
    assert marker not in render_markdown(summary)


def test_empty_arm_and_no_decisions_have_null_ratios(ready_run):
    record = _report(ready_run)
    record["arms"] = {
        "base_validation": {
            "summary": dict.fromkeys(
                (
                    "n",
                    "exact",
                    "grounded",
                    "grounding_eligible",
                    "input_tokens",
                    "output_tokens",
                ),
                0,
            )
        }
    }
    record["decisions"] = {}
    _replace_report(ready_run, record)
    summary = summarize_run(ready_run)
    empty = summary["arms"]["base_validation"]
    assert (
        empty["accuracy"]
        is empty["grounding_rate"]
        is empty["tokens_per_correct"]
        is None
    )
    assert empty["logical_tokens"] == 0
    assert "No intervention decisions" in render_markdown(summary)


@pytest.mark.parametrize("bad_count", [True, -1, "PRIVATE_SOURCE_TEXT", 10**400])
def test_malformed_arm_count_is_rejected_without_showing_source(ready_run, bad_count):
    record = _report(ready_run)
    record["arms"]["base_dev"]["summary"]["n"] = bad_count
    _replace_report(ready_run, record)
    with pytest.raises(ValueError, match="case count") as caught:
        summarize_run(ready_run)
    assert "PRIVATE_SOURCE_TEXT" not in str(caught.value)


def test_current_checkpoint_must_belong_to_run_model(ready_run):
    class AnotherToy(ToyStudent):
        def fingerprint(self):
            return "c" * 64

    checkpoints = Checkpoints(ready_run / "checkpoints")
    other = checkpoints.save(AnotherToy(), Harness(), {})
    checkpoints.activate(other)
    with pytest.raises(ValueError, match="base model"):
        summarize_run(ready_run)


def test_retention_checks_render_only_when_recorded(ready_run):
    record = _report(ready_run)
    summary = summarize_run(ready_run)
    assert "Grounded answers retained passed" in render_markdown(summary)
    for key in ("grounding_retained", "schema_retained", "validation_retained"):
        record["decisions"]["harness"]["checks"].pop(key)
    _replace_report(ready_run, record)
    assert (
        "grounding_retained"
        not in summarize_run(ready_run)["decisions"]["harness"]["checks"]
    )
