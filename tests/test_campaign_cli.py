import subprocess
import sys


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-m", "tensor_harness_lab.cli", *args],
        text=True,
        check=False,
        capture_output=True,
        timeout=10,
    )


def test_discoverable_campaign():
    result = invoke("--help")
    assert "campaign" in result.stdout and "demo --out" in result.stdout
    assert "freeze" in invoke("campaign", "--help").stdout


def test_missing_model_is_actionable(tmp_path):
    result = invoke(
        "campaign", "inspect", str(tmp_path / "missing"), str(tmp_path / "run")
    )
    assert result.returncode == 2 and not result.stdout
    assert "Traceback" not in result.stderr and "snapshot" in result.stderr
    assert not (tmp_path / "run").exists()


def test_status_without_model_or_teacher(tmp_path):
    import json

    from tensor_harness_lab.astra import discover, evaluate_frozen
    from tensor_harness_lab.demo import ToyStudent
    from tensor_harness_lab.teacher import Proposal

    class Advisor:
        def propose(self, request):
            return Proposal(
                json.dumps(
                    {
                        "case": request["trajectories"][0]["id"],
                        "step": 0,
                        "cause": "planning",
                        "hypotheses": ["private reasoning", "other cause"],
                        "experiment": "PRIVATE",
                        "confidence": 0.3,
                        "harness": {"plan": True},
                        "edits": [],
                    }
                )
            )

    discover(ToyStudent(), tmp_path, Advisor())
    evaluate_frozen(ToyStudent(), tmp_path)
    before = {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    for flag in [[], ["--json"]]:
        result = invoke("campaign", "status", str(tmp_path), *flag)
        assert result.returncode == 0 and not result.stderr, result.stderr
        assert (
            "PRIVATE" not in result.stdout and "private reasoning" not in result.stdout
        )
        assert "insufficient exact gain" in result.stdout
        if flag:
            assert json.loads(result.stdout)["stage"] == "frozen"
        else:
            assert "Invalid" in result.stdout and "original/react" in result.stdout
    assert before == {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    (tmp_path / "test.json").write_text("{}")
    error = invoke("campaign", "status", str(tmp_path))
    assert (
        error.returncode == 2
        and "integrity" in error.stderr
        and "Traceback" not in error.stderr
    )


def test_unavailable_report_before_loading_model(tmp_path):
    result = invoke(
        "campaign",
        "trial",
        "missing",
        str(tmp_path),
        "--report",
        str(tmp_path / "no.json"),
    )
    assert (
        result.returncode == 2
        and "report" in result.stderr
        and "Traceback" not in result.stderr
    )


def test_compact_demo_explains_rejection(tmp_path):
    result = invoke(
        "demo", "--out", str(tmp_path / "demo"), "--weak-edit", "--format", "text"
    )
    assert result.returncode == 0 and result.stderr == ""
    assert (
        "Harness accepted" in result.stdout and "Weight edit rejected" in result.stdout
    )
    assert "accuracy gain" in result.stdout and "thlab report" in result.stdout


def test_module_deadline_and_clean_interrupt(monkeypatch, capsys):
    import pytest

    from tensor_harness_lab import campaign

    monkeypatch.setattr(
        sys, "argv", ["campaign", "inspect", "model", "run", "--seconds", "5"]
    )
    for error, code in [
        (subprocess.TimeoutExpired("thlab", 5), 124),
        (KeyboardInterrupt(), 130),
    ]:

        def interrupt(*args, error=error, **kwargs):
            raise error

        monkeypatch.setattr(subprocess, "call", interrupt)
        with pytest.raises(SystemExit) as stopped:
            campaign.main()
        assert stopped.value.code == code
        assert "campaign status" in capsys.readouterr().err


def test_narrow_review_shows_the_cost_of_accuracy():
    from tensor_harness_lab.campaign_status import render

    row = {
        "exact": 2,
        "n": 12,
        "invalid": 1,
        "seconds": 1.5,
        "completed": 10,
        "tokens": 200,
        "verified": 2,
    }
    summary = {
        "stage": "frozen",
        "selected": "original/optimized",
        "baseline": row,
        "attempts": ["accepted"],
        "comparisons": [
            {
                "label": "Frozen test",
                "target": "original/optimized",
                "before": row,
                "after": dict(row, exact=4, invalid=7),
                "review": {"original/react": ["more invalid calls"]},
            }
        ],
    }
    text = render(summary, width=36)
    assert max(map(len, text.splitlines())) <= 36
    assert "1 -> 7" in text and "more invalid calls" in text


def test_campaign_worker_with_clean_stdio(monkeypatch, tmp_path, capsys):
    import json

    from tensor_harness_lab import campaign
    from tensor_harness_lab.demo import ToyStudent

    monkeypatch.setattr(campaign, "MLXStudent", lambda *a, **kw: ToyStudent())
    for stage in ["inspect", "freeze"]:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "campaign",
                stage,
                str(tmp_path),
                str(tmp_path / "trial"),
                "--worker",
                "--no-animation",
            ],
        )
        campaign.main()
        result = capsys.readouterr()
        assert not result.err
        if stage == "freeze":
            assert json.loads(result.out)["selected"] == "original/react"
        else:
            assert result.out.strip().endswith("request.json")
