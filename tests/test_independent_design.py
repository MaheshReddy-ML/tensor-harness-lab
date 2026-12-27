"""Protect paired analysis and the published sampling method without redistributing data."""

import runpy
from pathlib import Path

import pytest

RESEARCH = Path(__file__).resolve().parents[1] / "research"


def test_sampling_fails_before_selection_if_the_source_changes(tmp_path):
    prepare = runpy.run_path(str(RESEARCH / "prepare_independent.py"))["prepare"]
    (tmp_path / "squad.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        prepare(tmp_path, tmp_path / "study.json")
    assert not (tmp_path / "study.json").exists()


def test_net_improvement_cannot_hide_a_lost_case_or_cancel_a_family():
    pair = runpy.run_path(str(RESEARCH / "compare_independent.py"))["pair"]
    result = pair(
        ["a", "a", "b", "b", "c", "d"],
        [True, False, False, False, True, False],
        [False, True, True, True, True, False],
    )
    assert result == {
        "retained": 1,
        "gained": 3,
        "lost": 1,
        "positive": 1,
        "negative": 0,
        "tied": 3,
        "p": 1.0,
    }
    with pytest.raises(ValueError):
        pair(["a"], [True], [])


def test_family_sign_test_is_two_sided_and_excludes_ties():
    pair = runpy.run_path(str(RESEARCH / "compare_independent.py"))["pair"]
    names = list("abcdefgh")
    for left, right in ((False, True), (True, False)):
        assert pair(names, [left] * 7 + [True], [right] * 7 + [True])["p"] == 1 / 64
    assert pair(names, [True] * 8, [True] * 8)["p"] == 1


def test_costs_and_earlier_successes_can_each_veto_a_gain():
    reject = runpy.run_path(str(RESEARCH / "compare_independent.py"))[
        "rejection_reasons"
    ]
    control = {"input": 80, "output": 20, "seconds": 1, "raw_seconds": 1}
    candidate = dict(control, input=105, seconds=1.25)
    changes = {
        "verified": {"gained": 2, "lost": 0},
        "exact": {"lost": 0},
        "invalid": {"gained": 0},
    }
    sample = {
        "arms": {"default": control, "shape": candidate},
        "pairs": {"shape_vs_default": changes},
    }
    assert not reject({"test": sample})["shape"]
    changes["verified"]["lost"] = 1
    changes["invalid"]["gained"] = 1
    changes["exact"]["lost"] = 1
    candidate.update(input=106, seconds=1.26)
    assert reject({"test": sample})["shape"] == [
        [
            "test",
            "shape_vs_default",
            ["verified loss", "exact loss", "new invalid", "tokens", "time"],
        ]
    ]
    assert not reject({"dev": sample})["shape"]
