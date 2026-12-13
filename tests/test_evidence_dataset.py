"""An independent study should fail before inference if splits or labels leak."""

import hashlib
import json
import os
import subprocess
import sys

import pytest


def dataset():
    return {
        "version": 1,
        "sources": {"private-corpus": {"license": "local consent", "revision": "one"}},
        "splits": {
            key: [
                {
                    "id": f"private-{word}",
                    "source": "private-corpus",
                    "family": f"{word} series",
                    "question": f"Which {word} earned 23 points?",
                    "documents": {"src": f"The {word} leader was Robin."},
                    "answer": "Robin",
                    "support": {"src": f"{word} leader was Robin"},
                }
            ]
            for key, word in zip(
                ("dev", "validation", "test", "regression"),
                ("singer", "coach", "actor", "author"),
                strict=True,
            )
        },
    }


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "tensor_harness_lab.cli", "evidence", *args],
        capture_output=True,
        check=False,
        text=True,
        timeout=10,
    )


def test_preflight_no_student_or_private_content(tmp_path):
    from tensor_harness_lab.evidence import load_evidence

    path = save(tmp_path / "private path.json", dataset())
    before = path.read_bytes()
    study = load_evidence(path)
    assert study.summary() == {
        "cases": dict.fromkeys(dataset()["splits"], 1),
        "families": dict.fromkeys(dataset()["splits"], 1),
        "sources": 1,
        "sha256": hashlib.sha256(before).hexdigest(),
    }
    row = study.cases[0]
    assert row.label.answer == "Robin" and row.split == "dev"
    assert "Robin" not in repr(study)
    with pytest.raises(TypeError):
        row.documents["src"] = "replacement"
    with pytest.raises(TypeError):
        row.label.support["src"] = "replacement"
    result = cli("validate", path)
    assert result.returncode == 0 and json.loads(result.stdout) == study.summary()
    text = cli("validate", path, "--format", "text")
    assert "4 cases" in text.stdout and "regression" in text.stdout
    for output in (text.stdout, result.stdout):
        assert not any(
            token in output for token in ("Robin", "private", "singer", "\x1b")
        )
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "patch,reason",
    [
        ({"id": "PRIVATE-SINGER"}, "ID"),
        ({"source": "missing"}, "source"),
        ({"source": []}, "source"),
        ({"family": "ＳINGER_series"}, "family"),
        ({"family": None}, "family"),
        ({"question": " Which SINGER earned 23 POINTS! "}, "question"),
        ({"question": "Which singer earned 9 points?"}, "template"),
        ({"question": "  "}, "Question"),
        (
            {
                "documents": {"b": "the SINGER leader was Robin!"},
                "support": {"b": "Robin"},
            },
            "passage",
        ),
        ({"documents": {"src": "a", "b": " "}}, "passage"),
        ({"support": {"missing": "Robin"}}, "excerpt"),
        ({"support": {"src": "Wrong"}}, "excerpt"),
        ({"support": []}, "evidence"),
        ({"answer": " "}, "evidence"),
        ({"unrecognized": True}, "fields"),
    ],
)
def test_fail_closed_on_bad_cases(patch, reason, tmp_path):
    from tensor_harness_lab.evidence import load_evidence

    doc = dataset()
    doc["splits"]["test"][0].update(patch)
    with pytest.raises(ValueError, match=reason) as err:
        load_evidence(save(tmp_path / "cases.json", doc))
    assert "Robin" not in str(err.value) and "private-" not in str(err.value)


@pytest.mark.parametrize(
    "bad",
    ["version", "missing", "empty", "extra", "size", "revision", "license", "type"],
)
def test_contract_is_bounded(bad, tmp_path):
    from tensor_harness_lab.evidence import load_evidence

    doc = dataset()
    if bad == "version":
        doc["version"] = True
    elif bad == "missing":
        del doc["splits"]["validation"]
    elif bad == "empty":
        doc["splits"]["test"] = []
    elif bad == "extra":
        doc["splits"]["leaderboard"] = []
    elif bad == "size":
        doc["splits"]["dev"] *= 1024
    elif bad == "type":
        doc["sources"] = []
    else:
        doc["sources"]["private-corpus"][bad] = " "
    with pytest.raises(ValueError):
        load_evidence(save(tmp_path / "cases.json", doc))


def test_check_earlier_study_and_disjoint_subsequent_cases(tmp_path):
    from tensor_harness_lab.evidence import load_evidence

    first = save(tmp_path / "a", dataset())
    other = json.loads(json.dumps(dataset()).replace("private-", "fresh-"))
    second = save(tmp_path / "b", other)
    with pytest.raises(ValueError, match="overlap"):
        load_evidence(second, against=first)
    rejected = cli("validate", second, "--against", first)
    assert rejected.returncode == 2 and "overlap" in rejected.stderr
    assert not rejected.stdout and "Robin" not in rejected.stderr
    for split in other["splits"].values():
        row = split[0]
        row["family"] += " new"
        row["question"] += " at home"
        row["documents"]["src"] += " At home."
    assert cli("validate", save(second, other), "--against", first).returncode == 0


def test_strict_files_and_private_errors(tmp_path):
    from tensor_harness_lab.evidence import load_evidence

    path = tmp_path / "sensitive"
    os.mkfifo(path)
    with pytest.raises(ValueError):
        load_evidence(path)
    path.unlink()
    ref = tmp_path / "link"
    ref.symlink_to(save(path, dataset()))
    with pytest.raises(ValueError):
        load_evidence(ref)
    for text in [
        b'{"a":1,"a":1}',
        b'{"answer":"\\ud800"}',
        b"\xff",
        b'{ "private": NaN }',
        b"[" * 3100,
        b" " * (8 * 1024**2 + 1),
    ]:
        path.write_bytes(text)
        result = cli("validate", path)
        assert result.returncode == 2 and not result.stdout
        assert not any(
            s in result.stderr for s in ("Traceback", "sensitive", "private")
        )


def test_start_fresh_from_installed_command(tmp_path):
    folder = tmp_path / "evidence example"
    made = cli("init", folder)
    assert made.returncode == 0 and not made.stderr
    assert cli("validate", folder / "cases.json").returncode == 0
    (folder / "cases.json").write_text("keep")
    assert cli("init", folder).returncode == 2
    assert (folder / "cases.json").read_text() == "keep"


def test_escaped_lone_surrogate_in_declared_label_fails(tmp_path):
    from tensor_harness_lab.evidence import load_evidence

    doc = dataset()
    doc["splits"]["dev"][0]["answer"] = "non-scalar \ud800"
    with pytest.raises(ValueError, match="UTF-8"):
        load_evidence(save(tmp_path / "input", doc))


def test_related_cases_stay_within_family_and_split(tmp_path):
    from tensor_harness_lab.evidence import load_evidence

    doc = dataset()
    dev = doc["splits"]["dev"]
    dev.append(dict(dev[0], id="different", question="Who led the group?"))
    summary = load_evidence(save(tmp_path / "input", doc)).summary()
    assert summary["cases"]["dev"] == 2 and summary["families"]["dev"] == 1
    dev[1]["question"] = dev[0]["question"]
    with pytest.raises(ValueError, match="question"):
        load_evidence(save(tmp_path / "input", doc))


def test_real_dispatch_and_recovery_without_inference(tmp_path, monkeypatch, capsys):
    from tensor_harness_lab import cli as entry
    from tensor_harness_lab import evidence_cli

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["thlab", "evidence", *map(str, args)])
        entry.main()
        return capsys.readouterr().out

    monkeypatch.setattr(entry, "MLXStudent", lambda *_: pytest.fail("loaded model"))
    monkeypatch.setattr(evidence_cli, "interactive", lambda _: True)
    monkeypatch.setenv("NO_COLOR", "1")
    root = tmp_path / "protected"
    text = invoke("init", root, "--format", "text")
    assert "4 cases   1 source" in text and "\x1b" not in text
    assert all(len(line) < 36 for line in text.splitlines())
    path = root / "cases.json"
    assert json.loads(invoke("validate", path))["sources"] == 1
    assert (root.stat().st_mode & 0o077) == 0
    for args in (
        ("init", root),
        ("validate", root / "missing"),
        ("validate", save(tmp_path / "invalid", {"version": 1})),
    ):
        with pytest.raises(SystemExit) as exc:
            invoke(*args)
        failure = capsys.readouterr()
        assert (
            exc.value.code == 2 and not failure.out and "protected" not in failure.err
        )


def test_metadata_and_unreferenced_sources(tmp_path):
    from tensor_harness_lab.evidence import load_evidence

    data = dataset()
    data["sources"]["extra"] = {"revision": "one", "license": "example"}
    with pytest.raises(ValueError, match="unused"):
        load_evidence(save(tmp_path / "x", data))
    row = data["splits"]["dev"][0]
    row["source"] = "extra"
    row["id"] = "not a safe id"
    with pytest.raises(ValueError, match="ID"):
        load_evidence(save(tmp_path / "x", data))
    row["id"] = "safe"
    assert load_evidence(save(tmp_path / "x", data)).summary()["sources"] == 2
