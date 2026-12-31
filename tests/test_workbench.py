"""Drive the installed command as a person and as a pipeline."""

import errno
import os
import pty
import re
import select
import subprocess
import sys
import termios
import time

import pytest


def session(directory, *lines, width=80, color=True, encoding="utf-8"):
    master, slave = pty.openpty()
    termios.tcsetwinsize(slave, (28, width))
    env = dict(os.environ, TERM="xterm-256color", PYTHONIOENCODING=encoding)
    env.pop("NO_COLOR", None)
    env.pop("COLUMNS", None)
    if not color:
        env["NO_COLOR"] = "1"
    try:
        with subprocess.Popen(
            [sys.executable, "-m", "tensor_harness_lab.cli", "--no-animation"],
            cwd=directory,
            env=env,
            stdin=slave,
            stdout=slave,
            stderr=slave,
        ) as child:
            os.close(slave)
            slave = -1
            chunks = []
            prompt = ("  › " if encoding == "utf-8" else "  > ").encode()
            try:
                for line in (*lines, "/quit"):
                    output = b""
                    deadline = time.monotonic() + 12
                    while prompt not in output:
                        remaining = max(0, deadline - time.monotonic())
                        assert select.select([master], [], [], remaining)[0], output
                        data = os.read(master, 8192)
                        assert data, output
                        output += data
                    chunks.append(output)
                    os.write(master, (line + "\n").encode())
                while select.select([master], [], [], 5)[0]:
                    try:
                        chunk = os.read(master, 8192)
                    except OSError as exc:
                        if exc.errno == errno.EIO:
                            break
                        raise
                    if not chunk:
                        break
                    chunks.append(chunk)
                status = child.wait(timeout=5)
            finally:
                if child.poll() is None:
                    child.kill()
    finally:
        os.close(master)
        if slave != -1:
            os.close(slave)
    text = b"".join(chunks).decode(encoding)
    assert status == 0 and "Traceback" not in text, text
    return text


def test_demo_in_session_and_saved_report(tmp_path):
    output = session(tmp_path, '/demo "my run"', "/report")
    assert "Tensor Harness Lab" in output and "\x1b[38;5;" in output
    assert output.count("Harness accepted") == 2
    assert output.count("Weight edit rejected") == 2
    assert "thlab report 'my run'" in output
    assert (tmp_path / "my run" / "report.json").is_file()


def test_pack_session_and_recovery(tmp_path):
    output = session(
        tmp_path,
        '/init "data set.json"',
        "/validate",
        "/compare",
        "/resume",
        "/check",
        "/report",
        "/init 'data set.json'",
        "/help",
        color=False,
    )
    assert "Pack ready" in output and "2 cases" in output
    assert output.count("Local comparison") == 3 and "retained" in output
    assert "Missing splits" in output and "validation, test" in output
    assert "already exists" in output
    assert "[38;" not in output and "episode-" not in output
    assert (tmp_path / "comparison" / "complete.json").exists()


def test_invalid_commands_never_become_shell_or_flags(tmp_path):
    output = session(
        tmp_path, "/init --help", '/demo "', "/run foo", "!touch sentinel", "/doctor"
    )
    assert "Core demo and rollback" in output and "Unknown command" in output
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "width,encoding", [(36, "utf-8"), (80, "ascii"), (120, "utf-8")]
)
def test_landing_fits_terminal_and_quitting_writes_nothing(tmp_path, width, encoding):
    output = session(tmp_path, width=width, encoding=encoding, color=False)
    assert "/demo" in output and "/compare" in output
    assert all(
        len(line) < width
        for line in re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", output).splitlines()
    )
    assert not list(tmp_path.iterdir())


def test_redirected_session_never_reads_commands(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "tensor_harness_lab.cli"],
        cwd=tmp_path,
        input="/demo\n",
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    assert "usage: thlab" in result.stdout and "\x1b" not in result.stdout
    assert not result.stderr and not list(tmp_path.iterdir())


def test_repeated_demo_keeps_existing_folder(tmp_path):
    (tmp_path / "trial").mkdir()
    output = session(
        tmp_path,
        "/demo",
        "/report",
        "/report missing",
        "/init",
        "/validate",
        color=False,
    )
    assert "Folder already exists" in output and "2 cases" in output
    assert "Use /report FOLDER" in output
    assert not list((tmp_path / "trial").iterdir())


def test_check_uses_last_pack_report_at_narrow_width(tmp_path):
    from tensor_harness_lab.pack import init_pack, run_pack

    path = tmp_path / "fixture.json"
    init_pack(path)
    run_pack(path, tmp_path / "other pack")
    output = session(
        tmp_path,
        '/report "other pack"',
        "/check",
        width=32,
        color=False,
        encoding="ascii",
    )
    _, sep, check = output.partition("Pack check")
    assert sep and "Missing splits" in check and "validation, test" in check
    assert all(len(line) < 32 for line in check.splitlines())


def test_check_recovers_after_missing_pack(tmp_path, monkeypatch, capsys):
    from tensor_harness_lab import pack, workbench

    monkeypatch.chdir(tmp_path)
    pack.init_pack(tmp_path / "saved.json")
    pack.run_pack(tmp_path / "saved.json", tmp_path / "results")
    monkeypatch.setattr(workbench, "_editing", lambda: False)
    monkeypatch.setenv("NO_COLOR", "1")
    commands = iter(["/check missing", "/check results", "/check", "/quit"])
    monkeypatch.setattr("builtins.input", lambda *_: next(commands))
    workbench.session("test", disabled=True)
    output = capsys.readouterr().out
    assert "Use /check PACK_FOLDER" in output
    assert output.count("Fixture only") == 2 and output.count("HOLD") == 2


def test_evidence_session_and_private_read_only_replay(tmp_path):
    from tensor_harness_lab.evidence_cli import _example

    home = tmp_path / "trial set"
    _example(home)
    before = {p: p.read_bytes() for p in home.iterdir()}
    text = session(
        tmp_path,
        "/evidence",
        "/evidence absent",
        '/evidence "trial set"',
        color=False,
        width=36,
    )
    assert text.count("Evidence replay") == 2 and "Synthetic" in text
    assert "cases.json" in text and "replies.json" in text
    assert "green" not in text and "Cedar" not in text and "Traceback" not in text
    assert "Verified" in text and "regression" in text
    assert all(len(line) < 36 for line in text.splitlines())
    assert list(tmp_path.iterdir()) == [home]
    assert {p: p.read_bytes() for p in home.iterdir()} == before


@pytest.mark.parametrize("width", [36, 56, 80])
def test_sources_view_stays_read_only_and_fits_quoted_paths(tmp_path, width):
    from tensor_harness_lab.evidence_cli import _example

    folder = tmp_path / "saved set"
    _example(folder)
    before = {p: p.read_bytes() for p in folder.iterdir()}
    text = session(
        tmp_path,
        "/sources",
        "/sources missing",
        '/sources "saved set"',
        "/evidence",
        color=False,
        width=width,
    )
    assert text.count("Source selection by reply") == 2
    assert text.count("IDs = exact citation set") == 2
    assert text.count("Evidence replay") == 3
    assert "cases.json" in text and "replies.json" in text
    assert "regression" in text and "Full" in text and "Bad" in text
    assert "Cedar" not in text and "green" not in text
    assert all(len(line) < width for line in text.splitlines())
    assert {p: p.read_bytes() for p in folder.iterdir()} == before
    assert list(tmp_path.iterdir()) == [folder]


def test_read_private_search_prefix_and_refuse_damaged_history(tmp_path):
    from tensor_harness_lab.rsi import journal

    folder = tmp_path / "my search"
    folder.mkdir()
    journal.append(
        folder, [], "lock", {"initial": "lexical-0", "private": "case secret"}
    )
    saved = {p: p.read_bytes() for p in folder.iterdir()}
    text = session(
        tmp_path,
        '/report "my search"',
        "/report",
        color=False,
        width=36,
        encoding="ascii",
    )
    assert text.count("Frozen context search") == 2
    assert text.count("Incomplete") == 2
    assert "lexical-0" in text and "case secret" not in text
    assert all(len(line) < 36 for line in text.splitlines())
    assert {p: p.read_bytes() for p in folder.iterdir()} == saved
    entry = folder / "0000.json"
    entry.chmod(0o600)
    entry.write_bytes(entry.read_bytes().replace(b"lexical-0", b"lexical-1"))
    failure = session(tmp_path, '/report "my search"', "/help", color=False)
    assert "damaged" in failure and "lexical-1" not in failure
    assert "Frozen context search" not in failure and "/demo" in failure
