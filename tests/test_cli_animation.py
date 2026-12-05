"""Exercise terminal output without changing the CLI's JSON interface."""

import errno
import json
import os
import pty
import subprocess
import sys
from pathlib import Path
from threading import Event, Thread

import pytest


def terminal_demo(
    tmp_path: Path, *, options: tuple[str, ...] = (), **settings: str
) -> tuple[dict, str]:
    master, slave = pty.openpty()
    env = dict(os.environ, TERM="xterm-256color", PYTHONIOENCODING="utf-8")
    env.pop("NO_COLOR", None)
    env.update(settings)
    chunks = []

    def drain() -> None:
        while True:
            try:
                chunk = os.read(master, 4096)
            except OSError as exc:
                if exc.errno != errno.EIO:  # Linux signals PTY close with EIO.
                    raise
                break
            if not chunk:
                break
            chunks.append(chunk)

    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tensor_harness_lab.cli",
            "demo",
            "--weak-edit",
            "--out",
            str(tmp_path / "trial"),
            *options,
        ],
        stdout=subprocess.PIPE,
        stderr=slave,
        env=env,
    ) as process:
        reader = Thread(target=drain, daemon=True)
        reader.start()
        try:
            try:
                stdout, _ = process.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                raise
        finally:
            os.close(slave)
            process.wait()
            reader.join(timeout=2)
            os.close(master)
        assert process.returncode == 0, b"".join(chunks)
    return json.loads(stdout), b"".join(chunks).decode("utf-8")


def test_terminal_demo_shows_live_stages_and_actual_decisions(tmp_path):
    result, terminal = terminal_demo(tmp_path)
    assert result["decisions"]["harness"]["accepted"]
    assert not result["decisions"]["weights"]["accepted"]
    assert "Tensor Harness Lab" in terminal
    assert "Teacher proposal" in terminal
    assert "Random control 2" in terminal
    assert "Harness accepted" in terminal
    assert "Weight edit rejected" in terminal
    assert result["active"][:12] in terminal
    assert "\r\x1b[2K" in terminal


@pytest.mark.parametrize(
    ("options", "settings"),
    [(("--no-animation",), {}), ((), {"TERM": "dumb"})],
)
def test_silent_terminal_mode(tmp_path, options, settings):
    _, terminal = terminal_demo(tmp_path, options=options, **settings)
    assert not terminal


def test_no_color_keeps_progress_without_styles(tmp_path):
    _, terminal = terminal_demo(tmp_path, NO_COLOR="1")
    assert "Weight edit rejected" in terminal
    assert "[38;" not in terminal


def test_redirected_stdio_stays_quiet(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tensor_harness_lab.cli",
            "demo",
            "--out",
            str(tmp_path / "trial"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["decisions"]["harness"]["accepted"]
    assert not result.stderr


def test_animation_advances_while_waiting_and_clears_on_failure(monkeypatch):
    from io import StringIO

    from tensor_harness_lab.terminal import TerminalProgress

    class Terminal(StringIO):
        def isatty(self) -> bool:
            return True

        def write(self, text: str) -> int:
            length = super().write(text)
            if "\x1b[2K" in text and self.getvalue().count("\x1b[2K") >= 2:
                advanced.set()
            return length

    advanced = Event()
    terminal = Terminal()
    monkeypatch.setattr(sys, "stderr", terminal)
    monkeypatch.setenv("TERM", "xterm-256color")
    with (
        pytest.raises(RuntimeError, match="interruption"),
        TerminalProgress().activity("Demo"),
    ):
        assert advanced.wait(timeout=3)
        raise RuntimeError("simulated interruption")
    output = terminal.getvalue()
    assert "⠋" in output and "⠙" in output
    assert output.endswith("\r\x1b[2K")
