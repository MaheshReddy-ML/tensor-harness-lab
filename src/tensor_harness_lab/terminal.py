"""Live terminal feedback on stderr, independent of the JSON command output."""

import os
import re
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Event, Lock, Thread
from time import monotonic
from typing import TextIO

_CLEAR = "\r\x1b[2K"
TEAL = 79
LAVENDER = 147
AMBER = 215
_STAGES = {
    "loading-student": "Loading student",
    "loading-teacher": "Loading teacher",
    "loading-benchmark": "Preparing benchmark",
    "reference": "Evaluating reference",
    "candidate": "Evaluating candidate",
    "answering": "Generating answer",
    "baseline": "Preparing baseline",
    "evaluate:base:dev": "Reading development traces",
    "teacher": "Teacher proposal",
    "evaluate:base:validation": "Validating baseline",
    "evaluate:base:regression": "Checking baseline regressions",
    "evaluate:harness:validation": "Validating harness",
    "evaluate:harness:regression": "Checking harness regressions",
    "harness-validated": "Saving accepted harness",
    "evaluate:targeted:validation": "Validating weight edit",
    "evaluate:targeted:regression": "Checking weight regressions",
    "evaluate:random_1:validation": "Random control 1",
    "evaluate:random_2:validation": "Random control 2",
    "committing": "Saving active checkpoint",
    "complete": "Checkpoint ready",
}


def interactive(stream: TextIO) -> bool:
    return stream.isatty() and os.environ.get("TERM") not in (None, "", "dumb")


def paint(text: str, color: int) -> str:
    if "NO_COLOR" in os.environ:
        return text
    return f"\x1b[38;5;{color}m{text}\x1b[0m"


def supports_symbols(stream: TextIO) -> bool:
    try:
        "◆⠋▰▱├╰─✓×◢◤›→".encode(stream.encoding or "utf-8")
    except UnicodeEncodeError:
        return False
    return True


class TerminalProgress:
    def __init__(self, disabled: bool = False):
        self._stream = sys.stderr
        self.enabled = not disabled and interactive(self._stream)
        self._unicode = supports_symbols(self._stream)
        self._lock = Lock()
        self._started = 0.0
        self._frame = 0
        self._stage = "Preparing run"

    def _write(self, text: str) -> None:
        if self.enabled:
            try:
                self._stream.write(text)
                self._stream.flush()
            except OSError:
                self.enabled = False

    def clear(self) -> None:
        self._write(_CLEAR)

    def _draw(self) -> None:
        try:
            width = os.get_terminal_size(self._stream.fileno()).columns or 80
        except (OSError, ValueError):
            width = 80
        spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" if self._unicode else "|/-\\"
        lit, dark = ("▰", "▱") if self._unicode else ("=", "-")
        dot = self._frame % 5
        wave = dark * dot + lit + dark * (4 - dot)
        head = f"{spinner[self._frame % len(spinner)]} {wave}  "
        text = f"{self._stage}  {monotonic() - self._started:.1f}s"
        available = width - 1
        head = head[:available]
        self._write(_CLEAR + paint(head, TEAL) + text[: available - len(head)])

    def _update(self, event: str) -> None:
        if event in _STAGES or re.fullmatch(r"[a-zA-Z0-9 /-]{1,64}", event):
            with self._lock:
                self._stage = _STAGES.get(event, event)
                self._frame += 1
                self._draw()

    @contextmanager
    def activity(self, label: str) -> Iterator[Callable[[str], None] | None]:
        if not self.enabled:
            yield None
            return
        self._stage = label
        self._started = monotonic()
        mark = "◆" if self._unicode else "*"
        self._write(f" {paint(mark, TEAL)} Tensor Harness Lab  /  {label}\n")
        self._draw()
        stop = Event()

        def tick() -> None:
            while not stop.wait(0.09):
                with self._lock:
                    self._frame += 1
                    self._draw()

        worker = Thread(target=tick, name="thlab-terminal", daemon=True)
        worker.start()
        try:
            yield self._update
        finally:
            stop.set()
            worker.join()
            self.clear()

    def complete(self, label: str) -> None:
        tail = "╰─" if self._unicode else "+-"
        self._write(
            f" {paint(tail, TEAL)} {label}  ({monotonic() - self._started:.1f}s)\n"
        )

    def decisions(self, report: dict) -> None:
        if not self.enabled:
            return
        branch = "├─" if self._unicode else "+-"
        for key, label in (
            ("program", "Proposal"),
            ("harness", "Harness"),
            ("weights", "Weight edit"),
        ):
            decision = report["decisions"].get(key)
            if decision is None:
                continue
            accepted = decision["accepted"]
            status = "accepted" if accepted else "rejected"
            mark = (
                ("✓" if accepted else "×")
                if self._unicode
                else ("+" if accepted else "x")
            )
            color = TEAL if accepted else AMBER
            effect = decision.get("effect")
            gain = f"  {effect['delta_pp']:+.2f} pp" if effect is not None else ""
            self._write(
                f" {paint(branch, LAVENDER)} {paint(mark, color)} {label} {status}{gain}\n"
            )
            if not accepted:
                failed = [
                    k.replace("_", " ")
                    for k, v in decision.get("checks", {}).items()
                    if not v and re.fullmatch("[a-z_]+", k)
                ]
                if failed:
                    self._write("      Failed " + ", ".join(failed) + "\n")
        checkpoint = report["active"]
        if not re.fullmatch(r"[0-9a-f]{64}", checkpoint):
            self.complete("Run complete")
            return
        state = (
            "Original retained"
            if checkpoint == report["original"]
            else "Active checkpoint"
        )
        self.complete(f"{state} {checkpoint[:12]}")
