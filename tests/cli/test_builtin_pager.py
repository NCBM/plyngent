"""The built-in pager runs as its own process and keeps its screen until a key ends it."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import time

import pytest

from plyngent.cli.terminal import _pager
from tests.cli.screenbox import SUPPORTED, Grid

PATIENCE = 5.0

_NEEDS_PTY = pytest.mark.skipif(not SUPPORTED, reason="a pty is a POSIX device")


def _resize(master: int, *, width: int, height: int) -> None:
    """Tell the device how big it is, so the pager reads the size the grid has."""
    import fcntl
    import struct
    import termios

    _ = fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))


class _Running:
    """One built-in pager on a real pty, with its content on stdin and its keys on the screen."""

    def __init__(
        self,
        text: str,
        *,
        width: int = 40,
        height: int = 8,
        language: str = "python",
        plain: bool = False,
    ) -> None:
        import pty

        master, slave = pty.openpty()
        _resize(master, width=width, height=height)
        environment = os.environ.copy()
        environment["TERM"] = "xterm-256color"
        if plain:
            environment["NO_COLOR"] = "1"
        else:
            _ = environment.pop("NO_COLOR", None)
        self._master = master
        self.process = subprocess.Popen(
            [sys.executable, "-m", "plyngent.cli.builtin_pager", "--language", language],
            stdin=subprocess.PIPE,
            stdout=slave,
            stderr=slave,
            env=environment,
            close_fds=True,
        )
        os.close(slave)
        assert self.process.stdin is not None
        _ = self.process.stdin.write(text.encode())
        self.process.stdin.close()
        self._grid = Grid(width, height)
        self._raw = ""

    def _pump(self, timeout: float) -> None:
        ready, _, _ = select.select([self._master], [], [], timeout)
        if not ready:
            return
        try:
            data = os.read(self._master, 65536)
        except OSError:
            return
        shown = data.decode("utf-8", errors="replace")
        self._raw += shown
        self._grid.feed(shown)

    def wait_shown(self, wanted: str) -> None:
        deadline = time.monotonic() + PATIENCE
        while not any(wanted in row for row in self._grid.standing()):
            if time.monotonic() > deadline:
                msg = f"{wanted!r} never stood on the screen; it showed {self._grid.standing()!r}"
                raise AssertionError(msg)
            self._pump(0.05)

    def send(self, keys: str) -> None:
        _ = os.write(self._master, keys.encode())

    def wait(self) -> int:
        deadline = time.monotonic() + PATIENCE
        while self.process.poll() is None:
            if time.monotonic() > deadline:
                self.process.kill()
                self.process.wait()
                msg = f"the built-in pager did not exit; the screen showed {self._grid.standing()!r}"
                raise AssertionError(msg)
            self._pump(0.05)
        return self.process.returncode or 0

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        os.close(self._master)


def test_without_a_configured_pager_the_client_selects_the_builtin_module(monkeypatch: pytest.MonkeyPatch) -> None:
    _ = monkeypatch.delenv("PAGER", raising=False)
    _ = monkeypatch.delenv("NO_COLOR", raising=False)

    program, colors = _pager("python")

    assert program == (sys.executable, "-m", "plyngent.cli.builtin_pager", "--language", "python")
    assert colors is False, "the child colors its own block"
    _ = monkeypatch.setenv("NO_COLOR", "1")
    plain, _ = _pager("python")
    assert plain[-1] == "", "the child is not asked to highlight when color is refused"


def test_a_configured_pager_keeps_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAGER", "my-pager --flag")
    monkeypatch.delenv("NO_COLOR", raising=False)

    program, colors = _pager("python")

    assert program == ("my-pager", "--flag"), "the person's pager is the one that reads"
    assert colors is True, "the parent colors its input when the terminal has color"


@_NEEDS_PTY
async def test_the_builtin_pager_scrolls_pages_moves_to_the_ends_and_quits() -> None:
    text = "\n".join(f"print({number})" for number in range(20)) + "\n"
    running = _Running(text)
    try:
        running.wait_shown("1-7/21")
        assert any("print(0)" in row for row in running._grid.standing())

        running.send("j")
        running.wait_shown("2-8/21")
        running.send(" ")
        running.wait_shown("9-15/21")
        assert any("print(8)" in row for row in running._grid.standing())

        running.send("b")
        running.wait_shown("2-8/21")
        running.send("G")
        running.wait_shown("15-21/21")
        assert any("print(19)" in row for row in running._grid.standing())
        running.send("g")
        running.wait_shown("1-7/21")
        running.send("q")
        assert running.wait() == 0
    finally:
        running.close()


@_NEEDS_PTY
async def test_the_builtin_pager_wraps_one_wide_line_into_page_rows() -> None:
    text = "".join(f"{number:03d}|" for number in range(80))
    running = _Running(text, width=20, height=4)
    try:
        running.wait_shown("1-3/16")
        assert any("020|" not in row and "000|" in row for row in running._grid.standing())
        running.send(" ")
        running.wait_shown("4-6/16")
        assert any("020|" in row for row in running._grid.standing())
        running.send("G")
        running.wait_shown("14-16/16")
        running.send("q")
        assert running.wait() == 0
    finally:
        running.close()


@_NEEDS_PTY
async def test_the_builtin_pager_clamps_to_the_end_when_the_screen_grows() -> None:
    text = "\n".join(f"print({number})" for number in range(20)) + "\n"
    running = _Running(text, width=40, height=4)
    try:
        running.wait_shown("1-3/21")
        running.send("G")
        running.wait_shown("19-21/21")
        _resize(running._master, width=40, height=8)
        running.process.send_signal(signal.SIGWINCH)
        running.wait_shown("15-21/21")
        assert any("print(19)" in row for row in running._grid.standing())
        running.send("q")
        assert running.wait() == 0
    finally:
        running.close()


@_NEEDS_PTY
async def test_the_builtin_pager_recolors_on_resize_and_obeys_no_color() -> None:
    text = "\n".join(f"print({number})" for number in range(20)) + "\n"
    running = _Running(text, width=40, height=4)
    try:
        running.wait_shown("1-3/21")
        _resize(running._master, width=40, height=8)
        running.process.send_signal(signal.SIGWINCH)
        running.wait_shown("print(6)")
        running.wait_shown("1-7/21")
        assert "38;5;" in running._raw, "the language is painted by the child"
        running.send("q")
        assert running.wait() == 0
    finally:
        running.close()

    plain = _Running("print(1)\n", width=40, height=4, plain=True)
    try:
        plain.wait_shown("1-2/2")
        assert "38;5;" not in plain._raw, "NO_COLOR leaves the block uncolored"
        plain.send("q")
        assert plain.wait() == 0
    finally:
        plain.close()
