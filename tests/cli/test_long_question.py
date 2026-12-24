"""A question about a block too long for the screen: three answers, and one of them is not an answer.

The pieces are tested where they live — the reading in :mod:`tests.cli.test_terminal`, the menu in
:mod:`tests.cli.test_menu`. What only a whole question can say is the shape they make together: the block is
never printed, ``View`` hands the terminal to a pager, and the question comes back with the same three
answers once the pager has given the screen up.

So this drives the editor's own ask over a pty, and reads back rows.
"""

from __future__ import annotations

import asyncio
import re
import shlex
import sys
from pathlib import Path

import pytest

from plyngent.cli.line import PromptEditor
from plyngent.cli.menu import POINTER
from plyngent.cli.render import read_on_its_own
from plyngent.cli.terminal import Terminal, Took
from plyngent.wire.ask import Agreed, By, Confirmation, Selection
from tests.cli.screenbox import SUPPORTED, Screenbox

if SUPPORTED:
    pytestmark = pytest.mark.asyncio
else:  # pragma: no cover - a pty is a POSIX device
    pytestmark = pytest.mark.skip(reason="a pty is a POSIX device; Windows would need a broker for it")

PATIENCE = 10.0
"""How long one question may take before the test calls it a hang."""

WIDTH = 60
"""Wide enough for the whole sentence and each of the three answers on one row."""

HEIGHT = 24
"""Taller than the sentence and the answers, and much shorter than the script they are about."""

DOWN = "\x1b[B"
UP = "\x1b[A"
ENTER = "\r"
SCRIPT = "\n".join(f"echo line {number}" for number in range(1, 41))
"""A script of forty lines: the sentence, then a screen of the text, then the rest of it below."""

CHILD = Path(__file__).with_name("pager_child.py")
"""The pager these tests hand the terminal to: it shows the block and stops (:mod:`tests.cli.pager_child`)."""

SHOWS = f"{shlex.quote(sys.executable)} {shlex.quote(str(CHILD))}"
"""A reading that ends on its own: the block appears and the screen is given straight back."""


class _Held:
    """A reading that is still going when the test says something else, and ends when the test ends it.

    The program it stands for draws nothing, which is the point: what these tests are about is a reading in
    progress, and a pager showing nothing cannot be confused with the rows of a question. A task holds it, so
    nothing here depends on a signal reaching a child process in time.
    """

    def __init__(self) -> None:
        self.started = asyncio.Event()
        """Set once the reading has the terminal."""

    async def __call__(self, program: object, text: object) -> None:
        del program, text
        self.started.set()
        await asyncio.Event().wait()


def _held(monkeypatch: pytest.MonkeyPatch) -> _Held:
    """Put a reading that waits for the test in place of the program, and hand back its starting gun."""
    holding = _Held()
    monkeypatch.setattr(Terminal, "_running", holding)
    return holding


def _pager(monkeypatch: pytest.MonkeyPatch, program: str) -> None:
    """Make the reading be this program, whatever the machine or the suite would have answered."""
    monkeypatch.setenv("PAGER", program)


async def _reading(terminal: Terminal, holding: _Held) -> None:
    """Wait until the reading has the terminal, and refuse to wait for ever."""
    _ = await asyncio.wait_for(holding.started.wait(), timeout=PATIENCE)
    assert terminal.reading(), "the client knows the screen is a program's"


def _asked() -> Confirmation:
    return Confirmation(prompt="run this script?", executable_code=SCRIPT, severity=None, default=None)


def _stood(box: Screenbox) -> list[str]:
    """What is standing on the screen, with the rows that say nothing taken out."""
    return [row for row in box.standing() if row.strip()]


async def _terminal(box: Screenbox) -> tuple[Terminal, asyncio.Task[None]]:
    box.watch()
    terminal = Terminal(box.stream, box.stream, markdown=True, keys=box.keys(), output=box.output())
    drawing = asyncio.create_task(terminal.run())
    await terminal.started()
    await box.settle()
    return terminal, drawing


async def _done(terminal: Terminal, drawing: asyncio.Task[None]) -> None:
    terminal.close()
    _ = await asyncio.gather(drawing, return_exceptions=True)


async def test_long_scope_questions_offer_review_before_any_grant() -> None:
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)
        question = Selection(prompt="run?", options=("Deny", "Allow"), executable_code=_asked().executable_code)
        asking = asyncio.create_task(editor.ask(question))
        await box.settle()
        assert f"{POINTER} View" in _stood(box)
        box.type("\x1b[B" + ENTER)
        await box.settle()
        box.type(ENTER)
        assert getattr(await asyncio.wait_for(asking, timeout=PATIENCE), "value", None) == "Deny"
        await _done(terminal, drawing)


async def test_a_block_past_the_screen_is_a_sentence_and_three_answers_and_no_text() -> None:
    """The point of the shape: the script is longer than the screen, so the question stands on its own."""
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)

        asking = asyncio.create_task(editor.ask(_asked()))
        await box.settle()
        stood = _stood(box)

        assert "run this script? it is 40 lines [y/n]" in stood, f"the sentence says how much text it is: {stood}"
        assert stood[-3:] == ["  Yes", "  View", f"{POINTER} No"], (
            "and the three answers stand under it, the pointer on the answer this question suggests"
        )
        assert not any(row.startswith("echo line") for row in stood), "no line of the script was printed"

        terminal.take_back()
        _ = await asyncio.gather(asking, return_exceptions=True)
        await _done(terminal, drawing)


async def test_a_narrow_screen_pages_a_single_wide_line() -> None:
    with Screenbox(width=40, height=14) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)
        question = Confirmation(prompt="run?", executable_code="界" * 300, severity=None, default=None)
        asking = asyncio.create_task(editor.ask(question))
        await box.settle()
        assert "run? it takes 16 rows [y/n]" in _stood(box)
        box.type(ENTER)
        assert await asyncio.wait_for(asking, timeout=PATIENCE) == Agreed(accepted=False, by=By.HUMAN)
        await _done(terminal, drawing)


async def test_one_command_line_past_the_screen_is_read_on_its_own_too() -> None:
    """The block is rows a person scrolls past, so one line wider than the screen is a screenful."""
    long_line = "echo " + " ".join(f"argument{number:03d}" for number in range(200))
    asking = Confirmation(prompt="run this?", executable_code=long_line, severity=None, default=None)
    assert read_on_its_own(asking), "sixty screenfuls of one line is not a sentence to read under"
    short = Confirmation(prompt="run this?", executable_code="echo hi", severity=None, default=None)
    assert read_on_its_own(short) is False


@pytest.mark.parametrize("plain", [False, True])
async def test_the_pager_receives_the_program_with_its_colors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plain: bool
) -> None:
    captured = tmp_path / "input"
    script = "import sys,pathlib;pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())"
    _pager(monkeypatch, shlex.join([sys.executable, "-c", script, str(captured)]))
    monkeypatch.setenv("NO_COLOR", "1" if plain else "")
    body = "def greeting():\n    return '你好'\n\n"
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        box.watch()
        terminal = Terminal(box.stream, box.stream, color=True, keys=box.keys(), output=box.output())
        drawing = asyncio.create_task(terminal.run())
        await terminal.started()
        try:
            assert await terminal.view(text=body, language="python") == Took.SAID
            data = captured.read_bytes()
            assert (b"\x1b[" in data) is not plain
            assert re.sub(rb"\x1b\[[0-9;]*m", b"", data) == body.encode()
        finally:
            await _done(terminal, drawing)


async def test_a_pager_that_cannot_start_still_shows_the_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reading that never happened is the block written out, and the question is still the question."""
    _pager(monkeypatch, "/nonexistent/pager-for-this-test")
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)
        asking = asyncio.create_task(editor.ask(_asked()))
        await box.settle()
        box.type(UP + ENTER)
        await box.settle()
        told = _stood(box)
        assert "echo line 40" in told, f"the block is on the screen either way: {told}"
        assert told.count("run this script? it is 40 lines [y/n]") == 1, "and the question stands once"
        box.type(DOWN + ENTER)
        assert await asyncio.wait_for(asking, timeout=PATIENCE) == Agreed(accepted=False, by=By.HUMAN)
        await _done(terminal, drawing)


async def test_withdrawal_reclaims_the_terminal_when_the_pager_ignores_term(monkeypatch: pytest.MonkeyPatch) -> None:
    script = (
        "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print('pager ready',flush=True);time.sleep(15)"
    )
    _pager(monkeypatch, f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}")
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)
        asking = asyncio.create_task(editor.ask(_asked()))
        await box.settle()
        box.type(UP + ENTER)
        async with asyncio.timeout(PATIENCE):
            while "pager ready" not in "\n".join(_stood(box)):
                await box.settle()
        terminal.withdraw()
        assert await asyncio.wait_for(asking, timeout=3) == Agreed(accepted=False, by=By.NOBODY)
        await box.settle()
        assert _stood(box).count("run this script? it is 40 lines [y/n]") == 1
        await _done(terminal, drawing)


async def test_a_reading_taken_away_does_not_ask_the_question_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """A question withdrawn while its text is being read is gone: the reading ends and nothing re-asks it.

    This is the deadline path too — the same verb, taken by whatever stopped waiting — and the fault it
    guards against is a pager left holding a screen nobody is waiting for any more.
    """
    holding = _held(monkeypatch)
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)

        asking = asyncio.create_task(editor.ask(_asked()))
        await box.settle()
        box.type(UP + ENTER)
        await _reading(terminal, holding)
        assert not asking.done(), "the reading is going, which is when the question is taken away"

        terminal.withdraw()
        answer = await asyncio.wait_for(asking, timeout=PATIENCE)
        await box.settle()

        assert answer == Agreed(accepted=False, by=By.NOBODY), "a reading cut short answered nothing"
        assert _stood(box).count("run this script? it is 40 lines [y/n]") == 1, (
            "the question stands once: the one that was answered with View"
        )
        await _done(terminal, drawing)


async def test_the_stop_key_at_a_reading_tells_the_kernel_and_ends_the_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A block being read is not a question, so there is nothing to answer before the turn may stop.

    The press is the whole of what it says: the kernel is told at once and the screen comes back. What it
    may not be is a stop left behind for the next question, which is a turn stopped later by nobody.
    """
    holding = _held(monkeypatch)
    told: list[str] = []
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        terminal.on_stop = lambda: told.append("now")

        reading = asyncio.create_task(terminal.view(text=SCRIPT))
        await _reading(terminal, holding)
        box.type("\x07")
        took = await asyncio.wait_for(reading, timeout=PATIENCE)

    assert took is Took.CANCELLED, "the reading came down with the rest of what the press ended"
    assert told == ["now"], "and the kernel heard it at the press, with no question to wait behind"
    await _done(terminal, drawing)


async def test_a_line_wanting_the_cursor_ends_the_reading_the_same_way(monkeypatch: pytest.MonkeyPatch) -> None:
    """``take_back`` is the other verb that takes a question down, and it ends a reading the same way."""
    holding = _held(monkeypatch)
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)

        asking = asyncio.create_task(editor.ask(_asked()))
        await box.settle()
        box.type(UP + ENTER)
        await _reading(terminal, holding)
        assert not asking.done(), "the reading is going"

        assert terminal.take_back() == "", "there was no line to keep"
        answer = await asyncio.wait_for(asking, timeout=PATIENCE)
        await box.settle()

        assert answer == Agreed(accepted=False, by=By.NOBODY)
        assert _stood(box).count("run this script? it is 40 lines [y/n]") == 1, "the question stands once"
        await _done(terminal, drawing)


async def test_view_reads_the_text_and_gives_the_same_question_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """``View`` is not an answer: after it, the question is the question, with all three answers again."""
    _pager(monkeypatch, SHOWS)
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)

        asking = asyncio.create_task(editor.ask(_asked()))
        await box.settle()

        box.type(UP + ENTER)
        await box.settle()
        told = _stood(box)

        assert "run this script? it is 40 lines [y/n]" in told, f"the question came back: {told}"
        assert told.count("run this script? it is 40 lines [y/n]") == 1, "and it stands once, not once per visit"
        assert told[-3:] == ["  Yes", f"{POINTER} View", "  No"]
        box.type(ENTER)
        await box.settle()
        assert not asking.done()
        box.type(DOWN + ENTER)
        answer = await asyncio.wait_for(asking, timeout=PATIENCE)
        await box.settle()

        assert answer == Agreed(accepted=False, by=By.HUMAN), "the answer the pointer stood on is the one it takes"
        await _done(terminal, drawing)
