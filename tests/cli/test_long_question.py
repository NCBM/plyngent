"""A question about a block too long for the screen: three answers, and one of them is not an answer.

The pieces are tested where they live — the window in :mod:`tests.cli.test_pager`, the screen of its own in
:mod:`tests.cli.test_terminal`, the menu in :mod:`tests.cli.test_menu`. What only a whole question can say is
the shape they make together: the block is never printed, ``View`` reads it and gives the question back with
the same three answers, and the answer a person finally gives is the one the kernel reads.

So this drives the editor's own ask over a pty, and reads back rows rather than bytes.
"""

from __future__ import annotations

import asyncio

import pytest

from plyngent.cli.line import PromptEditor
from plyngent.cli.menu import POINTER
from plyngent.cli.render import Shown
from plyngent.cli.terminal import Terminal
from plyngent.wire.ask import Agreed, By, Confirmation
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


async def test_a_reading_taken_away_does_not_ask_the_question_again() -> None:
    """A question withdrawn while its text is being read is gone: the reading ends and nothing re-asks it.

    This is the deadline path too — the same verb, taken by whatever stopped waiting — and the fault it
    guards against is a pager that gives the screen back into a question nobody is waiting for any more.
    """
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)

        asking = asyncio.create_task(editor.ask(_asked()))
        await box.settle()
        box.type(UP + ENTER)
        await box.settle()
        assert "echo line 1" in _stood(box), "the block is up, which is when the question is taken away"

        terminal.withdraw()
        answer = await asyncio.wait_for(asking, timeout=PATIENCE)
        await box.settle()

        assert answer == Agreed(accepted=False, by=By.NOBODY), "a reading cut short answered nothing"
        assert not any(row.startswith("echo line") for row in _stood(box)), "and its screen went with it"
        assert "run this script? it is 40 lines [y/n]" not in _stood(box), "the question was not put again"
        await _done(terminal, drawing)


async def test_a_line_wanting_the_cursor_ends_the_reading_the_same_way() -> None:
    """``take_back`` is the other verb that takes a question down, and it ends a reading the same way."""
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)

        asking = asyncio.create_task(editor.ask(_asked()))
        await box.settle()
        box.type(UP + ENTER)
        await box.settle()

        assert terminal.take_back() == "", "there was no line to keep"
        answer = await asyncio.wait_for(asking, timeout=PATIENCE)
        await box.settle()

        assert answer == Agreed(accepted=False, by=By.NOBODY)
        assert not any(row.startswith("echo line") for row in _stood(box))
        await _done(terminal, drawing)


async def test_a_row_written_while_the_text_is_up_lands_above_it_and_the_text_stays() -> None:
    """One screen, two writers: a notice goes above the block, and the block is drawn again under it.

    The hand-over that every final row goes through already erases what the layout drew and draws it again,
    and a pager is a row of that layout. So a turnaround this client writes during a reading needs no verb of
    its own — but the fact that it works is worth one line of a test.
    """
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)

        asking = asyncio.create_task(editor.ask(_asked()))
        await box.settle()
        box.type(UP + ENTER)
        await box.settle()

        await terminal.tell(Shown("a notice from somewhere else", "notice"))
        await box.settle()
        stood = _stood(box)

        assert "a notice from somewhere else" in stood, f"the row was written: {stood}"
        assert "echo line 1" in stood, "and the block is still standing under it"
        assert stood.index("a notice from somewhere else") < stood.index("echo line 1"), "above it, not through it"

        box.type("q")
        await box.settle()
        box.type(ENTER)
        _ = await asyncio.wait_for(asking, timeout=PATIENCE)
        await _done(terminal, drawing)


async def test_view_reads_the_text_and_gives_the_same_question_back() -> None:
    """``View`` is not an answer: after it, the question is the question, with all three answers again."""
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _terminal(box)
        editor = PromptEditor(session="main", screen=terminal)

        asking = asyncio.create_task(editor.ask(_asked()))
        await box.settle()

        box.type(UP + ENTER)
        await box.settle()
        reading = _stood(box)
        assert "echo line 1" in reading, f"the block is on a screen of its own: {reading}"
        assert reading[-1].startswith("lines 1-") and reading[-1].endswith("of 40 — q goes back"), (
            f"and its last row says where in the block it is: {reading[-1]!r}"
        )

        box.type("q")
        await box.settle()
        told = _stood(box)
        assert "run this script? it is 40 lines [y/n]" in told, f"the question came back: {told}"
        assert told.count("run this script? it is 40 lines [y/n]") == 1, "and it stands once, not once per visit"
        assert told[-3:] == ["  Yes", "  View", f"{POINTER} No"], "with every answer it had, the pointer where it stood"

        box.type(ENTER)
        answer = await asyncio.wait_for(asking, timeout=PATIENCE)
        await box.settle()

        assert answer == Agreed(accepted=False, by=By.HUMAN), "the answer the pointer stood on is the one it takes"
        assert not any(row.startswith("echo line") for row in _stood(box)), (
            "and the script is not in the scrollback of the screen it was read over"
        )
        await _done(terminal, drawing)
