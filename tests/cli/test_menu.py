"""What a menu answers: which row the arrows and the enter land on, and what was written on it.

The keys come from a pipe and the screen is prompt_toolkit's own plain-text output, the same way the line
editor's tests hold a terminal up to the prompt: what a person would see and press is here, and the waits
are bounded like every other wait in this tree. What a menu is answerable for is the row Enter took, the
rows Tab checked, and the text typed after them — so those are what these check.

There is no menu *application* to drive any more: a terminal has one application for the whole run, and a
menu is three kinds of row in it (:class:`plyngent.cli.terminal.Terminal`). What these tests hold up to it
is therefore the console, with a pipe for its input and a buffer for its screen.
"""

from __future__ import annotations

import asyncio
import io
from typing import TYPE_CHECKING

from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output.plain_text import PlainTextOutput

from plyngent.cli.menu import Choice
from plyngent.cli.terminal import Terminal, Took

if TYPE_CHECKING:
    from prompt_toolkit.input import PipeInput

PATIENCE = 10.0
"""How long one menu may take before this test calls it a hang."""

DOWN = "\x1b[B"
UP = "\x1b[A"
ENTER = "\r"
TAB = "\t"
BACKSPACE = "\x7f"


async def _picked(
    keys: PipeInput,
    screen: io.StringIO,
    presses: str,
    *,
    options: tuple[str, ...],
    multiple: bool,
    default: str | None = None,
) -> Choice | None:
    """Put one menu up on a console over the pipe, send the presses, and come back with what it answered."""
    terminal = Terminal(
        io.StringIO(),
        io.StringIO(),
        markdown=False,
        keys=keys,
        output=PlainTextOutput(screen),
    )
    drawing = asyncio.create_task(terminal.run())
    await terminal.started()
    try:
        asked = asyncio.create_task(
            terminal.choose(question="which?", options=options, multiple=multiple, default=default)
        )
        await asyncio.sleep(0.05)
        keys.send_text(presses)
        took, picked = await asyncio.wait_for(asked, timeout=PATIENCE)
    finally:
        terminal.close()
        _ = await asyncio.gather(drawing, return_exceptions=True)
    return picked if took == Took.SAID else None


async def test_enter_takes_the_highlighted_choice() -> None:
    """Arrow down once from the first choice, and enter takes the second."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        answer = await _picked(keys, screen, DOWN + ENTER, options=("a", "b", "c"), multiple=False)

    assert answer == Choice(value="b")


async def test_the_pointer_wraps_at_the_end() -> None:
    """Up from the first choice passes the row for writing and lands on the last choice: the rows are a ring."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        answer = await _picked(keys, screen, UP + UP + ENTER, options=("a", "b", "c"), multiple=False)

    assert answer == Choice(value="c"), "up from the first is the row for writing, and up again is the last"


async def test_a_default_is_where_the_pointer_starts() -> None:
    """A suggested choice is chosen before a key is pressed, and enter takes it as it stands."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        answer = await _picked(keys, screen, ENTER, options=("a", "b", "c"), multiple=False, default="b")

    assert answer == Choice(value="b")


async def test_what_is_typed_on_a_row_is_written_after_the_choice() -> None:
    """The highlighted row is where a person writes, so the answer is that choice and that tail."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        answer = await _picked(keys, screen, "x" + ENTER, options=("a", "b"), multiple=False, default="b")

    assert answer == Choice(value="b", wrote="x"), "the option is fixed and what is typed comes after it"


async def test_the_last_row_answers_what_nobody_offered() -> None:
    """A menu ends with a row of no label: what is written there is the whole answer, and no option."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        answer = await _picked(keys, screen, DOWN + DOWN + "own" + ENTER, options=("a", "b"), multiple=False)

    assert answer == Choice(wrote="own"), "two rows offered, so the third is the slot for writing one"


async def test_a_tail_is_kept_while_the_list_is_up() -> None:
    """Moving away from a row and back finds what was written on it, and backspace takes the last one."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        answer = await _picked(keys, screen, "xy" + BACKSPACE + DOWN + UP + ENTER, options=("a", "b"), multiple=False)

    assert answer == Choice(value="a", wrote="x"), "the tail belonged to the row it was written on"


async def test_a_menu_that_takes_several_checks_them_with_tab() -> None:
    """Tab checks the highlighted row and enter submits all of them, in the order they are listed."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        answer = await _picked(keys, screen, TAB + DOWN + DOWN + TAB + ENTER, options=("a", "b", "c"), multiple=True)

    assert answer == Choice(values=("a", "c")), "first and last were checked"


async def test_a_checked_choice_is_unchecked_by_another_tab() -> None:
    """Tab is a toggle, so a mistake costs a second press and not a cancelled menu."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        answer = await _picked(keys, screen, TAB + TAB + DOWN + TAB + ENTER, options=("a", "b"), multiple=True)

    assert answer == Choice(values=("b",)), "the first was checked and unchecked again"


async def test_a_space_is_a_letter_and_the_slot_answers_beside_the_checked_rows() -> None:
    """The space bar writes, so checking moved to Tab, and the last row's text comes back with the picks."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        answer = await _picked(
            keys,
            screen,
            TAB + DOWN + DOWN + "two a" + ENTER,
            options=("a", "b"),
            multiple=True,
        )

    assert answer == Choice(values=("a",), wrote="two a"), (
        "the space is part of what was written, and only a pick is a pick"
    )


async def test_ctrl_c_leaves_with_no_answer() -> None:
    """A menu left without a pick answers nothing, which every caller reads as a cancelled question."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        answer = await _picked(keys, screen, "\x03", options=("a", "b"), multiple=False)

    assert answer is None
