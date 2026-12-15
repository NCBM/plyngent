"""The prompt on a terminal: what a question may take, and what taking it back leaves behind.

A client that puts its questions in two places has to be able to call one of them off. The claim here is
that the prompt comes down through prompt_toolkit's *own* exit — so the row it drew is finished by the
library that drew it — and that it comes back as the answer a question gets when nobody was there, which
the caller that asked elsewhere throws away.

The keys come from a pipe and the screen is prompt_toolkit's own plain-text output: a terminal is held up
to a terminal without one, and the waits are bounded like every other wait in this tree.
"""

from __future__ import annotations

import asyncio
import io
from typing import TYPE_CHECKING

from prompt_toolkit.input import create_pipe_input

from plyngent.cli.line import PromptEditor, Steered, Typed
from plyngent.cli.terminal import Took
from plyngent.wire.ask import Agreed, By, Confirmation, FreeText, Picked, Selection
from tests.cli.console import console

if TYPE_CHECKING:
    from collections.abc import Callable

    from prompt_toolkit.input import PipeInput

PATIENCE = 10.0
"""How long one read of the prompt may take before this test calls it a hang."""


def _editor(keys: PipeInput, screen: io.StringIO) -> PromptEditor:
    """A prompt over this pipe, drawing into this buffer, under a name the drawing shows."""
    return PromptEditor(session="work", screen=console(keys, screen))


async def _until(ready: Callable[[], bool]) -> None:
    """Wait until the prompt has drawn what this test is waiting for, and refuse to wait forever."""
    deadline = asyncio.get_running_loop().time() + PATIENCE
    while not ready():
        if asyncio.get_running_loop().time() > deadline:
            msg = "the prompt never drew what this test was waiting to see"
            raise AssertionError(msg)
        await asyncio.sleep(0.01)


async def test_a_question_answered_elsewhere_comes_down_as_one_nobody_answered() -> None:
    """The row the prompt drew is finished by the library, and the answer is the one its caller discards."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        editor = _editor(keys, screen)
        asking = asyncio.create_task(editor.ask(Confirmation(id=5, prompt="write it?", timeout=600.0)))
        await _until(lambda: "write it?" in screen.getvalue())

        editor.let_go()

        answer = await asyncio.wait_for(asking, timeout=PATIENCE)

    assert answer == Agreed(id=5, accepted=False, by=By.NOBODY), (
        "a question taken back is not a question that was allowed, whatever its level"
    )


async def test_a_question_about_code_shows_the_code_above_the_prompt() -> None:
    """The block goes to the same stream the prompt draws on, before the prompt is drawn on it."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        editor = _editor(keys, screen)
        asking = asyncio.create_task(editor.ask(Confirmation(prompt="run this?", executable_code="print(1)\n")))
        await _until(lambda: "print(1)" in screen.getvalue())

        keys.send_text("n\r")

        answer = await asyncio.wait_for(asking, timeout=PATIENCE)

    assert answer == Agreed(accepted=False, by=By.HUMAN)
    assert "  print(1)" in screen.getvalue()


async def test_a_line_being_typed_is_not_a_question_and_is_not_taken_back() -> None:
    """A person typing is a person who is here: only a question is ever called off."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        editor = _editor(keys, screen)
        reading = asyncio.create_task(editor.read_line())
        await _until(lambda: "[work]" in screen.getvalue())

        editor.let_go()
        keys.send_text("hello\r")

        assert await asyncio.wait_for(reading, timeout=PATIENCE) == Typed("hello"), (
            "the line went on being read, and what was typed is what came back"
        )


async def test_the_key_that_steers_sends_the_line_as_one_meant_for_the_turn() -> None:
    """Ctrl+T sends the line, and sends it as the one thing it is not by default: a steer.

    Enter and Ctrl+T both end the line; which key it was is what the loop reads, because a message typed
    during a turn waits for it to end while a steer joins it.
    """
    screen = io.StringIO()
    with create_pipe_input() as keys:
        editor = _editor(keys, screen)
        reading = asyncio.create_task(editor.read_line())
        await _until(lambda: "[work]" in screen.getvalue())

        keys.send_text("go on\x14")

        assert await asyncio.wait_for(reading, timeout=PATIENCE) == Steered("go on"), (
            "the line came back as one to hand to the turn that is running"
        )


async def test_taking_back_a_prompt_that_is_not_there_is_not_an_error() -> None:
    """A client calls this off on a question it has just answered, so the quiet case has to be quiet."""
    with create_pipe_input() as keys:
        editor = _editor(keys, io.StringIO())

        editor.let_go()
        editor.let_go()


async def test_a_menu_answered_elsewhere_comes_down_the_way_a_prompt_does() -> None:
    """A choice is a second application, and ``let_go`` has to take down the one that is up.

    The prompt's own exit does nothing to a menu, so a deadline or a press from elsewhere would leave
    the choice standing and the question never settled at all — the wait would never come back.
    """
    screen = io.StringIO()
    with create_pipe_input() as keys:
        editor = _editor(keys, screen)
        asking = asyncio.create_task(editor.ask(Selection(id=7, prompt="which one?", options=("a", "b"))))
        await _until(lambda: "which one?" in screen.getvalue())

        editor.let_go()

        answer = await asyncio.wait_for(asking, timeout=PATIENCE)

    assert answer == Picked(id=7, by=By.NOBODY, value=None, values=()), (
        "a choice taken back is nobody's pick, and it is still an answer to this question"
    )


async def test_a_question_shuts_the_line_until_it_is_answered() -> None:
    """The next read waits on the question — a wait, because a read that asked again would never yield."""
    with create_pipe_input() as keys:
        editor = _editor(keys, io.StringIO())
        asking = asyncio.create_task(editor.ask(FreeText(prompt="which id?")))
        await _until(lambda: editor._wanted == 1)

        assert not editor._free.is_set(), "a question has the cursor, so the line waits for the answer"

        keys.send_text("m-one\r")
        _ = await asyncio.wait_for(asking, timeout=PATIENCE)

        assert editor._free.is_set(), "the answer is in, so the line may draw again"


async def test_the_line_after_a_question_says_which_conversation_it_is_again() -> None:
    """A question writes its own sentence over the prompt, and the line that follows takes it back."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        editor = _editor(keys, screen)
        asking = asyncio.create_task(editor.ask(FreeText(prompt="which id?")))
        await _until(lambda: "which id?" in screen.getvalue())
        keys.send_text("m-one\r")
        _ = await asyncio.wait_for(asking, timeout=PATIENCE)

        drawn = len(screen.getvalue())
        reading = asyncio.create_task(editor.read_line())
        await asyncio.sleep(0.05)

        assert "[work]" in screen.getvalue()[drawn:], "the line is this conversation's, and not the question"

        keys.send_text("hello\r")
        assert await asyncio.wait_for(reading, timeout=PATIENCE) == Typed("hello")


async def test_a_menu_is_answered_by_moving_the_pointer_not_by_typing_it() -> None:
    """A selection over this editor is the menu, so an arrow and an enter answer it — nothing is typed."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        editor = _editor(keys, screen)
        asking = asyncio.create_task(editor.ask(Selection(prompt="which model?", options=("gpt-4", "claude"))))
        await _until(lambda: "claude" in screen.getvalue())

        keys.send_text("\x1b[B\r")
        answer = await asyncio.wait_for(asking, timeout=PATIENCE)

    assert answer == Picked(value="claude", by=By.HUMAN), "the second choice, taken by the arrow and the enter"


async def test_a_row_of_a_menu_can_be_written_on_and_comes_back_with_the_pick() -> None:
    """The highlighted row carries the cursor, so an answer to a menu is the row and what was typed on it."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        editor = _editor(keys, screen)
        asking = asyncio.create_task(editor.ask(Selection(prompt="which model?", options=("gpt-4", "claude"))))
        await _until(lambda: "claude" in screen.getvalue())

        keys.send_text("\x1b[B and cheap\r")
        answer = await asyncio.wait_for(asking, timeout=PATIENCE)

    assert answer == Picked(value="claude", wrote=" and cheap", by=By.HUMAN), (
        "the option is the word somebody offered, and the tail is what the person typed after it"
    )


async def test_the_row_with_no_label_answers_what_nobody_offered() -> None:
    """A menu ends with a row of no label: writing there answers the question with no option at all."""
    screen = io.StringIO()
    with create_pipe_input() as keys:
        editor = _editor(keys, screen)
        asking = asyncio.create_task(editor.ask(Selection(prompt="which model?", options=("gpt-4", "claude"))))
        await _until(lambda: "claude" in screen.getvalue())

        keys.send_text("\x1b[B\x1b[Blocal-one\r")
        answer = await asyncio.wait_for(asking, timeout=PATIENCE)

    assert answer == Picked(wrote="local-one", by=By.HUMAN), (
        "two rows were offered, so the third is the slot, and what is written there is the whole answer"
    )


async def test_a_stop_key_with_nothing_standing_is_told_now_and_kept_for_nothing() -> None:
    """Between two questions a stop key stops the turn there and then, and leaves nothing behind it.

    What is kept for later is spent on the next question somebody answers, so a press kept here is a
    turn stopped several questions after the key that asked for it — by nobody.
    """
    screen = io.StringIO()
    told: list[str] = []
    with create_pipe_input() as keys:
        terminal = console(keys, screen)
        terminal.on_stop = lambda: told.append("now")
        reading = asyncio.create_task(terminal.read(message="say something"))
        await _until(lambda: "say something" in screen.getvalue())
        keys.send_text("hello\r")
        assert await asyncio.wait_for(reading, timeout=PATIENCE) == (Took.SAID, "hello")

        keys.send_text("\x07")
        await asyncio.sleep(0.05)

    assert told == ["now"], "nothing is standing, so the kernel is the one told, at the press"
    assert terminal.stopped() is False, "and the next question has no stop to inherit from this one"


async def test_a_stop_key_at_a_question_is_carried_by_that_answer_and_taken_once() -> None:
    """A question is the one thing that has to be answered before a turn may stop, so the press waits."""
    screen = io.StringIO()
    told: list[str] = []
    with create_pipe_input() as keys:
        terminal = console(keys, screen)
        terminal.on_stop = lambda: told.append("now")
        asking = asyncio.create_task(terminal.read(message="write it?", answering=True))
        await _until(lambda: "write it?" in screen.getvalue())

        keys.send_text("\x07")
        took, _ = await asyncio.wait_for(asking, timeout=PATIENCE)

    assert took is Took.CANCELLED, "the press answers the question the way an interruption would"
    assert told == [], "and the stop travels with that answer rather than ahead of it"
    assert terminal.stopped() is True, "what the caller reads on the way out of the question it answered"
    assert terminal.stopped() is False, "and one answer takes it once"
