"""What a stream of events looks like as the lines and the block a person reads.

:func:`~plyngent.cli.render.render` is a pure function of one event; the fold is not, because "is this a
line yet" is a question about what has already reached the screen. So it is tested for what it is: a
small machine that is handed events in order, and asked what went out between them.

The two lanes are the two halves of it. A lane that cannot move its cursor reads **lines** — a fragment
waits for a newline, and a tail is committed by whatever goes on the screen next. A terminal reads
**markdown** — a block is cut at a blank line, rendered once, and the block still being written is handed
over as the block the screen draws again in place.

The last section is about the screen, and it is where the inputs that once said an answer twice are kept.
A fold's own answer is not a screen: an answer can be laid out once and drawn twice, and it can be laid
out twice and drawn once. So those cases are played through a real terminal into
:mod:`tests.cli.screenbox`, and what is asserted is the rows a person is left with — an answer on the
screen once, in the order it was written.

The second half of a streamed answer is what the model *thought*, and it is the third question this machine
is asked: whether it draws one, in the region that is taken back, or keeps it as a block. The two settings
that keep nothing are asserted for the screen they leave behind, because a frame is what "no row of it is on
the screen" is a claim about.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest

from plyngent.cli import markdown
from plyngent.cli.render import THOUGHT_ROWS, Fold, Painted, Shown, Stage, Thoughts
from plyngent.cli.terminal import Terminal
from plyngent.wire.event import (
    AnyEvent,
    AssistantDelta,
    AssistantText,
    AssistantThought,
    Batch,
    ToolCalled,
    ToolReturned,
    TurnFinished,
)
from tests.cli.screenbox import SUPPORTED, Screenbox

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterable

TERMINAL = pytest.mark.skipif(not SUPPORTED, reason="a pty is a POSIX device; Windows would need a broker for it")
"""The screens below are drawn on a pty, because a pty is what a region is drawn on."""

WIDTH = 20
"""How wide those screens are: narrow enough that one paragraph of an answer is more than one row."""

HEIGHT = 24
"""How tall they are: a screen, and the depth at which the region starts dropping its front."""


def _delta(text: str, *, turn: int = 1, session: str = "main") -> AssistantDelta:
    """One fragment of a turn's answer, as the kernel says it."""
    return AssistantDelta(session=session, turn=turn, text=text)


def _thought(text: str, *, turn: int = 1, session: str = "main") -> AssistantThought:
    """One fragment of what a turn's model thought, as the kernel says it."""
    return AssistantThought(session=session, turn=turn, text=text)


def _said(text: str, *, turn: int = 1, session: str = "main") -> AssistantText:
    """The whole message the fragments add up to, which the kernel says after them."""
    return AssistantText(session=session, turn=turn, text=text)


def _tool(call: str = "call-1", *, turn: int = 1, session: str = "main") -> ToolCalled:
    """One call the model asked for, as the kernel says it: an event that is not a fragment."""
    return ToolCalled(session=session, turn=turn, call=call, tool="execute")


_BULLETS = (
    "here is where it stands:\n\n"
    " • HEAD: the newest commit\n\n"
    " • the tree: nothing untracked\n\n"
    "the first question, answered in a paragraph of its own\n\n"
    "and the last one, which is a question right back\n"
)

_ARRIVING = (
    "here is where it stands:\n\n",
    " ",
    "• HEAD: the newest commit\n\n ",
    "• the tree: nothing untracked\n\n",
    "the first question, answered in a paragraph of its own\n\n",
    "and the last one, which is a question right back\n",
)
"""The same text as it reaches a screen: the space in front of a bullet is a fragment of its own.

A stream does not split its text where markdown does. It hands over what it has when it has it, so a line
that is about to be indented arrives as the indentation first.
"""


def test_a_line_goes_out_when_it_is_whole_and_not_before() -> None:
    fold = Fold()

    assert fold.push(_delta("half a ")).lines == (), "a fragment is not a line: there is no newline in it"
    assert fold.push(_delta("")).lines == (), "an empty fragment says nothing at all"
    assert fold.push(_delta("sentence")).lines == ()
    assert fold.push(_delta("\nnext")).lines == (Shown("half a sentence", "assistant"),), (
        "the line is the fragments added up, and it goes out the moment the newline arrives"
    )


def test_a_lane_with_no_cursor_never_has_a_window() -> None:
    """Nothing on a stream can be taken back, so a fragment that is not a line is not on the screen either."""
    fold = Fold()

    assert fold.push(_delta("half a sentence")).window == ()


def test_the_message_the_fragments_add_up_to_is_not_said_twice() -> None:
    fold = Fold()

    _ = fold.push(_delta("said once\n"))

    assert fold.push(_said("said once\n")).lines == (), (
        "the fragments already were the lines, so the whole message is dropped, not printed again"
    )


def test_a_tail_nobody_finished_is_committed_by_the_next_line_on_the_screen() -> None:
    fold = Fold()

    _ = fold.push(_delta("half a sentence"))

    assert fold.push(TurnFinished(turn=1, reason="")).lines == (
        Shown("half a sentence", "assistant"),
        Shown("Turn 1 finished", "notice"),
    ), "the unclosed tail is a line of its own, and nothing is left unsaid behind the turn"


def test_a_second_turn_is_read_after_the_first_one_streamed() -> None:
    fold = Fold()

    _ = fold.push(_delta("one"))
    _ = fold.push(_said("one"))

    assert fold.push(_said("two", turn=2)).lines == (Shown("two", "assistant"),), (
        "only the message that is the whole of what was already said is dropped, and that is per turn"
    )


def test_a_batch_is_folded_the_way_its_items_would_have_been() -> None:
    fold = Fold()

    assert fold.push(Batch(items=(_delta("one\n"), _delta("two")))).lines == (Shown("one", "assistant"),), (
        "coalescing is a transport fact: a fragment in a batch is held exactly like one on its own"
    )


def test_the_pieces_of_one_answer_in_a_batch_are_laid_out_as_one_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """A batch is what a client that fell behind is sent, so reading one may not cost one layout per piece.

    The rows are the same either way — a batch is a transport fact — and what must differ is the *work*:
    a hundred layouts of a growing block is what made the client fall behind in the first place.
    """
    laid: list[int] = []
    original = markdown.runs

    def counted(block: str, *, width: int) -> tuple[markdown.Row, ...]:
        laid.append(len(block))
        return original(block, width=width)

    monkeypatch.setattr(markdown, "runs", counted)
    pieces = tuple(_delta(f"part{number} ") for number in range(40))

    batched = Fold(markdown=True).push(Batch(items=pieces), width=200)
    layouts_in_one = len(laid)
    laid.clear()

    separate = Fold(markdown=True)
    drawn = Painted()
    for one in pieces:
        drawn = separate.push(one, width=200)

    assert batched.window == drawn.window, "one block, and the same rows as the pieces laid out one at a time"
    assert layouts_in_one == 1, "one block laid out once, whatever it was carried in"
    assert len(laid) == len(pieces), "where the same pieces one at a time cost a layout each"


def test_an_answer_is_kept_with_its_runs_and_a_thought_is_not() -> None:
    """A thought is the model's working, drawn in a strip that is replaced on every frame.

    So it is written in one colour, and the document underneath it — the answer — is the one written with
    the structure a model spent its answer making.
    """
    answered = Fold(markdown=True).push(_delta("a **bold** word and `code`"))
    thought = Fold(markdown=True).push(_thought("a **bold** word and `code`"))

    assert [row.spans for row in answered.window] == [
        (("", "a "), ("bold", "bold"), ("", " word and "), ("bold ansicyan", "code"))
    ], "the answer's runs are the ones rich laid it out with"
    assert all(not row.spans for row in thought.window), "and a thought is its role, in every row of it"


def test_a_line_from_another_session_is_named_like_every_line_of_that_session() -> None:
    fold = Fold()

    assert fold.push(_delta("here\n", session="other"), focus="main").lines == (Shown("[other] here", "assistant"),)


def test_a_block_that_closed_is_final_and_the_one_being_written_is_the_window() -> None:
    fold = Fold(markdown=True)

    started = fold.push(_delta("a paragraph\n"))
    assert started.lines == (), "nothing is final while the block it is in is still open"
    assert started.window == (Shown("a paragraph", "assistant"),), "but a person reads it all the same"

    closed = fold.push(_delta("\nand a second"))
    assert closed.lines == (Shown("a paragraph", "assistant"),), "the blank line is what settles a block"
    assert closed.window == (Shown("and a second", "assistant"),), "the next block is the new window"


def test_a_fragment_the_screen_is_not_drawing_is_gathered_and_not_laid_out() -> None:
    """A frame nobody draws leaves the block standing where the last one drew it.

    Laying a block out costs what the block is long and not what the fragment was, and a stream is
    hundreds of fragments a second — so the text of the ones between two frames waits for the frame that
    is drawn, which lays out all of it. Nothing may be dropped on the way: what a person reads next is the
    whole of what was said, not the part of it that arrived after the last frame.
    """
    fold = Fold(markdown=True)

    drawn = fold.push(_delta("first "), width=80)
    waiting = fold.push(_delta("second"), width=80, draw=False)

    assert waiting.window == drawn.window, "the block is where it stands, and the frame draws nothing again"
    later = fold.push(_delta(" third"), width=80)
    assert later.window == (Shown("first second third", "assistant"),), (
        "and the frame that is drawn lays out everything that arrived in between"
    )


def test_a_thought_the_screen_is_not_drawing_is_drawn_whole_by_the_next_frame() -> None:
    fold = Fold(markdown=True)

    drawn = fold.push(_thought("thinking "), width=80)
    waiting = fold.push(_thought("about it"), width=80, draw=False)

    assert waiting.window == drawn.window, "a thought the region is not drawing is not drawn anywhere else"
    later = fold.push(_thought(" still"), width=80)
    assert later.window[-1] == Shown("thinking about it still", "thought"), "and its text was not lost"


def test_a_row_that_is_final_does_not_wait_for_the_screen_to_be_ready() -> None:
    """A call is a row of its own, and a frame that is not drawn is about the block being written only.

    Laying one row out costs one row, and a person watching a run sees a call when it happened — so what a
    fragment held back did not hold back is the block it was in, which becomes final as it always did.
    """
    fold = Fold(markdown=True)

    _ = fold.push(_delta("half a sentence"), width=80)
    quiet = fold.push(_delta(" and more"), width=80, draw=False)

    assert quiet.lines == (), "a fragment is not a row, so it settles nothing"
    assert fold.push(_tool()).lines == (
        Shown("half a sentence and more", "assistant"),
        Shown("Calling execute", "tool"),
    ), "the block the call interrupted became final, and the call is written under it"


def test_the_message_the_fragments_add_up_to_is_not_said_twice_on_a_screen_either() -> None:
    fold = Fold(markdown=True)

    _ = fold.push(_delta("said once"))
    drawn = fold.push(_said("said once"))

    assert drawn.lines == (Shown("said once", "assistant"),), "the block became final when the turn said it"
    assert drawn.window == (), "and the answer is on the screen once, not once per event"


def test_a_message_that_arrived_whole_is_laid_out_as_the_blocks_it_is() -> None:
    """No fragment came before it, so nothing of it is on the screen yet and the whole of it is laid out.

    A block whose markdown only makes sense whole — a list, a fence, a table — is therefore right on the
    screen a person is left with.
    """
    fold = Fold(markdown=True)

    drawn = fold.push(_said("- one\n- two\n- three\n"))

    assert drawn.lines == (
        Shown(" • one", "assistant"),
        Shown(" • two", "assistant"),
        Shown(" • three", "assistant"),
    ), "the message is the answer, laid out whole"
    assert drawn.window == (), "and nothing of it is left standing as a window"


def test_two_blocks_are_set_apart_the_way_the_blank_line_between_them_was() -> None:
    fold = Fold(markdown=True)

    drawn = fold.push(_delta("first\n\nsecond\n\n"), width=60)

    assert drawn.lines == (
        Shown("first", "assistant"),
        Shown("", "assistant"),
        Shown("second", "assistant"),
    ), "each block is rendered on its own, so the blank line between them is written here"


def test_a_paragraph_already_on_the_screen_is_not_laid_out_again() -> None:
    """The bug this catches: a two-paragraph answer read as four.

    A block is final the moment a blank line closes it, and a terminal cannot take it back. So the whole
    message that ends a streamed answer is not a fresh layout of the answer — it is the same text once more,
    and what is already there is left alone.
    """
    fold = Fold(markdown=True)

    first = fold.push(_delta("first para\n\nsecond para"), width=80)
    assert first.lines == (Shown("first para", "assistant"),), "the paragraph below the blank line is final"
    drawn = fold.push(_said("first para\n\nsecond para"), width=80)

    assert drawn.lines == (Shown("", "assistant"), Shown("second para", "assistant")), (
        "the message writes the block still being held, and never the paragraph already on the screen"
    )
    assert drawn.window == (), "and the answer is final, once"


def test_the_front_of_a_message_already_on_the_screen_survives_a_prompt() -> None:
    """A prompt draws its own row where the block stood, and the paragraphs above it are still final.

    ``disown`` drops what is *being held*, and what was already written stays written: the block the prompt
    interrupted is then not reachable at all, so the message that ends the answer writes nothing — and,
    above all, does not put the first paragraph on the screen a second time.
    """
    fold = Fold(markdown=True)

    _ = fold.push(_delta("first para\n\nsecond para"), width=80)
    fold.disown()
    drawn = fold.push(_said("first para\n\nsecond para"), width=80)

    assert drawn.lines == (), (
        "the text the prompt took away is not written again below it, and the front above it is not either"
    )


def test_the_width_a_block_is_laid_out_for_is_the_width_it_is_given() -> None:
    narrow = Fold(markdown=True).push(_delta("one two three four five"), width=12).window
    wide = Fold(markdown=True).push(_delta("one two three four five"), width=80).window

    assert len(narrow) > len(wide), "the screen's own width decides the wrapping: this layer never measures"


def test_a_block_is_laid_out_for_the_width_left_after_the_session_prefix() -> None:
    """A row of a named session fits the terminal, prefix and all: a row that ran over would wrap.

    A row wider than the screen is wrapped by the terminal into more rows than the client drew, and a region
    that is taken back by counting its own rows would then leave a residue behind.
    """
    width = 30
    fold = Fold(markdown=True, thoughts="full")

    drawn = fold.push(_thought("the model is thinking about a fairly long problem here"), focus="away", width=width)

    assert drawn.window, "the thought is being drawn as the block a screen redraws in place"
    assert all(len(row.text) <= width for row in drawn.window), (
        f"every row fits the terminal width, prefix and all: {[row.text for row in drawn.window]}"
    )


# -- the other half of a streamed answer: what the model thought ---------------------


def test_a_thought_is_read_in_a_region_that_the_answer_takes_down() -> None:
    fold = Fold(markdown=True)

    drawn = fold.push(_thought("one\n\ntwo\n\nthree\n"))
    assert drawn.lines == (), "nothing a region draws is a line: it is taken back on the next frame"
    assert drawn.window == (
        Shown("one", "thought"),
        Shown("two", "thought"),
        Shown("three", "thought"),
    ), "the rows the thought takes, and no room held open under them"

    taken = fold.push(_delta("the answer"))
    assert taken.lines == (), "no row of the region was ever committed"
    assert taken.window == (Shown("the answer", "assistant"),), "and the answer is written where it stood"


def test_a_thought_is_as_tall_as_it_is_and_no_taller_than_the_room() -> None:
    """A thought one row long is one row: the room (:data:`THOUGHT_ROWS`) is a ceiling, not a floor.

    Holding the room open under a short thought costs the conversation the rows nobody reads, so the
    region takes the shape of what is in it and grows as the words arrive.
    """
    fold = Fold(markdown=True)

    first = fold.push(_thought("one"), width=80)
    assert first.window == (Shown("one", "thought"),), "one row of thinking, and one row of the region"

    second = fold.push(_thought(" and two"), width=80)
    assert second.window == (Shown("one and two", "thought"),), "and it grows into the room it needs"

    crowded = fold.push(_thought("\n\nsix\n\nseven\n\neight\n\nnine\n\nten"), width=80)
    assert [row.text for row in crowded.window] == ["six", "seven", "eight", "nine", "ten"], (
        "and a thought that outgrows the room is the room: its last rows"
    )


def test_a_thought_is_at_most_five_rows_however_much_of_it_is_said() -> None:
    """``last5`` is never more than five rows: what a reader of a thought needs is the end of it.

    The room is a ceiling, so the thinking is cut where it stops fitting and keeps where it was going.
    """
    fold = Fold(markdown=True)

    drawn = fold.push(_thought("one\n\ntwo\n\nthree\n\nfour\n\nfive\n\nsix\n"))

    assert drawn.lines == (), "a thought draws no line of the transcript, however much of it is said"
    assert [row.text for row in drawn.window] == ["two", "three", "four", "five", "six"], (
        "the last five rows of it, and the first is the one the room cannot hold"
    )
    assert all(row.role == "thought" for row in drawn.window), "each row is the half of the answer it is"


def test_a_thought_kept_in_full_is_handed_over_whole_and_the_screen_bounds_it() -> None:
    """``full`` bounds no region: a block that does not fit is the terminal's own answer to give.

    The two settings differ here and nowhere else. ``last5`` is at most five rows because that is what a
    person watching asked for, and ``full`` is every row of the thinking because that is what a person
    keeping it asked for — so the rows leave the fold whole and the screen keeps the end of what it cannot
    take.
    """
    drawn = Fold(markdown=True, thoughts="full").push(_thought("one\n\ntwo\n\nthree\n\nfour\n\nfive\n\nsix\n"))

    rows = (*drawn.lines, *drawn.window)
    assert [text for text in (row.text for row in rows) if text] == ["one", "two", "three", "four", "five", "six"], (
        "every row of the thinking is handed over, and none of them was bounded on the way"
    )
    assert all(row.role == "thought" for row in rows), "each row is the half of the answer it is"


def test_a_region_leaves_the_screen_what_hiding_the_thought_would() -> None:
    """The acceptance: ``last5`` is a way to watch a thought, and never a way to keep one."""
    watched = Fold(markdown=True)
    hidden = Fold(markdown=True, thoughts="hide")
    for fold in (watched, hidden):
        _ = fold.push(_thought("looking first\n\nand second\n"))

    left_watched = watched.push(_delta("the answer"))
    left_hidden = hidden.push(_delta("the answer"))

    assert (left_watched.lines, left_watched.window) == (left_hidden.lines, left_hidden.window)


def test_a_hidden_thought_draws_nothing_and_finishes_the_words_before_it() -> None:
    fold = Fold(markdown=True, thoughts="hide")

    _ = fold.push(_delta("half a sentence"))
    drawn = fold.push(_thought("looking first\n"))

    assert drawn.window == (), "a thought this run hid is drawn nowhere at all"
    assert drawn.lines == (Shown("half a sentence", "assistant"),), (
        "and the answer of the round before it is finished, because a round that thinks has begun"
    )


def test_full_keeps_a_thought_the_way_it_keeps_an_answer() -> None:
    fold = Fold(markdown=True, thoughts="full")

    _ = fold.push(_thought("looking\n"))
    drawn = fold.push(_said("the answer"))

    assert drawn.lines == (Shown("looking", "thought"), Shown("the answer", "assistant")), (
        "a run that asked to read the thinking is given it, above the words it led to"
    )


def test_a_pipe_is_told_the_thinking_only_when_this_run_asked_for_it() -> None:
    assert Fold(thoughts="full").push(_thought("looking\n")).lines == (Shown("looking", "thought"),), (
        "``full`` is the one setting that puts a thought in a lane that cannot say which half it is"
    )
    assert Fold().push(_thought("looking\n")).lines == (), "and the default is not to write it there"
    assert Fold(thoughts="hide").push(_thought("looking\n")).lines == ()


# -- the screen: what a person is left with -----------------------------------------


@asynccontextmanager
async def _watched() -> AsyncGenerator[tuple[Screenbox, Terminal]]:
    """A terminal on a pty of the size above, and the box that says what it is showing."""
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        box.watch()
        terminal = Terminal(box.stream, box.stream, markdown=True, keys=box.keys(), output=box.output())
        drawing = asyncio.create_task(terminal.run())
        await terminal.started()
        await box.settle()
        try:
            yield box, terminal
        finally:
            terminal.close()
            _ = await asyncio.gather(drawing, return_exceptions=True)


async def _screened(events: Iterable[AnyEvent], *, thoughts: Thoughts = "last5") -> list[str]:
    """The rows standing when these events have been played through a terminal, in one look."""
    fold = Fold(markdown=True, thoughts=thoughts)
    async with _watched() as (box, terminal):
        for event in events:
            await terminal.paint(fold.push(event, width=terminal.width))
        await box.settle()
        return box.standing()


@TERMINAL
async def test_a_round_that_thought_then_called_is_read_in_the_order_it_happened() -> None:
    """The calls of a round are written where they happen, and not let out under the answer that follows.

    A thought keeps a region standing, and a row written under a region was once held for it: every call
    of every such round waited, and what a person saw was the answer arrive and then a pile of calls come
    up under it, in the wrong order. Under ``last5`` nothing of the thinking reaches the transcript, so
    there is nothing for a call to be behind.
    """
    async with _watched() as (box, terminal):
        stage = Stage(session="main", markdown=True, thoughts="last5")
        for event in (
            _thought("looking around"),
            ToolCalled(session="main", turn=1, call="c1", tool="read"),
            ToolReturned(session="main", turn=1, call="c1", tool="read", status="ok", summary="done"),
            ToolCalled(session="main", turn=1, call="c2", tool="grep"),
            _said("the answer", turn=2),
        ):
            frame = stage.push(event)
            await terminal.paint(frame.said)
            await box.settle()

            stood = [row for row in box.standing() if row.strip()]
            assert "the answer" not in stood[:-1], f"the answer is not written above what came before it: {stood}"
        await box.settle()

        stood = [row for row in box.standing() if row.strip()]
        assert stood == ["Calling read", "read ok: done", "Took 0 ms", "Calling grep", "the answer"], (
            f"the round as it happened: {stood}"
        )


def _laid_out(text: str) -> list[str]:
    """What that text looks like on a screen this wide, which is what an answer said once comes to."""
    return list(markdown.lines(text, width=WIDTH))


@TERMINAL
async def test_a_thought_between_two_paragraphs_does_not_take_the_answer_with_it() -> None:
    """The bug this catches: an answer read again from its front because the model thought in the middle.

    A thought is not another turn: a model that thinks a line between two paragraphs has not taken back the
    paragraph it already said, and clearing what had been said there laid the whole answer out again under
    the front of it.
    """
    for thoughts in ("last5", "full"):
        stood = await _screened(
            (
                _delta("alpha beta\n\ngamma "),
                _thought("which way\n"),
                _delta("delta epsilon\n\nzeta"),
                _said("alpha beta\n\ngamma delta epsilon\n\nzeta"),
            ),
            thoughts=thoughts,
        )
        spoken = [row for row in stood if row != "which way"]
        assert " ".join(spoken).split() == ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"], (
            f"({thoughts}) every word of the answer is on the screen once, in order: {stood}"
        )


@TERMINAL
async def test_a_blank_line_that_arrives_alone_does_not_put_the_answer_on_the_screen_twice() -> None:
    """The bug this catches: an answer read again from its front because a blank line was not counted.

    A blank line closes a block and is not part of it. When it came in a fragment of its own, a record of
    what had been said that skipped it stopped describing the message, and the message was then laid out
    whole on top of the part already written. Two blank lines in a row are the same question asked plainly:
    only the first of them closes anything.
    """
    for pieces in (("first para\n\n", "\n\n", "second para\n"), ("first para\n\n\n\nsecond para\n",)):
        stood = await _screened((*(_delta(piece) for piece in pieces), _said("".join(pieces))))

        assert stood == _laid_out("first para\n\nsecond para"), f"{pieces}: the answer once, laid out as it is"


@TERMINAL
async def test_a_bullet_whose_leading_space_arrived_alone_is_still_an_answer_said_once() -> None:
    """The bug this catches: a whole answer read twice under the part already shown.

    A stream hands over its text as it has it, so the space in front of ``" • HEAD"`` arrives as a fragment
    of its own. Read as a blank line, it closed the first block and then left the bullet below a boundary
    that had already been passed — and the message that ended the stream laid the whole answer out again.
    """
    stood = await _screened((*(_delta(piece) for piece in _ARRIVING), _said(_BULLETS)))

    assert stood == _laid_out(_BULLETS), "every block is on the screen where it belongs, and none of them twice"


@TERMINAL
async def test_a_tail_a_tool_call_finished_is_not_said_again_by_the_whole_message() -> None:
    """The bug this catches: the part of the answer a call committed, said twice.

    A call cannot be drawn inside the block being written, so what is still being held is written as final
    rows first — and those rows are as final as a block a blank line closed.
    """
    entire = "first para\n\nhalf of the second para"
    stood = await _screened((_delta("first para\n\nhalf of the second"), _tool(), _delta(" para"), _said(entire)))

    assert stood == ["first para", "", "half of the second", "Calling execute", "", "para"], (
        "the block that closed, the call where it happened, and the words it interrupted as a block of "
        "their own — the blank line between them is the one the call cut the paragraph at"
    )


@TERMINAL
async def test_a_block_too_tall_for_the_screen_keeps_its_end_and_is_said_once() -> None:
    """A block that outgrows the screen is still one block: the region drops its front, never its end.

    Committing it instead would be a decision made without a screen, and the markdown open across that cut
    would stay literal on rows a terminal cannot take back.
    """
    text = " ".join(f"w{number:03d}" for number in range(200))
    stood = await _screened((*(_delta(text[index : index + 40]) for index in range(0, len(text), 40)), _said(text)))

    laid = _laid_out(text)
    assert len(laid) > HEIGHT, "the block is taller than the screen, or this case is the easy one"
    assert stood == laid[-len(stood) :], "what stands is the end of the block, in the order it was written"


@TERMINAL
async def test_a_thought_longer_than_the_screen_keeps_its_end_while_it_is_being_thought() -> None:
    """``last5`` on a screen too small for it: the end of the thinking is what a person needs to see.

    The region is at most five rows (:data:`plyngent.cli.render.THOUGHT_ROWS`) whatever the screen could
    hold, so what stands is the end of the thinking and no more of it.
    """
    fold = Fold(markdown=True)
    async with _watched() as (box, terminal):
        for number in range(HEIGHT + 6):
            await terminal.paint(fold.push(_thought(f"thought {number}\n\n"), width=terminal.width))
        await box.settle()

        stood = box.standing()
        assert len(stood) == THOUGHT_ROWS, f"five rows stand, and not one more: {stood}"
        assert stood == [f"thought {number}" for number in range(HEIGHT + 1, HEIGHT + 6)], (
            "and they are the newest five lines of the thinking"
        )


@TERMINAL
async def test_a_thought_that_grows_takes_the_rows_it_needs_and_no_more() -> None:
    """The region is the thinking, so the rows it does not use stay with the conversation above it."""
    fold = Fold(markdown=True)
    async with _watched() as (box, terminal):
        await terminal.paint(fold.push(_thought("one"), width=terminal.width))
        await box.settle()
        assert [row for row in box.standing() if row.strip()] == ["one"], "one row of thinking, one row of screen"

        await terminal.paint(fold.push(_thought("\n\ntwo"), width=terminal.width))
        await box.settle()
        assert [row for row in box.standing() if row.strip()] == ["one", "two"], (
            "and the row it needs is the row it takes, with nothing of the first frame left behind"
        )


_MIDWAY = (
    "自上次查看以来有两个新提交。我来读一下它们。\n\n"
    "这两个提交都在修同一类 bug：答案的第二份被输出到屏幕上。\n\n"
    " • HEAD：4d38ef38 cli: a block let go for being too tall counts as read\n\n"
    " • 工作树：仅一个未跟踪文件 tmp-plyngent-trajectory-konsole-plaincopy.txt（临时产物）\n"
)

_MIDWAY_ARRIVING = (
    "自上次查看以来有两个新提交。我来读一下",
    "它们。\n\n这两个提交都在修同一类 bug：",
    "答案的第二份被输出到屏幕上。\n\n • HEAD：4d38ef38 cli: a block",
    " let go for being too tall counts as read\n\n • 工作树：",
    "仅一个未跟踪文件 tmp-plyngent-trajectory-konsole-plaincopy.txt",
    "（临时产物）\n",
)
"""One answer that took a call in the middle of its first sentence, as it reached the screen.

A model says half a sentence, calls a tool, and then finishes it — so the front of the answer becomes final
when the call arrives and the rest of it at the end, and the message that closes it has both. It is a real
turn, kept as it arrived, because the bug it caught had several entrances and every one of them was a shape
a hand-written fragment would have missed.
"""


@TERMINAL
async def test_the_answer_of_a_turn_that_called_a_tool_midway_is_on_the_screen_once() -> None:
    """The acceptance, end to end: one answer, one screen, and the call where it happened."""
    events: list[AnyEvent] = []
    pieces = iter(_MIDWAY_ARRIVING)
    events.append(_delta(next(pieces)))
    events.append(_tool())
    events.extend(_delta(piece) for piece in pieces)
    events.append(_said(_MIDWAY))

    stood = await _screened(events)

    assert stood.count("Calling execute") == 1, f"the call is said once, where it happened: {stood}"
    # The tail the call finished is final, so the screen is not row for row the screen a whole message
    # leaves — the sentence it cut is laid out in two pieces. What must hold is the words.
    said = "".join(row for row in stood if row != "Calling execute")
    assert "".join(said.split()) == "".join(_MIDWAY.split()), (
        f"every word of the answer reaches the screen once, in the order it was written: {stood}"
    )
