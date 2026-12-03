"""What a stream of events looks like as the lines and the window a person reads.

:func:`~plyngent.cli.render.render` is a pure function of one event; the fold is not, because "is this a
line yet" is a question about what has already reached the screen. So it is tested for what it is: a
small machine that is handed events in order, and asked what went out between them.

The two lanes are the two halves of it. A lane that cannot move its cursor reads **lines** — a fragment
waits for a newline, and a tail is committed by whatever goes on the screen next. A terminal reads
**markdown** — a block is cut at a blank line, rendered once, and the block still being written is the
window the screen redraws in place. What is asserted here is only what a story cannot see: the
moments between two lines, which of the two messages the kernel sends for one answer is the one a person
reads, and where a window becomes a line.

The second half of a streamed answer is what the model *thought*, and it is the third question this machine
is asked: whether it draws one, in a viewport that scrolls, or keeps it as a block. The two settings that
keep nothing are asserted for the screen they leave behind, because a frame is what "no line of it is on the
screen" is a claim about.
"""

from __future__ import annotations

from plyngent.cli.render import Fold, Shown
from plyngent.wire.event import AssistantDelta, AssistantText, AssistantThought, Batch, TurnFinished


def _delta(text: str, *, turn: int = 1, session: str = "main") -> AssistantDelta:
    """One fragment of a turn's answer, as the kernel says it."""
    return AssistantDelta(session=session, turn=turn, text=text)


def _thought(text: str, *, turn: int = 1, session: str = "main") -> AssistantThought:
    """One fragment of what a turn's model thought, as the kernel says it."""
    return AssistantThought(session=session, turn=turn, text=text)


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

    assert fold.push(AssistantText(session="main", turn=1, text="said once\n")).lines == (), (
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
    _ = fold.push(AssistantText(session="main", turn=1, text="one"))

    assert fold.push(AssistantText(session="main", turn=2, text="two")).lines == (Shown("two", "assistant"),), (
        "only the message that is the whole of what was already said is dropped, and that is per turn"
    )


def test_a_batch_is_folded_the_way_its_items_would_have_been() -> None:
    fold = Fold()

    assert fold.push(Batch(items=(_delta("one\n"), _delta("two")))).lines == (Shown("one", "assistant"),), (
        "coalescing is a transport fact: a fragment in a batch is held exactly like one on its own"
    )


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


def test_the_message_the_fragments_add_up_to_is_not_said_twice_on_a_screen_either() -> None:
    fold = Fold(markdown=True)

    _ = fold.push(_delta("said once"))
    drawn = fold.push(AssistantText(session="main", turn=1, text="said once"))

    assert drawn.lines == (Shown("said once", "assistant"),), "the block became final when the turn said it"
    assert drawn.window == (), "and the answer is on the screen once, not once per event"


def test_the_whole_message_is_the_corrected_rendering_of_the_pieces() -> None:
    """The pieces are each laid out on a text that is still growing; the message is laid out once.

    So the message replaces what the window was drawn from rather than being added to it. A block whose
    markdown only makes sense whole — a list, a fence, a table — is therefore right on the screen a person
    is left with, and is on it once.
    """
    fold = Fold(markdown=True)

    _ = fold.push(_delta("- one\n- two\n- three\n"))
    drawn = fold.push(AssistantText(session="main", turn=1, text="- one\n- two\n- three\n"))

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


def test_a_block_is_handed_over_whole_and_how_much_fits_is_the_screens_answer() -> None:
    """Nothing here bounds a block: whatever it grew to is what goes to the terminal, on every frame."""
    fold = Fold(markdown=True)

    drawn = fold.push(_delta(" ".join(["word"] * 200)), width=40)

    assert drawn.lines == (), "no block closed, so no row of history was written"
    assert len(drawn.window) > 1, "the block as tall as it grew is the region, and the screen decides how much shows"
    grown = fold.push(_delta(" more")).window

    assert grown[-1].text.endswith("more"), "and the next fragment grows the same block, at the end a reader needs"
    assert " ".join(row.text for row in grown).startswith(drawn.window[0].text.split(" ")[0]), (
        "the block is one block: nothing was committed and started again"
    )


def test_the_width_a_block_is_laid_out_for_is_the_width_it_is_given() -> None:
    narrow = Fold(markdown=True).push(_delta("one two three four five"), width=12).window
    wide = Fold(markdown=True).push(_delta("one two three four five"), width=80).window

    assert len(narrow) > len(wide), "the screen's own width decides the wrapping: this layer never measures"


def test_a_block_is_laid_out_for_the_width_left_after_the_session_prefix() -> None:
    """A row of a named session fits the terminal, prefix and all: a row that ran over would wrap.

    A row wider than the screen is wrapped by the terminal into more rows than the client counted, and the
    window the screen takes back by counting its rows then erases fewer than it wrote. That residue is why
    a streamed thought could be read two or three times over, so the prefix comes off the width first.
    """
    width = 30
    fold = Fold(markdown=True, thoughts="full")

    drawn = fold.push(_thought("the model is thinking about a fairly long problem here"), focus="away", width=width)

    assert drawn.window, "the thought is being drawn as the window a screen redraws in place"
    assert all(len(row.text) <= width for row in drawn.window), (
        f"every row fits the terminal width, prefix and all: {[row.text for row in drawn.window]}"
    )


# -- the other half of a streamed answer: what the model thought ---------------------


def test_a_thought_is_read_in_a_viewport_that_the_answer_takes_down() -> None:
    fold = Fold(markdown=True)

    drawn = fold.push(_thought("one\n\ntwo\n\nthree\n"))
    assert drawn.lines == (), "nothing a viewport draws is a line: it is taken back on the next frame"
    assert drawn.window == (Shown("one", "thought"), Shown("two", "thought"), Shown("three", "thought"))

    taken = fold.push(_delta("the answer"))
    assert taken.lines == (), "no row of the viewport was ever committed"
    assert taken.window == (Shown("the answer", "assistant"),), "and the answer is written where it stood"


def test_a_thought_is_handed_over_whole_and_the_terminal_decides_how_much_shows() -> None:
    """Nothing here bounds a thought: the region is the thinking as it stands, and the screen caps it."""
    fold = Fold(markdown=True)

    drawn = fold.push(_thought("one\n\ntwo\n\nthree\n\nfour\n\nfive\n\nsix\n"))

    assert drawn.lines == (), "no row of the region was ever committed, however long the thinking got"
    assert [row.text for row in drawn.window] == ["one", "two", "three", "four", "five", "six"], (
        "every block of it is the region, in the order it was thought"
    )
    assert all(one.role == "thought" for one in drawn.window), "each row is the half of the answer it is"


def test_a_viewport_leaves_the_screen_what_hiding_the_thought_would() -> None:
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
    drawn = fold.push(AssistantText(session="main", turn=1, text="the answer"))

    assert drawn.lines == (Shown("looking", "thought"), Shown("the answer", "assistant")), (
        "a run that asked to read the thinking is given it, above the words it led to"
    )


def test_a_pipe_is_told_the_thinking_only_when_this_run_asked_for_it() -> None:
    assert Fold(thoughts="full").push(_thought("looking\n")).lines == (Shown("looking", "thought"),), (
        "``full`` is the one setting that puts a thought in a lane that cannot say which half it is"
    )
    assert Fold().push(_thought("looking\n")).lines == (), "and the default is not to write it there"
    assert Fold(thoughts="hide").push(_thought("looking\n")).lines == ()
