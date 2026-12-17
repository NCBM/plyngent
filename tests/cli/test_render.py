"""What an event looks like as a line, and what kind of line it is.

The renderer is a pure function, so it is tested as one: an event in, the lines out. The words are the
kernel's and were already asserted by the stories; what is asserted here is the one thing a story cannot
see, which is *why* a line is on the screen — the role a later layer turns into a color and a test
turns into a claim.
"""

from __future__ import annotations

from plyngent.cli.render import (
    _PERSIST_SENTENCES,
    _REFUSALS,
    _STOPPED_BY,
    LONG_BLOCK,
    Shown,
    code_lines,
    held,
    notice,
    question,
    question_line,
    read_on_its_own,
    render,
    styled,
    unfinished,
)
from plyngent.wire.ask import Confirmation, Severity
from plyngent.wire.event import (
    AssistantText,
    Batch,
    CompactRefused,
    Entry,
    Noticed,
    PersistProblem,
    Pruned,
    PruneRefused,
    Refusal,
    ToolReturned,
    TurnFinished,
    TurnRefused,
    Usage,
)
from plyngent.wire.query import Forest, LiveTurn, LiveTurns
from plyngent.wire.scope import CancelReason


def test_a_message_is_the_conversation_itself() -> None:
    shown = render(AssistantText(text="two\nlines"))

    assert shown == (Shown("two", "assistant"), Shown("lines", "assistant")), "one line per line, and no role invented"


def test_what_a_tool_did_is_a_tool_line() -> None:
    shown = render(ToolReturned(tool="read", status="ok", summary="32 lines"))

    assert shown == (Shown("read ok: 32 lines", "tool"),)


def test_a_turn_that_ended_is_bookkeeping_and_one_that_failed_is_a_refusal() -> None:
    ended = render(TurnFinished(turn=1, reason=""))
    failed = render(TurnFinished(turn=2, reason="the route refused", failure="net"))

    assert ended == (Shown("Turn 1 finished", "notice"),)
    assert failed == (Shown("Turn 2 failed (net): the route refused", "refusal"),), (
        "the same event, told apart by what came"
    )


def test_a_refusal_and_an_asking_cost_are_not_bookkeeping() -> None:
    assert render(TurnRefused(reason=Refusal.NO_MODEL)) == (
        Shown("Turn refused: this conversation has no model to ask: none is installed, or none was chosen", "refusal"),
    )
    assert render(CompactRefused(reason=Refusal.NOTHING_TO_KEEP)) == (
        Shown("Compact refused: a summary with no text compresses nothing", "refusal"),
    )
    assert render(Usage(turn=1, prompt=10, completion=2)) == (Shown("Turn 1 tokens 10+2", "usage"),)


def test_a_notice_is_announced_in_the_words_its_writer_chose() -> None:
    """the sentence a person reads is the one the row carries.

    Which means the line says where it was written — an entry id is a place the conversation continues
    from, and it is what `/history` will list — and then the summary as it stands.
    """
    assert render(Noticed(entry="e7", summary="2 things are still on your list")) == (
        Shown("Notice e7 written: 2 things are still on your list", "notice"),
    )


def test_a_prune_is_bookkeeping_and_a_refused_one_is_a_refusal() -> None:
    pruned = render(Pruned(entry="e9", targets=("e1", "e2")))
    refused = render(PruneRefused(reason=Refusal.NOTHING_TO_PRUNE))

    assert pruned == (Shown("Prune e9 written (2 withheld)", "notice"),), (
        "how much it hid is the one number a prune has"
    )
    assert refused == (Shown("Prune refused: a prune with no entries hides nothing", "refusal"),)


def test_a_turn_the_journal_has_no_end_for_is_said_out_unless_it_is_still_running() -> None:
    """The absence of an end row is a fact; what it means needs the second fact, which is who is running.

    A turn that is working has no end row yet, and saying so about it would be a report of an abandoned
    turn made while it is being written — so the reading is left to the side that can see both answers.
    """
    forest = Forest(
        entries=(Entry(id="e2", kind="user", turn=1), Entry(id="e5", kind="user", turn=2)),
        unfinished=(1, 2),
    )

    assert unfinished(forest, (LiveTurn(turn=1, kind="chat"),)) == (
        "Turn 2 has rows and no end: nothing settled it",
    ), "the one that is not running here is the one nothing settled"
    assert unfinished(Forest(unfinished=(3,)), ()) == ("Turn 3 has rows and no end: nothing settled it",)


def test_every_refusal_has_a_sentence_and_every_sentence_a_refusal() -> None:
    """A kind the renderer has no words for is a refusal a person reads as a crash, and the reverse is
    a sentence nobody can reach — so the two sets are held equal."""
    assert set(_REFUSALS) == set(Refusal)


def test_every_way_a_turn_was_stopped_reads_as_a_sentence() -> None:
    """The record keeps the enum word and the screen reads the sentence, so the two sets are held equal."""
    assert set(_STOPPED_BY) == set(CancelReason)


def test_a_turn_that_end_by_itself_says_nothing_about_why() -> None:
    """An empty reason is the ordinary ending, and a reason nobody wrote words for is passed through."""
    assert render(TurnFinished(turn=1)) == (Shown("Turn 1 finished", "notice"),)
    assert render(TurnFinished(turn=1, reason=str(CancelReason.TIMEOUT))) == (
        Shown("Turn 1 finished: a deadline ran out", "notice"),
    )
    assert render(TurnFinished(turn=1, reason="the room this turn needed")) == (
        Shown("Turn 1 finished: the room this turn needed", "notice"),
    ), "a reason the kernel wrote as a sentence is already one"


def test_every_reason_a_write_back_did_nothing_has_one_sentence() -> None:
    """the same rule for the four ways a file was left alone, held the same way."""
    assert set(_PERSIST_SENTENCES) == set(PersistProblem)


def test_a_batch_is_read_the_way_its_items_would_have_been() -> None:
    alone = render(AssistantText(text="hi"))
    folded = render(Batch(items=(AssistantText(text="hi"),)))

    assert folded == alone


def test_a_line_this_client_says_about_itself_is_a_notice() -> None:
    assert notice("commands:") == Shown("commands:", "notice"), (
        "a bad line was never refused: the kernel never heard it"
    )


def test_a_question_shows_how_heavy_it_is_and_what_its_silence_means() -> None:
    """Neither is in the sentence, and both are what the person deciding has to know."""
    plain = question(Confirmation(prompt="carry on?"))

    assert plain == "carry on? [y/n]", "the ordinary level says nothing: a word on every write stops being read"
    assert question(Confirmation(prompt="run it?", severity=Severity.DANGER)) == "run it? [y/n] [danger]"
    assert (
        question(Confirmation(prompt="write it?", severity=Severity.ROUTINE, timeout=0.5, timeout_default=True))
        == "write it? [y/n] [no answer is a yes]"
    ), "the only question whose silence agrees to something is the only one that has to say so"
    assert (
        question(Confirmation(prompt="write it?", severity=Severity.ROUTINE, timeout=0.5, timeout_default=False))
        == "write it? [y/n]"
    ), "and a silence that is a no is what the level already means everywhere else"


def test_a_question_about_code_shows_the_code_under_its_sentence() -> None:
    """The person agreeing to a program is agreeing to the text they read, so all of it is shown."""
    asked = Confirmation(prompt="run this program?", executable_code="for name in names:\n    print(name)\n")

    assert question(asked) == "run this program? [y/n]\n  for name in names:\n      print(name)"
    assert question_line(asked) == "run this program? [y/n]", (
        "a frontend with somewhere else to put the code asks the sentence alone"
    )


def test_a_block_at_the_threshold_is_still_shown_under_its_sentence() -> None:
    """The threshold is a number of rows, and a block of exactly that many is one a person reads here."""
    asked = Confirmation(prompt="run this script?", executable_code="\n".join("word" for _ in range(LONG_BLOCK)))

    assert not read_on_its_own(asked)
    assert question_line(asked) == "run this script? [y/n]"
    assert question(asked).count("\n") == LONG_BLOCK, "the sentence and every row of the block"


def test_a_block_past_the_threshold_says_how_long_it_is_and_is_read_elsewhere() -> None:
    """Past it the sentence stands alone, with the one number that decides whether to open the whole text."""
    asked = Confirmation(prompt="run this script?", executable_code="\n".join("word" for _ in range(LONG_BLOCK + 1)))

    assert read_on_its_own(asked)
    assert question_line(asked) == f"run this script? it is {LONG_BLOCK + 1} lines [y/n]"
    assert code_lines(asked) == tuple("word" for _ in range(LONG_BLOCK + 1)), (
        "the pager is handed the text as the lines it is, with nothing reflowed"
    )


def test_a_row_that_is_not_a_document_is_painted_as_one_piece() -> None:
    assert styled(Shown("Calling read", "tool")) == (("ansicyan", "Calling read"),), (
        "a line whose words are the kernel's is written in the one colour its kind asks for"
    )


def test_a_runs_style_stands_on_the_roles() -> None:
    """The role is the ground, so a frontend that names a colour in a run is naming the one a reader sees."""
    row = Shown("the answer", "notice", spans=(("", "the "), ("bold ansicyan", "answer")))

    assert styled(row) == (("ansibrightblack", "the "), ("ansibrightblack bold ansicyan", "answer")), (
        "the role first and the run after it, which is the order a terminal reads two colours in"
    )


def test_two_rows_are_the_same_row_whatever_they_are_written_in() -> None:
    """A screen compares rows to know what changed, and a style is not something a row *says*."""
    bare = Shown("the answer", "assistant")
    styled_ = Shown("the answer", "assistant", spans=(("bold", "the answer"),))

    assert bare == styled_, "the same words and the same kind, so the same row"
    assert bare.text == "the answer", "and what a stream of text writes is still the row's words alone"


def test_a_running_turn_says_how_long_it_has_been_going() -> None:
    """One row per live turn, with the kernel's own elapsed time when it gave one."""
    rows = held(
        LiveTurns(
            turns=(
                LiveTurn(turn=1, kind="chat", elapsed_ms=250),
                LiveTurn(turn=2, kind="chat", begin_after="e4", elapsed_ms=1500),
                LiveTurn(turn=3, kind="compact", elapsed_ms=65_000),
                LiveTurn(turn=4, kind="goal", elapsed_ms=3_723_000),
                LiveTurn(turn=5, kind="chat"),
            )
        )
    )

    assert rows == (
        "Turn 1 chat is running for 250 ms",
        "Turn 2 chat is running for 1.5s, continuing e4",
        "Turn 3 compact is running for 1m05s",
        "Turn 4 goal is running for 1h02m",
        "Turn 5 chat is running",
    ), "the elapsed time comes from the kernel, and a kernel that gave none is not guessed at"
