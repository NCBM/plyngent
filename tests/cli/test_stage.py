"""The screen's own state: where a conversation is, and what a turn and a call cost.

``render`` is a function of one event and ``Fold`` is the message still being said; this is the third
thing a screen needs, and the only one about a *stretch*. What is asserted
here is the shape of the rows and the numbers in them, which a story cannot pin down: a story has no
clock, so the duration it would read is whatever the machine happened to take.
"""

from __future__ import annotations

from plyngent.cli.render import BAR, CORNER, DIFF_ROWS, Frame, Painted, Shown, Stage, render, workspace_label
from plyngent.wire.event import (
    AnswerCut,
    AssistantDelta,
    AssistantText,
    AssistantThought,
    Batch,
    Changed,
    ModelSet,
    Routed,
    ToolCalled,
    ToolReturned,
    TurnFinished,
    TurnStarted,
    Usage,
)

SESSION = "main"
"""The one conversation these cases are about, and the workspace it is in."""
WORKSPACE = "~/builds/notes"

TALLY = "Turn 1  2 steps  3 calls  1200+30 tokens"
"""The fields every row of a turn's end reports, as a turn that asked twice and called three times."""


def _stage(*, mode: str = "", decorated: bool = False, diff: bool = True) -> Stage:
    """One stage on a plain lane, which is the lane a story reads and the one with no drawing."""
    return Stage(session=SESSION, workspace=WORKSPACE, mode=mode, decorated=decorated, diff=diff)


def _texts(frame: Frame) -> tuple[str, ...]:
    """What a frame has to say for itself, as the text of each row."""
    return tuple(shown.text for shown in frame.told)


def _lines(frame: Frame) -> tuple[str, ...]:
    """What a frame puts on the conversation's own stream."""
    return tuple(shown.text for shown in frame.said.lines)


def _joined(frames: list[Frame]) -> Frame:
    """Several frames as the one screen they add up to, in the order they were written."""
    return Frame(
        Painted(tuple(shown for frame in frames for shown in frame.said.lines)),
        tuple(shown for frame in frames for shown in frame.told),
    )


def test_a_turn_starts_with_one_row_saying_where_this_conversation_is() -> None:
    frame = _stage().push(TurnStarted(session=SESSION, turn=1))

    assert _texts(frame) == (f"{SESSION}  {WORKSPACE}  route -  model -",), (
        "the session, its workspace, and the route answering it — every field known before the turn"
    )
    assert _lines(frame) == ("Turn 1 started (chat)",), "and the kernel's own line is untouched on the other stream"


def test_the_mode_this_run_answers_questions_in_is_on_the_row() -> None:
    frame = _stage(mode="yolo").push(TurnStarted(session=SESSION, turn=1))

    assert _texts(frame) == (f"{SESSION}  {WORKSPACE}  route -  model -  yolo",), (
        "a person who left a policy on should not have to remember it"
    )


def test_answering_an_opening_is_where_the_client_is_and_not_a_row() -> None:
    stage = _stage()

    opening = stage.push(Routed(session=SESSION, route="claude", opening=True))
    started = stage.push(TurnStarted(session=SESSION, turn=1))

    assert opening == Frame(), "attaching is not something that happened: it is where this client is"
    where = f"{SESSION}  {WORKSPACE}  route claude"
    assert _texts(started)[0].startswith(where), "and the row that follows already knows it"


def test_a_route_that_changes_gets_a_row_and_keeps_the_kernels_own() -> None:
    stage = _stage()
    _ = stage.push(Routed(session=SESSION, route="claude", opening=True))

    frame = stage.push(Routed(session=SESSION, route="local", epoch=1))

    assert "Route: local (epoch 1)" in _lines(frame), "the kernel's own words, epoch included"
    assert _texts(frame)[0].startswith(f"{SESSION}  {WORKSPACE}  route local"), "and where the conversation is now"


def test_a_model_that_changes_gets_a_row_and_moves_the_status_bar() -> None:
    """the model is a fact about this conversation, so a change to it is a row like a route's.

    The window travels with it, which is the reason the two are one event: the fullness line is drawn
    against this model's number, and a client that kept the gateway's would draw the wrong one.
    """
    stage = _stage()

    opening = stage.push(ModelSet(session=SESSION, model="small", opening=True, context_window=64))
    frame = stage.push(ModelSet(session=SESSION, model="big", epoch=1, context_window=4096))

    assert opening == Frame(), "attaching is not something that happened"
    assert "Model: big (epoch 1)" in _lines(frame), "the kernel's own words, epoch included"
    assert _texts(frame)[0].startswith(f"{SESSION}  {WORKSPACE}  route -  model big"), "and where it is now"


def test_a_call_costs_one_row_under_what_came_of_it() -> None:
    stage = _stage()

    called = stage.push(ToolCalled(session=SESSION, turn=1, call="c1", tool="write_file"))
    returned = stage.push(
        ToolReturned(
            session=SESSION, turn=1, call="c1", tool="write_file", status="ok", summary="wrote 2 chars", elapsed_ms=12
        )
    )

    assert _lines(called)[-1] == "Calling write_file", "the call itself, and no row for a cost nobody knows yet"
    assert _lines(returned)[-2] == "write_file ok: wrote 2 chars", "the result stays exactly what the tool said"
    assert _lines(returned)[-1] == "Took 12 ms", "and the number under it is the kernel's own measurement"


def test_a_call_is_not_held_behind_a_thought_the_screen_is_drawing() -> None:
    """Under ``last5`` the region standing is the thinking's, and none of it reaches the transcript.

    So a row written while it stands belongs where it is written. The guard is for an *answer*, whose rows
    are still being written and would be laid out again under anything put beneath them; a thought's rows
    are dropped when the thinking ends, so holding a call behind one delays it for nothing and lets it out
    under some later answer, in the wrong place and all at once.
    """
    stage = Stage(session=SESSION, workspace=WORKSPACE, markdown=True, thoughts="last5")
    _ = stage.push(AssistantThought(session=SESSION, turn=1, text="thinking about it"))

    called = stage.push(ToolCalled(session=SESSION, turn=1, call="c1", tool="read_file"))
    returned = stage.push(
        ToolReturned(session=SESSION, turn=1, call="c1", tool="read_file", status="ok", summary="read it", elapsed_ms=3)
    )

    assert _lines(called) == ("Calling read_file",), "the call is written when it happens"
    assert _lines(returned) == ("read_file ok: read it", "Took 3 ms"), "and what came of it is written under it"


def test_a_cut_answer_is_landed_and_the_cut_is_written_under_it() -> None:
    """Both of these say the answer is over, so neither may be the row that waits for it to end.

    A row held for an answer that never resumes is a row nobody reads: the cut is the only sentence that
    says why the answer stopped, and a turn's end is where the conversation stands afterwards.
    """
    stage = Stage(session=SESSION, workspace=WORKSPACE, markdown=True)
    _ = stage.push(AssistantDelta(session=SESSION, turn=1, text="half a sentence"))

    cut = stage.push(AnswerCut(session=SESSION, turn=1, reason="timeout"))
    ended = stage.push(TurnFinished(session=SESSION, turn=1))

    assert _lines(cut) == ("half a sentence", "Turn 1 answer stopped early (timeout)"), (
        "what was written is final, and the kernel's own line comes under it"
    )
    assert _lines(ended) == ("Turn 1 finished",), "and the turn ends on the screen it ended on"


def test_a_turn_ends_with_a_row_and_a_tally() -> None:
    stage = _stage()
    _ = stage.push(TurnStarted(session=SESSION, turn=1))
    for _ in range(3):
        _ = stage.push(ToolCalled(session=SESSION, turn=1, call="c", tool="read"))
        _ = stage.push(ToolReturned(session=SESSION, turn=1, call="c", tool="read"))
    for prompt in (900, 1200):
        _ = stage.push(Usage(session=SESSION, turn=1, prompt=prompt, completion=15))

    frame = stage.push(TurnFinished(session=SESSION, turn=1, ends_at="e9"))

    assert len(_texts(frame)) == 2, "where it is, and what it cost"
    assert "context 1200 tokens" in _texts(frame)[0], "the size of what was last sent"
    assert _texts(frame)[1] == TALLY


def test_a_turn_nobody_asked_about_says_nothing_about_tokens() -> None:
    stage = _stage()
    _ = stage.push(TurnStarted(session=SESSION, turn=1))

    frame = stage.push(TurnFinished(session=SESSION, turn=1, reason="user"))

    assert _texts(frame)[1] == "Turn 1  0 steps  0 calls", "a turn that asked nothing has no cost to report"


def test_another_conversations_rows_are_not_this_ones_tally() -> None:
    stage = _stage()
    _ = stage.push(TurnStarted(session=SESSION, turn=1))

    _ = stage.push(Usage(session="other", turn=9, prompt=4000, completion=90))
    frame = stage.push(TurnFinished(session=SESSION, turn=1))

    assert _texts(frame)[1] == "Turn 1  0 steps  0 calls", "a count is per conversation, not per connection"


def test_a_turn_that_was_sent_no_thinking_says_so_only_where_details_were_asked_for() -> None:
    """A viewport with nothing in it and a run told to hide the thinking are one picture, and only one of
    them owes an explanation: the one whose person asked for details."""
    quiet = Stage(session=SESSION, thoughts="last5")
    _ = quiet.push(TurnStarted(session=SESSION, turn=1))

    assert len(_texts(quiet.push(TurnFinished(session=SESSION, turn=1)))) == 2, (
        "without --debug, a run that drew nothing says nothing"
    )

    spoken = Stage(session=SESSION, thoughts="last5", debug=True)
    _ = spoken.push(TurnStarted(session=SESSION, turn=1))

    assert _texts(spoken.push(TurnFinished(session=SESSION, turn=1)))[2] == (
        "its answer carried no thinking: this run was sent none, so nothing was drawn"
    ), "with it, the one fact this client can vouch for is on a row"


def test_a_turn_that_did_have_thinking_owes_no_explanation() -> None:
    """Nothing to draw is a claim about what arrived, which is what makes it worth saying at all."""
    stage = Stage(session=SESSION, thoughts="last5", debug=True)
    _ = stage.push(TurnStarted(session=SESSION, turn=1))
    _ = stage.push(AssistantThought(session=SESSION, turn=1, text="looking about"), width=80)

    assert len(_texts(stage.push(TurnFinished(session=SESSION, turn=1)))) == 2, "the tally, and nothing about thinking"


def test_a_run_that_hid_the_thinking_is_not_told_it_had_none() -> None:
    """``hide`` asked for what it got: a run configured not to draw thinking cannot be missing any."""
    stage = Stage(session=SESSION, thoughts="hide", debug=True)
    _ = stage.push(TurnStarted(session=SESSION, turn=1))

    assert len(_texts(stage.push(TurnFinished(session=SESSION, turn=1)))) == 2, (
        "the flag is about this frontend, and this frontend was told to keep quiet about thinking"
    )


def test_a_decorated_lane_draws_both_kinds_of_row() -> None:
    stage = _stage(decorated=True)
    _ = stage.push(TurnStarted(session=SESSION, turn=1))

    frame = stage.push(ToolReturned(session=SESSION, turn=1, call="c", tool="read", elapsed_ms=7))

    assert _texts(frame) == (), "a call's cost is a row of the conversation, not a notice"
    assert _lines(frame)[-1] == f"{CORNER} 7 ms", "the row ends with the corner that closes a call"
    assert _lines(frame)[-2].startswith("read "), "and the words above it are the kernel's, untouched"


def test_a_plain_lane_says_the_same_thing_in_words() -> None:
    stage = _stage()
    _ = stage.push(TurnStarted(session=SESSION, turn=1))

    frame = stage.push(ToolReturned(session=SESSION, turn=1, call="c", tool="read", elapsed_ms=7))

    assert _lines(frame)[-1] == "Took 7 ms", "no bar and no corner: a stream that cannot draw reads words"


def test_a_batch_is_worth_the_same_screen() -> None:
    events = (TurnStarted(session=SESSION, turn=1), ToolCalled(session=SESSION, turn=1, call="c", tool="read"))
    apart, together = _stage(), _stage()

    separately = _joined([apart.push(event) for event in events])
    in_one = together.push(Batch(items=events))

    assert in_one == separately, "coalescing is a transport fact, so a person reads the same rows"


def test_a_fragment_the_screen_is_not_drawing_is_drawn_whole_by_the_next_frame() -> None:
    """A fragment is handed over one at a time and drawn at a rate: the frames in between keep the block
    where it stands, and the one that is drawn lays out everything that arrived while they did not.
    """
    stage = Stage(session=SESSION, workspace=WORKSPACE, markdown=True)

    _ = stage.push(AssistantDelta(session=SESSION, turn=1, text="half a "), width=80)
    waiting = stage.push(AssistantDelta(session=SESSION, turn=1, text="sentence"), width=80, draw=False)

    assert waiting.said.window == (Shown("half a", "assistant"),), "the block stands where it was last drawn"
    drawn = stage.push(AssistantDelta(session=SESSION, turn=1, text=" whole"), width=80)
    assert drawn.said.window == (Shown("half a sentence whole", "assistant"),), (
        "and the frame that is drawn lays out the whole of it, not only what arrived after the last one"
    )


def test_a_change_is_said_without_its_difference_when_asked() -> None:
    stage = _stage(diff=False)

    frame = stage.push(
        Changed(session=SESSION, tool="write_file", revision="a" * 40, paths=("n.txt",), patch="+new\n-old")
    )

    assert _lines(frame) == ("write_file changed 1 path (aaaaaaaa)",), (
        "that something changed is a fact about the workspace; how much of it a screen shows is not"
    )


def test_a_patch_longer_than_a_screen_is_cut_where_it_stops_being_readable() -> None:
    """A change is read by the person watching, so its length is a question about a screen.

    Past one screen a difference stops being something to look at. What is left out is counted and the
    version it is kept under is named, so the rest is askable — a row that only said "more" would be a
    difference nobody could reach.
    """
    patch = "\n".join(f"+line {index}" for index in range(DIFF_ROWS + 7))

    rows = render(Changed(revision="b" * 40, patch=patch), diff=True)

    assert len(rows) == 1 + DIFF_ROWS + 1, "the heading, one screen of rows, and the row that says how many"
    assert rows[-1].text == f"… 7 more rows in {'b' * 8}", "the rest is counted, and named where it lives"


def test_one_patch_row_says_which_of_three_things_it_is() -> None:
    patch = "--- a/n.txt\n+++ b/n.txt\n@@ -1 +1 @@\n-old\n+new\n shared"

    rows = render(Changed(patch=patch))

    assert [shown.role for shown in rows[1:]] == [
        "assistant",
        "assistant",
        "assistant",
        "removed",
        "added",
        "assistant",
    ], "the patch's own headers are not content, and a shared line is neither added nor removed"


def test_a_workspace_is_named_by_its_end_because_that_is_what_names_it() -> None:
    assert workspace_label("/home/somebody/builds/notes", home="/home/somebody") == "~/builds/notes"
    assert workspace_label("/tmp/builds/notes") == "/tmp/builds/notes"
    assert workspace_label("/very/long/path/that/goes/on/builds/notes") == "…/builds/notes", (
        "the end says which workspace, and the front is what has to go"
    )
    assert workspace_label("/home/somebody", home="/home/somebody") == "/home/somebody", (
        "one's own home is spelled out, since there is nothing left of it to shorten"
    )


def test_a_row_this_client_worked_out_is_a_notice_because_the_kernel_did_not_say_it() -> None:
    frame = _stage().push(TurnStarted(session=SESSION, turn=1))

    assert [shown.role for shown in frame.told] == ["notice"], (
        "a row this client worked out is not the conversation, which is why it goes to the notices"
    )


def test_a_bar_is_only_drawn_where_a_lane_can_carry_one() -> None:
    drawn = _stage(decorated=True).push(TurnStarted(session=SESSION, turn=1))
    plain = _stage().push(TurnStarted(session=SESSION, turn=1))

    assert _texts(drawn)[0].startswith(f"{BAR} "), "a terminal gets the bar"
    assert BAR not in _texts(plain)[0] and CORNER not in _texts(plain)[0], (
        "and a stream that is not one gets only the words"
    )


def _window(frame: Frame) -> tuple[str, ...]:
    """What a frame is still saying, as the text of each row it draws over itself."""
    return tuple(shown.text for shown in frame.said.window)


def test_a_block_a_prompt_interrupted_is_not_said_a_second_time() -> None:
    """The prompt drew a row where the block stood, so only the words that came after it are drawn again."""
    stage = Stage(session=SESSION, markdown=True)

    first = stage.push(AssistantDelta(session=SESSION, turn=1, text="half a sent"), width=80)
    assert _window(first) == ("half a sent",), "a block being said is drawn over itself"

    stage.disown()
    second = stage.push(AssistantDelta(session=SESSION, turn=1, text="ence, finished."), width=80)

    assert _window(second) == ("ence, finished.",), "and what was read above the prompt's row is not written again"
    assert _lines(stage.push(AssistantText(session=SESSION, turn=1, text="half a sentence, finished."))) == (
        "ence, finished.",
    ), "the tail becomes final, and the whole message it adds up to is not written a second time"


def test_a_cost_row_arriving_mid_answer_waits_until_the_answer_is_whole() -> None:
    """The kernel reports a round's charge before it says what the round answered.

    Written where it arrives, it would land inside the block being drawn and be taken back with it on the
    next frame. Landing the block first is worse: the last of the answer is still in there, and it becomes
    final rows that the whole message then lays out again — which is one answer readable twice, with the
    tally standing between the copies.
    """
    stage = Stage(session=SESSION, markdown=True)
    _ = stage.push(AssistantDelta(session=SESSION, turn=1, text="the answer"), width=80)

    mid = stage.push(Usage(session=SESSION, turn=1, prompt=10, completion=5, cached=None), width=80)
    assert _lines(mid) == (), "a row for the round does not land inside the answer it is about"

    done = stage.push(AssistantText(session=SESSION, turn=1, text="the answer"), width=80)
    assert _lines(done) == ("the answer", "Turn 1 tokens 10+5"), (
        "the answer is said once, and the cost of the round follows it"
    )


def test_a_prompt_on_a_stream_that_cannot_move_its_cursor_drops_nothing() -> None:
    """A plain lane has written none of what it holds, so the tail is still owed to the file or the pipe."""
    stage = Stage(session=SESSION)
    _ = stage.push(AssistantDelta(session=SESSION, turn=1, text="half a sent"))

    stage.disown()

    assert _lines(stage.push(AssistantDelta(session=SESSION, turn=1, text="ence\n"))) == ("half a sentence",), (
        "the line is written when it is finished, whatever a prompt did in between"
    )
