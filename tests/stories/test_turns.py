"""A turn: what the model is asked, what it answers, what the calls did, and what stops it.

Every story here says what the model replies, because a turn is the one thing the kernel cannot do on
its own — and a reply it did not script fails the story, with no answer invented. What is
asserted is still only faces outside the boundary: the lines on the screen, what the model was asked, the
disk, and the exit code.
"""

from __future__ import annotations

import json
import os
import re
import signal
import sys
from typing import TYPE_CHECKING

import pytest

from plyngent.cli.policy import Policy
from plyngent.kernel.catalog import RESIDENT
from plyngent.kernel.failure import Failure
from plyngent.kernel.model import Assistant, Call, Reply, Result, Stop, Thought, User
from plyngent.kernel.trail import Attempt, Consent
from plyngent.kernel.turn import Turn
from plyngent.wire.ask import Selection
from plyngent.wire.command import Open, Steer, Submit
from plyngent_creative.model import Failing, Held, calling, text
from tests import repositories

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from tests.stories.driver import Story

    type Scripted = Callable[..., Awaitable[Story]]


async def test_a_typed_line_becomes_a_turn_and_the_answer_is_read(story_with: Scripted) -> None:
    story = await story_with(text("the first line is the title"))

    await story.type("look at the README")
    await story.finished()

    assert story.screen() == (
        "Turn 1 started (chat)",
        "the first line is the title",
        "Turn 1 finished",
    )
    (asked,) = story.requests()
    assert asked.messages == (User(text="look at the README"),), "the model saw the person's line"


async def test_the_model_is_given_the_conversation_so_far(story_with: Scripted) -> None:
    story = await story_with(text("one"), text("two"))

    await story.type("first")
    await story.finished(1)
    await story.type("second")
    await story.finished(2)

    first, second = story.requests()
    assert first.messages == (User(text="first"),)
    assert second.messages == (
        User(text="first"),
        Assistant(text="one"),
        User(text="second"),
    ), "the second turn continues the chain the first one left, and nothing had to be handed over"


async def test_an_answer_that_says_nothing_is_a_turn_that_failed(story_with: Scripted) -> None:
    """A reply that neither says nor asks anything is not a row: nothing was answered, so the turn says so.

    An endpoint can answer with a well-formed body that carries no message and no call, and writing that
    into the history is the worst of the three outcomes — the chain then holds an answer nobody can read,
    the round after it asks the same question again, and a person is told the turn finished. So the turn
    ends saying the model answered nothing, the row that would have held the silence is never written, and
    the line that asks again is what the chain holds.
    """
    story = await story_with(Reply(), text("the second one"))

    await story.type("the first question")
    await story.until("Turn 1 failed")

    assert story.screen()[-1] == (
        "Turn 1 failed (protocol): the model answered with nothing: no words, and no call to run"
    )
    rows = [row.payload for row in await story.host.trail.entries(story.session)]
    assert not [row for row in rows if isinstance(row, Assistant)], "the silence is not a row in the history"
    (attempt,) = [row for row in rows if isinstance(row, Attempt)]
    assert (attempt.failure, attempt.retry) == ("protocol", "never"), "in the words a program switches on"

    await story.type("the question again")
    await story.finished(2)
    _first, second = story.requests()
    assert second.messages == (
        User(text="the first question"),
        User(text="the question again"),
    ), "so the round after it asks the question the failed one could not have answered"


async def test_the_model_is_offered_the_residents_and_told_what_is_missing(story_with: Scripted) -> None:
    story = await story_with(text("ok"))

    await story.type("what can you do?")
    await story.finished()

    (asked,) = story.requests()
    names = [tool.name for tool in asked.tools]
    assert names == sorted(names), "the block sits in front of the prompt, so its order is the name's"
    assert set(names) == {*RESIDENT, "ask_user"}, "what it always has, plus what the client offers"
    assert asked.system.rsplit("\n\n", 1)[-1] == (
        "8 more groups (31 tools): code(1), document(1), fs(8), net(1), process(6), session(1), subagent(7), "
        "vcs(6) — use tool_require(group=…) to add one"
    ), "and the last section says what it is not seeing, because a group nobody mentions cannot be asked for"


async def test_a_call_runs_and_the_model_reads_what_it_said(story_with: Scripted) -> None:
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "hi"}),
        text("written"),
    )

    await story.type("write a note")
    await story.answer("y")
    await story.finished()

    screen = story.screen()
    assert screen[:4] == (
        "Turn 1 started (chat)",
        "Calling write_file",
        "write_file ok: wrote 2 chars to notes.txt",
        "Took 0 ms",
    ), "what the person sees first: the turn, the call, what came of it, and what it cost"
    assert screen[-2:] == ("written", "Turn 1 finished"), "and the difference does not displace the answer"
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "hi", "the call did what it said"

    first, second = story.requests()
    assert first.messages == (User(text="write a note"),)
    person, answered, came_back = second.messages
    assert person == User(text="write a note")
    assert isinstance(answered, Assistant), "the answer that asked for the call is in the history as it was made"
    assert [call.tool for call in answered.calls] == ["write_file"], "calls and text travel in one message"
    assert isinstance(came_back, Result)
    assert (came_back.tool, came_back.text) == ("write_file", "wrote 2 chars to notes.txt"), (
        "the model is told what came of the call, which is what makes a second call possible"
    )


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
async def test_a_call_that_changed_a_path_shows_the_version_it_was_kept_under(story_with: Scripted) -> None:
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "hi"}),
        text("written"),
    )

    await story.type("write a note")
    await story.answer("y")
    await story.finished()

    assert re.fullmatch(r"write_file changed 1 path \([0-9a-f]{8}\)", story.screen()[4]), (
        "then what the call left different — the version's own id, so a person can ask for it again"
    )


async def test_a_second_message_is_refused_while_a_turn_is_running(story_with: Scripted) -> None:
    """The kernel refuses a second turn however the message arrives, which is what the client holds lines for.

    A client typing finds this out before the message goes (:meth:`_hold`), so this one is sent straight
    down the connection: the rule is the kernel's, and a client that queues is one client.
    """
    held = Held(text("about time"))
    story = await story_with(held)

    await story.type("a first thought")
    await story.until("Turn 1 started")
    assert story.client.submit(Submit(session=story.session, text="and another"))
    await story.until("Turn refused: a turn is already running")

    assert story.screen() == (
        "Turn 1 started (chat)",
        "Turn refused: a turn is already running in this session (turn 1 is in the way)",
    ), "the refusal names the turn in the way, and no second turn started"

    held.ready.set()
    await story.finished(1)

    assert story.screen()[-2:] == ("about time", "Turn 1 finished")


async def test_a_message_typed_while_a_turn_runs_waits_and_then_goes(story_with: Scripted) -> None:
    """Enter sends a message, and during a turn that message waits here.

    It goes when the turn in front of it ends, one per turn: the message that goes starts the next turn,
    and a refusal would have thrown the line away for a rule this client knows before sending.
    """
    held = Held(text("about time"))
    story = await story_with(held, text("the second answer"))

    await story.type("a first thought")
    await story.until("Turn 1 started")
    await story.type("and another")
    await story.wrote("1 message waiting for the turn to end")

    assert story.notices()[-1] == "1 message waiting for the turn to end", "the line is waiting, and it says so"
    assert not [row for row in story.screen() if row.startswith("Turn 2")], "no second turn was asked for"

    held.ready.set()
    await story.finished(1)
    await story.finished(2)

    assert [row for row in story.screen() if row.startswith("Turn ")] == [
        "Turn 1 started (chat)",
        "Turn 1 finished",
        "Turn 2 started (chat)",
        "Turn 2 finished",
    ], "and it went the moment the turn in front of it was over"
    assert User(text="and another") in story.requests()[1].messages, (
        "the second turn asks the model the line that was waiting, once"
    )


async def test_the_steer_key_says_the_line_to_the_turn_that_is_running(story_with: Scripted) -> None:
    """The same line with the steer key on it joins turn 1, and nothing waits and no second turn starts."""
    held = Held(text("the second answer"))
    story = await story_with(calling("read", {"path": "notes.txt"}), held, text("the third answer"))
    _ = (story.workspace / "notes.txt").write_text("one\ntwo\n", encoding="utf-8")

    await story.type("read the note")
    await story.asked(2)
    await story.steer("and then say goodnight")
    await story.type("/running")
    await story.wrote("Turn 1 chat is running")

    held.ready.set()
    await story.finished()

    assert not [row for row in story.screen() if "waiting" in row], "nothing was held: the line was a steer"
    said = [message for message in story.requests()[2].messages if message == User(text="and then say goodnight")]
    assert len(said) == 1, "the turn that was running read the line, at the seam between two of its rounds"
    assert [row for row in story.screen() if "Turn 1 started" in row] == ["Turn 1 started (chat)"], (
        "and no second turn was asked of a kernel that refuses one"
    )


async def test_a_line_said_to_a_running_turn_is_read_by_its_next_round(story_with: Scripted) -> None:
    """A steer joins the turn that is in flight: the next request reads it, and no second turn starts.

    The seam between two rounds is the one place a row can be added, so that is where the line is written:
    the model was already asked what it asked, and what it reads next includes what the person has said.
    """
    held = Held(text("the second answer"))
    story = await story_with(calling("read", {"path": "notes.txt"}), held, text("the third answer"))
    _ = (story.workspace / "notes.txt").write_text("one\ntwo\n", encoding="utf-8")

    await story.type("read the note")
    await story.asked(2)
    assert story.client.submit(Steer(session=story.session, text="and then say goodnight"))
    await story.type("/running")
    await story.wrote("Turn 1 chat is running")

    held.ready.set()
    await story.finished()

    (_first, _second, third) = story.requests()
    said = [message for message in third.messages if message == User(text="and then say goodnight")]
    assert len(said) == 1, "the line the person said while the turn ran is what the model reads next, once"
    assert any(isinstance(message, Result) and message.tool == "read" for message in third.messages), (
        "and the call that had already gone out was not taken back: its result is on the chain the steer joins"
    )
    assert [row for row in story.screen() if "Turn 1 started" in row] == ["Turn 1 started (chat)"], (
        "and it joined that turn: no second turn started"
    )


async def test_a_line_said_where_no_turn_is_running_has_nothing_to_join(story_with: Scripted) -> None:
    """A steer is about the turn in flight, so a conversation with none is told there is none."""
    story = await story_with(text("hello"))

    assert story.client.submit(Steer(session=story.session, text="does this go anywhere"))
    await story.until("Turn refused")

    assert story.screen() == (
        "Turn refused: no turn is running here to say that to: a line said between turns is a message of its own",
    ), "the refusal says where a line said between turns belongs, and no turn was started for it"


async def test_a_person_can_ask_which_turn_is_working(story_with: Scripted) -> None:
    """The one fact between a turn's start and its end that a client cannot work out for itself.

    A turn begins because a command said so and ends because an event says so, and in between only the
    kernel knows: the word answers with the turn that is running, and with nothing once it is done — the
    answer the plain lane waits on before it leaves.
    """
    held = Held(text("about time"))
    story = await story_with(held)

    await story.type("a first thought")
    await story.until("Turn 1 started")
    read_from = len(story.notices())
    await story.type("/running")
    await story.wrote("Turn 1 chat is running")

    running = story.notices()[read_from:]
    assert len(running) == 1, "the turn is named while it runs"
    assert re.fullmatch(r"Turn 1 chat is running for (?:\d+ ms|\d+(?:\.\d+)?s|\d+m\d{2}s|\d+h\d{2}m)", running[0]), (
        "and says how long it has been running"
    )

    held.ready.set()
    await story.finished()
    read_from = len(story.notices())
    await story.type("/running")
    await story.wrote("Nothing is running in this conversation")

    assert story.notices()[read_from:] == ("Nothing is running in this conversation",), (
        "and a conversation with nothing in flight says so, where silence would say nothing"
    )


async def test_an_aside_answers_beside_the_conversation_and_stays_out_of_it(story_with: Scripted) -> None:
    """``/btw`` costs one request and one answer, and the next turn is sent the conversation it had before.

    The rows are in the log — that is where an answer lives — and what makes them an aside is that the
    projection a model is given walks past them, until somebody says to keep them.
    """
    story = await story_with(text("first answer"), text("second answer"))

    await story.type("/btw what about Tuesday")
    await story.answer("n")
    await story.until("Turn 1 finished")
    await story.type("carry on")
    await story.finished(turn=2)

    _aside, next_turn = story.requests()
    assert [message.text for message in next_turn.messages] == ["carry on"], (
        "the aside is not part of the conversation the next request carries"
    )
    assert story.questions()[0].prompt == "Keep this in the main conversation?"
    assert story.questions()[0].default is False, "and an empty line keeps it out, which is the quiet answer"


async def test_an_aside_that_failed_is_not_asked_again(story_with: Scripted) -> None:
    """The kinds a turn is asked again for are about a request meeting the world, and a retry turn is an
    ordinary one: asking again for an aside would write an answer the aside was reading only.
    """
    story = await story_with(Failing(Failure.STREAM, "the stream stopped early"))

    await story.type("/btw what about Tuesday")
    await story.until("Turn 1 failed")

    assert not any("auto-retry" in line for line in story.screen()), "no retry was promised"
    assert len(story.requests()) == 1, "and nothing was asked again"


async def test_a_kept_aside_joins_the_conversation_from_then_on(story_with: Scripted) -> None:
    """A yes to that question writes one row, and a projection below it reads the aside's own rows."""
    story = await story_with(text("first answer"), text("second answer"))

    await story.type("/btw what about Tuesday")
    await story.answer("y")
    await story.until("Turn 1 finished")
    await story.type("carry on")
    await story.finished(turn=2)

    _aside, next_turn = story.requests()
    assert [message.text for message in next_turn.messages] == ["what about Tuesday", "first answer", "carry on"]


async def test_an_aside_is_offered_only_what_writes_nothing(story_with: Scripted) -> None:
    """The tools of an aside are the ones no call could change anything with — a property."""
    story = await story_with(text("one"))

    await story.type("/btw what can you see")
    await story.answer("n")
    await story.finished()

    (aside,) = story.requests()
    offered = {tool.name for tool in aside.tools}
    assert "write_file" not in offered, "a tool that writes is not offered to a turn that changes nothing"
    assert "read" in offered, "and the ones that only read are"


async def test_an_aside_refuses_a_tool_for_what_it_does_and_says_where_the_call_belongs(
    story_with: Scripted,
) -> None:
    """A turn that writes nothing withholds every mutating tool, so the refusal says that.

    Which group a tool is in is the answer to a question this turn cannot act on either: ``tool_require``
    changes the session, so showing a group is one of the things an aside does not do.
    """
    story = await story_with(
        Reply(
            calls=[
                Call(id="write", tool="write_file", arguments=json.dumps({"path": "notes.txt", "content": "hi"})),
                Call(id="show", tool="tool_require", arguments=json.dumps({"group": "fs"})),
                Call(id="read", tool="listdir", arguments=json.dumps({"path": "."})),
            ]
        ),
        text("read it instead"),
    )

    await story.type("/btw write the note")
    await story.answer("n")
    await story.finished()

    (_, aside) = story.requests()
    said = [message.text for message in aside.messages if isinstance(message, Result)]
    assert said == [
        "'write_file' changes something, and this turn writes nothing. Make this call in the conversation itself.",
        "'tool_require' changes something, and this turn writes nothing. Make this call in the conversation itself.",
        "'listdir' is in the 'fs' group, and this turn writes nothing. Make this call in the conversation itself.",
    ], "each call is refused for what kept it out, and told where it is possible"


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill sends SIGINT as a termination on Windows")
async def test_a_signal_is_the_stop_a_key_is(story_with: Scripted) -> None:
    """A run reading a pipe has no key to press, so the same intention arrives as a signal and means the same.

    The signal is raised by the story at its own process, which is the only way to have one arrive: what
    is under test is that the loop answers it with a ``Cancel``, so the turn says
    why it stopped and the session takes the next message.
    """
    was = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        story = await story_with(Held(text("too late")), text("the next one"))

        await story.type("something slow")
        await story.asked()
        _ = os.kill(os.getpid(), signal.SIGINT)
        await story.until("Turn 1 finished: you stopped it")
        await story.type("try again")
        await story.finished(2)

        assert story.screen()[-2:] == ("the next one", "Turn 2 finished"), (
            "the request was stopped by the signal, and the program is still here"
        )
    finally:
        _ = signal.signal(signal.SIGINT, was)


async def test_ctrl_c_stops_the_request_and_the_session_is_usable_again(story_with: Scripted) -> None:
    story = await story_with(Held(text("too late")), text("the next one"))

    await story.type("something slow")
    await story.asked()
    await story.press("ctrl-c")
    await story.until("Turn 1 finished: you stopped it")
    await story.type("try again")
    await story.finished(2)

    assert story.screen() == (
        "Turn 1 started (chat)",
        "Turn 1 finished: you stopped it",
        "Turn 2 started (chat)",
        "the next one",
        "Turn 2 finished",
    ), "the request was stopped, the turn said why, and the session took the next message"


async def test_ctrl_g_at_a_question_refuses_that_call_and_stops_only_the_turn_it_belongs_to(
    story_with: Scripted,
) -> None:
    """The abort key at a question is an answer *and* a stop: the refusal, then the turn, and no more.

    What it may not be is a stop for later. The press is carried by the answer it gave, so the kernel
    reads a refused call and then a stopped turn — and the turn after it, which is a turn of its own, is
    left alone, and a key somebody pressed over an earlier question does not stop it.
    """
    story = await story_with(
        calling("delete_path", {"path": "notes.txt", "permanent": True, "intention": "take it back"}),
        text("the next one"),
    )
    (story.workspace / "notes.txt").write_text("hi", encoding="utf-8")
    await story.require("fs")

    await story.type("take the note back")
    await story.asked()
    await story.press("ctrl-g")
    await story.until("Turn 1 finished: you stopped it")
    await story.type("never mind")
    await story.finished(2)

    rows = await story.host.trail.entries(story.session)
    asked = [entry.payload for entry in rows if isinstance(entry.payload, Consent)]
    assert [(row.tool, row.by) for row in asked] == [("delete", "human")], (
        "the call that was up was put to the person, and the key was the answer it gave"
    )
    assert story.screen()[-3:] == ("Turn 2 started (chat)", "the next one", "Turn 2 finished"), (
        "and the turn after it is a turn of its own, stopped by nothing"
    )


async def test_a_denylisted_program_is_put_to_the_person_before_it_runs(story_with: Scripted) -> None:
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["rm", "notes.txt"]}], "intention": "clear the note"}),
        text("understood"),
    )

    await story.type("delete the note")
    await story.answer("Deny once")
    await story.finished()

    (question,) = story.questions()
    assert isinstance(question, Selection)
    assert "'rm'" in question.prompt, "the question names the program it is about"
    assert question.scope.startswith("1/r0/tool-1"), "and it belongs to the call that asked it"
    assert story.screen()[1:3] == (
        "Calling execute: clear the note",
        "execute refused: the human did not allow running 'rm'",
    ), "the model's own reason is shown, and the refusal is what came of the call"
    (_, second) = story.requests()
    refusal = second.messages[-1]
    assert isinstance(refusal, Result) and refusal.tool == "execute"


async def test_a_retry_asks_again_and_repeats_no_call(story_with: Scripted) -> None:
    """``/retry`` is one more request against the chain."""
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "one"}),
        Failing(Failure.TIMEOUT, "nobody answered"),
        text("asked again"),
        turn=Turn(retry_depth=0),
    )
    await story.require("fs")

    await story.type("write it")
    await story.answer("y")
    await story.until("Turn 1 failed")

    await story.type("/retry")
    await story.until("asked again")

    assert "Turn 2 started (retry)" in story.screen(), "the turn kind is said, and it is nobody's chat"
    asked = story.requests()[-1]
    assert [type(message) for message in asked.messages] == [User, Assistant, Result], (
        "the retry adds no line of its own: it asks with the chain the failed turn left"
    )
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "one", (
        "and the call already made is not made again"
    )


async def test_a_turn_past_what_the_kernel_can_run_is_refused_and_not_queued(story_with: Scripted) -> None:
    """`[turn] running` is the process's budget, and being over it is an answer now."""
    held = Held(text("the first answer"))
    story = await story_with(held, text("the second answer"), turn=Turn(running=1))

    await story.type("one")
    await story.until("Turn 1 started")
    assert story.client.submit(Open(session="other")), "the connection was already gone"
    await story.opened()
    assert story.client.submit(Submit(session="other", text="two")), "and so was the turn it asked for"
    await story.until("Turn refused")

    assert "already running 1 turns" in "\n".join(story.screen()), (
        "the second conversation is told the ceiling, not left waiting behind it"
    )

    held.ready.set()
    await story.finished(1)
    assert story.client.submit(Submit(session="other", text="two, once there is room"))
    await story.until("the second answer")

    assert any("the second answer" in line for line in story.screen()), "and with a place free the same turn runs"


# -- the round wall -------------------------------------------------------------------------------


async def test_a_turn_stops_at_the_round_wall_and_says_both_numbers(story_with: Scripted) -> None:
    """`[turn] rounds` is a wall, and the sentence names how far the turn got and what the number was.

    Hard is the default, because an ordinary program that wrote a number down meant it: a model that keeps
    asking for one more tool is exactly the shape that would otherwise go round for ever, and nothing
    inside the loop could stop it. The kind is ``WALL``, its own word: a window that ran out is not a
    request somebody refused as too large, and a turn a person stopped is not a failure at all.
    """
    story = await story_with(
        calling("read", {"path": "notes.txt"}),
        calling("read", {"path": "notes.txt"}),
        turn=Turn(rounds=2),
    )

    await story.type("keep looking")
    await story.until("Turn 1 failed")

    failed = [line for line in story.screen() if line.startswith("Turn 1 failed")]
    assert failed and "failed (wall)" in failed[0], f"the turn says where it stopped: {story.screen()!r}"
    assert "ran 2 rounds" in failed[0] and "2 rounds this program runs" in failed[0], (
        f"and both numbers are in that one sentence: {failed[0]!r}"
    )
    assert len(story.requests()) == 2, "nothing was asked past the number"


async def test_a_turn_asks_again_for_a_cut_answer_unless_it_was_told_not_to(story_with: Scripted) -> None:
    """A cut answer is asked again, and `[turn] retry_depth` is the count every request here is held to:
    zero is the reading every other `[turn]` number gives it, so the cut answer is the turn's last word.
    """
    story = await story_with(Reply(text="half a sen", stop=Stop.LENGTH), turn=Turn(retry_depth=0))

    await story.type("say something long")
    await story.finished()

    assert len(story.requests()) == 1, "nothing was asked again"


async def test_a_cut_answer_is_asked_again_and_what_it_said_stays(story_with: Scripted) -> None:
    """The answer that ran out of room is kept, and the request after it is the same conversation: the model
    reads the sentence it was cut in the middle of and finishes it.

    The count is `[turn] retry_depth`, the same number every other request in a turn is held to, so the
    ladder here is not a second setting: two cut answers and a whole one are three requests when the
    depth allows two more.
    """
    cut = Reply(text="half a sen", stop=Stop.LENGTH)
    story = await story_with(cut, cut, text("half a sentence, and then the rest"), turn=Turn(retry_depth=2))

    await story.type("say something long")
    await story.finished()

    assert len(story.requests()) == 3, "the two cut answers and the one that finished the sentence"
    shown = "\n".join(story.screen())
    assert "half a sen" in shown and "and then the rest" in shown, shown
    asked = [message.text for message in story.requests()[-1].messages if isinstance(message, Assistant)]
    assert "half a sen" in asked, "the cut answer is in the history the next request reads"


async def test_a_cut_answer_with_nothing_in_it_spends_the_same_ladder(story_with: Scripted) -> None:
    """An answer that ran out of room and said nothing has no sentence to continue: the request is asked
    again as it was, and ``limit`` is the kind it ends with when the ladder is spent."""
    empty = Reply(text="", stop=Stop.LENGTH)
    story = await story_with(empty, empty, turn=Turn(retry_depth=1))

    await story.type("say something long")
    await story.until("Turn 1 failed")

    assert len(story.requests()) == 2, "one retry, which is what the depth allows"
    assert "failed (limit)" in story.screen()[-1], f"and the end names the kind: {story.screen()!r}"
    assert "Turn 1 answer was cut short (length)" in story.screen()


@pytest.fixture
def short_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the real cancellable wait for stories that run through the retry."""
    monkeypatch.setattr("plyngent.kernel.retry.FIRST", 0.1)


@pytest.mark.usefixtures("short_retry")
async def test_thinking_alone_at_the_output_limit_retries_the_same_request(story_with: Scripted) -> None:
    cut = Reply(text="", thoughts=(Thought(text="working"),), stop=Stop.LENGTH)
    story = await story_with(cut, text("complete"), turn=Turn(retry_depth=1))
    await story.type("finish")
    await story.finished()
    first, second = story.requests()
    assert first.messages == second.messages == (User(text="finish"),)
    assert "complete" in story.screen()


@pytest.mark.usefixtures("short_retry")
async def test_a_complete_tool_request_resets_retry_depth_and_backoff(story_with: Scripted) -> None:
    failure = Failing(Failure.NETWORK, "disconnected")
    story = await story_with(
        failure, calling("listdir", {"path": "."}), failure, text("done"), turn=Turn(retry_depth=1)
    )
    await story.type("list files")
    await story.finished()
    assert sum("auto-retry 1/1 in 0.1s" in line for line in story.screen()) == 2
    _, _, failed, recovered = story.requests()
    assert failed.messages == recovered.messages
    assert sum(isinstance(message, Result) for message in recovered.messages) == 1


@pytest.mark.usefixtures("short_retry")
async def test_a_truncated_reply_keeps_the_previous_failure_in_the_retry_count(story_with: Scripted) -> None:
    story = await story_with(
        Failing(Failure.NETWORK, "disconnected"), Reply(text="part", stop=Stop.LENGTH), turn=Turn(retry_depth=1)
    )
    await story.type("write")
    await story.finished()
    assert len(story.requests()) == 2


@pytest.mark.usefixtures("short_retry")
async def test_a_failure_the_world_may_lift_is_asked_again_after_a_wait(story_with: Scripted) -> None:
    """A turn that could not reach the model is tried again, and the wait is said before it starts.

    The same request is asked again, so nothing of the person's line is repeated: the retry continues
    the chain the failed turn left, and the person is told how long the silence will last.
    """
    story = await story_with(Failing(Failure.BUSY, "local answered 429: slow down"), text("it worked"))

    await story.type("a thought")
    await story.until("Turn 1 auto-retry 1/4 in 0.1s")
    await story.finished(1, patience=15)

    assert story.screen() == (
        "Turn 1 started (chat)",
        "Turn 1 auto-retry 1/4 in 0.1s (local answered 429: slow down)",
        "it worked",
        "Turn 1 finished",
    ), "the turn stays open: the wait it sits through, the answer, and its own end"
    first, second = story.requests()
    assert first.messages == second.messages, "the retry adds no line of its own"


@pytest.mark.usefixtures("short_retry")
async def test_a_connection_the_wire_dropped_is_asked_again(story_with: Scripted) -> None:
    """A connection that never opened is the world's answer too, so the turn is asked again as it was.

    The sentence is the client's own, because only it knows why the wire said no; what this pins is that
    the kind reaches the same retry as a busy endpoint.
    """
    story = await story_with(
        Failing(Failure.NETWORK, "local could not be reached: connection reset"), text("it worked")
    )

    await story.type("a thought")
    await story.until("Turn 1 auto-retry 1/4 in 0.1s")
    await story.finished(1, patience=15)

    assert "Turn 1 auto-retry 1/4 in 0.1s (local could not be reached: connection reset)" in story.screen()
    assert "it worked" in story.screen(), "the second attempt is the one that answered"


@pytest.mark.skipif(sys.platform == "win32", reason="sh is a POSIX shell")
@pytest.mark.usefixtures("short_retry")
async def test_a_retry_does_not_make_a_call_that_already_ran(story_with: Scripted) -> None:
    """The turn that is asked again reads the chain it left, and the call in it is not made a second time.

    A call that ran before the connection went away has its result written down, so the retry continues
    from that result: one line reaches the file, and one question reaches the person. The shell is the
    witness on purpose — this build asks about one every time, so a call made twice would be two asks.
    """
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["sh", "-c", "echo one >> count.txt"]}], "intention": "note it"}),
        Failing(Failure.NETWORK, "local could not be reached: connection reset"),
        text("done"),
    )

    await story.type("leave a note")
    await story.answer("y")
    await story.until("Turn 1 auto-retry 1/4 in 0.1s")
    await story.finished(1, patience=15)

    assert (story.workspace / "count.txt").read_text() == "one\n", "the command ran once"
    assert len(story.questions()) == 1, "and the same call was not put to the person again"
    _asked, _failed, retried = story.requests()
    assert any(isinstance(message, Result) for message in retried.messages), (
        "the retry reads the result the call wrote, which is the thing it must not do twice"
    )


async def test_a_rate_limit_is_waited_out_as_long_as_the_endpoint_asked(story_with: Scripted) -> None:
    """A meter that says how long to wait outranks the ladder, and the wait is said before it starts.

    The turn is stopped during the wait, so what is asserted is the sentence:
    a minute of silence would prove nothing, the number on the screen is the one the endpoint sent.
    """
    story = await story_with(Failing(Failure.RATE, "local answered 429: slow down", after=90.0), text("it worked"))

    await story.type("a thought")
    await story.until("Turn 1 auto-retry 1/4 in 90s")
    await story.press("ctrl-c")
    await story.until("Turn 1 finished: you stopped it")

    assert "Turn 1 auto-retry 1/4 in 90s (local answered 429: slow down)" in story.screen(), (
        "the endpoint's number, and not the ladder's five"
    )


async def test_a_stop_during_the_wait_ends_the_turn_before_it_asks(story_with: Scripted) -> None:
    """The wait sits inside the retried turn, so a stop reaches it and nothing is asked again.

    A wait spent anywhere but under the turn's own address would be a wait nobody can stop: cancelling
    reaches the turn that owns it, and this is that turn's.
    """
    story = await story_with(Failing(Failure.TIMEOUT, "local had not answered"), text("it worked"))

    await story.type("a thought")
    await story.until("Turn 1 auto-retry 1/4 in 5s")
    await story.press("ctrl-c")
    await story.until("Turn 1 finished: you stopped it")

    assert story.screen()[-1] == "Turn 1 finished: you stopped it", "the wait was where the stop landed"
    assert "Turn 1 started (chat)" in story.screen(), "the turn that was stopped is the one that asked"
    assert len(story.requests()) == 1, "no request was made under it"


async def test_a_turn_is_retried_only_as_deep_as_the_program_says(story_with: Scripted) -> None:
    """``[turn] retry_depth = 0`` is no retry at all, the reading every other ``[turn]`` number gives zero."""
    story = await story_with(Failing(Failure.BUSY, "local answered 429: slow down"), turn=Turn(retry_depth=0))

    await story.type("a thought")
    await story.until("Turn 1 failed")

    assert not any("auto-retry" in line for line in story.screen()), "nothing was promised"
    assert len(story.requests()) == 1, "and nothing was asked again"


async def test_a_soft_wall_asks_and_an_answered_window_keeps_the_turn_going(story_with: Scripted) -> None:
    """`[turn] soft` turns the wall into a question, and the person's answer is the new window.

    The rhythm is a window at a time: asked at two, allowed four, and the third
    round ended the work by itself so nothing was asked again.
    """
    story = await story_with(
        calling("read", {"path": "notes.txt"}),
        calling("read", {"path": "notes.txt"}),
        text("that is all"),
        turn=Turn(rounds=2, soft=True),
    )

    await story.type("keep looking")
    await story.answer("another 2 rounds")
    await story.finished()

    (question,) = story.questions()
    assert isinstance(question, Selection), "three answers, so it is a choice, not a yes or a no"
    assert question.options == ("another 2 rounds", "no more limit for this turn", "stop here")
    assert question.default == "another 2 rounds", "and an empty line opens the window it would have anyway"
    assert len(story.requests()) == 3, "the turn went past the wall and finished on its own"

    rows = [row.payload for row in await story.host.trail.entries(story.session)]
    (consent,) = [row for row in rows if isinstance(row, Consent)]
    assert (consent.tool, consent.call, consent.kind, consent.by) == ("", "rounds", "selection", "human"), (
        "the record says the kernel asked this one itself, under the call the wall runs in"
    )


async def test_a_soft_wall_is_answered_by_the_policy_when_nobody_is_there(story_with: Scripted) -> None:
    """`--afk` reaches the choice through its default, so an unattended run keeps the ceiling it was given.

    Nobody in front of the machine answered nothing: the option already in front of them was answered, and
    the screen says which policy did it — which is the whole difference between this and a wall.
    """
    story = await story_with(
        calling("read", {"path": "notes.txt"}),
        calling("read", {"path": "notes.txt"}),
        text("that is all"),
        turn=Turn(rounds=2, soft=True),
        policy=Policy(afk=True),
    )

    await story.type("keep looking")
    await story.finished()

    assert story.questions() == (), "the question never reached a person, because it had an answer in front of it"
    assert "AFK: allowed" in story.notices(), f"and the screen says which policy answered: {story.notices()!r}"
    assert len(story.requests()) == 3, "the window opened, and the turn finished inside it"


async def test_a_soft_wall_that_is_told_to_stop_ends_the_turn_there(story_with: Scripted) -> None:
    """The third answer is a stop, and it is not the same sentence as having nobody answer at all."""
    story = await story_with(
        calling("read", {"path": "notes.txt"}),
        calling("read", {"path": "notes.txt"}),
        turn=Turn(rounds=2, soft=True),
    )

    await story.type("keep looking")
    await story.answer("stop here")
    await story.until("Turn 1 failed")

    failed = [line for line in story.screen() if line.startswith("Turn 1 failed")]
    assert failed and "stopped after 2 rounds" in failed[0], f"a person's stop, said as one: {failed[0]!r}"
    assert len(story.requests()) == 2, "and nothing was asked after it"


async def test_a_turn_with_no_rounds_in_the_file_is_never_counted(story_with: Scripted) -> None:
    """Zero is nobody having said a number, so a program nobody configured runs as long as the model does.

    Four rounds on one line and a fifth that ends the turn: the same shape as the wall story, with the
    wall taken away — which is what makes every story above a story about a number somebody wrote.
    """
    story = await story_with(
        *(calling("read", {"path": "notes.txt"}) for _ in range(4)),
        text("there it is"),
    )

    await story.type("keep looking")
    await story.finished()

    assert story.questions() == (), "and with no number there is nothing to ask about"
    assert len(story.requests()) == 5, "every round the model asked for happened"
