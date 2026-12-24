"""A conversation that stops fitting the route it is on: what is put aside, and what is said about it.

A budget is invisible until it acts, and when it acts it does things a person can see: it writes a
checkpoint — a prune row, and the line the model reads about it — and, when nothing can be put aside, it
ends the turn at the wall, and no request a provider would reject is sent. Both are stories, because both
are things this program does to a conversation somebody is having.

Every window here is computed, never remembered: a route's room is set against what this program's own
prompt measures *now* (:func:`_standing`) and against the size of the message the story sends, so a
section added to the playbook or a tool declaration added to the table moves the windows with it. A
number copied from a measurement is a test that fails for a reason its author never meant.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from plyngent.kernel.budget import estimate
from plyngent.kernel.lm.caps import Caps
from plyngent.kernel.lm.route import ModelEntry, Route
from plyngent.kernel.model import Assistant, Call, Reply, Request, Result, User
from plyngent.kernel.model import Usage as Cost
from plyngent.kernel.prompt import PromptPlan
from plyngent.kernel.trail import Condensed, Notice, Summary, Withheld
from plyngent_creative.model import calling, text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from tests.stories.driver import Story

    type Scripted = Callable[..., Awaitable[Story]]

CONDENSED = re.compile(r"Window e\d+ condensed \((\d+) results?\)")
"""The budget's act on the screen: the row, and how many results stopped travelling in full."""

NOTICED = re.compile(r"Notice e\d+ written: \d+ results? sent without (?:its|their) text")
"""And the line the model is owed about it, said at the boundary where it can be read."""

LONG = "x" * 20_000
"""An answer long enough that keeping it would not leave room for another one: five thousand tokens."""

WIDE = "y" * 20_000
"""A file whose one read is the size of an answer: the largest thing a round can come back with."""

HUGE = "y" * 54_000
"""An answer no summary of it could be sent whole: thirteen and a half thousand tokens, which is more than
the room a compaction has once its own instruction is counted.
"""


MAX_OUTPUT = 64
"""What every route here gives the answer: taken off the top of the window, so a room is a window minus it."""


def _route(name: str, *, room: int, limit: int = 0, max_input: int = 0) -> Route:
    """One endpoint with this much room for a request. Nothing answers at it: the scripted model does."""
    return Route(
        name=name,
        dialect="messages",
        base=f"http://{name}.invalid/v1",
        models=(
            ModelEntry(
                name="m",
                caps=Caps(
                    max_output=MAX_OUTPUT,
                    context_window=room + MAX_OUTPUT if room else 0,
                    context_limit=limit,
                    max_input=max_input,
                ),
            ),
        ),
    )


def _size(request: Request) -> int:
    """What one request this program built is counted as: the same measure the turn makes its decision on."""
    return estimate(request.messages, system=request.system, tools=request.tools)


def _file(story: Story, name: str, content: str) -> Path:
    """A file in the story's workspace, put there before the story says anything."""
    path = story.workspace / name
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(content, encoding="utf-8")
    return path


async def _measured(
    story_with: Scripted,
    *replies: Reply,
    said: tuple[str, ...],
    answer: str = "probe",
    wide: str = "",
) -> tuple[int, ...]:
    """What every request of one run is counted as, read from requests the kernel built itself.

    A window is chosen against a size, and the size of this program's own round is a fact that moves: every
    tool declaration and every section of the playbook is in it. Taking it from live requests — with a route
    that has no limit, so nothing is condensed — is the one measurement that cannot go stale. ``wide`` puts
    the big file there first, so a run about tool output is measured with the tool group it needs.
    """
    story = await story_with(*replies, text(answer), routes=(_route("probe", room=0),), route="probe")
    try:
        if wide:
            _ = _file(story, "big.txt", wide)
            await story.require("fs")
        for index, one in enumerate(said, 1):
            await story.type(one)
            await story.finished(index)
        return tuple(_size(request) for request in story.requests())
    finally:
        await story.close()


async def _sized(
    story_with: Scripted,
    *replies: Reply,
    said: tuple[str, ...],
    answer: str = "probe",
) -> int:
    """What the request after *said* rounds is counted as."""
    return (await _measured(story_with, *replies, said=said, answer=answer))[len(said) - 1]


async def test_a_conversation_that_outgrows_its_window_keeps_what_was_said(story_with: Scripted) -> None:
    """Room is made out of tool output, and never out of a word anybody said.

    The room is one token short of what the second request is counted as with the first round's result in
    it, measured from a round this program built: what has to give is that one result's text, and the
    person's line, the call, and the answer the model gave it all stay. That is the whole difference from a
    prune, which takes a stretch out — a conversation whose own words leave it is not a conversation.
    """
    read = calling("read", {"path": "big.txt"})
    sizes = await _measured(
        story_with, read, text("read it"), text("done"), said=("a first question", "a second question"), wide=WIDE
    )
    room = sizes[2] - 1
    assert room >= sizes[1], "the room has to hold the first turn as it was written, or nothing is measurable"
    story = await story_with(read, text("read it"), text("done"), routes=(_route("roomy", room=room),), route="roomy")
    _ = _file(story, "big.txt", WIDE)

    await story.type("a first question")
    await story.finished(1)
    await story.type("a second question")
    await story.finished(2)
    await story.until("Window e")

    assert story.requests()[0].messages == (User(text="a first question"),), (
        "the first request carried the whole conversation, because it fitted"
    )
    assert any(CONDENSED.fullmatch(line) for line in story.screen()), (
        f"the checkpoint says what it took: {story.screen()!r}"
    )
    assert any(NOTICED.fullmatch(line) for line in story.screen()), (
        f"and the model is owed a line about it: {story.screen()!r}"
    )
    said = story.requests()[-1].messages
    assert User(text="a first question") in said, "the person's own line is still in the request"
    assert [message.text for message in said if isinstance(message, Assistant) and message.text] == ["read it"], (
        f"and so is the answer the model gave: {said!r}"
    )
    results = [message for message in said if isinstance(message, Result)]
    assert len(results) == 1 and results[0].tool == "read", f"the call it answers is still there: {said!r}"
    assert "characters of this result are kept in the log" in results[0].text, (
        f"and the result travels as a line saying how long it was: {results[0]!r}"
    )


@pytest.mark.parametrize("summary", [False, True])
async def test_a_long_turn_keeps_the_latest_batch_and_condenses_earlier_reads(
    story_with: Scripted, summary: bool
) -> None:
    read = calling("read", {"path": "big.txt"})
    sizes = await _measured(story_with, read, read, said=("inspect",), wide=WIDE)
    route = _route("limited", room=(sizes[1] + sizes[2]) // 2)
    story = await story_with(read, read, text("done"), routes=(route,), route="limited")
    _ = _file(story, "big.txt", WIDE)
    trail = story.host.trail
    if summary:
        root = await trail.append(story.session, Summary(text="previous work"))
        await story.type(f"/travel {root.id}")
    await story.type("inspect")
    await story.finished()
    messages = story.requests()[-1].messages
    assert User(text="inspect") in messages
    first, second = [m for m in messages if isinstance(m, Result)]
    assert "characters of this result are kept in the log" in first.text
    assert WIDE in second.text
    rows = await trail.entries(story.session)
    originals = [row for row in rows if isinstance(row.payload, Result)]
    assert [row.payload.targets for row in rows if isinstance(row.payload, Condensed)] == [(originals[0].id,)]
    assert all(WIDE in row.payload.text for row in rows if isinstance(row.payload, Result))


async def test_retry_preserves_a_result_that_the_model_has_yet_to_receive(story_with: Scripted) -> None:
    read = calling("read", {"path": "big.txt"})
    sizes = await _measured(story_with, read, said=("inspect",), wide=WIDE)
    story = await story_with(read, routes=(_route("limited", room=sizes[1] - 1),), route="limited")
    _ = _file(story, "big.txt", WIDE)
    await story.type("inspect")
    await story.until("Turn 1 failed")
    await story.type("/retry")
    await story.until("Turn 2 failed")
    assert len(story.requests()) == 1
    assert not any(isinstance(row.payload, Condensed) for row in await story.host.trail.entries(story.session))


async def test_a_route_that_counts_a_quarter_more_is_measured_at_what_it_charged(story_with: Scripted) -> None:
    """The characters were only ever a guess, and the provider's own count of the same payload is the fix.

    The route charges a quarter more than this build counted the request it answered, and the room is what
    this build counts the second turn with no correction at all: the uncorrected reading fits it and the
    corrected one does not, so a condensation on the second turn is the correction being in force. The
    result is big enough that shedding it still fits, which is what makes the two readings comparable.
    """
    read = calling("read", {"path": "big.txt"})
    sizes = await _measured(
        story_with,
        read,
        text("read it"),
        text("done"),
        said=("a first question", "a second question"),
        wide=WIDE,
    )
    charged = sizes[1] * 5 // 4
    story = await story_with(
        read,
        Reply(text="read it", usage=Cost(prompt=charged)),
        text("done"),
        routes=(_route("roomy", room=sizes[2]),),
        route="roomy",
    )
    _ = _file(story, "big.txt", WIDE)

    await story.type("a first question")
    await story.finished(1)
    await story.type("a second question")
    await story.finished(2)
    await story.until("Window e")

    assert any(CONDENSED.fullmatch(line) for line in story.screen()), (
        f"what this build counted fitted the room, and what the route charged did not: {story.screen()!r}"
    )
    assert User(text="a first question") in story.requests()[-1].messages, "and nothing was pruned to get there"


async def test_new_leaves_a_full_conversation_behind(story_with: Scripted) -> None:
    room = await _sized(story_with, text(HUGE), said=("first",))
    story = await story_with(text(HUGE), text("new answer"), routes=(_route("roomy", room=room),), route="roomy")
    await story.type("first")
    await story.finished()
    await story.type("again")
    await story.until("Try /compact")
    await story.type("/new")
    await story.type("next")
    await story.until("new answer")
    assert len(story.requests()) == 2
    assert story.requests()[-1].messages == (User(text="next"),)


async def test_retries_keep_the_fold_and_both_speakers_across_old_prunes(story_with: Scripted) -> None:
    story = await story_with(routes=(_route("roomy", room=20000),), route="roomy")
    trail, session = story.host.trail, story.session
    question = User(text=HUGE * 2)
    answer = Assistant(text="answer", calls=(Call(id="a", tool="read"),))
    first = await trail.append(session, question)
    second = await trail.append(session, answer, begin_after=first.id)
    result = await trail.append(session, Result(call="a", tool="read", text=HUGE), begin_after=second.id)
    parent = (await trail.append(session, Assistant(text="finished"), begin_after=result.id)).id
    for target in (first.id, second.id):
        old = Withheld(targets=(target,), reason="budget")
        parent = (await trail.append(session, old, begin_after=parent)).id
    await story.type(f"/travel {parent}")
    await story.type("continue")
    await story.until("Turn 1 failed")
    for turn in (2, 3):
        await story.type("/retry")
        await story.until(f"Turn {turn} failed")
    rows = await trail.entries(session)
    assert [row.payload.targets for row in rows if isinstance(row.payload, Condensed)] == [(result.id,)]
    messages = await trail.derive(session, rows[-1].id)
    assert tuple(messages[:2]) == (question, answer)
    assert not story.requests()


async def test_a_summary_cut_keeps_only_results_with_their_calls(story_with: Scripted) -> None:
    story = await story_with(text("summary"), routes=(_route("roomy", room=12000),), route="roomy")
    calls = (Call(id="a", tool="read"), Call(id="b", tool="read"))
    recent = Assistant(text="recent", calls=(Call(id="c", tool="read"),))
    result = Result(call="c", tool="read", text="kept")
    parent = None
    for row in (
        Assistant(text=HUGE * 3, calls=calls),
        Result(call="a", tool="read", text=HUGE * 3),
        Notice(text="between results", summary="notice"),
        Result(call="b", tool="read", text="orphan"),
        recent,
        result,
    ):
        parent = (await story.host.trail.append(story.session, row, begin_after=parent)).id
    await story.type(f"/travel {parent}")
    await story.type("/compact")
    await story.until("Summary e")
    assert story.requests()[-1].messages[:-1] == (recent, result)


async def test_context_reports_both_budgets_without_a_turn(story_with: Scripted) -> None:
    route = _route("wide", room=200_000, limit=20_000, max_input=80_000)
    story = await story_with(routes=(route,), route="wide")
    await story.type("/context")
    await story.wrote("Conversation input: 19,936", "context_limit: 20,000 (model)", "Summary input: 80,000")
    assert not story.requests()


async def test_input_capacity_also_bounds_a_summary(story_with: Scripted) -> None:
    route = _route("wide", room=200_000, max_input=20_000)
    story = await story_with(text(HUGE * 3), routes=(route,), route="wide")
    await story.type("first")
    await story.finished()
    await story.type("/compact")
    await story.until("Turn 2 failed (limit)")
    await story.type("second")
    await story.until("Turn 3 failed (limit)")
    assert len(story.requests()) == 1


async def test_summary_reserves_room_for_the_final_cut_notice(story_with: Scripted) -> None:
    plan = PromptPlan()
    recent = User(text="keep this")
    system, instruction = plan.summarize("", dropped=2)
    room = estimate((recent, User(text=instruction)), system=system)
    story = await story_with(text("summary"), routes=(_route("small", room=room),), route="small", prompt=plan)
    parent = None
    for row in (User(text=HUGE), Assistant(text="one more answer"), recent):
        parent = (await story.host.trail.append(story.session, row, begin_after=parent)).id
    await story.type(f"/travel {parent}")
    await story.type("/compact")
    await story.until("Summary e")
    assert story.requests()[-1].messages == (recent, User(text=instruction))


async def test_a_summary_can_read_past_the_working_limit(story_with: Scripted) -> None:
    route = _route("wide", room=200_000, limit=20_000)
    story = await story_with(text(HUGE * 3), text("summary"), routes=(route,), route="wide")
    await story.type("first")
    await story.finished()
    await story.type("second")
    await story.until("Turn 2 failed (limit)")
    await story.type("/retry")
    await story.until("Turn 3 failed (limit)")
    await story.type("/compact")
    await story.until("Summary e")
    assert len(story.requests()) == 2
    assert story.requests()[-1].messages[:-1] == (User(text="first"), Assistant(text=HUGE * 3), User(text="second"))


async def test_an_instruction_alone_cannot_replace_the_conversation(story_with: Scripted) -> None:
    huge = HUGE * 2
    room = await _sized(story_with, text(huge), said=("a first question",))
    story = await story_with(text(huge), routes=(_route("roomy", room=room),), route="roomy")

    await story.type("a first question")
    await story.finished()
    await story.type("/compact")
    await story.until("Turn 2 failed", "/compact --text")

    assert len(story.requests()) == 1
    assert not any("Summary e" in line for line in story.screen())


async def test_a_conversation_that_cannot_fit_at_all_ends_at_the_wall(story_with: Scripted) -> None:
    """The floor: a window that cannot hold this program's own prompt is not a conversation to prune.

    Pruning to nothing would be a request carrying an instruction and no history, which is not what the
    person asked for; sending it would be a provider saying no. Saying so is the third answer.
    """
    story = await story_with(text("hello"), routes=(_route("narrow", room=1),), route="narrow")

    await story.type("hi")
    await story.until("Turn 1 failed")

    failed = [line for line in story.screen() if line.startswith("Turn 1 failed")]
    assert failed and "limit" in failed[0], f"the turn says where it stopped: {story.screen()!r}"
    assert "needs" in failed[0] and "holds" in failed[0], "and how big it was against how big the room is"
    assert story.requests() == (), "nothing was sent: a request that cannot be read back is not worth making"
