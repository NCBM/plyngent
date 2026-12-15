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

from plyngent.kernel.budget import estimate
from plyngent.kernel.lm.caps import Caps
from plyngent.kernel.lm.route import ModelEntry, Route
from plyngent.kernel.model import Note, Reply, Request, User
from plyngent.kernel.model import Usage as Cost
from plyngent.kernel.trail import NOTICE_MARKER
from plyngent_creative.model import text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from tests.stories.driver import Story

    type Scripted = Callable[..., Awaitable[Story]]

WRITTEN = re.compile(r"Prune e\d+ written \((\d+) withheld\)")
"""The checkpoint on the screen: the row, and how many entries it put aside."""

NOTICED = re.compile(r"Notice e\d+ written: \d+ earlier entries put aside to fit the window")
"""And the line the model is owed about it, said at the boundary where it can be read."""

HIDDEN = (
    "Hidden from you: 2 earlier entries of this conversation, put aside because it outgrew the room this "
    "route gives it. It is still in the log. What you read below is not the whole conversation, so do not "
    "assume that a decision or a result you cannot see did not happen."
)
"""The line the model reads in place of the stretch: what is missing, why, and that the log still has it.
Model-visible, so pinned.
"""

CHECKPOINT = Note(text=f"{NOTICE_MARKER}\n{HIDDEN}")
"""The message a checkpoint puts in front of what is left: the marker, then that line."""

LONG = "x" * 20_000
"""An answer long enough that keeping it would not leave room for another one: five thousand tokens."""

HUGE = "y" * 54_000
"""An answer no summary of it could be sent whole: thirteen and a half thousand tokens, which is more than
the room a compaction has once its own instruction is counted.
"""


MAX_OUTPUT = 64
"""What every route here gives the answer: taken off the top of the window, so a room is a window minus it."""


def _route(name: str, *, room: int) -> Route:
    """One endpoint with this much room for a request. Nothing answers at it: the scripted model does."""
    return Route(
        name=name,
        dialect="messages",
        base=f"http://{name}.invalid/v1",
        models=(ModelEntry(name="m", caps=Caps(max_output=MAX_OUTPUT, context_window=room + MAX_OUTPUT)),),
    )


def _size(request: Request) -> int:
    """What one request this program built is counted as: the same measure the turn makes its decision on."""
    return estimate(request.messages, system=request.system, tools=request.tools)


async def _sized(
    story_with: Scripted,
    *replies: Reply,
    said: tuple[str, ...],
    answer: str = "probe",
) -> int:
    """What the request after *said* rounds is counted as, read from a request the kernel built itself.

    A window is chosen against a size, and the size of this program's own round is a fact that moves: every
    tool declaration and every section of the playbook is in it. Taking it from a live request — with a route
    that has no limit, so nothing is pruned — is the one measurement that cannot go stale.
    """
    story = await story_with(*replies, text(answer), routes=(_route("probe", room=0),), route="probe")
    try:
        for index, one in enumerate(said, 1):
            await story.type(one)
            await story.finished(index)
        return _size(story.requests()[len(said) - 1])
    finally:
        await story.close()


async def test_a_conversation_that_outgrows_its_window_puts_the_oldest_rounds_aside(story_with: Scripted) -> None:
    """It is written down: a row, a line about it, and the entries still there.

    The room is one token short of what the second request is counted as, measured from a round this
    program built: the first round fits and the two together do not, which is the situation this story is
    about.
    """
    room = await _sized(story_with, text(LONG), said=("a first question", "a second question")) - 1
    story = await story_with(text(LONG), text("done"), routes=(_route("roomy", room=room),), route="roomy")

    await story.type("a first question")
    await story.finished(1)
    await story.type("a second question")
    await story.finished(2)
    await story.until("Prune e")

    assert story.requests()[0].messages == (User(text="a first question"),), (
        "the first request carried the whole conversation, because it fitted"
    )
    assert any(WRITTEN.fullmatch(line) for line in story.screen()), (
        f"a checkpoint says what it put aside: {story.screen()!r}"
    )
    assert any(NOTICED.fullmatch(line) for line in story.screen()), (
        f"and the model is owed a line about it: {story.screen()!r}"
    )
    said = story.requests()[-1].messages
    assert said[0] == User(text="a second question"), (
        "the round that no longer fitted is gone from what the model reads"
    )
    assert isinstance(said[1], Note), f"and the hole it left is named: {said!r}"
    assert said[1].text.split("\n")[0] == NOTICE_MARKER
    assert said[1].text.split("\n")[1] == HIDDEN, said[1].text


async def test_a_route_that_counts_three_times_as_much_is_measured_at_what_it_charged(story_with: Scripted) -> None:
    """The characters were only ever a guess, and the provider's own count of the same payload is the fix.

    The route charges one and a half times what the first request looks like to this build, and the room is
    what the second request is counted as with no correction at all: the uncorrected reading fits it and the
    corrected one does not, so a checkpoint on the second turn is the correction being in force, and no
    checkpoint would be it having been written down and never used.
    """
    alone = await _sized(story_with, text(LONG), said=("a second question",))
    looks_like = await _sized(story_with, text(LONG), said=("a first question",))
    charged = looks_like * 3 // 2
    # What a checkpoint leaves behind is that one round and the line the model is owed about it, and the
    # room is that, counted the way the route counts it. Both numbers come from here, so the ratio is the
    # story's own choice and the sizes are this program's.
    residue = (4 * alone + len(CHECKPOINT.text) + 3) // 4
    room = residue * charged // looks_like + 2
    story = await story_with(
        Reply(text=LONG, usage=Cost(prompt=charged)),
        text("done"),
        routes=(_route("roomy", room=room),),
        route="roomy",
    )

    await story.type("a first question")
    await story.finished(1)
    await story.type("a second question")
    await story.finished(2)
    await story.until("Prune e")

    assert story.requests()[0].messages == (User(text="a first question"),), (
        "nothing had been measured yet, so the first request carried the whole conversation"
    )
    said = story.requests()[-1].messages
    assert said[0] == User(text="a second question"), (
        f"and the second one did not fit what this route actually counts: {said!r}"
    )
    assert isinstance(said[1], Note), "which is a checkpoint, and the model is told about it"


async def test_a_summary_of_a_conversation_that_does_not_fit_leaves_the_beginning_out(story_with: Scripted) -> None:
    """A compaction is the one request that cannot be checkpointed to make room for itself.

    So its input is cut instead — from the oldest, since a summary of the part somebody is working on is
    still a summary — and the instruction says so, because a summary written as if the whole conversation
    had been read is worse than a short one. The room is what this program's own first request is counted
    as, which is the least that lets a turn be sent at all, and the answer it was asked with is far too big
    for what is left of it: the instruction fits, and the round behind it does not follow it into the summary.
    """
    huge = HUGE * 2
    room = await _sized(story_with, text(huge), said=("a first question",))
    story = await story_with(text(huge), text("a summary of it"), routes=(_route("roomy", room=room),), route="roomy")

    await story.type("a first question")
    await story.finished()
    await story.type("/compact")
    await story.until("Summary e")

    asked = story.requests()[-1]
    assert asked.system.startswith("You are a professional coding agent"), "a compaction keeps who is writing"
    assert not asked.tools, "and carries no tools: nothing it says is going to be used"
    assert [message.text for message in asked.messages[:-1]] == [], (
        f"nothing of the conversation fitted, so nothing of it was sent: {asked.messages!r}"
    )
    instruction = asked.messages[-1].text
    assert instruction.startswith("2 entries of this conversation did not fit what this route can hold"), instruction
    assert "Write a summary of the conversation above" in instruction, "and the plan's own instruction still ends it"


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
