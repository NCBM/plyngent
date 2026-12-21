"""The children a conversation has made, as the conversation itself is told about them.

A subagent is a conversation of its own, so the first thing this file asks is what a parent can say about
one before any exists: the listing answers with the two counts it is held to, and nothing else. Reading is
free — no question reaches a person — and a tool that reached for the children without declaring them is
refused, which is the one thing a group of its own buys.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent.config import Settings
from plyngent.kernel.model import Result
from plyngent.kernel.subagents import Quota
from plyngent.wire.ask import Severity
from plyngent_creative.model import calling, text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from tests.stories.driver import Story

    type Scripted = Callable[..., Awaitable[Story]]


async def test_a_zero_allowance_asks_before_starting_the_first_child(story_with: Scripted, tmp_path: Path) -> None:
    story = await story_with(
        calling("subagent_open", {"prompt": "review", "intention": "review"}),
        text("finished"),
        config=Settings(journal=tmp_path / "journal.db", subagents=Quota(open_quota=0)),
    )
    await story.require("subagent")
    await story.type("open a reviewer")
    await story.answer("n")
    await story.until("Turn 1 finished")
    (question,) = story.questions()
    assert question.severity is Severity.DANGER
    assert len(story.requests()) == 2, story.screen()
    assert "open_quota" in await _told(story)


async def _told(story: Story, answered: int = 1) -> str:
    """What the model was read about the call the answer carried: the line, then whatever came with it."""
    await story.until("Turn 1 finished")
    said = story.requests()[answered].messages[-1]
    assert isinstance(said, Result), "the answer after a call carries what came of it"
    return said.text


async def test_a_conversation_that_has_made_no_subagent_is_told_so(story_with: Scripted) -> None:
    """The answer is the shape of every later one: the two counts, and no row that would invent a child."""
    story = await story_with(calling("subagent_list", {}), text("nobody yet"))

    await story.require("subagent")

    await story.type("who is helping me?")

    told = await _told(story)
    assert told == "Subagents: 0/4 open, 0 used"
    assert story.questions() == (), "a listing changes nothing, so nothing is asked"


async def test_the_group_is_not_in_the_table_until_it_is_asked_for(story_with: Scripted) -> None:
    """A tool nobody was shown is a refusal a model can read and act on, which is the disclosure rule."""
    story = await story_with(calling("subagent_list", {}), text("nobody yet"))

    await story.type("who is helping me?")

    told = await _told(story)
    assert "subagent_list" in told, "the refusal names the tool, so the model can ask for its group"
    assert "tool_require" in told, "and the call that would have shown it"
