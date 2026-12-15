"""The children a conversation has made, as the conversation itself is told about them.

A subagent is a conversation of its own, so the first thing this file asks is what a parent can say about
one before any exists: the listing answers with the two counts it is held to, and nothing else. Reading is
free — no question reaches a person — and a tool that reached for the children without declaring them is
refused, which is the one thing a group of its own buys.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent.kernel.model import Result
from plyngent_creative.model import calling, text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from tests.stories.driver import Story

    type Scripted = Callable[..., Awaitable[Story]]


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
    assert "no subagents" in told, told
    assert "0/4 open, 0 opened" in told, "four held and none made, which is what a program nobody configured says"
    assert story.questions() == (), "a listing changes nothing, so nothing is asked"


async def test_the_group_is_not_in_the_table_until_it_is_asked_for(story_with: Scripted) -> None:
    """A tool nobody was shown is a refusal a model can read and act on, which is the disclosure rule."""
    story = await story_with(calling("subagent_list", {}), text("nobody yet"))

    await story.type("who is helping me?")

    told = await _told(story)
    assert "subagent_list" in told, "the refusal names the tool, so the model can ask for its group"
    assert "tool_require" in told, "and the call that would have shown it"
