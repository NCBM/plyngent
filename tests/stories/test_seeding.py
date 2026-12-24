"""Starting a conversation from another one's text: what a compaction into a fresh session is.

The copy is the projection — the messages a model would have been given — so it carries
no grants, no todo, no route and no name. That is the whole point of having it: a conversation can be
continued under a name of its own without inheriting anything a person agreed to in the other one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent.wire.command import Submit
from plyngent.wire.event import TurnFinished
from plyngent_creative.model import text

from .driver import SESSION

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from tests.stories.driver import Story

    type Scripted = Callable[..., Awaitable[Story]]


async def _one_exchange(story_with: Scripted) -> Story:
    """A conversation with one thing said and one answer: two messages on the chain."""
    story = await story_with(text("first"), text("second"))
    await story.type("one")
    await story.finished()
    return story


async def test_invalid_session_options_leave_the_prompt_in_the_current_conversation(story_with: Scripted) -> None:
    story = await _one_exchange(story_with)
    await story.type("/new --seed-from main --seed-from e4 --seed-from e5 --session homelab")
    await story.wrote("Use --seed-from SESSION [--seed-from ENTRY] (default: latest)")
    await story.type("/compact --replaces e4")
    await story.wrote("Use --replaces FIRST --replaces LAST")
    await story.type("/new work --session homelab")
    await story.wrote("Use a name alone for a fresh conversation")
    await story.type("two")
    await story.until("second")
    assert len(story.requests()) == 2
    assert story.requests()[1].messages[0].text == "one"


async def test_a_single_seed_copies_the_latest_exchange(story_with: Scripted) -> None:
    story = await _one_exchange(story_with)
    await story.type("/new --seed-from main --session homelab")
    await story.until("[homelab] Seeded 2 messages from main")
    await story.type("/open --session copy --seed-from homelab")
    await story.until("[copy] Seeded 2 messages from homelab")
    await story.type("/history copy")
    await story.wrote("assistant: first")


async def test_a_new_conversation_can_start_from_another_ones_text(story_with: Scripted) -> None:
    """The seeded session is a conversation of its own whose text is somebody else's, in order."""
    story = await _one_exchange(story_with)
    read_from = len(story.screen())

    await story.type("/new --session work --seed-from main --seed-from e4")
    await story.until("[work] Seeded 2 messages from main")
    assert story.screen()[read_from:] == ("[work] Seeded 2 messages from main",)

    read_from = len(story.notices())
    await story.type("/history work")
    await story.wrote("e6 user: one", "e7 assistant: first")
    assert story.notices()[read_from:] == ("e6 user: one", "e7 assistant: first"), (
        "the same text, written down as rows of the new conversation"
    )


async def test_what_was_copied_is_what_the_next_turn_is_given(story_with: Scripted) -> None:
    """The copy is a history: a turn continues from it as from its own."""
    story = await _one_exchange(story_with)
    await story.type("/new --session work --seed-from main --seed-from e4")
    await story.until("[work] Seeded 2 messages from main")
    other = await story.another_client()
    rows = await other.trajectory("work")

    assert other.submit(Submit(session="work", text="two", begin_after=rows[-1].id))
    async for event in other.events():
        if isinstance(event, TurnFinished):
            break

    # The turn ran on the other connection; the story reads what its own model was asked.
    assert [message.text for message in story.requests()[-1].messages] == ["one", "first", "two"], (
        "the copied text came first, because it is that conversation's history"
    )


async def test_a_seed_naming_an_entry_that_is_not_there_copies_nothing(story_with: Scripted) -> None:
    """One act, all or nothing: a conversation half-filled with somebody else's text is unaccountable."""
    story = await _one_exchange(story_with)
    read_from = len(story.screen())

    await story.type("/new --session work --seed-from main --seed-from e9")
    await story.until("[work] Seed refused: no entry")

    assert story.screen()[read_from:] == (
        "[work] Seed refused: no entry 'e9' in session main: only a row that exists can be copied from",
    )


async def test_a_seed_that_was_refused_leaves_no_conversation_behind(story_with: Scripted) -> None:
    """A refusal is not a half-open session: an empty conversation would be a worse answer than a reason."""
    story = await _one_exchange(story_with)
    read_from = len(story.screen())

    await story.type("/new --session work --seed-from main --seed-from e9")
    await story.type("/sessions")
    await story.until("[work] Seed refused: no entry", "Sessions: > main (e4)")

    assert story.screen()[read_from:] == (
        "[work] Seed refused: no entry 'e9' in session main: only a row that exists can be copied from",
        "Sessions: > main (e4)",
    ), "the refused conversation is not being served, and the one that was copied from still ends where it did"


async def test_a_conversation_that_is_already_open_is_not_seeded_again(story_with: Scripted) -> None:
    """Copying into a conversation a turn could be using would land beside that turn."""
    story = await _one_exchange(story_with)
    await story.type("/new --session work --seed-from main --seed-from e4")
    await story.until("[work] Seeded 2 messages from main")
    read_from = len(story.screen())

    await story.type("/new --session work --seed-from main --seed-from e4")
    await story.until("work is already open here")

    assert story.screen()[read_from:] == (
        "[work] Seed refused: work is already open here, so nothing was copied into it",
    )


async def test_a_seeded_conversation_does_not_inherit_what_was_agreed_in_the_other(story_with: Scripted) -> None:
    """The text travels; the settings do not. ``/grants`` is the one of them a person can see."""
    story = await _one_exchange(story_with)
    await story.type("/new --session work --seed-from main --seed-from e4")
    read_from = len(story.notices())

    await story.type("/grants work")
    await story.wrote("Nothing outside this workspace is allowed")

    assert story.notices()[read_from:] == ("Nothing outside this workspace is allowed",)


async def test_the_conversation_the_text_came_from_is_untouched(story_with: Scripted) -> None:
    """A copy: the session that was copied is where it was, and says the same thing."""
    story = await _one_exchange(story_with)

    await story.type("/new --session work --seed-from main --seed-from e4")

    assert [row.preview for row in await story.client.trajectory(SESSION)] == ["", "", "one", "first", ""], (
        "main holds what it held, and the copy lives under its own name"
    )
