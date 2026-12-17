"""A model that thinks before it answers: what a person reads, and what the next round is told.

Thinking is two things at once, and the second is the one that is not a preference: a round that thought
and then asked for a tool has to carry its thinking into the next request, or a thinking endpoint refuses
the request. So the story that matters asserts the *second* request, and the ones about the screen assert
that a thought is readable as what it is.

What a thought is: a field of the answer the model gave, so it belongs to that round, and the journal keeps
it whatever a screen was told to draw. How much of it is *drawn* is the client's own ``[display]`` table, and
how far back it *travels* into a later request is `[turn] trim_old_thinking`. The stories below are the
display's three answers — nothing at all, a viewport that scrolls and is taken down, and the block that
stays where it was written — and the trim's, which is about a request and never about the log.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from plyngent.config import load
from plyngent.kernel.model import Assistant, Call, Reply, Thought
from plyngent.kernel.trail import TrimOldThinking
from plyngent.kernel.turn import Turn
from plyngent_creative.model import Streamed, text
from tests.loopback import Answer, sse
from tests.stories.driver import Story

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    type Scripted = Callable[..., Awaitable[Story]]


async def test_a_pipe_is_given_the_answer_and_not_the_thinking(story_with: Scripted) -> None:
    """A lane that cannot move its cursor has no viewport to scroll a thought in.

    The setting a run that says nothing gets is ``last5``, and a stream cannot take a row back — so a pipe
    is written the conversation, and the thinking stays in the journal where it still goes back to the
    model. ``full`` is the one setting that writes it here, and a story below says what that looks like.
    """
    story = await story_with(Reply(text="the answer", thoughts=(Thought(text="looking first"),)))

    await story.type("say something")
    await story.finished()

    assert story.screen() == (
        "Turn 1 started (chat)",
        "the answer",
        "Turn 1 finished",
    ), "a lane with one color has no way to say which half of the answer a line came from"


async def test_a_screen_is_shown_what_the_model_thought_before_its_answer(story_with: Scripted) -> None:
    """The other lane, and the setting that keeps the thinking: a block of its own, before the answer."""
    story = await story_with(
        Reply(text="the answer", thoughts=(Thought(text="looking first"),)), markdown=True, thoughts="full"
    )

    await story.type("say something")
    await story.finished()

    read = "\n".join(story.screen())
    assert "looking first" in read, "the thinking is drawn, and in its own kind of line"
    assert read.index("looking first") < read.index("the answer"), "before the answer, because it came first"


async def test_a_thought_is_read_as_lines_while_it_is_still_being_thought(story_with: Scripted) -> None:
    """The same screen, arriving a piece at a time: a line appears when it is whole, as an answer's does."""
    story = await story_with(
        Streamed(
            thought=("one ", "two\nthree"),
            pieces=("four",),
            reply=Reply(text="four", thoughts=(Thought(text="one two\nthree"),)),
        ),
        markdown=True,
        thoughts="full",
    )

    await story.type("say something")
    await story.finished()

    read = "\n".join(story.screen())
    assert "one two" in read and "three" in read, "the thought is gathered into lines the way an answer is"
    assert read.index("three") < read.index("four"), "and it is finished before what it led to begins"
    assert "one two\nthree" not in read, "a line is not written twice, once per fragment"


async def test_a_thought_scrolls_past_in_a_viewport(story_with: Scripted) -> None:
    """A slow model on the screen that says nothing: the thinking is there, and none of it is kept."""
    ready = asyncio.Event()
    story = await story_with(
        Streamed(
            thought=("thinking about it\n", "and about it again\n"),
            pieces=("the answer",),
            reply=Reply(text="the answer", thoughts=(Thought(text="thinking about it\nand about it again\n"),)),
            ready=ready,
        ),
        markdown=True,
    )

    await story.type("say something")
    await story.until("thinking about it")

    assert "thinking about it" in "\n".join(story.screen()), "a viewport is drawn while the thinking goes on"
    ready.set()
    await story.finished()
    assert story.screen()[-2].endswith("the answer"), "and what the next frame draws where it stood is the answer"


async def test_a_hidden_thought_is_never_written_at_all(story_with: Scripted) -> None:
    story = await story_with(
        Reply(text="the answer", thoughts=(Thought(text="looking first"),)), markdown=True, thoughts="hide"
    )

    await story.type("say something")
    await story.finished()

    read = "\n".join(story.screen())
    assert "looking first" not in read, "a run that hid the thinking is not given it"
    assert "the answer" in read, "and the words it led to are written as they always were"


async def test_a_round_that_thought_hands_its_thinking_to_the_next_one(story_with: Scripted) -> None:
    """The acceptance: the second request carries the first round's thinking, signature and all.

    A model that thinks and then asks for a tool is the case a thinking endpoint refuses when the
    thinking went missing, so this is asserted on the request.
    """
    story = await story_with(
        Reply(
            text="checking",
            calls=(Call(id="c1", tool="glob_paths", arguments='{"pattern":"*"}'),),
            thoughts=(Thought(text="the directory first", signature="s1"),),
        ),
        text("done"),
    )

    await story.type("what is here?")
    await story.finished()

    first, second = story.requests()
    assert second.messages[1] == Assistant(
        text="checking",
        calls=(Call(id="c1", tool="glob_paths", arguments='{"pattern":"*"}'),),
        thoughts=(Thought(text="the directory first", signature="s1"),),
    ), "the round is given back as it was, because the endpoint reads it that way"
    assert len(first.messages) == 1, "and the request before it had one message and no thinking to give back"


async def test_an_older_turns_thinking_stops_travelling_when_the_rule_says_so(story_with: Scripted) -> None:
    """The tool round this turn is in keeps its thinking; the turn before it stops carrying its own.

    Two requests of one turn are enough to see both halves: the first carries no thinking at all, and
    the second carries the round it is continuing. The first request of the *next* turn is where the
    earlier turn's thinking is dropped — which is the rule, and no loss, because the log keeps it.
    """
    story = await story_with(
        Reply(
            text="checking",
            calls=(Call(id="c1", tool="glob_paths", arguments='{"pattern":"*"}'),),
            thoughts=(Thought(text="the directory first", signature="s1"),),
        ),
        Reply(text="one file", thoughts=(Thought(text="one thing to say"),)),
        Reply(text="asked again", thoughts=(Thought(text="another look"),)),
        turn=Turn(trim_old_thinking=TrimOldThinking.EAGER),
    )

    await story.type("what is here?")
    await story.finished(1)
    await story.type("and now?")
    await story.finished(2)

    _first, second, third = story.requests()
    assert second.messages[1].thoughts == (Thought(text="the directory first", signature="s1"),), (
        "the round the first turn was still in keeps its thinking, sealed and all"
    )
    assert [message.thoughts for message in third.messages if isinstance(message, Assistant)] == [(), ()], (
        "the second turn's first request carries none of the first turn's thinking, and the log still has it"
    )


async def test_a_run_told_to_draw_thinking_that_was_sent_none_says_so_under_debug(story_with: Scripted) -> None:
    """A viewport with nothing in it and a run told to hide the thinking are one picture, and only
    ``--debug`` tells them apart — with the one fact this client can vouch for.

    The endpoint is asked and answers without any reasoning, and nothing here claims to know why. What
    a person is owed under ``--debug`` is that the run noticed, and where it said nothing without the flag.
    """
    plain = await story_with(Reply(text="the answer"), markdown=True, thoughts="last5")
    await plain.type("say something")
    await plain.finished()

    assert "carried no thinking" not in "\n".join(plain.notices()), (
        "without the flag, a run that drew nothing says nothing"
    )

    spoken = await story_with(Reply(text="the answer"), markdown=True, thoughts="last5", debug=True)
    await spoken.type("say something")
    await spoken.finished()

    assert "its answer carried no thinking" in "\n".join(spoken.notices()), (
        "with it, the row is on the notices beside the tally of the turn that earned it"
    )


async def test_a_run_that_drew_thinking_owes_no_explanation_under_debug(story_with: Scripted) -> None:
    story = await story_with(
        Reply(text="the answer", thoughts=(Thought(text="looking first"),)), markdown=True, thoughts="full", debug=True
    )

    await story.type("say something")
    await story.finished()

    assert "carried no thinking" not in "\n".join(story.notices()), "there was something to draw, and it was drawn"


async def test_a_responses_stream_is_read_on_the_screen_while_it_is_thought(
    tmp_path: Path, transport: str, serve
) -> None:
    """A real endpoint's frames reach the rows this screen drew while the thought is still arriving.

    The endpoint holds the stream open after the first line it thought, so the screen showing that line
    before the answer exists is the only explanation of how it got there. The request is a ``responses``
    one, with the effort the file declared, and the completed answer is its own last frame.
    """
    gate = threading.Event()
    thought = "looking first\nstill looking"
    said = "the answer"
    whole = {
        "status": "completed",
        "output": [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": thought}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": said}]},
        ],
    }
    frames = (
        (sse("response.reasoning_text.delta", {"delta": "looking first\n"}), None),
        (sse("response.reasoning_text.delta", {"delta": "still looking"}), gate),
        (sse("response.output_text.delta", {"delta": said}), None),
        (sse("response.completed", {"response": whole}), None),
    )
    site = serve()
    base = site.says(Answer(frames=frames))
    config = tmp_path / "config.toml"
    _ = config.write_text(
        f'[[route]]\nname = "local"\ndialect = "responses"\nbase = "{base}"\n'
        '[route.models."m"]\nmax_output = 64\n'
        '[route.models."m".thinking]\nshape = "effort"\nlevel = "high"\n'
        f'\n[journal]\npath = "{(tmp_path / "journal.db").as_posix()}"\n',
        encoding="utf-8",
    )

    story = await Story.start(tmp_path / "workspace", transport=transport, config=load(config), markdown=True)
    try:
        await story.type("say something")
        await story.until("looking first")
        assert "the answer" not in "\n".join(story.screen()), "the answer could not be on the screen before it was sent"
        gate.set()
        await story.finished()
        read = "\n".join(story.screen())
        assert read.index("looking first") < read.index("the answer"), (
            "the thought is drawn before the answer it led to"
        )
        assert site.asked == ["/responses"]
        assert site.bodies[0]["stream"] is True
        assert site.bodies[0]["reasoning"] == {"effort": "high"}
    finally:
        gate.set()
        await story.close()
