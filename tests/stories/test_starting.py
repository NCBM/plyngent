"""Starting the program, asking it what it can do, and leaving it again."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from plyngent.cli.profile import write
from plyngent.config import load
from plyngent.kernel.failure import Failure
from plyngent.kernel.turn import Turn
from plyngent_creative.model import Failing, text
from tests.loopback import answered
from tests.stories.driver import Story

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from tests.loopback import Site

    type Scripted = Callable[..., Awaitable[Story]]


async def test_starting_says_nothing_and_costs_nothing(story: Story) -> None:
    assert story.screen() == (), "coming up is not something the kernel says"
    assert story.notices() == (), "and it does not ask the person anything either"


async def test_the_listing_is_the_kernels_own_table(story: Story) -> None:
    await story.type("/help")
    await story.wrote("Anything else you type is a message")

    listing = story.notices()
    assert listing[0] == "Commands you can type:"
    assert listing[-2] == "Anything else you type is a message"
    assert listing[-1].startswith("A message said while a turn is running waits for that turn to end"), (
        "and the keys a person has while a turn runs are said where the keys are said"
    )
    for word in ("/open", "/close", "/cancel", "/sessions", "/submit"):
        assert any(line.strip().startswith(word) for line in listing), word
    for word in ("/new [NAME]", "/switch [<session>]"):
        assert any(line.strip().startswith(word) for line in listing), word
    assert any(line.strip().startswith("/model [list [--persist] [--endpoint] | use [<model>]]") for line in listing), (
        "and the word that chooses a model is not an alias of anything"
    )
    assert not any(line.strip().startswith("/set-model") for line in listing), "a tag is not a word"


async def test_one_command_can_describe_itself(story: Story) -> None:
    await story.type("/open --help")
    await story.wrote("Usage: open", "Start a conversation")

    written = "\n".join(story.notices())
    assert written.startswith("Usage: open")
    assert "--session" in written, "the arguments come from the kernel's own schema"
    assert "Start a conversation" in written


async def test_a_word_nobody_has_is_a_complaint_and_not_a_message(story: Story) -> None:
    await story.type("/nope")
    await story.wrote("no command /nope here; /help lists the ones there are")

    assert story.screen() == (), "a complaint is not a kernel event, so stdout stays empty"
    assert story.notices() == ("no command /nope here; /help lists the ones there are",)


async def test_ctrl_d_leaves_with_zero(story: Story) -> None:
    await story.press("ctrl-d")

    assert await story.stop() == 0


async def test_the_kernel_leaving_ends_the_program_and_says_why(story: Story) -> None:
    story.connection.stop("going down")
    await story.until("The kernel is leaving: going down")

    assert story.screen() == ("The kernel is leaving: going down",)
    assert await story.stop() == 0


async def test_one_message_is_a_whole_run(story_with: Scripted) -> None:
    """``-p`` is the same loop with a different goodbye: one message, one turn, and the code."""
    story = await story_with(text("an answer"), once="say something")

    assert story.questions() == (), "a message is not a question, and nothing had to be agreed to"
    assert await story.stop() == 0
    assert story.screen() == ("Turn 1 started (chat)", "an answer", "Turn 1 finished")


async def test_a_run_whose_turn_failed_leaves_with_one(story_with: Scripted) -> None:
    """The turn's failure is the run's error: a pipe has to be able to tell it from an answer."""
    story = await story_with(Failing(Failure.TIMEOUT, "nobody answered"), turn=Turn(retry_depth=0))

    await story.type("a thought")
    await story.until("Turn 1 failed")

    assert await story.stop() == 1


def _configured(tmp_path: Path, base: str) -> tuple[Path, Path]:
    """A file naming one endpoint, and the profile that remembers which of its ids to ask for.

    The route is chosen by this client as it starts, so the file says only where the endpoint is; the id
    is the frontend's own memory, and a run that found none would stop to say which word to type instead
    of asking anything.
    """
    config = tmp_path / "config.toml"
    _ = config.write_text(
        f'[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "{base}/v1"\n'
        '\n[route.models."m"]\nmax_output = 8\n'
        f'\n[journal]\npath = "{(tmp_path / "journal.db").as_posix()}"\n',
        encoding="utf-8",
    )
    profile = tmp_path / "profile.toml"
    write(profile, route="one", model="m")
    return config, profile


async def test_the_one_message_of_a_script_is_asked_of_the_endpoint_the_run_chose(
    tmp_path: Path, transport: str, serve: Callable[[], Site]
) -> None:
    """A conversation that never chose is pointed somewhere before its first message is sent.

    The kernel takes a route at a turn's next request, and a script's one message has no earlier line to
    wait behind: it goes out in the same breath as the opening, and comes back "No route answers this
    session" with the line lost. What says it arrived is the body the endpoint was handed, and this run
    asks the routes' own model — a scripted one would answer from nowhere in particular.
    """
    site = serve()
    config, profile = _configured(tmp_path, site.says(answered({}, say="an answer")))
    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        config=load(config),
        profile=profile,
        choosing=True,
        once="say something",
    )
    try:
        assert await story.stop() == 0
        assert "an answer" in story.screen()
        assert site.asked == ["/v1/chat/completions"], "the message reached the endpoint, once"
        messages = cast("list[dict[str, str]]", site.bodies[0]["messages"])
        assert messages[-1] == {"role": "user", "content": "say something"}
    finally:
        await story.close()


async def test_the_first_line_of_a_pipe_is_asked_of_the_endpoint_the_run_chose(
    tmp_path: Path, transport: str, serve: Callable[[], Site]
) -> None:
    """A pipe has no line before its first one either, and the same wait holds that one too.

    Every later line waits behind an answer, so the race is only ever the first: a person's line is
    typed after the screen has said where the conversation stands, and a pipe's is in the queue before
    the program has read anything at all.
    """
    site = serve()
    config, profile = _configured(tmp_path, site.says(answered({}, say="an answer")))
    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        config=load(config),
        profile=profile,
        choosing=True,
        typed="say something",
    )
    try:
        await story.finished()

        assert await story.stop() == 0
        assert site.asked == ["/v1/chat/completions"], "the line reached the endpoint, once"
        messages = cast("list[dict[str, str]]", site.bodies[0]["messages"])
        assert messages[-1] == {"role": "user", "content": "say something"}
    finally:
        await story.close()
