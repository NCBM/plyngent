"""A program started from a file: what the file says is what the kernel is.

The loader's refusals are asserted where they happen (``tests/test_config.py``), because they happen before
a kernel exists and there is nothing on a screen to read. What is left is the half only a run can show: the
route a session asks, the two sections a program replaces, where the conversation is kept, and how much
room the terminals have. Each of these is a value the file chose, read back at the boundary the rest of the
suite already reads — ``request.route``, ``request.system``, the journal, and a refusal's sentence.

A story that names a settings value names its journal in the file as well: the alternative is a kernel
keeping a conversation in the person's own data directory, which is the one thing the suite may not do.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

from plyngent.cli.profile import load as load_profile
from plyngent.config import load
from plyngent.kernel.model import Reply, Thought
from plyngent.kernel.prompt import CORE, PERSONA
from plyngent.kernel.toolresult import Reach
from plyngent.wire.ask import Selection
from plyngent_creative.model import ScriptedModel, calling, text, told
from tests.loopback import listed
from tests.stories.driver import Story

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from plyngent.config import Settings

    type Scripted = Callable[..., Awaitable[Story]]

VCS_TOOLS = ("history", "vcs_branch", "vcs_diff", "vcs_kind", "vcs_log", "vcs_status")
"""The names `tool_require(group="vcs")` shows, in the order the table folds them."""

ROUTES = """[[route]]
name = "one"
dialect = "chat-completions"
base = "http://one.invalid/v1"

[route.models."m"]
max_output = 64

[[route]]
name = "two"
dialect = "messages"
base = "http://two.invalid/v1"

[route.models."m"]
max_output = 64
"""
"""One route a file can declare without a server behind it: the scripted model answers."""


def _settings(tmp_path: Path, body: str, *, journal: str | None = "journal.db", name: str = "config.toml") -> Settings:
    """The settings one written file gives, with the journal placed beside it unless it says otherwise."""
    written = body if journal is None else body + f'\n[journal]\npath = "{(tmp_path / journal).as_posix()}"\n'
    path = tmp_path / name
    _ = path.write_text(written, encoding="utf-8")
    return load(path)


async def test_a_client_points_a_conversation_at_one_of_the_file_s_routes(tmp_path: Path, transport: str) -> None:
    """Nobody in the file says which route answers, so the run that attaches is the one that picks.

    The kernel resolves the name a conversation carries and nothing else, so a file with two routes and no
    favourite is not a file with a hidden one: the client takes the first when it has nobody to ask, says
    so with ``SetRoute``, and the request is posted where the conversation now stands.
    """
    settings = _settings(tmp_path, ROUTES)

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([text("answered")]),
        config=settings,
    )
    try:
        await story.type("a thought")
        await story.asked()

        (asked,) = story.requests()
        (asked,) = story.requests()
        assert asked.route == "one", "the first route the file named, which is what a client with nobody to ask takes"
    finally:
        await story.close()


async def test_a_write_back_asks_the_endpoint_and_writes_what_it_said(tmp_path: Path, transport: str, serve) -> None:
    """``/model list --persist`` asks the route for its ids, and the file becomes that list.

    Three facts, and each of them is somebody's: which ids exist is the endpoint's (one GET), what room one
    gets is this file's, and the writing machine is the kernel's — a frontend at the far end of a socket
    could not have done this itself, which is why the door is the kernel's. A file that described nothing
    is the ordinary new profile, so this is also what makes one of those into a table.
    """
    site = serve()
    base = site.says(listed("alpha", "beta"))
    settings = _settings(
        tmp_path,
        f'[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "{base}/v1"\n',
    )

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([text("answered")]),
        config=settings,
    )
    try:
        await story.type("/model list --persist")
        await story.until("written back to")

        assert site.asked == ["/v1/models"], "the ids are the endpoint's answer, and asking is one request"
        written = (tmp_path / "config.toml").read_text(encoding="utf-8")
        assert "[route.models.alpha]" in written and "[route.models.beta]" in written, (
            "the table is there in the file, not only in the kernel"
        )
    finally:
        await story.close()


async def test_the_endpoint_word_lists_the_ids_the_endpoint_says(tmp_path: Path, transport: str, serve) -> None:
    """``/model list --endpoint`` asks the route itself, and prints what it answered.

    The one read that leaves this machine: a file's table is a description and the ids are the endpoint's
    own fact, so a person trying an endpoint out can see what it has without writing anything down first.
    """
    site = serve()
    base = site.says(listed("alpha", "beta"))
    settings = _settings(
        tmp_path,
        f'[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "{base}/v1"\n'
        '\n[route.models."m"]\nmax_output = 8\n',
    )

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([text("answered")]),
        config=settings,
    )
    try:
        await story.type("/model list --endpoint")
        await story.wrote("one says:", "alpha", "beta")

        assert site.asked == ["/v1/models"], "one question, and it is the listing"
    finally:
        await story.close()


async def test_a_new_profile_offers_the_ids_its_endpoint_says(tmp_path: Path, transport: str, serve) -> None:
    """A route that describes no model is a question about the endpoint, not a prompt to type an id.

    The kernel keeps no list of anybody's models, so the only source there is is the endpoint itself: when
    there is a person in front of the run, the choice is drawn from what it says, and the id they pick is
    the id the next request carries.
    """
    site = serve()
    base = site.says(listed("alpha", "beta"))
    settings = _settings(tmp_path, f'[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "{base}/v1"\n')

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([text("answered")]),
        config=settings,
        choosing=True,
    )
    try:
        await story.answer("beta")
        await story.type("a thought")
        await story.finished()

        (asked,) = story.questions()
        assert isinstance(asked, Selection), "a list to choose from, because the endpoint gave one"
        assert asked.options == ("alpha", "beta") and asked.default == "alpha", "in the order it said them"
        assert site.asked == ["/v1/models"], "one request, and it is the listing"
        assert story.requests()[-1].model == "beta", "and the person's pick is what the endpoint is asked for"
    finally:
        await story.close()


async def test_a_write_back_is_what_the_next_question_answers(tmp_path: Path, transport: str, serve) -> None:
    """The table a write-back just wrote is the table the kernel answers from, with no restart between.

    The ids came from the endpoint and the file is what it wrote, so the process's own answer to "which
    ids does this route have" is a fact it already holds: asking the endpoint again, or waiting for the
    next run, would be a second answer to the question this call just settled.
    """
    site = serve()
    base = site.says(listed("alpha", "beta"))
    settings = _settings(
        tmp_path,
        f'[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "{base}/v1"\n',
    )

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([text("answered")]),
        config=settings,
    )
    try:
        await story.type("/model list --persist")
        await story.until("written back to")
        await story.type("/model list")
        await story.wrote("alpha", "beta")

        assert site.asked == ["/v1/models"], "one ask, and the second read did not repeat it"
    finally:
        await story.close()


async def test_the_persona_and_the_directives_are_the_file_s_own_words(tmp_path: Path, transport: str) -> None:
    """The first and the third section, said by the file, in the place the plan puts them.

    A program that is not this one says who its model is and how its tools
    are to be used, and it says it in the file. The default
    persona and the default playbook are not said as well — a plan carries one section each— and
    the index line still ends the whole thing.
    """
    persona = "You review code and nothing else."
    directives = "Change one thing per commit, and say what proves it."
    settings = _settings(tmp_path, f'[agent]\npersona = "{persona}"\ntool_directives = "{directives}"\n')

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([text("answered")]),
        config=settings,
    )
    try:
        await story.type("a thought")
        await story.asked()

        (asked,) = story.requests()
        sections = asked.system.split("\n\n")
        assert sections[0] == persona, "the first section is the file's persona"
        assert sections[1] == directives, "and the third is its playbook, with no workspace section in between"
        assert PERSONA not in asked.system and CORE not in asked.system, "the defaults are not said as well"
        assert "more groups" in sections[-1], "and the index line still ends the prompt"
    finally:
        await story.close()


async def test_the_journal_the_file_names_is_the_one_a_restart_reads(tmp_path: Path, transport: str) -> None:
    """Where a conversation is kept is the file's answer, so a restart finds it there.

    The second run is a second program: a new kernel, a new connection, and the same file. What it reads back
    is the history the first one wrote — which is only true if ``[journal] path`` is what decided it.
    """
    settings = _settings(tmp_path, ROUTES)

    first = await Story.start(
        tmp_path / "workspace", transport=transport, model=ScriptedModel([text("first")]), config=settings
    )
    try:
        await first.type("a thought")
        await first.asked()
    finally:
        await first.close()

    assert (tmp_path / "journal.db").is_file(), "the file the settings named is the one that was written"

    second = await Story.start(
        tmp_path / "workspace", transport=transport, model=ScriptedModel([text("second")]), config=settings
    )
    try:
        await second.type("and another")
        await second.asked()

        (asked,) = second.requests()
        assert asked.messages[0].text == "a thought", "the conversation of the first run is what it continued"
    finally:
        await second.close()


@pytest.mark.skipif(sys.platform == "win32", reason="the terminal under this story is POSIX fork")
async def test_a_host_whose_file_says_one_terminal_says_the_number_it_hit(
    tmp_path: Path, transport: str, story_with: Scripted
) -> None:
    """The budget is the file's number, and the refusal a session reads repeats it.

    The story is the same one ``test_terminals`` tells about a session's own budget, one level up: what is
    being counted here is the host's, and the point of starting the kernel from a file is that the number in
    the sentence is the number in the file.
    """
    settings = _settings(tmp_path, "[pty]\nmax_sessions = 1\n")

    story = await story_with(
        calling("open_pty", {"command": ["cat"], "intention": "the one there is room for"}),
        calling("open_pty", {"command": ["cat"], "intention": "and one too many"}),
        text("one is what there is room for"),
        config=settings,
    )

    await story.require("process")

    await story.type("open two terminals")
    await story.finished()

    (_, _, too_many) = story.requests()
    assert told(too_many) == "PTY session limit reached (1); close an idle session first", told(too_many)


CONFIGURED = """
[[route]]
name = "ds"
dialect = "chat-completions"
base = "https://vendor.invalid"
provider = "deepseek"

[route.models."m"]
max_output = 64

[route.web]
share = true

[tools]
defer = "force"
"""
"""One route that serves a model and a web half both, and the web table beside it.

``defer = "force"`` because these stories read what a reveal *adds*: a block that declared everything
callable would make the group reachable before anybody asked, and the sentence under test would be a
different one.
"""


async def test_a_route_that_names_a_provider_gives_a_program_its_web_tools(
    tmp_path: Path, transport: str, story_with: Scripted
) -> None:
    """``provider`` is what installs a web implementation, and the tools are the verbs it can answer.

    Nothing else says so: no ``[web]`` table, no flag, and no key in the file — the implementation arrives
    because a route named it, which is the whole difference from a program that only has endpoints.
    """
    settings = _settings(tmp_path, CONFIGURED)

    story = await story_with(
        calling("tool_require", {"group": "net"}),
        text("both of them"),
        config=settings,
    )

    await story.type("what can reach the web?")
    await story.finished()

    arrived = told(story.requests()[-1])
    assert arrived.endswith("from net are usable from the next round: client_fetch, web_fetch, web_search"), arrived


async def test_a_program_whose_only_engine_searches_has_no_web_fetch(
    tmp_path: Path, transport: str, story_with: Scripted
) -> None:
    """An engine named in ``[web]`` is one a person asked for, and a keyless one reads no pages.

    The two tools are two verbs, so the table is one tool shorter, and no refusal is longer: what is
    not in the table is a name nothing has, which is the same answer a program with no engine at all gets.
    """
    settings = _settings(tmp_path, CONFIGURED + '\n[web]\nengines = ["bing"]\n')

    story = await story_with(
        calling("tool_require", {"group": "net"}),
        calling("web_fetch", {"url": "https://example.com/"}),
        text("one of them"),
        config=settings,
    )

    await story.type("what can reach the web?")
    await story.finished()

    arrived = told(story.requests()[1])
    assert arrived.endswith("from net are usable from the next round: client_fetch, web_search"), arrived
    assert "web_fetch failed: no tool is named 'web_fetch'" in story.screen(), (
        "an engine that cannot read a page does not leave a tool behind that fails when called"
    )


async def test_a_path_the_file_denies_is_refused_and_never_asked_about(tmp_path: Path, transport: str) -> None:
    """`[sandbox].path_denylist` is a line drawn before anybody is asked, so no question and no grant."""
    settings = _settings(tmp_path, '[sandbox]\npath_denylist = ["/secrets/"]\n')

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([calling("write_file", {"path": "secrets/key.txt", "content": "x"}), text("no")]),
        config=settings,
    )
    try:
        await story.require("fs")
        await story.type("write the key")
        await story.finished()

        assert any("path denied by policy" in line for line in story.screen()), story.screen()
        assert story.questions() == (), "a denial is not offered as something to ask a person to lift"
        assert not (story.workspace / "secrets" / "key.txt").exists()
    finally:
        await story.close()


async def test_a_file_may_take_the_trash_away(tmp_path: Path, transport: str) -> None:
    """`[trash].enabled` is the host's flag, and the file is where it is decided."""
    settings = _settings(tmp_path, "[trash]\nenabled = false\n")

    story = await Story.start(
        tmp_path / "workspace", transport=transport, model=ScriptedModel([text("ok")]), config=settings
    )
    try:
        assert story.host.trash_enabled is False, "a delete that cannot be taken back is what the file asked for"
    finally:
        await story.close()


async def test_deferral_is_a_block_that_does_not_move(tmp_path: Path, transport: str) -> None:
    """Two switches and a capability, and the result is a tool block two rounds byte-for-byte identical.

    The point of it is the cached prefix: a group arriving used to grow the block, and the endpoint charged
    the whole prompt again. Deferral declares everything from the first request, so a reveal costs a
    ``tool_reference`` in a result and nothing in front of the prompt. The story reads the block itself,
    which is the thing that has to stay still, and the reach the reveal recorded, which is the thing that
    replaced it.

    No file says ``[tools] defer``: what this reads is the default, which writes a deferred block where the
    dialect and the model both take one.
    """
    settings = _settings(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://one.invalid/v1"\n'
        '\n[route.models."m"]\nmax_output = 64\ntool_update = "in-history"\n',
    )

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([calling("tool_require", {"group": "vcs"}), text("known")]),
        config=settings,
    )
    try:
        await story.type("I will need the version control tools")
        await story.finished()
    finally:
        await story.close()

    first, second = story.requests()
    assert [one.name for one in first.tools] == [one.name for one in second.tools], "the same declarations"
    assert first.tools == second.tools, "and the same bytes, which is what the endpoint caches"
    assert "vcs_log" in {one.name for one in first.tools}, "a group nobody asked for is declared from the start"
    assert "vcs_log" not in {one.name for one in first.tools if not one.deferred}, "and is not offered yet"
    assert "execute" in {one.name for one in first.tools if not one.deferred}, "what a session needs is offered"

    (revealed,) = [message for message in second.messages if getattr(message, "reached", ())]
    assert revealed.reached == (Reach(group="vcs", tools=VCS_TOOLS),), "the reveal is a fact the wire reads"


async def test_force_on_a_wire_that_cannot_mark_writes_the_block_that_grows(tmp_path: Path, transport: str) -> None:
    """``[tools] defer = "force"`` where a declaration cannot be deferred writes the list that grows.

    This is the fallback, and it is the shape every build before deferral wrote: a group arriving rewrites
    the tool block and the prefix with it. ``force`` is how a person says that cost is the one they will
    pay — the alternative, ``"yes"``, sends everything callable instead, which is a bigger block and no
    move at all.
    """
    settings = _settings(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://one.invalid/v1"\n'
        '\n[route.models."m"]\nmax_output = 64\n'
        '\n[tools]\ndefer = "force"\n',
    )

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([calling("tool_require", {"group": "vcs"}), text("known")]),
        config=settings,
    )
    try:
        await story.type("I will need the version control tools")
        await story.finished()
    finally:
        await story.close()

    first, second = story.requests()[:2]
    assert "vcs_log" not in {one.name for one in first.tools}, "nothing is declared ahead of the asking"
    assert "vcs_log" in {one.name for one in second.tools}, "the group arrives as a block that grew"
    assert any(one.deferred for one in second.tools) is False, "and nothing is deferred"


async def test_a_model_that_cannot_take_a_moving_block_gets_every_tool_callable(tmp_path: Path, transport: str) -> None:
    """The default is ``yes``, and a route whose model never said it takes a moving block still gets it all.

    A model's listing says what it can be sent, and silence is not a yes: ``tool_update`` stays ``unknown``
    unless the endpoint answered, so the gate is shut and the block written is the whole table callable —
    the bytes are the program's table from the first request on. A block that holds everything has no
    asking call left to make: every group's section travels with it, so ``tool_require`` is not in the
    block at all, and a model that calls it anyway is told what it met.
    """
    settings = _settings(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://one.invalid/v1"\n'
        '\n[route.models."m"]\nmax_output = 64\n',
    )

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([calling("tool_require", {"group": "vcs"}), text("known")]),
        config=settings,
    )
    try:
        await story.type("I will need the version control tools")
        await story.finished()
    finally:
        await story.close()

    first, second = story.requests()[:2]
    assert first.tools == second.tools, "a reveal moves nothing in front of the prompt"
    names = {one.name for one in first.tools}
    assert "vcs_log" in names, "a group nobody asked for is declared already"
    assert "tool_require" not in names, "and there is nothing left for the asking call to add"
    assert not any(one.deferred for one in first.tools), "and nothing is deferred: this block holds it all"
    assert "tool_require" not in first.system
    assert "`vcs_log`" in first.system and "`history`" in first.system, (
        "the section a group is used by travels with the block that holds its tools"
    )
    assert told(second) == (
        "'tool_require' is not offered in this round: every tool of this program's own is callable from the "
        "first request, and this prompt already says how to use each group"
    )
    assert second.system == first.system, "and asking changed nothing, because there was nothing to change"


async def test_defer_chat_lets_chat_join_by_rewriting_the_list(tmp_path: Path, transport: str) -> None:
    """Chat has no word for "declared and not offered", so ``force`` falls back to rewriting the list.

    A group arriving rewrites the tool list, and the prefix with it. That is the expected cost of chat
    taking part: the story reads the list before and after, and the two differ by exactly the group the
    model asked for.
    """
    settings = _settings(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://one.invalid/v1"\n'
        '\n[route.models."m"]\nmax_output = 64\n'
        '\n[tools]\ndefer = "force"\n',
    )

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([calling("tool_require", {"group": "vcs"}), calling("vcs_log", {}), text("known")]),
        config=settings,
    )
    try:
        await story.type("what landed lately?")
        await story.finished()
    finally:
        await story.close()

    first, second = story.requests()[:2]
    assert "vcs_log" not in {one.name for one in first.tools}, "nothing is declared ahead of the asking"
    assert "vcs_log" in {one.name for one in second.tools}, "and the reveal rewrites the list"
    assert not any(one.deferred for one in second.tools), "with no mark: this wire has no word for one"
    assert "is not available yet" not in story.screen(), "the group it asked for is callable from the next round"


async def test_the_profile_says_how_much_of_a_thought_the_screen_draws(tmp_path: Path, transport: str) -> None:
    """``[display].thoughts`` is a client's own key, carried from its own file to the screen a person reads.

    The two halves meet in one value: the file is read before a connection is opened, the frontend is built
    after one, and what the run was told travels between them as the setting's own word. ``hide`` is the
    answer a story can read here, because it is the one that writes nothing at all.
    """
    written = tmp_path / "profile.toml"
    _ = written.write_text('[display]\nthoughts = "hide"\n', encoding="utf-8")

    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([Reply(text="the answer", thoughts=(Thought(text="looking first"),))]),
        thoughts=load_profile(written).thoughts,
        markdown=True,
    )
    try:
        await story.type("a thought")
        await story.finished()

        assert "looking first" not in "\n".join(story.screen()), "the profile said a thought is drawn nowhere"
    finally:
        await story.close()
