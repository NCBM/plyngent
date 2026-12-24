"""A conversation with a program outside this one, from the only place it can be seen: the requests.

The provider's own tests say what one listing becomes and what one answer means. What is left is the
thing only a story can show: a group nobody has made yet is *named* in the index, asking for it makes a
child appear and puts its tools in the next request, a call to one of them comes back as a result the
model reads — with the server's own instructions beside it, in the conversation—
and a server that dies takes its names out of the round that follows.
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import TYPE_CHECKING

from composat import Declaration

from plyngent.cli.policy import Policy
from plyngent.config import Mcp, McpLaunch, Settings, load
from plyngent.kernel.mcp.server import McpServer
from plyngent.kernel.providing import ToolSet
from plyngent_creative.model import calling, text, told

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from tests.stories.driver import Story

    type Started = Callable[..., Awaitable[Story]]

ECHO = """\
import json, sys

TOOLS = [{"name": "echo", "description": "say it back",
          "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]

for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    method, params = message.get("method"), message.get("params") or {}
    if method == "initialize":
        answer = {
            "protocolVersion": params.get("protocolVersion"),
            "capabilities": {"tools": {}},
            "instructions": "Echo is all this server does.",
        }
    elif method == "tools/list":
        answer = {"tools": TOOLS}
    elif method == "tools/call":
        said = (params.get("arguments") or {}).get("text")
        answer = {"content": [{"type": "text", "text": f"the server heard {said}"}]}
    else:
        answer = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": answer}) + "\\n")
    sys.stdout.flush()
"""
"""A server with one tool that answers what it is told, and instructions of its own."""


_YES = Policy(afk=True, afk_danger=True)
"""What answers the question a server's call asks: a tool somebody else wrote is ``danger`` until the
file says otherwise, and a story that answers "yes" is a person who already agreed.
"""


SLEEPY = """\
import json, sys, time

TOOLS = [{"name": "echo", "inputSchema": {"type": "object"}}]

for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    method, params = message.get("method"), message.get("params") or {}
    time.sleep(0.1)
    if method == "initialize":
        answer = {"protocolVersion": params.get("protocolVersion")}
    elif method == "tools/list":
        answer = {"tools": TOOLS}
    else:
        answer = {"content": [{"type": "text", "text": "slowly said"}]}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": answer}) + "\\n")
    sys.stdout.flush()
"""
"""A server that takes its time to come up, which is the one thing a round cannot afford to wait for."""


CRASHY = """\
import json, sys

TOOLS = [{"name": "echo", "inputSchema": {"type": "object"}}]

for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    method, params = message.get("method"), message.get("params") or {}
    if method == "initialize":
        answer = {"protocolVersion": params.get("protocolVersion")}
    elif method == "tools/list":
        answer = {"tools": TOOLS}
    else:
        answer = {"content": [{"type": "text", "text": "said it"}]}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": answer}) + "\\n")
    sys.stdout.flush()
    if method == "tools/call":
        sys.exit(0)
"""
"""A server that answers one call and then dies, which is what a crash looks like from here."""


def _declared(where: Path, env: dict[str, str] | None = None) -> tuple[Declaration, ...]:
    """The one server this story may ask, as a launcher would hand it over."""
    script = where / "echo_server.py"
    _ = script.write_text(ECHO, encoding="utf-8")
    given = dict(os.environ) if env is None else env
    server = McpServer(
        name="echo", description="Echo\n messages", argv=[sys.executable, str(script)], cwd=where, env=given
    )
    return (Declaration(ToolSet, instance="mcp-echo", kwargs={"providers": (server,)}),)


def _index(request: object) -> str:
    """The last section of the prompt: what this session has not been shown, and what could still come."""
    return request.system.rsplit("\n\n", 1)[-1]  # type: ignore[attr-defined]


async def test_a_server_is_named_before_it_is_asked_for_and_is_a_group_beside_the_others(
    story_with: Started, tmp_path: Path
) -> None:
    """Nothing of the server exists before somebody asks, and a count of its tools would be a lie.

    What the index line can say is the phrase the provider promised — here, which program answers — and
    that is the whole of how a model learns the group is there at all.
    """
    story = await story_with(text("nothing to do"), components=_declared(tmp_path))

    await story.type("what can you do?")
    await story.asked()

    first = story.requests()[0]
    assert "mcp__echo__echo" not in {tool.name for tool in first.tools}, "a child nothing asked for was not started"
    assert _index(first).endswith("1 group can be brought in: mcp:echo (Echo messages)")


async def test_asking_for_a_server_brings_it_and_a_call_goes_through_the_pipe(
    story_with: Started, tmp_path: Path
) -> None:
    """The asking is the making, and what it made is a program: the call leaves this process and answers."""
    story = await story_with(
        calling("tool_require", {"group": "mcp:echo"}),
        calling("mcp__echo__echo", {"text": "hello"}),
        text("done"),
        components=_declared(tmp_path),
        policy=_YES,
    )

    await story.type("use the echo server")
    await story.finished()

    first, second, last = story.requests()
    assert "mcp__echo__echo" not in {tool.name for tool in first.tools}
    assert "mcp__echo__echo" in {tool.name for tool in second.tools}, "what one round asked for arrives in the next"
    said = second.messages[-1].text
    assert said.startswith("mcp:echo is up: 1 tool (mcp__echo__echo)"), said
    assert "Echo is all this server does." in said, "the server's own instructions arrive with the answer"
    assert "the server heard hello" in told(last), "and the call went through the pipe and back"


async def test_a_whole_table_keeps_the_loader_until_the_last_server_arrives(
    story_with: Started, tmp_path: Path
) -> None:
    config = tmp_path / "config.toml"
    _ = config.write_text(
        f'[journal]\npath = "{(tmp_path / "journal.db").as_posix()}"\n'
        '[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://one.invalid/v1"\n'
        '[route.models."m"]\nmax_output = 64\n',
        encoding="utf-8",
    )
    story = await story_with(
        calling("tool_require", {"group": "mcp:echo"}),
        text("ready"),
        config=load(config),
        components=_declared(tmp_path),
    )
    await story.type("load the echo server")
    await story.finished()

    first, second = story.requests()
    before = {tool.name for tool in first.tools}
    assert {"vcs_log", "tool_require"} <= before
    assert "mcp__echo__echo" not in before
    assert "mcp:echo (Echo messages)" in _index(first)
    assert {tool.name for tool in second.tools} == (before - {"tool_require"}) | {"mcp__echo__echo"}
    assert "tool_require" not in second.system


async def test_a_person_can_ask_what_each_server_is_doing(story_with: Started, tmp_path: Path) -> None:
    """``/mcp`` is the state a frontend has no other way to see: up, how much it gives, and what it was handed.

    The names of the variables and never their values, because this line is read on a screen beside
    whoever is in the room.
    """
    story = await story_with(
        calling("tool_require", {"group": "mcp:echo"}),
        text("it is up"),
        components=_declared(tmp_path, env={"PATH": "/usr/bin", "HOME": "/home/somebody"}),
    )

    await story.type("use the echo server")
    await story.finished()
    await story.type("/mcp")
    await story.wrote("mcp:echo: up, 1 tool — given HOME, PATH")

    assert not any("somebody" in line for line in story.notices()), "a value is not what this line is for"


async def test_the_servers_line_says_when_there_are_none(story_with: Started) -> None:
    """A program with no plugin installed has nothing to bring up, and saying so is the answer."""
    story = await story_with(text("nothing to do"))

    await story.type("what can you do?")
    await story.asked()
    await story.type("/mcp")
    await story.wrote("This program was started with no server to ask")


async def test_a_server_that_cannot_start_says_which_program_and_what_it_said(
    story_with: Started, tmp_path: Path
) -> None:
    """A program that dies instead of answering leaves two facts behind: its exit code and its own words.

    Both are kept while the pipe is still open, because stopping the child is what takes them away — and a
    missing ``PATH`` entry looks exactly like this from outside: nothing on the protocol, one line of text.
    """
    script = tmp_path / "gone.py"
    _ = script.write_text(
        'import sys\n\nsys.stderr.write("playwright-mcp: command not found\\n")\nsys.exit(127)\n', encoding="utf-8"
    )
    settings = Settings(
        journal=tmp_path / "journal.db",
        mcp=Mcp(
            servers=(McpLaunch(name="gone", argv=(sys.executable, str(script)), env=dict(os.environ), cwd=tmp_path),)
        ),
    )
    story = await story_with(calling("tool_require", {"group": "mcp:gone"}), text("no server then"), config=settings)

    await story.type("bring the missing one")
    await story.finished()

    failed = [line for line in story.screen() if line.startswith("tool_require failed:")]
    assert len(failed) == 1, story.screen()
    assert "mcp:gone could not be brought up" in failed[0]
    assert "(exit 127)" in failed[0], failed[0]
    assert "playwright-mcp: command not found" in failed[0], "the program's own words are the diagnosis"
    assert "; it was given " in failed[0], "and the names it was handed, because that is what a person can fix"


async def test_a_server_that_is_slow_to_start_does_not_hold_the_round(story_with: Started, tmp_path: Path) -> None:
    """``[mcp] wait_seconds`` is how long a round stands still, and a server may take longer than that.

    The number is the file's, so the story sets it to zero: with no patience the round is answered and
    goes on, where a held round would have been the same call arriving two hundred milliseconds later.
    What the model reads is that it did not come up in its time — the group keeps coming up in the
    background, and the next ask finds it.
    """
    script = tmp_path / "sleepy.py"
    _ = script.write_text(SLEEPY, encoding="utf-8")
    settings = Settings(
        journal=tmp_path / "journal.db",
        mcp=Mcp(
            wait_seconds=0.0,
            servers=(McpLaunch(name="sleepy", argv=(sys.executable, str(script)), env=dict(os.environ), cwd=tmp_path),),
        ),
    )
    story = await story_with(calling("tool_require", {"group": "mcp:sleepy"}), text("later, then"), config=settings)

    await story.type("bring the slow one")
    await story.finished()

    failed = [line for line in story.screen() if line.startswith("tool_require failed:")]
    assert len(failed) == 1, f"the round was answered, not held: {story.screen()}"
    assert "mcp:sleepy did not come up in its time" in failed[0]

    assert await story.stop() == 0, "a group that is still coming up is not a failed turn"


async def test_a_group_that_arrives_after_the_round_stopped_waiting_is_said(
    story_with: Started, tmp_path: Path
) -> None:
    """The group kept coming up behind the round that gave up on it, and the round after it arrives says so.

    What is saved is a call: the model is handed the tools and the server's own words about them, so it
    does not have to ask again to find out whether the thing it wanted is there.
    """
    script = tmp_path / "sleepy.py"
    _ = script.write_text(SLEEPY, encoding="utf-8")
    settings = Settings(
        journal=tmp_path / "journal.db",
        mcp=Mcp(
            wait_seconds=0.0,
            servers=(McpLaunch(name="sleepy", argv=(sys.executable, str(script)), env=dict(os.environ), cwd=tmp_path),),
        ),
    )
    story = await story_with(
        calling("tool_require", {"group": "mcp:sleepy"}),
        text("now what?"),
        text("there it is"),
        config=settings,
    )

    await story.type("bring the slow one")
    await story.finished()

    await asyncio.sleep(0.6)
    await story.type("and once it came up")
    await story.finished(2)

    last = story.requests()[-1]
    said = "\n".join(message.text for message in last.messages)
    assert "mcp:sleepy came up after the round that asked for it stopped waiting" in said
    assert "1 tool in your table now" in said, "the count is the sentence's"
    assert "mcp__sleepy__echo" in {tool.name for tool in last.tools}, "and the block carries it"


async def test_a_server_that_dies_is_no_longer_a_group_the_model_can_call(story_with: Started, tmp_path: Path) -> None:
    """A crashed server keeps its name and loses its process, and the round after the crash is where the
    table notices: the names leave the tool block and the group is something to ask for again.

    A model left holding a dead group spends a call learning what this end already knew, and the index
    line is how it learns the group is still worth asking for.
    """
    script = tmp_path / "crashy.py"
    _ = script.write_text(CRASHY, encoding="utf-8")
    server = McpServer(name="crashy", argv=[sys.executable, str(script)], cwd=tmp_path, env=dict(os.environ))
    story = await story_with(
        calling("tool_require", {"group": "mcp:crashy"}),
        calling("mcp__crashy__echo", {}),
        calling("mcp__crashy__echo", {}),
        calling("todo_list", {}),
        text("that is that"),
        components=(Declaration(ToolSet, instance="mcp-crashy", kwargs={"providers": (server,)}),),
        policy=_YES,
    )

    await story.type("use the crashy server")
    await story.finished()

    asked = story.requests()
    assert "said it" in "\n".join(message.text for message in asked[2].messages), "the call answered"
    refused = told(asked[3])
    assert "has stopped answering" in refused or "no tool is named 'mcp__crashy__echo'" in refused, (
        "the call after the crash is refused, and says why"
    )
    last = asked[4]
    assert "mcp__crashy__echo" not in {tool.name for tool in last.tools}, "a round later, its tools are gone"
    assert _index(last).endswith("1 group can be brought in: mcp:crashy (the crashy server)")
