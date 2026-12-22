"""A program on a terminal: what it is told, what it answers, and who is asked before it is touched.

The terminal is the one tool whose answer carries a value the call after it has to carry: the session the
kernel hands out. A story cannot write that number down before the run, so these stories take it out of
the last thing the model was read — which is the other half of a scripted model, a step decided by the
request it answers (:data:`~plyngent_creative.model.Step`).

Most children are host-interpreter scripts that print, echo or sleep; the live one is a platform
process for a terminal that has to stay open while something is written into it. Every story ends with
the kernel going down, and that is what closes the terminals a story left running.
"""

from __future__ import annotations

import asyncio
import re
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from plyngent.kernel.command_scan import basename
from plyngent.kernel.pty.registry import Limits
from plyngent.kernel.trail import Consent
from plyngent.wire.ask import Severity
from plyngent_creative.model import calling, text, told
from tests import terminal_programs as programs

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from plyngent.kernel.model import Request
    from plyngent_creative.model import Step
    from tests.stories.driver import Story

    type Scripted = Callable[..., Awaitable[Story]]


_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _plain(text: str) -> str:
    return _ANSI.sub("", text.replace("\\x1b", "\x1b"))


def _session_id(request: Request) -> int:
    """The session the last thing the model was read named, read the way the model reads it."""
    found = re.search(r"session_id=(\d+)", told(request))
    assert found is not None, f"nothing the model was read named a session: {told(request)!r}"
    return int(found.group(1))


def _by_session(tool: str, **arguments: object) -> Step:
    """A call of *tool* on the session the call before it opened."""
    return lambda request: calling(tool, {"session_id": _session_id(request), **arguments})


async def test_a_program_on_a_terminal_is_written_to_and_read_back(story_with: Scripted) -> None:
    """Two terminals, so the calls after the second one have to have read *that* session out of an answer."""
    child = programs.echoing_stdin("got:")
    story = await story_with(
        calling("open_pty", {"command": child, "intention": "say it back"}),
        calling("open_pty", {"command": child, "intention": "one more, so the two cannot be guessed apart"}),
        _by_session("write_pty", data="hello\n"),
        _by_session("read_pty", until="got:hello"),
        _by_session("close_pty"),
        text("it said hello back"),
    )

    await story.require("process")

    await story.type("say hello back")
    # Two shells and one write: a shell is a danger-level question every time, and typing into
    # a live process is agreed to once.
    for _ in range(3):
        await story.answer("y")
    await story.until("Turn 1 finished", "it said hello back")

    (_, first, second, written, read, closed) = story.requests()
    opened, used = _session_id(first), _session_id(second)
    assert used != opened, "two terminals were opened, so neither number is the only one that could work"
    asked = (
        f"Run {shlex.join([*child[:-1], '<script>'])} on a terminal? "
        f"{basename(child[0])} runs code given on its own command line, and its code is below"
    )
    assert [question.prompt for question in story.questions()] == [
        asked,
        asked,
        f"Change PTY session {used}, which is still running?",
    ], "the two shells are asked about as code, and the write once"
    assert [question.executable_code for question in story.questions()][:2] == [child[-1], child[-1]], (
        "what the shell will read is in the question, so the person reads the program they allow"
    )
    assert told(written) == (f"wrote 6 chars to session {used}\nsession_id={used}\nwrote=6 chars"), (
        "the write reaches the terminal it named, in the line and in the fields"
    )
    assert f"session_id={used}" in told(read).splitlines(), "the read is of that terminal, not the other one"
    assert "got:hello" in told(read), "the read carries back what the program answered"
    assert told(closed).splitlines()[:3] == [f"closed PTY session {used}", f"session_id={used}", "alive=false"], told(
        closed
    )
    assert told(closed).splitlines()[3].startswith("exit_code="), "and what the child left behind"
    assert any(line.startswith(f"close_pty ok: closed PTY session {used}") for line in story.screen()), story.screen()


async def test_a_terminal_that_has_said_too_much_says_what_it_lost(story_with: Scripted) -> None:
    """a terminal nobody is reading is still being read, and what overflowed is a number.

    Only the newest ``session_output_budget`` of a session is kept, because a child that talks a lot must
    not be blocked in ``write(2)`` while it waits for somebody to look. So the window a read finds is the
    end of the flood, and the bytes that fell off the front of it are said as ``dropped``
    a hole in the middle of what the program said.
    """
    story = await story_with(
        calling(
            "open_pty",
            {"command": programs.flooding("zz", repeat=1000, mark="MARK\n", then_sleep=300), "intention": "flood"},
        ),
        _by_session("read_pty", max_bytes=8192, timeout=5.0, until="MARK"),
        _by_session("read_pty", max_bytes=64, timeout=0.5),
        _by_session("close_pty"),
        text("it talks too much"),
        pty=Limits(session_output_budget=1024),
    )

    await story.require("process")

    # The mark at the end of the flood is in the window: none of it had to be read for it to survive.
    await story.type("talk to the terminal")
    for _ in range(2):
        await story.answer("y")
    await story.finished()

    (_, _, first, second, closed) = story.requests()
    assert "matched=true" in told(first).splitlines(), "the mark at the end of the flood was still there"
    assert _plain(told(first).split("--- data ---\n")[-1]).rstrip().endswith("MARK"), told(first)
    assert "dropped=0" not in told(first).splitlines(), "and what fell out of the window is a number"
    assert "truncated=true" in told(first).splitlines(), "the window is not everything the child said"
    assert _plain(told(second).split("--- data ---\n")[-1]).strip() == "", (
        "a quiet terminal says nothing, and nothing is guessed"
    )
    assert "dropped=0" in told(second).splitlines(), "and it lost nothing while it was empty"
    assert "closed PTY session" in told(closed)


async def test_closing_hands_back_what_the_child_said_last(story_with: Scripted, tmp_path: Path) -> None:
    """A close is the last chance for the bytes nobody read: the tail goes out with the answer."""
    marker = tmp_path / "child-said"
    story = await story_with(
        calling(
            "open_pty",
            {"command": programs.saying("last words", marker=str(marker)), "intention": "leave a tail"},
        ),
        _by_session("close_pty"),
        text("it said something before it went"),
    )

    await story.require("process")

    await story.type("close it")
    # The first answer lets the child start; wait for its observable marker before asking to close.
    await story.answer("y")
    for _ in range(500):
        if marker.exists():
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("the child never said its line before close")
    await story.answer("y")
    await story.finished()

    (_, _, closed) = story.requests()
    assert "closed PTY session" in told(closed)
    assert "last words" in told(closed), "the bytes were in the tty buffer, and the close is where they come out"


@pytest.mark.skipif(sys.platform == "win32", reason="ConPTY refuses to spawn a missing program")
async def test_a_program_that_is_not_there_opens_a_terminal_that_says_so(story_with: Scripted) -> None:
    """A terminal whose command cannot start is a terminal: the complaint is output."""
    story = await story_with(
        calling("open_pty", {"command": ["plyngent-no-such-program"], "intention": "run what is not there"}),
        _by_session("read_pty", until="plyngent-pty-exec-failed"),
        _by_session("close_pty"),
        text("it never started"),
    )

    await story.require("process")

    await story.type("run what is not there")
    await story.finished()

    (_, opened, read, closed) = story.requests()
    session = _session_id(opened)
    assert f"session_id={session}" in told(read).splitlines(), "the session opened all the same"
    assert "plyngent-pty-exec-failed: " in told(read), "the terminal reports what could not be started"
    assert "alive=false" in told(read).splitlines(), "and that there is nothing left to talk to"
    assert "exit_code=127" in told(read).splitlines(), "with the code a missing program exits with"
    assert story.questions() == (), "a session that never started is not a question, on close or before"
    assert told(closed).splitlines()[:3] == [f"closed PTY session {session}", f"session_id={session}", "alive=false"]


async def test_a_terminal_that_was_never_opened_is_not_a_session(story_with: Scripted) -> None:
    story = await story_with(
        calling("read_pty", {"session_id": 99}),
        calling("close_pty", {"session_id": 99}),
        text("then there is nothing to read"),
    )

    await story.require("process")

    await story.type("read the terminal that is not there")
    await story.finished()

    (_, read, closed) = story.requests()
    assert told(read) == "unknown PTY session: 99", told(read)
    assert told(closed) == "no such PTY session: 99", told(closed)
    assert story.questions() == (), "a session that is not there changes nothing, so nothing is agreed to"


async def test_keys_are_what_a_terminal_reads_and_a_typo_is_reported(story_with: Scripted) -> None:
    child = programs.echoing_lines(2)
    story = await story_with(
        calling("open_pty", {"command": child, "intention": "a terminal that keeps reading"}),
        _by_session("write_pty_keys", data="hi<enter>"),
        _by_session("write_pty", data="there\n"),
        _by_session("read_pty", until="line2:there"),
        _by_session("write_pty_keys", data="<nope>"),
        text("done"),
    )

    await story.require("process")

    await story.type("type into it")
    for _ in range(2):
        await story.answer("y")
    await story.finished()

    opened, keys, written, read, bad = story.requests()[1:6]
    session = _session_id(opened)
    asked = (
        f"Run {shlex.join([*child[:-1], '<script>'])} on a terminal? "
        f"{basename(child[0])} runs code given on its own command line, and its code is below"
    )
    assert [question.prompt for question in story.questions()] == [
        asked,
        f"Change PTY session {session}, which is still running?",
    ], "the child is asked about as code, and the first write into a live process once"
    assert told(keys) == (f"wrote 3 chars to session {session}\nsession_id={session}\nwrote=3 chars"), (
        "a marker is a key, not the four characters"
    )
    assert told(written) == f"wrote 6 chars to session {session}\nsession_id={session}\nwrote=6 chars"
    assert "line1:hi" in told(read), "the key sequence typed its own line first"
    assert "line2:there" in told(read), "and the plain write supplied the second line"
    assert told(bad) == "unknown key <nope> (see the write_pty_keys docs for the names)", (
        "a typo is reported, not typed into somebody's terminal"
    )


async def test_closing_a_terminal_that_is_still_running_is_a_question(story_with: Scripted) -> None:
    story = await story_with(
        calling("open_pty", {"command": programs.live(), "intention": "a terminal that keeps reading"}),
        _by_session("close_pty"),
        text("left it running"),
    )

    await story.require("process")

    await story.type("close it")
    await story.answer("n")
    await story.finished()

    (_, opened, closed) = story.requests()
    session = _session_id(opened)
    assert [question.prompt for question in story.questions()] == [
        f"Change PTY session {session}, which is still running?"
    ], "there is a process in there, so closing it is not the same as closing a finished one"
    assert told(closed) == f"the human did not allow changing PTY session {session}", told(closed)
    assert f"close_pty refused: the human did not allow changing PTY session {session}" in story.screen(), (
        story.screen()
    )


async def test_a_terminal_outside_the_workspace_never_starts(story_with: Scripted) -> None:
    story = await story_with(
        calling("open_pty", {"command": programs.live(), "cwd": "../elsewhere", "intention": "run it next door"}),
        text("oh"),
    )

    await story.require("process")

    await story.type("open it next door")
    await story.finished()

    (_, refused) = story.requests()
    assert "escapes workspace root" in told(refused), told(refused)
    assert str(Path("../elsewhere")) in told(refused), "the refusal quotes what was asked for"
    assert story.questions() == (), "a directory it may not use is not a question for the person"


async def test_a_denylisted_program_is_asked_about_before_a_terminal_starts(story_with: Scripted) -> None:
    story = await story_with(
        calling("open_pty", {"command": ["rm"], "intention": "clean something up"}),
        text("nothing started then"),
    )

    await story.require("process")

    await story.type("clean up on a terminal")
    await story.answer("Deny once")
    await story.finished()

    (_, refused) = story.requests()
    assert [question.prompt for question in story.questions()] == [
        "Run 'rm' on a terminal? it is on the command denylist"
    ], "the program decides whether anybody is asked, and it is asked before anything starts"
    assert story.questions()[0].severity is Severity.DANGER, "a program that is on a denylist is not asked lightly"
    assert told(refused) == "the human did not allow running 'rm'", told(refused)


async def test_a_conversation_s_own_room_is_a_question_asked_once(story_with: Scripted) -> None:
    """The third terminal is a question, and one yes is remembered for the conversation."""
    story = await story_with(
        calling("open_pty", {"command": programs.live(), "intention": "the first one"}),
        calling("open_pty", {"command": programs.live(), "intention": "the second one"}),
        calling("open_pty", {"command": programs.live(), "intention": "and one more than its room"}),
        calling("open_pty", {"command": programs.live(), "intention": "and one after that"}),
        text("four terminals, one question"),
    )

    await story.require("process")

    await story.type("open four terminals")
    await story.answer("y")
    await story.finished()

    assert [question.prompt for question in story.questions()] == [
        "Open another PTY session? this one already has 2"
    ], "the third was asked about and the fourth was not: the yes is the conversation's, not the call's"
    (_, first, second, third, fourth) = story.requests()
    assert len({_session_id(first), _session_id(second), _session_id(third), _session_id(fourth)}) == 4


async def test_refusing_the_third_terminal_is_a_refusal_with_a_kind(story_with: Scripted) -> None:
    story = await story_with(
        calling("open_pty", {"command": programs.live(), "intention": "the first one"}),
        calling("open_pty", {"command": programs.live(), "intention": "the second one"}),
        calling("open_pty", {"command": programs.live(), "intention": "and one more than its room"}),
        text("two is what there is room for"),
    )

    await story.require("process")

    await story.type("open three terminals")
    await story.answer("n")
    await story.finished()

    (_, _, _, too_many) = story.requests()
    assert told(too_many) == "the human did not allow another PTY session for this conversation"


async def test_a_host_with_room_for_one_terminal_says_which_number_it_hit(story_with: Scripted) -> None:
    """The host's budget is the one the program was started with, and the refusal repeats that number.

    A refusal a caller cannot act on is a refusal in the wrong place, which is why the host's budget and a
    session's are counted apart — and why the sentence carries the number: "the host is full" and "the host
    has one terminal" are one state with two different next steps.
    """
    story = await story_with(
        calling("open_pty", {"command": programs.live(), "intention": "the one there is room for"}),
        calling("open_pty", {"command": programs.live(), "intention": "and one too many"}),
        text("one is what there is room for"),
        pty=Limits(max_sessions=1),
    )

    await story.require("process")

    await story.type("open two terminals")
    await story.finished()

    (_, first, too_many) = story.requests()
    assert _session_id(first) > 0, "the first one opened"
    assert told(too_many) == "PTY session limit reached (1); close an idle session first", told(too_many)


async def test_the_humans_answer_reaches_the_terminal_and_is_reported_nowhere_else(story_with: Scripted) -> None:
    story = await story_with(
        calling("open_pty", {"command": programs.live(), "intention": "a terminal to put a secret into"}),
        _by_session("ask_into_pty", message="the passphrase", secret=True, intention="it must not be in the history"),
        text("wrote it"),
    )

    await story.require("process")

    await story.type("ask me for the passphrase")
    await story.answer("s3cret")
    await story.finished()

    (_, opened, asked) = story.requests()
    session = _session_id(opened)
    assert told(asked).splitlines() == [
        f"wrote the human's answer to session {session}",
        f"session_id={session}",
        "wrote=true",
        "secret=true",
        "submit=true",
        "source=human",
    ], "what the kernel did with the answer, and not the answer"
    assert not any("s3cret" in line for line in story.screen() + story.notices()), (
        "the secret went from the person to the terminal: it is not on the screen they are reading"
    )

    rows = await story.host.trail.entries(story.session)
    asked_once = [entry.payload for entry in rows if isinstance(entry.payload, Consent)]
    assert [(row.kind, row.severity, row.by, row.accepted) for row in asked_once] == [("secret", "", "human", None)], (
        "a secret is a question with no level and no yes-or-no, and the journal says that it happened"
    )
    assert asked_once[0].question == "the passphrase", "the label, because a label is what it was shown"
    assert not any("s3cret" in f"{row}" for row in asked_once), "a secret's value is never carried into a record"


async def test_an_answer_nobody_gave_writes_nothing(story_with: Scripted) -> None:
    story = await story_with(
        calling("open_pty", {"command": programs.live(), "intention": "a terminal to put a secret into"}),
        _by_session("ask_into_pty", message="the passphrase", secret=True, intention="it must not be in the history"),
        text("fine"),
    )

    await story.require("process")

    await story.type("ask me for the passphrase")
    await story.decline()
    await story.finished()

    (_, _, asked) = story.requests()
    assert told(asked) == "the human gave no answer, so nothing was written", told(asked)
