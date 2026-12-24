"""One call that runs programs: what runs, what waits, and what the person and the model are told.

A command is the only tool whose work is a tree: a node may hand its output on, a non-zero exit may skip
what follows, and a call can stop half way with some of its commands already run. These stories are about
that tree from the outside — who is asked before a program starts, what the screen says came of the call,
and what the model is handed afterwards. Exit codes are the program's answer
verdict, so a story that wants a verdict has to look at the status line.
"""

from __future__ import annotations

import os
import shutil
import sys
from typing import TYPE_CHECKING

import pytest

from plyngent.cli.policy import Policy
from plyngent.kernel.lm import Caps
from plyngent.kernel.lm.route import ModelEntry, Route
from plyngent.kernel.redact import MARK
from plyngent.kernel.trail import Consent
from plyngent.kernel.workspace import WorkspaceConfig
from plyngent.wire.ask import Severity
from plyngent_creative.model import calling, text, told

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from tests.stories.driver import Story

    type Scripted = Callable[..., Awaitable[Story]]


async def test_a_script_decision_tracks_the_entry_bytes_and_arguments(story_with: Scripted) -> None:
    command = ["python", "task.py"]
    calls = [
        calling("execute", {"intention": "run task", "steps": [{"argv": argv}]})
        for argv in (command, command, [*command, "new"], command)
    ]
    story = await story_with(
        calls[0], text("one"), calls[1], text("two"), calls[2], text("done"), calls[3], text("again")
    )
    story.host.workspace.configure(WorkspaceConfig(project_scripts=("task.py",)))
    task = story.workspace / "task.py"
    _ = task.write_text("print(123)")
    await story.type("run three times")
    await story.answer("Allow for this workspace")
    await story.finished()
    await story.type("run task again")
    await story.finished(turn=2)
    assert len(story.questions()) == 1
    await story.type("different arguments")
    await story.answer("Deny once")
    await story.finished(turn=3)
    assert len(story.questions()) == 2
    _ = task.write_text("print(456)")
    await story.type("run after editing")
    await story.answer("Deny once")
    await story.finished(turn=4)
    assert len(story.questions()) == 3


SECRET = "sk-fake-0123456789abcdef0123456789"
"""A credential of the shape a provider issues, invented so that no story carries a live one."""

_YES = Policy(afk=True, afk_danger=True)
"""What a story says when it is not about asking: yes to everything a program can raise, danger included.
A shell is a danger-level question here, so a story that runs one says this, and does not
interrupt its own subject with an answer at the terminal.
"""


def _file(story: Story, name: str) -> None:
    """A file in the story's workspace, put there before the story says anything."""
    _ = (story.workspace / name).write_text("x", encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="chmod and its mode bits belong to POSIX")
async def test_a_yes_kept_for_one_call_is_asked_about_on_the_next(story_with: Scripted) -> None:
    story = await story_with(
        calling(
            "execute",
            {
                "steps": [{"argv": ["chmod", "+x", "a.txt"]}, {"argv": ["chmod", "+x", "b.txt"]}],
                "intention": "make two notes runnable",
            },
        ),
        calling("execute", {"steps": [{"argv": ["chmod", "+x", "c.txt"]}], "intention": "and the last one"}),
        text("all three"),
    )
    for name in ("a.txt", "b.txt", "c.txt"):
        _file(story, name)

    await story.type("make the three notes runnable")
    await story.answer("Allow for this run")
    await story.finished()

    (_, first, second) = story.requests()
    assert [question.prompt for question in story.questions()] == ["Run 'chmod'? it is on the command denylist"], (
        "one program, one question: the yes is kept for the scope the person named"
    )
    assert story.questions()[0].severity is Severity.DANGER, "and it is asked at the level a program is"
    assert told(first).count("cmd=") == 2, told(first)
    assert told(second).count("cmd=") == 1, "the second call ran its command without asking again"
    assert all((story.workspace / name).stat().st_mode & 0o100 for name in ("a.txt", "b.txt", "c.txt"))


@pytest.mark.skipif(sys.platform == "win32", reason="chmod and its mode bits belong to POSIX")
async def test_a_yes_for_one_call_is_a_yes_for_one_call(story_with: Scripted) -> None:
    """The shortest answer is the one that says nothing about the next call."""
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["chmod", "+x", "a.txt"]}], "intention": "make it runnable"}),
        calling("execute", {"steps": [{"argv": ["chmod", "+x", "b.txt"]}], "intention": "and this one"}),
        text("both runnable"),
    )
    for name in ("a.txt", "b.txt"):
        _file(story, name)

    await story.type("make both runnable")
    await story.answer("Allow once")
    await story.answer("Allow once")
    await story.finished()

    assert len(story.questions()) == 2, "nothing was written down, so the second call asks its own question"
    assert all((story.workspace / name).stat().st_mode & 0o100 for name in ("a.txt", "b.txt"))


@pytest.mark.skipif(sys.platform == "win32", reason="rm is a POSIX program")
async def test_a_denylisted_program_that_ends_something_is_asked_again_for_every_call(
    story_with: Scripted,
) -> None:
    """The yes is worth one call, because the argument that made it harmless is not on the next one."""
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["rm", "a.txt"]}], "intention": "clear the first note"}),
        calling("execute", {"steps": [{"argv": ["rm", "b.txt"]}], "intention": "and the second"}),
        text("both gone"),
    )
    for name in ("a.txt", "b.txt"):
        _file(story, name)

    await story.type("delete both notes")
    await story.answer("Allow once")
    await story.answer("Allow once")
    await story.finished()

    assert [question.prompt for question in story.questions()] == [
        "Run 'rm'? it is on the command denylist",
        "Run 'rm'? it is on the command denylist",
    ], "the same program is asked about twice, because a yes to it is worth one call"
    assert not any((story.workspace / name).exists() for name in ("a.txt", "b.txt"))


@pytest.mark.skipif(sys.platform == "win32", reason="chmod and its mode bits belong to POSIX")
async def test_a_refusal_kept_for_the_run_stops_the_next_question(story_with: Scripted) -> None:
    story = await story_with(
        calling(
            "execute",
            {
                "steps": [{"argv": ["chmod", "+x", "a.txt"]}, {"argv": ["chmod", "+x", "b.txt"]}],
                "intention": "make two notes runnable",
            },
        ),
        calling("execute", {"steps": [{"argv": ["chmod", "+x", "c.txt"]}], "intention": "and the last one"}),
        text("as you wish"),
    )
    for name in ("a.txt", "b.txt", "c.txt"):
        _file(story, name)

    await story.type("make the three notes runnable")
    await story.answer("Deny for this run")
    await story.finished()

    assert len(story.questions()) == 1, "the second call reads the decision instead of asking again"
    assert not any((story.workspace / name).stat().st_mode & 0o100 for name in ("a.txt", "b.txt", "c.txt"))


async def test_a_denied_program_stops_the_call_and_nothing_runs(story_with: Scripted) -> None:
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["rm", "keep.txt"]}], "intention": "remove the note"}),
        text("as you wish"),
    )
    _file(story, "keep.txt")

    await story.type("delete the note")
    await story.answer("Deny once")
    await story.finished()

    (_, refused) = story.requests()
    assert told(refused) == "the human did not allow running 'rm'", told(refused)
    assert "execute refused: the human did not allow running 'rm'" in story.screen(), story.screen()
    assert (story.workspace / "keep.txt").exists(), "a no means the program never started"


@pytest.mark.skipif(sys.platform == "win32", reason="sh is a POSIX shell")
async def test_a_branch_that_is_never_reached_is_never_asked_about(story_with: Scripted) -> None:
    story = await story_with(
        calling(
            "execute",
            {
                "steps": [
                    {"argv": ["sh", "-c", "exit 1"], "then": [{"argv": ["rm", "x.txt"]}]},
                    {"argv": ["sh", "-c", "echo second"]},
                ],
                "failfast": False,
                "intention": "a branch that does not run",
            },
        ),
        text("done"),
    )
    _file(story, "x.txt")

    await story.type("run the tree")
    await story.answer("y")
    await story.answer("y")
    await story.finished()

    (_, ran) = story.requests()
    assert [question.prompt.split("?")[0] for question in story.questions()] == [
        "Run sh -c '<script>'",
        "Run sh -c '<script>'",
    ], "one question per node that ran, and the skipped branch's program was never put to anybody"
    assert [question.executable_code for question in story.questions()] == ["exit 1", "echo second"], (
        "each question carries the program it is about, which is the block below its sentence"
    )
    assert told(ran).count("cmd=") == 2, "both top-level commands ran, and the branch did not"
    assert (story.workspace / "x.txt").exists()


async def test_a_shell_is_asked_about_every_time_and_the_answer_is_not_remembered(story_with: Scripted) -> None:
    """A command this build cannot answer for is worth one call: there is no name to keep a yes by."""
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["sh", "-c", "echo one"]}], "intention": "first"}),
        calling("execute", {"steps": [{"argv": ["sh", "-c", "echo two"]}], "intention": "and again"}),
        text("both"),
    )

    await story.type("say one and then two")
    await story.answer("y")
    await story.answer("y")
    await story.finished()

    asked = [question.prompt for question in story.questions()]
    assert len(asked) == 2, "the second call is asked again, and does not trade on the first answer"
    assert all(prompt.startswith("Run sh -c") for prompt in asked), asked
    assert all("runs code given on its own command line" in prompt for prompt in asked), "and says why"


async def test_the_code_a_shell_will_run_is_in_the_question_and_in_the_record(story_with: Scripted) -> None:
    """The line a shell is handed is the text that will run, so it is what the person reads and agrees to."""
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["sh", "-c", "echo one"]}], "intention": "say one"}),
        text("it said one"),
    )

    await story.type("say one")
    await story.answer("y")
    await story.finished()

    (question,) = story.questions()
    assert question.executable_code == "echo one", "the text that will run is the text that was shown"
    assert question.language == "sh", "and what it is written in, said by the side that knows the tool"
    assert question.prompt.endswith("runs code given on its own command line, and its code is below")
    assert any("  echo one" in line for line in story.notices()), "and the block is on the screen under the sentence"
    rows = [row.payload for row in await story.host.trail.entries(story.session)]
    (consent,) = [row for row in rows if isinstance(row, Consent)]
    assert (consent.tool, consent.executable_code) == ("execute", "echo one"), (
        "the record says which program the person was shown, and not only that they said yes"
    )
    assert consent.language == "sh", "and it says what the text was written in, so a reader can paint it"


async def test_a_script_the_call_will_read_is_the_code_in_the_question(story_with: Scripted) -> None:
    """An interpreter given a file reads it, so the question carries what the file says."""
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["sh", "say.sh"]}], "intention": "run the note"}),
        text("it said two"),
    )
    _ = (story.workspace / "say.sh").write_bytes(b"echo two\n")

    await story.type("run the note")
    await story.answer("y")
    await story.finished()

    (question,) = story.questions()
    assert question.executable_code == "echo two\n", "a script is a file this call reads, and the person reads it too"


async def test_a_file_that_will_be_replaced_is_shown_before_it_goes(story_with: Scripted) -> None:
    """``install`` writes over what is there, so what is there is what the person reads and agrees to lose."""
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["install", "tool", "notes.txt"]}], "intention": "install it"}),
        text("installed"),
    )
    _ = (story.workspace / "tool").write_text("new\n", encoding="utf-8")
    _ = (story.workspace / "notes.txt").write_text("the old one\n", encoding="utf-8")

    await story.type("install the tool")
    await story.answer("y")
    await story.finished()

    (question,) = story.questions()
    assert question.executable_code == "# notes.txt (what is there now)\nthe old one", (
        "the block is the text that is about to be gone"
    )
    assert question.prompt.endswith(
        "notes.txt is already there, and this command writes over it, and what is there now is below"
    )


async def test_a_commit_asks_about_the_hook_it_will_run_and_a_yes_covers_that_text(story_with: Scripted) -> None:
    """``git commit`` runs ``.git/hooks/pre-commit`` and the argv does not say so, so the file is shown."""
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["git", "commit", "-m", "one"]}], "intention": "commit once"}),
        calling("execute", {"steps": [{"argv": ["git", "commit", "-m", "two"]}], "intention": "and again"}),
        text("committed twice"),
    )
    where = story.workspace / ".git" / "hooks"
    where.mkdir(parents=True)
    _ = (where / "pre-commit").write_text("echo checking\n", encoding="utf-8")

    await story.type("commit twice")
    await story.answer("y")
    await story.finished()

    (question,) = story.questions()
    assert question.executable_code == "# .git/hooks/pre-commit\necho checking"
    assert question.prompt.endswith(
        ".git/hooks/pre-commit runs when this command does, whether or not the command was written for it,"
        " and its code is below"
    )


async def test_a_script_the_call_runs_by_its_path_is_the_code_in_the_question(story_with: Scripted) -> None:
    """``./say.sh`` is not an argument to an interpreter: it is the program, and its text is in the file."""
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["./say.sh"]}], "intention": "run the note"}),
        text("it said three"),
    )
    script = story.workspace / "say.sh"
    _ = script.write_bytes(b"echo three\n")
    script.chmod(0o755)

    await story.type("run the note")
    await story.answer("y")
    await story.finished()

    (question,) = story.questions()
    assert question.executable_code == "echo three\n", "the file the command is, is the code that runs"
    assert question.prompt.endswith("./say.sh is a file this workspace runs as a program, and its code is below")


async def test_a_compiled_program_run_by_its_path_is_named_and_not_shown(story_with: Scripted) -> None:
    """Bytes are not text, and a question that decoded them would be showing somebody nonsense."""
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["./tool"]}], "intention": "run the tool"}),
        text("it ran"),
    )
    tool = story.workspace / "tool"
    _ = tool.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 64)
    tool.chmod(0o755)

    await story.type("run the tool")
    await story.answer("y")
    await story.finished()

    (question,) = story.questions()
    assert question.executable_code == "", "there is nothing to show, and an empty block is honest"
    assert question.prompt.endswith("./tool is a compiled program, so its code is not here")


async def test_code_this_build_cannot_point_at_is_named_and_not_shown(story_with: Scripted) -> None:
    """``-m`` hands the interpreter a module: the code is on its own path, and the question says so."""
    if shutil.which("python3") is None:  # pragma: no cover — a module question needs a python to run
        pytest.skip("python3 is how a module is named")
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["python3", "-m", "json.tool"]}], "intention": "tidy the json"}),
        text("tidy"),
    )

    await story.type("tidy the json")
    await story.answer("y")
    await story.finished()

    (question,) = story.questions()
    assert question.executable_code == "", "there is no file to show, and an empty block would be a lie"
    assert question.prompt.endswith("its code is the module 'json.tool', which is not a file in this workspace")


async def test_a_call_can_take_a_name_out_of_the_environment(story_with: Scripted) -> None:
    """A command inherits what this program was started with, and inheriting is not always what was meant.

    ``GIT_DIR`` is the case this exists for: this program keeps its own versions by setting one, and a
    command that inherited it would be pointed at a repository nobody named. A null in the overlay is how
    a caller says "none of that here", which is the one thing no value can say — an empty one is a
    directory that does not exist.
    """
    was = os.environ.get("PLYNGENT_STORY_LEAK")
    os.environ["PLYNGENT_STORY_LEAK"] = "inherited"
    try:
        story = await story_with(
            calling(
                "execute",
                {
                    "steps": [
                        {
                            "argv": ["sh", "-c", "echo ${PLYNGENT_STORY_LEAK-absent}"],
                            "env": {"PLYNGENT_STORY_LEAK": None},
                        }
                    ],
                    "intention": "ask what the environment says",
                },
            ),
            text("nothing"),
            policy=_YES,
        )

        await story.type("run it")
        await story.finished()
    finally:
        if was is None:
            del os.environ["PLYNGENT_STORY_LEAK"]
        else:
            os.environ["PLYNGENT_STORY_LEAK"] = was

    (_, ran) = story.requests()
    assert "absent" in told(ran), "the name the caller took away is the one the command does not see"


@pytest.mark.skipif(sys.platform == "win32", reason="sh is a POSIX shell")
async def test_a_failure_with_nothing_after_it_is_still_a_result(story_with: Scripted) -> None:
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["sh", "-c", "exit 1"]}], "intention": "a program that fails"}),
        text("oh"),
        policy=_YES,
    )

    await story.type("run something that fails")
    await story.finished()

    (_, ran) = story.requests()
    assert "exit_code=1" in told(ran), told(ran)
    assert "execute ok: 1 of 1 commands ran" in story.screen(), (
        "the call did what it was asked; the command is what failed"
    )


@pytest.mark.skipif(sys.platform == "win32", reason="sh is a POSIX shell")
async def test_failfast_false_follows_the_failure_and_runs_the_next_node(story_with: Scripted) -> None:
    story = await story_with(
        calling(
            "execute",
            {
                "steps": [{"argv": ["sh", "-c", "exit 1"]}, {"argv": ["sh", "-c", "echo next"]}],
                "failfast": False,
                "intention": "keep going",
            },
        ),
        text("both ran"),
        policy=_YES,
    )

    await story.type("run both")
    await story.finished()

    (_, ran) = story.requests()
    assert told(ran).count("cmd=") == 2, "the second command ran even though the first one failed"
    assert "next" in told(ran), told(ran)


@pytest.mark.skipif(sys.platform == "win32", reason="sh is a POSIX shell")
async def test_what_ran_before_a_stop_is_partial_and_stays_run(story_with: Scripted) -> None:
    story = await story_with(
        calling(
            "execute",
            {
                "steps": [{"argv": ["sh", "-c", "echo first > first.txt"]}, {"argv": ["no-such-program"]}],
                "intention": "one command and one that is not there",
            },
        ),
        text("oh"),
        policy=_YES,
    )

    await story.type("run a tree that stops")
    await story.finished()

    (_, ran) = story.requests()
    assert (story.workspace / "first.txt").exists(), "a command that ran stays run, whatever came after it"
    assert told(ran).count("cmd=") == 1, "the model is handed the command that ran, and not the one that did not"
    assert any(line.startswith("execute partial: 1 of 2 commands ran") for line in story.screen()), story.screen()


@pytest.mark.skipif(sys.platform == "win32", reason="cat and grep are POSIX programs")
async def test_a_pipe_carries_the_whole_file_and_says_how_much_crossed(story_with: Scripted) -> None:
    """`cat big.txt | grep -c`: the count is of the whole file, and the body says how many bytes went on.

    The first command's output is three times one body's cap. Read as its own output it would be cut;
    read as the next program's input it all arrives, so the count the model is handed is of every line.
    """
    story = await story_with(
        calling(
            "execute",
            {
                "steps": [{"argv": ["cat", "big.txt"], "pipe": {"argv": ["grep", "-c", "needle"]}}],
                "intention": "count the needles in the whole file",
            },
        ),
        text("counted"),
    )
    _ = (story.workspace / "big.txt").write_text("needle\n" * 20_000, encoding="utf-8")

    await story.type("count the needles")
    await story.finished()

    (_, ran) = story.requests()
    handoff = told(ran)
    assert "handed=140000 bytes" in handoff, handoff
    assert "20000" in handoff, "every line of the file reached `grep`, not the first 32 000 characters"
    assert "execute ok: 2 of 2 commands ran" in story.screen(), story.screen()


async def test_a_redirect_that_leaves_the_workspace_is_refused_before_it_runs(story_with: Scripted) -> None:
    story = await story_with(
        calling(
            "execute",
            {"steps": [{"argv": ["sh", "-c", "echo x"], "pipe": "../out.txt"}], "intention": "write next door"},
        ),
        text("oh"),
    )

    await story.type("write outside")
    await story.finished()

    (_, refused) = story.requests()
    assert "escapes workspace root" in told(refused), told(refused)
    assert not (story.workspace.parent / "out.txt").exists(), "it was refused before anything ran"
    assert story.questions() == (), "a directory it may not write is not a question for the person"


@pytest.mark.skipif(sys.platform == "win32", reason="sh is a POSIX shell")
async def test_a_deadline_stops_the_command_and_says_it_did(story_with: Scripted) -> None:
    story = await story_with(
        calling(
            "execute",
            {"steps": [{"argv": ["sh", "-c", "sleep 5"], "timeout_secs": 0.05}], "intention": "wait too long"},
        ),
        text("it never answered"),
        policy=_YES,
    )

    await story.type("wait for an answer that does not come")
    await story.finished()

    (_, ran) = story.requests()
    assert told(ran).startswith("1 of 1 commands ran: no answer within"), (
        "the model reads why it stopped, not only which command it ran"
    )
    assert "timed_out=true" in told(ran), told(ran)
    assert any(line.startswith("execute partial: 1 of 1 commands ran") for line in story.screen()), story.screen()


async def test_a_process_that_outlived_its_group_is_said_to_the_model(story_with: Scripted) -> None:
    """A deadline cannot reach what left the group, so the record says so and this end is closed.

    The command is a shell that starts a ``setsid`` in the background and then hangs. The kill takes the
    shell and everything still in its group; that one process is not in it and is still holding the
    output. What a model is handed is the newest truth there is — ``escaped=true`` beside ``timed_out=true``
    — because nothing portable can promise to stop that process, and leaving it unsaid is what makes a
    stray program a mystery later.
    """
    if shutil.which("setsid") is None:  # pragma: no cover — the case is util-linux's own program
        pytest.skip("setsid is how a process leaves the group this build kills")
    story = await story_with(
        calling(
            "execute",
            {
                "steps": [{"argv": ["sh", "-c", "setsid sleep 5 & echo out; sleep 5"], "timeout_secs": 0.05}],
                "intention": "leave something behind",
            },
        ),
        text("it left something behind"),
        policy=_YES,
    )

    await story.type("run something that escapes the group")
    await story.finished()

    (_, ran) = story.requests()
    assert "timed_out=true" in told(ran).splitlines(), told(ran)
    assert "escaped=true" in told(ran).splitlines(), told(ran)
    assert "out" in told(ran), "and what it said before the deadline is still the answer"


async def test_a_tree_that_could_not_run_is_an_argument_error_and_asks_nobody(story_with: Scripted) -> None:
    story = await story_with(
        calling("execute", {"steps": [], "intention": "run nothing"}),
        text("nothing to run"),
    )

    await story.type("run an empty tree")
    await story.finished()

    (_, refused) = story.requests()
    assert "must not be empty" in told(refused), told(refused)
    assert story.questions() == (), "an argument error is not something a person is asked about"


async def test_a_program_that_prints_a_credential_prints_the_mark_instead(story_with: Scripted) -> None:
    """A program reads what it was started with, so the environment is a place a credential comes back from.

    Both readers of a call are the one string, so covering it before either of them sees it is what makes
    this hold for the person's screen and for the message the model is sent alike.
    """
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["sh", "-c", f"printf '%s' {SECRET}"]}], "intention": "print it"}),
        text("printed"),
        routes=[
            Route(
                name="endpoint",
                dialect="chat-completions",
                models=(ModelEntry(name="m", caps=Caps(max_output=64)),),
                secret=SECRET,
            )
        ],
        policy=_YES,
    )

    await story.type("print the credential")
    await story.finished()

    assert SECRET not in story.screen(), "the person's screen"
    (_, answered) = story.requests()
    assert SECRET not in told(answered), "and the model's side of the same call"
    assert MARK in told(answered), "where the call says something was removed instead"


async def test_a_command_whose_job_a_tool_does_is_told_so_once(story_with: Scripted) -> None:
    """The suggestion is about the next call: it arrives in the result, and the tree's repeats are one line."""
    story = await story_with(
        calling(
            "execute",
            {
                "steps": [{"argv": ["cat", "a.txt"]}, {"argv": ["cat", "b.txt"]}],
                "intention": "read two notes",
            },
        ),
        text("read"),
    )
    for name in ("a.txt", "b.txt"):
        _file(story, name)

    await story.type("read the notes")
    await story.finished()

    (_, answered) = story.requests()
    hints = [line for line in told(answered).splitlines() if line.startswith("hint:")]

    assert len(hints) == 1, told(answered)
    assert "read" in hints[0], "the tool is named, or the sentence says nothing a model can act on"


async def test_a_command_with_no_tool_is_told_nothing(story_with: Scripted) -> None:
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["pytest", "--version"]}], "intention": "see the version"}),
        text("seen"),
    )

    await story.type("which pytest is this")
    await story.finished()

    (_, answered) = story.requests()
    assert not [line for line in told(answered).splitlines() if line.startswith("hint:")], told(answered)
