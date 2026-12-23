"""One call that runs a program: what it may call, what it prints, and who is asked before it starts.

A program is the tool whose work is a loop — several calls, one answer, and only what it prints comes
back — so these stories are its outside: the question a person answers once for the plan, the text the
model is handed afterwards, and the three plans that are refused before anybody is asked anything.

The group is asked for first, because that is how a model reaches these tools at all: ``run_toolscript``
travels in ``code``, and nothing about it arrives before the round that asked.
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from plyngent.kernel.cancel import CancelToken
from plyngent.kernel.resources import Root
from plyngent.kernel.skills import Skills
from plyngent.kernel.trail import Effect
from plyngent.wire.ask import Severity
from plyngent_creative.model import calling, text, told
from tests import repositories

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from tests.stories.driver import Story

    type Scripted = Callable[..., Awaitable[Story]]

_GROUP = calling("tool_require", {"group": "code"})
"""The first round of every story here: the group."""

_FINDING = """\
found = glob_paths(pattern="*.txt")
for line in str(found).splitlines():
    print(line)
print("that is all")
"""
"""A program that finds the notes and prints each one: a listing, a loop, and the one way back."""


def _file(story: Story, name: str, said: str = "x") -> None:
    """A file in the story's workspace, put there before the story says anything."""
    _ = (story.workspace / name).write_text(said, encoding="utf-8")


async def test_a_step_inherits_the_programs_intention_unless_it_gives_its_own(story_with: Scripted) -> None:
    code = 'print(read(path="a"))\nprint(read(path="b", intention="check the index"))'
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": code, "tools": ["read"], "intention": "compare notes"}),
        text("done"),
    )
    _file(story, "a")
    _file(story, "b")
    await story.type("compare")
    await story.finished()
    assert [line for line in story.screen() if line.startswith("Calling read")] == [
        "Calling read: compare notes",
        "Calling read: check the index",
    ]


async def test_a_program_calls_the_tools_in_its_plan_and_prints_what_it_found(story_with: Scripted) -> None:
    story = await story_with(
        _GROUP,
        calling("tool_require", {"group": "skills"}),
        calling(
            "run_toolscript",
            {"code": _FINDING, "tools": ["glob_paths", "write_file"], "intention": "find the notes"},
        ),
        text("found them"),
    )
    _file(story, "notes.txt")

    await story.type("find the notes in one program")
    await story.finished()
    assert not story.questions()

    answered = told(story.requests()[-1])
    assert "notes.txt" in answered, answered
    assert "that is all" in answered, "what the program printed is what came back"
    assert any(line.startswith("run_toolscript ok: the program printed") for line in story.screen()), story.screen()


async def test_a_program_can_call_a_tool_whose_field_is_named_name(story_with: Scripted, tmp_path: Path) -> None:
    """``call``'s own first parameter is positional-only, so a tool with a ``name`` field is still callable.

    Every field a generated function passes is a keyword, and ``skill_read`` takes one called ``name``: bound
    to the shim's own parameter it stops the program before it reads anything, with an error about a name
    being given twice.
    """
    root = tmp_path / "skills"
    directory = root / "alpha"
    directory.mkdir(parents=True)
    _ = (directory / "SKILL.md").write_text("---\nname: alpha\ndescription: the first\n---\n\n# it\n\nbody\n")
    store = Skills((Root(path=root, origin="mine", scope="user"),))

    story = await story_with(
        _GROUP,
        calling("tool_require", {"group": "skills"}),
        calling(
            "run_toolscript",
            {"code": 'print(skill_read(name="alpha"))', "tools": ["skill_read"], "intention": "read it"},
        ),
        text("done"),
        skills=store,
    )

    await story.type("show me the tools, then read the first skill")
    await story.finished()

    screen = "\n".join(story.screen())
    assert "skill_read ok: read alpha/SKILL.md" in screen, screen
    assert "run_toolscript ok: the program printed" in screen, "the step came back to the program and it printed"
    assert "multiple values" not in screen, "the shim took the name the tool asked for"


async def test_a_program_carries_text_that_is_not_ascii_through_both_pipes(story_with: Scripted) -> None:
    """The program's pipes speak UTF-8, so the machine's code page never touches what it read or printed."""
    code = 'print("标记：" + str(read(path="笔记.txt")))\n'
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": code, "tools": ["read"], "intention": "读一份中文笔记"}),
        text("读完了"),
    )
    _file(story, "笔记.txt", "内容——带标点。“引号”")

    await story.type("read the note")
    await story.finished()

    answered = told(story.requests()[-1])
    assert "标记：" in answered, "what the program printed came back as the characters it wrote"
    assert "内容——带标点" in answered, answered


_BOTH = """\
try:
    read(path="missing.txt")
except ToolFailed as exc:
    print([exc.result])
print([glob_paths(pattern="*.txt")])
"""
"""One call that failed and one that worked, printed the way a program debugging a loop prints them."""


async def test_a_result_printed_in_a_container_says_which_fields_it_carries(story_with: Scripted) -> None:
    """`print(r)` is the body, and `print([r])` describes each call: the description is what a loop reads.

    The description names the fields a program may read, so the shape is what it is for. A value that says
    nothing is left out, and the angle brackets keep a reader from copying it into a program.
    """
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": _BOTH, "tools": ["read", "glob_paths"], "intention": "both"}),
        text("both read"),
    )
    _file(story, "notes.txt")

    await story.type("read one that is missing, and one that is there")
    await story.finished()

    printed = re.findall(r"<Result [^>]*>", told(story.requests()[-1]))
    assert len(printed) == 2, printed
    failed, worked = printed
    assert failed.startswith("<Result status='failed' failure="), failed
    assert " summary=" in failed, "and it says what went wrong, cut to one line"
    assert worked.startswith("<Result status='ok' summary="), worked
    assert worked.endswith("parts=(1 item)>"), worked
    assert "failure=" not in worked and "documents=" not in worked, "a field that says nothing is left out"


async def test_a_program_that_can_only_read_starts_without_a_question(story_with: Scripted) -> None:
    """The question is about what a program may change, so a plan of reads is entered the way one read is.

    What bounds such a program is the plan it was given and the hook that keeps it there, and neither of
    them is a person's to answer.
    """
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": _FINDING, "tools": ["glob_paths"], "intention": "find the notes"}),
        text("found them"),
    )
    _file(story, "notes.txt")

    await story.type("find the notes in one program")
    await story.finished()

    assert not story.questions(), "nobody was asked about a program that can only read"
    answered = told(story.requests()[-1])
    assert "notes.txt" in answered, answered
    assert any(line.startswith("run_toolscript ok: the program printed") for line in story.screen()), story.screen()


async def test_a_result_a_program_never_prints_never_reaches_the_conversation(story_with: Scripted) -> None:
    """The whole of what a program buys: the calls it makes whose answers cost the conversation nothing."""
    code = 'print(len(str(glob_paths(pattern="*.txt"))))\n'
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": code, "tools": ["glob_paths"], "intention": "count the notes"}),
        text("counted"),
    )
    _file(story, "notes.txt")

    await story.type("count them")
    await story.finished()

    answered = told(story.requests()[-1])
    assert "notes.txt" not in answered, "the listing the program read is not in the conversation"
    assert answered.startswith("the program printed"), answered


async def test_a_program_that_prints_nothing_says_so(story_with: Scripted) -> None:
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": "x = 1\n", "tools": ["glob_paths"], "intention": "think"}),
        text("nothing to say"),
    )

    await story.type("do something quiet")
    await story.finished()

    assert told(story.requests()[-1]) == "the program printed nothing, so nothing came back"


async def test_a_name_outside_the_plan_is_refused_before_anybody_is_asked(story_with: Scripted) -> None:
    story = await story_with(
        _GROUP,
        calling(
            "run_toolscript",
            {"code": 'print(call("read", path="notes.txt"))', "tools": ["glob_paths"], "intention": "read it"},
        ),
        text("oh"),
    )

    await story.type("read the note")
    await story.finished()

    refused = told(story.requests()[-1])
    assert "not in its plan" in refused, refused
    assert "glob_paths" in refused, "and the answer names what the program could have called"
    assert story.questions() == (), "a program that would be refused is nobody's question"


async def test_a_program_that_reaches_for_a_dunder_is_refused_and_not_run(story_with: Scripted) -> None:
    story = await story_with(
        _GROUP,
        calling(
            "run_toolscript", {"code": "print((1).__class__)", "tools": ["glob_paths"], "intention": "look inside"}
        ),
        text("oh"),
    )

    await story.type("reach for the class")
    await story.finished()

    assert any(
        line.startswith("run_toolscript refused: this program reaches for '__class__'") for line in story.screen()
    ), story.screen()
    assert story.questions() == (), "the scan answers this one, and a person is not put to it"


async def test_a_step_that_failed_ends_the_program_and_what_it_printed_still_arrives(story_with: Scripted) -> None:
    """A program's steps stand whether or not the program finishes: the text is its own account."""
    code = 'print("before")\nread(path="missing.txt")\nprint("after")\n'
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": code, "tools": ["read"], "intention": "read a note that is not there"}),
        text("oh"),
    )

    await story.type("read what is not there")
    await story.finished()

    answered = told(story.requests()[-1])
    assert "before" in answered, "the line the program printed before the step that failed is still the answer"
    assert "after" not in answered, "and the program stopped where the step it did not catch failed"
    assert "missing.txt" in answered, answered
    assert any(line.startswith("run_toolscript failed:") for line in story.screen()), story.screen()


async def _two_writes(story_with: Scripted) -> tuple[Story, list[Effect]]:
    """One program that writes two notes, its two step rows, and the story it ran in."""
    code = 'write_file(path="first.txt", content="one")\nwrite_file(path="second.txt", content="two")\nprint("both")\n'
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": code, "tools": ["write_file"], "intention": "write two notes"}),
        text("both"),
    )

    await story.type("write two notes in one program")
    await story.answer("y")
    await story.answer("y")
    await story.finished(patience=15)

    rows = [
        (row.id, row.payload)
        for row in await story.host.trail.entries(story.session)
        if isinstance(row.payload, Effect)
    ]
    *steps, (_, owner) = rows
    assert owner.step_ids == tuple(key for key, _ in steps)
    assert not owner.revision and not owner.changed
    return story, [row for _, row in steps]


async def test_each_step_of_a_program_leaves_its_own_row(story_with: Scripted) -> None:
    """A step has no result in the history to hang below, so its row is a root with its own address."""
    _story, steps = await _two_writes(story_with)

    assert [(row.call, row.tool, tuple(Path(one).name for one in row.changed)) for row in steps] == [
        ("tool-2/s1", "write_file", ("first.txt",)),
        ("tool-2/s2", "write_file", ("second.txt",)),
    ], "one change per step in execution order"


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
async def test_the_call_that_runs_a_program_adds_no_version(story_with: Scripted) -> None:
    """The call changes no path of its own, and every step beneath it already kept its own version."""
    story, steps = await _two_writes(story_with)
    assert all(row.revision for row in steps), "and each of them names the version its bytes are kept under"

    store = story.host.history
    assert store is not None, "this host keeps versions, or there would be nothing to compare"
    head = await store.head(scope=CancelToken().at("story"))
    assert head == steps[-1].revision, "the version in force after the call is the one its last step left"


async def test_a_program_that_prints_past_its_budget_is_stopped_and_says_so(story_with: Scripted) -> None:
    """What a program prints is held in a buffer, so the buffer is where the size of it is counted."""
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": 'print("x" * 2_000_000)', "tools": ["glob_paths"], "intention": "flood"}),
        text("oh"),
    )

    await story.type("print more than a program may")
    await story.finished()

    assert told(story.requests()[-1]) == "the program printed more than 1048576 characters"
    assert any(line.startswith("run_toolscript failed: the program printed more than") for line in story.screen())


async def test_a_program_that_calls_past_its_budget_is_stopped_and_says_so(story_with: Scripted) -> None:
    """Two hundred steps is the wall: a loop that reads one file per line has no answer of its own."""
    code = 'for _ in range(205):\n    glob_paths(pattern="*.txt")\nprint("done")\n'
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": code, "tools": ["glob_paths"], "intention": "one call too many"}),
        text("oh"),
    )
    _file(story, "notes.txt")

    await story.type("walk past the wall")
    await story.finished()

    answered = told(story.requests()[-1])
    assert "more than 200 calls" in answered, answered
    assert "done" not in answered, "the line after the budget ran is not in the answer"


async def test_a_result_can_be_read_as_a_value_and_its_handle_given_back(story_with: Scripted) -> None:
    """What a step answers is an object, so a program asks it questions."""
    code = """\
big = read(path="big.txt", limit=100000)
print(big.status, big.ok, big.failure == "", len(big.documents))
first = read(document_id=big.documents[0], limit=1)
print(str(first))
"""
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": code, "tools": ["read"], "intention": "read a big file in pieces"}),
        text("read it"),
    )
    _file(story, "big.txt", "needle\n" * 20_000)

    await story.type("read the big file")
    await story.finished()

    answered = told(story.requests()[-1]).splitlines()
    assert "ok True True 1" in answered, answered
    assert "needle" in answered, "the handle the first step handed back is what the second one read"


@pytest.mark.parametrize("approve", [True, False])
async def test_a_program_asks_when_a_step_escalates(story_with: Scripted, approve: bool) -> None:
    code = (
        'for name in ["first", "notes"]:\n'
        '    write_file(path=name+".txt", content="new", overwrite=name == "notes")\nprint("wrote it")\n'
    )
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": code, "tools": ["write_file"], "intention": "replace the note"}),
        text("oh"),
    )
    _file(story, "notes.txt", "old")

    await story.type("replace the note from inside a program")
    await story.answer("y")
    await story.answer("Allow once" if approve else "Deny once")
    await story.finished()

    _, step = story.questions()
    assert step.severity is Severity.CONFIRM
    assert (story.workspace / "first.txt").read_text() == "new"
    assert (story.workspace / "notes.txt").read_text() == ("new" if approve else "old")
    assert ("wrote it" in told(story.requests()[-1])) is approve


@pytest.mark.skipif(sys.platform == "win32", reason="chmod changes POSIX mode bits")
async def test_a_program_grant_ends_with_the_script(story_with: Scripted) -> None:
    code = 'for name in ["a", "b"]:\n    execute(steps=[{"argv": ["chmod", "+x", name]}])'
    args = {"code": code, "tools": ["execute"], "intention": "make notes runnable"}
    story = await story_with(_GROUP, calling("run_toolscript", args), calling("run_toolscript", args), text("done"))
    for name in ("a", "b"):
        _file(story, name)
    await story.type("run twice")
    await story.answer("Allow for this script")
    await story.answer("Deny once")
    await story.finished()
    assert len(story.questions()) == 2
    assert all((story.workspace / name).stat().st_mode & 0o100 for name in ("a", "b"))


async def test_a_python_file_under_pdm_reaches_review_with_its_language(story_with: Scripted) -> None:
    code = 'execute(steps=[{"argv": ["pdm", "run", "python", ".somedir/somescript.py"]}])'
    args = {"code": code, "tools": ["execute"], "intention": "review the script"}
    story = await story_with(_GROUP, calling("run_toolscript", args), text("done"))
    (story.workspace / ".somedir").mkdir()
    _file(story, ".somedir/somescript.py", "print(123)")
    await story.type("run")
    await story.answer("n")
    await story.finished()
    (question,) = story.questions()
    assert question.executable_code == "print(123)"
    assert question.language == "python"


async def test_versions_follow_steps_even_when_the_program_stops(story_with: Scripted) -> None:
    args = {
        "intention": "write a note",
        "tools": ["write_file", "edit_replace"],
        "code": 'write_file(path="note", content="1")\nedit_replace(path="note",old_string="1",new_string="2")\n1/0',
    }
    story = await story_with(_GROUP, calling("run_toolscript", args), text("stopped"))
    await story.type("write then stop")
    await story.answer("y")
    await story.answer("y")
    await story.finished()
    await story.type("/versions status --path note")
    await story.wrote("2 linked changes; created on this branch")


async def test_presence_holds_the_program_behind_the_question(
    story_with: Scripted, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("plyngent.kernel.link.HOLD_SECONDS", 0.25)
    monkeypatch.setattr("plyngent.kernel.tools.code.sandbox.WALL_SECONDS", 1.0)
    args = {
        "code": 'write_file(path="notes", content="new", overwrite=True)',
        "tools": ["write_file"],
        "intention": "update",
    }
    story = await story_with(_GROUP, calling("run_toolscript", args), text("done"))
    _file(story, "notes", "old")
    await story.type("replace")
    await story.asked_a_question()
    await asyncio.sleep(1.2)
    await story.answer("Allow once")
    await story.finished()
    assert (story.workspace / "notes").read_text() == "new"


async def test_overwrite_permission_ends_with_the_script(story_with: Scripted) -> None:
    code = 'for name in ["one", "two"]:\n    write_file(path=name, content="new", overwrite=True)'
    args = {"code": code, "tools": ["write_file"], "intention": "update notes"}
    story = await story_with(_GROUP, calling("run_toolscript", args), calling("run_toolscript", args), text("done"))
    for name in ("one", "two"):
        _file(story, name, "old")
    await story.type("update twice")
    for answer in ("Allow under . for this script", "Deny once"):
        await story.answer(answer)
    await story.finished()
    assert len(story.questions()) == 2
    for name in ("one", "two"):
        assert (story.workspace / name).read_text() == "new"


async def test_a_program_is_given_a_few_modules_and_no_way_to_reach_the_rest(story_with: Scripted) -> None:
    """The namespace is the fence: a module nobody gave it is refused, and the names that reach past are not there.

    The static scan says what it found and is evidence; this is what holds, which is why it is worth a story
    of its own.
    """
    code = """\
import json
print("json:", json.dumps([1]))
try:
    import os
except Exception as exc:
    print("os:", exc)
try:
    open("notes.txt")
except NameError as exc:
    print("open:", exc)
try:
    getattr(json, "dumps")
except NameError as exc:
    print("getattr:", exc)
help("nope")
"""
    story = await story_with(
        _GROUP,
        calling("run_toolscript", {"code": code, "tools": ["read"], "intention": "ask what it was given"}),
        text("told"),
    )

    await story.type("ask the program what it can reach")
    await story.finished()

    answered = told(story.requests()[-1]).splitlines()
    assert "json: [1]" in answered, answered
    assert "os: import os" in answered, "a module it was not given is refused by the namespace's own import"
    assert any(line.startswith("open: name 'open' is not defined") for line in answered), answered
    assert any(line.startswith("getattr: name 'getattr' is not defined") for line in answered), answered
    assert "not here: nope. this program may call: read" in answered, "a name it cannot call lists the ones it can"
