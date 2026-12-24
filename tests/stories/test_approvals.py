"""What a person is asked before a call changes something, and what remembering an answer means.

A posture is derived from what a tool declares: writing a file is agreed to once per
path and then never again, replacing one is agreed to every time, deleting something permanently is
agreed to every time, and reading is not agreed to at all. These stories are about the person's side of
that — which question appears, how often, and what a no does.
"""

from __future__ import annotations

import asyncio
import shlex
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from plyngent.boot import Configured, install
from plyngent.cli.app import App
from plyngent.cli.grammar import build
from plyngent.cli.line import PromptEditor
from plyngent.cli.menu import POINTER
from plyngent.cli.terminal import Terminal
from plyngent.kernel.model import Call, Reply, Result
from plyngent.kernel.trail import Consent
from plyngent.wire.ask import Confirmation, Grades
from plyngent.wire.command import Inherit, Open, Submit
from plyngent_creative.model import ScriptedModel, calling, text, told
from tests.cli.screenbox import SUPPORTED, Screenbox

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from plyngent.kernel.trail import Entry
    from tests.stories.driver import Story

    type Scripted = Callable[..., Awaitable[Story]]


async def _asked(story: Story) -> tuple[Entry, ...]:
    """Every question this conversation put to somebody, as the journal kept it."""
    rows = await story.host.trail.entries(story.session)
    return tuple(entry for entry in rows if isinstance(entry.payload, Consent))


async def test_an_edit_whose_anchor_is_not_there_is_answered_without_a_question(story_with: Scripted) -> None:
    """A yes is spent on a call that could never have written anything, and the model wrote the anchor.

    The text a replacement names is the model's memory of what it read, so "the file does not have it"
    is the ordinary mistake. Nobody is asked about it: the answer is the one the run would have given,
    and the file is untouched either way.
    """
    story = await story_with(
        calling("edit_replace", {"path": "notes.txt", "old_string": "one", "new_string": "two"}),
        text("done"),
    )
    _ = (story.workspace / "notes.txt").write_text("uno", encoding="utf-8")

    await story.type("change the note")

    await story.until("edit_replace failed: old_string not found in notes.txt")
    assert story.questions() == (), "a call that could not have worked was not put to anybody"
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "uno"


async def test_a_numbered_edit_whose_anchors_moved_is_answered_without_a_question(story_with: Scripted) -> None:
    """The same for the two lines a numbered edit repeats: an anchor that is not there answers first."""
    above = "a" * 60
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "changed\n",
                "before": "a" * 59 + "b",
                "after": None,
            },
        ),
        text("done"),
    )
    note = story.workspace / "notes.txt"
    _ = note.write_text(f"{above}\nsecond\n", encoding="utf-8")

    await story.type("change the middle")
    await story.finished()

    assert "edit_lineno refused: notes.txt: line 1 does not end with what before gave" in story.screen(), story.screen()
    assert story.questions() == (), "a call whose anchor disagrees with the file was not put to anybody"
    assert note.read_text(encoding="utf-8") == f"{above}\nsecond\n"


async def test_an_edit_outside_the_workspace_is_not_read_to_answer_it(story_with: Scripted, tmp_path: Path) -> None:
    """The one order the rehearsal may not turn around: nothing outside the root is read without a grant.

    The call is answered about the path, which is the fact the workspace owns. That it was not also answered
    about the anchor is the evidence: a rehearsal that had looked would have said the text was not there.
    """
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    note = outside / "notes.txt"
    _ = note.write_text("kept outside\n", encoding="utf-8")
    story = await story_with(
        calling(
            "edit_replace",
            {"path": "../elsewhere/notes.txt", "old_string": "nothing like this", "new_string": "x"},
        ),
        text("done"),
    )

    await story.type("change the note that is kept outside")
    await story.finished()

    assert story.questions() == (), "a path the workspace does not hold is not worth a question about its text"
    said = "\n".join(story.screen())
    assert "edit_replace refused: path escapes workspace root" in said, story.screen()
    assert "old_string not found" not in said, "the rehearsal read nothing outside the workspace"
    assert note.read_text(encoding="utf-8") == "kept outside\n"


async def test_a_write_asks_once_for_a_path_and_again_for_another(story_with: Scripted) -> None:
    story = await story_with(
        calling("edit_replace", {"path": "notes.txt", "old_string": "one", "new_string": "two"}),
        calling("edit_replace", {"path": "notes.txt", "old_string": "two", "new_string": "three"}),
        calling("write_file", {"path": "other.txt", "content": "fresh"}),
        text("done"),
    )
    _ = (story.workspace / "notes.txt").write_text("one", encoding="utf-8")

    await story.type("change some notes")
    await story.answer("y")
    await story.answer("y")

    assert [question.prompt for question in story.questions()] == [
        "Allow edit_replace on notes.txt?",
        "Allow write_file on other.txt?",
    ], "the second change to the same path was not asked about again, and a new path was"
    # The last call writes its file on a thread, so the story waits for it to have come back before
    # reading the disk: nothing here may turn "the work has not finished" into an assertion.
    await story.until("wrote 5 chars to other.txt")
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "three"
    assert (story.workspace / "other.txt").read_text(encoding="utf-8") == "fresh"


async def test_allowing_a_new_file_does_not_allow_editing_it(story_with: Scripted) -> None:
    """One path, two questions: creating a file is the lighter ask, and a yes answers only its own."""
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "one\n"}),
        calling("edit_replace", {"path": "notes.txt", "old_string": "one", "new_string": "two"}),
        calling("edit_replace", {"path": "notes.txt", "old_string": "two", "new_string": "three"}),
        text("done"),
    )

    await story.type("write it, then change it twice")
    await story.answer("y")
    await story.answer("y")
    await story.finished(patience=30)

    assert [question.prompt for question in story.questions()] == [
        "Allow write_file on notes.txt?",
        "Allow edit_replace on notes.txt?",
    ], "the second change is the same call as the first, and it is the first that had to be agreed to"
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "three\n"


async def test_replacing_a_file_is_asked_about_every_time(story_with: Scripted) -> None:
    """An approval to create a file is not an approval to overwrite it: the two are different calls."""

    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "one"}),
        calling("write_file", {"path": "notes.txt", "content": "two", "overwrite": True}),
        calling("write_file", {"path": "notes.txt", "content": "three", "overwrite": True}),
        text("done"),
    )

    await story.type("write some notes")
    await story.answer("y")
    await story.answer("Allow once")
    await story.answer("Allow once")
    assert len(story.questions()) == 3
    await story.until("wrote 5 chars to notes.txt")
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "three"


@pytest.mark.parametrize("grant", [True, False])
async def test_a_run_decision_covers_later_overwrites(story_with: Scripted, grant: bool) -> None:
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "two", "overwrite": True}),
        calling("write_file", {"path": "notes.txt", "content": "three", "overwrite": True}),
        text("done"),
    )
    note = story.workspace / "notes.txt"
    note.write_bytes(b"one")
    await story.type("update twice")
    await story.answer("Allow this file for this run" if grant else "Deny this file for this run")
    await story.finished(patience=30)
    assert len(story.questions()) == 1
    assert note.read_bytes() == (b"three" if grant else b"one")


@pytest.mark.parametrize("lifetime", ["this session", "this workspace"])
@pytest.mark.parametrize("grant", [True, False])
async def test_an_overwrite_decision_survives_restart(tmp_path: Path, lifetime: str, grant: bool) -> None:
    from tests.stories.driver import Story

    root = tmp_path / "project"
    root.mkdir()
    note = root / "notes.txt"
    note.write_bytes(b"old")
    for turn, session in ((1, "main"), (2, "main"), (1, "other")):
        value = f"{session}-{turn}"
        model = ScriptedModel(
            [calling("write_file", {"path": note.name, "content": value, "overwrite": True}), text("done")]
        )
        story = await Story.start(root, session=session, model=model, journal=tmp_path / "journal.db")
        try:
            await story.type("replace the note")
            independent = session == "other" and lifetime == "this session"
            if independent:
                await story.answer("Allow once")
            elif turn == 1 and session == "main":
                verb = "Allow" if grant else "Deny"
                await story.answer(f"{verb} this file for {lifetime}")
            await story.finished(turn)
            assert len(story.questions()) == int(independent or (session == "main" and turn == 1))
            assert note.read_text() == (value if grant or independent else "old")
        finally:
            await story.close()


_FOUR = ("a.txt", "b.txt", "c.txt", "d.txt")


def _changing_all_four() -> Reply:
    """One answer that asks for four replacements at once, one file each."""
    return Reply(
        calls=tuple(
            Call(
                id=f"c{number}",
                tool="edit_replace",
                arguments=f'{{"path": "{name}", "old_string": "one", "new_string": "two"}}',
            )
            for number, name in enumerate(_FOUR, start=1)
        )
    )


async def test_four_calls_asked_at_once_reach_the_person_one_at_a_time(story_with: Scripted) -> None:
    """One cursor, four questions: each clock starts when the prompt takes the question, so a person
    answers all four, so none is left behind a clock that runs out unseen.
    """
    story = await story_with(_changing_all_four(), text("done"))
    for name in _FOUR:
        _ = (story.workspace / name).write_text("one", encoding="utf-8")

    await story.type("change all four")
    for _ in _FOUR:
        await story.answer("y")
    await story.finished(patience=30)

    assert sorted(question.prompt for question in story.questions()) == sorted(
        f"Allow edit_replace on {name}?" for name in _FOUR
    ), "one question per call"
    rows = await _asked(story)
    assert [(row.payload.by, row.payload.accepted) for row in rows] == [("human", True)] * 4, (
        "every one of them was a person's yes, and none ran out while waiting its turn"
    )
    assert [one.read_text(encoding="utf-8") for one in (story.workspace / name for name in _FOUR)] == ["two"] * 4


async def test_when_nobody_answers_four_questions_each_waits_its_own_turn(story_with: Scripted) -> None:
    """Nobody at the keyboard: each question waits its own grade, one after another, and every one of
    them is a deadline.
    """
    story = await story_with(_changing_all_four(), text("done"), grades=Grades(confirm=0.05))
    for name in _FOUR:
        _ = (story.workspace / name).write_text("one", encoding="utf-8")

    began = time.monotonic()
    await story.type("change all four")
    await story.finished()
    took = time.monotonic() - began

    rows = await _asked(story)
    assert [(row.payload.by, row.payload.accepted) for row in rows] == [("timeout", False)] * 4, (
        "four deadlines, and no question that nobody was ever shown"
    )
    assert all((story.workspace / name).read_text(encoding="utf-8") == "one" for name in _FOUR)
    assert took >= 3 * 0.05, "the four waited in turn, because a person can only be asked one at a time"


async def test_every_question_put_to_a_person_is_one_row_of_the_journal(story_with: Scripted) -> None:
    """A yes and a no are both written down, and neither is written into anything a model reads.

    The record a call leaves says which approvals it *earned*, so a refusal earns nothing and cannot say
    the call was ever put to anybody. This is the other side of it: one row per question, at the level it
    was asked, with who answered and what they said — which is the only thing that can answer "which
    danger questions did a policy answer, and which did a person say no to".
    """
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "hi"}),
        calling("delete_path", {"path": "notes.txt", "permanent": True, "intention": "take it back"}),
        text("done"),
    )
    await story.require("fs")

    await story.type("write it, then take it back")
    await story.answer("y")
    await story.answer("Deny once")
    await story.finished()

    rows = await _asked(story)
    assert [(row.payload.tool, row.payload.call, row.payload.kind) for row in rows] == [
        ("write_file", "tool-1", "confirmation"),
        ("delete", "tool-2", "selection"),
    ], "which call asked, and which kind of question it was"
    assert [(row.payload.severity, row.payload.by, row.payload.accepted) for row in rows] == [
        ("routine", "human", True),
        ("", "human", None),
    ], "a confirmation records its level and its answer; a choice records the person who made it"
    assert [row.payload.question for row in rows] == [
        "Allow write_file on notes.txt?",
        "Delete notes.txt? Session and workspace choices survive restart.",
    ], "the question itself, not only the fact that one was asked"
    assert [row.begin_after for row in rows] == [None, None], "a question is a root: no turn continues from one"
    assert {row.id for row in rows} <= set((await story.host.trail.shape(story.session)).roots)
    assert not [said for request in story.requests() for said in request.messages if said.text.startswith("Allow ")], (
        "a model is not told what a person agreed to before its call ran"
    )


async def test_a_refused_write_does_not_happen_and_the_model_is_told(story_with: Scripted) -> None:
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "hi"}),
        text("as you wish"),
    )

    await story.type("write a note")
    await story.answer("n")
    await story.finished()

    assert not (story.workspace / "notes.txt").exists(), "a no means nothing was written"
    assert "write_file refused: the human did not allow this call" in story.screen()
    (_, second) = story.requests()
    refused = second.messages[-1]
    assert isinstance(refused, Result) and refused.text == "the human did not allow this call", (
        "the model is told what happened, not left guessing"
    )
    assert "hint:" not in refused.text, "and nothing is offered, because nothing lifts a person's no"


async def test_a_yes_to_a_delete_into_the_trash_does_not_cover_the_permanent_one(
    story_with: Scripted,
) -> None:
    """A yes to a delete a person could undo says nothing about the one they could not."""
    story = await story_with(
        calling("delete_path", {"path": "notes.txt", "intention": "it is stale"}),
        text("that worked"),
        calling("delete_path", {"path": "notes.txt", "permanent": True, "intention": "now for good"}),
        text("done"),
    )
    note = story.workspace / "notes.txt"
    _ = note.write_text("x", encoding="utf-8")
    await story.require("fs")

    await story.type("clear the note out")
    await story.answer("y")
    await story.finished()
    _ = note.write_text("x", encoding="utf-8")
    await story.type("and take this one back for good")
    await story.answer("Allow once")
    await story.finished()

    assert [(question.prompt, question.severity) for question in story.questions()] == [
        ("Allow delete_path on notes.txt?", "confirm"),
        ("Delete notes.txt? Session and workspace choices survive restart.", "danger"),
    ], "a delete into the trash is confirmed, and the same path deleted for good is asked about again"


async def test_a_permanent_delete_asks_every_time(story_with: Scripted) -> None:
    story = await story_with(
        calling("delete_path", {"path": "gone.txt", "permanent": True, "intention": "remove it"}),
        calling("delete_path", {"path": "gone.txt", "permanent": True, "intention": "remove it again"}),
        text("done"),
    )
    _ = (story.workspace / "gone.txt").write_text("x", encoding="utf-8")
    await story.require("fs")

    await story.type("delete it")
    await story.answer("Allow once")
    await story.answer("Allow once")

    assert [question.prompt for question in story.questions()] == [
        "Delete gone.txt? Session and workspace choices survive restart.",
        "Delete gone.txt? Session and workspace choices survive restart.",
    ], "an irreversible call is not remembered, so the same question comes back"


@pytest.mark.parametrize("grant", [True, False])
async def test_a_permanent_delete_decided_for_the_run_is_not_asked_again(story_with: Scripted, grant: bool) -> None:
    story = await story_with(
        calling("delete_path", {"path": "one.txt", "permanent": True, "intention": "erase it"}),
        calling("delete_path", {"path": "two.txt", "permanent": True, "intention": "erase that too"}),
        text("done"),
    )
    for name in ("one.txt", "two.txt"):
        _ = (story.workspace / name).write_text("x", encoding="utf-8")
    await story.require("fs")

    await story.type("erase both notes")
    await story.answer("Allow under . for this run" if grant else "Deny under . for this run")
    await story.finished(patience=30)

    assert len(story.questions()) == 1, "the second delete reads the decision instead of asking again"
    assert [one.exists() for one in (story.workspace / "one.txt", story.workspace / "two.txt")] == [
        not grant,
        not grant,
    ]


@pytest.mark.parametrize("grant", [True, False])
async def test_a_move_over_a_file_is_asked_about_as_a_replacement(story_with: Scripted, grant: bool) -> None:
    story = await story_with(
        calling("move_path", {"src": "one.txt", "dst": "two.txt", "overwrite": True, "intention": "replace it"}),
        calling("move_path", {"src": "three.txt", "dst": "four.txt", "overwrite": True, "intention": "and this one"}),
        text("done"),
    )
    for name in ("one.txt", "two.txt", "three.txt", "four.txt"):
        _ = (story.workspace / name).write_text("x", encoding="utf-8")
    await story.require("fs")

    await story.type("replace two files")
    await story.answer("Allow under . for this run" if grant else "Deny under . for this run")
    await story.finished(patience=30)

    assert len(story.questions()) == 1, "the second move reads the decision made about the directory"
    assert story.questions()[0].prompt.startswith("Replace two.txt?"), "and the question names the file replaced"
    assert (story.workspace / "three.txt").exists() is (not grant), "a refusal leaves the source where it was"


async def test_reading_is_never_asked_about(story_with: Scripted) -> None:
    story = await story_with(calling("listdir", {"path": "."}), text("that is all"))
    await story.require("fs")

    await story.type("what is here?")
    await story.until("listdir ok")

    assert story.questions() == (), "a read changes nothing, so there is nothing to agree to"


async def test_a_conversation_opened_beside_it_is_not_asked_again(story_with: Scripted) -> None:
    """The answer is the tree's: a second conversation in it is not asked what this one already said."""
    story = await _written_once(story_with)

    await _opened(story, "beside", Inherit.NONE)
    await _says(story, "beside", "change it again")
    await story.finished(1)  # the beside conversation numbers its own turns from 1

    assert [question.prompt for question in story.questions()] == [
        "Allow edit_replace on notes.txt?",
    ], "the same call on the same path in the same tree, and the tree has already said yes"
    # The second call ran on a thread: the row that says it is on the screen is the wait for the disk.
    await story.until("replaced 1 occurrence in notes.txt ('two' → 'three')")
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "three"


async def test_a_seeded_conversation_is_not_asked_either(story_with: Scripted) -> None:
    """Text travels by default and answers travel with the tree, so the copy is not asked either."""
    story = await _written_once(story_with)

    await _opened(story, "copy", Inherit.NONE)
    await _says(story, "copy", "change it again")
    await story.finished(1)  # the copy numbers its own turns from 1

    assert [question.prompt for question in story.questions()] == ["Allow edit_replace on notes.txt?"]


async def test_carrying_the_answers_into_the_copy_is_said_on_the_command(story_with: Scripted) -> None:
    """``inherit=approvals`` is the one thing a client may ask to carry besides the text."""
    story = await _written_once(story_with)

    await _opened(story, "copy", Inherit.APPROVALS)
    await _says(story, "copy", "change it again")
    await story.finished(1)  # the copy numbers its own turns from 1

    assert [question.prompt for question in story.questions()] == ["Allow edit_replace on notes.txt?"], (
        "the answer the source was given covers the copy, so nobody is asked twice about it"
    )
    await story.until("replaced 1 occurrence in notes.txt ('two' → 'three')")
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "three"


async def test_a_long_sed_invocation_keeps_every_argument_in_the_block(story_with: Scripted) -> None:
    import shlex

    argv = ["sed", *(word for n in range(120) for word in ("-e", f"s/word {n}/new {n}/g")), "a file"]
    story = await story_with(
        calling("execute", {"steps": [{"argv": argv}], "intention": "replace words"}), text("done")
    )
    await story.require("process")
    await story.type("review replacements")
    await story.answer("n")
    await story.finished()
    (asked,) = story.questions()
    assert isinstance(asked, Confirmation)
    assert "word 119" not in asked.prompt
    assert shlex.split(asked.executable_code) == argv
    assert asked.language == "sh"


@pytest.mark.skipif(not SUPPORTED, reason="a pty is a POSIX device; Windows would need a broker for it")
async def test_a_long_sed_command_reaches_the_terminal_and_runs_after_a_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    """The whole approvals lane on a real terminal: model call, question, View, and the answer reaches the kernel.

    The command line is longer than the screen, so the question is the sentence and the menu it stands with;
    the block is not printed until View hands the terminal to a pager. The completed turn proves the yes went
    back through the kernel and the sed substitutions produced their output.
    """
    argv = ["sed", *(word for n in range(120) for word in ("-e", f"s/word {n}/new {n}/g")), "a file"]
    model = ScriptedModel(
        [
            calling("execute", {"steps": [{"argv": argv}], "intention": "replace words"}),
            text("done"),
        ]
    )
    root = tmp_path / f"workspace-{transport}"
    root.mkdir(parents=True, exist_ok=True)
    _ = (root / "a file").write_text("word 119\n", encoding="utf-8")
    pager = Path(__file__).parents[1] / "cli" / "pager_child.py"
    monkeypatch.setenv("PAGER", shlex.join([sys.executable, str(pager)]))
    kernel = await install(
        root,
        transport=transport,
        model=model,
        program=Configured(journal=tmp_path / f"journal-{transport}.db"),
    )
    try:
        with Screenbox(width=80, height=24) as box:
            box.watch()
            terminal = Terminal(box.stream, box.stream, markdown=True, keys=box.keys(), output=box.output())
            catalog = build(kernel.client.manifest)
            editor = PromptEditor(session="main", screen=terminal, catalog=catalog)
            app = App(kernel.client, session="main", catalog=catalog, editor=editor, screen=terminal)
            running = asyncio.create_task(app.run())
            try:
                await terminal.started()
                await box.settle()
                box.type("replace words\r")
                await _screen_has(box, "Run the command below")
                stood = _stood(box)
                assert not any("word 119" in row for row in stood), "the long command is not printed in the sentence"
                assert stood[-3:] == ["  Yes", "  View", f"{POINTER} No"], f"the question offers both ways: {stood}"

                box.type("\x1b[A\r")
                await _screen_has(box, "word 119")
                await _screen_has(box, f"{POINTER} View")

                box.type("\x1b[A\r")
                await _screen_has(box, "done")
                assert len(model.asked) == 2, "the model was asked again only after the command ran"
                assert "new 119" in told(model.asked[-1]), told(model.asked[-1])
            finally:
                _ = running.cancel()
                _ = await asyncio.gather(running, return_exceptions=True)
    finally:
        await kernel.close()


async def _screen_has(box: Screenbox, wanted: str) -> None:
    """Wait until a row of this terminal shows ``wanted``, with the bounded patience a story uses."""
    deadline = time.monotonic() + 10.0
    while not any(wanted in row for row in box.standing()):
        if time.monotonic() > deadline:
            raise AssertionError(f"{wanted!r} never stood on the screen; it showed {box.standing()!r}")
        await asyncio.sleep(0.05)


def _stood(box: Screenbox) -> list[str]:
    return [row for row in box.standing() if row.strip()]


async def test_a_program_on_the_command_line_is_a_block_below_the_sentence(story_with: Scripted) -> None:
    """A ``-c`` program is a block, and a block is read under the question.

    Forty lines read out in the sentence would be a question nobody finishes, and every client that shows
    the code puts the same text whole below the sentence it belongs to. So the sentence names the command
    with a placeholder where the program sits, and the program travels as the code the question is about —
    which is also what a refusal names, since a refusal is a sentence too.
    """
    script = "\n".join(f"echo line {number}" for number in range(1, 41))
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["python3", "-c", script]}], "intention": "count the lines"}),
        text("it did not run"),
    )
    await story.require("process")

    await story.type("run the script")
    await story.answer("n")
    await story.finished()

    (asked,) = story.questions()
    assert isinstance(asked, Confirmation), f"a program is put to a person as a confirmation: {asked!r}"
    assert asked.language == "python"
    assert asked.executable_code == script, "the program is the block the question is about, whole"
    assert "<script>" in asked.prompt, f"and the sentence says where it sits: {asked.prompt}"
    assert "echo line" not in asked.prompt, "while no line of the program is read out in it"
    refused = [row for row in story.screen() if "did not allow running" in row]
    assert refused and all("echo line" not in row for row in refused), (
        f"and the refusal names the command the same way: {refused!r}"
    )
    assert any("<script>" in row for row in refused), "with the placeholder still standing in for it"


async def _written_once(story_with: Scripted) -> Story:
    """A conversation that was allowed one change, with a second turn's script left to run."""
    story = await story_with(
        calling("edit_replace", {"path": "notes.txt", "old_string": "one", "new_string": "two"}),
        text("changed"),
        calling("edit_replace", {"path": "notes.txt", "old_string": "two", "new_string": "three"}),
        text("changed again"),
    )
    _ = (story.workspace / "notes.txt").write_text("one", encoding="utf-8")

    await story.type("change the note")
    await story.answer("y")
    await story.finished(1)
    return story


async def _opened(story: Story, name: str, inherit: Inherit) -> None:
    """Open a conversation beside this one, carrying its text and — if asked — the answers it was given."""
    head = await story.host.trail.head(story.session)
    assert head is not None, "the conversation this story is in has written nothing to copy"
    opened = Open(session=name, seed_from=(story.session, head.id), inherit=inherit)
    assert story.client.submit(opened), "the connection was already gone, so the open went nowhere"
    await story.opened()


async def _says(story: Story, session: str, said: str) -> None:
    """Say one line in a conversation this frontend is not the view of: a turn is per session.

    The wait is two-fold: the turn has to have started (its start row is written by the journal on a
    thread), and the model has to have been asked — a question the turn's call puts comes after that.
    What the story answers next is that question, so this is what makes ``answer`` a no-race call.
    """
    assert story.client.submit(Submit(session=session, text=said)), "the connection was already gone"
    await story.until(f"[{session}] Turn 1 started")
    await story.asked(2)
