"""A version: what a call left, kept where a person can look, and shown to nobody else.

A change is the one thing in this kernel with a single reader. The model has its result — the tool's own
words — and is told nothing more; the person watching is sent the difference itself, whether or not a
model is even in the conversation. These stories are about that asymmetry, and about the silence a call
that changed nothing has to keep: nothing is said about a read.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

import pytest

from plyngent.kernel.model import Result
from plyngent_creative.model import ScriptedModel, calling, text
from tests import repositories
from tests.stories.driver import Story

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    type Scripted = Callable[..., Awaitable[Story]]

pytestmark = pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")


async def test_a_change_is_shown_to_the_person_watching(story_with: Scripted) -> None:
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "one\ntwo\n"}),
        text("written"),
    )

    await story.type("write the note")
    await story.answer("y")
    await story.finished()

    screen = story.screen()
    assert "write_file changed 1 path" in "\n".join(screen), "the person sees which call and how much"
    assert any(line == "+one" for line in screen), "and the difference itself, in git's own spelling"
    assert any(line.startswith("@@ ") for line in screen), "with the hunk header it is written in"


async def test_the_model_is_told_nothing_about_the_difference(story_with: Scripted) -> None:
    """Its result is the account of the call; a second account would be a second thing to keep in step."""
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "one\n"}),
        text("written"),
    )

    await story.type("write the note")
    await story.answer("y")
    await story.finished()

    (_, second) = story.requests()
    came_back = second.messages[-1]
    assert isinstance(came_back, Result)
    assert "notes.txt" in came_back.text, "the tool's own line, which is what the model reads"
    assert "@@" not in came_back.text and "+++" not in came_back.text, "and no difference anywhere in it"


async def test_a_read_is_not_a_version(story_with: Scripted) -> None:
    """A store asked about every call would be a log of nothing happening."""
    story = await story_with(calling("read", {"path": "notes.txt"}), text("read it"))
    _ = (story.workspace / "notes.txt").write_text("one\n", encoding="utf-8")

    await story.type("read the note")
    await story.until("Turn 1 finished")
    assert "changed" not in "\n".join(story.screen()), "a call that changed nothing is not spoken of"


@pytest.mark.skipif(repositories.MISSING, reason="history requires Git")
async def test_edit_review_requires_a_saved_original_on_this_branch(transport: str, tmp_path: Path) -> None:
    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel(
            [
                calling("write_file", {"path": "note", "content": "first"}),
                calling("edit_replace", {"path": "note", "old_string": "first", "new_string": "second"}),
                text("done"),
            ]
        ),
        journal=tmp_path / "journal.db",
        debug=True,
    )
    try:
        await story.type("create and edit")
        await story.answer("y")
        await story.answer("y")
        await story.finished()
    finally:
        await story.close()
    with sqlite3.connect(tmp_path / "debug.db") as db:
        assert db.execute("SELECT origin, linked, candidate FROM edit_review").fetchall() == [("created", 1, 1)]


async def test_a_branch_accounts_for_its_edits_until_the_bytes_diverge(story_with: Scripted) -> None:
    story = await story_with(
        calling("write_file", {"path": "note", "content": "first"}),
        calling("edit_replace", {"path": "note", "old_string": "first", "new_string": "second"}),
        calling("tool_require", {"group": "vcs"}),
        calling("history", {"action": "status", "path": "note"}),
        text("checked"),
    )
    await story.type("create, change and check")
    await story.answer("y")
    await story.answer("y")
    await story.finished()
    result = story.requests()[-1].messages[-1]
    assert isinstance(result, Result)
    assert "2 linked changes; created on this branch" in result.text
    _ = (story.workspace / "note").write_bytes(b"edited outside")
    await story.type("/versions status --path note")
    await story.wrote("0 linked changes; gap between", "and disk")


async def test_recovery_status_distinguishes_staged_bytes_and_preserves_the_index(story_with: Scripted) -> None:
    story = await story_with(
        calling("tool_require", {"group": "vcs"}),
        calling("read", {"path": "note", "with_lineno": True, "limit": 1}),
        calling("history", {"action": "status", "path": "note"}),
        text("checked"),
    )
    root = repositories.make(story.workspace, name="note", text="before")
    _ = (root / "note").write_bytes(b"after\nsecond")
    repositories.run(root, "add", "note")
    index = (root / ".git/index").read_bytes()
    await story.type("inspect the staged note")
    await story.finished()
    result = story.requests()[-1].messages[-1]
    assert isinstance(result, Result)
    assert "Git HEAD: different" in result.text
    assert "Git index: exact" in result.text
    assert "Numbered lines this turn: 1 / 2" in result.text
    _ = (root / "note").write_bytes(b"newer")
    await story.type("/versions status --path note")
    await story.wrote("Git index: different")
    assert (root / ".git/index").read_bytes() == index


async def test_the_model_and_terminal_read_the_same_saved_note(story_with: Scripted) -> None:
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "saved bytes"}),
        calling("tool_require", {"group": "vcs"}),
        calling("history", {"action": "read", "path": "notes.txt"}),
        text("finished"),
    )
    await story.type("save then inspect")
    await story.answer("y")
    await story.finished()
    result = story.requests()[-1].messages[-1]
    assert isinstance(result, Result) and "saved bytes" in result.text
    await story.type("/versions preview")
    await story.wrote("preview:")
    await story.type("/versions read --path notes.txt")
    await story.wrote("saved bytes")
    assert (story.workspace / "notes.txt").read_bytes() == b"saved bytes"


async def test_a_rollback_puts_back_what_the_last_call_left(story_with: Scripted) -> None:
    """One version back is the content the version before it held — and it is itself a version."""
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "one\n"}),
        calling("write_file", {"path": "notes.txt", "content": "two\n", "overwrite": True}),
        text("written"),
        text("written again"),
    )

    await story.type("write the note, then write it again")
    await story.answer("y")
    await story.answer("Allow once")
    await story.finished(1)
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "two\n"

    await story.type("/rollback")

    await story.until("Rolled back to")
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "one\n", "the version before it"


async def test_a_rollback_leaves_a_file_somebody_wrote_over_alone(story_with: Scripted) -> None:
    """The bytes on disk are not what that version left, so it is refused."""
    story = await story_with(calling("write_file", {"path": "notes.txt", "content": "one\n"}), text("written"))

    await story.type("write the note")
    await story.answer("y")
    await story.finished(1)
    _ = (story.workspace / "notes.txt").write_text("typed by a person\n", encoding="utf-8")

    await story.type("/rollback")

    await story.until("Rollback refused")
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "typed by a person\n"


async def test_a_program_in_a_tree_past_the_bound_keeps_only_the_path_it_wrote(story_with: Scripted) -> None:
    """The sweep gives up on the bound, and the call's own path is still kept as a version of one."""
    code = 'print(write_file(path="new.txt", content="hi"))\n'
    story = await story_with(
        calling("tool_require", {"group": "code"}),
        calling("run_toolscript", {"code": code, "tools": ["write_file"], "intention": "make a note"}),
        text("done"),
    )
    for index in range(5_001):
        _ = (story.workspace / f"n{index}.txt").write_text("x", encoding="utf-8")

    await story.type("write one note")
    await story.answer("y")
    await story.finished()

    assert (story.workspace / "new.txt").read_text(encoding="utf-8") == "hi"
    screen = "\n".join(story.screen())
    assert "write_file changed 1 path" in screen, "the path it wrote is the one the version holds"
    assert "+hi" in screen
