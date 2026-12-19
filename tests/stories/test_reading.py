"""User stories for reading."""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent_creative.model import calling, text
from tests.stories.document_steps import last_result, make_file, result_of

if TYPE_CHECKING:
    from tests.stories.document_steps import Scripted


async def test_a_read_gives_the_whole_file_by_default(story_with: Scripted) -> None:
    story = await story_with(calling("read", {"path": "notes.txt"}), text("that is all"))
    _ = make_file(story, "notes.txt", "one\ntwo\n")

    await story.type("what does the note say?")

    assert await last_result(story) == "read notes.txt (lines 1-2 of 2)\none\ntwo\n", "the line, then what is in it"
    assert story.questions() == (), "reading changes nothing, so nothing is asked"


async def test_a_read_takes_the_window_it_was_asked_for(story_with: Scripted) -> None:
    story = await story_with(calling("read", {"path": "notes.txt", "offset": 1, "limit": 2}), text("that is all"))
    _ = make_file(story, "notes.txt", "one\ntwo\nthree\nfour\n")

    await story.type("the middle of it")

    assert await last_result(story) == "read notes.txt (lines 2-3 of 4)\ntwo\nthree\n", (
        "offset counts from zero, and the summary says which lines that came to"
    )


async def test_a_numbered_read_numbers_the_lines_it_shows(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "offset": 1, "limit": 2, "with_lineno": True}), text("that is all")
    )
    _ = make_file(story, "notes.txt", "one\ntwo\nthree\nfour\n")

    await story.type("with the numbers, please")

    assert (await last_result(story)).splitlines() == [
        "read notes.txt (lines 2-3 of 4)",
        "     2|two",
        "     3|three",
    ], "a fixed-width column, numbered from one, in the shape edit_lineno counts by"


async def test_a_read_of_an_empty_file_says_it_is_empty(story_with: Scripted) -> None:
    story = await story_with(calling("read", {"path": "empty.txt"}), text("fair"))
    _ = make_file(story, "empty.txt", "")

    await story.type("read the empty one")

    assert await last_result(story) == "read empty.txt (nothing in it)", "nothing is not the same as nothing found"


async def test_a_read_past_the_end_says_how_many_lines_there_are(story_with: Scripted) -> None:
    story = await story_with(calling("read", {"path": "notes.txt", "offset": 9}), text("fair"))
    _ = make_file(story, "notes.txt", "one\ntwo\n")

    await story.type("read from way down")

    assert await last_result(story) == "read notes.txt: no lines at offset 9 (it has 2, offset is 0-based)", (
        "an empty answer still says what the call was up against"
    )


async def test_a_read_of_what_is_not_there_names_what_was_asked_for(story_with: Scripted) -> None:
    story = await story_with(calling("read", {"path": "nope.txt"}), text("fair"))

    await story.type("read the missing one")

    assert await last_result(story) == "file not found: nope.txt", "the world's answer, with the name as it was given"


async def test_a_read_of_a_directory_is_told_which_tool_lists_one(story_with: Scripted) -> None:
    story = await story_with(calling("read", {"path": "sub"}), text("oh"))
    _ = (story.workspace / "sub").mkdir()

    await story.type("read the directory")

    assert (await last_result(story)).splitlines() == [
        "not a file: sub",
        "hint: tool_require(group=fs) — see what is in it",
    ], "the step that would work is in a group this session was never shown, so the hint says how to get it"


async def test_a_read_of_bytes_that_are_not_utf8_says_what_it_cost(story_with: Scripted) -> None:
    story = await story_with(calling("read", {"path": "latin.txt"}), text("oh"))
    _ = (story.workspace / "latin.txt").write_bytes(b"caf\xe9\n")

    await story.type("read the odd one")

    told = await last_result(story)
    assert told.startswith("read latin.txt (lines 1-1 of 1) — not utf-8"), told
    assert "\ufffd" in told, "what could not be read is a replacement character, and the summary says so"


async def test_a_read_has_to_name_exactly_one_thing_to_read(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "document_id": "d1"}),
        calling("read", {"offset": 2}),
        text("done"),
    )
    _ = make_file(story)

    await story.type("read it two ways at once")
    await story.finished()

    (_, both, neither) = story.requests()
    assert result_of(both).startswith("give either 'path' or 'document_id', not both"), "two locators is a guess"
    assert result_of(neither).startswith("give 'path' (a path in the workspace) or 'document_id'"), (
        "and no locator is not a request"
    )
