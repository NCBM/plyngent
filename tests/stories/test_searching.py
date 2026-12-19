"""User stories for searching."""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent.kernel.documents import MAX_TEXT_CHARS
from plyngent_creative.model import calling, text
from tests.stories.document_steps import last_result, make_file

if TYPE_CHECKING:
    from tests.stories.document_steps import Scripted


async def test_a_search_finds_the_lines_that_match(story_with: Scripted) -> None:
    story = await story_with(calling("search", {"path": "notes.txt", "pattern": "two"}), text("found it"))
    _ = make_file(story, "notes.txt", "one\ntwo\nthree\n")

    await story.require("document")

    await story.type("which line says two?")

    assert await last_result(story) == "1 match in notes.txt\n2: two", (
        "the line number the model is shown is the number edit_lineno counts by"
    )


async def test_a_search_of_a_directory_finds_the_line_in_whichever_file_holds_it(story_with: Scripted) -> None:
    """A tree search says which file each hit is in, because a tree has more than one of them."""
    story = await story_with(calling("search", {"path": ".", "pattern": "two"}), text("found"))
    _ = make_file(story, "notes.txt", "one\ntwo\n")
    (story.workspace / "sub").mkdir()
    _ = make_file(story, "sub/more.txt", "two again\n")

    await story.require("document")

    await story.type("where does anything say two")

    assert (await last_result(story)).splitlines() == [
        "2 matches in 2 files under .",
        "notes.txt:2 two",
        "sub/more.txt:1 two again",
    ], "each hit is named by its file, and the walk reads the tree the way a listing shows it"


async def test_a_search_of_a_directory_says_what_it_did_not_look_at(story_with: Scripted) -> None:
    """A tree search is where "no match" can mean "did not look", so what was skipped is counted."""
    story = await story_with(calling("search", {"path": ".", "pattern": "zzz"}), text("fair"))
    _ = make_file(story, "notes.txt", "one\ntwo\n")
    _ = (story.workspace / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    (story.workspace / ".cache").mkdir()
    _ = make_file(story, ".cache/kept.txt", "zzz\n")

    await story.require("document")

    await story.type("nothing anywhere?")

    assert (await last_result(story)).splitlines() == [
        "no line under . matches 'zzz'",
        "not searched: 1 picture, 1 path the rules keep back",
    ], "a picture has no lines, and a hidden directory is not walked"


async def test_a_search_with_no_hits_says_so_about_what_it_looked_in(story_with: Scripted) -> None:
    story = await story_with(calling("search", {"path": "notes.txt", "pattern": "zzz"}), text("fair"))
    _ = make_file(story, "notes.txt", "one\ntwo\n")

    await story.require("document")

    await story.type("look for something that is not there")

    assert await last_result(story) == "no line of notes.txt matches 'zzz'", "no hits is an answer, not a failure"


async def test_a_search_stops_at_its_budget_and_says_what_it_left(story_with: Scripted) -> None:
    story = await story_with(calling("search", {"path": "notes.txt", "pattern": "x", "max_matches": 2}), text("enough"))
    _ = make_file(story, "notes.txt", "x\nx\nx\n")

    await story.require("document")

    await story.type("the first two")

    assert (await last_result(story)).splitlines() == [
        "2 of 3 matches in notes.txt",
        "1: x",
        "2: x",
        "...[truncated at 2 matches]",
    ], "a list that was cut says how much of how much it is"


async def test_a_search_over_a_file_too_big_to_hold_is_refused_with_its_size(story_with: Scripted) -> None:
    """A search holds one file's text in memory, so what this build will not keep it will not scan."""
    story = await story_with(calling("search", {"path": "big.log", "pattern": "needle"}), text("shame"))
    _ = make_file(story, "big.log", "x" * (MAX_TEXT_CHARS + 1_000))

    await story.require("document")

    await story.type("find the needle")

    told_ = await last_result(story)
    assert told_.startswith(f"big.log is {MAX_TEXT_CHARS + 1_000} characters, more than this build holds"), told_
    assert "read it in windows" in told_, "and the answer says what to do instead"


async def test_a_search_shows_the_lines_around_a_hit(story_with: Scripted) -> None:
    story = await story_with(
        calling("search", {"path": "notes.txt", "pattern": "two", "context_lines": 1}), text("thanks")
    )
    _ = make_file(story, "notes.txt", "one\ntwo\nthree\nfour\n")

    await story.require("document")

    await story.type("and a line either side")

    assert (await last_result(story)).splitlines() == [
        "1 match in notes.txt",
        "1- one",
        "2: two",
        "3- three",
    ], "a hit is marked with a colon and the company it keeps with a dash"


async def test_a_pattern_that_is_not_a_regex_is_the_arguments(story_with: Scripted) -> None:
    story = await story_with(calling("search", {"path": "notes.txt", "pattern": "("}), text("my mistake"))
    _ = make_file(story, "notes.txt", "one\n")

    await story.require("document")

    await story.type("search with a broken pattern")

    told = await last_result(story)
    assert told.startswith("invalid regex: "), told
    assert "missing" in told or "unbalanced" in told.lower(), "the regex engine's own words, not a rewrite"
