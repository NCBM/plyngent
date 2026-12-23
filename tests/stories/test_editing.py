"""User stories for editing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent.kernel.model import Result
from plyngent_creative.model import calling, text
from tests.stories.document_steps import last_result, make_file, result_of

if TYPE_CHECKING:
    from plyngent.kernel.model import Request
    from tests.stories.document_steps import Scripted


def _results(request: Request) -> tuple[str, ...]:
    """Every result the model had been given by the end of one round, oldest first."""
    return tuple(message.text for message in request.messages if isinstance(message, Result))


async def test_an_edit_changes_the_first_one_and_says_what_is_left(story_with: Scripted) -> None:
    story = await story_with(
        calling("edit_replace", {"path": "notes.txt", "old_string": "a", "new_string": "x"}), text("done")
    )
    note = make_file(story, "notes.txt", "a\nb\na\n")

    await story.type("change the first a")
    await story.answer("y")
    await story.finished()

    assert note.read_text(encoding="utf-8") == "x\nb\na\n", "one occurrence, left to right"
    assert (await last_result(story)).splitlines() == [
        "replaced 1 occurrence in notes.txt ('a' → 'x') (1 of 2 matches)",
        "hint: edit_replace(max_replaces=2) — 1 more of them are still there",
    ], "what was replaced, out of how many, and the call that would do the rest"


async def test_an_edit_takes_a_budget_and_one_that_covers_everything_says_nothing_more(story_with: Scripted) -> None:
    story = await story_with(
        calling("edit_replace", {"path": "notes.txt", "old_string": "a", "new_string": "x", "max_replaces": 2}),
        text("done"),
    )
    note = make_file(story, "notes.txt", "a\nb\na\n")

    await story.type("change both")
    await story.answer("y")
    await story.finished()

    assert note.read_text(encoding="utf-8") == "x\nb\nx\n"
    assert await last_result(story) == "replaced 2 occurrences in notes.txt ('a' → 'x')", (
        "nothing is left, so nothing is offered"
    )


async def test_an_edit_of_what_is_not_in_the_file_points_at_reading_it(story_with: Scripted) -> None:
    story = await story_with(
        calling("edit_replace", {"path": "notes.txt", "old_string": "zzz", "new_string": "x"}), text("oh")
    )
    note = make_file(story, "notes.txt", "a\n")

    await story.type("change something that is not there")
    await story.finished()

    assert note.read_text(encoding="utf-8") == "a\n", "a call that found nothing changed nothing"
    assert (await last_result(story)).splitlines() == [
        "old_string not found in notes.txt",
        "hint: read(path=notes.txt) — see what is there now",
    ], "the step that would show what to replace is offered as a call"


async def test_a_numbered_edit_changes_the_lines_a_numbered_read_showed(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "TWO\n",
                "before": "one",
                "after": "three",
            },
        ),
        text("done"),
    )
    note = make_file(story, "notes.txt", "one\ntwo\nthree\n")

    await story.type("change the middle line")
    await story.answer("y")
    await story.finished()

    assert note.read_text(encoding="utf-8") == "one\nTWO\nthree\n", (
        "the numbers a read wrote are the numbers an edit takes"
    )
    assert result_of(story.requests()[-1]) == "replaced line 2 (1 line; first: 'two') with 1 line in notes.txt"


async def test_a_numbered_edit_appends_after_the_last_line(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 4,
                "end_line": 4,
                "new_content": "four\n",
                "before": "three",
                "after": None,
            },
        ),
        text("done"),
    )
    note = make_file(story, "notes.txt", "one\ntwo\nthree\n")

    await story.type("add a line at the end")
    await story.answer("y")
    await story.finished()

    assert note.read_text(encoding="utf-8") == "one\ntwo\nthree\nfour\n"
    assert result_of(story.requests()[-1]) == "appended 1 line after line 3 in notes.txt"


async def test_an_append_into_an_empty_file_needs_no_read(story_with: Scripted) -> None:
    story = await story_with(
        calling(
            "edit_lineno",
            {
                "path": "new.txt",
                "start_line": 1,
                "end_line": 1,
                "new_content": "hello\n",
                "before": None,
                "after": None,
            },
        ),
        text("done"),
    )
    note = make_file(story, "new.txt", "")

    await story.type("start it off")
    await story.answer("y")
    await story.finished()

    assert note.read_text(encoding="utf-8") == "hello\n", "there were no lines to clobber, so there was nothing to read"
    assert result_of(story.requests()[-1]) == "appended 1 line to new.txt"


async def test_a_numbered_edit_will_not_touch_lines_that_were_not_read(story_with: Scripted) -> None:
    story = await story_with(
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "TWO\n",
                "before": "one",
                "after": "three",
            },
        ),
        text("fair"),
    )
    note = make_file(story, "notes.txt", "one\ntwo\nthree\n")

    await story.type("change a line nobody read")
    await story.answer("y")

    assert note.read_text(encoding="utf-8") == "one\ntwo\nthree\n", "nothing was changed"
    assert (await last_result(story)).splitlines() == [
        "notes.txt: line 2 not read with numbers",
        "hint: read(path=notes.txt, offset=0, limit=3, with_lineno=true) — read it before changing it",
    ], "the numbered read covering the range, with a margin around it"


async def test_a_partial_reread_cannot_certify_lines_from_an_older_version(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling("write_file", {"path": "notes.txt", "content": "one\nnew\nthree\n", "overwrite": True}),
        calling("read", {"path": "notes.txt", "with_lineno": True, "limit": 1}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "TWO\n",
                "before": "one",
                "after": "three",
            },
        ),
        text("done"),
    )
    note = make_file(story, "notes.txt", "one\ntwo\nthree\n")
    await story.type("read the first line again")
    await story.answer("Allow once")
    await story.answer("y")
    await story.finished()
    assert "not read with numbers" in await last_result(story)
    assert note.read_text() == "one\nnew\nthree\n"


async def test_a_numbered_edit_of_a_file_that_changed_since_it_was_read_is_refused(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling("write_file", {"path": "notes.txt", "content": "one\ntwo\nthree\n", "overwrite": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "TWO\n",
                "before": "one",
                "after": "three",
            },
        ),
        text("done"),
    )
    note = make_file(story, "notes.txt", "one\ntwo\nthree\n")

    await story.type("read it, rewrite it, then edit by the old numbers")
    await story.answer("Allow once")
    await story.answer("y")
    await story.finished()

    assert (await last_result(story)).splitlines() == [
        "notes.txt changed since it was read: its line numbers may be stale",
        "hint: read(path=notes.txt, offset=0, limit=3, with_lineno=true) — read it before changing it",
    ]
    assert note.read_text(encoding="utf-8") == "one\ntwo\nthree\n", "a stale range is not guessed at"


async def test_a_numbered_edit_keeps_the_line_endings_the_file_had(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "X\n",
                "before": "one",
                "after": "three",
            },
        ),
        text("done"),
    )
    note = make_file(story, "notes.txt", "one\r\ntwo\r\nthree\r\n")

    await story.type("change the middle line of a file with carriage returns")
    await story.answer("y")
    await story.finished()

    assert note.read_bytes() == b"one\r\nX\r\nthree\r\n", "the model wrote newlines; the file's own ending wins"


async def test_an_empty_new_content_takes_the_range_away(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "",
                "before": "one",
                "after": "three",
            },
        ),
        text("done"),
    )
    note = make_file(story, "notes.txt", "one\ntwo\nthree\n")

    await story.type("drop the middle line")
    await story.answer("y")
    await story.finished()

    assert note.read_text(encoding="utf-8") == "one\nthree\n"
    assert result_of(story.requests()[-1]) == "replaced line 2 (1 line; first: 'two') with 0 lines in notes.txt"


async def test_a_range_past_the_end_is_the_arguments(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 9,
                "end_line": 9,
                "new_content": "x\n",
                "before": None,
                "after": None,
            },
        ),
        text("fair"),
    )
    _ = make_file(story, "notes.txt", "one\ntwo\nthree\n")

    await story.type("edit a line that does not exist")
    await story.finished()

    assert result_of(story.requests()[-1]) == "start_line 9 is past the end of the file (3 lines)", (
        "the file says how long it is, so the next number is the model's to choose"
    )


async def test_a_numbered_edit_takes_the_whole_edge_line_or_its_last_fifty(story_with: Scripted) -> None:
    long = "x" * 80
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "MID\n",
                "before": long,
                "after": "end",
            },
        ),
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "MID\n",
                "before": long[-50:],
                "after": "end",
            },
        ),
        text("done"),
    )
    note = make_file(story, "notes.txt", f"{long}\nmid\nend\n")

    await story.type("change the middle line, naming the line above it both ways")
    await story.answer("y")
    await story.finished()

    assert note.read_text(encoding="utf-8") == f"{long}\nMID\nend\n", (
        "a line is a whole line and also its own last fifty characters, so neither form is refused"
    )


async def test_a_numbered_edit_refuses_an_edge_line_that_is_not_the_one_there(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "TWO\n",
                "before": "onf",
                "after": "three",
            },
        ),
        text("fair"),
    )
    note = make_file(story, "notes.txt", "one\ntwo\nthree\n")

    await story.type("edit by the line I remember above the range")
    await story.finished()

    said = (await last_result(story)).splitlines()
    assert said == [
        "notes.txt: line 1 does not end with what before gave",
        "hint: read(path=notes.txt, offset=0, limit=3, with_lineno=true) — read it before changing it",
    ], "the refusal says which edge and which way it disagrees, and offers the read that would show it"
    assert "one" not in said[0], "a sentence that quoted the line would let a caller read the file without reading it"
    assert note.read_text(encoding="utf-8") == "one\ntwo\nthree\n", "nothing was written"


async def test_an_anchor_shorter_than_its_line_is_the_arguments(story_with: Scripted) -> None:
    long = "x" * 80
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "MID\n",
                "before": "one",
                "after": long[:30],
            },
        ),
        text("fair"),
    )
    note = make_file(story, "notes.txt", f"one\nmid\n{long}\n")

    await story.type("name only a corner of the line below")
    await story.finished()

    assert result_of(story.requests()[-1]) == (
        "notes.txt: after is 30 characters, and an anchor is the whole line or its first 50"
    ), "the rule is stated with the length the call gave, so the next call can meet it"
    assert note.read_text(encoding="utf-8") == f"one\nmid\n{long}\n", "an argument the tool cannot use changes nothing"


async def test_an_anchor_that_disagrees_says_which_way(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "TWO\n",
                "before": "ono",
                "after": "three",
            },
        ),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "TWO\n",
                "before": None,
                "after": "three",
            },
        ),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "TWO\n",
                "before": "one",
                "after": "there",
            },
        ),
        text("done"),
    )
    note = make_file(story, "notes.txt", "one\ntwo\nthree\n")

    await story.type("say the wrong thing about each edge in turn")
    await story.finished()

    said = tuple(result.splitlines()[0] for result in _results(story.requests()[-1])[1:])
    assert said == (
        "notes.txt: line 1 does not end with what before gave",
        "notes.txt: there is a line above the range, so before has to repeat it",
        "notes.txt: line 3 does not start with what after gave",
    ), "each refusal names its edge and the one thing that disagreed, so the next call can pass"
    assert all("hint: read(" in result for result in _results(story.requests()[-1])[1:]), (
        "every one of them offers the read that shows the line it is about"
    )
    assert note.read_text(encoding="utf-8") == "one\ntwo\nthree\n", "no call was good enough to write"


async def test_a_range_that_is_the_whole_file_names_the_tool_that_replaces_one(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 1,
                "end_line": 1,
                "new_content": "two\n",
                "before": None,
                "after": None,
            },
        ),
        text("fair"),
    )
    _ = make_file(story, "notes.txt", "one\n")

    await story.type("replace the only line in the file")
    await story.finished()

    assert result_of(story.requests()[-1]) == (
        "notes.txt: this range is the whole file, which has no edge to anchor on; write_file replaces a file"
    ), "a range with no edge is not an edit, and the tool that does it is named"


async def test_an_edge_line_inside_the_file_cannot_be_claimed_absent(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 3,
                "end_line": 3,
                "new_content": "TWO\n",
                "before": "x",
                "after": None,
            },
        ),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 3,
                "end_line": 3,
                "new_content": "TWO\n",
                "before": None,
                "after": None,
            },
        ),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 3,
                "end_line": 3,
                "new_content": "TWO\n",
                "before": "",
                "after": None,
            },
        ),
        text("done"),
    )
    note = make_file(story, "notes.txt", "one\n\ntwo\n")

    await story.type("anchor on an empty line the three ways there are")
    await story.answer("y")
    await story.finished()

    assert note.read_text(encoding="utf-8") == "one\n\nTWO\n", (
        "an empty line is an empty string, so claiming it holds text and claiming it is absent are both refused"
    )


async def test_a_line_before_the_first_cannot_be_named(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 1,
                "end_line": 1,
                "new_content": "ONE\n",
                "before": "",
                "after": "two",
            },
        ),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 1,
                "end_line": 1,
                "new_content": "ONE\n",
                "before": "zero",
                "after": "two",
            },
        ),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 1,
                "end_line": 1,
                "new_content": "ONE\n",
                "before": None,
                "after": "two",
            },
        ),
        text("done"),
    )
    note = make_file(story, "notes.txt", "one\ntwo\n")

    await story.type("edit the first line, saying what is above it")
    await story.answer("y")
    await story.finished()

    assert note.read_text(encoding="utf-8") == "ONE\ntwo\n", "nothing above the first line is the one way to say it"


async def test_an_anchor_may_drop_the_spaces_at_the_end_of_its_line(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 2,
                "end_line": 2,
                "new_content": "TWO\n",
                "before": "one",
                "after": "three",
            },
        ),
        calling("read", {"path": "notes.txt", "with_lineno": True}),
        calling(
            "edit_lineno",
            {
                "path": "notes.txt",
                "start_line": 3,
                "end_line": 3,
                "new_content": "THREE\n",
                "before": "TWO",
                "after": "four",
            },
        ),
        text("done"),
    )
    note = make_file(story, "notes.txt", "one   \ntwo\nthree   \nfour   \n")

    await story.type("change two lines in turn, copying each edge without its trailing spaces")
    await story.answer("y")
    await story.finished()

    assert note.read_text(encoding="utf-8") == "one   \nTWO\nTHREE\nfour   \n", (
        "trailing spaces are invisible in a numbered read, so dropping them cannot be a refusal on either"
        " side of the range"
    )
