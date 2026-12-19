"""User stories for documents."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from plyngent.kernel.lm import Caps
from plyngent.kernel.lm.route import ModelEntry, Route
from plyngent.kernel.model import Reply
from plyngent.kernel.redact import MARK
from plyngent_creative.model import ScriptedModel, Step, calling, text, told
from tests.stories.document_steps import last_result, make_file, result_of
from tests.stories.driver import Story

if TYPE_CHECKING:
    from plyngent.kernel.model import Request
    from tests.stories.document_steps import Scripted


SECRET = "sk-fake-0123456789abcdef0123456789"
"""A credential of the shape providers issue, invented so that no test ever carries a live one."""


async def test_a_body_too_long_to_send_is_kept_and_the_result_carries_the_handle(story_with: Scripted) -> None:
    content = _log()
    story = await story_with(calling("read", {"path": "big.log"}), text("that is a lot"))
    _ = make_file(story, "big.log", content)

    await story.type("read the whole log")

    told = await last_result(story)
    lines = len(content.splitlines())
    assert told.splitlines() == [
        f"read big.log (lines 1-{lines} of {lines})",
        f"[d1] big.log, lines 1-{lines} of {lines} ({len(content)} chars)",
    ], "what the model gets is a handle and the line that stands in for what it cannot hold"
    assert f"Document d1 kept ({len(content)} chars)" in story.screen(), (
        "the person watching is told that what they are not seeing still exists"
    )


async def test_a_credential_in_a_long_body_is_taken_out_before_the_store_keeps_it(story_with: Scripted) -> None:
    """The store is written while the handler runs, so it is the one reader the result's own pass misses.

    A body over what a result may send never reaches the executor as words: the handle does, and the words
    are already in a file by then. So what a tool read is scrubbed on the way in, and the file the store
    wrote is the one thing that can say whether it was.
    """
    content = f"{SECRET} was in this file\n{_log()}"
    story = await story_with(
        calling("read", {"path": "big.log"}),
        text("that is a lot"),
        routes=[
            Route(
                name="endpoint",
                dialect="chat-completions",
                models=(ModelEntry(name="m", caps=Caps()),),
                secret=SECRET,
            )
        ],
    )
    _ = make_file(story, "big.log", content)

    await story.type("read the whole log")
    await story.finished()

    (kept,) = await story.host.documents.listing(story.session)
    found = await story.host.documents.get(story.session, kept.id)
    assert found is not None
    stored = found.data.decode("utf-8")
    assert SECRET not in stored, "the file the store wrote"
    assert stored.startswith(MARK), "and the mark stands where the credential did"
    assert len(stored) == kept.chars, "the count is of what was kept, which is what the model is offered"


async def test_a_kept_document_is_read_back_by_its_handle(story_with: Scripted) -> None:
    content = _log()
    story = await story_with(
        calling("read", {"path": "big.log"}),
        _by_handle("read", {"offset": 0, "limit": 2}),
        text("that is enough"),
    )
    _ = make_file(story, "big.log", content)

    await story.type("read the log, then the first couple of lines of it")
    await story.finished()

    assert result_of(story.requests()[-1]) == "read d1 (lines 1-2 of 4000)\nline 0\nline 1\n", (
        "the handle is read as a window, the same shape a file is read as"
    )


async def test_a_handle_this_session_does_not_have_is_answered_with_the_list(story_with: Scripted) -> None:
    """A handle that names nothing — made up, or evicted when the store made room — has one answer."""
    story = await story_with(calling("read", {"document_id": "d99", "limit": 1}), text("fair"))

    await story.require("document")

    await story.type("read the thing from before")

    assert (await last_result(story)).splitlines() == [
        "no document d99 in this session",
        "hint: documents — see what was kept",
    ], "the fix is the list, because the list is what says which handles this session has"


async def test_documents_says_what_this_conversation_kept(story_with: Scripted) -> None:
    content = _log()
    story = await story_with(
        calling("read", {"path": "big.log"}),
        calling("documents", {}),
        text("noted"),
    )
    _ = make_file(story, "big.log", content)

    await story.type("read the log, then ask what was kept")
    await story.finished()

    lines = len(content.splitlines())
    assert result_of(story.requests()[-1]).splitlines() == [
        "1 kept",
        f"d1\ttext/plain\t{len(content)} chars\tbig.log, lines 1-{lines} of {lines}",
    ], "the handle, what it is, how big it is, and which lines of which file it came from"


async def test_a_conversation_that_kept_nothing_has_no_documents(story_with: Scripted) -> None:
    story = await story_with(calling("documents", {}), text("noted"))

    await story.type("what have you kept?")

    assert await last_result(story) == "nothing was kept in this conversation", (
        "an empty list is a fact about the conversation, not a failure of the question"
    )


async def test_a_handle_outlives_the_process_that_made_it(tmp_path, transport: str) -> None:
    journal = tmp_path / "journal.db"
    root = tmp_path / "workspace"
    content = _log()

    first = await Story.start(
        root,
        transport=transport,
        model=ScriptedModel([calling("read", {"path": "big.log"}), text("kept")]),
        journal=journal,
    )
    try:
        _ = (root / "big.log").write_bytes(content.encode("utf-8"))
        await first.type("read the log")
        await first.until("Document d1 kept")
        assert await first.stop() == 0
    finally:
        await first.close()

    second = await Story.start(
        root,
        transport=transport,
        model=ScriptedModel([calling("read", {"document_id": "d1", "limit": 1}), text("there it is")]),
        journal=journal,
    )
    try:
        await second.type("the first line of the log I kept")
        await second.finished(2)

        assert result_of(second.requests()[-1]) == "read d1 (lines 1-1 of 4000)\nline 0\n", (
            "a handle names content, and the content is still there after a restart"
        )
        assert (tmp_path / "documents.db").exists(), "kept beside the journal, so one move takes both"
    finally:
        await second.close()


async def test_a_search_of_a_kept_document_reads_what_was_kept(story_with: Scripted) -> None:
    content = _log()
    story = await story_with(
        calling("read", {"path": "big.log"}),
        _by_handle("search", {"pattern": "^line 7$"}),
        text("there it is"),
    )
    _ = make_file(story, "big.log", content)

    await story.require("document")

    await story.type("read the log, then look inside what was kept")
    await story.finished()

    assert result_of(story.requests()[-1]) == "1 match in d1\n8: line 7", (
        "the handle is searched where its content lives, and the hits are lines of it"
    )


def _log(lines: int = 4000) -> str:
    """Text well over what a result may send in one go, and readable enough to assert a window of."""
    return "\n".join(f"line {index}" for index in range(lines))


async def test_a_picture_is_kept_and_never_read_as_text(story_with: Scripted) -> None:
    story = await story_with(calling("read", {"path": "shot.png"}), text("I see"))
    picture = _picture(story, "shot.png")

    await story.type("look at the screenshot")

    told = await last_result(story)
    assert told == (
        f"read shot.png (image/png, {len(picture)} bytes) — kept as d1\n"
        f"[d1] image/png, {len(picture)} bytes ({len(picture)} chars)"
    ), "no mojibake, no guessed text: the bytes are kept and the answer says what they are"
    assert "\ufffd" not in told
    assert any("Document d1 kept" in line for line in story.screen()), story.screen()


async def test_a_picture_read_back_says_what_it_is_and_that_it_cannot_be_shown(story_with: Scripted) -> None:
    story = await story_with(
        calling("read", {"path": "shot.png"}),
        _by_handle("read", {}),
        text("ah"),
    )
    picture = _picture(story, "shot.png")

    await story.type("read the picture again by its handle")
    await story.finished()

    assert result_of(story.requests()[-1]) == (
        f"d1 is image/png, {len(picture)} bytes; the content is kept whole, but a picture cannot be "
        "shown yet, so say what you need in words"
    ), "a window over a picture is not a window, so the answer that would have been a lie is not given"


def _picture(story: Story, name: str) -> bytes:
    """A file whose bytes say it is a PNG, put there before the story says anything."""
    data = b"\x89PNG\r\n\x1a\n" + bytes(range(24))
    _ = (story.workspace / name).write_bytes(data)
    return data


def _by_handle(tool: str, extra: dict[str, object]) -> Step:
    """A reply that calls *tool* on the handle the model was just given.

    The id exists only after the call that kept it, so it is read out of the text the model was handed —
    which is the only place a model would see it either.
    """

    def decide(request: Request) -> Reply:
        found = re.search(r"\[(d\d+)\]", told(request))
        assert found is not None, f"the result carried no handle to read: {told(request)!r}"
        return calling(tool, {"document_id": found.group(1), **extra})

    return decide
