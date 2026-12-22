"""A turn that raises: what a person is told, and what a reader of the workspace finds afterwards.

A turn that raises is a bug in this build, and the one thing a person used to get was the word "the turn
failed" with the reason somewhere in a traceback nobody was allowed to print. Both halves of the fix are
outside faces: the line on the screen, and the row a person can read in the workspace's debug store after
the terminal is gone.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

from plyngent.kernel.model import Reply
from plyngent.kernel.turn import faulted
from plyngent_creative.model import ScriptedModel
from tests.stories.driver import Story

if TYPE_CHECKING:
    from pathlib import Path

    from plyngent.kernel.model import Request


def _crashing(_request: Request) -> Reply:
    """A model that raises, which is the one way a turn can leave through its own fault path."""
    raise RuntimeError("the queue disappeared")


def test_the_sentence_names_the_call_that_was_in_flight() -> None:
    """Two calls of one batch are one sentence, and the name is the whole of what a person can act on."""
    assert faulted((), RuntimeError("boom")) == "the turn stopped on a fault: boom"
    assert len(faulted(("tool_require", "read"), RuntimeError("boom")).split(" during ")[1].split(": ")[0]) > 0
    said = faulted(("tool_require", "tool_require", "read"), RuntimeError("boom"))
    assert said == "the turn stopped on a fault during tool_require, read: boom", "each name once, in order"


async def test_a_turn_that_raises_says_what_it_was_and_keeps_its_traceback(tmp_path: Path, transport: str) -> None:
    """The two records are different readers: a person reads the line, and the traceback outlives the screen.

    The traceback goes in the debug store beside the request diagnostics, because that is the only place
    this build keeps anything after the process that raised is gone.
    """
    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=ScriptedModel([_crashing]),
        journal=tmp_path / "journal.db",
        debug=True,
    )
    try:
        await story.type("say something")
        await story.until("the turn stopped on a fault: the queue disappeared")
    finally:
        await story.close()

    with sqlite3.connect(tmp_path / "debug.db") as db:
        rows = db.execute("select kind, message, traceback from fault").fetchall()

    assert len(rows) == 1, f"one fault, one row: {rows}"
    kind, message, raised = rows[0]
    assert (kind, message) == ("RuntimeError", "the queue disappeared")
    assert "Traceback (most recent call last)" in raised and "RuntimeError: the queue disappeared" in raised
