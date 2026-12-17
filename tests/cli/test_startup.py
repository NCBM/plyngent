"""Where the first message of a run continues from: the listing answers that before a line goes out.

A client attaches, asks where the conversation ends, and only then has an entry to write after. The
listing is an answer like any other and may arrive after the opening is answered, so the first line
waits for it: a message sent with no place behind it is a root written beside the conversation.
"""

from __future__ import annotations

import asyncio
import io
from typing import TYPE_CHECKING

from plyngent.cli.app import App, _Asked
from plyngent.cli.grammar import build
from plyngent.kernel.channel import InProcChannel
from plyngent.kernel.link import Link
from plyngent.wire.command import ListSessions, Submit
from plyngent.wire.event import AssistantText, Batch, Compacted, ListedSession, SessionsListed
from plyngent.wire.frame import Wire
from plyngent.wire.manifest import KernelManifest

if TYPE_CHECKING:
    from typing import Any

    from plyngent.cli.known import Live
    from plyngent.cli.line import Line


class _Nobody:
    """A cursor no test types at: the loop's questions never reach a person here."""

    async def read_line(self) -> Line:
        raise AssertionError("no line is read in this test")

    async def ask(self, question: Any) -> Any:
        raise AssertionError("no question is put in this test")

    async def compose(self) -> Line:
        raise AssertionError("no editor is opened in this test")

    def let_go(self) -> None:
        """Nothing is holding a question."""

    def stopped(self) -> bool:
        return False

    def retold(self, live: Live) -> None:
        """Nothing is offered for completion here."""
        del live


def _app(channel: InProcChannel) -> App:
    link = Link(channel, manifest=KernelManifest())
    return App(
        link,
        session="main",
        catalog=build(KernelManifest()),
        editor=_Nobody(),
        out=io.StringIO(),
        err=io.StringIO(),
    )


async def test_the_first_message_waits_for_the_listing_that_says_where_it_continues() -> None:
    channel = InProcChannel()
    app = _app(channel)
    seeded = app.client.submit(ListSessions())
    app._owed[seeded] = _Asked.SEED
    app._awaiting.add(seeded)

    posting = asyncio.create_task(app._command(Submit(session="main", text="hello")))
    await asyncio.sleep(0)
    assert channel.backlog(Wire.COMMAND) == 1, "the message waits while where it continues is unknown"

    listed = SessionsListed(
        sessions=(ListedSession(session="main", head="e5", name=""),),
        cause=seeded,
        seq=1,
    )
    await app._arriving(listed)
    assert app._swallowed(listed), "the listing the client asked for is its own business"
    assert app._cursor == "e5", "and the place the conversation ends is read off it"

    _ = await asyncio.wait_for(posting, 1.0)
    first = await asyncio.wait_for(anext(channel.read(Wire.COMMAND)), 1.0)
    second = await asyncio.wait_for(anext(channel.read(Wire.COMMAND)), 1.0)
    assert isinstance(first, ListSessions)
    assert isinstance(second, Submit) and second.begin_after == "e5", (
        "the line carries the place the listing named, learned while it waited"
    )


async def test_a_folded_batch_keeps_each_event_s_own_place_and_rows() -> None:
    """Coalescing is a transport fact: the events inside a batch are read as if each came alone."""
    channel = InProcChannel()
    app = _app(channel)
    reading = asyncio.create_task(app._events())
    try:
        _ = channel.send(
            Wire.EVENT,
            Batch(
                seq=2,
                items=(
                    Compacted(session="main", entry="e4", chars=2, seq=1),
                    AssistantText(session="main", turn=1, text="hi", seq=2),
                ),
            ),
        )
        for _ in range(100):
            if app._cursor == "e4":
                break
            await asyncio.sleep(0)
        assert app._cursor == "e4", "the compaction in the batch is the place the conversation continues from"
    finally:
        _ = reading.cancel()
        _ = await asyncio.gather(reading, return_exceptions=True)
