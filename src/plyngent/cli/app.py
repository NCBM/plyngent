"""The loop: four tasks, one cursor, and one way out.

A client of this kernel has exactly four jobs, and they run as four tasks because each one waits on
something different:

* **events** — read what the kernel says, draw it, and tell the transport how far it got. The ack is
  one number per message, and for a folded batch that number covers every item in it, because the
  batch is numbered by its last one.
* **questions** — read what the kernel is waiting on, take the cursor for it, and send back exactly
  one answer. This is why the editor is the same object the line loop uses: a question may take the
  cursor from a line mid-typing.
* **invocations** — read what the kernel wants one of *this client's* tools to do, run it, and send
  back what came of it. It is the same lane as questions and a different kind of message: the kernel is
  not asking a person, it is calling a tool that lives here.
* **lines** — read one line, decide what it meant, and send it. Plain text is a message; a slash word
  is a command (:mod:`plyngent.cli.grammar`).

Leaving has three entrances and one exit. The connection refusing a command, the event lane ending
(the kernel left), and Ctrl+D all end the loop; the first says the connection is gone (exit code 1)
and the other two are a normal goodbye (0). Before closing, the client says *why* it is leaving with a
``Cancel`` — the kernel cannot tell "left" from "slow", so it has to be told.

**A goodbye is not a hang-up.** The end of the input is a person saying "that is all I have to type",
so the client reads what is still on its way before it stops listening: a command has no receipt and
its answer is an event, so a program that returned the moment the last line was read would drop
the answer that line asked for.

What this file deliberately does not do: draw a prompt, decide how a line looks, decide where on the
terminal a line may be written, decide what a tool of its own does, or know what a command's arguments
are. Those are the editor's, the screen's, the offers', and the grammar's, and this loop only routes.

One thing it keeps that is nobody else's: how far it had *read*. The kernel numbers every event
once, so the number a client rendered up to is a number it can say again after a break — and the only
place that survives a break is a file. It is written on the way out and claimed on the way in, and a mark
from another run of a kernel is dropped, and nothing about it is guessed: two counts are not one.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import signal
import time
from enum import StrEnum
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import msgspec
from msgspec import Struct
from msgspec.structs import replace

from plyngent.cli.grammar import Answers, Catalog, Composes, Directory, Help, Reads, Runs, Travels, Wrong, Yolos, decode
from plyngent.cli.known import Known
from plyngent.cli.line import Cancelled, EndOfInput, Preempted, Steered, Typed
from plyngent.cli.offers import TERMINAL, ClientTools, dispatch
from plyngent.cli.policy import AfkMode, Policy, YoloMode
from plyngent.cli.profile import Profile
from plyngent.cli.profile import read as read_profile
from plyngent.cli.profile import write as write_profile
from plyngent.cli.render import DEFAULT_THOUGHTS, Shown, Stage, Thoughts, held, notice, unfinished
from plyngent.cli.terminal import Terminal
from plyngent.wire.ask import Agreed, By, FreeText, Picked, Selection, Written, unanswered
from plyngent.wire.command import (
    Cancel,
    CloseWorkspace,
    Compact,
    ListSessions,
    Offer,
    Open,
    PersistModels,
    Retry,
    SetModel,
    SetRoute,
    Steer,
    Submit,
)
from plyngent.wire.event import (
    Answer,
    Batch,
    Compacted,
    ModelSet,
    Persisted,
    Pruned,
    Routed,
    SessionsListed,
    TurnFinished,
    TurnKind,
    TurnStarted,
)
from plyngent.wire.flow import Ack
from plyngent.wire.flow import Mark as TreeMark
from plyngent.wire.query import (
    AnyQuery,
    Forest,
    Listed,
    Listing,
    LiveTurn,
    Models,
    ModelTable,
    Routes,
    RouteTable,
    Trajectory,
    Unanswered,
    Versions,
)
from plyngent.wire.scope import CancelReason

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from typing import TextIO

    from plyngent.cli.announce import Announcements
    from plyngent.cli.line import Line, LineEditor
    from plyngent.wire.ask import AnyAnswer, AnyAsk, Invocation, Returned
    from plyngent.wire.command import AnyCommand
    from plyngent.wire.event import AnyEvent
    from plyngent.wire.link import KernelLink

LEFT = 0
"""What a normal goodbye returns."""

HELD_GRACE = 2.0
"""How long this client waits for the kernel to say what one word about a person bought.

Not the length of a pause — that number is the kernel's, and it arrives with the answer. This is only
how long the answer itself may take: a round trip on a connection that is alive, with room for a slow
one. A kernel that says nothing at all is one that does not hold anything, so the client stops asking.
"""

PAUSED = "the clock is not counting while you are here"
"""What the row says when the kernel stops a question's clock, once per question.

Said here and not in every question's prose: the fact is true only while it is, and this is the end that
knows when that is. A sentence in the prompt would have to be written into every question that can carry
a clock, and would still be wrong for one nobody is sitting in front of.
"""

FAILED = 1
"""The one code for "this run did not work". Two ways of earning it — a connection that was already gone
while a command was still being sent, and a turn that ended in a failure — because a script reading the
number needs one answer.
"""

GONE = FAILED
"""What a goodbye through a connection that is already gone returns."""


class Mark(Struct, frozen=True, kw_only=True):
    """How far one client had read on one run of one kernel: a number and the count it belongs to."""

    epoch: str = ""
    seq: int = 0


def _read_mark(path: Path) -> Mark | None:
    """What the last run of this client left here, or ``None`` — a mark nobody can read is no mark."""
    try:
        return msgspec.json.decode(path.read_bytes(), type=Mark)
    except OSError, msgspec.DecodeError:
        return None


class _Asked(StrEnum):
    """Why this client asked for a listing, because a listing's answer is state, and carries no news.

    A client asks for the whole list of conversations in three states of mind: when it attaches, to
    learn where its own conversation ends; when a person types the word for it; and on the way out, to
    know that everything it was told has been handled. Only the middle one is something a person asked
    to see — the other two are read and dropped — so each answer is put on the command that asked for it,
    by number, and never by the order answers arrive in: commands are handled in tasks of their own, so
    an order is not a thing a client may read.
    """

    SEED = "seed"
    LINE = "line"
    GOODBYE = "goodbye"


class App:
    """One client of one kernel: its three tasks, and the exit code they add up to."""

    client: KernelLink
    session: str
    workspace: str
    mark: Path | None
    profile: Path | None
    route: str
    _chosen: bool
    choosing: bool
    _opening: tuple[int, str] | None = None
    _pointed: asyncio.Event
    _awaiting: set[int]
    interactive: bool
    _seen: int
    _drawn_to: int
    editor: LineEditor
    catalog: Catalog
    tools: ClientTools
    policy: Policy
    announce: Announcements | None
    _known: Known
    _active_route: str = ""
    _terminal: Terminal
    _spoken: float | None
    _leaving: asyncio.Event
    _cursor: str | None
    _owed: dict[int, _Asked | None]
    _running_turns: set[int]
    _queued: list[str]
    """The messages said while this session's turn was running, in the order they were said.

    A second turn is refused while one runs, so a line typed then would be lost with a refusal on screen.
    It stays here and goes when the turn ends — one per turn, because the message that goes starts the
    next one. :class:`~plyngent.cli.line.Steered` is the other thing a person can do with such a line.
    """
    _saying: set[asyncio.Task[None]]
    _goodbye: asyncio.Event
    _stirred: asyncio.Event
    _directory: Callable[[bool], str] | None
    _stage: Stage
    _make_stage: Callable[[str], Stage]
    _last_session: Path | None
    _focus: Callable[[str], tuple[LineEditor, Path]] | None
    _failed: bool
    once: str | None

    def __init__(
        self,
        client: KernelLink,
        *,
        session: str,
        catalog: Catalog,
        editor: LineEditor,
        out: TextIO | None = None,
        err: TextIO | None = None,
        screen: Terminal | None = None,
        workspace: str = "",
        tools: ClientTools = TERMINAL,
        policy: Policy | None = None,
        announce: Announcements | None = None,
        color: bool = False,
        markdown: bool = False,
        thoughts: Thoughts = DEFAULT_THOUGHTS,
        diff: bool = True,
        directory: Callable[[bool], str] | None = None,
        last_session: Path | None = None,
        mark: Path | None = None,
        focus: Callable[[str], tuple[LineEditor, Path]] | None = None,
        profile: Path | None = None,
        route: str = "",
        choosing: bool = False,
        interactive: bool = True,
        once: str | None = None,
        debug: bool = False,
    ) -> None:
        self.client = client
        self.session = session
        self.editor = editor
        # What the kernel said about a paused question's clock: how long one word buys, and which
        # question it was for. Zero is "the kernel has not said anything", which is an older kernel and
        # also the reason a client stops talking about presence, and paces itself from no guess.
        self._held_up: asyncio.Event = asyncio.Event()
        self._held_id: int = 0
        self._held_seconds: float = 0.0
        # Which question this client has already said the clock was paused for, so the row carries that
        # sentence once and not once per word about it.
        self._held_said: int = 0
        self.catalog = catalog
        self.workspace = workspace
        self.tools = tools
        # The names the kernel has said, kept for one purpose: completing a word that needs an id while a
        # cursor is waiting. Folded from what already arrived, never asked for from inside a keypress.
        self._known = Known()
        # How far this client had read, where that is remembered, and where *this* run has got to. Both
        # are the frontend's own: the kernel numbers what it says, and only the client knows what it drew
        self._directory, self.mark = directory, mark
        self._focus, self._last_session = focus, last_session
        self._seen = 0
        # Where this client remembers the model it last chose, and whether choosing one is its job at all.
        # A frontend that was told which model to ask for (a story, a script) leaves this alone: the
        # kernel refuses a turn until somebody chooses, and who does the choosing is the frontend's
        # business.
        self.profile = profile
        # The endpoint this run was told to use, when it was told one: a story or a script that names a
        # route is saying "ask here", and that answer outranks what the frontend remembers.
        self.route = route
        # Whether this run has already pointed its conversation somewhere: choosing is once, and the kernel
        # says back what it took, so a second attempt would be this client arguing with its own choice.
        self._chosen = False
        self.choosing = choosing
        # Whether the conversation can be said anything yet. Every command this client sends to place it —
        # the opening, a route, a model — is answered by an event, and a message is the one command with no
        # answer of its own: the first line of a script or a pipe has no earlier line to wait behind, and a
        # route or a model is taken at a turn's next request. So the numbers of the commands still owed an
        # answer are kept here, and the first message waits for them to come back.
        self._pointed = asyncio.Event()
        self._awaiting = set()
        # The question the kernel stopped waiting for while this client was holding its row. One is kept
        # because one question is up at a time (:meth:`_questions` answers before it reads again), and the
        # id is kept with it because a notice can arrive after the answer this client already sent.
        self._settled_by: By | None = None
        self._settled_id: int = 0
        self._settled_up: asyncio.Event = asyncio.Event()
        # The same for a call: one is up at a time here, and the id is kept because a notice can arrive
        # after this client already sent its answer.
        self._call_settled_id: int = 0
        self._call_settled_up: asyncio.Event = asyncio.Event()
        # Whether there is a person in front of this run to ask. A pipe is nobody, and a program that
        # waits for an answer nobody types is worse than one that says what it could have meant.
        self.interactive = interactive
        # What this client answers by itself. It is the frontend's own: the kernel asks and is answered,
        # and never learns which of the two answered.
        self.policy = Policy() if policy is None else policy
        # Where a question goes when nobody answers at the prompt, or ``None`` when this run has no second
        # place to put one — a pipe, a script, or a build with no desktop. When this client
        # last announced anything is its own clock reading, because how often it may speak is a fact about
        # this frontend and reaches no kernel.
        self.announce = announce
        self._spoken = None
        # One terminal, two streams: where they go is the caller's answer — a story points both at its own
        # buffers — and who may write through them while a prompt stands is the terminal's.
        # Whether an answer may be laid out as markdown and grown in place is the caller's answer too, and
        # it is the same fact about the device that decided the lane.
        # The screen is the caller's when this client is on a terminal, because the prompt is drawn on it
        # too: one application owns the terminal, and the editor must be handed the same one.
        if screen is not None:
            self._terminal = screen
        else:
            assert out is not None and err is not None, "a client draws on a screen, or on its two streams"
            self._terminal = Terminal(out, err, color=color, markdown=markdown)
        self._leaving = asyncio.Event()
        # The entry this client's conversation ends at, learned from each finished turn. Which branch a
        # frontend is looking at is the frontend's own state, so the kernel neither keeps it nor guesses
        # it: a message says which entry it continues, and ``None`` is a new root.
        self._cursor = None
        # The answers this client is still waiting for, by the number the link stamped on the command that
        # asked: a listing is one of these (:class:`_Asked`), and so is a write-back, whose answer comes
        # when some endpoint has answered. The goodbye listing is what lets the loop leave knowing it has
        # read everything it asked for.
        self._owed = {}
        # Which turns of this conversation this client has been told are running. Kept here because the
        # kernel cannot answer "was there anything to stop" after a stop has gone out, and that answer is
        # what a stop key that landed on nothing has to say (:meth:`_stopped_by_person`).
        self._running_turns = set()
        self._queued = []
        self._saying = set()
        self._goodbye = asyncio.Event()
        # Set by whatever the kernel says, and read as "something arrived", with no count in it: a
        # client waiting out a turn only needs to know it should ask again, and the watermark it compares
        # is what makes a line that arrived while it was asking impossible to miss.
        # How far this client has *drawn* the lane, beside the ``_seen`` it has read: the two differ
        # because a question can arrive while an answer is still being painted, and a prompt drawn then
        # would land in rows that are still being written (``_caught_up``).
        self._drawn_to = 0
        self._stirred = asyncio.Event()
        # Whether any turn of this run ended in a failure, which is the second way a run earns the one
        # error code: a script driving this program has to be able to tell "it answered" from "it broke"
        # without reading the screen.
        self._failed = False
        # The one message a run was asked to send as its whole input (``-p``), or ``None`` for the
        # ordinary run: the same loop either way, and a different way of deciding when to say goodbye.
        self.once = once

        # What the kernel is saying right now, and where this conversation stands while it says it: only
        # a client knows what a person has already read, so only a client can say what a message looks
        # like when it arrives in pieces, whether it has a screen to grow one on, and how
        # much of a turn has gone by — and how much of what the model thought is worth drawing.
        # ``debug`` is this frontend's whole answer to "say more about yourself": it is the flag the command
        # line already has, and what more there is to say is the stage's to decide — a turn that drew no
        # thinking is the first of those things.
        def stage(name: str) -> Stage:
            return Stage(
                session=name,
                workspace=workspace,
                mode=self.policy.mode,
                decorated=markdown,
                diff=diff,
                markdown=markdown,
                thoughts=thoughts,
                debug=debug,
            )

        self._make_stage = stage
        self._stage = stage(session)
        # The screen's two answers, both of them this loop's. A prompt standing on the row an answer was
        # growing in means those rows have been read, so the stage may not draw them again afterwards; and
        # the key that stops the work is the loop's own command, which it now hears as a *key*:
        # one application holds the terminal in raw mode, so Ctrl+C is a keystroke everywhere
        # and no longer an interruption.
        self._terminal.on_prompt = self._stage.disown
        self._terminal.on_stop = self._stopped_by_person

    async def run(self) -> int:
        """Serve the connection until somebody says goodbye, then say why before closing it.

        Opening the session is the first thing a client does, and it is a command, with no argument to
        it, because a session is admitted into the kernel's assembly

        Asking where the conversation ends is the second, and it is the reason a restarted client picks up
        the conversation it left, and no second root is started beside it: the session's history
        outlives the process, so "what have I said so far" is a question. Both commands go
        out before the loops start, so the answer is the first event of the connection and nothing can
        get in front of it.

        Saying what this client can run is the third, and it comes after the session exists: attaching a
        tool changes what every session is shown, so the one this client just opened is one of the
        sessions that has to be told.

        The very first thing said is how far the run before this one had read, when there was one: it is
        a claim about the past, and it says nothing about the present, so the kernel answers it once, and
        everything after it is this connection's own.

        From here on a signal is one of the ways a person says "stop that", so it is turned into the
        command the key already sends before any of the loop's own work begins.
        """
        with _a_signal_is_a_stop(self._stopped_by_person):
            return await self._running()

    async def _running(self) -> int:
        """Open the session, say what this client can run, and loop until somebody says goodbye."""
        if not self._resuming():
            return GONE
        opened = self._send(Open(session=self.session))
        if opened is None:
            return GONE
        # The opening is what this conversation is placed by, and the listing is where it ends: until both
        # are answered, where a message continues from is unknown, and the first message waits for them.
        self._awaiting.add(opened)
        seeded = self._send(ListSessions(), asked=_Asked.SEED)
        if seeded is None:
            return GONE
        self._awaiting.add(seeded)
        # The terminal is the first task and the last thing let go: it owns the cursor, so a row written
        # before it is running would be written beside the region. ``strays`` takes
        # in the rest of the run, because a line written by something that is not this client — a banner, a
        # plugin, a library's own ``print`` — has the same problem and the same answer.
        drawing = asyncio.create_task(self._terminal.run())
        await self._terminal.started()
        with self._terminal.strays():
            return await self._served(drawing)

    async def _served(self, drawing: asyncio.Task[None]) -> int:
        """Say what this client can run, serve the connection, and give the terminal back afterwards."""
        background = [
            asyncio.create_task(self._events()),
            asyncio.create_task(self._questions()),
            asyncio.create_task(self._settlements()),
            asyncio.create_task(self._call_settlements()),
            asyncio.create_task(self._ponging()),
            asyncio.create_task(self._held()),
            asyncio.create_task(self._invocations()),
        ]
        if self._send(Offer(tools=self.tools.offer)) is None:
            return GONE
        if self.policy.afk_danger:
            # Once, before anything is asked: a program that will answer the heaviest questions with a
            # yes says so up front, and nobody has to discover it afterwards.
            await self._terminal.tell(notice(self.policy.opening()))
        try:
            code = await self._lines() if self.once is None else await self._once(self.once)
        finally:
            for task in background:
                _ = task.cancel()
            # The lines this client said for itself (:meth:`_say_later`) are not background work: they are
            # what the person pressed a key to find out, so they are waited for.
            if self._saying:
                _ = await asyncio.gather(*tuple(self._saying), return_exceptions=True)
            _ = await asyncio.gather(*background, return_exceptions=True)
            self._terminal.close()
            _ = await asyncio.gather(drawing, return_exceptions=True)
            _ = self._send(Cancel(session=self.session, scope=None, reason=CancelReason.CLIENT_GONE))
            self.client.close()
            self._remember()
        return code or (FAILED if self._failed else LEFT)

    # -- how far this client had read -----------------------------------------------

    def _resuming(self) -> bool:
        """Say how far the last run of this client got, so the kernel can answer with what was missed.

        It goes before anything else, and it is one mark: the kernel answers it once, from the window it
        keeps, and everything that arrives after it is this connection's own. A mark is dropped when the
        greeting names a different run of the kernel — two counts are not one, and a
        number from another one would be a replay of somebody else's words.
        """
        if self.mark is None:
            return True
        found = _read_mark(self.mark)
        if found is None or found.epoch != self.client.manifest.epoch:
            return True
        self._seen = found.seq
        self.client.ack(Ack(marks=(self._mark(found.seq),), resume=True))
        return True

    def _mark(self, seq: int) -> TreeMark:
        """One number as an ack carries it: how far this conversation has been read.

        The tree is left empty, which is the connection's default one — this program is bound to one tree
        , and a greeting would have to name several for a mark to need a tree of its own.
        """
        return TreeMark(session=self.session, seq=seq)

    def _remember_session(self) -> None:
        if self._last_session is None:
            return
        path = self._last_session
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
                _ = stream.write(self.session.encode())
                stream.close()
                _ = Path(stream.name).replace(path)

    def _remember(self) -> None:
        """Write down how far this run got, so the next one can ask for what it missed.

        A mark nobody can write is not a failure: the number is a convenience for the next run, and a
        conversation that cannot keep one starts where it is, losing its place.
        """
        if self.mark is None or self._seen == 0:
            return
        written = Mark(epoch=self.client.manifest.epoch, seq=self._seen)
        try:
            self.mark.parent.mkdir(parents=True, exist_ok=True)
            _ = self.mark.write_bytes(msgspec.json.encode(written))
        except OSError:
            return

    # -- what the kernel says ------------------------------------------------------

    async def _events(self) -> None:
        """Draw every event, then tell the transport how far this client has got.

        The lane ending is not a failure: ``KernelLeaving`` is a message like any other, and the end of
        the stream after it is the kernel's way of saying the connection is over.

        A listing is the exception, and it is not one thing: this client asks for it in the three states of
        mind :class:`_Asked` names, so the answer is either a cursor, a line, or nothing at all. It is
        read before anything is drawn and acknowledged like everything else, so the transport's watermark
        does not depend on who wanted the answer.

        What reaches the screen is not one line per event: an answer arriving in pieces is gathered until
        a line of it is whole, and the whole message that follows those pieces is not drawn at all
        (:meth:`_drawn`).
        """
        async for event in self.client.events():
            self._seen = max(self._seen, event.seq)
            self._stirred.set()
            items: tuple[AnyEvent, ...] = event.items if isinstance(event, Batch) else (event,)
            for one in items:
                await self._arriving(one)
                self._known.heard(one)
            self._retold()
            kept = tuple(one for one in items if not self._swallowed(one))
            if kept:
                await self._drawn(event if len(kept) == len(items) else Batch(seq=event.seq, items=kept))
                for one in kept:
                    self._continued(one)
            self.client.ack(Ack(marks=(self._mark(event.seq),)))
            # Drawn, and only now: a question waiting in ``_caught_up`` is let go the moment the event
            # in front of it has its rows, so a prompt never lands in a row still being written.
            self._drawn_to = max(self._drawn_to, event.seq)
            self._stirred.set()
        self._leaving.set()

    def _continued(self, event: AnyEvent) -> None:
        """Move the cursor and the exit code a drawn event settles, one event of the lane at a time.

        A batch is several events on the lane and one message on the wire, so where this client goes
        next is read off each event it carries: a turn ends at an entry, and a compaction or a prune is
        one place the conversation continues from.
        """
        if isinstance(event, TurnFinished) and event.session == self.session and event.ends_at is not None:
            self._cursor = event.ends_at
        if isinstance(event, TurnFinished) and event.failure:
            # A turn that broke is an error for the whole run, whatever the loop does afterwards:
            # the number this program exits with is the one thing a script can act on.
            self._failed = True
        if isinstance(event, Compacted) and event.session == self.session:
            # A summary is a place to continue from, so this client's place moves to it: what is
            # written after a compaction goes past it. A compaction of
            # another session says nothing about where this one stands.
            self._cursor = event.entry
        if isinstance(event, Pruned) and event.session == self.session:
            # Same reason, opposite direction: a prune hides what it names from the branch that
            # continues past it, so a client that stayed on the entry before it would be handed
            # the stretch the person just asked to stop seeing.
            self._cursor = event.entry

    async def _arriving(self, event: AnyEvent) -> None:
        """Take what one event says about where this conversation stands, before it is drawn.

        An opening that names no endpoint is this client's cue to choose one, and a model the kernel has
        not picked is this client's to pick when it was given that job. Both are commands this client then
        sends, and both are answered — so the last thing done here is to count an answer off, which is what
        lets the first message go (:meth:`_settled`).

        It is also where this client keeps its own count of which turns are running, for the one answer
        the kernel cannot give after the fact: a stop that landed on nothing has to be said, and "nothing
        was running" is a fact about the moment the stop was sent (:meth:`_stopped_by_person`).
        """
        if isinstance(event, Batch):
            # A folded message is one event on the lane and several facts inside it, and the facts are
            # what a placement is read from: one of them may be the answer this client is waiting on.
            for one in event.items:
                await self._arriving(one)
            return
        await self._candidates(event)
        # Which turns of this conversation are running, as this client last heard: the answer to "was
        # there anything to stop", which cannot be asked after the stop has gone out.
        if isinstance(event, TurnStarted) and event.session == self.session:
            self._running_turns.add(event.turn)
        elif isinstance(event, TurnFinished) and event.session == self.session:
            self._running_turns.discard(event.turn)
            self._released()
        # A route is the one answer that is not the last word: the model line that follows it is said
        # against the endpoint it just moved to, and reading the pair as one answer is why a change is
        # waited for until that second line is in hand.
        if (
            isinstance(event, Answer)
            and not isinstance(event, Routed)
            and event.cause in self._awaiting
            and event.cause not in self._owed
        ):
            # A listing this client keeps a number for settles in :meth:`_swallowed`, where its cursor is
            # read off the answer first: letting the line go before that is a message written with no
            # place in the conversation.
            self._awaiting.discard(event.cause)
        self._settled()

    def _swallowed(self, event: AnyEvent) -> bool:
        """Take one answer this client was waiting for off its own list, and answer whether nobody asked for it.

        Two of the three listings are the client's own business: the one it asks on attaching, whose
        answer is where its conversation ends, and the one it asks on the way out, whose answer is "what
        you said has been handled" (:meth:`_drained`). The third — the word a person typed — is drawn
        like any other answer, which is why this answers ``False`` for it and leaves the reading to another
        silently. A write-back's answer is the third case: it is drawn, and its number is what told this
        client that nothing is owed any more.
        """
        if not isinstance(event, Answer) or not event.cause or event.cause not in self._owed:
            return False
        asked = self._owed.pop(event.cause)
        if not isinstance(event, SessionsListed):
            return False
        match asked:
            case _Asked.SEED:
                self._cursor = _ends_at(event, self.session)
                self._awaiting.discard(event.cause)
                self._settled()
            case _Asked.GOODBYE:
                self._goodbye.set()
            case _Asked.LINE | None:
                return False
        return True

    async def _drawn(self, event: AnyEvent) -> None:
        """One event on the screen: the conversation's rows, and this client's own rows about it.

        A fragment has no line in it yet, so the fold holds it — until a newline makes a line of it on a
        stream, or a blank line makes a markdown block of it on a screen; everything else first commits
        whatever the fold was holding, so a half-said answer is never left behind a turn. The message the
        fragments add up to is dropped when it is the same turn's: what a person read was the pieces, and
        saying it again would print the answer twice.

        The two streams are written apart for the reason they exist: what the kernel said goes where the
        conversation goes, and where this client thinks it is goes to the notices, so nothing a frontend
        worked out by itself lands among the kernel's own words.

        Whether this frame is one the screen draws is the screen's own answer (:meth:`Terminal.due`), and
        what the one that is drawn cost is said back to it (:meth:`Terminal.spent`). A fragment that arrives
        before the screen is ready is still read — the fold gathers its text, and the frame after it lays the
        block out whole — so holding a frame back is never a word lost.
        """
        draw = self._terminal.due()
        begin = time.monotonic()
        frame = self._stage.push(event, width=self._terminal.width, draw=draw)
        if draw:
            self._terminal.spent(time.monotonic() - begin)
        if frame.said.lines or frame.said.window:
            await self._terminal.paint(frame.said)
        if frame.told:
            await self._terminal.tell(*frame.told)

    def _retold(self) -> None:
        """Hand the editor the names the kernel has said, after anything that may have said more.

        Called where a name can arrive — an event on the lane, and the answers this client asked for — and
        never from inside a keypress: the editor holds the snapshot and completion reads it, so a person
        typing while an answer is in flight completes against the names heard so far, which is the only
        thing a prompt can honestly claim.
        """
        self.editor.retold(self._known.names)

    async def _at_the_cursor(self, question: AnyAsk) -> AnyAnswer:
        """Put one question to the person at the prompt, with nothing of the answer held over its row.

        Nothing has to be taken down first: the prompt is a row of the same application the region is drawn
        by, so the region goes when the prompt stands and comes back when it is done, and the fold is told
        what it may no longer draw (``Stage.disown``) through the console's own hook.
        """
        return await self.editor.ask(question)

    async def _questions(self) -> None:
        """Answer what the kernel asks, one at a time, through the one cursor.

        A question waits for the lane to catch up before it is put: the kernel asks when a call has to be
        allowed, and a call runs only after the answer it belongs to has been written — so a question
        arriving while a thought is still growing is the lane being behind, and the prompt would be drawn
        into rows that are still being written. Waiting here is what keeps the two apart.
        """
        async for question in self.client.questions():
            await self._caught_up()
            _ = self.client.answer(await self._answered(question))

    async def _ponging(self) -> None:
        """Answer the kernel's ping, and answer it from here.

        This is the only lane that says a client is alive while it is drawing nothing, so what it must not
        do is wait for a drawing to finish: a frame that takes a second is one pong that arrives a second
        late, and a client that is busy is still a client. Nothing is counted here — the round trip is the
        kernel's, and all this side owes it is the number back.
        """
        async for ping in self.client.pings():
            _ = self.client.pong(ping.id)

    async def _held(self) -> None:
        """Read when the kernel stopped or started a question's clock.

        A client has to know how long one word buys before it can pace the next one, and the kernel is
        the end that decides. Nothing is counted here: the number is the kernel's, and what this side
        does with it is wait that long before saying the same thing again.
        """
        async for word in self.client.held():
            self._held_id, self._held_seconds = word.id, word.for_seconds if word.held else 0.0
            self._held_up.set()
            if word.held and self._held_said != word.id:
                self._held_said = word.id
                await self._terminal.tell(notice(PAUSED))

    async def _attending(self, question: AnyAsk) -> asyncio.Task[None]:
        """Give a reader six lease lengths. The kernel reports transitions, so renew midway."""

        async def saying_so() -> None:
            self._held_up.clear()
            _ = self.client.presence(question.id)
            try:
                async with asyncio.timeout(HELD_GRACE):
                    while True:
                        _ = await self._held_up.wait()
                        if self._held_id == question.id:
                            break
                        self._held_up.clear()
            except TimeoutError:
                return
            lease = self._held_seconds
            if lease <= 0:
                return
            for _ in range(10):
                await asyncio.sleep(lease / 2)
                if self._held_id == question.id and self._held_seconds <= 0:
                    return
                _ = self.client.presence(question.id)

        return asyncio.create_task(saying_so())

    async def _settlements(self) -> None:
        """Read the questions the kernel stopped waiting for, and wake whoever is holding one.

        The kernel ends a question on its own clock, and this client is the only end that can take the row
        down (:meth:`_answered`). Nothing else in this build learns that a wait is over, so losing this
        lane is what leaves a prompt standing for an answer nobody will read.
        """
        async for settled in self.client.settled():
            self._settled_id, self._settled_by = settled.id, settled.by
            self._settled_up.set()

    async def _call_settlements(self) -> None:
        """Read the calls the kernel stopped waiting for, and wake whoever is holding the form.

        The same lane as :meth:`_settlements`, for the other kind of asking: a call's own clock runs out
        while a person is halfway through a block, and the kernel has already written what that silence
        amounted to. A form left standing would take the rest of an answer nobody will read.
        """
        async for settled in self.client.call_settlements():
            self._call_settled_id = settled.id
            self._call_settled_up.set()

    async def _caught_up(self) -> None:
        """Wait until every event already received has been drawn, and give up if the lane is gone.

        ``_drawn`` is what a question is waiting on, and the lane sets it after each event, so this is one
        turn of the loop and not a poll: what was received when the question arrived is drawn when it
        returns. A lane that ended draws nothing more, and a question nobody will draw for is still a
        question — so that case answers at once.
        """
        heard = self._seen
        while self._drawn_to < heard and not self._leaving.is_set():
            _ = await self._stirred.wait()
            _ = self._stirred.clear()  # a mark already passed is not one to wake for again

    async def _answered(self, question: AnyAsk) -> AnyAnswer:
        """What one question gets back: what the person said, or the value for nobody having said it.

        A policy this client was started with is consulted first: an answered question never reaches
        the cursor, and it leaves a line on the screen saying which policy answered and which way. Everything else is
        the person's — in front of the machine, or absent, in which
        case the deadline is theirs too. A policy answering does not say the question reached somebody,
        because it did not: the kernel's clock for a question starts with :meth:`~plyngent.wire.link.KernelLink.ready`,
        and that is sent only for the questions the cursor is about to take.

        A question may carry its own deadline, and it is always the number the kernel is counting down
        to as well — the connection resolved the two before the question was sent. When it passes, the
        question is taken down through the editor's own exit and the answer is
        :func:`~plyngent.wire.ask.unanswered`: the kernel is told nobody answered, and nothing is left
        standing on the screen for the next line to be written into.

        The stop key is not an answer and is asked about here, after the answer: a person who pressed it
        while a question was up refused that call, and what they asked for beyond that was the whole turn
        (:meth:`_stopped_by_person`). It is asked on every way out of this method, because the press
        belongs to the question it answered: a stop left behind is spent on the next question somebody
        answers, which is a turn stopped by a key pressed over an earlier one.
        """
        answered = self.policy.answers(question)
        if answered is not None:
            await self._terminal.tell(notice(self.policy.said(answered)))
            reply = answered.reply(question)
        else:
            _ = self.client.ready(question.id)

            def active() -> None:
                _ = self.client.presence(question.id)

            self._terminal.on_question_key = active
            attending = await self._attending(question)
            try:
                reply = await self._for_an_answer(question)
            finally:
                self._terminal.on_question_key = None
                _ = attending.cancel()
                _ = await asyncio.gather(attending, return_exceptions=True)
        if self.editor.stopped():
            self._stopped_by_person()
        return reply

    async def _for_an_answer(self, question: AnyAsk) -> AnyAnswer:
        """The answer, and the line the screen gets when no person in front of it gave one.

        Two clocks can end a question: this client's deadline, and the kernel's own. They are the same
        fact when they arrive -- nobody answered in the time the question was worth -- so they leave the
        same sentence, and the difference the person is not shown is which end counted the seconds.
        """
        answer = await self._put(question)
        if answer.by in (By.HUMAN, By.POLICY):
            return answer
        said = (
            self._expired(answer, question.timeout)
            if question.timeout is not None and answer.by is By.TIMEOUT
            else self._gone_by_itself(answer)
        )
        await self._terminal.tell(notice(said))
        return answer

    async def _put(self, question: AnyAsk) -> AnyAnswer:
        """Put one question to whoever answers here, and stop at the first of three things ending it.

        The person in front of the machine answers, or this client's deadline arrives, or the kernel's
        own clock does. The last two are one take-down and not two: the editor is asked to end its
        question the way prompt_toolkit ends one -- its own exit, so the library that drew the row is the
        one that finishes it -- and asking twice leaves one exit behind for the next question to be
        answered with.

        The wait is never cancelled out from under the prompt: a cancelled read leaves the row it drew
        standing, and the next thing written lands inside it.
        """
        waiting = asyncio.create_task(self._waiting(question))
        over = asyncio.create_task(self._over(question))
        due = None if question.timeout is None else asyncio.create_task(asyncio.sleep(question.timeout))
        racers = {waiting, over} if due is None else {waiting, over, due}
        try:
            done, _ = await asyncio.wait(racers, return_when=asyncio.FIRST_COMPLETED)
            if waiting in done:
                return waiting.result()
            self.editor.let_go()
            _ = await waiting
            if over in done:
                return unanswered(question, by=over.result())
            return unanswered(question)
        finally:
            tasks: list[asyncio.Task[object]] = [task for task in (waiting, over, due) if task is not None]
            for task in tasks:
                _ = task.cancel()
            _ = await asyncio.gather(*tasks, return_exceptions=True)

    async def _over(self, question: AnyAsk) -> By:
        """Wait until the kernel has stopped waiting for this question, and say who ended it.

        The event is cleared before the id is read, so a notice that arrived for an earlier question is
        neither waited for nor mistaken for this one: one question is up at a time, and an id that is not
        this one leaves nothing to report.
        """
        while True:
            self._settled_up.clear()
            if self._settled_id == question.id:
                return By.TIMEOUT if self._settled_by is None else self._settled_by
            _ = await self._settled_up.wait()

    def _gone_by_itself(self, answer: AnyAnswer) -> str:
        """What the screen says when the kernel, and not this client, stopped waiting."""
        return f"the kernel stopped waiting for this question, so {_as_said(answer)}; it was not answered here"

    def _expired(self, answer: AnyAnswer, patience: float) -> str:
        """What the screen says when a question's deadline arrived before the person did.

        Three facts, because a deadline arriving is all three: the question is gone, the answer the
        kernel is handed is the one the question said silence means, and whatever was being typed at
        the prompt went nowhere. The last one is why this line exists at all — a prompt that simply
        vanishes leaves somebody believing they answered.
        """
        return f"no answer in {patience:g}s, so {_as_said(answer)}; anything being typed was not sent"

    async def _waiting(self, question: AnyAsk) -> AnyAnswer:
        """One question, put in every place this client has, and the first answer to it is the answer.

        A person in front of the terminal answers at the prompt, and that is the only place to look for
        the whole of this client's grace — so nothing is said out loud until then, and nobody in front of
        the machine ever sees a notice. A question that is not worth announcing is just the prompt, which
        is what every run without a surface has anyway.

        A press that came back from elsewhere takes the prompt down before it is believed: the loser of
        this race is settled here, in the order a person would see it, and no row is left standing.
        """
        announce = self.announce
        if announce is None or not self._speaks(announce, question):
            return await self._at_the_cursor(question)
        here = asyncio.create_task(self.editor.ask(question))
        there = asyncio.create_task(self._elsewhere(announce, question))
        try:
            done, _ = await asyncio.wait({here, there}, return_when=asyncio.FIRST_COMPLETED)
            if here in done:
                return here.result()
            said = there.result()
            if said is None:
                return await here
            self.editor.let_go()
            _ = await here
            await self._terminal.tell(notice(self._notified(said)))
            return said
        finally:
            # Taking back what is showing is the first thing done here, and the reason is the shape of a
            # cancellation: a notice left up for a question that has been answered is worse than no notice
            # at all, and this is the one step that must happen even when this call is being cancelled.
            announce.surface.withdraw()
            for task in (here, there):
                _ = task.cancel()
            _ = await asyncio.gather(here, there, return_exceptions=True)

    async def _elsewhere(self, announce: Announcements, question: AnyAsk) -> AnyAnswer | None:
        """Say the question out loud after the grace, and wait for a press when one can come back.

        ``None`` is "nothing came of it": a platform with no buttons shows the notice and is done, and one
        whose notice was taken back never answers at all. The prompt has been waiting the whole time, so
        the question is not lost — it is back to the one place it started in.
        """
        await asyncio.sleep(announce.grace_seconds)
        told = announce.words(question)
        if told is None:
            return None
        said = await announce.surface.announce(told)
        return None if said is None else announce.answered(question, said)

    def _speaks(self, announce: Announcements, question: AnyAsk) -> bool:
        """Whether this question is said out loud, and if it is, note the moment for the next one.

        The spacing rule is the only part of this that needs a clock, and the clock is this frontend's:
        nothing about when a desktop buzzed reaches the kernel, which sees one question and one answer.
        """
        now = time.monotonic()
        since = math.inf if self._spoken is None else now - self._spoken
        if not announce.speaks(question, since=since):
            return False
        self._spoken = now
        return True

    def _notified(self, answer: AnyAnswer) -> str:
        """The line an answer from elsewhere leaves: where it came from, and what it was.

        This is the writer's own row: a policy answers where the person would have,
        and this is the person, somewhere else. It says which question is settled and with what,
        on one row, because the notices stream is one row per thing that happened.
        """
        match answer:
            case Agreed(accepted=accepted):
                return f"notified: {'yes' if accepted else 'no'}"
            case Picked(value=value):
                return f"notified: {value or 'nothing'}"
            case Written(text=text):
                return f"notified: {' '.join((text or '').split()) or 'an empty line'}"

    async def _invocations(self) -> None:
        """Run what the kernel asks this client's tools for, one at a time, and answer each one.

        The same cursor answers these: a tool of this client's is a question to a person here, and one
        cursor is what keeps them from drawing over each other. A name this client does not have is
        answered too — the kernel is waiting, and silence would cost it the whole deadline.

        The call is also raced against the kernel's own clock (:meth:`_call_over`): a call this client is
        still filling in is one the kernel may have stopped waiting for, and the rows go down when it has.
        The answer is sent either way — a result the kernel no longer wants is dropped where every arrival
        is (:meth:`~plyngent.kernel.link.Link.completed`), and a client that stayed silent would be one thing
        the kernel could not tell from a client that died.
        """
        async for invocation in self.client.invocations():
            _ = self.client.completed(await self._take_call(invocation))

    async def _take_call(self, invocation: Invocation) -> Returned:
        """One call's work, or its take-down, whichever the kernel does first."""
        running = asyncio.create_task(dispatch(self.tools, self.editor, invocation))
        over = asyncio.create_task(self._call_over(invocation.id))
        try:
            done, _ = await asyncio.wait({running, over}, return_when=asyncio.FIRST_COMPLETED)
            if running in done:
                return running.result()
            self.editor.let_go()
            return await running
        finally:
            for task in (running, over):
                _ = task.cancel()
            _ = await asyncio.gather(running, over, return_exceptions=True)

    async def _call_over(self, id_: int) -> None:
        """Wait until the kernel has stopped waiting for this call.

        The same shape as :meth:`_over`, and the same reason for clearing before reading: a notice for an
        earlier call is neither waited for nor mistaken for this one. There is no answer to come back with —
        a call's silence was written by the kernel's clock, and this end owes it only the take-down.
        """
        while True:
            self._call_settled_up.clear()
            if self._call_settled_id == id_:
                return
            _ = await self._call_settled_up.wait()

    # -- what the human says -------------------------------------------------------

    def _stopped_by_person(self) -> None:
        """Ask the kernel to stop whatever this session is doing, for a reason somebody gave.

        One gesture and one message. The interrupting key a terminal hands over as a line, the signal
        a pipe, a script or another process hands over, and the abort key a prompt or a menu hands over
        all arrive here, so what a person pressed and what a person signalled cannot drift into meaning
        two things.

        A stop that lands on nothing is still said out loud: pressing it when no turn is running is the
        easiest way to press it, and a key that did nothing and said nothing is one a person believes in
        the wrong way. Whether there was anything to stop is this client's own knowledge — it watched
        every ``TurnStarted`` and every ``TurnFinished`` — so nothing has to be asked.
        """
        if self._send(Cancel(session=self.session, scope=None, reason=CancelReason.USER)) is None:
            return
        if not self._running_turns:
            self._say_later(notice("Nothing was running, so there was nothing to stop"))

    def _steered(self, text: str) -> int | None:
        """Say one line to the turn in flight, for its next round.

        Whether there is a turn to say it to is the kernel's answer, not this client's guess: a steer that
        lands on nothing is refused with the sentence that says so, which is what a person needs to read.
        A blank line is nothing to add to a turn, and is not sent at all.
        """
        if not text.strip():
            return 0
        return self._send(Steer(session=self.session, text=text))

    def _say_later(self, line: Shown) -> None:
        """Write one notice from a caller that cannot wait: a signal handler, or the key's own path.

        The reference is kept until the task is done, because a task nobody holds can be collected
        mid-flight — and the one thing this must not do is drop the line it exists to say.
        """
        saying = asyncio.ensure_future(self._terminal.tell(line))
        self._saying.add(saying)
        _ = saying.add_done_callback(self._saying.discard)

    async def _lines(self) -> int:
        """Read, decide, send — until the human is done or the connection is."""
        while True:
            line = await self._next_line()
            if line is None:
                return LEFT
            code = await self._one_line(line)
            if code is not None:
                return code

    async def _one_line(self, line: Line) -> int | None:
        """What one line read does, and the code to leave with when it is the last thing said.

        Five cells, and every one of them is a thing the person did with the cursor: said a line, said a
        line to the turn in flight, ended the input, asked for the work to stop, or lost the cursor to a
        question. :meth:`_next_line` answers ``None`` for the one thing that is not a cell — the kernel
        leaving — so there is nothing to say about it here.
        """
        match line:
            case Typed(text=text):
                return await self._said_or_held(text) if text.strip() else None
            case Steered(text=text):
                return None if self._steered(text) is not None else GONE
            case EndOfInput():
                await self._drained()
                return LEFT
            case Cancelled():
                self._stopped_by_person()
                return None
            case Preempted():
                # A question took the cursor; it has already asked, and the editor holds the buffer.
                return None

    async def _once(self, said: str) -> int:
        """Send one message, wait for its turn, and be done — what ``-p`` is.

        The same two steps a typed line takes (:meth:`_said`'s message, then the goodbye a closed pipe
        waits through), so this is not a second driver: a script and a person arrive at the same place,
        and the code they leave with is the same judgement about the same run.
        """
        if await self._command(self._message(self.session, said)) is None:
            return GONE
        await self._drained()
        return LEFT

    def _send(self, command: AnyCommand, *, asked: _Asked | None = None) -> int | None:
        """Hand one command over, and remember which answer this client is still waiting for.

        Two answers arrive after the command that asked for them has been dealt with: a listing the client
        reads itself, and a write-back whose answer comes when some endpoint has answered. Both are kept by
        the command's number, which is the only thing that pairs them; everything else answers
        before its own command is done, so the lane's order is still a fact about it.

        ``None`` is the connection already being gone, which every caller treats as the departure it is.
        """
        number = self.client.submit(command)
        if not number:
            return None
        if isinstance(command, ListSessions):
            self._owed[number] = _Asked.LINE if asked is None else asked
        elif isinstance(command, PersistModels):
            self._owed[number] = None
        return number

    async def _drained(self) -> None:
        """Read what is still on its way, because the end of the input is not a hang-up.

        A command has no receipt and its answer is an event, so "I stopped typing" and "I stopped
        listening" are not the same thing: a pipe written in one go — ``printf '/sessions\\n' | plyngent``
        — would otherwise end the program one event before the answer that line asked for was drawn.

        The wait is one more listing, asked after everything else. What makes it enough is the shape of
        one tree's command lane: a command is handled in a task of its own, but the lane takes the tree's
        turn before it starts one, so this listing is handled after every command before it has finished
        changing anything. Its answer arrives after their answers, and reading it in order proves their
        events have been read. It is asked and dropped, and nothing is drawn — which conversations this
        kernel serves is this client's own business on the way out.

        An answer that comes later than its own command is the one thing the listing cannot prove, so what
        is still owed is waited for by number (:meth:`_unowed`).

        A connection that is already gone answers nothing, and that is not a reason to wait: the event
        lane ending is the other way out, and whichever comes first ends the goodbye.

        The listing is the goodbye of everything this client *sent*, and that is not the whole of what it
        asked for: a turn is a task the kernel started beside the command lane and reports the end of by
        an event, so a pipe that sends a message and closes would leave while the answer was still being
        written. The fact that says otherwise is the kernel's own — which turns it is running
        (:meth:`_quiet`) — and waiting for it is the last thing a program reading a pipe does.
        """
        if self._send(ListSessions(), asked=_Asked.GOODBYE) is None:
            return
        left = asyncio.create_task(self._leaving.wait())
        answered = asyncio.create_task(self._goodbye.wait())
        _, pending = await asyncio.wait({left, answered}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            _ = task.cancel()
            _ = await asyncio.gather(task, return_exceptions=True)
        await self._unowed()
        await self._quiet()

    async def _unowed(self) -> None:
        """Wait until every command this client kept a number for has been answered.

        Asked after the goodbye listing, so this is about the answers that come later: a write-back is
        handed to a task, and what it answers is the number it inherited from the command that asked.
        """
        while self._owed:
            heard = self._seen
            if not await self._stirred_after(heard):
                return

    async def _quiet(self) -> None:
        """Wait until this conversation has nothing in flight, asking again after each thing it says.

        One read answers a snapshot — which turns of this conversation the kernel is running now — and a
        snapshot is all a read is, because what a client does with "still working" is its own business. So the waiting
        is this side's: ask, and when the answer is not empty, wait for the kernel
        to say something and ask again. The end of a turn is a thing it says, so the loop ends when the
        turn does — and a connection that ends first ends it too, since nothing more will be read.
        """
        while True:
            heard = self._seen
            try:
                live = await self.client.turns(self.session)
            except Unanswered:
                return
            if not live:
                return
            if not await self._stirred_after(heard):
                return

    async def _stirred_after(self, heard: int) -> bool:
        """Wait until the kernel has said something past ``heard``; ``False`` when it never will again.

        The number, and no flag, and that is the whole of the care here: an event that arrived
        while the read was out has already moved the watermark, so a client waiting on a flag it had just
        cleared could wait for a line it had already been told. The event lane ending is the other way
        out, and it is the same departure every other wait in this loop has.
        """
        while self._seen == heard and not self._leaving.is_set():
            stirred = asyncio.create_task(self._stirred.wait())
            left = asyncio.create_task(self._leaving.wait())
            _, pending = await asyncio.wait({stirred, left}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                _ = task.cancel()
                _ = await asyncio.gather(task, return_exceptions=True)
            self._stirred.clear()
        return not self._leaving.is_set()

    async def _said_or_held(self, text: str) -> int | None:
        """One typed line: said at once, or held while this session's turn is running.

        A message said during a turn is about that turn, and the kernel refuses a second turn as busy. So
        the line waits here, with a line on the screen saying it is waiting, and goes when the turn ends
        (:meth:`_released`). Everything that is not a message — a word, a read, a policy — is dealt with
        the same way whether a turn is running or not, because none of them becomes a turn of its own.
        """
        if self._holds(text):
            return None
        return await self._said(text)

    def _holds(self, text: str) -> bool:
        """Whether one typed line waits here, because saying it now would ask for a second turn.

        A message is what starts a turn, and the message is known by what the line came to: a line that is
        not a word is one, and so is a longer message written in an editor. Everything else — a read, a
        policy, a word about sessions — is answered whether a turn is running or not, so it goes at once.
        """
        if not self._running_turns and not self._queued:
            return False
        decoded = decode(text, self.catalog, session=self.session)
        command = decoded.command if isinstance(decoded, Runs) else None
        if not isinstance(command, Submit) and not isinstance(decoded, Composes):
            return False
        return self._kept(text)

    def _kept(self, text: str) -> bool:
        """Hold one message that has nowhere to go yet, and answer whether it is waiting.

        Whether anything is in the way is this client's own knowledge: it watched every ``TurnStarted``
        and every ``TurnFinished`` of this conversation, so nothing has to be asked.
        """
        if not self._running_turns and not self._queued:
            return False
        self._queued.append(text)
        waiting = len(self._queued)
        self._say_later(notice(f"{waiting} message{'s' if waiting > 1 else ''} waiting for the turn to end"))
        self._released()
        return True

    def _released(self) -> None:
        """Send the oldest message that was waiting, when this session has nothing running.

        One at a time: the message that goes starts a turn of its own, and the rest wait for that one to
        end. That is what keeps the order they were said in without a second turn being asked of a kernel
        that refuses one.
        """
        if self._running_turns or not self._queued:
            return
        _ = self._send(self._message(self.session, self._queued.pop(0)))

    async def _run_line(self, command: AnyCommand) -> int | None:
        if isinstance(command, Open) and command.existing is not None:
            return await self._switch(command)
        return None if await self._command(command) is not None else GONE

    async def _switch(self, command: Open) -> int | None:
        await self._pointed_or_gone()
        if self._running_turns or self._queued:
            await self._terminal.tell(notice("Wait for the current turn and queued messages before switching sessions"))
            return None
        name = command.session
        if command.existing and name == self.session:
            return None
        opened = self._send(command)
        if opened is None:
            return GONE
        self._opening = (opened, name)
        self._pointed.clear()
        self._awaiting.add(opened)
        await self._pointed_or_gone()
        self._opening = None
        if self._leaving.is_set():
            return GONE
        return None

    def _enter(self, name: str) -> None:
        editor, mark = self._focus(name) if self._focus is not None else (self.editor, None)
        stage = self._make_stage(name)
        self._remember()
        self.session = name
        self._cursor = None
        self._active_route = ""
        self._stage = stage
        self._terminal.on_prompt = stage.disown
        self.editor, self.mark = editor, mark

    async def _said(self, line: str) -> int | None:
        """One line's meaning, and the exit code it earns if the connection was gone.

        One word never leaves this program: closing a workspace. This client is always standing in a tree —
        that is what it draws — so closing the one it stands in would leave it with nothing, and a word that
        can only be answered here is answered here.
        """
        match decode(line, self.catalog, session=self.session):
            case Runs(command=CloseWorkspace(workspace=where)) if where in {"", self.workspace}:
                said = f"this client is standing in {self.workspace}, so it is not the one to close it"
                await self._terminal.tell(notice(said))
                return None
            case Runs(command=command):
                return await self._run_line(command)
            case Composes(session=session):
                composed = await self.editor.compose()
                if isinstance(composed, Typed):
                    if self._kept(composed.text):
                        # A longer message is a message: a turn in front of it is the same reason to wait.
                        return None
                    return None if await self._command(self._message(session, composed.text)) is not None else GONE
                return None
            case _ as other:
                return await self._otherwise(other)

    async def _otherwise(self, intent: Reads | Travels | Answers | Yolos | Directory | Help | Wrong) -> int | None:
        """The lines that neither send a command nor compose one: a read, a place to stand, a policy,
        or a word.

        Four answers, one shape between them, and the same exit code: a connection that ended
        while a read was out is the departure any other command would have found, and a word is a line
        this client writes for itself. The parameter is the whole of the last members of
        :data:`~plyngent.cli.grammar.Intent`, so a new one fails to type-check at the call above, and
        never falls through to nothing here.
        """
        match intent:
            case Reads(query=query, brief=brief):
                return await self._read(query, brief=brief)
            case Travels(entry=entry):
                return await self._travel(entry)
            case Answers(mode=mode):
                return await self._answering(mode)
            case Yolos(mode=mode):
                return await self._yoloing(mode)
            case Directory(update=update):
                text = (
                    "No local catalog here"
                    if self._directory is None
                    else await asyncio.to_thread(self._directory, update)
                )
                await self._terminal.tell(notice(text))
                return None
            case Help(text=text) | Wrong(text=text):
                await self._terminal.tell(notice(text))
                return None

    async def _read(self, query: AnyQuery, *, brief: bool = False) -> int | None:
        """Put one question to the kernel and print the answer.

        ``brief`` is how much of it to print, and it is this client's own choice: ``/model`` and
        ``/model list`` ask the same question, and one of them wants a sentence.

        The answer is this client's own row, and no event carries it, because it is not something the
        kernel said to everybody: it is what one client asked for, so it goes where this client's own
        lines go
        — the same place ``/help`` writes. A connection that ended while the question was out is the same
        departure any other command would have found.

        A conversation's rows are followed by one line per turn the journal has no end for, which takes a
        second read: whether such a turn is *still running* is this kernel's answer at this moment, and a
        report that called a working turn abandoned would be wrong about the one thing it exists to say.
        """
        if isinstance(query, Versions):
            query = replace(query, cursor=self._cursor)
        try:
            answer = await self.client.query(query)
        except Unanswered:
            return GONE
        if isinstance(answer, Forest):
            self._known.forest(answer)
            self._retold()
        found = unfinished(answer, await self._live(query)) if isinstance(answer, Forest) else ()
        for row in (*held(answer, brief=brief), *found):
            await self._terminal.tell(notice(row))
        return None

    async def _live(self, query: AnyQuery) -> tuple[LiveTurn, ...]:
        """Which turns of that conversation are running, or nothing when this connection cannot say.

        A read that is not answered is not a reason to fail the one before it: the rows were read, and the
        only thing missing is the sentence about them.
        """
        if not isinstance(query, Trajectory):
            return ()
        try:
            return await self.client.turns(query.session)
        except Unanswered:
            return ()

    async def _candidates(self, event: AnyEvent) -> None:
        """Load completion names even when a restored selection needs no prompt."""
        if isinstance(event, Routed) and event.opening and self._opening == (event.cause, event.session):
            self._opening = None
            self._enter(event.session)
            await self._terminal.tell(notice(f"Session {event.session}"))
            seeded = self._send(ListSessions(), asked=_Asked.SEED)
            if seeded is not None:
                self._awaiting.add(seeded)
        if isinstance(event, Routed) and event.session == self.session:
            self._active_route = event.route
            self._known.clear_models()
            if event.opening:
                self._remember_session()
                table = await self._routes()
                if not event.route:
                    await self._choosing_route(table)
        elif isinstance(event, ModelSet) and event.session == self.session and self._active_route:
            offered = await self._offered()
            if self.choosing and not event.model and offered is not None:
                _ = await self._choosing_model(offered)
        elif isinstance(event, Persisted) and event.route == self._active_route:
            _ = await self._offered()

    async def _choosing_route(self, table: RouteTable | None) -> None:
        """Point this conversation at one of the program's endpoints, when nobody has already.

        The kernel has no default route, so the half that knows who is sitting in front of it picks: this
        run's own route when it was told one, else the one this frontend remembers when it is still
        offered, else the first the program lists. Nothing is asked — a run that stopped to ask which
        endpoint to use would be a program nobody can start in a script, and what a person chooses is
        remembered for the next run instead.

        This is reached only when the conversation arrived carrying no name at all: a session that chose
        one in an earlier run says so in its opening, and is left alone.

        The names come from a read of the kernel's table, and not from the greeting: the table is what the
        file and a write-back move, and a greeting is a snapshot taken before this conversation existed.
        The read is answered from memory, so the choice is still made before the first thing a
        person types.

        This is not ``choosing``: that flag is about the *model*, which a kernel can ask somebody about at
        the moment a turn needs one. A route is needed before a prompt exists at all.
        """
        names = [] if table is None else [one.name for one in table.routes]
        if not names or self._chosen:
            return
        self._chosen = True
        if self.route in names:
            self._routed(self.route)
            return
        remembered = read_profile(self.profile) if self.profile is not None else Profile()
        self._routed(remembered.route if remembered.route in names else names[0])

    def _settled(self) -> None:
        """Open the way to the first message once nothing this client asked for is still out.

        What was never asked for is never waited on: a conversation that arrived already pointed somewhere
        is spoken to at once, and the commands that place one are the only reason to hold a line back.
        """
        if not self._awaiting:
            self._pointed.set()

    async def _pointed_or_gone(self) -> None:
        """Wait until this conversation can be said something, or until the connection is gone.

        The two ways out are the two this loop always has: the fact, and the event lane ending. A run that
        awaited the fact alone would wait out the whole programme when the kernel it asked had already
        left, and every other wait here reads the same pair.
        """
        if self._pointed.is_set():
            return
        pointed = asyncio.create_task(self._pointed.wait())
        left = asyncio.create_task(self._leaving.wait())
        _, pending = await asyncio.wait({pointed, left}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            _ = task.cancel()
            _ = await asyncio.gather(task, return_exceptions=True)

    async def _routes(self) -> RouteTable | None:
        """Which endpoints this program has, or nothing when the question went unanswered."""
        try:
            answer = await self.client.query(Routes(session=self.session))
        except Unanswered:
            return None
        if isinstance(answer, RouteTable):
            self._known.routes(answer)
            self._retold()
            return answer
        return None

    def _routed(self, route: str) -> None:
        """Say which endpoint this conversation asks, and let the kernel answer what it stands at.

        The answer is what the first message waits for (:meth:`_settled`): the name is taken at the next
        request, and a line handed over before it lands is refused for having nowhere to go.
        """
        number = self._send(SetRoute(session=self.session, route=route))
        if number is None:
            return
        self._awaiting.add(number)
        self._pointed.clear()

    async def _choosing_model(self, table: ModelTable) -> int | None:
        """Choose a model for the conversation that just attached without one.

        Three ways, in this order: the pair this frontend remembers, when it is the same route and that
        id is still offered; a person, when there is one in front of the run; and a line saying what
        could be typed, when there is nobody to ask. A program that waited for an answer nobody was
        typing would hang a script.

        A route that describes no model has no list to draw, and that is the ordinary new profile rather
        than a broken one: the endpoint knows its ids and this file never had to. When there is a person
        in front of the run the endpoint is asked which ids it has, and the question becomes a choice;
        when there is nobody the read is skipped — a script does not wait five seconds for candidates it
        cannot be shown — and the line says the word to type.
        """
        names = [one.name for one in table.models]
        remembered = read_profile(self.profile) if self.profile is not None else Profile()
        if names and remembered.route == table.route and remembered.model in names:
            self._picked(table.route, remembered.model)
            return None
        if not self.interactive:
            said = (
                f"no model chosen for {table.route}: say /model use <id>, and it offers {', '.join(names)}"
                if names
                else f"no model chosen for {table.route}: say /model use <id>"
            )
            await self._terminal.tell(notice(said))
            self._failed = True
            return None
        if not names:
            names = await self._endpoint()
        chosen = await self._asked(table, names) if names else await self._typed(table)
        if chosen:
            self._picked(table.route, chosen)
        return None

    async def _endpoint(self) -> list[str]:
        """Which ids the conversation's endpoint says it has, or nothing when it did not say.

        A read that leaves this program's machine, and the reason it is asked here and only when somebody
        is in front of the run: what it buys is a choice, where the other way is a prompt to type an id.
        """
        try:
            answer = await self.client.query(Listed(session=self.session))
        except Unanswered:
            return []
        return list(answer.ids) if isinstance(answer, Listing) and answer.route else []

    async def _offered(self) -> ModelTable | None:
        """The models this conversation's route offers, or nothing when the question went unanswered."""
        try:
            answer = await self.client.query(Models(session=self.session))
        except Unanswered:
            return None
        if isinstance(answer, ModelTable) and answer.route == self._active_route:
            self._known.models(answer)
            self._retold()
            return answer
        return None

    async def _asked(self, table: ModelTable, names: list[str]) -> str:
        """Ask a person which of these ids to ask for, through the one cursor this client has.

        A ``Selection`` and a question lane value, because that is the shape a choice already has here:
        the editor knows how to put it in front of somebody, and a second way of asking would be a second
        terminal to keep. ``names`` is what to offer, which is the file's table or the endpoint's list.
        """
        question = Selection(
            session=self.session,
            prompt=f"Which model should {table.route} answer with",
            options=tuple(names),
            default=names[0],
        )
        answer = await self._at_the_cursor(question)
        return answer.value or "" if isinstance(answer, Picked) else ""

    async def _typed(self, table: ModelTable) -> str:
        """Ask a person for the id itself, when the route describes none to choose from.

        A ``FreeText`` and not a ``Selection``: there is nothing to list, and a menu of zero options is a
        question with no answer. The person is asked for the word the endpoint knows, and nothing here
        checks it — which ids exist is the endpoint's answer, and a turn that names one it does not have
        is refused with its own sentence.
        """
        question = FreeText(session=self.session, prompt=f"Which model should {table.route} answer with")
        answer = await self._at_the_cursor(question)
        return (answer.text or "").strip() if isinstance(answer, Written) else ""

    def _picked(self, route: str, model: str) -> None:
        """Say which id this conversation asks for, and remember the pair for the next run."""
        number = self._send(SetModel(session=self.session, model=model))
        if number is None:
            return
        self._awaiting.add(number)
        self._pointed.clear()
        if self.profile is not None:
            write_profile(self.profile, route=route, model=model)

    async def _travel(self, entry: str) -> int | None:
        """Stand somewhere else in this conversation: what the next message will continue.

        Nothing is asked of the kernel to *do* anything — which branch a frontend reads is the frontend's
        own state — but the entry is checked against the forest first, because a name typed by
        a person is a guess and a message written from a place that does not exist would be refused a turn
        later with a sentence that talks about an entry and never about the line they typed.

        The row says where they now stand: a cursor that moved silently is a person who finds out by
        reading the answer to a message they meant to write somewhere else.
        """
        try:
            rows = await self.client.trajectory(self.session)
        except Unanswered:
            return GONE
        if not any(row.id == entry for row in rows):
            said = f"No entry {entry} in this conversation; /history lists the ones there are"
            await self._terminal.tell(notice(said))
            return None
        self._cursor = entry
        await self._terminal.tell(notice(f"Continuing from {entry}"))
        return None

    async def _answering(self, mode: AfkMode | None) -> int | None:
        """Say who answers this run's questions, or say where that stands and leave it there.

        The switch is this frontend's, so the line about it is this frontend's too: the kernel asks and is
        answered either way, and never hears that a policy spoke. What the row says is the switch alone —
        a person who has just stepped away can read which of the three it is, and the lines that name what
        was answered are the ones each answer leaves as it happens.

        Only the loudest setting explains itself, and it does so here for the reason the start of a run
        does: turning it on mid-run is a promise about questions nobody has been asked yet.
        """
        if mode is not None:
            self.policy = self.policy.with_afk(mode)
            self._stage.answering(self.policy.mode)
        await self._terminal.tell(notice(f"Afk: {self.policy.afk_mode}"))
        if mode is AfkMode.DANGER:
            await self._terminal.tell(notice(self.policy.opening()))
        return None

    async def _yoloing(self, mode: YoloMode | None) -> int | None:
        """Say whether the lighter questions are answered with a yes, or say where that stands.

        The switch is this frontend's, so the line about it is this frontend's too: the kernel asks and is
        answered either way, and never hears that a policy spoke. Turning it on mid-run is a promise about
        questions nobody has been asked yet, which is why the row says so as it happens.
        """
        if mode is not None:
            self.policy = self.policy.with_yolo(mode)
            self._stage.answering(self.policy.mode)
        await self._terminal.tell(notice(f"Yolo: {self.policy.yolo_mode}"))
        return None

    async def _next_line(self) -> Line | None:
        """One line, or ``None`` when the kernel left while the human was still typing.

        The line is drawn by the same application the events are, so a row arriving while this waits is
        handed over the line, and nothing has to be taken down first.
        """
        reading = asyncio.create_task(self.editor.read_line())
        left = asyncio.create_task(self._leaving.wait())
        done, _ = await asyncio.wait({reading, left}, return_when=asyncio.FIRST_COMPLETED)
        if reading in done:
            _ = left.cancel()
            _ = await asyncio.gather(left, return_exceptions=True)
            return reading.result()
        _ = reading.cancel()
        _ = await asyncio.gather(reading, return_exceptions=True)
        return None

    # -- what a message is sent as -------------------------------------------------

    async def _command(self, command: AnyCommand) -> int | None:
        """Hand one command over, once a conversation has anywhere to be asked something.

        Only a turn needs it: every other command is answered by the kernel whether or not this session
        has chosen an endpoint, while a message can only become a request once one is there. The wait is
        inside the shape the kernel runs, because a compaction the client turns into a turn is one too.
        """
        shaped = self._continuing(command)
        if isinstance(shaped, Submit | Retry):
            await self._pointed_or_gone()
            # Where the conversation stands is learned while this waits: the listing that says where is
            # answered and read before the line goes, so the place is taken again now that it is known.
            shaped = self._continuing(command)
        return self._send(shaped)

    def _continuing(self, command: AnyCommand) -> AnyCommand:
        """Put a command in the conversation this client is looking at, in the shape the kernel runs.

        Only a message carries a place — a command about sessions or about cancelling says nothing about
        which branch is on screen — so this is about ``Submit`` and ``Retry``.

        A ``Compact`` with no text is the one command that becomes another: a summary nobody typed has to
        be asked for, which is a turn (``kind=COMPACT``), so no row is written where commands are.
        The text, when there is one, is what the person wants kept.
        """
        if isinstance(command, Submit | Retry):
            return replace(command, begin_after=self._cursor)
        if isinstance(command, Compact) and not command.text:
            return Submit(session=command.session, kind=TurnKind.COMPACT, begin_after=self._cursor)
        return command

    def _message(self, session: str, text: str) -> Submit:
        """A message from this client: the one in focus, written after what it has already read."""
        return Submit(session=session, text=text, begin_after=self._cursor)


def _ends_at(listing: SessionsListed, session: str) -> str | None:
    """Where this client's own conversation ends, read out of a listing.

    A session the kernel does not serve, or one whose journal holds nothing, answers ``None``: a message
    written after that is a root, which is what a conversation with no history is.
    """
    for listed in listing.sessions:
        if listed.session == session:
            return listed.head or None
    return None


def _as_said(answer: AnyAnswer) -> str:
    """One answer as a person would say it, for a line this client writes about it."""
    match answer:
        case Agreed(accepted=accepted):
            return "it counted as a yes" if accepted else "it counted as a no"
        case Picked(value=value, values=values):
            return f"it counted as {value}" if value is not None else f"it counted as {', '.join(values) or 'nothing'}"
        case Written(text=text):
            return "nothing was written" if text is None else f"it counted as {text!r}"


@contextlib.contextmanager
def _a_signal_is_a_stop(stopped: Callable[[], None]) -> Generator[bool]:
    """Say what an interrupting signal *is* for as long as this program runs: the key's own stop.

    A person pressing Ctrl+C on a terminal is answering a prompt, and a prompt hands the key over as a
    value — so a run with a keyboard in front of it never sees a signal at all. A run reading a pipe, or
    one somebody signals from another process, is the same intention arriving the other way, and it is
    answered with the same command here, and no exit code: leaving is what Ctrl+D and the
    commands are for, and "stop that" is not "goodbye".

    ``False`` is a host or a loop that will not be told — a thread that is not the main one, a platform
    with no such handler, or a caller that is not on a loop at all. The signal is then the process's own
    and what happens is whatever the platform does with it, which is why a frontend still has an exit
    code for an interruption.
    """
    try:
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGINT, stopped)
    except NotImplementedError, RuntimeError, ValueError:
        yield False
        return
    try:
        yield True
    finally:
        _ = loop.remove_signal_handler(signal.SIGINT)
