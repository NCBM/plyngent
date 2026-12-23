"""One connection, four streams: the only way in or out of a kernel.

A client and a kernel share this object — the client holds its far face, the kernel its near one —
and nothing else. The faces are methods on one value: a
channel pair has to name a direction, and a direction read from the wrong end is a bug that still
works in one process.

The streams differ in exactly one thing, and it is the reason they are separate objects:

* ``commands`` — client to kernel, never dropped and never reordered. Unbounded here because a client
  that cannot keep up is stopped by the transport it writes through.
* ``events`` — kernel to client, may be **folded** into fewer, larger messages when the client falls
  behind (:class:`EventLane`). Every event carries a ``seq`` already: the host numbers what it says once
  (:class:`~plyngent.kernel.ledger.Ledger`), because a client that comes back holds a number and it has
  to mean the same thing on the other side of a break.
* ``questions`` — kernel to client and the answer back, never dropped. A question that disappeared
  would leave the kernel waiting on an answer nobody can give, and its deadline would turn that into
  a silent refusal. So it is not an event and it is not folded.
* ``invocations`` — the same lane for the other kind of asking: a tool the client offered, called and
  answered. Never dropped either, and it differs from ``questions`` in what its clock means: a person
  reading a form is not a client falling behind, so a call gets its own longer one, and a connection that
  ends releases the call, so that clock does not run out on nobody.
* ``ready`` — client to kernel: one question has reached the person it was put to. It is the clock's
  starting gun and nothing else, which is why it is not a value on the question lane: only a client
  can see a person, and a kernel that counted from the moment it handed the question over would be
  counting a question nobody had been asked yet (:meth:`Link.ask`).

The queues themselves are not here: they are a :class:`~plyngent.kernel.channel.Channel`, and this file
holds what both ends *do* with them — the lanes, the watermark, who is waiting on what, and what a claim
about the past is answered with. That is what makes a socket one more channel:
the lanes travel one way each, and what crosses them is the channel's business
(:mod:`plyngent.kernel.channel`).

Replay is here and in the ledger, split the way the two questions split: the *number* and the window are
the host's (:class:`~plyngent.kernel.ledger.Ledger`), and which connection hears an answer to its claim
is this file's (:meth:`Link._answer`). One client's claim is answered once, and never at the expense of
what the connection is already holding.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, override

from msgspec.structs import replace

from plyngent.kernel import script
from plyngent.kernel.events import Human
from plyngent.kernel.ledger import Ledger
from plyngent.wire.ask import (
    DEFAULT_ASK_TIMEOUT_SECONDS,
    DEFAULT_CALL_TIMEOUT_SECONDS,
    SILENCE,
    Agreed,
    AnyAnswer,
    AnyAsk,
    Ask,
    AskSite,
    By,
    CallSettled,
    Confirmation,
    FreeText,
    Grades,
    Held,
    Invocation,
    Picked,
    Presence,
    ReadyAsk,
    Returned,
    Secret,
    Selection,
    Settled,
    Severity,
    Written,
    answer_kind,
    as_agreed,
    as_picked,
    as_written,
    unanswered,
)
from plyngent.wire.flow import Ping, Pong
from plyngent.wire.frame import Wire
from plyngent.wire.manifest import KernelManifest
from plyngent.wire.query import AnyQuery, AnyReply, Forest, LiveTurn, LiveTurns, Trajectory, Turns, Unanswered

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping

    from plyngent.kernel.channel import Channel
    from plyngent.wire.bind import Bind
    from plyngent.wire.command import AnyCommand
    from plyngent.wire.event import AnyEvent, Entry
    from plyngent.wire.flow import Ack
    from plyngent.wire.link import KernelSide

DEFAULT_BACKLOG = 64
"""How many messages may sit on the outgoing lane before it is folded, and how many items one folded
message may carry. Both are transport budgets: neither is visible in the contract.
"""
DEFAULT_BATCH_ITEMS = 8

HOLD_SECONDS = 5.0
"""How long one word from a client that somebody is here stops the question's clock.

One word buys one short pause and never more: a client that wants the clock stopped for longer says so
again, and the length is fixed here so that no client can ask for a longer one. A pause is what a person
gets for looking at a script or thinking about a sentence, and five seconds is longer than either takes
to make the next keystroke worth counting.
"""


class EventLane:
    """The outgoing lane: emission order, folding, and the judgement about silence.

    The *number* on an event is not assigned here: it is the host's, and it is already on the value when
    it arrives (:class:`~plyngent.kernel.ledger.Ledger`), because a client that reconnects compares a
    number it read before with the numbers of a connection it had not met yet.

    The queue is the channel's, so "is the client behind" is a question to the channel
    (:meth:`~plyngent.kernel.channel.Channel.backlog`): a
    socket is behind in a way an in-process pair never is, and a lane that measured only its own buffer
    would measure one transport and guess at the other. Folding is bounded twice — a message may carry
    at most ``batch_items`` items, and the backlog may hold ``capacity`` before it is packed — so "pack
    it up" cannot go on forever and the second line of defence stays reachable: a client that is over
    the budget and has not acked for ``dead_after`` is presumed gone.
    """

    batch_items: int
    capacity: int
    dead_after: float
    _channel: Channel
    _clock: Callable[[], float]
    _acked: int
    _last_ack: float

    def __init__(
        self,
        channel: Channel,
        *,
        capacity: int = DEFAULT_BACKLOG,
        batch_items: int = DEFAULT_BATCH_ITEMS,
        dead_after: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.batch_items = batch_items
        self.capacity = capacity
        self.dead_after = dead_after
        self._channel = channel
        self._clock = clock
        self._acked = 0
        self._last_ack = clock()

    @property
    def acked(self) -> int:
        """How far the client says it has rendered. Only this number may be replayed from."""
        return self._acked

    def emit(self, event: AnyEvent) -> None:
        """Queue one already-numbered event, and fold the backlog if it is over budget."""
        if not self._channel.send(Wire.EVENT, event):
            return
        if self._behind():
            self._channel.fold(Wire.EVENT, self.batch_items)

    def ack(self, ack: Ack) -> None:
        """Take the client's marks: a late ack never moves anything backwards, so a reordered one is harmless.

        What this lane keeps of them is one number — the furthest count claimed — because all it does with
        a watermark is judge silence, and silence is the connection's. Replaying from a
        mark is the ledger's business, one tree at a time (:meth:`Link._answer`).
        """
        self._last_ack = self._clock()
        if ack.marks:
            self._acked = max(self._acked, *(mark.seq for mark in ack.marks))

    def silent(self) -> bool:
        """Whether the client is behind *and* has said nothing for longer than the budget allows.

        Both halves matter: a quiet client with nothing queued is simply idle, and a client that is
        behind but still acking is slow — neither is gone.
        """
        return self._behind() and self._clock() - self._last_ack > self.dead_after

    def reader(self) -> AsyncIterator[AnyEvent]:
        """The lane's only consumer: the same iterator however often it is asked for."""
        return cast("AsyncIterator[AnyEvent]", self._channel.read(Wire.EVENT))

    def _behind(self) -> bool:
        """Whether more is waiting than this connection allows to pile up."""
        return self._channel.backlog(Wire.EVENT) > self.capacity


class LinkHuman(Human):
    """The kernel's questions, over one connection: an ``Ask`` out and an ``Answer`` back.

    This is the only place the two spellings of "ask somebody" meet. The kernel's side is the
    :class:`~plyngent.kernel.events.Human` ABC — keyword arguments, no address, because a policy or a
    tool should not have to know how a question travels; the contract's side is
    :class:`~plyngent.wire.ask.Ask`, a value with an address and an id. Adapting is this class's whole
    job, and it lives in the kernel because the CLI is not allowed to import ``Human`` at all: a client
    answers what arrives on the question lane, and never sees the ABC.

    ``workspace`` is the tree this watcher speaks for, and it is stamped onto everything that leaves
    through :meth:`emit`: an event starts at a host, and only the connection serving that host knows
    which tree's count it belongs in. Being a :class:`Human` is also what makes a connection joining a
    host's audience a plain :meth:`~plyngent.kernel.events.HumanChannel.join`, the host never holding a
    link — only something that can be asked.
    """

    _link: KernelSide
    _workspace: str

    def __init__(self, link: KernelSide, *, workspace: str = "") -> None:
        super().__init__()
        self._link = link
        self._workspace = workspace

    @override
    def emit(self, event: AnyEvent) -> None:
        """Pass an event to the client, saying which tree it happened in; the connection does the rest."""
        if self._workspace:
            event = replace(event, workspace=self._workspace)
        self._link.emit(event)

    @override
    async def confirm(
        self,
        *,
        prompt: str,
        default: bool | None = None,
        severity: Severity = Severity.CONFIRM,
        executable_code: str = "",
        language: str = "",
        site: AskSite | None = None,
        timeout: float | None = None,
    ) -> Agreed:
        """Turn the question into the contract's value, and wait for the one answer by id.

        The deadline is the question's, and ``None`` is no deadline: whoever asks says how long it is
        worth waiting for, and this adds nothing of its own to it.
        """
        question = Confirmation(
            prompt=prompt,
            default=default,
            severity=severity,
            executable_code=executable_code,
            language=language,
            timeout=timeout,
        )
        return as_agreed(await self._link.ask(_placed(question, site)))

    @override
    async def choose(
        self,
        *,
        prompt: str,
        options: tuple[str, ...],
        default: str | None = None,
        multiple: bool = False,
        site: AskSite | None = None,
        timeout: float | None = None,
    ) -> Picked:
        """Ask for one of ``options`` — or several, when the question says so — and wait for the answer."""
        question = Selection(prompt=prompt, options=options, default=default, multiple=multiple, timeout=timeout)
        return as_picked(await self._link.ask(_placed(question, site)))

    @override
    async def text(
        self,
        *,
        prompt: str,
        default: str | None = None,
        site: AskSite | None = None,
        timeout: float | None = None,
    ) -> Written:
        """Ask for a line, with ``default`` suggested, and wait for the one answer by id."""
        question = FreeText(prompt=prompt, default=default, timeout=timeout)
        return as_written(await self._link.ask(_placed(question, site)))

    @override
    async def secret(
        self,
        *,
        prompt: str,
        site: AskSite | None = None,
        timeout: float | None = None,
    ) -> Written:
        """Ask for a line that is not echoed, offering no suggestion, and wait for the one answer."""
        return as_written(await self._link.ask(_placed(Secret(prompt=prompt, timeout=timeout), site)))

    @override
    async def put(self, question: AnyAsk, *, site: AskSite | None = None) -> AnyAnswer:
        """Put the question itself, so everything it says about itself arrives with it.

        The four verbs above are the shape a caller that has a sentence to ask reaches for, and each of
        them builds the question again on this side; a caller that already holds one has said more than
        four keyword arguments can carry — what silence means is the question's own, and it is one of
        the two things the connection resolves itself. Handing the value through is what
        keeps that word, and leaves one place that builds a question for the wire.
        """
        return await self._link.ask(_placed(question, site))


def _placed[Q: Ask](question: Q, site: AskSite | None) -> Q:
    """Put a question at the place the caller named; no place is a value."""
    where = site if site is not None else AskSite()
    return replace(question, session=where.session, turn=where.turn, scope=where.scope)


def _deadline(waiting: _Waiting) -> float | None:
    """When this question's own clock runs out, or ``None`` while it has none.

    The pause a person's presence buys is folded in here: a
    hold slides the moment the clock ends, and a hold that is running now is counted whole, so a question
    can never come due in the middle of one.
    """
    if waiting.asked_at is None or waiting.question.timeout is None:
        return None
    stopped = waiting.held_total
    if waiting.held_since is not None and waiting.held_until is not None:
        stopped += waiting.held_until - waiting.held_since
    return waiting.asked_at + waiting.question.timeout + stopped


def _says_its_deadline(ask: AnyAsk, patience: float) -> bool:
    """Whether this question's own words tell the person how long they have.

    The one question that may carry a clock and no answer for it is ``wait``: its product is the
    difference between somebody writing a line, pressing Enter on an empty one, and saying nothing at
    all, and a clock is the only way to tell the third from the first. What makes that honest is that
    the person can read the deadline in the sentence they are looking at, so the test is the words —
    the number, spelled the way the sentence spells one.
    """
    return f"{patience:g}s" in ask.prompt


@dataclass(slots=True)
class _Waiting:
    """One outstanding question: what was asked, who is waiting, and when a person was put to it.

    The question is kept, because :func:`~plyngent.wire.ask.unanswered`
    has to know which question is being given up on — and the answer kind is read off it, so a
    connection never holds a separate opinion about what it is waiting for.

    ``asked_at`` is the moment the client said the question had reached a person
    (:meth:`Link.ready`); ``None`` is a question still backlogged, with no clock of its own running
    because nobody has been asked anything yet.

    ``held_total`` is how many seconds this clock has already spent stopped, and ``held_since`` and
    ``held_until`` say whether it is stopped right now and until when: a hold is a pause of a fixed
    length that slides the deadline it belongs to, so the time a person spends here is never counted
    against them.
    """

    question: AnyAsk
    future: asyncio.Future[AnyAnswer]
    asked_at: float | None = None
    held_total: float = 0.0
    held_since: float | None = None
    program: script.Script | None = None
    held_until: float | None = None

    @property
    def admits(self) -> type[AnyAnswer]:
        """Which answer this question counts as an answer to; another kind is refused."""
        return answer_kind(self.question)


class Link:
    """A kernel and one client over a channel: the four lanes, two tables, and one watermark.

    The kernel side is :meth:`emit`, :meth:`ask` and :meth:`invoke`; the client side is
    :meth:`submit`, :meth:`events`, :meth:`questions`, :meth:`answer`, :meth:`invocations`,
    :meth:`completed` and :meth:`ack` — the two halves of
    :class:`~plyngent.wire.link.KernelSide` and :class:`~plyngent.wire.link.KernelLink`. Holding both
    is the point: a client is not allowed a shortcut past the lanes, because a shortcut is an API that
    no other transport can honour and that no later change can remove. What a client must never hold is
    this *class*: it is handed the link face, and the type says which verbs it has.

    ``channel`` is what the values travel on, and the only thing that differs between one process and a
    socket (:mod:`plyngent.kernel.channel`). Nothing here asks which one it was given — which is the
    whole of "``inproc`` and ``local`` are one implementation, and the difference is a codec".

    ``ledgers`` is one count per tree this kernel serves, keyed as the greeting spells a tree's path, and
    ``ledger`` is the count for what a *connection* says (a goodbye, a listing), which belongs to no
    tree. One
    connection may be reading several trees at once, so "how far have I read" is one number per tree;
    ``bound`` is the tree a value means when it names none, which is what a client declared on its first
    frame. A mark about a tree that is not here is not answered: replaying a stranger's count would be
    replaying somebody else's words.

    ``close`` is a shutdown: the lanes end, what is queued can still be drained, and
    questions still in flight are refused. Being *presumed gone* (:attr:`dead`) is the failure case
    and does the same thing — it only differs in that the kernel gets told it was silence
    decision.

    ``timeout`` is this connection's own clock for one thing only: a question still queued behind
    another one, which is a client that is not keeping up. ``call_timeout``
    is the other one: how long a client's own tool gets to come back, counted from the moment it was asked
    (:meth:`invoke`). ``grades`` is what each level of question gets, and every level is ``None`` until a
    program says otherwise, so a question put to a person waits for them. The last two are read together
    in :meth:`_patience`. A question's own clock starts when the client says it reached a person
    (:meth:`ready`); until then it is backlogged, and this connection's clock covers the backlog as a
    whole (:meth:`_expiring`).
    """

    manifest: KernelManifest
    bound: str
    """The tree a value with no workspace means: what the client declared, and settable while it lives."""
    _channel: Channel
    _ledger: Ledger
    _ledgers: Mapping[str, Ledger]
    _events: EventLane
    _waiting: dict[int, _Waiting]
    _running: dict[int, asyncio.Future[Returned]]
    _reads: dict[int, asyncio.Future[AnyReply]]
    _watching: asyncio.Task[None] | None
    _expiry: asyncio.Task[None] | None
    _changed: asyncio.Event
    _backlog_since: float | None
    _timeout: float | None
    _call_timeout: float | None
    _grades: Grades
    _next_id: int
    _closed: bool
    _dead: bool
    _claimed: bool
    _pump: asyncio.Task[None] | None

    def __init__(
        self,
        channel: Channel,
        *,
        manifest: KernelManifest | None = None,
        ledger: Ledger | None = None,
        ledgers: Mapping[str, Ledger] | None = None,
        backlog: int = DEFAULT_BACKLOG,
        batch_items: int = DEFAULT_BATCH_ITEMS,
        timeout: float | None = DEFAULT_ASK_TIMEOUT_SECONDS,
        call_timeout: float | None = DEFAULT_CALL_TIMEOUT_SECONDS,
        grades: Grades | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.manifest = manifest if manifest is not None else KernelManifest()
        self.bound = ""
        self._channel = channel
        # A connection made on its own numbers its own events: it is what a story or a test needs, and it
        # is the same rule a host's ledger follows, one degree smaller.
        self._ledger = Ledger() if ledger is None else ledger
        # The mapping is kept by reference: a tree opened while this connection is
        # being served becomes a tree it can read, which is what makes the greeting a snapshot.
        self._ledgers = {} if ledgers is None else ledgers
        self._events = EventLane(
            channel,
            capacity=backlog,
            batch_items=batch_items,
            dead_after=self.manifest.dead_after,
            clock=clock,
        )
        self._waiting = {}
        self._running = {}
        self._reads = {}
        self._watching = None
        self._expiry = None
        self._changed = asyncio.Event()
        self._backlog_since = None
        self._timeout = timeout
        self._call_timeout = call_timeout
        self._grades = Grades() if grades is None else grades
        self._next_id = 1
        self._closed = False
        self._dead = False
        self._pings: bool = False
        self._ping_id: int = 0
        self._ponged: asyncio.Event = asyncio.Event()
        self._heard_pong: float = 0.0
        self._claimed = False
        self._pump = None
        self._beat: asyncio.Task[None] | None = None

    def start(self) -> None:
        """Begin reading what the other end sends back: acks, answers, and what its calls came to.

        Those three lanes are settled here, because settling has to happen
        in exactly one place: in one process the two ends are the same object, and over a socket they are
        two, so a rule that lived where the question was asked would be written twice and could disagree
        with itself. Doing nothing twice is what makes this safe to call from a composition root.
        """
        if self._pump is not None or self._closed:
            return
        self._pump = asyncio.get_running_loop().create_task(self._settling())
        self._beat = asyncio.get_running_loop().create_task(self._heartbeat())

    async def _settling(self) -> None:
        """Read the lanes a client answers on, until the connection ends."""
        try:
            _ = await asyncio.gather(
                self._acknowledging(),
                self._answering(),
                self._completing(),
                self._readying(),
                self._attending(),
                self._ponging(),
            )
        finally:
            self._vanished()

    async def _ponging(self) -> None:
        """Read the client's answers to the kernel's own question, and keep the moment of the last one."""
        async for _pong in cast("AsyncIterator[Pong]", self._channel.read(Wire.PONG)):
            self._heard_pong = self._now()
            self._ponged.set()

    async def _heartbeat(self) -> None:
        """Ask whether the client is there, and hang up on one that stops answering.

        Nothing else can tell: an ack is the heartbeat only while there is a backlog to be behind on, and
        a question held for a person is a connection with nothing queued and nobody at the keyboard. So the
        kernel drives this round trip itself, at the interval the manifest offers, and the client answers
        without counting anything.

        A client that said at its bind that it does not answer pings is never asked, and is judged the way
        it always was (:meth:`gone`): being old is not the same as being gone.
        """
        while not self._closed:
            await asyncio.sleep(self.manifest.ack_interval)
            if not self._pings or self._closed:
                continue
            self._ping_id += 1
            _ = self._channel.send(Wire.PING, Ping(id=self._ping_id))
            self._ponged.clear()
            try:
                _ = await asyncio.wait_for(self._ponged.wait(), self.manifest.dead_after)
            except TimeoutError:
                if not self._closed:
                    self._hang_up()
                return

    def _vanished(self) -> None:
        """What the end of those lanes means: the client stopped being there, so no answer is coming.

        It is the same statement as :meth:`close` and a different cause — the kernel did not decide this
        one. Every wait for an answer is refused, because nobody can give one: a question is given up on
        as one nobody was asked, a call with nothing made of it, and a read with the lane that carried it
        ended.

        In one process the two ends are one object, so the lanes end here only when :meth:`close` ends
        them; over a socket they end when the far end's stream does, and that is the whole difference.
        """
        if self._closed:
            return
        self._closed = True
        self._stop_the_clock()
        self._nobody_can_answer()

    def _nobody_can_answer(self) -> None:
        """End every wait whose answer can no longer arrive: the questions, the calls, and the reads.

        A call belongs here for the reason a question does, and its own deadline does not argue against
        it: that clock is for a client that is alive and silent — somebody reading a form — and a
        connection that has ended is neither. Once the channel is closed this end cannot receive a result
        at all (:meth:`completed` answers ``False``), so waiting on is waiting for something that cannot
        come, and the turn behind it waits too.
        """
        for waiting in tuple(self._waiting.values()):
            if not waiting.future.done():
                waiting.future.set_result(unanswered(waiting.question, by=By.NOBODY))
        self._waiting.clear()
        for call in tuple(self._running.values()):
            if not call.done():
                call.set_result(Returned(ok=False))
        self._running.clear()
        self._unanswered()

    def _unanswered(self) -> None:
        """Every read still waiting is one nobody will answer: the lane it was waiting on has ended."""
        for waiting in tuple(self._reads.values()):
            if not waiting.done():
                waiting.set_exception(Unanswered())
        self._reads.clear()

    async def _acknowledging(self) -> None:
        """Move the client's watermark into the lane that judges silence, and answer one claim."""
        async for ack in cast("AsyncIterator[Ack]", self._channel.read(Wire.ACK)):
            self._answer(ack)
            self._events.ack(ack)

    def _answer(self, ack: Ack) -> None:
        """Hand over what a client missed, for every tree its one claim names.

        A claim is a mark to read *from*, and it is answered once: every later ack on this connection is
        what it has rendered here, and answering those would send it what it is already holding. A mark
        about a tree this connection does not number answers nothing, because replaying a stranger's count
        would be replaying somebody else's words.
        """
        if not ack.resume or self._claimed:
            return
        self._claimed = True
        for mark in ack.marks:
            counted = self._claim(mark.workspace)
            if counted is None:
                continue
            for event in counted.since(mark.seq):
                self._events.emit(event)

    def _claim(self, workspace: str) -> Ledger | None:
        """The count one mark is about, or ``None`` when it names a tree this connection does not serve.

        A name that is empty is the tree this connection declared, and a connection that declared none is
        answered with the only tree there is — which is what a kernel serving one tree has always meant,
        and what a link made on its own is (it numbers its own events and keeps no table of trees). A
        kernel with several trees and no declaration is the one case with no answer to give: a count
        without a tree would be a guess at which log to replay.
        """
        name = workspace or self.bound
        if name:
            return self._ledgers.get(name)
        if len(self._ledgers) > 1:
            return None
        return next(iter(self._ledgers.values()), self._ledger)

    def _counted(self, workspace: str) -> Ledger:
        """Which count an event said here belongs to; the connection's own when nothing claims it.

        An event that names a tree this connection does not serve still gets a number: it was emitted by
        somebody, and a value with no number is one the client cannot ack.
        """
        return self._claim(workspace) or self._ledger

    async def _answering(self) -> None:
        """Give each arriving answer to the question waiting on it."""
        async for answer in cast("AsyncIterator[AnyAnswer]", self._channel.read(Wire.ANSWER)):
            self._take_answer(answer)

    async def _completing(self) -> None:
        """Give each arriving result to the call waiting on it."""
        async for returned in cast("AsyncIterator[Returned]", self._channel.read(Wire.RETURNED)):
            self._take_returned(returned)

    async def _readying(self) -> None:
        """Read what a client says about questions it has put to a person.

        The word is a clock and not a value: it belongs here, where the connection keeps what it is
        waiting on, and nowhere near the answer it precedes.
        """
        async for ready in cast("AsyncIterator[ReadyAsk]", self._channel.read(Wire.READY)):
            self._take_ready(ready)

    async def _attending(self) -> None:
        """Read what a client says about a person being here, oldest first.

        It is a clock again and not a value: the kernel owns the deadline, so a word about somebody
        sitting in front of a question stops or restarts it here, where the connection keeps what it is
        waiting on.
        """
        async for presence in cast("AsyncIterator[Presence]", self._channel.read(Wire.PRESENCE)):
            self._take_presence(presence)

    async def _replying(self) -> None:
        """Give each arriving answer to the read waiting on it.

        Started by the first question, because the two faces are not
        started the same way: ``start`` is what the *kernel* does with a connection it opened, and a
        client over a socket has one without ever calling it.
        """
        try:
            async for reply in cast("AsyncIterator[AnyReply]", self._channel.read(Wire.REPLY)):
                self._take_reply(reply)
        finally:
            self._unanswered()

    def _take_reply(self, reply: AnyReply) -> None:
        """Hand one answer to the read that asked, or drop it because that client gave up waiting."""
        waiting = self._reads.get(reply.id)
        if waiting is None or waiting.done():
            return
        del self._reads[reply.id]
        waiting.set_result(reply)

    def _take_answer(self, answer: AnyAnswer) -> None:
        """Hand one answer to its question, or drop it because that wait is over.

        A wrong kind is dropped: it leaves the question outstanding, so a client
        can see the refusal and answer the question it was actually asked.
        """
        waiting = self._waiting.get(answer.id)
        if waiting is None or waiting.future.done() or not isinstance(answer, waiting.admits):
            return
        del self._waiting[answer.id]
        waiting.future.set_result(answer)

    def _take_returned(self, returned: Returned) -> None:
        """Hand one result to its call, or drop it because the kernel stopped waiting for that one.

        A call the kernel gave up on is gone, and a late result is dropped: what was
        written when the deadline passed is the history, and a second answer would be a second one.
        """
        waiter = self._running.get(returned.id)
        if waiter is None or waiter.done():
            return
        del self._running[returned.id]
        waiter.set_result(returned)

    def _take_ready(self, ready: ReadyAsk) -> None:
        """Start one question's own clock, the first time a client says a person has been asked it.

        A question nothing is waiting on is dropped, and so is a second word about one already clocked:
        what this says is when the clock starts, so repeating it would be buying more time.
        """
        waiting = self._waiting.get(ready.id)
        if waiting is None or waiting.future.done() or waiting.asked_at is not None:
            return
        waiting.asked_at = asyncio.get_running_loop().time()
        self._clocks_changed()

    def _take_presence(self, presence: Presence) -> None:
        """Stop or restart one question's clock, because a client says a person is or is not here.

        One word buys :data:`HOLD_SECONDS` and never more: ``present`` true moves the end of the pause to
        five seconds from now, and says nothing further if the clock was already stopped, because the row
        a client shows must change only when the fact does. Nothing is held for a question with no clock —
        a wait that nobody has given a deadline is not one a pause can be subtracted from — and a
        question this connection is not waiting on any more is dropped where it arrives.
        """
        now = asyncio.get_running_loop().time()
        waiting = self._waiting.get(presence.id)
        if waiting is None or waiting.future.done() or waiting.asked_at is None:
            return
        if waiting.question.timeout is None and waiting.program is None:
            return
        if presence.present:
            was_held = waiting.held_since is not None
            if not was_held:
                waiting.held_since = now
            waiting.held_until = now + HOLD_SECONDS
            if waiting.program is not None:
                waiting.program.hold(presence.id, now=now, until=waiting.held_until)
            if not was_held and not self._closed:
                _ = self._channel.send(Wire.HELD, Held(id=presence.id, held=True, for_seconds=HOLD_SECONDS))
        elif waiting.held_since is not None:
            self._let_go(waiting, now=now)
            if not self._closed:
                _ = self._channel.send(Wire.HELD, Held(id=presence.id, held=False, why="the person left"))
        self._clocks_changed()

    # -- the two clocks ------------------------------------------------------------

    def _clocks_changed(self) -> None:
        """Recompute which deadline is nearest after any change, and nudge the task that waits for it.

        Two clocks, one task. A question's own clock runs from the moment a client said a person had
        been put to it; until then it is backlogged, and the connection's clock runs for the backlog —
        but only while nothing is being asked, because a backlog advances one question at a time.
        """
        asked = [waiting for waiting in self._waiting.values() if waiting.asked_at is not None]
        backlog = [waiting for waiting in self._waiting.values() if waiting.asked_at is None]
        if asked or not backlog:
            self._backlog_since = None
        elif self._backlog_since is None:
            self._backlog_since = asyncio.get_running_loop().time()
        if self._expiry is None and not self._closed:
            self._expiry = asyncio.get_running_loop().create_task(self._expiring())
        self._changed.set()

    async def _expiring(self) -> None:
        """Settle what the nearest clock has run out on, and nothing it has not.

        Every change to what is outstanding nudges this task (:meth:`_clocks_changed`); it sleeps until
        the nearest moment, settles whatever is due, and looks again. ``None`` from :meth:`_nearest` is
        "neither clock is running", which is a connection sleeping until something changes.
        """
        loop = asyncio.get_running_loop()
        try:
            while True:
                self._changed.clear()
                when = self._nearest()
                if when is None:
                    _ = await self._changed.wait()
                    continue
                delay = when - loop.time()
                if delay > 0:
                    try:
                        _ = await asyncio.wait_for(self._changed.wait(), delay)
                    except TimeoutError:
                        pass
                    else:
                        continue
                self._expire()
        finally:
            self._expiry = None

    def _nearest(self) -> float | None:
        """When the next of the two clocks runs out, or ``None`` while neither of them is running."""
        moments = [when for when in (_deadline(waiting) for waiting in self._waiting.values()) if when is not None]
        if self._backlog_since is not None and self._timeout is not None:
            moments.append(self._backlog_since + self._timeout)
        moments.extend(waiting.held_until for waiting in self._waiting.values() if waiting.held_until is not None)
        return min(moments) if moments else None

    def _expire(self) -> None:
        """Give up on what is due now: one question whose own clock ran out, or a whole backlog.

        The two are not one answer. A question that was put to a person and went unanswered is the
        silence its level said it was (:func:`~plyngent.wire.ask.unanswered` with
        :data:`~plyngent.wire.ask.By.TIMEOUT`), while a backlog nobody got to was never put to anybody,
        so it is ``nobody`` — which is never a yes, whatever the level.
        """
        now = asyncio.get_running_loop().time()
        self._resume_whats_over(now)
        for id_, waiting in tuple(self._waiting.items()):
            when = _deadline(waiting)
            if when is None or now < when:
                continue
            del self._waiting[id_]
            self._settle(waiting, unanswered(waiting.question))
        if self._backlog_since is not None and self._timeout is not None and now >= self._backlog_since + self._timeout:
            for id_, waiting in tuple(self._waiting.items()):
                if waiting.asked_at is None:
                    del self._waiting[id_]
                    self._settle(waiting, unanswered(waiting.question, by=By.NOBODY))
        self._clocks_changed()

    def _resume_whats_over(self, now: float) -> None:
        """Start the clock again on every question whose pause has run out, and say so.

        The pause is a fixed five seconds and it never adds up, so a clock whose pause ended here simply
        goes on counting: what the person spent stopped is added to the deadline, and the client is told,
        because the row it is showing has been saying the wait was not being counted down.
        """
        for id_, waiting in tuple(self._waiting.items()):
            if waiting.held_until is None or now < waiting.held_until:
                continue
            self._let_go(waiting, now=waiting.held_until)
            if not self._closed:
                _ = self._channel.send(
                    Wire.HELD, Held(id=id_, held=False, why="nobody said anybody was here for five seconds")
                )

    def _let_go(self, waiting: _Waiting, *, now: float) -> None:
        """End one hold for good: its length is added to the deadline, and the clock counts again."""
        if waiting.held_since is not None:
            if waiting.program is not None:
                waiting.program.hold(waiting.question.id, now=now, until=None)
            waiting.held_total += max(0.0, now - waiting.held_since)
        waiting.held_since = None
        waiting.held_until = None

    def _settle(self, waiting: _Waiting, answer: AnyAnswer) -> None:
        """Hand one answer to a wait that is still there, and take its row down on the client.

        A wait already settled is answered once, and nothing is said twice. The client is told only about
        a question that had reached a person (:attr:`_Waiting.asked_at`): one still in the backlog has no
        row to take down, and a connection that is closing takes its own rows with it.

        This is the one place a question ends without the client having answered it, so it is the one
        place that notice can come from. A client that has already answered — the two ends race by a few
        milliseconds — drops the notice, because the id it names is no longer waiting.
        """
        if waiting.future.done():
            return
        waiting.future.set_result(answer)
        if waiting.asked_at is not None and not self._closed:
            _ = self._channel.send(Wire.SETTLED, Settled(id=waiting.question.id, by=answer.by))

    def _stop_the_clock(self) -> None:
        """Take the deadline task down: this connection is over, so nothing is left to give up on."""
        if self._expiry is not None:
            _ = self._expiry.cancel()
            self._expiry = None

    # -- the kernel's face ---------------------------------------------------------

    def emit(self, event: AnyEvent) -> None:
        """Say something outward without waiting for anyone to see it."""
        if self._closed:
            return
        self._events.emit(self._counted(event.workspace).next(event))
        if self.gone():
            self._hang_up()

    def _now(self) -> float:
        """What this connection's clock reads, which is the loop's: no second clock is kept here."""
        return asyncio.get_running_loop().time()

    def gone(self) -> bool:
        """Whether the client is presumed gone, which is one judgement and one place.

        A client that answers pings is judged by them and by nothing else: its backlog may be long and its
        drawing slow while it is perfectly there, and an ack says "keeping up". One that
        said at its bind that it does not answer them keeps the rule this build had before them — behind,
        and quiet for longer than the budget allows.
        """
        if not self._pings:
            return self._events.silent()
        return self._now() - self._heard_pong > self.manifest.dead_after

    def bindings(self) -> AsyncIterator[Bind]:
        """Read what a client says it is, once per declaration — the lane is not dropped on close.

        The first of these is the one a kernel needs before it serves anything; a later one is the same
        client saying the same thing again, and the only part of it that can change is which tree it means
        by a name it does not fill in.
        """
        return cast("AsyncIterator[Bind]", self._channel.read(Wire.BIND))

    async def declared(self) -> Bind | None:
        """Read the one value a client owes before it may be served, or ``None`` when it never came.

        Read from the lane, for the reason every other arrival here is read
        where it arrives: in one process the two faces are one object, so a value this side stored when
        the other side sent it would be a shortcut past the lane that no socket can honour.

        The lane is not dropped on close the way a question is, because it is not something the kernel
        waits on after it has been read: a declaration arrives at the head of the stream or it does not
        arrive at all.

        What the client says about pings is kept here, because this is the one read of that declaration:
        the heartbeat that rests on it (:meth:`_heartbeat`) starts asking after this returns.
        """
        async for declared in self.bindings():
            self._pings = declared.pings
            self._heard_pong = self._now()
            return declared
        return None

    async def ask(self, ask: AnyAsk) -> AnyAnswer:
        """Ask somebody outside, and wait for that one answer — or for the deadline.

        An ``id`` of ``0`` means "name this one for me": only the connection can promise uniqueness,
        so leaving it empty is how a caller that does not own a counter still asks. An answer that
        arrives before the wait is armed is not lost, because the waiter exists before the question
        is handed over.

        Two things are resolved here and nowhere else: how long this question gets
        (:meth:`_patience`, from its level and from the caller's own number) and what it answers if
        that moment arrives unanswered (the caller's word where it gave one, and the level's
        :data:`~plyngent.wire.ask.SILENCE` where it did not). Both travel *with* the question, so the
        client counts down to the same moment the kernel does and can say what silence will mean.

        That clock starts when the client says the question reached a person (:meth:`ready`), because
        only that end can see one. Until then the question is *backlogged*, and this connection's own
        clock covers a backlog as a whole (:meth:`_expiring`); a backlog that runs out is
        :data:`~plyngent.wire.ask.By.NOBODY`, since nobody was asked. This is why the wait is a plain
        ``await``: there is one task per connection that reads both clocks, and a second one here
        would be a second opinion about the same moment.

        The answer is of the kind the question admits (:func:`~plyngent.wire.ask.answer_kind`); a
        wrong kind is refused at :meth:`answer` and leaves this wait running. Nobody answering is two
        answers, and :func:`~plyngent.wire.ask.unanswered` names both: a deadline settles the question
        as it said it would, and a connection that closed is never a yes.
        """
        if self._closed:
            return unanswered(ask, by=By.NOBODY)
        id_ = ask.id or self._next_id
        self._next_id = max(self._next_id, id_) + 1
        patience = self._patience(ask)
        falls_back = SILENCE[ask.severity] if ask.timeout_default is None else ask.timeout_default
        if ask.id != id_ or ask.timeout != patience or ask.timeout_default != falls_back:
            ask = replace(ask, id=id_, timeout=patience, timeout_default=falls_back)
        waiter: asyncio.Future[AnyAnswer] = asyncio.get_running_loop().create_future()
        waiting = _Waiting(question=ask, future=waiter, program=script.current.get())
        self._waiting[id_] = waiting
        self._clocks_changed()
        _ = self._channel.send(Wire.QUESTION, ask)
        try:
            return await waiter
        finally:
            self._let_go(waiting, now=asyncio.get_running_loop().time())
            _ = self._waiting.pop(id_, None)
            self._clocks_changed()

    def _patience(self, ask: AnyAsk) -> float | None:
        """How long this question waits: its level's grade, and never more than the caller asked.

        ``None`` anywhere means no clock, and that is the ordinary answer: a level with no grade and a
        caller with no number both leave the question waiting for a person, and a person is worth
        waiting for. A caller may ask for less than its level's grade, because a tool that promised to
        wait a minute means a minute; asking for more is not shortening a question, and it is not
        honoured.

        A clock is only worth setting on a question that has an answer for it to take, so this is where
        that is checked (:meth:`~plyngent.wire.ask.Ask.settles_when_silent`). The one question allowed
        to carry a clock without such an answer is a wait that writes its own deadline into the
        sentence a person reads: the words are its product, and reading how long there is to answer is
        the whole of what it asks.
        """
        ceiling = self._grades.patience(ask.severity)
        patience = ceiling if ask.timeout is None else ask.timeout if ceiling is None else min(ask.timeout, ceiling)
        if patience is not None and not ask.settles_when_silent() and not _says_its_deadline(ask, patience):
            msg = f"a {type(ask).__name__} that silence cannot answer may not carry a clock: {ask.prompt!r}"
            raise AssertionError(msg)
        return patience

    def commands(self) -> AsyncIterator[AnyCommand]:
        """Read what the client asked for, oldest first, until the connection ends."""
        return cast("AsyncIterator[AnyCommand]", self._channel.read(Wire.COMMAND))

    def queries(self) -> AsyncIterator[AnyQuery]:
        """Read what the client asked to be told, oldest first — one answer owed per query."""
        return cast("AsyncIterator[AnyQuery]", self._channel.read(Wire.QUERY))

    def replied(self, reply: AnyReply) -> bool:
        """Answer the query whose number it carries; ``False`` when nothing is waiting or the lane is gone.

        Answering is one value on the reply lane and no table: which read it belongs to is the number,
        and the client's own reader is where that is settled (:meth:`_take_reply`). Nothing here is kept
        about a query the kernel has answered.
        """
        return self._channel.send(Wire.REPLY, reply)

    async def invoke(self, invocation: Invocation) -> Returned:
        """Ask the client to run one of its tools, and wait for that one answer — or for the deadline.

        Nobody answering is ``Returned(ok=False)`` and nothing more: this side cannot tell a client
        that is gone from one that is slow, and which of the two it was changes nothing about what the
        caller owes its history — an unanswered call is a failure either way.

        The deadline is ``call_timeout`` and not the connection's backlog clock: a call is a person in
        front of a form, and a form half filled in is somebody thinking rather than a client that is
        behind. ``None`` is no clock at all, which is what a run with nobody watching says.

        That clock is for a connection that is alive and silent. One that has ended releases the call at
        once (:meth:`_nobody_can_answer`), because no result can reach this end any more: waiting on would
        be a turn held for an answer the closed channel has already made impossible.

        A call the clock ended is also *said* to the client (:data:`Wire.CALL_SETTLED`), which is the one
        thing a question's silence never needed to be told twice about: a question's row is one line a
        person is reading, and a call's is a form they may be halfway through. The lane is sent only when
        the deadline is what ended the wait — a call this connection closed under has no client to tell.
        """
        if self._closed:
            return Returned(ok=False)
        id_ = invocation.id or self._next_id
        self._next_id = max(self._next_id, id_) + 1
        if invocation.id != id_:
            invocation = replace(invocation, id=id_)
        waiter: asyncio.Future[Returned] = asyncio.get_running_loop().create_future()
        self._running[id_] = waiter
        _ = self._channel.send(Wire.INVOCATION, invocation)
        try:
            return await asyncio.wait_for(waiter, self._call_timeout)
        except TimeoutError:
            if not self._closed:
                _ = self._channel.send(Wire.CALL_SETTLED, CallSettled(id=id_))
            return Returned(ok=False)
        finally:
            _ = self._running.pop(id_, None)

    # -- the client's face ---------------------------------------------------------

    def submit(self, command: AnyCommand) -> int:
        """Hand a command over, and answer with the number it was given; ``0`` when the connection is gone.

        The number is the link's and not the caller's, exactly as a read's is: it is what pairs the command
        with the answer only its sender is told (:class:`plyngent.wire.event.Answer`), and a caller that
        could choose one could answer somebody else's command. A command that arrived with one keeps it.

        The return is still not a receipt: the number says which answer to watch for, and never whether
        the kernel agreed. What it made of the command arrives as an event like everything else.
        """
        if self._closed:
            return 0
        number = command.id or self._next_id
        self._next_id = max(self._next_id, number) + 1
        if command.id != number:
            command = replace(command, id=number)
        return number if self._channel.send(Wire.COMMAND, command) else 0

    def bind(self, bind: Bind) -> bool:
        """Say which version of the contract this client speaks, and say it before anything else.

        Handed over, because the number is a claim about *this* client, and the two
        ends are entitled to different opinions about it — a kernel that does not speak it stops serving
        the connection, and this side learns that the way it learns every other departure: its lanes end.
        """
        return self._channel.send(Wire.BIND, bind)

    def pong(self, id_: int) -> bool:
        """Answer the kernel's ping, repeating its number; ``False`` when the connection is gone.

        Handed over, because the round trip is the kernel's: the client counts nothing and decides nothing,
        so the only thing it can get wrong is not answering.
        """
        return self._channel.send(Wire.PONG, Pong(id=id_))

    def pings(self) -> AsyncIterator[Ping]:
        """Read the kernel asking whether this client is still there."""
        return cast("AsyncIterator[Ping]", self._channel.read(Wire.PING))

    def ack(self, ack: Ack) -> None:
        """Say how far this client has rendered: the resume point and the heartbeat, one mark per tree.

        Handed over: the watermark is the kernel's own count, and it moves when the
        lane that judges silence reads it (:meth:`_acknowledging`).
        """
        _ = self._channel.send(Wire.ACK, ack)

    def answer(self, answer: AnyAnswer) -> bool:
        """Hand an answer over; ``False`` when this connection is already gone.

        Whether anybody was still waiting for that id is not this method's answer any more, and cannot
        be: the wait is on the other end of a socket. What a stale answer does is decided where every
        arriving answer is decided (:meth:`_take_answer`), and what it does is nothing.
        """
        return self._channel.send(Wire.ANSWER, answer)

    def ready(self, id_: int) -> bool:
        """Say that one question has reached the person it was put to; ``False`` when the connection is gone.

        The clock a question's deadline is counted from starts here (:meth:`_take_ready`), so a client
        says it once per question, in the order it puts them to somebody. Saying it twice starts
        nothing, and an id nobody is waiting on is dropped where it arrives.
        """
        return self._channel.send(Wire.READY, ReadyAsk(id=id_))

    def presence(self, id_: int, *, present: bool = True) -> bool:
        """Say whether a person is here, with question ``id_`` in front of them; ``False`` when gone.

        One word stops that question's clock for :data:`HOLD_SECONDS` and a false one starts it again.
        Saying it while the clock is already stopped only moves the end of the pause, so a client that
        wants a longer pause says so again.
        """
        return self._channel.send(Wire.PRESENCE, Presence(id=id_, present=present))

    def held(self) -> AsyncIterator[Held]:
        """Read which questions had their clock stopped or started again, oldest first.

        The other half of :meth:`presence`: the row a person is looking at says whether the wait is
        being counted down, and the lane is its own for the same reason :data:`Wire.SETTLED` has one.
        """
        return cast("AsyncIterator[Held]", self._channel.read(Wire.HELD))

    def events(self) -> AsyncIterator[AnyEvent]:
        """Read what the kernel says, in emission order, until it closes the lane."""
        return self._events.reader()

    def questions(self) -> AsyncIterator[AnyAsk]:
        """Read what the kernel is waiting on, oldest first — the lane that is never folded."""
        return cast("AsyncIterator[AnyAsk]", self._channel.read(Wire.QUESTION))

    def settled(self) -> AsyncIterator[Settled]:
        """Read what the kernel has stopped waiting for, oldest first.

        The other half of :meth:`ready`: a question the kernel's own clock ended is one no person has to
        answer any more, and a client holding its row on a screen has to take it down. The lane is its own
        because a value folded into an event batch would leave that row standing.
        """
        return cast("AsyncIterator[Settled]", self._channel.read(Wire.SETTLED))

    def invocations(self) -> AsyncIterator[Invocation]:
        """Read what the kernel wants this client to run, oldest first — the same lane as questions."""
        return cast("AsyncIterator[Invocation]", self._channel.read(Wire.INVOCATION))

    def call_settlements(self) -> AsyncIterator[CallSettled]:
        """Read which calls the kernel has stopped waiting for, oldest first.

        The other half of :meth:`invoke`: a call its own clock ended is one nobody has to finish, and the
        client is the only end that can take the form down.
        """
        return cast("AsyncIterator[CallSettled]", self._channel.read(Wire.CALL_SETTLED))

    async def query(self, query: AnyQuery) -> AnyReply:
        """Ask the kernel to tell this client something, and wait for that one answer.

        The reply lane is read by a task this starts: a client over a
        socket holds a link nobody called ``start`` on, and a question that opened its own reader is a
        question that cannot be forgotten. A connection that ends with one out raises
        :class:`~plyngent.wire.query.Unanswered`; an answer that will not come is not waited for.
        """
        if self._closed:
            raise Unanswered
        if self._watching is None:
            self._watching = asyncio.get_running_loop().create_task(self._replying())
        number = self._next_id
        self._next_id += 1
        answered: asyncio.Future[AnyReply] = asyncio.get_running_loop().create_future()
        self._reads[number] = answered
        if not self._channel.send(Wire.QUERY, replace(query, id=number)):
            del self._reads[number]
            raise Unanswered
        try:
            return await answered
        finally:
            _ = self._reads.pop(number, None)

    async def trajectory(self, session: str) -> tuple[Entry, ...]:
        """Read one conversation's rows, in the order they were written.

        One question and one answer, so this is :meth:`query` with a shape: the
        reply a kernel sends for a ``Trajectory`` is a ``Forest`` and by nothing else, which is the rule
        every read keeps. A kernel that answers a kind this client has no value for is not a conversation
        to guess at, so what arrives is read only when it is one.
        """
        answer = await self.query(Trajectory(session=session))
        return answer.entries if isinstance(answer, Forest) else ()

    async def turns(self, session: str) -> tuple[LiveTurn, ...]:
        """Which turns of this conversation are running, oldest first — an empty tuple when none is.

        A snapshot: what a client does with "still running" is its own business, and the
        kernel's job is only to answer the question that was put. Asking again is a second read, which is
        why this is a method on the link.
        """
        answer = await self.query(Turns(session=session))
        return answer.turns if isinstance(answer, LiveTurns) else ()

    def completed(self, returned: Returned) -> bool:
        """Hand what one of this client's tools came back with over; ``False`` when the connection is gone.

        A call the kernel stopped waiting for is not an error here either: the result is dropped where
        every arriving result is handled (:meth:`_take_returned`), because the deadline that ended the
        wait is what wrote the history.
        """
        return self._channel.send(Wire.RETURNED, returned)

    @property
    def acked(self) -> int:
        """How far this client last said it had rendered: the furthest of the marks it gave."""
        return self._events.acked

    async def finished(self) -> None:
        """Wait until what this end said has gone out and the stream is closed.

        After :meth:`close`, and it is what a process that is leaving owes the last thing it said — a
        goodbye is a value on a lane, and a socket still has it in a buffer at that point. One process
        answers at once, because there is no buffer to empty.
        """
        await self._channel.flushed()

    @property
    def dead(self) -> bool:
        """Whether this connection was dropped because the client fell silent while behind."""
        return self._dead

    def close(self) -> None:
        """End the connection: the lanes stop, and every wait still in flight is ended with them.

        A question that is still queued is dropped, because nobody could act on the answer: the turn that
        asked it is not waiting for it any more. A call in flight is the same fact and not an exception —
        the channel it would have answered on is closed here, so what a call's own deadline would
        eventually produce is produced now (:meth:`_nobody_can_answer`).
        """
        if self._closed:
            return
        self._closed = True
        if self._pump is not None:
            _ = self._pump.cancel()
            self._pump = None
        self._stop_the_clock()
        if self._beat is not None:
            _ = self._beat.cancel()
            self._beat = None
        # A question that is still waiting is dropped, so the two lanes that
        # carry one are emptied before they are ended; the command lane is only ended, because what a
        # client already said is still the kernel's to read.
        self._channel.drop(Wire.QUESTION)
        self._channel.drop(Wire.PING)
        self._channel.drop(Wire.SETTLED)
        self._channel.drop(Wire.INVOCATION)
        self._channel.close()
        self._nobody_can_answer()

    # -- being gone ----------------------------------------------------------------

    def _hang_up(self) -> None:
        """Drop a connection whose client is presumed gone, keeping everything that is not the client's.

        What dies with the connection is the connection: the client's questions are refused (nobody
        can answer them now) and no further traffic is accepted. Turns, sessions and PTYs are not
        touched — they belong to the host and the session, and a client vanishing is not a verdict on
        work in progress (c, ).
        """
        self._dead = True
        self.close()
