"""The connection, as the two parties to it see it.

One object, two faces, and the difference between them is which verbs it has. A client writes
commands, reads events, answers questions and says how far it has rendered; the kernel emits events,
reads commands, and asks a person something. Neither face can be used for the other's purpose, and
the type is what enforces that, with no runtime check: whoever holds a :class:`KernelLink` cannot
call ``emit``, and whoever holds a :class:`KernelSide` cannot call ``submit``.

Why two protocols: a direction read from the wrong end is a bug
that still works in one process. ``rx`` / ``tx`` are names relative to a viewpoint, so a value shared
by both sides would need a second value derived from it — and a ``flip()`` written backwards still
sends and receives inside one process, so no test would go red. Here the direction lives in the type
of the variable each side holds, which nothing can get wrong silently.

One process satisfies both at once (that is what an in-process transport *is*), so ``isinstance``
tells you nothing: every reader of a connection can tick both boxes. The check that matters is the
static type of the value in hand.

What is deliberately *not* here: the read methods (``artifact`` / ``pty`` / ``status``). They belong on
the link: a command changes the world, a link method reads it.
:meth:`KernelLink.query` is the lane they travel on, which arrived with the first of them: ``grants``,
then :meth:`KernelLink.trajectory`. Each still waits for the store behind it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from plyngent.wire.ask import AnyAnswer, AnyAsk, CallSettled, Held, Invocation, Returned, Settled
    from plyngent.wire.bind import Bind
    from plyngent.wire.command import AnyCommand
    from plyngent.wire.event import AnyEvent, Entry
    from plyngent.wire.flow import Ack, Ping
    from plyngent.wire.manifest import KernelManifest
    from plyngent.wire.query import AnyQuery, AnyReply, LiveTurn


class KernelLink(Protocol):
    """What a client holds: one connection, and no way to speak as the kernel.

    ``manifest`` is filled before the value is handed over, so reading what the kernel is needs no
    handshake call: whichever transport knows how to ask for it (a socket, a pipe) does so once, at
    connect, and the client reads the same field either way. What the kernel learns about the
    client is the other direction and *is* a call — :meth:`bind` — because it is a value somebody has to
    send: a connection that skipped it is one no kernel serves.
    """

    manifest: KernelManifest

    def bind(self, bind: Bind) -> bool:
        """Say which version of the contract this client speaks and which tree it means, first of all.

        One value, once: a kernel is entitled to refuse a connection it cannot read, so a client whose
        version a kernel does not speak must be able to say so without having sent a command. ``False``
        is the connection already being gone, and it is not a receipt for the version.
        """
        ...

    def submit(self, command: AnyCommand) -> int:
        """Hand a command over, and answer with the number it was given; ``0`` when the connection is gone.

        Not a receipt: the number says which answer to watch for, never whether the kernel agreed. What
        the kernel makes of it arrives as an event, and the events that are about one command carry that
        number (:class:`plyngent.wire.event.Answer`). A command that arrives with a number on it keeps it,
        which is how a frontend that keeps its own count is not overruled by this one.
        """
        ...

    def ack(self, ack: Ack) -> None:
        """Say how far this client has rendered: the resume point and the heartbeat, one mark per tree."""

    def pong(self, id_: int) -> bool:
        """Answer the kernel's ping, repeating its number; ``False`` when the connection is gone.

        Answered from wherever the client's transport reads, and never from its drawing: a client busy
        in one long frame is alive, and a pong that waited behind that frame would say otherwise.
        """
        ...

    def pings(self) -> AsyncIterator[Ping]:
        """Read the kernel asking whether this client is still there."""
        ...

    def answer(self, answer: AnyAnswer) -> bool:
        """Deliver an answer; ``False`` when nobody was waiting for that id, or the kind is wrong.

        An answer of another kind than the question admits is not an answer and does not end the
        wait: the question is still outstanding, and its deadline still applies.
        """
        ...

    def ready(self, id_: int) -> bool:
        """Say that question ``id_`` has reached the person it was put to; ``False`` when the connection is gone.

        The client is the only end that can see a person, so it is the only end that can start a
        question's clock: a question is backlogged until this arrives, and the kernel's own clock covers
        a backlog as a whole. Saying it twice is not a second start, and an id nobody is waiting on is
        dropped.
        """
        ...

    def completed(self, returned: Returned) -> bool:
        """Deliver what one of this client's tools came back with; ``False`` when that call is over.

        A call is over when the kernel stopped waiting for it — its deadline passed, or the turn that
        made it went away — and a late answer then changes nothing: the result is already written.
        """
        ...

    def events(self) -> AsyncIterator[AnyEvent]:
        """Read what the kernel says, in emission order, until it closes the lane."""
        ...

    def questions(self) -> AsyncIterator[AnyAsk]:
        """Read what the kernel is waiting on, oldest first — the lane that is never folded."""
        ...

    def held(self) -> AsyncIterator[Held]:
        """Read which questions the kernel stopped or started the clock of, oldest first.

        A client says when a person is here (:meth:`presence`), and this is the kernel's answer: whether
        the wait is being counted down right now, and how long one word bought. A row that shows the
        second number needs the kernel to have said it, so nothing here is the client's to invent.
        """
        ...

    def presence(self, id_: int, *, present: bool = True) -> bool:
        """Say whether a person is here, with question ``id_`` in front of them; ``False`` when gone."""
        ...

    def settled(self) -> AsyncIterator[Settled]:
        """Read which questions the kernel has stopped waiting for, oldest first.

        The other half of :meth:`ready`. A question the kernel's own clock ended is one no person has to
        answer any more, and a client holding its row on a screen takes it down. Losing this value leaves a
        prompt standing for an answer to a wait that is over, which is why it does not travel folded.
        """
        ...

    def invocations(self) -> AsyncIterator[Invocation]:
        """Read what the kernel wants this client to run, oldest first — the same lane as questions."""
        ...

    def call_settlements(self) -> AsyncIterator[CallSettled]:
        """Read which calls the kernel has stopped waiting for, oldest first.

        The other half of :meth:`invocations`, and the same argument as :meth:`settled`: a call the kernel
        gave up on is a form nobody has to finish, and the client is the only end that can take it down.
        """
        ...

    async def query(self, query: AnyQuery) -> AnyReply:
        """Ask the kernel to tell this client something, and wait for that one answer.

        A read: nothing changes, the answer is of the kind the query names, and
        the number that pairs the two is this connection's own (an ``id`` of ``0`` means "name this one
        for me"). A connection that ended while a query was out answers with what it has — which is
        nothing, so the wait ends in an error the caller can see.
        """
        ...

    async def trajectory(self, session: str) -> tuple[Entry, ...]:
        """Read one conversation's rows, in the order they were written.

        A method, answering a *value*: the entries, with the parent each
        one continues, so a client that wants the branches has them without a second question. A session
        this kernel is not serving answers nothing, which is the truth about a conversation that was
        never opened.
        """
        ...

    async def turns(self, session: str) -> tuple[LiveTurn, ...]:
        """Which turns of this conversation are running, oldest first — empty when none is.

        A snapshot, for the reason it is a read at all: the kernel answers what it is
        doing now, and a client that wants to be told when that changes asks again after the next event. What a turn is
        *doing* is deliberately absent — a sentence about the middle of a turn goes
        stale between the write and the read, and the address plus the kind is what a reader can act on.
        """
        ...

    def close(self) -> None:
        """End this end of the connection. Idempotent, and what is queued stays readable.

        A client says goodbye before closing by sending a ``Cancel`` with
        :attr:`~plyngent.wire.scope.CancelReason.CLIENT_GONE`, because the kernel cannot tell
        "left" from "slow".
        """

    async def finished(self) -> None:
        """Wait until what this end said has gone out and the stream is closed.

        What a process does on its way out, after :meth:`close`: saying goodbye is a value on a lane, and
        a program that closed the connection and returned would leave the last thing it said unsent. A
        client in one process has nothing to wait for, so there it answers at once.
        """
        ...


class KernelSide(Protocol):
    """What the kernel holds: the same connection, with the verbs the kernel is allowed.

    The kernel cannot read the client's events or write its commands, which is the whole point: the
    only way to be a client is to be given a client's value.

    ``manifest`` is here as well as on the client's face, and it is one value: what a kernel advertised
    and what it is willing to honour have to be the same document, or a capability in a handshake would
    be a promise nothing keeps.
    """

    manifest: KernelManifest

    bound: str
    """The tree a value that names none means — what the client declared on its first frame, and what a
    later declaration may move. Empty is "no default tree", which a kernel may serve and a client is
    entitled to leave unset.
    """

    async def declared(self) -> Bind | None:
        """Read the one value a client owes before it may be served, or ``None`` if it never came.

        This is the kernel's half of :meth:`KernelLink.bind`, and it is read once: what a client is does
        not change while a connection lives, and a second declaration would be a second opinion about
        the same thing. ``None`` is the client leaving without saying anything, which a kernel answers
        the way it answers a version it does not speak — by not serving the connection.
        """
        ...

    def emit(self, event: AnyEvent) -> None:
        """Say something outward without waiting for anyone to see it."""

    def bindings(self) -> AsyncIterator[Bind]:
        """Read what the client declares itself to be, once per declaration.

        The first is the value a kernel reads before it serves anything; a later one is the same client
        saying it again, and the only part that can move is which tree it means by a name it leaves
        empty. A client that says nothing is one no kernel serves.
        """
        ...

    async def ask(self, ask: AnyAsk) -> AnyAnswer:
        """Ask somebody outside, and wait for that one answer — or for the deadline.

        An ``id`` of ``0`` means "name this one for me": only the connection can promise uniqueness
        within its own life. ``timeout`` on the question is how long *it* gets, and ``None`` is no
        deadline at all; the connection resolves that number with its level's grade before the
        question is sent, so both sides are counting down to the same moment. The answer is of the kind
        the question admits (:func:`plyngent.wire.ask.answer_kind`); a question nobody answered answers
        as :func:`plyngent.wire.ask.unanswered` says.
        """
        ...

    async def invoke(self, invocation: Invocation) -> Returned:
        """Ask the client to run one of its own tools, and wait for what came of it — or the deadline.

        The same deadline a question has, and the same "``0`` names this one for me". Nobody answering
        is not answered here: what a lost call means is the caller's decision, because "the client is
        gone" and "the client is slow" look the same from this side.
        """
        ...

    def commands(self) -> AsyncIterator[AnyCommand]:
        """Read what the client asked for, oldest first, until the connection ends."""
        ...

    def queries(self) -> AsyncIterator[AnyQuery]:
        """Read what the client asked to be told, oldest first — one answer owed per query."""
        ...

    def replied(self, reply: AnyReply) -> bool:
        """Answer the query whose number it carries; ``False`` when nothing is waiting for that one.

        Nothing waiting is not a failure here: a client that went away, or one that gave up, has no
        future to fill, and a kernel that raised over it would be reporting the client's departure as
        its own mistake.
        """
        ...

    def close(self) -> None:
        """End this end of the connection: the lanes stop, and questions in flight are refused."""

    @property
    def dead(self) -> bool:
        """Whether this connection was dropped because the client fell silent while behind.

        Only the kernel decides this (it owns the clock and the watermarks); a client learns the
        same fact by its event lane ending.
        """
        ...
