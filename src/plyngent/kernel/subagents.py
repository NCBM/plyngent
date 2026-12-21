"""How many subagents one conversation may have open, and when opening another needs consent.

Two numbers count the same thing at two distances. A conversation that hands work to the same few
children keeps four open and opens four; one whose model opens a child per question has a count that
climbs while the open number stays where it is, and that is the count worth putting to a person. So
``quota`` is a ceiling nothing passes, and ``open_quota`` is where the ordinary question stops being
enough. A person can grant another batch at `DANGER`. A zero batch requires consent for each child.

**Refused, never queued**, for the reason :mod:`plyngent.kernel.running` refuses a turn past its limit: a queued
child is work the parent believes it has started, and the answer to "how many are open" would be a lie
about what is being done.

A place is taken *before* the child is prepared, and preparing one asks a person a question that is
answered later. Two opens that both read "four open" and both went on to ask would make the ceiling a
number nobody holds, so the count moves at the intention and gives the place back when the child never
comes to exist.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, final

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from plyngent.kernel.model import AnyMessage

DEFAULT_QUOTA = 4
"""How many subagents one conversation may have open at once, unless `[subagents] quota` says otherwise.

Four is what a person can watch at once, and few enough that one conversation is not asking for a dozen
model requests at the same instant.
"""

DOUBLED = 2
"""What ``open_quota`` is when a file states only the other number."""


class NoRoom(Exception):  # noqa: N818 — a refusal
    """A subagent was not started because this conversation has as many open as it may.

    ``limit`` travels on the exception because the refusal says both the number asked for and the number
    this conversation will hold: a model told only "no" cannot tell a full conversation from a broken one.
    """

    limit: int

    def __init__(self, limit: int) -> None:
        super().__init__(f"this conversation is already holding {limit} subagents, which is the limit")
        self.limit = limit


class Escalation(Exception):  # noqa: N818 — a refusal
    """The parent has no consent for another opening."""

    opened: int
    openings: int

    def __init__(self, opened: int, openings: int) -> None:
        super().__init__(
            f"subagent opening denied at {opened} used, {openings} allowed by open_quota and approved batches"
        )
        self.opened = opened
        self.openings = openings


@final
@dataclass(frozen=True, slots=True)
class Quota:
    """``[subagents]`` as the two numbers one conversation is counted against.

    ``open_quota`` of ``None`` is "the file said only the first number", and the second is twice it. A
    stated ``0`` is a real answer: every child costs a question at `DANGER` from the first one, which is
    what a conversation nobody wants left alone with itself asks for. ``quota`` of ``0`` is the other
    extreme, and it is the one that means no child at all.
    """

    quota: int = DEFAULT_QUOTA
    open_quota: int | None = None

    def __post_init__(self) -> None:
        if self.quota < 0:
            msg = f"a conversation that may hold {self.quota} subagents holds none"
            raise ValueError(msg)
        if self.open_quota is not None and self.open_quota < 0:
            msg = f"open_quota {self.open_quota} is a count, so it cannot be negative"
            raise ValueError(msg)

    @property
    def openings(self) -> int:
        """The initial allowance and the size of each additional batch."""
        return self.quota * DOUBLED if self.open_quota is None else self.open_quota


class Room(StrEnum):
    """What one more child costs the conversation that opens it.

    ``ORDINARY`` is the question the delegation itself asks. ``ESCALATED`` is the same question at
    `DANGER`: past ``open_quota`` the thing being agreed to is a conversation that keeps making more
    children, and that is heavier than one more child of a plan already agreed to.
    """

    ORDINARY = "ordinary"
    ESCALATED = "escalated"


@final
class Slot:
    """One place taken for one child, held from the intention until the child runs or is given back.

    Kept, the place becomes the child's and is handed back when the child ends. Dropped, the place goes
    back at once and the opening is not counted — a refused, refused-by-a-person, or unbuildable child
    never happened, and counting it would make the ceiling a number about attempts.
    """

    __slots__ = ("_done", "_tally", "cost")

    def __init__(self, tally: Tally, cost: Room) -> None:
        self._tally = tally
        self._done = False
        self.cost = cost
        """What this one child's question is asked at, decided where the place was taken."""

    def keep(self) -> None:
        """Make the place this child's: it stands until the child ends."""
        if self._done:
            msg = "this place was already settled"
            raise RuntimeError(msg)
        self._done = True
        self._tally.kept()

    def drop(self) -> None:
        """Give the place back because no child was made: nothing is counted."""
        if self._done:
            msg = "this place was already settled"
            raise RuntimeError(msg)
        self._done = True
        self._tally.dropped()


@final
class Tally:
    """One parent conversation's children, counted: how many stand open, and how many opened since startup.

    One value per conversation, held where the conversation is served, because a count is a fact about
    that conversation and about nothing else: two parents each have the quota, and a child never has one
    at all — it is not given the tool that opens.
    """

    __slots__ = ("_allowance", "_denials", "_gate", "_open", "_opened", "_placing", "_quota")

    def __init__(self, quota: Quota) -> None:
        self._quota = quota
        self._allowance = quota.openings
        self._gate = asyncio.Lock()
        self._denials = 0
        self._open = 0
        self._opened = 0
        self._placing = 0

    @property
    def quota(self) -> Quota:
        """The two numbers this conversation is counted against."""
        return self._quota

    @property
    def open(self) -> int:
        """How many children stand open now, counting the ones being prepared."""
        return self._open

    @property
    def opened(self) -> int:
        """Successful openings since kernel startup count towards ``open_quota``."""
        return self._opened

    @property
    def full(self) -> bool:
        """Whether one more child would be refused."""
        return self._open >= self._quota.quota

    @property
    def preparing(self) -> int:
        """How many children are being made right now: places taken that are neither kept nor given back."""
        return self._placing

    async def authorize(self, request: OpenRequest) -> None:
        """Count reservations ahead of this call. Later callers share a pending batch decision."""
        demand = self._opened + self._placing
        batch = self._quota.openings
        denials = self._denials
        async with self._gate:
            if batch and min(demand, self._opened + self._placing) <= self._allowance:
                return
            if batch and denials != self._denials:
                raise Escalation(self._opened, self._allowance)
            if request.approve is None or not await request.approve(self._allowance, batch):
                self._denials += 1
                raise Escalation(self._opened, self._allowance)
            self._allowance += batch

    def place(self) -> Slot:
        """Take a place for one child, or refuse because there is none.

        The cost is read at the moment the place is taken, and it counts the places already taken for
        children still being made. Those openings have not happened yet, and a second caller reading only
        the ones that have would ask the ordinary question twice where the second one is past the line.
        """
        if self.full:
            raise NoRoom(self._quota.quota)
        self._open += 1
        self._placing += 1
        cost = Room.ORDINARY if self._opened + self._placing <= self._allowance else Room.ESCALATED
        return Slot(self, cost)

    def release(self) -> None:
        """Give one open place back: a child ended, or was closed by the conversation that opened it."""
        if self._open <= 0:
            msg = "no subagent of this conversation is open to release"
            raise RuntimeError(msg)
        self._open -= 1

    def kept(self) -> None:
        """Count one child that came to exist: a :class:`Slot` says so, and nothing else does."""
        self._opened += 1
        self._placing -= 1

    def dropped(self) -> None:
        """Give back one place whose child never came to exist: the count that escalates does not move."""
        self._open -= 1
        self._placing -= 1


class State(StrEnum):
    """Where one child stands, in the words its parent is told.

    ``STARTING`` is the moment between a place taken and the first round: a session being made, a workspace
    being prepared. ``ASKING`` is a child stopped on a question its parent has to answer. The three ended
    states are how it stopped. ``CLOSING`` is a child whose place is still held while its round is being
    stopped, and ``CLOSED`` is the record after the place went back — a closed child is kept because its
    transcript and its commits outlive the place it held.
    """

    STARTING = "starting"
    RUNNING = "running"
    ASKING = "asking"
    CLOSING = "closing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    CLOSED = "closed"


SHUT = frozenset({State.CLOSING, State.CLOSED})
"""The states a child takes no more work in: a message would outlive the place it was sent to."""

ENDED = frozenset({State.COMPLETED, State.FAILED, State.CANCELLED})
"""The states a child does not work in any more. Its place stays held until somebody closes it, because a
child whose changes were never read is still a child somebody has to deal with.
"""

MOVED = frozenset({State.ASKING, State.CLOSING, State.CLOSED}) | ENDED
"""The states that wake a parent waiting on a child: it stopped, it is asking, or it is going away."""

WORKING = frozenset({State.STARTING, State.RUNNING})
"""The states a child is busy in. ``ASKING`` is neither: it is stopped, and what stops it is its parent."""


@final
@dataclass(frozen=True, slots=True)
class Child:
    """One subagent as its parent knows it: the number it is called by, and what it is doing.

    ``intention`` is the parent's own one line about the task, which is what a group list shows a sibling
    and what a person reads to know why this child exists at all.
    """

    number: int
    intention: str
    branch: str
    state: State
    why: str = ""
    """Why it ended the way it did, when the answer is one a parent can act on: the failure's own word."""
    session: str = ""
    """The child's own conversation in the journal, or empty for one that never started one.

    The journal identity stays private when a member shares its number with the group.
    """

    last_turn: str = ""

    def with_outcome(self, outcome: str) -> Child:
        return replace(self, last_turn=outcome)

    def settled(self, state: State) -> Child:
        """This record with its state moved, since a record is a value and a state moves by replacement."""
        return replace(self, state=state)


@final
@dataclass(frozen=True, slots=True)
class Delivery:
    """One message handed to a child, and the conversation that handed it.

    ``sender`` is filled in by the kernel and never by a caller: a tool is told which conversation it is
    running in, so a message that named its own sender could name somebody else's.
    """

    id: str
    sender: str
    prompt: str


@final
@dataclass(frozen=True, slots=True)
class OpenRequest:
    """What a conversation asks for when it opens a child: the task, and the words it is given.

    ``intention`` is what a listing shows and what a sibling reads; ``prompt`` is the turn the child is
    started with, which is the whole of what it is told. ``branch`` is where its work goes, and
    :data:`NOWHERE` is a child that writes nothing.
    """

    intention: str
    prompt: str
    branch: str = ""
    approve: Callable[[int, int], Awaitable[bool]] | None = None


class Stopping(Protocol):
    """What stops the round one child is running: the turn's own cancellation, and waiting for it to stop."""

    async def __call__(self) -> None:
        """Stop the round and answer once nothing of it is still running."""
        ...


NOWHERE = ""
"""The branch of a child that changes nothing: a child whose tools only read has nowhere to commit."""


class Spawning(Protocol):
    """What a parent does with its children: it makes one, and it stops one.

    A tool asks and gets the record back, so the numbers and the sentence in the answer come from one place.
    What a child is given — which tools, which conversation, which asker — is decided where the tools are
    built, and nothing about it is a tool's business.
    """

    async def spawn(self, parent: str, request: OpenRequest) -> Child:
        """Make one child of *parent* and start its first round, or say why it was not made."""
        ...

    async def send(self, parent: str, number: int, prompt: str) -> None:
        """Accept a message for this child."""
        ...

    async def dismiss(self, parent: str, number: int) -> Child:
        """Cancel the round one child is running and give its place back, whatever it was doing."""
        ...

    def listing(self, group: str) -> tuple[Child, ...]:
        """Every child of *group* that is still open, oldest first."""
        ...

    async def watching(self, group: str, numbers: tuple[int, ...], *, wait: float) -> tuple[Child, ...]:
        """The records of *numbers* in *group*, as soon as one of them stopped or is asking."""
        ...

    async def snapshot(self, group: str, number: int) -> tuple[Child, tuple[AnyMessage, ...]] | None:
        """One child of *group* and its visible history, pinned to one head."""
        ...

    def tally(self, group: str) -> Tally:
        """The count *group* is held against."""
        ...

    def hears(self, sender: str, reply_to: str, text: str) -> None:
        """Route a reply through a delivery received by *sender*."""
        ...


@final
class Nursery:
    """Every child this host's conversations have made, and the count each conversation is held to.

    One value for the whole host, because two connections to one kernel are two doors into the same
    conversations: a child opened through either is one child, and the ceiling is a fact about the
    conversation rather than about the connection that asked.
    """

    __slots__ = ("_changed", "_children", "_next", "_quota", "_reclaiming", "_said", "_tallies", "_tasks")

    def __init__(self, quota: Quota) -> None:
        self._quota = quota
        self._tallies: dict[str, Tally] = {}
        self._children: dict[str, dict[int, Child]] = {}
        self._next: dict[str, int] = {}
        self._tasks: dict[tuple[str, int], tuple[asyncio.Task[None], Stopping | None]] = {}
        self._reclaiming: dict[tuple[str, int], asyncio.Task[Child]] = {}
        # One event per change, replaced when it fires: a waiter takes the event it is waiting on, so two
        # waiters never take one another's wake-up, and a change that happened while nobody waited is a
        # change somebody reads instead.
        self._said = 0
        self._changed = asyncio.Event()

    @property
    def said(self) -> int:
        """How many messages have been handed to children: a delivery id is never used twice."""
        return self._said

    def reserve_deliveries(self, said: int) -> None:
        """A restart continues the delivery numbering where the last kernel left it."""
        self._said = max(self._said, said)

    @property
    def quota(self) -> Quota:
        """The two numbers every conversation here is counted against."""
        return self._quota

    def tally(self, parent: str) -> Tally:
        """One conversation's count, made the first time somebody asks about that conversation."""
        found = self._tallies.get(parent)
        if found is None:
            found = self._tallies[parent] = Tally(self._quota)
        return found

    def begin(self, parent: str, *, intention: str, branch: str) -> Placement:
        """Take a place for one child and number it, or refuse because the conversation is full.

        One call for both halves, because a place with no record is a child nobody can name and a record
        with no place is one the ceiling does not count. What answers is a value the caller settles once:
        kept when the child's first round starts, dropped when it never comes to exist.
        """
        slot = self.tally(parent).place()
        number = self._next.get(parent, 0) + 1
        self._next[parent] = number
        child = Child(number=number, intention=intention, branch=branch, state=State.STARTING)
        self._children.setdefault(parent, {})[number] = child
        self._touch()
        return Placement(self, parent, slot, child)

    def restore(self, parent: str, number: int, child: Child | None) -> None:
        """A reservation survives restart even when startup left a gap in the numbering."""
        self._next[parent] = max(self._next.get(parent, 0), number)
        if child is not None:
            _ = self._children.setdefault(parent, {}).setdefault(number, replace(child, state=State.CLOSED))

    def delivery(self, sender: str, prompt: str) -> Delivery:
        """One message for a child, with the identity the kernel gives it and the sender it came from."""
        self._said += 1
        return Delivery(id=f"m{self._said}", sender=sender, prompt=prompt)

    def owner_of(self, session: str) -> str | None:
        """The conversation that owns *session*, when that session is somebody's child.

        A child speaks to its siblings by the numbers its owner gave them, so a message from a child is
        resolved in its owner's group. An owner is found by the session it owns and never by its name.
        """
        for parent, children in self._children.items():
            if any(one.session == session for one in children.values()):
                return parent
        return None

    def number_of(self, session: str) -> int | None:
        """The number a conversation is known by in its owner's group, or ``None`` when it is not a child."""
        for children in self._children.values():
            for number, one in children.items():
                if one.session == session:
                    return number
        return None

    def find(self, parent: str, number: int) -> Child | None:
        """One child of *parent*, or ``None`` when this conversation has no child by that number."""
        return self._children.get(parent, {}).get(number)

    def listing(self, parent: str) -> tuple[Child, ...]:
        """Every child of *parent* that is still open, oldest first.

        A closed child is not here, and an ended one is: its place is still held and its work may still be
        read, so a parent that could not see it would be looking at a list that disagrees with its quota.
        """
        return tuple(one for one in self._children.get(parent, {}).values() if one.state is not State.CLOSED)

    def settle(self, parent: str, number: int, state: State, *, session: str = "") -> Child:
        """Move one child to *state*, and answer the record as it now stands.

        Three moves are refused here, and each is a fact about who owns the transition: ``CLOSED`` belongs
        to :meth:`close`, which is the one that hands the place back; a child that ended does not go back
        to work, because a transcript that says "completed" would then say "running" after it; and a closed
        child has no state at all.
        """
        found = self._required(parent, number)
        if state in (State.CLOSING, State.CLOSED):
            msg = f"subagent {number} is closed by close(), which is the call that gives its place back"
            raise RuntimeError(msg)
        if found.state is State.CLOSED:
            msg = f"subagent {number} is closed, so it has no state left to move"
            raise RuntimeError(msg)
        if found.state is State.CLOSING:
            msg = f"subagent {number} is closing, so it has no state left to move"
            raise RuntimeError(msg)
        if found.state in ENDED and state not in ENDED:
            msg = f"subagent {number} ended as {found.state}, so it cannot go back to {state}"
            raise RuntimeError(msg)
        moved = replace(found.settled(state), session=session or found.session)
        self._children[parent][number] = moved
        self._touch()
        return moved

    def resume(self, parent: str, number: int) -> None:
        """A follow-up keeps the original place and cumulative count."""
        child = self._required(parent, number)
        if child.state not in ENDED or (parent, number) in self._reclaiming:
            msg = f"subagent {number} cannot resume"
            raise RuntimeError(msg)
        self._children[parent][number] = replace(child, state=State.RUNNING, why="")
        self._touch()

    async def close(self, parent: str, number: int) -> Child:
        """Stop one child and give its place back, once it has actually stopped.

        Closing twice is the same answer twice, because a parent that retried a call whose answer it did not
        read must not be able to hand one place back twice. One reclaiming task is made per child and the
        calls share it, so two closes at once both answer after the round has stopped and the place is back.
        A caller that gives up waiting leaves the reclaiming to finish on its own.
        """
        found = self._required(parent, number)
        if found.state is State.CLOSED:
            return found
        held = self._reclaiming.get((parent, number))
        if held is None:
            self._children[parent][number] = found.settled(State.CLOSING)
            held = asyncio.create_task(self._reclaimed(parent, number, found))
            self._reclaiming[(parent, number)] = held
        return await asyncio.shield(held)

    async def _reclaimed(self, parent: str, number: int, found: Child) -> Child:
        """Claim one child, stop its round, then give its place back and answer the closed record.

        The claim is ``CLOSING`` and not ``CLOSED``: what stands open is decided on this record, so a child
        still holding a place has to be one the counts and the listing still show. ``CLOSED`` arrives with
        the place, which is the one moment the answer is about.
        """
        self._children[parent][number] = found.settled(State.CLOSING)
        self._touch()
        try:
            held = self._tasks.pop((parent, number), None)
            if held is not None:
                task, stop = held
                try:
                    if stop is not None:
                        await stop()
                finally:
                    # Whatever stopping the round did, the coroutine around it is ended and waited for: a
                    # place given back over a task still running would be a place somebody else is using.
                    _ = task.cancel()
                    _ = await asyncio.gather(task, return_exceptions=True)
        finally:
            self._children[parent][number] = found.settled(State.CLOSED)
            self.tally(parent).release()
            _ = self._reclaiming.pop((parent, number), None)
            self._touch()
        return self._children[parent][number]

    def ended(self, parent: str, number: int, state: State, why: str = "") -> None:
        """Record where a round ended, unless the child was closed out from under it.

        A round reports its own end, and a child that its parent cancelled is closed while the round is still
        coming to a stop: both are true at once, and the close is the one that decides. So a round that finds
        the record closed says nothing — it has no state left to move, and nothing is wrong with that.
        """
        found = self.find(parent, number)
        if found is None or found.state in (State.CLOSING, State.CLOSED):
            return
        moved = found.settled(state)
        self._children[parent][number] = replace(moved, why=why)
        self._touch()

    def _touch(self) -> None:
        """Wake everybody watching this nursery, and hand the next waiter a fresh event."""
        self._changed.set()
        self._changed = asyncio.Event()

    async def until_moved(self, parent: str, numbers: tuple[int, ...], *, wait: float) -> tuple[Child, ...]:
        """The records of *numbers*, answered as soon as one of them stopped or is asking, or after *wait*.

        Waiting here and not in the caller is what makes the answer one fact: the check and the wake-up are
        the same object, so a child that finishes between two looks cannot be missed. A set with nobody in
        it answers at once: no child will move, so a wait would only be a pause.
        """
        if wait > 0 and not self._moved(parent, numbers):
            event = self._changed
            try:
                async with asyncio.timeout(wait):
                    while not self._moved(parent, numbers):
                        _ = await event.wait()
                        event = self._changed
            except TimeoutError:
                pass
        return self._picked(parent, numbers)

    def _moved(self, parent: str, numbers: tuple[int, ...]) -> bool:
        """Whether the wait is over: one of *numbers* moved, or there is nothing left to wait for.

        A child that closes while its parent waits is a child that will not move again, so a set that has
        emptied answers at once. Without that, a parent waiting on the last child of a conversation it is
        closing would sit out the whole wait for a move that cannot come.
        """
        picked = self._picked(parent, numbers)
        return not picked or any(one.state in MOVED for one in picked)

    def _picked(self, parent: str, numbers: tuple[int, ...]) -> tuple[Child, ...]:
        """The records *numbers* names, in the order they were made, or every open one for an empty set."""
        if not numbers:
            return self.listing(parent)
        found = (self.find(parent, number) for number in sorted(set(numbers)))
        return tuple(one for one in found if one is not None)

    def attach(self, parent: str, number: int, task: asyncio.Task[None], stop: Stopping | None = None) -> None:
        """Hold the way to stop one child, so that closing it is one call and not a message to a runner.

        The task is what ends the coroutine; ``stop`` is what stops the round inside it. A turn's model call
        runs under a scope of its own, and cancelling the task around it only ends the waiting — the request
        itself goes on being made. So the one that knows the turn is the one that stops it.
        """
        self._tasks[(parent, number)] = (task, stop)

    def forget(self, parent: str, number: int) -> None:
        """Take a record back off the list: the child it named never came to exist. A placement says so."""
        _ = self._children.get(parent, {}).pop(number, None)

    def _required(self, parent: str, number: int) -> Child:
        """The child, or a refusal naming the number: every caller here was handed it by a model."""
        found = self.find(parent, number)
        if found is None:
            msg = f"no subagent {number} belongs to this conversation"
            raise LookupError(msg)
        return found


@final
class Placement:
    """One child being made: the place taken for it and the record it is known by, settled together.

    Kept is "its first round is starting": the place becomes the child's and is given back when the child
    ends. Dropped is "it never came to exist": the record goes and the place goes back, so a refused,
    refused-by-a-person, or unbuildable child costs the conversation nothing.
    """

    __slots__ = ("_done", "_nursery", "_parent", "_slot", "child")

    def __init__(self, nursery: Nursery, parent: str, slot: Slot, child: Child) -> None:
        self._nursery = nursery
        self._parent = parent
        self._slot = slot
        self._done = False
        self.child = child
        """The record this placement is making, in the state its first round would run in."""

    @property
    def cost(self) -> Room:
        """What this child's question is asked at, decided where the place was taken."""
        return self._slot.cost

    def kept(self) -> Child:
        """Keep the child: the place is its, and the count of what was ever opened moves."""
        if self._done:
            msg = "this placement was already settled"
            raise RuntimeError(msg)
        self._done = True
        self._slot.keep()
        return self.child

    def drop(self) -> None:
        """Give it back, because no child was made: nothing is counted and nothing is listed."""
        if self._done:
            msg = "this placement was already settled"
            raise RuntimeError(msg)
        self._done = True
        self._nursery.forget(self._parent, self.child.number)
        self._slot.drop()
