"""How many subagents one conversation may have open, and how many it may ever open.

Two numbers count the same thing at two distances. A conversation that hands work to the same few
children keeps four open and opens four; one whose model opens a child per question has a count that
climbs while the open number stays where it is, and that is the count worth putting to a person. So
``quota`` is a ceiling nothing passes, and ``open_quota`` is where the ordinary question stops being
enough: past that line every new child costs one at `DANGER`, because what is being agreed to is a
conversation that keeps making more of them.

**Refused, never queued**, for the reason :mod:`plyngent.kernel.running` refuses a fifth turn: a queued
child is work the parent believes it has started, and the answer to "how many are open" would be a lie
about what is being done.

A place is taken *before* the child is prepared, and preparing one asks a person a question that is
answered later. Two opens that both read "four open" and both went on to ask would make the ceiling a
number nobody holds, so the count moves at the intention and gives the place back when the child never
comes to exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import final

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
        """How many children may be opened before each new one costs a question at `DANGER`."""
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
    """One parent conversation's children, counted: how many stand open, and how many ever opened.

    One value per conversation, held where the conversation is served, because a count is a fact about
    that conversation and about nothing else: two parents each have the quota, and a child never has one
    at all — it is not given the tool that opens.
    """

    __slots__ = ("_open", "_opened", "_quota")

    def __init__(self, quota: Quota) -> None:
        self._quota = quota
        self._open = 0
        self._opened = 0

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
        """How many children this conversation has made, ever: the count ``open_quota`` is compared to."""
        return self._opened

    @property
    def full(self) -> bool:
        """Whether one more child would be refused."""
        return self._open >= self._quota.quota

    def place(self) -> Slot:
        """Take a place for one child, or refuse because there is none.

        The cost is read here, at the same moment the place is taken, so a caller asks its question once
        and the answer cannot be stale: the count only moves at places taken and children ended.
        """
        if self.full:
            raise NoRoom(self._quota.quota)
        self._open += 1
        return Slot(self, Room.ORDINARY if self._opened < self._quota.openings else Room.ESCALATED)

    def release(self) -> None:
        """Give one open place back: a child ended, or was closed by the conversation that opened it."""
        if self._open <= 0:
            msg = "no subagent of this conversation is open to release"
            raise RuntimeError(msg)
        self._open -= 1

    def kept(self) -> None:
        """Count one child that came to exist: a :class:`Slot` says so, and nothing else does."""
        self._opened += 1

    def dropped(self) -> None:
        """Give back one place whose child never came to exist: the count that escalates does not move."""
        self._open -= 1
