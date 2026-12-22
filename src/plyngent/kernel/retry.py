"""How long a turn waits before it is tried again, as one ladder that does not depend on anything.

A turn that failed because the world was busy is retried, and the waiting grows: a second attempt a few
seconds later, and then further apart as the attempts go on, until the gap is an hour and stays there.
The shape is four steps at each spacing and then a wider one — five seconds four times, ten seconds
four times, and so on — so the wait is short while a wobble is worth waiting out and never becomes
nothing at all for a run left alone overnight.

Two functions and no state, plus the one place a wait the endpoint asked for is folded in.
:func:`delay` is the ladder itself: the number of seconds before attempt
*n*, from one. :func:`again` is the one read of a program's `[turn] retry_depth` — how many attempts it
allows, with a negative count meaning "until somebody stops it". :func:`waiting` is the number a turn
actually sits through. A caller keeps the count by reading the log, which is why
nothing here holds any.
"""

from __future__ import annotations

from plyngent.kernel.failure import Failure

DEFAULT_RETRY_DEPTH = 4
"""How many times a turn is retried, unless `[turn] retry_depth` says otherwise.

Four is 5, 10, 15 and 20 seconds: a minute's worth of attempts covering the ordinary wobble of a busy
endpoint, which is what the three automatic retries of the older build did in a coarser shape. Waiting
an hour for one more is a number somebody writes down on purpose.
"""

FIRST = 5.0
"""The wait before the first retry, in seconds."""

STEPS = 4
"""How many attempts share one spacing before the next spacing takes over."""

GAPS: tuple[float, ...] = (5, 10, 30, 60, 300, 600, 1800)
"""The spacing each rung of the ladder adds, in seconds — the fourth one onward. A rung past the end of
this tuple is :data:`CAP`, which is what makes the ladder go on for ever without a table that never ends.
"""

CAP = 3600.0
"""The widest spacing the ladder reaches: an hour, and then an hour between every attempt after that."""


def delay(attempt: int) -> float:
    """How many seconds to wait before attempt *attempt*, counting the first retry as one.

    ``delay(1)`` is five seconds, and each attempt after it adds the spacing of the rung it stands on:
    four attempts at five seconds, four at ten, and so on up to an hour. Pure, so the ladder can be
    asserted against a table without waiting any of it.

    Zero and one are the same answer, because "before the first attempt" is not a wait this ladder has
    anything to say about: the first retry is the first retry.
    """
    seconds = FIRST
    for step in range(2, max(attempt, 1) + 1):
        seconds += _gap((step - 1) // STEPS)
    return seconds


def again(depth: int, attempt: int) -> bool:
    """Whether attempt *attempt* + 1 may be made, given the depth this program allows.

    ``depth`` is `[turn] retry_depth`, and a negative one is "until somebody stops it": no attempt is
    ever the last, and only a cancellation or the process going away ends the chain. ``0`` is no retry
    at all, the reading every ``[turn]`` number gives zero.
    """
    return depth < 0 or attempt < depth


def waiting(attempt: int, *, asked: float | None = None) -> float:
    """How many seconds to sit through before attempt *attempt*: the ladder, or what the endpoint asked.

    ``asked`` is a ``Retry-After`` the endpoint sent. The larger of the two wins, because a meter that says
    a minute knows something the ladder does not, and the wait is capped like every other one here: the end
    of the ladder is a number this build chose, and a claim from the other side does not lengthen it.
    """
    return min(CAP, max(delay(attempt), asked or 0.0))


def _gap(rung: int) -> float:
    """The spacing that stands between the attempts of rung *rung*, zero being the first pattern."""
    return GAPS[rung] if rung < len(GAPS) else CAP


RETRIED: frozenset[Failure] = frozenset(
    {Failure.TIMEOUT, Failure.BUSY, Failure.STREAM, Failure.NETWORK, Failure.RATE, Failure.LIMIT}
)
"""The kinds of trouble a turn is asked again for, wherever it is asked.

Each is the world's answer: the endpoint was slow, it was busy, it is metering this caller, it stopped
talking part-way, or the connection never carried the request there. A failure the same request would meet
again — arguments, a key that was refused, a directory that is not there — is left where it is, because
waiting changes none of them.

``LIMIT`` is here because an answer that ran out of room is the one the next request can finish: the
same conversation asked again gives the model the sentence it was cut in the middle of, and a fresh
answer starts with the room the last one spent. A request the endpoint refused as too large is the same
kind in this set, and it is the one case the ladder spends without hope — the sentence says which.

``PROTOCOL`` is left with those on purpose: an answer this build could not read is its own trouble or a
version the endpoint speaks and this build does not, and a second attempt says the same sentence a minute
later. The transient half of a broken answer already has its own kind — a stream that stopped is
``STREAM``, and a connection that went away is ``NETWORK``.
"""
