"""Which command the work now running is an answer to.

A command is handled in a task of its own, so one connection may be doing several things at once, and
the one fact that ties an event back to the command that caused it cannot be an argument passed down
through every call between the two. It travels in a :class:`~contextvars.ContextVar` instead: the task
sets it once, everything that task starts inherits the copy, and a task started from a *turn* — which
belongs to whoever submitted it, not to a command — inherits ``0`` and says so.

That asymmetry is the point. An event a command answers is the one kind that reaches a single client,
and it reaches it through :meth:`plyngent.kernel.serving.Serving._say`; an event a turn produces goes to
everybody watching the tree and never carries a number at all, which is a property of its type
(:class:`plyngent.wire.event.Answer`). Nothing here can be got wrong by forgetting to pass something.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

from msgspec.structs import replace

from plyngent.wire.event import Answer

if TYPE_CHECKING:
    from plyngent.wire.event import AnyEvent

_CAUSE: ContextVar[int] = ContextVar("plyngent-answer-cause", default=0)
"""The number of the command being handled, or ``0`` when nothing a client sent started this work."""


def answering(number: int) -> None:
    """Say which command the work about to run answers, for this task and everything it starts."""
    _ = _CAUSE.set(number)


def stamped(event: AnyEvent) -> AnyEvent:
    """The event with the command it answers written on it, or the same event when nothing asked.

    Only an :class:`~plyngent.wire.event.Answer` carries a number, and the check is here rather than in a
    signature because the answer's own type is what says so: this is the one place an event leaves for a
    single client, and a broadcast event that reached it keeps nothing a client could pair.
    """
    number = _CAUSE.get()
    if not number or not isinstance(event, Answer):
        return event
    return replace(event, cause=number)
