"""The names this client last heard from the kernel, for completing a word that needs one.

Completion runs while a line is being typed, and a cursor cannot wait for the network: asking the kernel
which conversations exist would hold the line still for as long as a round trip lasts, and there is no
answer to give when it is not listening. So the names are *gathered* as the events that carry them arrive,
and completion reads what was gathered — a snapshot, and one that admits to being empty rather than
guessing when nothing has been heard yet.

What is here is names, and only names: which list a parameter wants is declared where the parameter is
(:func:`plyngent.cli.grammar._named`), and this is the other end of that declaration. An id is the kernel's
to mint and a client's to remember while it is being typed, which is the whole reason a copy is kept.

Nothing here is a list of what may be *done*. A conversation this client has not heard of yet is a
conversation it cannot complete, and a name that is stale is offered until the next answer says otherwise —
completion is a way to spell a word, and the kernel decides whether the word is one it serves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, final

from plyngent.wire.event import Compacted, ModelSet, Pruned, SessionsListed, TurnFinished

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from plyngent.wire.event import AnyEvent
    from plyngent.wire.query import Forest, ModelTable, RouteTable

type Live = Mapping[str, tuple[str, ...]]
"""A snapshot: each kind of name, in the order it was heard, deduplicated."""


@final
class Known:
    """What this client has been told, in the one shape completion can read while a cursor is waiting.

    Every method is a *fold* of something the kernel already said — an answer this client asked for, or an
    event on the lane — so nothing here is a second question and nothing is guessed. The dictionary is
    replaced rather than mutated in place, so a reader that took a snapshot has a consistent one.
    """

    __slots__ = ("_names",)

    def __init__(self) -> None:
        self._names: dict[str, list[str]] = {}

    @property
    def names(self) -> Live:
        """The snapshot, frozen: what completion reads and what nothing else may change."""
        return {kind: tuple(found) for kind, found in self._names.items()}

    def heard(self, event: AnyEvent) -> None:
        """Take whatever one event says about the names this client can spell.

        The three here are the ones that carry an id a person types back: a turn's end is where a
        conversation now stands, and a compaction or a prune is a place to continue from. A model the
        kernel said it took is the other, and it is one word rather than a list — the list is an answer
        this client asked for (:meth:`models`), because no event on the lane carries it.
        """
        if isinstance(event, SessionsListed):
            self.listed(event)
        elif isinstance(event, TurnFinished) and event.ends_at:
            self._keep("entry", (event.ends_at,))
        elif isinstance(event, (Compacted, Pruned)):
            self._keep("entry", (event.entry,))
        elif isinstance(event, ModelSet) and event.model:
            self._keep("model", (event.model,))

    def listed(self, answer: SessionsListed) -> None:
        """Take one answer to ``ListSessions``: every conversation this journal holds."""
        self._keep("session", (one.session for one in answer.sessions))

    def routes(self, answer: RouteTable) -> None:
        """Take one answer to ``Routes``: every endpoint this program may post to."""
        self._keep("route", (row.name for row in answer.routes))

    def models(self, answer: ModelTable) -> None:
        """Take one answer to ``Models``: the ids this conversation's route offers, and the one it asks."""
        self._keep("model", (row.name for row in answer.models))
        self._keep("model", (answer.current,) if answer.current else ())

    def forest(self, answer: Forest) -> None:
        """Take one answer to ``Trajectory``: every row of this conversation, which is what an entry id is."""
        self._keep("entry", (row.id for row in answer.entries))

    def _keep(self, kind: str, found: Iterable[str]) -> None:
        """Remember these names under *kind*, oldest first and once each.

        A list of no names is not news and does not create the kind: ``/route`` heard once with nothing in
        it says nothing about endpoints, and a key holding an empty tuple would be this client claiming it
        had looked.
        """
        names = [name for name in found if name]
        if not names:
            return
        known = self._names.setdefault(kind, [])
        for name in names:
            if name not in known:
                known.append(name)
