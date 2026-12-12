"""When a round may hand the model a tool block that does not move.

A conversation's tool block is in front of everything else, so a block that changes between two requests
throws away however much of the prompt the endpoint had cached. Disclosure changes it by definition: a
group arriving is a block that grew. Deferral is the answer — write the whole catalog from the first
request — and it turns those two costs into one: the prefix is written once.

**Two ways a round writes its block, and they differ in what the wire can say.** ``messages`` and
``responses`` have a word for "declared and not yet offered", so their block carries the whole catalog and
each entry that has not been revealed is marked: the prefix is written once and a reveal moves permission.
``chat`` has no such word, so it falls back to what this program has always done — a group arriving rewrites
the tool list, and the prefix with it. That cost is the point of the fallback, not a defect: ``defer_chat``
is how a person says chat may take part on those terms.

**Two gates on the marked path, and both have to be open.** The wire has to have the words
(:attr:`~plyngent.kernel.lm.codec.Codec.deferral`), and the model behind that wire has to accept a block
that changes mid-conversation (:attr:`~plyngent.kernel.lm.caps.Caps.tool_update`, which is the endpoint's
own answer and is printed by its listing). A wire without the words would send a declaration the model may
call at once; a model with ``leading-only`` would refuse the request that reveals anything. Either gate
closed is no deferral, and the block is assembled the way it always was.

**A deferral is per round, never per conversation.** Which is open is read at the boundary that builds a
request, from the route that will answer it, so a route change turns it off from the next round without
anything having to remember it was once on.

**What is never deferred.** The residents, because a model has to be able to reach them before it can ask
for anything — the index line says "ask for this group" and the call that does the asking is one of them.
And any name a person listed in ``[tools] always``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from plyngent.kernel.lm.caps import ToolUpdate
from plyngent.kernel.lm.chat import Chat

if TYPE_CHECKING:
    from collections.abc import Collection

    from plyngent.kernel.lm.caps import Caps
    from plyngent.kernel.lm.codec import Codec


@dataclass(frozen=True, slots=True)
class Deferral:
    """Whether this round writes the whole catalog, and whether the entries it writes are callable."""

    on: bool = False
    always: frozenset[str] = frozenset()
    """Names a person kept out of it, in addition to the residents a session cannot work without."""

    def may(self, name: str, *, resident: bool) -> bool:
        """Whether this name travels declared and not yet offered."""
        return self.on and not resident and name not in self.always


def decide(
    *,
    codec: Codec,
    caps: Caps,
    defer: bool,
    defer_chat: bool,
    always: Collection[str] = (),
) -> Deferral:
    """Whether this round's block is written whole and marked, or assembled as the session discloses.

    ``defer`` is the program's switch, and ``defer_chat`` says chat may join on the terms it has: its list is
    rewritten when a group arrives, and the prefix is rewritten with it. That dialect therefore never returns
    a deferral — the fallback is what it always did — and a person who wants the marked path everywhere else
    gets it from either switch.
    """
    kept = frozenset(always)
    if not (defer or defer_chat):
        return Deferral(always=kept)
    if isinstance(codec, Chat):
        return Deferral(always=kept)
    if not codec.deferral:
        return Deferral(always=kept)
    if caps.tool_update is not ToolUpdate.IN_HISTORY:
        return Deferral(always=kept)
    return Deferral(on=True, always=kept)
