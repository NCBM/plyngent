"""When a round may hand the model a tool block that does not move.

A conversation's tool block is in front of everything else, so a block that changes between two requests
throws away however much of the prompt the endpoint had cached. Disclosure changes it by definition: a
group arriving is a block that grew. Deferral is the answer — write the whole catalog from the first
request — and it turns those two costs into one: the prefix is written once.

**Three ways a round writes its block.** ``deferred`` is the full deferral: the wire has a word for
"declared and not yet offered", the model accepts a block that changes mid-conversation, and the catalog
travels once with the unrevealed entries carrying that word. ``whole`` sends every declaration of the
program's own table, all of them callable from the first request, so a group arriving moves nothing; what
a reveal buys there is the group's instructions and nothing else. ``grows`` is what this program did
before any of this: the block holds what the session can reach, and a group arriving rewrites the list
with the prefix.

**The setting names which of the three a round may write.** ``[tools] defer = "yes"``, the default, writes
``deferred`` where both gates are open and ``whole`` everywhere else — the endpoint decides how big the
block is, and no route is asked to carry a word it lacks. ``"no"`` writes ``whole`` on every route.
``"force"`` writes ``deferred`` where both gates are open and ``grows`` where one is closed, which is how a
person says the cache may be spent on a wire that cannot hold a declaration back.

**Two gates on the deferred path, and both have to be open.** The wire has to have the words
(:attr:`~plyngent.kernel.lm.codec.Codec.deferral`), and the model behind that wire has to accept a block
that changes mid-conversation (:attr:`~plyngent.kernel.lm.caps.Caps.tool_update`, which is the endpoint's
own answer and is printed by its listing). A wire without the words would send a declaration the model may
call at once; a model with ``leading-only`` would refuse the request that reveals anything.

**A decision is per round, never per conversation.** Which gate is open is read at the boundary that
builds a request, from the route that will answer it, so a route change moves it from the next round
without anything having to remember it was once elsewhere.

**What is never deferred.** The residents, because a model has to be able to reach them before it can ask
for anything — the index line says "ask for this group" and the call that does the asking is one of them.
And any name a person listed in ``[tools] always``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection

    from plyngent.kernel.lm.caps import Caps
    from plyngent.kernel.lm.codec import Codec


class DeferralSwitch(StrEnum):
    """What ``[tools] defer`` may say: how far deferral is allowed to go."""

    NO = "no"
    """Write every declaration callable, on every route: nothing is held back, so nothing moves."""
    YES = "yes"
    """Mark what has not been revealed yet, on the routes and models that can hold a declaration back."""
    FORCE = "force"
    """Mark where that is possible, and fall back to a block that grows where it is not."""


class Block(StrEnum):
    """How one round writes the declarations it sends."""

    GROWS = "grows"
    """Only what the session can reach; a group arriving rewrites the list, and the prefix with it."""
    WHOLE = "whole"
    """The program's whole table, every entry callable; a group arriving moves nothing."""
    DEFERRED = "deferred"
    """The program's whole table, with an entry the session has not revealed carrying the wire's word for it."""


@dataclass(frozen=True, slots=True)
class Deferral:
    """Which of the three blocks this round writes, and which names stay callable in it."""

    block: Block = Block.GROWS
    always: frozenset[str] = frozenset()
    """Names a person keeps callable in a deferred block, on top of the residents a session cannot work
    without."""

    def may(self, name: str, *, resident: bool) -> bool:
        """Whether this name travels declared and not yet offered."""
        return self.block is Block.DEFERRED and not resident and name not in self.always


def decide(
    *,
    codec: Codec,
    caps: Caps,
    switch: DeferralSwitch,
    always: Collection[str] = (),
) -> Deferral:
    """Which block this round writes, from what the route can say and what a person asked for.

    The gates belong to the route and the model; the switch belongs to the person. A switch that asks for
    less than the gates allow is honoured: ``no`` writes everything callable even on a wire that could
    hold a declaration back. The two imports are here rather than at the top because the wire modules name
    the tool result this module's caller is often still building — a value-shaped question has no reason
    to close that circle.
    """
    from plyngent.kernel.lm.caps import ToolUpdate
    from plyngent.kernel.lm.chat import Chat

    kept = frozenset(always)
    deferred = (
        switch is not DeferralSwitch.NO
        and not isinstance(codec, Chat)
        and codec.deferral
        and caps.tool_update is ToolUpdate.IN_HISTORY
    )
    if deferred:
        return Deferral(block=Block.DEFERRED, always=kept)
    if switch is DeferralSwitch.FORCE:
        return Deferral(block=Block.GROWS, always=kept)
    return Deferral(block=Block.WHOLE, always=kept)
