"""What one route's model can do, as values a loop reads, so that nothing asks who the provider is.

A capability is a fact about *one endpoint of one model*: the same vendor serves a
model that reads pictures and one that does not, and a compatible gateway can do anything its author
felt like implementing. So nothing below this module ever asks a provider's name, and a dialect that
needs to know something about the endpoint it is writing for is handed one of these.

Three rules, and they are what makes the table worth its lines:

* **A field is here because somebody obeys it.** ``pictures`` gates a picture at assembly time,
  ``max_output`` becomes the room an answer is given, ``stream`` decides whether a request asks for one,
  ``tools`` decides how many calls one answer may ask for, and ``thinking`` is the shape a request asks
  a model to think in. A cap nobody reads would be a comment with a default value.
* **The defaults are the conservative ones, except the answer's room.** A route that was told nothing
  gets a model that cannot see, is asked to think in no shape at all, and is asked for one call at a
  time — and its author says so where the route is declared, which keeps the discovery from arriving as
  a truncation. ``max_output`` is the one number with a program-wide default: how much room an answer gets
  is a decision a person makes, and a file that had to state it for every model would make them copy the
  same decision down a table. A file says it once where a program is configured and overrides it where a
  model needs more, so the number here is one nobody wrote. A build that invented it behind
  somebody's back.

**What is *not* here is the model's either.** How a prompt is cached is a fact about the endpoint, not
about the model behind it: the same model behind a second gateway caches differently, so that mechanism
is the route's (:attr:`plyngent.kernel.lm.route.Route.prefix_cache`).
"""

from __future__ import annotations

from enum import StrEnum

from msgspec import Struct

from plyngent.kernel.lm.thinking import Off, ThinkingSpec

DEFAULT_MAX_OUTPUT = 8192
"""How much room an answer gets when nobody said: the program's own number, which a file states once and
a model's table overrides. It sits here because it is what a
:class:`Caps` is when its owner wrote nothing, and the kernel is handed caps and never a file.

It is also what makes a discovered id writable: an endpoint answers *which ids it has* and never *how
much room they get*, so a table written back from one has ids with nothing stated about them, and a
cap with no default would make that table unreadable.

It is big enough to think inside: what a reasoning model spends on the way to an answer is charged to
the same room, so a small default is a truncation nobody asked for.
"""

NO_LIMIT = 0
"""What ``max_output`` is when nobody asks the endpoint for a limit: the field is left out of the request
and an answer gets whatever room the endpoint gives by itself. It is zero, because "how much" is
already a number a file writes, and a wire that cannot leave the field out —
``messages`` requires one — says so (:attr:`~plyngent.kernel.lm.codec.Codec.optional_room`) and the
file is refused before a request is ever built.
"""


class ToolCalls(StrEnum):
    """How many calls one answer may ask for.

    Two words: what an endpoint does with a batch is a fact about whether it takes one
    at all, and "at most three" is a limit this build would have to enforce. A wire that said
    says. A third word has a place to go here the day somebody needs it.
    """

    ONE = "one"
    """One call per answer: the model is asked to take them one at a time, which costs rounds."""
    PARALLEL = "parallel"
    """One answer may ask for several, and the turn runs them together."""


class ToolUpdate(StrEnum):
    """Whether this model's tool block may change after the first request of a conversation.

    The words are the endpoint's own (``tool_update``, under the listing's ``api_capabilities``), because
    the fact is the endpoint's: the same id behind two gateways need not answer the same way, so this is a
    cell of a route's model row and never a rule this build states about a vendor.

    It is the second gate a deferred block has (:attr:`Caps.tool_update` and the dialect's own mechanism),
    the way a picture has two. ``LEADING_ONLY`` is what makes a whole route's deferral unusable: a
    declaration that arrives mid-conversation is exactly what such a model cannot be told.
    """

    UNKNOWN = "unknown"
    """Nobody said, which is a third-party gateway's ordinary answer. Read as "not this", because a block
    that moved on a guess would be a request an endpoint may refuse.
    """
    LEADING_ONLY = "leading-only"
    """The tools are fixed by the first request. A later one may repeat them and may not change them."""
    IN_HISTORY = "in-history"
    """The block may change mid-conversation, and the new tools are usable from the request that says so."""


class PromptUpdate(StrEnum):
    """Whether this model reads a ``system`` message that arrives after the front of a conversation.

    The words are the endpoint's own (``system_prompt_update``, under the listing's
    ``api_capabilities``), for the reason :class:`ToolUpdate` gives about its own field: the fact is the
    endpoint's, so it is a cell of a route's model row and never a rule this build states about a vendor.

    It gates where the harness's own reminders stand (:attr:`Caps.prompt_update`). A model whose row never
    said keeps the reminder where it already was, because a reminder put at instruction level on a guess
    is a request an endpoint may refuse.
    """

    UNKNOWN = "unknown"
    """Nobody said, which is a third-party gateway's ordinary answer. Read as "not this"."""
    LEADING_ONLY = "leading-only"
    """The ``system`` prompt is the front of the conversation, and a later one is not a prompt."""
    IN_HISTORY = "in-history"
    """A ``system`` message after the front is a prompt update, read as one from where it stands."""


class Caps(Struct, frozen=True, kw_only=True):
    """One route's model, as the things anything downstream has to know about it."""

    pictures: bool = False
    """Whether a picture reaches the model at all. False is "send the words, which is
    what a tool's handle already says in prose. The dialect's own ``pictures`` is the second gate: both
    have to be open, and the route's is a claim about the model.
    """
    tools: ToolCalls = ToolCalls.ONE
    """How many calls one answer may ask for. ``ONE`` asks the model to take them one at a time — which
    costs rounds and buys a gateway that would have refused the batch.
    """
    thinking: ThinkingSpec = Off()
    """Whether this model is asked to think, and in which of the shapes the wires have for it. The shape
    is the fact a request carries, and which shapes a dialect can write is that dialect's declaration
    (:attr:`plyngent.kernel.lm.codec.Codec.spells`).
    """
    max_output: int = DEFAULT_MAX_OUTPUT
    """How many tokens an answer may take. It has a default because a file states it once for a program
    and overrides it where a model needs more: the number somebody wrote is what a route carries, and
    :data:`DEFAULT_MAX_OUTPUT` is what nobody wrote. :data:`NO_LIMIT` is a route that asks for none, so
    the field leaves the request and the endpoint's own room is what an answer gets.
    """
    context_window: int = 0
    max_input: int = 0
    output_capacity: int = 0

    context_limit: int = 0
    """An optional ceiling for ordinary turns. Zero clears an inherited ceiling."""
    stream: bool = True
    """Whether an answer may arrive in pieces. It is one bit: a fragment of an *argument* is
    not a thing anything here acts on, so a route that streams its tool arguments into one answer is
    just a route that streams. True is "read it as it comes", which is what every dialect here can do
    (:attr:`plyngent.kernel.lm.codec.Codec.sse` says which); a route over a wire that cannot is asked
    without a stream.
    """
    tool_update: ToolUpdate = ToolUpdate.UNKNOWN
    """Whether a deferred declaration can arrive mid-conversation, which is the model's half of one gate.

    A deferred block is :mod:`plyngent.kernel.deferral`'s: the declarations travel once and a group becomes
    usable when the conversation says so. The dialect has to have a way to say it at all — ``messages`` says
    it with a ``tool_reference`` in a tool result, ``responses`` with a client-side search — and this is
    whether the model behind that wire obeys it. ``UNKNOWN`` is not this, because a block that moved on a
    guess is a request an endpoint may refuse.
    """
    prompt_update: PromptUpdate = PromptUpdate.UNKNOWN
    """Whether a ``system`` message after the front of the conversation is read as a prompt update.

    The harness says things in the middle of a conversation — a list that moved, a stretch that is no
    longer shown — and a dialect that can put them at instruction level says them as instructions. What a
    model does with one is the endpoint's fact, so this is a cell of the model row and not a reading of
    the vendor's documentation, and a row that never said keeps the reminder where it already was: a block
    of the turn it was said in.
    """

    def input_budget(self, *, compact: bool) -> int | None:
        """An unknown budget is None. Zero means the reserved output fills the window."""
        window = self.context_window if compact and self.context_window else self.working_window
        if not window:
            return self.max_input or None
        room = max(0, window - self.max_output)
        return min(room, self.max_input) if self.max_input else room

    @property
    def working_window(self) -> int:
        if self.context_limit and self.context_window:
            return min(self.context_limit, self.context_window)
        return self.context_limit or self.context_window
