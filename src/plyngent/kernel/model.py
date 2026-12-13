"""What a conversation is made of, and what asking a model for the next turn of one looks like.

A message is a value. The journal projects its own entries into these
(:meth:`plyngent.kernel.trail.Trail.derive`), a request hands a tuple of them over, and a scripted
model is read the same tuple a provider will one day encode. Nothing here knows a provider, a
transport or a JSON dialect: the canonical encoding is R11's business, and it stays out of this
module because the history has to be spellable without one.

Four shapes, and they are the four a model API has ever distinguished: a person's line, the model's own
answer — which may carry the calls it asked for — what one call came back with, and a line the harness
itself put in the history (a reminder, which is neither person speaking).

Two rules the shapes hold to:

* **A call's arguments stay text.** The model produced text; decoding it into a tool's package is
  that tool's own step (:meth:`plyngent.kernel.toolspec.ToolSpec.decode`), so a malformed call is an
  argument error of the tool that was named, and the request that carried it does not fail.
* **A call is named by the model.** ``Call.id`` is what a result quotes back, and it
  has to be, because one answer may ask for the same tool twice and two results cannot be told apart
  by the tool's name.

The asking itself is three values and one component: :class:`Request` is what goes out,
:class:`Reply` what comes back, :class:`Model` the two-verb contract, and
:class:`ModelChannel` the host's slot for whichever model is installed. What a model *costs*
(:class:`Usage`), how it *ended* (:attr:`Reply.stop`), which *route* answered
(:attr:`Request.route`) and what the *cache* is keyed on (:attr:`Request.cache_key`) are fields here,
because they are what a turn reports and what a person reads — but how any of them is obtained is not:
a dialect, an HTTP call, a retry and a timeout live in :mod:`plyngent.kernel.lm`, behind the same two
verbs, so a turn that had to know a provider would be a turn that could not be run against a script.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import TYPE_CHECKING, override

from composat import Component
from msgspec import Struct

# Not a type-only import: ``msgspec`` resolves a struct's field annotations from this module's globals
# when the class is created, so a lazily-undefined name would make ``Reply`` unencodable.
from plyngent.kernel.failure import Failure  # noqa: TC001
from plyngent.kernel.toolresult import Reach, Status

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class Call(Struct, frozen=True, kw_only=True):
    """One tool call the model asked for, in the three things anything downstream needs.

    ``id`` is opaque and comes from whoever made the answer: a provider supplies one, a scripted model
    is given one. Nothing here invents an order or a meaning for it — it is a correlation handle, and
    :class:`Result` is what closes the pair.
    """

    id: str = ""
    tool: str = ""
    arguments: str = ""
    """The arguments as the model spelled them: JSON text."""


class Message(Struct, frozen=True, kw_only=True, tag_field="role"):
    """One thing in the conversation.

    Never instantiated as itself: the three kinds below are what a history holds, and the tag is what
    lets one tuple carry all three — a projection, a request and a journal row are then the same kind
    of value, and nothing has to switch on a field called ``kind`` and hope.
    """


class User(Message, tag="user", frozen=True, kw_only=True):
    """A line a person said, as the model reads it back."""

    text: str = ""


class Thought(Struct, frozen=True, kw_only=True):
    """One thing a model thought before it answered, in the parts a dialect may need given back.

    A model that thinks out loud returns the thinking beside the answer, and two of the three dialects
    demand it back on the next round: ``chat`` wants the text as ``reasoning_content``, ``messages``
    wants the text *and* the opaque signature that came with it, and a thinking block a provider redacted
    into its own ciphertext has to be handed back byte for byte. So a thought is a value:
    ``text`` is what a person reads, ``signature`` is what one dialect signs it with, and ``sealed`` is a
    thought this build never read at all.

    ``text`` and ``sealed`` are never both set — a block either said something to this build or it did not
    — and a dialect that cannot spell one of those parts writes nothing, and never invents a shape.
    """

    text: str = ""
    signature: str = ""
    sealed: str = ""


class Assistant(Message, tag="assistant", frozen=True, kw_only=True):
    """What the model answered: something it said, and the calls it asked for, in one message.

    One message holding both a text and a set of calls, because they arrived together: a request
    that named three tools is one answer, and splitting it would let an interruption leave calls
    attributed to a message that never arrived.

    ``thoughts`` is what it thought before it said any of it. It is part of the same message for the same
    reason, and it is kept for a reason of its own: a round that asked for a tool is one a thinking
    endpoint refuses to read back without the thinking it did, so dropping it costs the next request.
    That constraint is about the tool round still being run — a turn of its own reaches back as far as
    `[turn] trim_old_thinking` says (:class:`~plyngent.kernel.trail.TrimOldThinking`), and the log keeps
    every thought either way.
    """

    text: str = ""
    calls: tuple[Call, ...] = ()
    thoughts: tuple[Thought, ...] = ()


class Picture(Struct, frozen=True, kw_only=True):
    """An image, as the bytes a provider is handed and the media type those bytes are.

    It is not a part of a result's body, and that is the whole point: a body too big to send is *kept*,
    and the conversation carries its handle (:class:`~plyngent.kernel.toolresult.Document`). Pixels are
    the one content a model can read and a handle cannot stand in for, so they are fetched when a
    request is assembled and travel only in the value that is handed over. ``Result.pictures`` is
    therefore empty for every row the journal holds and filled for the value a model is asked with —
    which is what keeps "a body never enters a row" true while a model still sees an image.
    """

    media: str = ""
    data: bytes = b""


class Result(Message, tag="tool-result", frozen=True, kw_only=True):
    """What one tool call came back with, in the words the model reads.

    ``text`` is the rendered body: a projection turns parts into
    one text (:mod:`plyngent.kernel.render`), and this is the value after that step. ``status`` is
    kept because it is the one thing the text cannot be trusted to start with, and the person's
    timeline needs it whether or not the model does.

    ``documents`` is the other half of that body: the handles the parts kept, in the order they came
    back. The text says the same thing in words a model reads, and this says it in a form a request can
    act on — a handle is how a picture reaches the model at all. ``pictures`` is what
    those handles were fetched into, and it is the one field here that a stored row never carries.

    ``failure`` is the kind, and it is here because ``status`` is not: ``failed`` says a call did not
    finish, and four different things can be true of why — the arguments were wrong, the tool ran and
    broke, the endpoint spoke nonsense. A reader deciding what to do next, or a person wondering whether
    it was worth trying again, needs the kind and cannot read it off the status.
    """

    call: str = ""
    tool: str = ""
    status: Status = Status.OK
    failure: Failure | None = None
    text: str = ""
    documents: tuple[str, ...] = ()
    pictures: tuple[Picture, ...] = ()
    reached: tuple[Reach, ...] = ()
    """The groups this call made callable, in the order it did.

    Here for the reason ``documents`` is: the text says the same thing in words a model reads, and this
    says it in a form a wire can act on — a dialect whose endpoint can be told "these tools are usable from
    here" writes that from here, and a dialect that cannot says nothing. It is a field and not prose
    because the reveal has to survive as a fact: a second request asks who can be called now, and the
    answer must not depend on reading a sentence back.
    """


class Note(Message, tag="note", frozen=True, kw_only=True):
    """A line the harness told the model: a reminder.

    It is a message because a model's next turn depends on it, and it is its own kind because a reader
    has to be able to tell it apart from the two people in the conversation: a frontend draws it as the
    harness speaking, an export names it so, and a dialect puts it in whatever slot that vocabulary has
    for "instructions, but not the ones at the front".

    ``text`` is the whole byte the model reads, marker included
    (:data:`~plyngent.kernel.trail.NOTICE_MARKER`). Nothing here is ever empty: a notice whose body went
    away is a row with no text and therefore no message.
    """

    text: str = ""


type AnyMessage = User | Assistant | Result | Note
"""What a history is made of, as one type a tuple can be — for a reader that switches on the kind."""

MODEL_TAGS: frozenset[str] = frozenset({"user", "assistant", "tool-result"})
"""The tags a model reads, which is what a projection keeps. A stored entry carrying anything else is
bookkeeping — a prune, a state change — and the projector skips it unread, so the vocabulary a log may
hold is wider than the one a model is sent.
"""


class ToolDecl(Struct, frozen=True, kw_only=True):
    """One tool as a model is told about it: what to call it, and the schema of its arguments.

    ``schema`` is JSON text, because that is what a provider's request carries,
    and because text is what can be compared byte for byte: the tool block sits in front of everything
    else in a prompt, so "the same declarations produce the same bytes" is the property a cached prefix
    rests on. The description travels inside the schema — ``msgspec`` writes the argument
    package's docstring into ``description`` — so there is one declaration.

    ``deferred`` is a group this request declares but does not yet let the model call: the wire says so
    with ``defer_loading``, and the declaration becomes usable when the conversation reveals it. It is
    read off this request and never off the tool, because "which groups this session has been shown" is
    what the flag means and that answer moves between rounds.
    """

    name: str = ""
    schema: str = ""
    deferred: bool = False


class Request(Struct, frozen=True, kw_only=True):
    """What a turn asks a model for: the conversation as a whole, and the tools it may reach for.

    ``messages`` is the whole history the model is given. There is no incremental protocol
    here, and "what the model saw" has to be reproducible from the journal alone — a request carrying the
    delta would make the answer depend on a second list that had to be kept in step.

    ``system`` is the part of the prompt that is not the conversation: the sections a host was installed
    with — who the model is, the tool playbook, one section per group whose tools the session can reach,
    the skills this program can see — ending with the one line saying which groups this session has not
    been shown. It is a field, because nobody said it — a history
    that carried it would hand it back to the model as its own words on the next turn.
    """

    system: str = ""
    messages: tuple[AnyMessage, ...] = ()
    tools: tuple[ToolDecl, ...] = ()
    route: str = ""
    """Which route answers: the name a session's setting resolves to, never a provider's own name.
    A model reads it to know where to send the request, and everything else — the tool block that
    was built, the caps that gated a picture — is already decided by the time it is here.
    """
    model: str = ""
    """Which model, as an id of that route's table. Empty is "this conversation never picked one", which
    the route answers with its own fallback until a model is always chosen.
    """
    cache_key: str = ""
    """The short stable key a provider's prefix cache is keyed on: the session, and the two
    counters that say when its prompt moved. Built where the prompt is assembled,
    because the numbers are facts about a session and a second place computing them could disagree.
    """


class Usage(Struct, frozen=True, kw_only=True):
    """What one request cost, and how much of it a provider could answer from what it already had.

    ``cached`` is the number a prefix cache exists for: a prompt whose prefix nobody moved is cheaper, and the
    only way to know it was is for the provider to say so. ``None`` is that provider saying nothing —
    kept apart from ``0`` on purpose, because "nothing was cached" and "nobody told us" are different
    facts and a report that mixed them would be uncountable.
    """

    prompt: int = 0
    completion: int = 0
    cached: int | None = None

    @property
    def total(self) -> int:
        """Both halves, as the one number a bill is written in."""
        return self.prompt + self.completion

    @property
    def reported(self) -> bool:
        """Whether anybody said anything at all, which is not the same as saying zero.

        A route that does not count tokens leaves every field where it started, and a turn that said
        "0+0 tokens" about such a request would be reporting a fact it does not have — and printing it on
        every turn. So nothing is said unless something was.
        """
        return bool(self.prompt or self.completion or self.cached is not None)


class Stop(StrEnum):
    """What became of an answer, in the seven ways that change what a turn does next.

    It is the canonical vocabulary for a fact every provider states in its own words — a
    ``finish_reason``, a ``stop_reason``, a status beside an incomplete reason — and the dialects
    read their own words into it (:mod:`plyngent.kernel.lm.stop`). A set, and closed for
    the same reason :class:`~plyngent.kernel.failure.Failure` is: a new way of stopping gets a member
    here beside what follows from it, and an answer whose word this build has never seen is
    ``UNKNOWN`` rather than being mistaken for one that finished.
    """

    DONE = "done"
    """It said all it had to say."""
    CALLS = "calls"
    """It asked for a tool, so the answer is a round rather than a reply."""
    LENGTH = "length"
    """It reached the room it was given for saying things."""
    REFUSED = "refused"
    """The provider decided not to answer — a content filter, a refusal — and no retry lifts that."""
    PAUSED = "paused"
    """The provider paused its own work and expects the same request again."""
    FAILED = "failed"
    """The endpoint said the answer failed or was cancelled: the world's answer, so asking again can help."""
    UNKNOWN = "unknown"
    """A word this build has no reading for. What arrived is kept; the word is what says why."""


class Reply(Struct, frozen=True, kw_only=True):
    """What one model answered: something it said, and the calls it asked for.

    Both in one value, because a model may do both at once — say a line and ask for a tool in the same
    answer — and a union would force this layer to invent a precedence.

    ``stop`` is how the answer ended, in the one closed set every dialect is read into: it says
    whether there is more of this answer, whether the endpoint refused it, and whether the word it
    used is one this build knows at all. ``ended`` is that word as the endpoint spelled it, kept
    because a ``stop`` of ``unknown`` is a question nobody can answer later without it.
    """

    text: str = ""
    calls: tuple[Call, ...] = ()
    thoughts: tuple[Thought, ...] = ()
    usage: Usage = Usage()
    stop: Stop = Stop.DONE
    ended: str = ""


class Part(StrEnum):
    """Which half of an answer a fragment belongs to.

    Two: what a model *says* and what it *thinks* are the two things that arrive a piece at
    a time, and a call is not a fragment of either — a call is a value, and half a JSON argument is not a
    thing to act on. The distinction is the kernel's because the kernel is which one has to write
    ``reasoning_content`` and which one goes in the message.
    """

    TEXT = "text"
    THOUGHT = "thought"


class Delta(Struct, frozen=True, kw_only=True):
    """A piece of what a model is saying — or thinking — before the answer it belongs to exists.

    Only words, and only ever words: a *call* is not a fragment even when a route streams its arguments
    in pieces, because a call is not something anybody reads — it is a value the turn acts on, and half
    a JSON argument is not a thing to act on (that is why ``Caps`` has one streaming flag.
    A stream therefore ends with the :class:`Reply` that says what the whole answer was, and a reader
    that only wants the answer never looks at these.

    ``part`` says which of the two a piece is, because this is the only place the two are one vocabulary.
    A thought is not what the model said and a reader must be able to tell them apart; what a client does
    about that (a dim line, no line at all) is the client's business.
    """

    text: str = ""
    part: Part = Part.TEXT


class NoModel(Exception):  # noqa: N818 — a missing model is a state of the kernel
    """There is nothing to ask: a kernel brought up without a model refuses turns, and nothing waits."""


class ModelFailed(Exception):  # noqa: N818 — the asking failed, and the turn reports it as a value
    """A model could not be asked, and which kind of trouble that was.

    Not a reply: a reply is what a model said, and a model that never answered said nothing. So the two
    are different things, and this one carries the pair a refused tool result carries — the closed-set
    kind, and the one sentence a person reads. What is deliberately absent is a retry decision: whether
    to ask again is the call policy's, and it lives next to the asking (:mod:`plyngent.kernel.lm`), not
    at the raise site.

    ``after`` is the wait the endpoint asked for, in seconds, when it asked for one: it is the one number
    the retry cannot work out for itself, because it belongs to the other side's meter.
    """

    failure: Failure
    says: str
    after: float | None

    def __init__(self, failure: Failure, says: str, *, after: float | None = None) -> None:
        super().__init__(says)
        self.failure = failure
        self.says = says
        self.after = after


class Model(ABC):
    """What a turn asks: one request in, one reply out — or the reply in the pieces it arrives in.

    Nothing about a provider here — no dialect, no transport, no streaming *protocol*. That is R11's
    canonical encoding, and keeping it out means a scripted model in a test and a real one in a run are
    asked the same question in the same words.

    Two verbs::meth:`respond` is the answer, and :meth:`stream` is the
    answer with the fragments that led to it. The second one's default is a single piece, so every model
    that can only answer — a scripted one, a route whose dialect cannot read a stream — is a streaming
    model that says one thing, and a caller has one loop.
    """

    @abstractmethod
    async def respond(self, request: Request) -> Reply:
        """Answer one request."""

    def stream(self, request: Request) -> AsyncIterator[Delta | Reply]:
        """Answer one request, in the pieces it arrives in — by default, one piece: all of it."""
        return self._whole(request)

    async def _whole(self, request: Request) -> AsyncIterator[Delta | Reply]:
        """The single piece an answer that does not stream is made of."""
        yield await self.respond(request)


class ModelChannel(Component, Model):
    """The model a host asks, as a component so that installing one is a declaration and swapping it is a
    ``replace`` — the same move that attaches a client to :class:`~plyngent.kernel.events.HumanChannel`.

    ``None`` is "nothing is installed", and it is a value, so the turn can refuse before it starts, and
    no first request fails. A kernel that answers turns without a
    model would have to invent what the model said.
    """

    inner: Model | None

    def __init__(self, inner: Model | None = None) -> None:
        super().__init__()
        self.inner = inner

    @property
    def installed(self) -> bool:
        """Whether there is a model to ask."""
        return self.inner is not None

    @override
    async def respond(self, request: Request) -> Reply:
        """Ask whoever is installed; a request that reached here with nobody installed is a bug."""
        inner = self.inner
        if inner is None:
            msg = "no model is installed, so nothing answered"
            raise NoModel(msg)
        return await inner.respond(request)

    @override
    def stream(self, request: Request) -> AsyncIterator[Delta | Reply]:
        """The same, in the pieces it arrives in — a channel forwards, it does not decide."""
        return self._streamed(request)

    async def _streamed(self, request: Request) -> AsyncIterator[Delta | Reply]:
        """Whoever is installed, streamed; the checking is the one method above."""
        inner = self.inner
        if inner is None:
            msg = "no model is installed, so nothing answered"
            raise NoModel(msg)
        async for piece in inner.stream(request):
            yield piece
