"""One dialect, as two pure functions: a request in, a body out; a body in, a reply out.

A codec is the whole of what is provider-specific. It writes the JSON of one endpoint from the
canonical values (:mod:`plyngent.kernel.model`) and it reads the JSON of one answer back into them, and
it does nothing else — no socket, no clock, no retry, no key. That is what makes a dialect a file and a
row: adding a provider is this module's protocol implemented once, and the loop that asks a model never
learns that a second one exists.

**Pure, so it can be snapshotted.** Every function here takes values and answers values. The body a
request becomes can therefore be compared byte for byte in a test without a server, which is exactly
the comparison a cached prefix rests on and the one a dialect change most needs.

**Errors are classified here, because their shape is the dialect's.** ``{"error": {"message": …}}`` and
``{"type": "error", "error": {…}}`` are two spellings of one thing, and a body that says nothing
readable is still a status. So the status→:class:`~plyngent.kernel.failure.Failure` table lives here,
once, and no dialect invents its own — while *whether to try again* is not decided here at all: that is
:data:`plyngent.kernel.toolresult.OUTCOMES`'s answer for the kind, and the call policy's to act on.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, cast

import msgspec

from plyngent.kernel.failure import Failure
from plyngent.kernel.lm.thinking import Off
from plyngent.kernel.model import ModelFailed

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping
    from typing import Any

    from plyngent.kernel.lm.caps import Caps
    from plyngent.kernel.lm.route import PrefixCache
    from plyngent.kernel.model import Delta, Reply, Request

type Body = dict[str, object]
"""One request body: the JSON object a dialect writes, before anybody serializes it."""

_STATUS: dict[int, Failure] = {
    400: Failure.ARGS,
    401: Failure.PERMISSION,
    403: Failure.PERMISSION,
    404: Failure.MISSING,
    408: Failure.TIMEOUT,
    409: Failure.ARGS,
    413: Failure.LIMIT,
    422: Failure.ARGS,
    429: Failure.RATE,
}
"""What an HTTP status means in the closed set, for the statuses that mean something specific.
``409`` and ``422`` are ``ARGS`` because they say the request was wrong, which for a model call means
this kernel built it wrongly; everything in the 500s is ``BUSY`` because a
server that is unwell is the one thing trying again can fix; ``429`` is ``RATE`` because the endpoint
itself said when to come back.
"""


class Codec(ABC):
    """One dialect of the wire, as the two functions that translate a conversation to it and back."""

    name: str = ""
    """The row this dialect is filed under, and the word a route names it by."""
    endpoint: str = ""
    """The path this dialect's endpoint lives at, under a route's base — the last thing about the wire
    that only a dialect knows. It is a class fact, because a route says *which
    service* and this says *what any such service answers on*.
    """
    pictures: bool = False
    """Whether this dialect has a channel for a picture at all. ``messages`` and ``responses`` do;
    ``chat`` does not — a tool result there is text, and the only image channel is a person's message,
    which is not who a tool's answer came from. A route whose dialect says ``False`` cannot claim
    ``Caps.pictures``, and asking one to is answered as blind, with no picture dropped in silence.
    """

    sse: bool = False
    """Whether this dialect can read an answer that arrives in pieces (server-sent events). Every dialect
    in this build sets it, and a new one that cannot yet is asked without a stream rather than refused:
    a route claiming ``Caps.stream`` over a dialect that says ``False`` is answered as an ordinary
    request, and the body is not read as if it were a stream — the same two-gate rule a picture has.
    """

    optional_room: bool = False
    """Whether this dialect may leave an answer's room out of the request, so that the endpoint's own room
    is what an answer gets. ``chat`` and ``responses`` may; ``messages`` requires the field, and a route
    on this dialect that asks for none is refused where the file is read rather than answered with a 400
    (:data:`~plyngent.kernel.lm.caps.NO_LIMIT`).
    """

    deferral: bool = False
    """Whether this dialect can declare a tool the model may not call yet, and make it callable later.

    The half a *wire* owns of the gate whose other half is the model's
    (:attr:`~plyngent.kernel.lm.caps.Caps.tool_update`): a block that moves between requests is one the
    endpoint has to accept, and a request that declares more than it offers is one it has to understand.
    ``messages`` has both words and sets this; the other two dialects do not yet, and a round over one of
    them assembles the block that grows, which is what every build before this one wrote.
    """

    spells: frozenset[type] = frozenset({Off})
    """Which of :mod:`plyngent.kernel.lm.thinking`'s shapes this dialect can write, as one declaration and
    not three. A shape a route states for a model of this dialect that has no word for it is refused
    where the configuration is read: the alternative is a request body with a field nothing reads, and
    a 400 on the first turn as the only report of it. A shape inherited from ``[agent]`` is not a
    statement about this endpoint, so a wire that cannot spell it asks nothing.
    """

    @abstractmethod
    def encode(self, request: Request, *, model: str, caps: Caps, cache: PrefixCache) -> Body:
        """The request body this dialect wants, for this conversation and this model.

        ``caps`` is what the model can do and ``cache`` is what this endpoint does about reusing a prefix;
        between them they are the only thing besides the conversation that shapes the body: how much room
        to ask for, whether one answer may ask for several calls, whether a thinking setting is
        understood, and which cache mechanism to carry.
        """

    @abstractmethod
    def decode(self, payload: bytes) -> Reply:
        """One answer, read into what a turn acts on.

        A payload this dialect cannot read at all is a :class:`~plyngent.kernel.model.ModelFailed` of
        kind ``PROTOCOL``: the model answered something, and it was not an answer this build speaks.
        """

    @abstractmethod
    def explain(self, payload: bytes) -> str:
        """The sentence an error body carries, or the best one there is when it carries none.

        Per dialect because an error's *shape* is the dialect's. What the status says about the kind of
        trouble is not, so it is classified once by :func:`of_status` and never here.
        """

    def stream(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[Delta | Reply]:
        """One answer as it arrives: the fragments, and then the reply they add up to.

        Only a dialect with ``sse`` implements this, and a dialect that does not is never asked: the
        route hands a stream to a codec that says it can read one. Its last value is always a
        :class:`~plyngent.kernel.model.Reply` — the fragments are a preview, and the answer is what the
        turn writes down — so a caller that ignores the pieces still gets the whole thing.
        """
        del chunks
        msg = f"{self.name} cannot read a streamed answer"
        raise ModelFailed(Failure.PROTOCOL, msg)


_SERVER_ERRORS = 500
"""The first status in the range that means "the server is unwell", which is the one thing trying again
can fix.
"""
FAILURE_STATUS = 400
"""The first status that is not an answer at all: at or above it, the endpoint did not reply,
and what it said is the reason.
"""


def of_status(status: int) -> Failure:
    """What kind of trouble an HTTP status is, in the one closed set the kernel has."""
    found = _STATUS.get(status)
    if found is not None:
        return found
    return Failure.BUSY if status >= _SERVER_ERRORS else Failure.PROTOCOL


def waiting(headers: Mapping[str, str] | None) -> float | None:
    """The seconds a ``Retry-After`` header asks the caller to wait, and ``None`` when it says nothing.

    Only a count of seconds is read. The header's other spelling is a date, and a date is compared against
    a clock on the other machine: one whose clock disagrees sends a caller to wait for ever or not at all.
    """
    if not headers:
        return None
    told = (headers.get("Retry-After") or "").strip()
    return float(told) if told.isdigit() else None


def refused(
    codec: Codec,
    payload: bytes,
    *,
    status: int,
    where: str,
    headers: Mapping[str, str] | None = None,
) -> ModelFailed:
    """A refused request, as the value the turn reports: what kind, what the endpoint said, and how long
    it asked the caller to wait before asking again.
    """
    said = codec.explain(payload).strip()
    return ModelFailed(
        of_status(status),
        f"{where} answered {status}" + (f": {said}" if said else ""),
        after=waiting(headers),
    )


def decoded(payload: bytes, *, where: str) -> Any:
    """One JSON body, or a ``PROTOCOL`` failure naming the place that could not be read.

    ``Any``, because every dialect walks its own document and no one shape covers them all: the one thing
    they share is that a body which is not JSON is not an answer, and that is all this answers. The four
    readers below are what every walk is then made of, and they exist so that no dialect writes an
    ``isinstance`` — a body is somebody else's document, and reading one should not need a type guard
    per field.
    """
    try:
        return msgspec.json.decode(payload)
    except msgspec.DecodeError as exc:
        raise ModelFailed(Failure.PROTOCOL, f"{where} did not answer JSON: {exc}") from exc


def as_dict(value: Any) -> dict[str, Any]:
    """*value* as a JSON object, and the empty one when it is anything else.

    Empty, and never raised, because "this part of the document is missing" is not a failure of the
    whole answer: a provider that omits ``usage`` still answered, and a dialect that raised over it would
    lose the text it did say.
    """
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    """*value* as a JSON array — the same list when it is one, since a caller may extend it."""
    return cast("list[Any]", value) if isinstance(value, list) else []


def as_text(value: Any) -> str:
    """*value* as a string, and nothing at all when it is anything else."""
    return value if isinstance(value, str) else ""


def as_int(value: Any) -> int:
    """*value* as a count, and zero where the document said nothing."""
    return value if isinstance(value, int) else 0


def spelled(arguments: str) -> Any:
    """A call's arguments as the object a dialect wants, falling back to the text that was given.

    A dialect that takes an object (``messages`` and ``responses`` do) needs the arguments parsed; one
    that takes text (``chat``) does not. Parsing here, once, keeps the rule that
    *this* layer never judges a model's arguments: text that is not JSON is handed back as text, and the
    tool that was named is the one that reports it as an argument error (see ``kernel.model``).

    No arguments at all is the empty object, and never the empty string: a tool that takes none is
    still called with a package, and a dialect that needs an object there would otherwise be handed text
    that is not one.
    """
    if not arguments.strip():
        return {}
    try:
        return msgspec.json.decode(arguments.encode("utf-8"))
    except msgspec.DecodeError:
        return arguments


def schema(declaration: str) -> Any:
    """One tool's declaration, as the object a dialect writes into a request.

    ``ToolDecl.schema`` is JSON text, and deliberately: text is what can be compared byte for byte, and
    the never-changing tool block is what a cached prefix is anchored on. A dialect that needs
    the object parses it here, so there is one parse and one place it can be wrong.
    """
    return msgspec.json.decode(declaration.encode("utf-8"))


async def frames(chunks: AsyncIterator[bytes]) -> AsyncIterator[tuple[str, str]]:
    """One server-sent-events body, a frame at a time: what the frame is called, and what it carries.

    The framing is the same in every dialect that streams — ``field: value`` lines, a blank line ending
    a frame, ``event:`` naming it and ``data:`` carrying it — so it is written once here and each dialect
    reads its own JSON out of the result. What is *not* shared is what a frame means.

    Lines are decoded only once they are whole, and never a chunk at a time: a chunk boundary can fall
    inside a multi-byte character, and a stream that mangles one emoji is a stream nobody can trust.
    ``id`` and ``retry`` are read and dropped — resuming a model call is not a thing this build does —
    and a comment line is what a heartbeat looks like, so it is skipped, and nothing is reported for it.
    """
    pending = b""
    name = ""
    data: list[str] = []
    async for chunk in chunks:
        pending += chunk
        while b"\n" in pending:
            raw, pending = pending.split(b"\n", 1)
            line = raw.decode("utf-8", errors="replace").removesuffix("\r")
            if not line:
                if data:
                    yield name or "message", "\n".join(data)
                name, data = "", []
            elif line.startswith(":"):
                continue
            else:
                field, _, value = line.partition(":")
                if field == "event":
                    name = value.strip()
                elif field == "data":
                    data.append(value.removeprefix(" "))
    if data:
        yield name or "message", "\n".join(data)


def document(data: str, *, where: str) -> Any:
    """One frame's JSON, or a ``PROTOCOL`` failure naming the stream that could not be read.

    The same answer :func:`decoded` gives for a whole body, for the one place a body arrives in pieces:
    a frame that is not JSON means the stream is not one this build speaks, and saying which stream is
    the difference between a report and a guess.
    """
    try:
        return msgspec.json.decode(data.encode("utf-8"))
    except msgspec.DecodeError as exc:
        raise ModelFailed(Failure.PROTOCOL, f"{where} did not answer JSON: {exc}") from exc
