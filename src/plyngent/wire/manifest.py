"""What a client learns at handshake time, once.

The manifest is the kernel describing itself: which commands exist (so a client can build its parser
and its completion with no second list), which reads exist (so a frontend with buttons has the same
table), what it can do, and the two numbers that make the liveness rule
operative. It is read once per connection and kept; nothing in it changes while a connection lives.

``ack_interval`` and ``dead_after`` are negotiated, for the same
reason the protocol version is: a client that cannot be trusted to ack every 2 seconds is a client,
not a bug. ``dead_after`` is therefore the kernel's own budget (``k * ack_interval``, with ``k`` at
least 3), and the kernel alone decides that a silent peer is gone.
"""

from __future__ import annotations

import json
from typing import Any, cast, get_args

import msgspec
from msgspec import Struct

from plyngent.wire.command import AnyCommand, Command
from plyngent.wire.query import AnyQuery, Query

PROTOCOL_VERSION = 1
"""Bumped whenever a wire type changes shape. A client whose major differs is refused."""

DEFAULT_ACK_INTERVAL = 2.0
"""Defaults the kernel offers; a manifest may carry different values."""
DEFAULT_DEAD_AFTER = 8.0

CLIENT_OFFER = "client-offer"
"""The capability a client looks for before it offers anything: without it the kernel refuses every
``Offer`` it is sent. A kernel that cannot run a client's tools must not be told about them, so the
client learns it from the document it reads at handshake time.
"""


class CommandSpec(Struct, frozen=True, kw_only=True):
    """One command, as a client needs it: a tag to send, a line to show, an argument shape.

    ``args`` is the JSON Schema of the command's own arguments, as msgspec generates it for the struct
    the kernel decodes into — one document, ``$defs`` included, so the parser, the help text and the
    validator cannot disagree.
    """

    name: str = ""
    summary: str = ""
    args: str = ""


class QuerySpec(Struct, frozen=True, kw_only=True):
    """One read, as a client needs it: the same three things a :class:`CommandSpec` carries.

    Beside the commands because a frontend with buttons has no line to type a word on: ``/grants`` and a
    button in a window are the same question, and only one of them needs this program's parser.
    What is deliberately absent is which reply comes back: a reply is its own tagged union, so the answer
    says what it is when it arrives, and no table has to be kept in step with it.
    """

    name: str = ""
    summary: str = ""
    args: str = ""


class WorkspaceRow(Struct, frozen=True, kw_only=True):
    """One tree this kernel serves: where it is, and the short name a frontend may show for it.

    A row, because a greeting may name more than one tree, and because a
    frontend that has to pick one needs a word short enough to print beside an address. ``label`` is that
    word and nothing else: it is not an address, nothing resolves it, and a client that needs the tree
    names ``path``.

    ``root`` names the space a tree belongs to, empty for one that is its own: a member is reached through
    its root and is not a tree a client may address, so a frontend reads this to answer "which of the
    trees I was told about may I open".
    """

    path: str = ""
    label: str = ""
    root: str = ""


class KernelManifest(Struct, frozen=True, kw_only=True):
    """The kernel's description of itself."""

    protocol_version: int = PROTOCOL_VERSION
    kernel: str = "plyngent"
    epoch: str = ""
    """Which run of this kernel this is. A client that remembered how far it had read on a *previous*
    run is holding a number from another count, so it compares this first and claims nothing when it
    differs.
    """
    workspaces: tuple[WorkspaceRow, ...] = ()
    """The trees this kernel serves, as it resolved them, each with the name to show for it. A frontend
    reads it to learn what it may mean — and, when it has to ask a person, to have something to ask
    about: the alternative is guessing a directory, which is a session that edits a tree nobody was
    looking at.
    It is a *snapshot*: a tree that is not here is one this kernel has not been
    asked for yet, and ``Open`` is what asks. It is also not a declaration of what this
    connection means — that is :class:`~plyngent.wire.bind.Bind`'s, said after this is read.
    """
    commands: tuple[CommandSpec, ...] = ()
    queries: tuple[QuerySpec, ...] = ()
    """The reads, beside the commands: a person asking "which paths may this reach" is one question
    whether it is asked with a slash word or a button.
    """
    routes: tuple[str, ...] = ()
    """The routes this program may post to, as names a conversation can ask for. A client reads it before
    it says anything: a conversation with no route is one nothing can be asked of, and the kernel keeps
    no default — which one answers is the frontend's choice, and this is what it chooses from.
    """
    caps: tuple[str, ...] = ()
    """What this build can do — "pty", "client-offer", … Read by the client, never by a turn. What a
    *frontend* can do is not here: the kernel promises nothing about a desktop or a keyboard, because
    those are the client's own.
    """
    ack_interval: float = DEFAULT_ACK_INTERVAL
    dead_after: float = DEFAULT_DEAD_AFTER


def command_classes() -> tuple[type[Command], ...]:
    """Every command a client may send, spelled out of the union a large one is written as.

    The table's own reading is :func:`command_specs`; this one is for a caller that needs the *classes*
    — the CLI builds one value per tag — because :data:`~plyngent.wire.command.AnyCommand` names
    ``TreeCommand`` as an alias and ``get_args`` hands that alias back rather than flattening it.
    """
    return tuple(cast("type[Command]", cls) for cls in _kinds(AnyCommand))


def command_specs() -> tuple[CommandSpec, ...]:
    """The command table, derived from the union a client already decodes into.

    This is why the table is not a second list: the name is the tag msgspec dispatches on, the
    argument schema is the struct's own, and the one-line help is the first line of the class's
    docstring. A command added to the union appears here without anybody remembering to add it, and a
    command whose help nobody wrote fails the test that every spec has a summary.
    """
    return tuple(_spec(cls) for cls in command_classes())


def query_specs() -> tuple[QuerySpec, ...]:
    """The read table, derived the same way from the union a client sends its questions from.

    The same claim as :func:`command_specs` — the tag, the first line of the docstring, the struct's own
    schema — and one difference that is the query's own: the number on it belongs to the connection, so
    it is dropped from the schema a client is handed. A table that told a frontend to choose one would be
    telling it how to answer somebody else's question (:mod:`plyngent.wire.query`).
    """
    return tuple(_read(cast("type[Query]", cls)) for cls in _kinds(AnyQuery))


def _kinds(union: object) -> tuple[type[object], ...]:
    """Every kind a union is made of, with a named alias inside it spelled out.

    A union is one flat thing to a type checker and a tree to a reader: ``AnyQuery`` is ``TreeQuery |
    Plugins`` here, and the six kinds are what a table is made of — so this walks the aliases rather than
    trusting ``get_args`` to have flattened them.
    """
    kinds: list[type[object]] = []
    for one in get_args(getattr(union, "__value__", union)):
        if isinstance(one, type) and issubclass(one, (Command, Query)):
            kinds.append(one)
        else:
            kinds.extend(_kinds(cast("object", one)))
    return tuple(kinds)


def _spec(cls: type[Command]) -> CommandSpec:
    """One command as a client needs it: what to send, what it takes, and what it is for."""
    return CommandSpec(
        name=_tagged(cls),
        summary=_summary(cls),
        args=json.dumps(msgspec.json.schema(cls), sort_keys=True, separators=(",", ":")),
    )


def _read(cls: type[Query]) -> QuerySpec:
    """One read as a client needs it: what to send, what it takes, and what it is for."""
    return QuerySpec(
        name=_tagged(cls),
        summary=_summary(cls),
        args=json.dumps(_without_id(msgspec.json.schema(cls)), sort_keys=True, separators=(",", ":")),
    )


def _tagged(cls: type[Command | Query]) -> str:
    """The word this kind of value carries, which is what a client sends in place of a name."""
    tag = cls.__struct_config__.tag
    if not isinstance(tag, str):
        msg = f"{cls.__name__} carries no string tag, so a client has no word for it"
        raise TypeError(msg)
    return tag


def _summary(cls: type[Command | Query]) -> str:
    """The one line a table row can hold: what this word is for, as its author wrote it."""
    doc = (cls.__doc__ or "").strip()
    return doc.splitlines()[0] if doc else ""


def _without_id(schema: dict[str, Any]) -> dict[str, Any]:
    """A read's arguments without the reply's number: that one is stamped by the link."""
    reference = schema.get("$ref")
    if not isinstance(reference, str):
        return schema
    definitions = cast("dict[str, Any]", schema["$defs"])
    named = cast("dict[str, Any]", definitions[reference.rsplit("/", 1)[-1]])
    properties = cast("dict[str, Any]", named.get("properties") or {})
    _ = properties.pop("id", None)
    return schema
