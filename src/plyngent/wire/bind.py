"""The first thing a client says: which version of the contract it speaks, and which tree it means.

A greeting tells a client what the kernel is; this is the other half of the same exchange, and the number
in it is there for the same reason the greeting's is: the shape of every value after it depends on the
two ends agreeing about it. A client that cannot be read is one whose values must not be guessed at, so
it has to be able to say so *before* it says anything else — which is why this is a lane of its own and
not a command. A command is one word of a union the kernel defines, and a client whose version a kernel
does not speak has to be able to say so without having sent one.

The tree it names is the other half of the same sentence, and it is a *default*:
a connection may name none, and every command is free to name its own. Which conversation it starts in is
still a command — that is a choice a client makes after it has been told what this kernel can do.
"""

from __future__ import annotations

from msgspec import Struct

from plyngent.wire.manifest import PROTOCOL_VERSION


class Bind(Struct, frozen=True, kw_only=True):
    """What this client is, as far as the contract goes.

    The number defaults to this build's own, so "this program, today" needs no argument — the same move
    :class:`~plyngent.wire.manifest.KernelManifest` makes with its copy of it. A kernel that is sent a
    version it does not speak does not serve the connection, and a client that is greeted with one it
    does not speak does not send this at all: neither side answers an unknown shape with a guess.
    """

    protocol_version: int = PROTOCOL_VERSION
    pings: bool = False
    """Whether this client answers :attr:`~plyngent.wire.frame.Wire.PING`.

    A client says so once, at the bind, because the kernel's own clock rests on it: a connection whose
    client answers pings is judged by them, and one that said nothing is judged the way it always was.
    A client that does not answer is never asked, so an old one is not hung up on for being old.
    """
    presence: bool = False
    """Whether this client says when a person is here, with a question in front of them.

    A question's clock is the kernel's, and only a client can see the person it waits for, so a hold is
    worth nothing until a client says it is there to keep it. A client that says nothing keeps the clocks
    it always had (:attr:`~plyngent.wire.frame.Wire.PRESENCE`).
    """
    workspace: str = ""
    """The tree this connection means when a command or a read names none, spelled the way the greeting
    spelled it; empty is *no default* — a client that names a tree on every command may say that, and a
    kernel that serves one tree answers such a connection with that one.
    It is a choice: a kernel is where a tree is resolved, so a name this kernel does not
    serve is answered by the command that named it.
    """
