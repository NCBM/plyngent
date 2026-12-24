"""A server on the loopback, so a test can watch what went over the wire.

Two things in this tree end at somebody else's program: a request to a model, and a page a web tool
fetched. Both are asserted from the other side — the path, the header, the body that arrived — because the
value a route holds is not the value a server sees: a credential is a field here and a header there, and
only the second one is what the program actually does.

One process-wide detail is deliberate: the server runs on its own thread with ``daemon_threads``, so a test
that never gets an answer cannot be held open by the server that was supposed to give one.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass
class Answer:
    """What a server says: a status and a body, and whether it says it yet.

    ``gate`` is how a test holds one answer open without a clock: the request is read, and the reply waits
    until the test opens the gate. ``sleepy`` is the clock, and it is for the few cases where a duration is
    what is being measured.
    """

    status: int = 200
    body: bytes = b""
    sleepy: float = 0.0
    arrived: threading.Event | None = None
    gate: threading.Event | None = None
    streamable: bool = True
    """Whether this body may also be sent as frames when the request asked for a stream. A listing is not
    an answer to a turn, so it is never framed however the request reads; an answer always is.
    """
    frames: tuple[tuple[bytes, threading.Event | None], ...] = ()
    """Raw server-sent pieces when this answer is streamed, each optionally held back by a gate after it
    was written. Empty is the ordinary frames the body is cut into.
    """
    headers: dict[str, str] = field(default_factory=dict)
    """The headers this answer carries beyond the two the framing needs — ``Retry-After`` is the one a
    test asserts, because a wait the endpoint names is a number only the other side knows.
    """


@dataclass
class Site:
    """One server: what it answers, in order, and every request that arrived."""

    answers: list[Answer] = field(default_factory=list)
    asked: list[str] = field(default_factory=list)
    bodies: list[dict[str, object]] = field(default_factory=list)
    headers: list[dict[str, str]] = field(default_factory=list)
    port: int = 0

    def says(self, *answers: Answer) -> str:
        """Answer these in order, and hand back the base URL a route would name."""
        self.answers.extend(answers)
        return f"http://127.0.0.1:{self.port}"


def handler(site: Site) -> type[BaseHTTPRequestHandler]:
    """The request handler for one server, as ``ThreadingHTTPServer`` wants it."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            said = self.rfile.read(length)
            site.asked.append(self.path)
            site.bodies.append(json.loads(said.decode("utf-8")) if said else {})
            site.headers.append({name.lower(): value for name, value in self.headers.items()})
            self._answered()

        def do_GET(self) -> None:
            # A read has no body and still goes through the same queue: what a test is asserting is the
            # path, the header and what came back, and neither shape adds a third thing to keep in step.
            site.asked.append(self.path)
            site.bodies.append({})
            site.headers.append({name.lower(): value for name, value in self.headers.items()})
            self._answered()

        def _answered(self) -> None:
            answer = site.answers.pop(0) if site.answers else Answer(status=500, body=b"{}")
            if answer.sleepy:
                time.sleep(answer.sleepy)
            if answer.arrived is not None:
                answer.arrived.set()
            if answer.gate is not None:
                answer.gate.wait()
            asked = site.bodies[-1] if site.bodies else {}
            if asked.get("stream") and answer.streamable and answer.frames:
                self._stream(answer)
                return
            if asked.get("stream") and answer.streamable:
                self._whole_frames(answer)
                return
            self.send_response(answer.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer.body)))
            for name, value in answer.headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(answer.body)

        def _whole_frames(self, answer: Answer) -> None:
            # A streamed request is answered in frames, the way a real endpoint answers one: the
            # whole body is what the last frame carries, and the rest is the same answer said in
            # pieces. Steering a test back to a whole body would test a request nobody sends.
            said = _framed(answer.body)
            self.send_response(answer.status)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(said)))
            for name, value in answer.headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(said)

        def _stream(self, answer: Answer) -> None:
            """Write the answer's own frames, holding after one when its gate says to."""
            self.close_connection = True
            self.send_response(answer.status)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            for name, value in answer.headers.items():
                self.send_header(name, value)
            self.end_headers()
            try:
                for piece, hold in answer.frames:
                    self.wfile.write(piece)
                    self.wfile.flush()
                    if hold is not None:
                        hold.wait()
            except OSError:
                # The reader went away while a gate was held; the test's own gate is still released.
                return

        @override
        def log_message(self, format: str, *args: object) -> None:
            """Say nothing: a test's server is not somebody's terminal."""

    return Handler


def _framed(body: bytes) -> bytes:
    """One chat-completions body, said as the frames a streamed answer arrives in.

    The answer's own words are what the last frame carries, and the frame before it carries the same
    words as one fragment: a reader that ignores the fragments still gets the whole answer, which is the
    rule :meth:`~plyngent.kernel.lm.codec.Codec.stream` states. A body that is not a chat-completions
    answer is sent whole, because there is nothing here to cut it into.
    """
    try:
        document = json.loads(body.decode("utf-8"))
    except ValueError:
        return body
    if not isinstance(document, dict) or "choices" not in document:
        return body
    text = ""
    for choice in document.get("choices") or []:
        message = (choice or {}).get("message") or {}
        text = message.get("content") or ""
    return b"".join(
        [
            _frame({"choices": [{"delta": {"content": text}, "index": 0}]}),
            _frame({"choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]}),
            b"data: [DONE]\n\n",
        ]
    )


def _frame(document: dict[str, object]) -> bytes:
    """One frame of a server-sent-events body."""
    return b"data: " + json.dumps(document).encode() + b"\n\n"


def sse(event: str, document: Mapping[str, object]) -> bytes:
    """One named server-sent event, as a streamed endpoint writes it."""
    return f"event: {event}\ndata: {json.dumps(document)}\n\n".encode()


def answered(body: dict[str, object], *, say: str = "hello") -> Answer:
    """A chat-completions answer that said *say*."""
    said = {"choices": [{"message": {"content": say, "finish_reason": "stop"}}], "usage": {"prompt_tokens": 3}}
    return Answer(body=json.dumps(said).encode(), status=200)


def listed(
    *ids: str,
    more: str | None = None,
    tool_update: Mapping[str, str] | None = None,
    prompt_update: Mapping[str, str] | None = None,
) -> Answer:
    """What an endpoint answers a listing with: the ids it has, and where the next page starts.

    ``more`` is the cursor a paged endpoint names, said with the two words it says it with: ``has_more``
    and ``last_id``. An endpoint with one page says neither, which is the shape every gateway answers.

    ``tool_update`` and ``prompt_update`` are the two capabilities a row may state, by id, said the way the
    endpoint spells them: ``api_capabilities.anthropic_messages.tool_update`` and
    ``…system_prompt_update``. An id left out of either is a row that says nothing about it, which is what
    every OpenAI-shaped listing does.
    """
    stated = tool_update or {}
    prompted = prompt_update or {}
    rows: list[dict[str, object]] = []
    for name in ids:
        row: dict[str, object] = {"id": name, "object": "model"}
        said: dict[str, object] = {}
        if name in stated:
            said["tool_update"] = stated[name]
        if name in prompted:
            said["system_prompt_update"] = prompted[name]
        if said:
            row["api_capabilities"] = {"anthropic_messages": said}
        rows.append(row)
    spoken: dict[str, object] = {"data": rows}
    if more is not None:
        spoken["has_more"] = True
        spoken["last_id"] = more
    return Answer(body=json.dumps(spoken).encode(), status=200, streamable=False)
