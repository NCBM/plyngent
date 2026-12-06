"""The responses dialect: an ``instructions`` field, and a conversation as a list of typed items.

The third row, and the one that proves the shape: adding it changed this file and one line of the table,
and nothing else — no loop, no journal, no cap, no command. Its conversation is a list of *items*:
a message item, a ``function_call`` item, a ``function_call_output`` item, each standing
on its own, which is why a run of results needs no merging here the way it does in ``messages``.

Two things it does differently from the other two, both of them this endpoint's opinion:

* **The prompt that is not the conversation is a field** (``instructions``) of its own, with no leading
  message, so a cached prefix starts at it and the tools follow.
* **A picture travels inside a tool's answer** as an ``input_image`` part beside the ``input_text`` one,
  so ``pictures`` is ``True`` and a route on this dialect may honestly claim ``Caps.pictures``.

Thinking is written as an effort level from a closed set, which is this endpoint's own word for it, and
not the token count ``messages`` takes. What an answer thinks anyway arrives as a ``reasoning``
item in front of what it said, and that item goes back with the round: this endpoint refuses a request
that carries a tool round's calls without the reasoning they came with.
"""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING, override

import msgspec

from plyngent.kernel.failure import Failure
from plyngent.kernel.lm.caps import ToolCalls
from plyngent.kernel.lm.codec import Codec, as_dict, as_int, as_list, as_text, decoded, document, frames, schema
from plyngent.kernel.lm.route import PrefixCache
from plyngent.kernel.lm.stop import RESPONSES_WORDS, canonical, incomplete
from plyngent.kernel.lm.thinking import Effort, Off
from plyngent.kernel.model import (
    Assistant,
    Call,
    Delta,
    ModelFailed,
    Note,
    Part,
    Reply,
    Result,
    Stop,
    Thought,
    Usage,
    User,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import Any

    from plyngent.kernel.lm.caps import Caps
    from plyngent.kernel.lm.codec import Body
    from plyngent.kernel.model import AnyMessage, Request

RESPONSES = "responses"
"""The word a route names this dialect by."""


class Responses(Codec):
    """``POST {base}/responses``: instructions, typed items, and ``max_output_tokens``."""

    name: str = RESPONSES
    endpoint: str = "/responses"
    pictures: bool = True
    optional_room: bool = True
    spells: frozenset[type] = frozenset({Off, Effort})
    sse: bool = True

    @override
    def encode(self, request: Request, *, model: str, caps: Caps, cache: PrefixCache) -> Body:
        body: Body = {
            "model": model,
            "input": [item for message in request.messages for item in _items(message)],
            "stream": caps.stream,
            "parallel_tool_calls": caps.tools is ToolCalls.PARALLEL,
        }
        if caps.max_output:
            body["max_output_tokens"] = caps.max_output
        if request.system:
            body["instructions"] = request.system
        if request.tools:
            body["tools"] = [
                {"type": "function", "name": tool.name, "parameters": schema(tool.schema)} for tool in request.tools
            ]
        if cache is PrefixCache.IMPLICIT and request.cache_key:
            body["prompt_cache_key"] = request.cache_key
        if isinstance(caps.thinking, Effort):
            body["reasoning"] = {"effort": caps.thinking.level.value}
        return body

    @override
    def decode(self, payload: bytes) -> Reply:
        document = decoded(payload, where=self.name)
        output = as_list(as_dict(document).get("output"))
        if not output:
            msg = f"{self.name} answered with no items, so nothing was said"
            raise ModelFailed(Failure.PROTOCOL, msg)
        calls = _calls(output)
        stop, ended = _stopped(document, has_calls=bool(calls))
        return Reply(
            text=_said(output),
            calls=calls,
            thoughts=_thoughts(output),
            usage=_usage(document),
            stop=stop,
            ended=ended,
        )

    @override
    async def stream(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[Delta | Reply]:
        """One streamed answer: each word as it arrives, then the reply the words add up to.

        This dialect names every frame instead of putting one shape inside ``delta``: what the model says
        arrives as ``response.output_text.delta``, what it thinks as ``response.reasoning_text.delta``,
        and the answer as a whole — with its calls, its reasoning items and what it cost — comes last in
        ``response.completed``. So nothing is assembled here: the calls are complete items when they
        arrive, and the final document is read by :meth:`decode` like any other body.

        A frame this dialect's reader does not know is not an error: the vocabulary is larger than the two
        parts of an answer (a created, an in-progress, a content-part event, each carrying nothing a
        person reads), and a stream that refused one would break the moment the endpoint added another.
        """
        said: list[str] = []
        thought: list[str] = []
        async for name, data in frames(chunks):
            if name.endswith("output_text.delta"):
                text = as_text(as_dict(document(data, where=f"{self.name} stream")).get("delta"))
                if text:
                    said.append(text)
                    yield Delta(text=text)
            elif name.endswith("reasoning_text.delta"):
                piece = as_text(as_dict(document(data, where=f"{self.name} stream")).get("delta"))
                if piece:
                    thought.append(piece)
                    yield Delta(text=piece, part=Part.THOUGHT)
            elif name.endswith("response.completed"):
                whole = as_dict(document(data, where=f"{self.name} stream")).get("response")
                yield self.decode(msgspec.json.encode(whole))
                return
            elif name.endswith(("response.incomplete", "response.failed")):
                # The two ends that used to leave as a protocol error with the words already on the
                # screen thrown away: an answer cut at its output limit is the commonest stopping
                # there is here, and it arrives as ``incomplete``.
                whole = as_dict(document(data, where=f"{self.name} stream")).get("response")
                yield _ended(whole, said=said, thought=thought)
                return
        msg = f"{self.name} ended its stream without saying the answer was complete"
        raise ModelFailed(Failure.PROTOCOL, msg)

    @override
    def explain(self, payload: bytes) -> str:
        try:
            document = decoded(payload, where=self.name)
        except Exception:  # noqa: BLE001 — an error body that is not JSON is not a worse error
            return payload.decode("utf-8", "replace").strip()
        said = as_dict(document).get("error")
        return said.strip() if isinstance(said, str) else as_text(as_dict(said).get("message"))


def _stopped(document: Any, *, has_calls: bool) -> tuple[Stop, str]:
    """How this answer ended, and the word the endpoint used for it.

    Two inputs, because this dialect splits one fact into two fields: ``status`` says whether the
    answer finished, and ``incomplete_details.reason`` says what it ran out of. What a person reads
    back later is the reason when there is one and the status otherwise.
    """
    status = as_text(as_dict(document).get("status"))
    reason = as_text(as_dict(as_dict(document).get("incomplete_details")).get("reason"))
    if status == "incomplete":
        return incomplete(reason), reason or status
    return canonical(RESPONSES_WORDS, status, has_calls=has_calls), reason or status


def _ended(whole: Any, *, said: list[str], thought: list[str]) -> Reply:
    """An answer that ended without completing: what it managed to say, and the word that ended it.

    The body may carry the items it produced before it stopped, and may carry none — the fragments
    already read are then all there is. Either way what arrived is kept, which is the whole point of
    this path: an answer cut at its limit is one a turn can continue from, and dropping it would
    leave the words on somebody's screen and nothing in the log.
    """
    output = as_list(as_dict(whole).get("output"))
    calls = _calls(output)
    stop, word = _stopped(whole, has_calls=bool(calls))
    return Reply(
        text=_said(output) or "".join(said),
        calls=calls,
        thoughts=_thoughts(output) or tuple(Thought(text=piece) for piece in thought),
        usage=_usage(whole),
        stop=stop,
        ended=word,
    )


def _items(message: AnyMessage) -> list[Body]:
    """One canonical message as the one item this dialect has for it.

    One item each, unlike ``messages``: an answer that asked for two tools becomes an answer item and two
    ``function_call`` items, and each of them is addressed by its own ``call_id`` — so nothing has to be
    folded together at the front of the next turn. A notice is a ``developer`` message and needs no cap to
    say so: this vocabulary has that role and no other for a line the harness says.
    """
    if isinstance(message, User):
        return [{"role": "user", "content": [{"type": "input_text", "text": message.text}]}]
    if isinstance(message, Note):
        return [{"role": "developer", "content": [{"type": "input_text", "text": message.text}]}]
    if isinstance(message, Assistant):
        said: list[Body] = []
        thinking = _thinked(message.thoughts)
        if thinking is not None:
            said.append(thinking)
        if message.text:
            said.append({"role": "assistant", "content": [{"type": "output_text", "text": message.text}]})
        said.extend(
            {"type": "function_call", "call_id": call.id, "name": call.tool, "arguments": call.arguments or "{}"}
            for call in message.calls
        )
        return said
    return [_output(message)]


def _thinked(thoughts: tuple[Thought, ...]) -> Body | None:
    """One round's thinking as the item this dialect reads it back from, or nothing when it had none.

    Not an empty item when the thinking was empty: this endpoint refuses a reasoning item with no part in
    it, and a round that thought nothing is a round that owes nothing.
    """
    parts = [{"type": "reasoning_text", "text": thought.text} for thought in thoughts if thought.text]
    return {"type": "reasoning", "content": parts} if parts else None


def _output(message: Result) -> Body:
    """One tool's answer, with its pictures when there are any."""
    return {"type": "function_call_output", "call_id": message.call, "output": _told(message)}


def _told(message: Result) -> str | list[Body]:
    """What a tool's answer carries: its text, or its text and its pictures when there are any."""
    if not message.pictures:
        return message.text
    told: list[Body] = [{"type": "input_text", "text": message.text}]
    told.extend(
        {
            "type": "input_image",
            "image_url": f"data:{picture.media};base64,{base64.b64encode(picture.data).decode('ascii')}",
        }
        for picture in message.pictures
    )
    return told


def _said(output: list[Any]) -> str:
    """What the answer said: every output text of every message item, in order."""
    said: list[str] = []
    for item in output:
        if as_dict(item).get("type") != "message":
            continue
        said.extend(
            as_text(as_dict(part).get("text"))
            for part in as_list(as_dict(item).get("content"))
            if as_dict(part).get("type") == "output_text"
        )
    return "".join(said)


def _thoughts(output: list[Any]) -> tuple[Thought, ...]:
    """What the answer thought, as the reasoning items it put in front of what it said."""
    return tuple(
        Thought(text=as_text(part.get("text")))
        for item in (as_dict(one) for one in output)
        if item.get("type") == "reasoning"
        for part in (as_dict(one) for one in as_list(item.get("content")))
        if part.get("type") == "reasoning_text" and as_text(part.get("text"))
    )


def _calls(output: list[Any]) -> tuple[Call, ...]:
    """The calls the answer asked for, in the order the items arrived."""
    return tuple(
        Call(
            id=as_text(item.get("call_id")),
            tool=as_text(item.get("name")),
            arguments=as_text(item.get("arguments")),
        )
        for item in (as_dict(one) for one in output)
        if item.get("type") == "function_call"
    )


def _usage(document: Any) -> Usage:
    """What the answer cost, with the cached share this dialect nests one level down."""
    usage = as_dict(as_dict(document).get("usage"))
    details = as_dict(usage.get("input_tokens_details"))
    cached = details.get("cached_tokens")
    return Usage(
        prompt=as_int(usage.get("input_tokens")),
        completion=as_int(usage.get("output_tokens")),
        cached=None if cached is None else as_int(cached),
    )
