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
import json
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
    from collections.abc import AsyncIterator, Mapping
    from typing import Any

    from plyngent.kernel.lm.caps import Caps
    from plyngent.kernel.lm.codec import Body
    from plyngent.kernel.model import AnyMessage, Request, ToolDecl

RESPONSES = "responses"
"""The word a route names this dialect by."""

SEARCH_TOOL = "tool_require"
"""The tool this dialect's ``tool_search_call`` becomes.

This wire has a way for a model to say "show me the tools that match this" and no other; this program has
one tool that shows a group, which is the same request from a model's side. Reading the item as a call of
it keeps one path through the executor, and one answer to "how does a reveal happen".
"""


REASONING_PARTS = frozenset({"reasoning_text", "summary_text"})
"""The part names a thought's text arrives under: the item's own, and the summary's."""

BLANK_THOUGHT = " "
"""What a round that kept no thinking is sent back with, on a request that carries a conversation.

This endpoint pairs every round of a conversation it is continuing with its reasoning, and answers a
request that leaves one out — or that sends an empty ``reasoning_text`` — with ``The `reasoning_text` in
the thinking mode must be passed back to the API``. Any non-empty text is accepted, so a blank part is the
smallest thing that says nothing: a sentence of this file's prose would put words in the model's mouth.
A route that thinks by default is in thinking mode while the file says nothing about thinking at all, so
this is not conditioned on what the request asks for.
"""


class Responses(Codec):
    """``POST {base}/responses``: instructions, typed items, and ``max_output_tokens``."""

    name: str = RESPONSES
    endpoint: str = "/responses"
    pictures: bool = True
    optional_room: bool = True
    spells: frozenset[type] = frozenset({Off, Effort})
    sse: bool = True
    deferral: bool = True

    @override
    def encode(self, request: Request, *, model: str, caps: Caps, cache: PrefixCache) -> Body:
        body: Body = {
            "model": model,
            "input": [
                item
                for message in request.messages
                for item in _items(message, {tool.name: tool for tool in request.tools})
            ],
            "stream": caps.stream,
            "parallel_tool_calls": caps.tools is ToolCalls.PARALLEL,
        }
        if caps.max_output:
            body["max_output_tokens"] = caps.max_output
        if request.system:
            body["instructions"] = request.system
        if request.tools:
            body["tools"] = [
                {"type": "function", "name": tool.name, "parameters": schema(tool.schema)}
                for tool in request.tools
                if not tool.deferred
            ]
            if any(tool.deferred for tool in request.tools):
                # The model's half of a deferred block: it asks, and the answer says what it found. Without
                # this item the endpoint has no word for "these declarations became usable", and a deferred
                # tool would stay uncallable however many results came back.
                body["tools"].append({"type": "tool_search"})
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
            thoughts=_thoughts(document),
            usage=_usage(document),
            stop=stop,
            ended=ended,
        )

    @override
    async def stream(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[Delta | Reply]:
        """One streamed answer: each word as it arrives, then the reply the words add up to.

        This dialect names every frame, and puts no one shape inside ``delta``: what the model says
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
            elif name.endswith(("reasoning_text.delta", "reasoning_summary_text.delta")):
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
        raise ModelFailed(Failure.STREAM, msg)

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
        thoughts=_thoughts(whole) or tuple(Thought(text=piece) for piece in thought),
        usage=_usage(whole),
        stop=stop,
        ended=word,
    )


def _items(message: AnyMessage, tools: Mapping[str, ToolDecl]) -> list[Body]:
    """One canonical message as the one item this dialect has for it.

    One item each, unlike ``messages``: an answer that asked for two tools becomes an answer item and two
    ``function_call`` items, and each of them is addressed by its own ``call_id`` — so nothing has to be
    folded together at the front of the next turn. A notice is a ``developer`` message and needs no cap to
    say so: this vocabulary has that role and no other for a line the harness says.

    ``tools`` is this request's declarations, and only a reveal needs them: a search's answer names the
    tools it found, and a name without its schema is not a definition the model could call.
    """
    if isinstance(message, User):
        return [{"role": "user", "content": [{"type": "input_text", "text": message.text}]}]
    if isinstance(message, Note):
        return [{"role": "developer", "content": [{"type": "input_text", "text": message.text}]}]
    if isinstance(message, Assistant):
        said: list[Body] = []
        if message.thoughts or message.text or message.calls:
            said.append(_thinked(message.thoughts))
        if message.text:
            # Reconstructed history lacks the id and status of a complete output message.
            said.append({"role": "assistant", "content": message.text})
        said.extend(
            {"type": "function_call", "call_id": call.id, "name": call.tool, "arguments": call.arguments or "{}"}
            for call in message.calls
        )
        return said
    return [_output(message, tools)]


def _thinked(thoughts: tuple[Thought, ...]) -> Body:
    """One round's thinking as the item this dialect reads it back from.

    A round that kept none is sent back with a blank line in it (:data:`BLANK_THOUGHT`): the item is what
    the endpoint counts as passing the reasoning back, and a round without one is the request it refuses.
    """
    parts = [{"type": "reasoning_text", "text": thought.text} for thought in thoughts if thought.text]
    return {"type": "reasoning", "content": parts or [{"type": "reasoning_text", "text": BLANK_THOUGHT}]}


def _output(message: Result, tools: Mapping[str, ToolDecl]) -> Body:
    """One tool's answer, with its pictures when there are any.

    A result that made tools usable is written as ``tool_search_output``: on this dialect a reveal is the
    client's half of a search the model asked for, and a deferred declaration became usable only when this
    item came back. The tools it names are written as full definitions, taken from this request's own
    declarations — a name alone would be an answer the model cannot call.
    """
    if message.reached:
        return {
            "type": "tool_search_output",
            "call_id": message.call,
            "query": message.reached[0].group,
            "tools": [
                {"type": "function", "name": tool.name, "parameters": schema(tool.schema)}
                for reach in message.reached
                for tool in (_declared(tools, name) for name in reach.tools)
                if tool is not None
            ],
        }
    return {"type": "function_call_output", "call_id": message.call, "output": _told(message)}


def _declared(tools: Mapping[str, ToolDecl], name: str) -> ToolDecl | None:
    """This request's declaration of one name, or ``None`` when it came from a provider's group.

    A provider's tools are not in the block ahead of time, so a reveal may name one this request never
    declared. It is left out of the search's answer: an empty schema is a definition with no arguments, and
    a call to it is refused.
    """
    return tools.get(name)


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


def _thoughts(document: Any) -> tuple[Thought, ...]:
    """What the answer thought, from whichever of the two places the document keeps it in.

    This endpoint's document has a ``reasoning`` field of its own, whose ``content`` and ``summary`` part
    lists hold the whole chain-of-thought, and the answer's ``output`` carries ``reasoning`` items beside
    what the round said. The field is read first: a document with both would otherwise say the same text
    twice, and the field is the one that holds all of it.
    """
    whole = as_dict(document)
    field = _reasoned(as_dict(whole.get("reasoning")))
    if field:
        return tuple(Thought(text=text) for text in field)
    return tuple(
        Thought(text=text)
        for item in (as_dict(one) for one in as_list(whole.get("output")))
        if item.get("type") == "reasoning"
        for text in _reasoned(item)
    )


def _reasoned(item: dict[str, Any]) -> list[str]:
    """The text of one reasoning block list, in the order the parts arrived.

    Two part names, because the vocabulary is the endpoint's: ``reasoning_text`` inside an item and
    ``summary_text`` in a summary are the same thought written twice over, and an empty part is not a
    thought at all.
    """
    parts = as_list(item.get("content")) + as_list(item.get("summary"))
    return [
        as_text(as_dict(part).get("text"))
        for part in (as_dict(one) for one in parts)
        if part.get("type") in REASONING_PARTS and as_text(as_dict(part).get("text"))
    ]


def _calls(output: list[Any]) -> tuple[Call, ...]:
    """The calls the answer asked for, in the order the items arrived.

    A ``tool_search_call`` is one of them, and it is read as a call of ``tool_require``: that is the tool
    this program has for "show me a group", and the query a search carries is a group's name or a phrase
    that names none — which that tool already answers by listing the groups there are. A call keeps one
    path through the executor, and one answer to "how does a reveal happen", whichever dialect asked.
    """
    found: list[Call] = []
    for item in (as_dict(one) for one in output):
        kind = item.get("type")
        if kind == "function_call":
            found.append(
                Call(
                    id=as_text(item.get("call_id")),
                    tool=as_text(item.get("name")),
                    arguments=as_text(item.get("arguments")),
                )
            )
        elif kind == "tool_search_call":
            found.append(
                Call(
                    id=as_text(item.get("call_id")),
                    tool=SEARCH_TOOL,
                    arguments=json.dumps({"group": as_text(item.get("query"))}),
                )
            )
    return tuple(found)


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
