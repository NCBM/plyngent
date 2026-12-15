"""The messages dialect: a system prompt of its own, and a conversation of content blocks.

Where ``chat`` flattens a conversation into roles, this one keeps it as blocks: an assistant turn is a
list that may hold text and the calls it asked for *in one message*, and a tool's answer is a
``tool_result`` block inside a **person's** message, with no message of its own. Two consequences
shape this file:

* **A run of results is one message.** Consecutive tool answers have to arrive together, because this
  dialect wants one turn of each speaker at a time; the merge is here, since
  "what counts as one turn" is the dialect's opinion.
* **A picture has a channel, and it is inside a tool's answer.** So ``pictures`` is ``True``: a result
  whose pixels were fetched carries them here as an ``image`` block beside the text, base64-encoded,
  which is what lets a route on this dialect honestly claim ``Caps.pictures``.

Two more things are this dialect's alone and are read off ``Caps``: ``max_tokens`` is **required** — there
is no request without it, so a route that speaks this wire may not ask for no limit and is refused where
the file is read (:attr:`~plyngent.kernel.lm.codec.Codec.optional_room`) — and thinking is written either
as a token budget or as the model's own choice, where ``responses`` carries an effort level and a chat
template a switch.
Asking is one thing and what comes back is another: what an answer thinks is the one thing this dialect
refuses to see dropped, since the next round carries it, signature and all, because a round whose
thinking went missing is a round the endpoint will not read.
"""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING, override

import msgspec
from msgspec.structs import replace

from plyngent.kernel.failure import Failure
from plyngent.kernel.lm.caps import PromptUpdate
from plyngent.kernel.lm.codec import (
    Codec,
    as_dict,
    as_int,
    as_list,
    as_text,
    decoded,
    document,
    frames,
    schema,
    spelled,
)
from plyngent.kernel.lm.route import PrefixCache
from plyngent.kernel.lm.stop import MESSAGES_WORDS, canonical
from plyngent.kernel.lm.thinking import Adaptive, Budget, Off
from plyngent.kernel.model import (
    Assistant,
    Call,
    Delta,
    ModelFailed,
    Note,
    Part,
    Reply,
    Result,
    Thought,
    Usage,
    User,
)
from plyngent.kernel.toolresult import Status

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import Any

    from plyngent.kernel.lm.caps import Caps
    from plyngent.kernel.lm.codec import Body
    from plyngent.kernel.lm.thinking import ThinkingSpec
    from plyngent.kernel.model import AnyMessage, Request

MESSAGES = "messages"
"""The word a route names this dialect by."""


class Messages(Codec):
    """``POST {base}/messages``: a system prompt, content blocks, and ``max_tokens`` always."""

    name: str = MESSAGES
    endpoint: str = "/messages"
    pictures: bool = True
    spells: frozenset[type] = frozenset({Off, Budget, Adaptive})
    sse: bool = True
    deferral: bool = True

    @override
    def encode(self, request: Request, *, model: str, caps: Caps, cache: PrefixCache) -> Body:
        body: Body = {
            "model": model,
            "messages": _messages(request.messages, caps=caps),
            "max_tokens": caps.max_output,
            "stream": caps.stream,
        }
        if request.system:
            body["system"] = _system(request.system, cache)
        if request.tools:
            body["tools"] = _tools(request, cache)
        thought = _thinking(caps.thinking)
        if thought is not None:
            body["thinking"] = thought
        return body

    @override
    def decode(self, payload: bytes) -> Reply:
        document = decoded(payload, where=self.name)
        blocks = as_dict(document).get("content")
        if not isinstance(blocks, list):
            msg = f"{self.name} answered with content that is not a list of blocks"
            raise ModelFailed(Failure.PROTOCOL, msg)
        calls = _calls(blocks)
        ended = as_text(as_dict(document).get("stop_reason"))
        return Reply(
            text=_said(blocks),
            calls=calls,
            thoughts=_thoughts(blocks),
            usage=_usage(document),
            stop=canonical(MESSAGES_WORDS, ended, has_calls=bool(calls)),
            ended=ended,
        )

    @override
    async def stream(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[Delta | Reply]:
        """One streamed answer: each word as it arrives, then the reply the words add up to.

        This dialect names its frames after the part of the response they are about
        (``message_start``, ``content_block_start``, ``content_block_delta``, ``message_delta``,
        ``message_stop``), and a block is announced before its fragments come. So the answer is assembled
        here: a ``text`` block's ``text_delta`` is what the model says, a ``thinking`` block's
        ``thinking_delta`` is what it thinks, and a ``tool_use`` block's ``input_json_delta`` is its
        arguments — which is why the calls are read at the end, out of the blocks, and a call is complete
        only when its block is.

        ``message_start`` carries the usage's prompt half and ``message_delta`` the completion half and
        the stop reason, so the two are read where they arrive. A frame that says nothing a person reads
        is skipped, and one that is an ``error`` is a stream this build cannot finish.
        """
        gathered = _Gathered()
        async for name, data in frames(chunks):
            frame = as_dict(document(data, where=f"{self.name} stream"))
            if name == "error":
                raise ModelFailed(Failure.PROTOCOL, self.explain(data.encode("utf-8")))
            for piece in gathered.take(name, frame):
                yield piece
            if name == "message_stop":
                break
        else:
            msg = f"{self.name} ended its stream without saying the message was complete"
            raise ModelFailed(Failure.STREAM, msg)
        yield gathered.reply()

    @override
    def explain(self, payload: bytes) -> str:
        try:
            document = decoded(payload, where=self.name)
        except Exception:  # noqa: BLE001 — an error body that is not JSON is not a worse error
            return payload.decode("utf-8", "replace").strip()
        said = as_dict(document).get("error")
        return said.strip() if isinstance(said, str) else as_text(as_dict(said).get("message"))


def _thinking(thinking: ThinkingSpec) -> Body | None:
    """This dialect's one field for being asked to think: a budget, or the model's own choice.

    ``None`` when the shape is ``Off``, because "nothing to say" and "say nothing" are one thing here: a
    field carrying an empty value is a shape the endpoint did not ask for, and a prefix somebody caches
    would have to carry it.
    """
    if isinstance(thinking, Budget):
        return {"type": "enabled", "budget_tokens": thinking.tokens}
    if isinstance(thinking, Adaptive):
        return {"type": "adaptive"}
    return None


def _messages(history: tuple[AnyMessage, ...], *, caps: Caps) -> list[Body]:
    """The conversation, with neighbouring turns of one speaker folded into one message.

    The fold is not a convenience: this dialect takes turns, so two tool results that arrived as two
    canonical messages are one thing it must be told together — and a result followed by a person's line
    is still the person speaking once.

    A reminder of the harness's is the one message that may stand at instruction level, and
    :func:`_as_prompt` says when. Everywhere else it is a block of the turn it was said in.
    """
    built: list[Body] = []
    for message in history:
        if isinstance(message, Note) and _as_prompt(caps, built):
            built.append({"role": "system", "content": [{"type": "text", "text": message.text}]})
            continue
        role, blocks = _spoke(message)
        last = built[-1] if built else None
        if last is not None and last.get("role") == role:
            # ``as_list`` answers the list that is there, so the extend lands on the message already built.
            as_list(last.get("content")).extend(blocks)
            continue
        built.append({"role": role, "content": blocks})
    return built


def _as_prompt(caps: Caps, built: list[Body]) -> bool:
    """Whether the harness's next reminder may stand as a prompt update where it falls.

    Two facts decide it, and both have to hold. The model has to read a ``system`` message after the front
    of the conversation as a prompt at all (:attr:`Caps.prompt_update`), and the reminder has to fall
    where this dialect allows one: after a turn of the person's — a tool result is one — and never first,
    because the first message is the front.

    A reminder that fails either one keeps the shape this dialect gave it before: a block of the turn it
    was said in, with the marker in its text saying whose words those are.
    """
    if caps.prompt_update is not PromptUpdate.IN_HISTORY or not built:
        return False
    return built[-1].get("role") == "user"


def _spoke(message: AnyMessage) -> tuple[str, list[Body]]:
    """One canonical message as the speaker it was and the blocks it said."""
    if isinstance(message, Note):
        # The harness has no role of its own here, so it speaks as the person does — and the marker in
        # the text is what keeps the two apart. Folding a reminder into the turn it follows is the shape
        # ``_as_prompt`` leaves when the model was never said to read a later ``system`` as a prompt.
        return "user", [{"type": "text", "text": message.text}]
    if isinstance(message, User):
        return "user", [{"type": "text", "text": message.text}]
    if isinstance(message, Assistant):
        blocks: list[Body] = [_thought(thought) for thought in message.thoughts]
        if message.text:
            blocks.append({"type": "text", "text": message.text})
        blocks.extend(
            {"type": "tool_use", "id": call.id, "name": call.tool, "input": spelled(call.arguments)}
            for call in message.calls
        )
        return "assistant", blocks
    return "user", [_result(message)]


def _thought(thought: Thought) -> Body:
    """One thought as this dialect's block for it, in whichever of the two forms it arrived in.

    A thought comes back with the signature it was signed with, because that is what makes it the same
    thought to whoever reads it; one that was redacted has no text this build could read and is handed
    back as the ciphertext it is. Both are written first in the message, which is where a thinking block
    has to be for the endpoint to recognise the round.
    """
    if thought.sealed:
        return {"type": "redacted_thinking", "data": thought.sealed}
    return {"type": "thinking", "thinking": thought.text, "signature": thought.signature}


def _result(message: Result) -> Body:
    """One tool's answer as this dialect's ``tool_result`` block, pictures and all.

    ``is_error`` is written because this dialect has the word and the status already says it: a result
    that failed reads as a failure to the model, and never as prose that happens to start with a dash.

    A reveal travels here as ``tool_reference`` blocks. That is this dialect's word for "these tools are
    callable from now on", and it is the half that makes a deferred block usable at all: the declarations
    were in front of the prompt from the first request, so the model has their schemas and this is what
    permits the call.
    """
    said: Body = {"type": "tool_result", "tool_use_id": message.call, "content": _told(message)}
    if message.status in {Status.REFUSED, Status.FAILED}:
        said["is_error"] = True
    return said


def _told(message: Result) -> str | list[Body]:
    """What a tool's answer carries: its text, its pictures, and the tools it made callable.

    Text stays a string when there is nothing beside it, because that is the shorter thing to write and
    the one every provider reads most reliably. A reference comes first when there is one: it is what the
    blocks after it are now allowed to rely on.
    """
    if not message.reached and not message.pictures:
        return message.text
    blocks: list[Body] = [
        {"type": "tool_reference", "tool_name": tool} for reach in message.reached for tool in reach.tools
    ]
    if message.text:
        blocks.append({"type": "text", "text": message.text})
    blocks.extend(
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": picture.media,
                "data": base64.b64encode(picture.data).decode("ascii"),
            },
        }
        for picture in message.pictures
    )
    return blocks


def _system(prompt: str, cache: PrefixCache) -> str | list[Body]:
    """The prompt that is not the conversation, in the shape the cache mechanism wants.

    A plain string unless a breakpoint is asked for: a marker has to sit *on* a block, and the place
    after the system prompt is where a cached prefix belongs — everything before it (the tools, this
    prompt) never moves, and everything after it is the conversation, which does.
    """
    if cache is not PrefixCache.BREAKPOINT:
        return prompt
    return [{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}]


def _tools(request: Request, cache: PrefixCache) -> list[Body]:
    """The tool block, with the breakpoint on the last entry an endpoint will cache.

    ``defer_loading`` marks a declaration this request makes without letting the model use it yet: the
    group is named and its schema travels, and it becomes callable when the conversation reveals it. Those
    entries are **not cacheable** — the endpoint refuses a marker on one — so the breakpoint goes on the
    last entry that is not deferred, and a block made only of deferred ones carries none at all.
    """
    built: list[Body] = []
    for tool in request.tools:
        one: Body = {"name": tool.name, "input_schema": schema(tool.schema)}
        if tool.deferred:
            one["defer_loading"] = True
        built.append(one)
    plain = [one for one in built if not one.get("defer_loading")]
    if cache is PrefixCache.BREAKPOINT and not request.system and plain:
        plain[-1]["cache_control"] = {"type": "ephemeral"}
    return built


def _said(blocks: Any) -> str:
    """What the answer said: every text block, in order."""
    return "".join(
        as_text(as_dict(block).get("text")) for block in as_list(blocks) if as_dict(block).get("type") == "text"
    )


def _thoughts(blocks: Any) -> tuple[Thought, ...]:
    """What the answer thought, in the order the blocks arrived.

    Two block kinds and both are kept: a ``thinking`` block is text this build can read *and* a signature
    only the endpoint can, and a ``redacted_thinking`` block is ciphertext neither can — but both have to
    be given back with the round, so neither may be dropped for being unreadable.
    """
    kept: list[Thought] = []
    for block in (as_dict(one) for one in as_list(blocks)):
        if block.get("type") == "thinking":
            kept.append(Thought(text=as_text(block.get("thinking")), signature=as_text(block.get("signature"))))
        elif block.get("type") == "redacted_thinking":
            kept.append(Thought(sealed=as_text(block.get("data"))))
    return tuple(kept)


def _calls(blocks: Any) -> tuple[Call, ...]:
    """The calls the answer asked for, in the order the blocks arrived."""
    return tuple(
        Call(
            id=as_text(block.get("id")),
            tool=as_text(block.get("name")),
            arguments=_spelled(block.get("input")),
        )
        for block in (as_dict(one) for one in as_list(blocks))
        if block.get("type") == "tool_use"
    )


def _spelled(one: Any) -> str:
    """A call's arguments as the text the canonical model keeps them in."""
    return one if isinstance(one, str) else _encoded(one)


def _encoded(one: Any) -> str:
    """Any JSON value as the text it is, which is what a call's arguments are once they arrive."""
    return msgspec.json.encode(one).decode("utf-8")


class _Gathered:
    """One streamed answer of this dialect, as the parts of it that have arrived so far.

    A frame is one event of the response's own vocabulary, and this is where each becomes the thing a
    turn reads: the words, the thinking, and the blocks a call is assembled from. The class exists so
    that :meth:`Messages.stream` is a loop over frames and nothing else — a frame's meaning is here, and
    the reading of the loop stays one screen long.
    """

    def __init__(self) -> None:
        self.said: list[str] = []
        self.thought: list[str] = []
        self.blocks: dict[int, dict[str, Any]] = {}
        self.spelled: dict[int, list[str]] = {}
        self.usage: Usage = Usage()
        self.ended: str = ""

    def take(self, name: str, frame: dict[str, Any]) -> tuple[Delta, ...]:
        """One frame, read into what it adds — and the fragment it is, when it is one.

        A ``content_block_delta`` is the only frame that is a fragment of an answer, and which fragment
        it is, is the delta's own ``type``: text, thinking, or a piece of a call's arguments, which is
        not a fragment a person reads and so is kept rather than yielded.
        """
        if name == "message_start":
            self.usage = _usage(as_dict(frame.get("message")))
        elif name == "content_block_start":
            self._began(frame)
        elif name == "content_block_delta":
            return self._delta(frame)
        elif name == "message_delta":
            self.usage = replace(self.usage, completion=as_int(as_dict(frame.get("usage")).get("output_tokens")))
            self.ended = as_text(as_dict(frame.get("delta")).get("stop_reason"))
        return ()

    def reply(self) -> Reply:
        """The answer the frames added up to, read the way a whole body is."""
        calls = _streamed_calls(self.blocks, self.spelled)
        return Reply(
            text="".join(self.said),
            calls=calls,
            thoughts=tuple(Thought(text=piece) for piece in self.thought),
            usage=self.usage,
            stop=canonical(MESSAGES_WORDS, self.ended, has_calls=bool(calls)),
            ended=self.ended,
        )

    def _began(self, frame: dict[str, Any]) -> None:
        """One block announced: its id and name, and the arguments it starts with when it is a call."""
        index = as_int(frame.get("index"))
        block = as_dict(frame.get("content_block"))
        self.blocks[index] = block
        if as_text(block.get("type")) == "tool_use":
            self.spelled[index] = [block["input"]] if isinstance(block.get("input"), str) else []

    def _delta(self, frame: dict[str, Any]) -> tuple[Delta, ...]:
        """One fragment of a block: what the model says, what it thinks, or the arguments of a call."""
        delta = as_dict(frame.get("delta"))
        kind = as_text(delta.get("type"))
        if kind == "text_delta":
            text = as_text(delta.get("text"))
            if text:
                self.said.append(text)
                return (Delta(text=text),)
        elif kind == "thinking_delta":
            piece = as_text(delta.get("thinking"))
            if piece:
                self.thought.append(piece)
                return (Delta(text=piece, part=Part.THOUGHT),)
        elif kind == "input_json_delta":
            self.spelled.setdefault(as_int(frame.get("index")), []).append(as_text(delta.get("partial_json")))
        return ()


def _streamed_calls(blocks: dict[int, dict[str, Any]], spelled: dict[int, list[str]]) -> tuple[Call, ...]:
    """The calls a streamed answer asked for, in block order, with the arguments its fragments spelled.

    A ``tool_use`` block arrives with its id and name on ``content_block_start`` and its arguments in
    pieces after it, so the block has the two facts a call is addressed by and the fragments have the one
    it is built from. A block that spelled nothing keeps the ``input`` it began with, which is what an
    endpoint that sends a call whole puts there.
    """
    return tuple(
        Call(
            id=as_text(block.get("id")),
            tool=as_text(block.get("name")),
            arguments="".join(spelled.get(index, [])) or _spelled(block.get("input")),
        )
        for index in sorted(blocks)
        if as_text((block := blocks[index]).get("type")) == "tool_use"
    )


def _usage(document: Any) -> Usage:
    """What the answer cost, with the cached share this dialect reports by name."""
    usage = as_dict(as_dict(document).get("usage"))
    read = usage.get("cache_read_input_tokens")
    return Usage(
        prompt=as_int(usage.get("input_tokens")),
        completion=as_int(usage.get("output_tokens")),
        cached=None if read is None else as_int(read),
    )
