"""The streamed answer: a body that arrives in frames, read into fragments and then into one reply.

A stream is the one thing about a dialect that is not a pure function of one document, so it is here
with the rest of the dialect's business: what it needs is a *chunk boundary* in
the wrong place, and no server produces one on demand. The framing is shared (`codec.frames`) and what a
frame means is the dialect's, which is the split these tests are about — a chunk can be cut inside a
character, and a call arrives in pieces that only make sense once they are joined.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from plyngent.kernel.failure import Failure
from plyngent.kernel.lm import DIALECTS, Chat, Messages, Responses
from plyngent.kernel.lm.codec import frames
from plyngent.kernel.model import Call, Delta, ModelFailed, Part, Reply, Stop, Thought

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

SSE = (
    b'data: {"choices":[{"delta":{"content":"Hel"},"index":0}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"lo"},"index":0}]}\n\n'
    b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function",'
    b'"function":{"name":"read_file","arguments":"{\\"pa"}}]},"index":0}]}\n\n'
    b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"th\\": \\"a\\"}"}}]},'
    b'"index":0}]}\n\n'
    b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls","index":0}]}\n\n'
    b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3,'
    b'"prompt_tokens_details":{"cached_tokens":4}}}\n\n'
    b"data: [DONE]\n\n"
)
"""One streamed answer, in the frames this dialect sends: two fragments, a call in pieces, the reason it
stopped, what it cost, and the endpoint's own full stop.
"""


async def _chunks(*parts: bytes) -> AsyncIterator[bytes]:
    """A body, in the pieces a network happened to deliver it in."""
    for part in parts:
        yield part
        await asyncio.sleep(0)


async def test_a_streamed_answer_is_fragments_and_then_the_reply_they_add_up_to() -> None:
    pieces = [piece async for piece in Chat().stream(_chunks(SSE))]
    answer = pieces[-1]

    assert [piece.text for piece in pieces if isinstance(piece, Delta)] == ["Hel", "lo"], "each word as it arrived"
    assert isinstance(answer, Reply), "the last value is the answer, so a reader that ignores the rest is right"
    assert answer.text == "Hello"
    assert answer.calls == (Call(id="c1", tool="read_file", arguments='{"path": "a"}'),), (
        "a call spelled one fragment at a time is assembled, not guessed at"
    )
    assert (answer.usage.prompt, answer.usage.completion, answer.usage.cached) == (10, 3, 4), (
        "a streamed answer still says what it cost, when it is asked to"
    )
    assert answer.stop is Stop.CALLS, "asking for a tool is finishing, not being cut off"


async def test_a_frame_split_across_three_chunks_is_still_one_frame() -> None:
    """The framing follows what the transport delivered."""
    torn = [SSE[:97], SSE[97:98], SSE[98:]]

    frames_read = [data async for _name, data in frames(_chunks(*torn))]

    assert len(frames_read) == 7, "one frame per event, however the bytes arrived"
    assert '"Hel"' in frames_read[0]


async def test_a_frame_split_inside_a_character_does_not_mangle_it() -> None:
    """A line is decoded only once it is whole: a stream that mangles one character is a stream nobody
    can trust with a paragraph of Chinese."""
    body = 'data: {"choices":[{"delta":{"content":"你好"}}]}\n\n'.encode()
    cut = body.index("你".encode()) + 1

    frames_read = [data async for _name, data in frames(_chunks(body[:cut], body[cut:]))]

    assert len(frames_read) == 1
    assert "你好" in frames_read[0]


async def test_a_streamed_answer_says_its_thinking_before_its_words() -> None:
    """A thought is a fragment of its own half: same stream, same reply, and the two never mix.

    A vendor that streams ``reasoning_content`` says it in the same frames as the answer, so the only
    thing that keeps them apart is the half the fragment belongs to.
    """
    body = (
        b'data: {"choices":[{"delta":{"reasoning_content":"hm"}}]}\n\n'
        b'data: {"choices":[{"delta":{"reasoning_content":"m"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n"
    )

    pieces = [piece async for piece in Chat().stream(_chunks(body))]
    answer = pieces[-1]

    assert [(piece.part, piece.text) for piece in pieces if isinstance(piece, Delta)] == [
        (Part.THOUGHT, "hm"),
        (Part.THOUGHT, "m"),
        (Part.TEXT, "ok"),
    ]
    assert isinstance(answer, Reply)
    assert answer.text == "ok"
    assert answer.thoughts == (Thought(text="hmm"),), "what was thought is one thought once the stream ends"


async def test_a_stream_that_is_not_json_is_a_protocol_failure_naming_the_stream() -> None:
    with pytest.raises(ModelFailed) as failed:
        _ = [piece async for piece in Chat().stream(_chunks(b"data: not json at all\n\n"))]

    assert failed.value.failure is Failure.PROTOCOL
    assert "chat-completions stream" in failed.value.says


RESPONSES_SSE = (
    b"event: response.created\n"
    b'data: {"type":"response.created","response":{"id":"r1"}}\n\n'
    b"event: response.reasoning_text.delta\n"
    b'data: {"type":"response.reasoning_text.delta","delta":"hm"}\n\n'
    b"event: response.output_text.delta\n"
    b'data: {"type":"response.output_text.delta","delta":"Hel"}\n\n'
    b"event: response.output_text.delta\n"
    b'data: {"type":"response.output_text.delta","delta":"lo"}\n\n'
    b"event: response.completed\n"
    b'data: {"type":"response.completed","response":{"output":['
    b'{"type":"reasoning","content":[{"type":"reasoning_text","text":"hm"}]},'
    b'{"type":"message","content":[{"type":"output_text","text":"Hello"}]},'
    b'{"type":"function_call","call_id":"c1","name":"read_file","arguments":"{}"}'
    b'],"usage":{"input_tokens":10,"output_tokens":3,"input_tokens_details":{"cached_tokens":4}}}}\n\n'
)
"""One streamed ``responses`` answer: the parts of it as named events, and the whole of it last."""


async def test_a_responses_summary_streams_before_the_answer() -> None:
    stream = RESPONSES_SSE.replace(b"reasoning_text.delta", b"reasoning_summary_text.delta")
    stream = stream.replace(b'"content":[{"type":"reasoning_text"', b'"summary":[{"type":"summary_text"')
    pieces = [piece async for piece in Responses().stream(_chunks(stream))]
    assert pieces[0] == Delta(text="hm", part=Part.THOUGHT)
    answer = pieces[-1]
    assert isinstance(answer, Reply)
    assert answer.thoughts == (Thought(text="hm"),)


async def test_a_responses_stream_is_the_same_fragments_and_reply_as_any_other() -> None:
    """The dialect names its frames differently and means the same two things by them."""
    pieces = [piece async for piece in Responses().stream(_chunks(RESPONSES_SSE))]
    answer = pieces[-1]

    assert [(piece.part, piece.text) for piece in pieces if isinstance(piece, Delta)] == [
        (Part.THOUGHT, "hm"),
        (Part.TEXT, "Hel"),
        (Part.TEXT, "lo"),
    ]
    assert isinstance(answer, Reply)
    assert answer.text == "Hello", "the answer is read from the document that completed it"
    assert answer.calls == (Call(id="c1", tool="read_file", arguments="{}"),), "a call is a whole item here"
    assert answer.thoughts == (Thought(text="hm"),)
    assert (answer.usage.prompt, answer.usage.completion, answer.usage.cached) == (10, 3, 4)


async def test_a_responses_stream_that_never_completes_is_a_stream_failure() -> None:
    """The frame that says the answer is done never came: the request was right and the answer was not."""
    body = b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"x"}\n\n'

    with pytest.raises(ModelFailed) as failed:
        _ = [piece async for piece in Responses().stream(_chunks(body))]

    assert failed.value.failure is Failure.STREAM
    assert "responses ended its stream" in failed.value.says


MESSAGES_SSE = (
    b"event: message_start\n"
    b'data: {"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":0}}}\n\n'
    b"event: content_block_start\n"
    b'data: {"type":"content_block_start","index":0,'
    b'"content_block":{"type":"thinking","thinking":""}}\n\n'
    b"event: content_block_delta\n"
    b'data: {"type":"content_block_delta","index":0,'
    b'"delta":{"type":"thinking_delta","thinking":"hm"}}\n\n'
    b"event: content_block_start\n"
    b'data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n\n'
    b"event: content_block_delta\n"
    b'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hel"}}\n\n'
    b"event: content_block_delta\n"
    b'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"lo"}}\n\n'
    b"event: content_block_start\n"
    b'data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"c1",'
    b'"name":"read_file","input":{}}}\n\n'
    b"event: content_block_delta\n"
    b'data: {"type":"content_block_delta","index":2,'
    b'"delta":{"type":"input_json_delta","partial_json":"{\\"pa\\""}}\n\n'
    b"event: content_block_delta\n"
    b'data: {"type":"content_block_delta","index":2,'
    b'"delta":{"type":"input_json_delta","partial_json":": \\"a\\"}"}}\n\n'
    b"event: message_delta\n"
    b'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},'
    b'"usage":{"output_tokens":3}}\n\n'
    b"event: message_stop\n"
    b'data: {"type":"message_stop"}\n\n'
)
"""One streamed ``messages`` answer: a block announced before its fragments, and its halves apart."""


async def test_a_messages_stream_assembles_a_call_out_of_its_block() -> None:
    """A call is complete only when its block is, which is why it is read at the end."""
    pieces = [piece async for piece in Messages().stream(_chunks(MESSAGES_SSE))]
    answer = pieces[-1]

    assert [(piece.part, piece.text) for piece in pieces if isinstance(piece, Delta)] == [
        (Part.THOUGHT, "hm"),
        (Part.TEXT, "Hel"),
        (Part.TEXT, "lo"),
    ]
    assert isinstance(answer, Reply)
    assert answer.text == "Hello"
    assert answer.calls == (Call(id="c1", tool="read_file", arguments='{"pa": "a"}'),), (
        "the arguments are the fragments joined, not the empty object the block began with"
    )
    assert answer.thoughts == (Thought(text="hm"),)
    assert (answer.usage.prompt, answer.usage.completion) == (10, 3), (
        "the prompt half comes with the start and the completion half with the delta"
    )
    assert answer.stop is Stop.CALLS, "asking for a tool is finishing, not being cut off"


async def test_a_messages_stream_that_never_stops_is_a_stream_failure() -> None:
    """The frame that ends the message never came, so the answer is not one anything can be read from.

    It is its own kind of trouble: nothing about the request was wrong,
    and the same request asked again may answer. That is what the retry decides on.
    """
    body = b'event: message_start\ndata: {"type":"message_start","message":{}}\n\n'

    with pytest.raises(ModelFailed) as failed:
        _ = [piece async for piece in Messages().stream(_chunks(body))]

    assert failed.value.failure is Failure.STREAM
    assert "messages ended its stream" in failed.value.says


RESPONSES_CUT = (
    b"event: response.output_text.delta\n"
    b'data: {"type":"response.output_text.delta","delta":"half a sen"}\n\n'
    b"event: response.incomplete\n"
    b'data: {"type":"response.incomplete","response":{"status":"incomplete",'
    b'"incomplete_details":{"reason":"max_output_tokens"},'
    b'"output":[{"type":"message","content":[{"type":"output_text","text":"half a sen"}]}],'
    b'"usage":{"input_tokens":7,"output_tokens":64}}}\n\n'
)
"""A ``responses`` answer cut at its output limit: the words as they arrived, then the end that says so."""


async def test_an_answer_cut_at_the_limit_is_kept_and_named() -> None:
    """The commonest way to be cut here used to leave as a protocol error with the words thrown away.

    A ``responses`` answer that ran out of room ends ``incomplete``, and everything before that frame
    is what somebody was already reading. What arrived is kept, and the reason is the one the
    endpoint gave.
    """
    pieces = [piece async for piece in Responses().stream(_chunks(RESPONSES_CUT))]
    answer = pieces[-1]

    assert isinstance(answer, Reply)
    assert answer.text == "half a sen"
    assert (answer.stop, answer.ended) == (Stop.LENGTH, "max_output_tokens")
    assert answer.usage.completion == 64


async def test_a_failed_response_is_an_end_and_not_a_protocol_error() -> None:
    """The other end this dialect names: the endpoint says the answer failed, and that is the answer."""
    body = b'event: response.failed\ndata: {"type":"response.failed","response":{"status":"failed","output":[]}}\n\n'

    pieces = [piece async for piece in Responses().stream(_chunks(body))]
    answer = pieces[-1]

    assert isinstance(answer, Reply)
    assert (answer.stop, answer.ended) == (Stop.FAILED, "failed")
    assert answer.text == ""


async def test_every_dialect_here_can_read_a_stream() -> None:
    """``Caps.stream`` defaults on, so a dialect that could not read one would make that default a lie."""
    assert [codec.name for codec in DIALECTS if not codec.sse] == [], (
        "a dialect filed here that cannot read a stream has to say so, and none now does"
    )
