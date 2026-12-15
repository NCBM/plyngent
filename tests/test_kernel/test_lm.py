"""The dialects, as pure functions: a request becomes a body, a body becomes a reply.

A codec has no socket and no clock, so what it does is exactly what these tests do — hand it values and
read the values it answers. That is also why they are here: the four
faces a story stands outside of are a screen, a request, an answer and a disk, and the *body* between
the second and the third is the one thing a story cannot see without a server. Every claim below is a
claim about bytes, and the stories about routes then assert the same bytes arrive at a real server.

Kept to the properties the two dialects must agree about and the places they must not. A dialect's
whole content is "where does this go in *my* JSON", and a test that repeated the JSON back would pin the
spelling.
"""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING, cast

import msgspec
import pytest

from plyngent.kernel.failure import Failure
from plyngent.kernel.lm import (
    DIALECTS,
    Adaptive,
    Budget,
    Caps,
    Chat,
    Codec,
    Effort,
    Level,
    Messages,
    Off,
    PrefixCache,
    Responses,
    Template,
    Toggle,
    ToolCalls,
    codec_named,
)
from plyngent.kernel.lm.caps import NO_LIMIT, PromptUpdate
from plyngent.kernel.lm.codec import of_status, refused
from plyngent.kernel.model import (
    Assistant,
    Call,
    ModelFailed,
    Note,
    Picture,
    Request,
    Result,
    Stop,
    Thought,
    ToolDecl,
    User,
)
from plyngent.kernel.toolresult import Reach, Status
from plyngent.kernel.trail import NOTICE_MARKER

if TYPE_CHECKING:
    from typing import Any

CONVERSATION: tuple[User | Assistant | Result, ...] = (
    User(text="what is in this directory?"),
    Assistant(text="looking", calls=(Call(id="c1", tool="listdir", arguments='{"path":"."}'),)),
    Result(call="c1", tool="listdir", text="a.txt\nb.txt", documents=("d1",)),
)
"""A conversation with one of everything: a person's line, a call, and what the call came back with."""

SYSTEM = "you may not reach: net"
"""The prompt that is not the conversation — one line, which is all this build assembles so far."""

TOOL = ToolDecl(name="listdir", schema=json.dumps({"type": "object", "properties": {"path": {"type": "string"}}}))
"""One tool declaration, as the canonical model keeps it: the schema is JSON text."""


def _request(
    *,
    messages: tuple[User | Assistant | Result, ...] = CONVERSATION,
    system: str = SYSTEM,
    tools: tuple[ToolDecl, ...] = (TOOL,),
) -> Request:
    """The conversation above, as a request a turn would assemble."""
    return Request(
        system=system,
        messages=messages,
        tools=tools,
        route="local",
        cache_key="main:1:0",
    )


def _caps(**given: object) -> Caps:
    """The conservative route: no pictures, one call per answer, a stated ceiling."""
    return Caps(max_output=1024, **given)  # type: ignore[arg-type]


def _body(codec: Codec, request: Request, *, caps: Caps, cache: PrefixCache = PrefixCache.NONE) -> dict[str, Any]:
    """One request as the JSON a server would receive, read back into something a test can walk.

    Through the bytes on purpose: what a dialect promises is a *document*, and the text it becomes is
    what a server actually gets. Reading it back also keeps the assertions about the wire, not
    about the implementation of the encoder.
    """
    written = msgspec.json.encode(codec.encode(request, model="m", caps=caps, cache=cache))
    return cast("dict[str, Any]", msgspec.json.decode(written))


def test_the_two_dialects_are_the_same_conversation() -> None:
    """The same conversation reaches both endpoints: a system line, a call, and an answer to it.

    What differs is only where each of those lives — the prompt is a message in one dialect and a field
    in the other; a call is a member of the assistant message in one and a block inside it in the other;
    a result is a message of its own with a role, or a block inside the person's next turn.
    """
    request = _request()

    chat = _body(Chat(), request, caps=_caps())
    messages = _body(Messages(), request, caps=_caps())

    said = chat["messages"]
    assert isinstance(said, list)
    assert said[0] == {"role": "system", "content": "you may not reach: net"}
    assert said[1] == {"role": "user", "content": "what is in this directory?"}
    assert said[2]["tool_calls"] == [
        {"id": "c1", "type": "function", "function": {"name": "listdir", "arguments": '{"path":"."}'}}
    ]
    assert said[3] == {"role": "tool", "tool_call_id": "c1", "content": "a.txt\nb.txt"}

    assert messages["system"] == "you may not reach: net"
    spoken = messages["messages"]
    assert spoken[0] == {"role": "user", "content": [{"type": "text", "text": "what is in this directory?"}]}
    assert spoken[1]["content"][1] == {"type": "tool_use", "id": "c1", "name": "listdir", "input": {"path": "."}}
    assert spoken[2]["content"] == [{"type": "tool_result", "tool_use_id": "c1", "content": "a.txt\nb.txt"}]


def test_a_notice_is_put_where_each_dialect_has_room_for_it() -> None:
    """the harness speaking takes a role, a developer item, and the person's role — in that order.

    Three answers because the three vocabularies differ: a flat list of roles has a word for "instructions
    below the front", typed items have ``developer``, and the block dialect has no role for it at all — so
    there the notice is a block of the person's turn, and the marker in its text is what keeps the two
    apart.
    """
    note = Note(text=f"{NOTICE_MARKER}\n2 things are still on your list")
    request = _request(messages=(User(text="hi"), note))

    chat = _body(Chat(), request, caps=_caps())["messages"]
    assert chat[2] == {"role": "developer", "content": note.text}

    spoken = _body(Messages(), request, caps=_caps())["messages"]
    assert [block["text"] for block in spoken[0]["content"]] == ["hi", note.text], (
        "this dialect takes turns, so the notice is a block of the turn it was said in"
    )

    items = _body(Responses(), request, caps=_caps())["input"]
    assert items[1] == {"role": "developer", "content": [{"type": "input_text", "text": note.text}]}


def test_the_older_row_puts_a_notice_in_the_role_it_is_named_for() -> None:
    """the two chat rows differ by one word, and the word is the row's name.

    ``chat-completions`` is the newer family, which reserves ``system`` for the front of the list; the
    older one reads ``system`` anywhere. Both are the same codec filed twice, so this is a test of the
    constructor.
    """
    note = Note(text=f"{NOTICE_MARKER}\n2 things are still on your list")
    request = _request(messages=(User(text="hi"), note))

    newer = _body(Chat(), request, caps=_caps())["messages"]
    older = _body(Chat(legacy=True), request, caps=_caps())["messages"]

    assert newer[2] == {"role": "developer", "content": note.text}
    assert older[2] == {"role": "system", "content": note.text}


def test_a_notice_is_a_prompt_where_the_model_reads_one_after_the_front() -> None:
    """A reminder of the harness's stands at instruction level on the models whose row says so.

    The placement is the same rule either way, and it is the dialect's: this one takes turns, so a reminder
    said right after a tool result would otherwise be folded into that result's own message and read as a
    remark on the output. A ``system`` message is its own turn, which is what makes it an instruction.
    """
    note = Note(text=f"{NOTICE_MARKER}\n2 things are still on your list")
    request = _request(
        messages=(
            User(text="two files please"),
            Assistant(text="", calls=(Call(id="c1", tool="read"),)),
            Result(call="c1", tool="read", text="one"),
            note,
        )
    )

    told = _caps(prompt_update=PromptUpdate.IN_HISTORY)
    spoken = _body(Messages(), request, caps=told)["messages"]

    assert [message["role"] for message in spoken] == ["user", "assistant", "user", "system"], (
        "the person's line, the call, the result, and the reminder standing on its own"
    )
    assert spoken[3] == {"role": "system", "content": [{"type": "text", "text": note.text}]}
    assert [block["type"] for block in spoken[2]["content"]] == ["tool_result"], (
        "and the result is not carrying the harness's words as a remark on it"
    )


def test_a_notice_falls_back_to_the_turn_it_was_said_in() -> None:
    """Three ways the prompt level is not available, and each keeps the shape this dialect had before.

    A row that never said (``unknown``), a row that said the prompt is the front (``leading-only``), and a
    reminder with no turn of the person's before it — the front of a conversation has no prompt update to
    be. The marker in the text is what says whose words these are when it stands at the person's level.
    """
    note = Note(text=f"{NOTICE_MARKER}\n2 things are still on your list")
    after_a_result = _request(
        messages=(
            User(text="two files please"),
            Assistant(text="", calls=(Call(id="c1", tool="read"),)),
            Result(call="c1", tool="read", text="one"),
            note,
        )
    )
    at_the_front = _request(messages=(note, User(text="two files please")))

    for caps in (_caps(), _caps(prompt_update=PromptUpdate.LEADING_ONLY)):
        spoken = _body(Messages(), after_a_result, caps=caps)["messages"]
        assert [message["role"] for message in spoken] == ["user", "assistant", "user"], (
            f"{caps.prompt_update}: the reminder stays a block of the turn it was said in"
        )
        assert [block.get("type") for block in spoken[-1]["content"]] == ["tool_result", "text"]
        assert spoken[-1]["content"][1]["text"] == note.text

    first = _body(Messages(), at_the_front, caps=_caps(prompt_update=PromptUpdate.IN_HISTORY))["messages"]
    assert [message["role"] for message in first] == ["user"], "a reminder at the front is the front's own text"
    assert [block["text"] for block in first[0]["content"]] == [note.text, "two files please"]


def test_a_run_of_results_is_one_turn_of_the_person_speaking() -> None:
    """Two calls answered are one message in the dialect that takes turns, and two in the one that does not.

    This is the merge that only one dialect needs, and it is a property of *that* dialect: a model asked
    to take turns is told about both results at once, which is also why the fold has to be here, and not
    in whoever built the conversation.
    """
    request = _request(
        messages=(
            User(text="two files please"),
            Assistant(text="", calls=(Call(id="c1", tool="read"), Call(id="c2", tool="read"))),
            Result(call="c1", tool="read", text="one"),
            Result(call="c2", tool="read", text="two"),
        )
    )

    spoken = _body(Messages(), request, caps=_caps())["messages"]
    assert [message["role"] for message in spoken] == ["user", "assistant", "user"]
    assert [block["type"] for block in spoken[2]["content"]] == ["tool_result", "tool_result"]
    assert [block["tool_use_id"] for block in spoken[2]["content"]] == ["c1", "c2"]

    flat = _body(Chat(), request, caps=_caps())["messages"]
    assert [said["role"] for said in flat[1:]] == ["user", "assistant", "tool", "tool"]


def test_a_failed_answer_reads_as_a_failure_where_the_dialect_has_the_word() -> None:
    """A refused result is marked as one, so the model does not read a failure as prose.

    The status is already the kernel's answer to "how did this go"; a dialect that can carry it carries
    it, and one that cannot says the same thing in the summary the model reads anyway.
    """
    request = _request(
        messages=(
            Assistant(text="", calls=(Call(id="c1", tool="read"),)),
            Result(call="c1", tool="read", text="read: no", status=Status.REFUSED),
        )
    )

    spoken = _body(Messages(), request, caps=_caps())["messages"]
    assert spoken[0]["content"] == [{"type": "tool_use", "id": "c1", "name": "read", "input": {}}]
    assert spoken[1]["content"][0]["is_error"] is True
    assert _body(Chat(), request, caps=_caps())["messages"][2]["role"] == "tool"


def test_a_prefix_key_travels_only_where_the_route_asks_for_one() -> None:
    """Three mechanisms, three bodies: a key, a marker, or nothing at all.

    The marker has to sit *after* the parts that never move — the tools and the system prompt — which is
    why it lands on the system block, and on the last tool when there is no system prompt to carry it.
    """
    request = _request()

    silent = _body(Messages(), request, caps=_caps())
    marked = _body(Messages(), request, caps=_caps(), cache=PrefixCache.BREAKPOINT)
    keyed = _body(Chat(), request, caps=_caps(), cache=PrefixCache.IMPLICIT)

    assert silent["system"] == "you may not reach: net"
    assert marked["system"] == [
        {"type": "text", "text": "you may not reach: net", "cache_control": {"type": "ephemeral"}}
    ]
    assert keyed["prompt_cache_key"] == "main:1:0"
    assert "prompt_cache_key" not in _body(Chat(), request, caps=_caps())

    no_prompt = _request(system="")
    tools_marked = _body(Messages(), no_prompt, caps=_caps(), cache=PrefixCache.BREAKPOINT)
    assert tools_marked["tools"][-1]["cache_control"] == {"type": "ephemeral"}


def test_a_deferred_declaration_travels_marked_and_never_carries_the_breakpoint() -> None:
    """``defer_loading`` names a group this request makes without letting the model call it yet.

    The schema travels with it, because the whole point is that the prefix is written once: what changes
    later is the *permission*, said in the conversation. An endpoint refuses a cache marker on a deferred
    entry, so the breakpoint goes on the last one that is not deferred — and a block made only of deferred
    declarations carries none, which is the case that would otherwise put the marker on the wrong entry.
    """
    plain = ToolDecl(name="listdir", schema=TOOL.schema)
    held = ToolDecl(name="vcs_log", schema=TOOL.schema, deferred=True)

    both = _body(Messages(), _request(system="", tools=(plain, held)), caps=_caps(), cache=PrefixCache.BREAKPOINT)
    only = _body(Messages(), _request(system="", tools=(held,)), caps=_caps(), cache=PrefixCache.BREAKPOINT)

    assert [one.get("defer_loading") for one in both["tools"]] == [None, True], "the flag is on the held one only"
    assert "cache_control" not in both["tools"][-1], "an entry the endpoint will not cache carries no marker"
    assert both["tools"][0]["cache_control"] == {"type": "ephemeral"}, "so the marker moved back to the one it can"
    assert "cache_control" not in only["tools"][0], "a block of only deferred entries carries no marker at all"


def test_a_reveal_travels_as_a_reference_beside_the_text_it_belongs_to() -> None:
    """``tool_reference`` is what makes a deferred declaration callable, and it rides in the tool result.

    The declarations were in front of the prompt from the first request, so what a reveal adds is
    permission — and this dialect's word for it is a block in the answer of the call that did the revealing.
    It comes before the text, because the text is what the model reads next and the reference is what the
    tools it names now rest on.
    """
    reached = Result(
        call="c2",
        tool="tool_require",
        text="showing 2 tools from vcs: vcs_log, vcs_status",
        reached=(Reach(group="vcs", tools=("vcs_log", "vcs_status")),),
    )
    quiet = Result(call="c1", tool="listdir", text="a.txt")

    body = _body(Messages(), _request(messages=(User(text="go"), reached, quiet)), caps=_caps())
    blocks = body["messages"][0]["content"]

    assert blocks[0] == {"type": "text", "text": "go"}
    assert blocks[1:] == [
        {
            "type": "tool_result",
            "tool_use_id": "c2",
            "content": [
                {"type": "tool_reference", "tool_name": "vcs_log"},
                {"type": "tool_reference", "tool_name": "vcs_status"},
                {"type": "text", "text": "showing 2 tools from vcs: vcs_log, vcs_status"},
            ],
        },
        {"type": "tool_result", "tool_use_id": "c1", "content": "a.txt"},
    ], "two results in one message, and the one that revealed nothing is still a string"


def test_a_deferred_block_declares_the_search_a_model_asks_with() -> None:
    """``responses`` has no ``defer_loading``: what it has is a tool the model searches with.

    So a deferred round says two things — the definitions it is not offering yet are left out of ``tools``,
    and one ``tool_search`` entry is added, which is the endpoint's word for "this model may ask me for
    tools". A round that defers nothing writes neither, which is the block every build before this one did.
    """
    plain = ToolDecl(name="listdir", schema=TOOL.schema)
    held = ToolDecl(name="vcs_log", schema=TOOL.schema, deferred=True)

    both = _body(Responses(), _request(tools=(plain, held)), caps=_caps())
    ordinary = _body(Responses(), _request(tools=(plain,)), caps=_caps())

    assert [one.get("name") or one.get("type") for one in both["tools"]] == ["listdir", "tool_search"], (
        "the definitions not yet offered are left out, and the search the model asks with takes their place"
    )
    assert [one.get("name") for one in ordinary["tools"]] == ["listdir"], "a round that defers nothing is unchanged"


def test_a_tool_search_call_is_the_model_asking_for_a_group() -> None:
    """This dialect's search is read as a call of ``tool_require``, which is this program's one door for it.

    The query becomes the group's name: a phrase that names no group is answered by that tool the way any
    other wrong name is — with the groups there are — so a search that found nothing still teaches a model
    what it could have asked for.
    """
    answered = json.dumps(
        {
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "let me look"}]},
                {"type": "tool_search_call", "call_id": "s1", "query": "vcs"},
            ],
            "stop_reason": "tool_calls",
        }
    ).encode()

    reply = Responses().decode(answered)

    assert reply.calls == (Call(id="s1", tool="tool_require", arguments='{"group": "vcs"}'),)


def test_a_reveal_answers_the_search_with_the_definitions_it_found() -> None:
    """``tool_search_output`` is where a deferred declaration becomes callable, so it carries definitions.

    A name with no schema is an answer the model cannot act on, so the tools come from this request's own
    declarations. One a provider's group brought is not in the block ahead of time, and is left out rather
    than given an empty schema it would be refused for calling.
    """
    held = ToolDecl(name="vcs_log", schema=TOOL.schema, deferred=True)
    reached = Result(
        call="s1",
        tool="tool_require",
        text="showing 1 tool from vcs: vcs_log",
        reached=(Reach(group="vcs", tools=("vcs_log", "mcp__echo__echo")),),
    )

    body = _body(Responses(), _request(messages=(User(text="go"), reached), tools=(held,)), caps=_caps())
    item = body["input"][-1]

    assert item["type"] == "tool_search_output"
    assert item["call_id"] == "s1"
    assert item["query"] == "vcs"
    assert item["tools"] == [{"type": "function", "name": "vcs_log", "parameters": json.loads(TOOL.schema)}], (
        "the declaration this request made, and nothing for a name it never declared"
    )


def test_thinking_is_written_in_the_shape_the_endpoint_was_told_about() -> None:
    """one cap, and each wire's own word for it — a budget, a choice, a level, a switch.

    ``Off`` writes nothing, which is the shape: a field with an empty value is
    something the endpoint never asked for and a cached prefix would have to carry.
    """
    request = _request()

    assert "thinking" not in _body(Messages(), request, caps=_caps())
    assert _body(Messages(), request, caps=_caps(thinking=Budget(tokens=8000)))["thinking"] == {
        "type": "enabled",
        "budget_tokens": 8000,
    }
    assert _body(Messages(), request, caps=_caps(thinking=Adaptive()))["thinking"] == {"type": "adaptive"}
    assert _body(Responses(), request, caps=_caps(thinking=Effort(level=Level.HIGH)))["reasoning"] == {"effort": "high"}
    assert _body(Chat(), request, caps=_caps(thinking=Effort(level=Level.LOW)))["reasoning_effort"] == "low"
    assert _body(Chat(), request, caps=_caps(thinking=Template(enabled=False)))["chat_template_kwargs"] == {
        "enable_thinking": False
    }
    assert _body(Chat(), request, caps=_caps(thinking=Toggle(enabled=False)))["thinking"] == {"type": "disabled"}


SPOKEN: dict[type, object] = {
    Budget: Budget(tokens=1),
    Adaptive: Adaptive(),
    Effort: Effort(level=Level.MEDIUM),
    Template: Template(enabled=True),
    Toggle: Toggle(enabled=True),
}
"""One value of each shape that asks for something, for the rows that declare it."""


def test_each_row_speaks_the_shapes_this_build_has_words_for() -> None:
    """The matrix is the decision, so it is written down once and asserted whole.

    Two wires take two shapes each for a reason, and neither reason is interchangeable: a token budget is
    a number one family understands and the other does not, and an effort level is the reverse. A row
    quietly gaining a shape would be a body field an endpoint refuses on the first turn.
    """
    assert {codec.name: codec.spells for codec in DIALECTS} == {
        "messages": frozenset({Off, Budget, Adaptive}),
        "chat-completions": frozenset({Off, Effort, Template, Toggle}),
        "chat-completions-legacy": frozenset({Off, Template}),
        "responses": frozenset({Off, Effort}),
    }


def test_a_row_writes_exactly_the_shapes_it_declares() -> None:
    """The declaration is only worth its line if the writer agrees, in both directions.

    Asked for a shape it declares, a row's body changes; asked for one it does not, the body is the one
    it writes when nothing is asked at all. That is what keeps the table the *only* thing a route's
    configuration is checked against.
    """
    for codec in DIALECTS:
        silent = _body(codec, _request(), caps=_caps())
        for shape, value in SPOKEN.items():
            spoken = _body(codec, _request(), caps=_caps(thinking=value))
            assert (spoken != silent) is (shape in codec.spells), (
                f"{codec.name} and the shape {shape.__name__} disagree about whether it can be said"
            )


def test_one_answer_is_told_how_many_calls_it_may_ask_for() -> None:
    """The cap is a word and the wire is a flag: ``ONE`` asks for one call, ``PARALLEL`` for a batch."""
    one = _body(Chat(), _request(), caps=_caps())
    many = _body(Chat(), _request(), caps=_caps(tools=ToolCalls.PARALLEL))

    assert one["parallel_tool_calls"] is False
    assert many["parallel_tool_calls"] is True


def test_the_same_request_is_the_same_bytes_twice() -> None:
    """A cached prefix is worth what the determinism of what precedes it is.

    Two encodings of one value, byte for byte — the property the whole cache story rests on, asserted
    where it can be seen: at the two functions that produce the bytes.
    """
    for codec in DIALECTS:
        once = msgspec.json.encode(codec.encode(_request(), model="m", caps=_caps(), cache=PrefixCache.NONE))
        twice = msgspec.json.encode(codec.encode(_request(), model="m", caps=_caps(), cache=PrefixCache.NONE))
        assert once == twice, f"{codec.name} wrote two different bodies for one request"


def test_an_answer_that_ran_out_of_room_says_which_limit_it_hit() -> None:
    """Both dialects name being cut off in the kernel's own closed set."""
    cut = Chat().decode(b'{"choices":[{"message":{"content":"half a sen"},"finish_reason":"length"}],"usage":{}}')
    filtered = Messages().decode(b'{"content":[{"type":"text","text":""}],"stop_reason":"max_tokens","usage":{}}')
    ended = Messages().decode(b'{"content":[{"type":"text","text":"done"}],"stop_reason":"end_turn","usage":{}}')

    assert (cut.stop, cut.ended) == (Stop.LENGTH, "length")
    assert (filtered.stop, filtered.ended) == (Stop.LENGTH, "max_tokens")
    assert (ended.stop, ended.ended) == (Stop.DONE, "end_turn")
    assert ended.text == "done"


def test_a_word_this_build_does_not_know_is_kept_and_named() -> None:
    """An endpoint's word for a way of stopping nobody here has read is not the same as finishing.

    It is ``UNKNOWN``: what arrived is kept, and the endpoint's own word is kept beside it, because a
    question about a word this build cannot read is unanswerable afterwards without it.
    """
    odd = Messages().decode(
        b'{"content":[{"type":"text","text":"half"}],"stop_reason":"turn_limit_reached","usage":{}}'
    )

    assert (odd.stop, odd.ended) == (Stop.UNKNOWN, "turn_limit_reached")
    assert odd.text == "half"


def test_a_paused_answer_is_one_the_same_request_asks_again() -> None:
    """``pause_turn`` is not a cut and not a finish: the endpoint stopped its own work mid-answer."""
    paused = Messages().decode(b'{"content":[{"type":"text","text":"half"}],"stop_reason":"pause_turn","usage":{}}')

    assert paused.stop is Stop.PAUSED


def test_a_responses_answer_says_what_it_ran_out_of() -> None:
    """This dialect splits one fact in two: the status, and the reason beneath it."""
    cut = Responses().decode(
        b'{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},'
        b'"output":[{"type":"message","content":[{"type":"output_text","text":"half"}]}],"usage":{}}'
    )
    failed = Responses().decode(b'{"status":"failed","output":[{"type":"message","content":[]}],"usage":{}}')

    assert (cut.stop, cut.ended) == (Stop.LENGTH, "max_output_tokens")
    assert (failed.stop, failed.ended) == (Stop.FAILED, "failed")


def test_what_an_answer_asked_for_arrives_as_calls() -> None:
    """A call is the same three things in both dialects, whichever way the answer spelled it."""
    chart = Chat().decode(
        b'{"choices":[{"message":{"content":null,"tool_calls":[{"id":"a","function":{"name":"read",'
        b'"arguments":"{\\"path\\":\\"x\\"}"}}]},"finish_reason":"tool_calls"}],"usage":{}}'
    )
    spoken = Messages().decode(
        b'{"content":[{"type":"tool_use","id":"a","name":"read","input":{"path":"x"}}],'
        b'"stop_reason":"tool_use","usage":{}}'
    )

    for reply in (chart, spoken):
        assert reply.calls == (Call(id="a", tool="read", arguments='{"path":"x"}'),)
        assert reply.stop is Stop.CALLS, "asking for a tool is finishing, and the answer is a round"


def test_a_thought_is_given_back_with_the_round_in_each_dialects_own_spelling() -> None:
    """the thinking is not a display, it is part of the next request.

    A thinking endpoint refuses a tool round whose thinking went missing, so what is asserted is the
    body the *following* round would send. The block dialect is the strict one — it needs the text and
    the signature the endpoint signed it with — and what a provider redacted is ciphertext that has to
    go back byte for byte. ``chat`` has one string and no signature, and invents neither.
    """
    thoughts = (Thought(text="look first", signature="s1"), Thought(sealed="cipher"))
    answer = Assistant(
        text="calling",
        calls=(Call(id="c1", tool="listdir", arguments='{"path":"."}'),),
        thoughts=thoughts,
    )
    request = _request(messages=(User(text="hi"), answer))

    spoken = _body(Messages(), request, caps=_caps())["messages"][1]["content"]
    assert spoken[:2] == [
        {"type": "thinking", "thinking": "look first", "signature": "s1"},
        {"type": "redacted_thinking", "data": "cipher"},
    ], "the thinking is a block of the same message, and it comes before what it led to"
    assert spoken[2] == {"type": "text", "text": "calling"}

    chat = _body(Chat(), request, caps=_caps())["messages"][2]
    assert chat["reasoning_content"] == "look first", "one string, and the part this build cannot spell is not invented"

    items = _body(Responses(), request, caps=_caps())["input"]
    assert items[1] == {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "look first"}]}, (
        "the reasoning item stands in front of what the round said, which is where the endpoint reads it"
    )
    assert items[2]["role"] == "assistant", "and what the round said follows it, in the order it was said"


def test_an_answer_that_thought_is_read_as_the_thought_it_was() -> None:
    """The other half: three ways of saying it, read into the one value the next round writes back."""
    chat = Chat().decode(
        b'{"choices":[{"message":{"role":"assistant","content":"ok","reasoning_content":"hmm"},'
        b'"finish_reason":"stop"}],"usage":{}}'
    )
    spoken = Messages().decode(
        b'{"content":[{"type":"thinking","thinking":"hmm","signature":"s1"},'
        b'{"type":"redacted_thinking","data":"cipher"},{"type":"text","text":"ok"}],'
        b'"stop_reason":"end_turn","usage":{}}'
    )
    items = Responses().decode(
        b'{"output":[{"type":"reasoning","content":[{"type":"reasoning_text","text":"hmm"}]},'
        b'{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{}}'
    )

    assert chat.thoughts == (Thought(text="hmm"),), "this dialect signs nothing, so nothing is invented"
    assert spoken.thoughts == (Thought(text="hmm", signature="s1"), Thought(sealed="cipher")), (
        "an unreadable block is kept as what it is, not dropped for being unreadable"
    )
    assert items.thoughts == (Thought(text="hmm"),)
    assert chat.text == spoken.text == items.text == "ok", "and the answer beside it is untouched"


def test_a_chain_of_thought_kept_beside_the_answer_is_read_too() -> None:
    """This endpoint may spell the thinking as a field of the document, beside the items of its output.

    Both are the same thought. The field is preferred: a document carrying both would otherwise read the
    text twice, and the field is the one that holds all of it.
    """
    whole = Responses().decode(
        b'{"reasoning":{"content":[{"type":"reasoning_text","text":"hm"},{"type":"summary_text","text":"mm"}]},'
        b'"output":[{"type":"reasoning","content":[{"type":"reasoning_text","text":"hm"}]},'
        b'{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{}}'
    )

    assert whole.thoughts == (Thought(text="hm"), Thought(text="mm")), (
        "the field, in the order its parts arrived, and the item it repeats left out"
    )
    assert whole.text == "ok", "and the answer beside it is read the way any other is"


def test_an_answer_that_thought_nothing_says_so_with_a_blank_line() -> None:
    """A round with no thinking writes no field on two dialects, and this one owes an item anyway.

    ``chat`` and ``messages`` take an empty round as it is; this endpoint pairs every round of a
    conversation with its reasoning and refuses a request that leaves one out, so the round goes back with
    a blank line where its thought would have been.
    """
    request = _request(
        messages=(User(text="hi"), Assistant(text="calling", calls=(Call(id="c1", tool="go", arguments="{}"),)))
    )

    assert "reasoning_content" not in _body(Chat(), request, caps=_caps())["messages"][2]
    assert _body(Responses(), request, caps=_caps())["input"][1:] == [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": " "}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "calling"}]},
        {"type": "function_call", "call_id": "c1", "name": "go", "arguments": "{}"},
    ], "the blank reasoning item, the answer, and the call it asked for"
    assert _body(Messages(), request, caps=_caps())["messages"][1]["content"] == [
        {"type": "text", "text": "calling"},
        {"type": "tool_use", "id": "c1", "name": "go", "input": {}},
    ]


def test_the_cached_share_is_read_in_whichever_spelling_the_endpoint_reports() -> None:
    """Three spellings of "this much was already there", and silence kept apart from zero.

     "the prefix was cheaper" is a countable claim. A dialect that reads one spelling
    , which is the one answer that looks true.
    """
    nested = Chat().decode(
        b'{"choices":[{"message":{"content":"x"},"finish_reason":"stop"}],'
        b'"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":8}}}'
    )
    flat = Chat().decode(
        b'{"choices":[{"message":{"content":"x"},"finish_reason":"stop"}],'
        b'"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_cache_hit_tokens":8}}'
    )
    messages = Messages().decode(
        b'{"content":[{"type":"text","text":"x"}],"stop_reason":"end_turn",'
        b'"usage":{"input_tokens":10,"output_tokens":2,"cache_read_input_tokens":8}}'
    )
    silent = Messages().decode(
        b'{"content":[{"type":"text","text":"x"}],"stop_reason":"end_turn",'
        b'"usage":{"input_tokens":10,"output_tokens":2}}'
    )

    assert (nested.usage.prompt, nested.usage.completion, nested.usage.cached) == (10, 2, 8)
    assert flat.usage.cached == 8
    assert messages.usage.cached == 8
    assert silent.usage.cached is None


def test_a_picture_has_a_channel_only_where_a_dialect_has_one() -> None:
    """Pixels travel as bytes on a dialect that can carry them, and a row that cannot carries none.

    This is why :attr:`plyngent.kernel.lm.codec.Codec.pictures` exists: a route's ``pictures`` cap says what
    its *model* can read, and this says what its *dialect* can carry, and a route needs both.
    """
    picture = Picture(media="image/png", data=b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)
    request = _request(
        messages=(
            Assistant(text="", calls=(Call(id="c1", tool="read"),)),
            Result(call="c1", tool="read", text="kept as d1", documents=("d1",), pictures=(picture,)),
        )
    )

    spoken = _body(Messages(), request, caps=_caps(pictures=True))["messages"]
    blocks = spoken[1]["content"][0]["content"]
    assert blocks[0] == {"type": "text", "text": "kept as d1"}
    assert blocks[1]["type"] == "image"
    assert blocks[1]["source"]["media_type"] == "image/png"
    assert base64.b64decode(blocks[1]["source"]["data"]) == picture.data

    plain = _body(Chat(), request, caps=_caps(pictures=True))["messages"]
    (answered,) = [one for one in plain if one.get("role") == "tool"]
    parts = answered["content"]
    assert parts[0] == {"type": "text", "text": "kept as d1"}, "the text is a part beside the pixels"
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"] == f"data:image/png;base64,{base64.b64encode(picture.data).decode('ascii')}"

    assert Chat().pictures is True
    assert Chat(legacy=True).pictures is False, "a wire that predates the part carries no picture"
    assert Messages.pictures is True


def test_another_dialect_is_one_more_file_and_one_more_row() -> None:
    """The third dialect changed one module and one line of the table, and that is the whole claim.

    The conversation is the same three things,
    and only their spelling in *this* endpoint's JSON differs — an ``instructions`` field, typed items,
    and a call addressed by ``call_id``.
    """
    request = _request()
    body = _body(Responses(), request, caps=_caps(), cache=PrefixCache.IMPLICIT)

    assert body["instructions"] == SYSTEM
    assert body["model"] == "m"
    assert body["max_output_tokens"] == 1024
    assert body["prompt_cache_key"] == "main:1:0"
    assert body["tools"] == [
        {"type": "function", "name": "listdir", "parameters": json.loads(TOOL.schema)},
    ]
    assert body["input"][0] == {
        "role": "user",
        "content": [{"type": "input_text", "text": "what is in this directory?"}],
    }
    assert body["input"][1] == {"type": "reasoning", "content": [{"type": "reasoning_text", "text": " "}]}, (
        "the round's reasoning item comes first, blank because this round thought nothing"
    )
    assert body["input"][2] == {"role": "assistant", "content": [{"type": "output_text", "text": "looking"}]}
    assert body["input"][3] == {
        "type": "function_call",
        "call_id": "c1",
        "name": "listdir",
        "arguments": '{"path":"."}',
    }
    assert body["input"][4] == {"type": "function_call_output", "call_id": "c1", "output": "a.txt\nb.txt"}

    answer = Responses().decode(
        b'{"output":[{"type":"message","content":[{"type":"output_text","text":"four files"}]},'
        b'{"type":"function_call","call_id":"c2","name":"read","arguments":"{\\"path\\":\\"a\\"}"}],'
        b'"status":"completed","usage":{"input_tokens":9,"output_tokens":4,'
        b'"input_tokens_details":{"cached_tokens":7}}}'
    )

    assert answer.text == "four files"
    assert answer.calls == (Call(id="c2", tool="read", arguments='{"path":"a"}'),)
    assert answer.usage.cached == 7
    assert (answer.stop, answer.ended) == (Stop.CALLS, "completed")


def test_a_route_names_its_dialect_and_a_dialect_it_does_not_have_is_not_a_name() -> None:
    """The table is one row per dialect, looked up by the word a route carries."""
    assert codec_named("messages") is not None
    assert codec_named("chat-completions") is not None
    assert codec_named("chat-completions-legacy") is not None
    assert codec_named("responses") is not None
    assert codec_named("carrier-pigeon") is None
    assert [codec.name for codec in DIALECTS] == [
        "messages",
        "chat-completions",
        "chat-completions-legacy",
        "responses",
    ]


def test_a_route_that_asks_for_no_limit_leaves_the_field_out_of_the_request() -> None:
    """Zero is "let the endpoint decide", so the body carries no room at all — and the name is the row's.

    Two things at once, because they are one decision: the room is a field the two chat rows spell
    differently (the newer family's own name, and the one that came before it), and a route that asked for
    none writes neither. ``messages`` has no such case: its field is required, and a file that would ask
    for none on that dialect is refused where the file is read.
    """
    request = _request()
    free = msgspec.structs.replace(_caps(), max_output=NO_LIMIT)

    assert "max_output_tokens" not in _body(Responses(), request, caps=free)
    assert not {"max_completion_tokens", "max_tokens"} & _body(Chat(), request, caps=free).keys()
    assert "max_tokens" not in _body(Chat(legacy=True), request, caps=free)

    assert _body(Chat(), request, caps=_caps())["max_completion_tokens"] == 1024
    assert "max_tokens" not in _body(Chat(), request, caps=_caps()), "the newer row does not write the old name"
    assert _body(Chat(legacy=True), request, caps=_caps())["max_tokens"] == 1024
    assert "max_completion_tokens" not in _body(Chat(legacy=True), request, caps=_caps()), "nor the reverse"


def test_a_refused_request_keeps_the_status_kind_and_the_endpoints_words() -> None:
    """One status→kind table for every dialect, and the sentence the endpoint actually said.

    ``429`` is ``RATE`` and ``401`` is ``PERMISSION`` — that is what those numbers mean for every
    endpoint there is, whatever a dialect says; and the sentence is the endpoint's own,
    because a sentence invented here would be a guess about somebody else's reason.
    """
    body = b'{"error": {"type": "rate_limit", "message": "slow down"}}'

    metered = refused(Messages(), body, status=429, where="messages")
    denied = refused(Chat(), b'{"error":{"message":"no key"}}', status=401, where="chat-completions")

    assert isinstance(metered, ModelFailed)
    assert metered.failure is Failure.RATE
    assert str(metered) == "messages answered 429: slow down"
    assert metered.after is None, "this endpoint named no wait, so the ladder is what the retry has"
    assert denied.failure is Failure.PERMISSION
    assert of_status(503) is Failure.BUSY
    assert of_status(413) is Failure.LIMIT
    assert of_status(418) is Failure.PROTOCOL


def test_the_wait_a_rate_limit_asks_for_is_read_from_the_header() -> None:
    """``Retry-After`` in seconds is the one number the retry takes from the other side.

    The header's other spelling is a date, which is a claim about a clock this side cannot check; a
    build that read one would sit out whatever the difference between two machines happened to be.
    """
    body = b'{"error": {"message": "slow down"}}'

    asked = refused(Messages(), body, status=429, where="messages", headers={"Retry-After": "60"})
    dated = refused(
        Messages(), body, status=429, where="messages", headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}
    )

    assert asked.after == 60.0
    assert dated.after is None


def test_a_body_that_is_not_an_answer_is_a_protocol_failure() -> None:
    """Nothing here guesses: a body with no choices, or bytes that are not JSON, is a ``PROTOCOL``."""
    with pytest.raises(ModelFailed) as nothing:
        _ = Chat().decode(b'{"choices": []}')
    with pytest.raises(ModelFailed) as garbage:
        _ = Messages().decode(b"<html>")
    with pytest.raises(ModelFailed) as wrong:
        _ = Messages().decode(b'{"content":"not a list"}')

    assert all(found.value.failure is Failure.PROTOCOL for found in (nothing, garbage, wrong))
