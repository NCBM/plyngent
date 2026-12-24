"""The route and the model that posts to it, against real servers on the loopback.

A route is where one request goes and what becomes of it when it does not arrive: the dialect's path, the
credential in the header the route names, the delay between tries, the timeout, and the one decision —
try again or not — that comes from the kind of trouble. None of that is visible in a body, so it is not a
codec's test; and only half of it is visible on a screen, so it is not yet a story. What is left is a
model and a server, and that is what these are: `Posted` asked directly, and a real HTTP server counting
what arrived.

The clock appears in two places. One is a route's own timeout, set to a hundredth of a second
(:func:`test_a_server_that_never_answers_is_given_up_on`): a story about waiting should cost what the wait
is made of. The other is a server's, which holds its next frame until this side has read the one before it
and gives up after ten seconds (:data:`PATIENCE`): an answer that arrives whole is told apart from one that
arrives as it is written by *when* each frame was read, so the wait has to outlast the reading and still end.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
import threading
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import override

import pytest

from plyngent.kernel.diagnostics import Location, TransportEvent, location
from plyngent.kernel.failure import Failure, Retry
from plyngent.kernel.lm import Caps, PrefixCache, Route, Routes
from plyngent.kernel.lm.caps import PromptUpdate, ToolUpdate
from plyngent.kernel.lm.route import CapsOverride, Listed, ModelEntry, ModelRule, Posted
from plyngent.kernel.model import Assistant, Delta, ModelFailed, Part, Request, ToolDecl, User
from plyngent.kernel.toolresult import OUTCOMES
from tests.loopback import Answer, answered, listed

PATIENCE = 10.0
"""How long a frame nobody read waits for the caller before the server gives up and says the next one."""


def _request(route: str = "local") -> Request:
    """One request, naming the route a session's setting would name."""
    return Request(messages=(User(text="hi"),), route=route, model="m", cache_key="main:0:0")


def _caps(**given: object) -> Caps:
    return Caps(max_output=64, **given)  # type: ignore[arg-type]


def _answered(body: dict[str, object], *, say: str = "hello") -> Answer:
    """A chat-completions answer that said *say*."""
    return answered(body, say=say)


def _route(base: str, **given: object) -> Route:
    """One route to a test server, with the ceiling and the dialect a chat-completions body needs."""
    return Route(
        name="local",
        dialect="chat-completions",
        base=base,
        models=(ModelEntry(name="m", caps=_caps()),),
        **given,  # type: ignore[arg-type]
    )


async def test_responses_carries_output_text_into_the_next_turn_as_a_string(serve) -> None:
    site = serve()
    answer = Answer(
        status=200,
        body=b'{"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Done."}]}]}',
    )
    route = Route(
        name="local", dialect="responses", base=site.says(answer, answer), models=(ModelEntry(name="m", caps=_caps()),)
    )
    model = Posted(Routes([route]))
    reply = await model.respond(_request())
    history = (*_request().messages, Assistant(text=reply.text), User(text="next"))
    _ = await model.respond(Request(route="local", model="m", messages=history))
    assert site.bodies[1]["input"][-2] == {"role": "assistant", "content": "Done."}


async def test_a_route_posts_the_dialects_body_to_the_dialects_path(serve) -> None:
    """One request: the dialect's endpoint, the conversation, and the credential where the route said.

    The path is the dialect's because a compatible service answers ``/chat/completions`` and an
    Anthropic one answers ``/messages``; the credential is the route's because no two gateways agree on
    which header it travels in.
    """
    site = serve()
    base = site.says(_answered({}))
    route = _route(base, secret="s3cr3t", headers=(("X-Traced", "yes"),))

    reply = await Posted(Routes([route])).respond(_request())

    assert site.asked == ["/chat/completions"]
    assert reply.text == "hello"
    assert site.bodies[0]["model"] == "m"
    assert site.bodies[0]["messages"] == [{"role": "user", "content": "hi"}]
    assert site.headers[0]["authorization"] == "Bearer s3cr3t"
    assert site.headers[0]["x-traced"] == "yes"
    assert site.headers[0]["content-type"] == "application/json"


async def test_a_busy_server_is_asked_again_and_a_refusal_is_not(serve) -> None:
    """The outcome table decides, and it decides the same way a tool's retry does.

    A ``429`` is ``RATE`` — the world can fix that — so the delays a route carries are spent asking again;
    ``401`` is ``PERMISSION``, which no amount of asking lifts, so the second attempt is not made. The
    server counts the requests, because "it did not try again" is the assertion with no screen.
    """
    site = serve()
    base = site.says(Answer(status=429, body=b'{"error": {"message": "slow down"}}'), _answered({}))
    route = _route(base, attempts=(0.0, 0.0))

    reply = await Posted(Routes([route])).respond(_request())

    assert reply.text == "hello"
    assert len(site.asked) == 2

    refusing = serve()
    base = refusing.says(Answer(status=401, body=b'{"error": {"message": "no key"}}'), _answered({}))
    with pytest.raises(ModelFailed) as told:
        _ = await Posted(Routes([_route(base, attempts=(0.0, 0.0))])).respond(_request())

    assert told.value.failure is Failure.PERMISSION
    assert "no key" in told.value.says
    assert len(refusing.asked) == 1


async def test_the_wait_a_rate_limit_asks_for_reaches_the_turn(serve) -> None:
    """An endpoint that says how long to wait is telling this side something the ladder cannot know.

    The header is read once, where the status is, and travels on the failure as a number: what a retry
    does with it is the turn's business, and this pins only that the number arrives.
    """
    site = serve()
    base = site.says(Answer(status=429, body=b'{"error": {"message": "slow down"}}', headers={"Retry-After": "60"}))

    with pytest.raises(ModelFailed) as told:
        _ = await Posted(Routes([_route(base)])).respond(_request())

    assert told.value.failure is Failure.RATE
    assert told.value.after == 60.0

    refusing = serve()
    base = refusing.says(Answer(status=401, body=b'{"error": {"message": "no key"}}'), _answered({}))
    with pytest.raises(ModelFailed) as told:
        _ = await Posted(Routes([_route(base, attempts=(0.0, 0.0))])).respond(_request())

    assert told.value.failure is Failure.PERMISSION
    assert "no key" in told.value.says
    assert len(refusing.asked) == 1


async def test_a_connection_that_never_opened_is_the_worlds_trouble() -> None:
    """A refused socket is ``NETWORK``: the request was the right one, and the wire did not carry it.

    Port 1 answers nothing at all, so every attempt ends at the socket. The kind is the whole of what a
    retry is decided on, and it asks for the same call again, which is what a route's attempts are for.
    """
    route = _route("http://127.0.0.1:1", attempts=(0.0, 0.0), timeout=1.0)

    with pytest.raises(ModelFailed) as told:
        _ = await Posted(Routes([route])).respond(_request())

    assert told.value.failure is Failure.NETWORK
    assert OUTCOMES[Failure.NETWORK][1] is Retry.SAME_CALL
    assert "127.0.0.1:1" in told.value.says


async def test_a_server_that_never_answers_is_given_up_on(serve) -> None:
    """A timeout is its own kind, and it costs the timeout."""
    site = serve()
    base = site.says(Answer(body=b"{}", sleepy=1.0), _answered({}))
    route = _route(base, timeout=0.05)

    with pytest.raises(ModelFailed) as told:
        _ = await Posted(Routes([route])).respond(_request())

    assert told.value.failure is Failure.TIMEOUT
    assert "0.05 seconds" in told.value.says
    assert len(site.asked) == 1


async def test_a_dialect_this_build_does_not_speak_is_a_route_that_cannot_ask(serve) -> None:
    """A route naming a dialect nobody implemented is the configuration's mistake, said plainly.

    ``ARGS``: the route exists and was found; what it says it answers in is a word
    this build has no row for, which is a fact about how the program was started.
    """
    route = Route(
        name="odd",
        dialect="carrier-pigeon",
        base="http://127.0.0.1:1",
        models=(ModelEntry(name="m", caps=_caps()),),
    )

    with pytest.raises(ModelFailed) as told:
        _ = await Posted(Routes([route])).respond(_request("odd"))

    assert told.value.failure is Failure.ARGS
    assert "carrier-pigeon" in told.value.says


async def test_a_request_with_no_route_invented_for_it_is_refused() -> None:
    """A kernel handed no routes refuses to ask, and invents no endpoint."""
    with pytest.raises(ModelFailed) as told:
        _ = await Posted(Routes()).respond(_request())

    assert told.value.failure is Failure.MISSING


async def test_a_request_naming_a_route_this_program_does_not_have_is_refused() -> None:
    """A name the file dropped stops the turn where it is, and nothing is posted in its place.

    A configuration file changed, so a conversation whose route is gone has nowhere to ask. Refusing says
    which name failed; quietly choosing another would be this process deciding who pays for that turn.
    """
    route = _route("http://127.0.0.1:1")

    with pytest.raises(ModelFailed) as told:
        _ = await Posted(Routes([route])).respond(_request("retired"))

    assert told.value.failure is Failure.MISSING


def test_a_route_resolves_the_name_it_was_given_and_nothing_in_its_place() -> None:
    """A session's route is a name it carries, and the table answers that name or nothing.

    There is no default route for the kernel to fall back on: choosing one is the client's business, so a
    conversation that never chose has no route here and a turn is refused until somebody picks one. A name
    the build no longer has is the same answer for the same reason — a file changed, and quietly posting
    somewhere the person never named is worse than saying that nothing answers.
    """
    one = Route(
        name="one",
        dialect="chat-completions",
        base="http://one/v1",
        models=(ModelEntry(name="m", caps=_caps()),),
    )
    two = Route(
        name="two",
        dialect="messages",
        base="http://two/v1",
        models=(ModelEntry(name="m", caps=_caps(pictures=True)),),
    )
    table = Routes([one, two])

    assert table.resolve("one") is one
    assert table.resolve("two") is two
    assert table.resolve("") is None, "never having chosen is nothing to ask, and the client is what chooses"
    assert table.resolve("retired") is None, "and a name the file dropped does not point somewhere else"
    assert table.named("retired") is None
    asked = table.asking("one", "m")
    assert asked is not None and asked.route is one and asked.caps.pictures is False
    nobody = table.asking("two", "m")
    assert nobody is not None and nobody.route is two and nobody.caps.pictures is True
    assert Routes().asking("", "m") is None


def test_a_conversation_asks_for_a_model_and_the_route_answers_with_its_caps() -> None:
    """An id the route lists brings that model's numbers; an id it does not brings the route's fallback.

    The table is a description and not an admission list, so the only empty name that is nothing to ask
    is the empty one: a conversation that never chose has no id for a request to carry, and choosing one
    is the client's business. An id nobody described is a model nothing is known about, and the caps it
    is asked with are the file's ``[agent]`` defaults.
    """
    fallback = Caps(max_output=512)
    route = Route(
        name="one",
        dialect="messages",
        base="http://x",
        models=(
            ModelEntry(name="small", caps=Caps(max_output=64)),
            ModelEntry(name="big", caps=Caps(max_output=4096)),
        ),
        unlisted=fallback,
    )
    table = Routes([route])

    big = table.asking("one", "big")
    assert big is not None and (big.model, big.caps.max_output) == ("big", 4096)
    undescribed = table.asking("one", "retired")
    assert undescribed is not None and undescribed.caps is fallback, (
        "an id the file does not describe is still asked, with the program's own numbers"
    )
    assert table.asking("one", "") is None, "and never having chosen one is still nothing to ask"


async def test_a_model_can_override_the_routes_dialect_and_cache_policy(serve) -> None:
    """One route speaks the route's protocol by default, and a model entry can change only its own."""
    site = serve()
    base = site.says(
        Answer(
            status=200,
            body=b'{"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Done."}]}]}',
        ),
        _answered({}, say="chat"),
    )
    route = Route(
        name="local",
        dialect="chat-completions",
        base=base,
        prefix_cache=PrefixCache.IMPLICIT,
        models=(
            ModelEntry(name="resp", caps=_caps(), dialect="responses"),
            ModelEntry(name="plain", caps=_caps(), prefix_cache=PrefixCache.NONE),
        ),
    )

    ask_resp = route.asking("resp")
    assert ask_resp is not None and ask_resp.dialect == "responses"
    assert ask_resp.prefix_cache is PrefixCache.IMPLICIT, "an omitted cache policy stays the route's"
    ask_plain = route.asking("plain")
    assert ask_plain is not None and ask_plain.dialect == "chat-completions"
    assert ask_plain.prefix_cache is PrefixCache.NONE, "and an explicit none overrides implicit"

    model = Posted(Routes([route]))
    _ = await model.respond(Request(route="local", model="resp", messages=(User(text="hi"),), cache_key="main:0:0"))
    _ = await model.respond(Request(route="local", model="plain", messages=(User(text="hi"),), cache_key="main:0:0"))

    assert site.asked == ["/responses", "/chat/completions"]
    assert site.bodies[0]["model"] == "resp"
    assert site.bodies[0]["prompt_cache_key"] == "main:0:0"
    assert site.bodies[1]["model"] == "plain"
    assert "prompt_cache_key" not in site.bodies[1]


async def test_model_rules_change_discovered_and_exact_requests(serve) -> None:
    """Rules apply in order for an unlisted id, and an exact model row overrides only its own fields."""
    site = serve()
    response = Answer(
        status=200,
        body=b'{"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Done."}]}]}',
    )
    base = site.says(response, response)
    route = Route(
        name="local",
        dialect="chat-completions",
        base=base,
        models=(ModelEntry(name="gpt-5-mini", caps=_caps(), overrides=CapsOverride(max_output=2222)),),
        model_rules=(
            ModelRule(
                match=("gpt-*", "o[134]-*"),
                caps=CapsOverride(max_output=128),
                dialect="responses",
                prefix_cache=PrefixCache.IMPLICIT,
            ),
            ModelRule(match=("gpt-5-mini*",), caps=CapsOverride(max_output=4096)),
        ),
    )

    discovered = route.asking("o3-mini")
    exact = route.asking("gpt-5-mini")
    untouched = route.asking("plain")
    assert discovered is not None and discovered.dialect == "responses" and discovered.caps.max_output == 128
    assert exact is not None and exact.dialect == "responses" and exact.caps.max_output == 2222
    assert exact.prefix_cache is PrefixCache.IMPLICIT
    assert untouched is not None and untouched.dialect == "chat-completions"
    assert untouched.caps.max_output == Caps().max_output and untouched.prefix_cache is PrefixCache.NONE

    model = Posted(Routes([route]))
    _ = await model.respond(Request(route="local", model="gpt-5", messages=(User(text="hi"),), cache_key="main:0:0"))
    _ = await model.respond(
        Request(route="local", model="gpt-5-mini", messages=(User(text="hi"),), cache_key="main:0:0")
    )

    assert site.asked == ["/responses", "/responses"]
    assert site.bodies[0]["model"] == "gpt-5" and site.bodies[0]["max_output_tokens"] == 128
    assert site.bodies[0]["prompt_cache_key"] == "main:0:0"
    assert site.bodies[1]["model"] == "gpt-5-mini" and site.bodies[1]["max_output_tokens"] == 2222
    assert site.bodies[1]["prompt_cache_key"] == "main:0:0"


async def test_a_model_whose_rules_disagree_is_refused_before_any_request(serve) -> None:
    """An id no row of the file describes is resolved at the request, and refused before it is sent."""
    site = serve()
    route = Route(
        name="local",
        dialect="chat-completions",
        base=site.says(_answered({})),
        model_rules=(
            ModelRule(match=("*",), dialect="messages", caps=CapsOverride(max_output=1234)),
            ModelRule(match=("*",), caps=CapsOverride(max_output=0)),
        ),
    )

    with pytest.raises(ModelFailed) as caught:
        _ = await Posted(Routes([route])).respond(
            Request(messages=(User(text="hi"),), route="local", model="dynamic", cache_key="main:0:0")
        )

    assert caught.value.failure is Failure.ARGS, "a request no wire could carry is this build's to refuse"
    assert "no way to say one" in caught.value.says, "and the sentence names the two rows that disagree"
    assert site.bodies == [], "nothing was posted for the model"


async def test_a_request_posts_at_the_address_its_models_protocol_answers_at(serve) -> None:
    """A provider's wires sit at separate addresses, and the protocol after the overrides picks one."""
    site = serve()
    said = b'{"content":[{"type":"text","text":"done"}],"stop_reason":"end_turn","usage":{}}'
    base = site.says(Answer(status=200, body=said), _answered({}))
    route = Route(
        name="local",
        dialect="chat-completions",
        base=base,
        wires=(("messages", base + "/anthropic"),),
        models=(ModelEntry(name="claude", caps=_caps(), dialect="messages", overrides=CapsOverride()),),
    )
    model = Posted(Routes([route]))

    first = await model.respond(
        Request(messages=(User(text="hi"),), route="local", model="claude", cache_key="main:0:0")
    )
    second = await model.respond(
        Request(messages=(User(text="hi"),), route="local", model="plain", cache_key="main:0:0")
    )

    assert site.asked == ["/anthropic/messages", "/chat/completions"], "each protocol posts at its wire"
    assert (first.text, second.text) == ("done", "hello")


async def test_model_rules_resolve_concurrently_without_leaking(serve) -> None:
    """Two requests asking for different matching models keep their own rule results."""
    site = serve()
    base = site.says(_answered({}), _answered({}))
    route = Route(
        name="local",
        dialect="chat-completions",
        base=base,
        model_rules=(
            ModelRule(match=("keyed-*",), prefix_cache=PrefixCache.IMPLICIT),
            ModelRule(match=("keyed-*",), dialect="chat-completions"),
        ),
    )
    model = Posted(Routes([route]))

    replies = await asyncio.gather(
        model.respond(Request(route="local", model="keyed-one", messages=(User(text="hi"),), cache_key="main:0:0")),
        model.respond(Request(route="local", model="plain-one", messages=(User(text="hi"),), cache_key="main:0:0")),
    )

    assert [reply.text for reply in replies] == ["hello", "hello"]
    by_model = {body["model"]: body for body in site.bodies}
    assert by_model["keyed-one"]["prompt_cache_key"] == "main:0:0"
    assert "prompt_cache_key" not in by_model["plain-one"]


async def test_session_headers_carry_the_conversation_identity(serve) -> None:
    """Every configured session header gets the request's stable identity; model listings get none."""
    site = serve()
    base = site.says(_answered({}))
    route = Route(
        name="local",
        dialect="chat-completions",
        base=base,
        models=(ModelEntry(name="m", caps=_caps()),),
        session_headers=("x-opencode-session", "CommandCode-Session-Id"),
    )
    session_key = "550e8400-e29b-41d4-a716-446655440000"
    request = Request(
        messages=(User(text="hi"),),
        route="local",
        model="m",
        session_key=session_key,
        cache_key=session_key,
    )

    _ = await Posted(Routes([route])).respond(request)

    assert site.headers[0]["x-opencode-session"] == session_key
    assert site.headers[0]["commandcode-session-id"] == session_key
    assert site.headers[0]["content-type"] == "application/json"

    listing = serve()
    listing_route = Route(
        name="local",
        dialect="chat-completions",
        base=listing.says(listed("m")),
        session_headers=("x-opencode-session",),
    )
    assert [one.name for one in await listing_route.listed()] == ["m"]
    assert "x-opencode-session" not in listing.headers[0], "a catalogue listing belongs to no conversation"


async def test_a_route_asks_its_endpoint_which_ids_it_has(serve) -> None:
    """A listing is one GET, and what comes back is ids in the order the endpoint gave them.

    The ids are the endpoint's fact, which is why nothing about them is read from a file. What a route
    sends is the same credential a request would carry, because the endpoint is the same endpoint.
    """
    site = serve()
    base = site.says(listed("alpha", "beta"))
    route = Route(name="local", dialect="chat-completions", base=base, secret="s3cr3t")

    assert [one.name for one in await route.listed()] == ["alpha", "beta"]
    assert site.asked == ["/models"], "one path, whatever the dialect is"
    assert site.headers[0]["authorization"] == "Bearer s3cr3t", "the listing carries the route's own credential"


async def test_a_listing_reads_the_capabilities_a_row_may_state(serve) -> None:
    """``api_capabilities.anthropic_messages`` says whether the tool block may change mid-conversation and
    whether a ``system`` message after the front is a prompt.

    Both are the endpoint's facts and the only values of the row this build reads: what room a model gets
    is the file's business, so a listing that started writing it would be answering a question nobody asked.
    A word this build does not know is "nobody said", because a vocabulary somebody else owns is not a thing
    to refuse a listing over.
    """
    site = serve()
    base = site.says(
        listed(
            "alpha",
            "beta",
            "gamma",
            tool_update={"alpha": "in-history", "beta": "leading-only", "gamma": "something-new"},
            prompt_update={"alpha": "in-history", "beta": "leading-only", "gamma": "something-new"},
        )
    )

    found = await Route(name="local", dialect="chat-completions", base=base).listed()

    assert [(one.name, one.tool_update, one.prompt_update) for one in found] == [
        ("alpha", ToolUpdate.IN_HISTORY, PromptUpdate.IN_HISTORY),
        ("beta", ToolUpdate.LEADING_ONLY, PromptUpdate.LEADING_ONLY),
        ("gamma", ToolUpdate.UNKNOWN, PromptUpdate.UNKNOWN),
    ]


async def test_a_listing_this_build_cannot_read_is_a_failure_and_not_an_empty_table(serve) -> None:
    """A body with no ``data`` is a gateway saying something else, and that is not "no models here".

    The difference matters: an empty table would be written back as an empty table, and the file would
    say the endpoint has nothing — a claim the endpoint never made.
    """
    site = serve()
    base = site.says(Answer(body=b'{"models": ["alpha"]}'))

    with pytest.raises(ModelFailed) as told:
        _ = await Route(name="local", dialect="chat-completions", base=base).listed()

    assert told.value.failure is Failure.PROTOCOL
    assert "data" in told.value.says


async def test_a_listing_that_says_there_is_more_is_followed_to_its_last_page(serve) -> None:
    """One catalogue in two answers: ``has_more`` and ``last_id`` say where the next page starts.

    The cursor is a query on the one path, so a gateway still reads ``/models``; and the ids come back in
    the order the pages gave them, which is the order a write-back writes them down in.
    """
    site = serve()
    base = site.says(listed("alpha", "beta", more="beta"), listed("gamma"))
    route = Route(name="local", dialect="chat-completions", base=base)

    assert [one.name for one in await route.listed()] == ["alpha", "beta", "gamma"]
    assert site.asked == ["/models", "/models?after_id=beta"]


async def test_a_page_with_no_last_id_is_followed_from_the_last_id_it_did_give(serve) -> None:
    """``has_more`` is the word about a next page, and the last id on the page is the cursor it implies."""
    site = serve()
    said = {"data": [{"id": "alpha"}, {"id": "beta"}], "has_more": True}
    base = site.says(Answer(body=json.dumps(said).encode()), listed("gamma"))

    assert [one.name for one in await Route(name="local", dialect="chat-completions", base=base).listed()] == [
        "alpha",
        "beta",
        "gamma",
    ]
    assert site.asked[-1] == "/models?after_id=beta"


async def test_a_cursor_answered_with_the_page_it_already_gave_is_a_failure(serve) -> None:
    """A gateway that ignores the cursor would otherwise be written back as the whole catalogue."""
    site = serve()
    base = site.says(listed("alpha", "beta", more="beta"), listed("alpha", "beta", more="beta"))

    with pytest.raises(ModelFailed) as told:
        _ = await Route(name="local", dialect="chat-completions", base=base).listed()

    assert told.value.failure is Failure.PROTOCOL
    assert "already given" in told.value.says


def test_a_written_table_keeps_what_the_file_chose_and_adds_what_the_endpoint_listed() -> None:
    """Two facts from two places: which ids exist is the endpoint's, and their room is the file's.

    An id the file already describes keeps the numbers somebody wrote for it; a new one is named with
    nothing stated, which is the row :attr:`Route.unlisted` already describes. An id the endpoint no
    longer lists goes away, because a write-back is "these are the ones it has".
    """
    fallback = Caps(max_output=512)
    route = Route(
        name="one",
        dialect="messages",
        base="http://x",
        models=(ModelEntry(name="small", caps=Caps(max_output=64)), ModelEntry(name="gone", caps=Caps(max_output=8))),
        unlisted=fallback,
    )

    described = route.described((Listed(name="small"), Listed(name="fresh")))

    assert [one.name for one in described] == ["small", "fresh"], "the endpoint's order, and only its ids"
    assert described[0].caps.max_output == 64, "the number somebody wrote for an id that still exists"
    assert described[1].caps is fallback, "and a new id is asked with the program's own numbers"


def test_a_listed_model_keeps_the_fields_a_rule_states() -> None:
    """A listing names ids; a rule that matched a fresh id is still what that id is asked with.

    The listing says nothing about an id's room, so a row written from it states no room of its own: the
    rules that match the id answer for every field the listing left alone.
    """
    route = Route(
        name="one",
        dialect="messages",
        base="http://x",
        model_rules=(ModelRule(match=("big-*",), caps=CapsOverride(max_output=4096)),),
        unlisted=Caps(max_output=512),
    )
    described = route.described((Listed(name="big-one"), Listed(name="other")))
    refreshed = Route(
        name=route.name,
        dialect=route.dialect,
        base=route.base,
        model_rules=route.model_rules,
        unlisted=route.unlisted,
        models=described,
    )

    big = refreshed.asking("big-one")
    other = refreshed.asking("other")

    assert big is not None and big.caps.max_output == 4096, "the rule still answers for a listed id"
    assert other is not None and other.caps.max_output == 512, "and an id no rule matches keeps the route's"


def test_what_the_endpoint_said_about_a_model_outranks_what_the_file_guessed() -> None:
    """The two fields a listing may move: whether this model's block can change mid-conversation, and
    whether a ``system`` message after the front is a prompt.

    They are not choices somebody makes about an id, they are what the endpoint answered, so they are written
    down even for an id the file already describes — and everything else the file chose stays exactly as it
    was. An answer that said nothing leaves the file's own word alone, because a hand-written cell is the only
    place that fact ever lived for an endpoint whose listing does not say it.
    """
    told = Caps(max_output=64, tool_update=ToolUpdate.LEADING_ONLY, prompt_update=PromptUpdate.LEADING_ONLY)
    route = Route(
        name="one",
        dialect="messages",
        base="http://x",
        models=(
            ModelEntry(
                name="small",
                caps=told,
                dialect="responses",
                prefix_cache=PrefixCache.NONE,
            ),
        ),
        unlisted=Caps(max_output=512),
    )

    described = route.described(
        (
            Listed(name="small", tool_update=ToolUpdate.IN_HISTORY, prompt_update=PromptUpdate.IN_HISTORY),
            Listed(name="fresh"),
        )
    )

    assert described[0].caps.tool_update is ToolUpdate.IN_HISTORY, "what the endpoint answered, for an id it named"
    assert described[0].caps.prompt_update is PromptUpdate.IN_HISTORY, "and the same for its prompt"
    assert described[0].caps.max_output == 64, "and the room somebody chose for it is still there"
    assert described[0].dialect == "responses" and described[0].prefix_cache is PrefixCache.NONE, (
        "protocol and cache overrides survive a listing write-back"
    )
    assert described[1].caps.tool_update is ToolUpdate.UNKNOWN, "a row that said nothing states nothing"
    assert described[1].caps.prompt_update is PromptUpdate.UNKNOWN, "neither of the two"
    assert described[1].dialect == "" and described[1].prefix_cache is None, "fresh ids inherit the route"


async def test_chat_needs_a_completion_marker_after_the_first_fragment(serve) -> None:
    body = b'data: {"choices":[{"delta":{"content":"one"}}]}\n\n'
    site = serve()
    base = site.says(Answer(status=200, body=body), _answered({}))
    model = Posted(Routes([_route(base, attempts=(0.0,))]))
    stream = model.stream(_request())
    first = await anext(stream)
    assert isinstance(first, Delta) and first.text == "one"
    with pytest.raises(ModelFailed) as caught:
        _ = await anext(stream)
    assert caught.value.failure is Failure.STREAM
    assert len(site.bodies) == 1


async def test_chat_accepts_a_finish_reason_at_eof(serve) -> None:
    body = b'data: {"choices":[{"delta":{"content":"one"},"finish_reason":"stop"}]}\n\n'
    model = Posted(Routes([_route(serve().says(Answer(status=200, body=body)))]))
    replies = [piece async for piece in model.stream(_request()) if not isinstance(piece, Delta)]
    assert [reply.text for reply in replies] == ["one"]


async def test_a_broken_stream_keeps_progress_without_its_text(serve, tmp_path: Path) -> None:
    body = b'data: {"choices":[{"delta":{"content":"private-fragment"},"index":0}]}\n\n'
    body += b'data: {"choices":\n\n'
    site = serve()
    route = _route(site.says(Answer(status=200, body=body)))
    path = tmp_path / "debug.db"
    with location.set(Location(path, "main", 1, None)), pytest.raises(ModelFailed):
        async for _ in Posted(Routes([route])).stream(_request()):
            pass
    db = sqlite3.connect(path)
    try:
        status, raw, elapsed = db.execute("SELECT status,response,elapsed_ns FROM request").fetchone()
        progress = json.loads(raw)
        assert status == "protocol"
        assert progress["stream_bytes"] == len(body)
        assert progress["deltas"] == 1
        assert progress["headers_ns"] <= progress["first_chunk_ns"] <= progress["first_delta_ns"] <= elapsed
        assert "private-fragment" not in raw
    finally:
        db.close()


class _SummaryStream:
    """A responses endpoint that writes a thought summary, and holds its answer until the thought is read."""

    base: str
    _server: ThreadingHTTPServer

    def __init__(self, read: threading.Event) -> None:
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self._event("response.reasoning_summary_text.delta", {"delta": "thought"})
                said = "said" if read.wait(timeout=PATIENCE) else "late"
                self._event("response.output_text.delta", {"delta": said})
                whole = {
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": said}],
                        }
                    ],
                }
                self._event("response.completed", {"response": whole})
                self.wfile.flush()

            def _event(self, name: str, data: dict[str, object]) -> None:
                line = f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n"
                self.wfile.write(line.encode())
                self.wfile.flush()

            @override
            def log_message(self, format: str, *args: object) -> None:
                del format, args

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self._server.server_port}"
        _ = threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        _ = self._server.shutdown()
        _ = self._server.server_close()


async def test_a_responses_summary_reaches_the_caller_before_the_answer_is_written() -> None:
    read = threading.Event()
    server = _SummaryStream(read)
    route = Route(
        name="local",
        dialect="responses",
        base=server.base,
        models=(ModelEntry(name="m", caps=_caps()),),
    )
    seen: list[tuple[Part, str]] = []
    try:
        async for piece in Posted(Routes([route])).stream(_request()):
            if isinstance(piece, Delta):
                seen.append((piece.part, piece.text))
                read.set()
    finally:
        server.close()

    assert seen == [(Part.THOUGHT, "thought"), (Part.TEXT, "said")], "the summary arrives while the answer is held"


async def test_a_streamed_answer_is_read_as_it_arrives_and_not_when_it_is_over() -> None:
    """Each frame reaches the turn when the endpoint writes it, which is the whole of what streaming is.

    The server here writes one frame and then waits for this test to have *read* it before writing the
    next, so an answer read to its end first never gets past the first: the wait would run out with the
    conversation stuck where a person watching a thinking model sees it — on the first fragment.
    """
    read = threading.Event()
    server = _Held(read)
    try:
        route = _route(server.base)
        pieces: list[str] = []
        async for piece in Posted(Routes([route])).stream(_request("local")):
            if isinstance(piece, Delta):
                pieces.append(piece.text)
                read.set()
    finally:
        server.close()

    assert pieces == ["one ", "two"], "both frames, in the order they were written"


class _Held:
    """A server that says one frame and holds the next until the caller has read the first."""

    base: str
    _server: ThreadingHTTPServer

    def __init__(self, read: threading.Event) -> None:
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self._frame("one ")
                # The second frame is written only for a reader that has read the first: a reader that
                # took the whole body in one piece is still waiting, and is told so by *when* it read it.
                self._frame("two" if read.wait(timeout=PATIENCE) else "late")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def _frame(self, said: str) -> None:
                body = {"choices": [{"delta": {"content": said}, "index": 0}]}
                self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")
                self.wfile.flush()

            @override
            def log_message(self, format: str, *args: object) -> None:
                del format, args

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.base = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


async def test_debug_keeps_each_http_attempt_without_the_conversation(serve, tmp_path: Path) -> None:
    site = serve()
    rejected = Answer(
        status=429,
        headers={"X-Request-ID": "req-435", "X-Private": "private-header"},
        body=b'{"error":{"type":"rate_limit","param":"input[3]","code":"secret-credential","message":"private-text"}}',
    )
    base = site.says(rejected, _answered({}))
    route = _route(base, attempts=(0.0,), secret="secret-credential")
    path = tmp_path / "debug.db"
    with location.set(Location(path, "main", 435, "e7", (("e7", False),))):
        reply = await Posted(Routes([route])).respond(_request())
    assert reply.text == "hello"
    db = sqlite3.connect(path)
    try:
        rows = db.execute("SELECT status,http_status,sha256 FROM request ORDER BY rowid").fetchall()
        assert [row[:2] for row in rows] == [("rate", 429), ("ok", 200)]
        assert rows[0][2] == rows[1][2]
        assert [json.loads(raw)["entries"] for (raw,) in db.execute("SELECT shape FROM request")] == [["e7"], ["e7"]]
        shapes = db.execute(
            "SELECT shape->>'messages', shape->>'parameters'->>'max_completion_tokens' FROM request ORDER BY rowid"
        ).fetchall()
        assert shapes == [(len(body["messages"]), body["max_completion_tokens"]) for body in site.bodies]
        assert db.execute(
            "SELECT response->>'request_id', response->>'type', response->>'param' FROM request WHERE http_status=429"
        ).fetchone() == ("req-435", "rate_limit", "input[3]")
        dump = "".join(db.iterdump())
        assert "private-text" not in dump and "private-header" not in dump
        assert "secret-credential" not in dump and "hello" not in dump
    finally:
        db.close()


async def test_debug_distinguishes_system_prompts_without_keeping_them(serve, tmp_path: Path) -> None:
    site = serve()
    model = Posted(Routes([_route(site.says(_answered({}), _answered({})))]))
    path = tmp_path / "debug.db"
    prompts = ("private instructions", "私有指令")
    with location.set(Location(path, "main", 1, None)):
        for system in prompts:
            _ = await model.respond(
                Request(system=system, messages=(User(text="private message"),), route="local", model="m")
            )
    db = sqlite3.connect(path)
    try:
        rows = db.execute("SELECT shape FROM request ORDER BY rowid").fetchall()
        for (raw,), prompt in zip(rows, prompts, strict=True):
            shape = json.loads(raw)
            assert shape["system_bytes"] == len(prompt.encode())
            assert shape["system_sha256"] == sha256(prompt.encode()).hexdigest()
        dump = "".join(db.iterdump())
        assert all(text not in dump for text in (*prompts, "private message"))
    finally:
        db.close()


async def test_tool_snapshots_follow_wire_order_and_ignore_message_changes(serve, tmp_path: Path) -> None:
    site = serve()
    model = Posted(Routes([_route(site.says(_answered({}), _answered({}), _answered({})))]))
    path = tmp_path / "debug.db"
    tools = tuple(ToolDecl(name=name, schema='{"type":"object"}') for name in ("alpha", "beta"))
    with location.set(Location(path, "main", 1, None)):
        for index, offered in enumerate((tools, tools, tools[::-1])):
            _ = await model.respond(
                Request(messages=(User(text=f"private-{index}"),), tools=offered, route="local", model="m")
            )
    db = sqlite3.connect(path)
    try:
        snapshots = dict(db.execute("SELECT digest,body FROM toolset"))
        assert len(snapshots) == 2
        keys = db.execute("SELECT shape->>'tools_sha256' FROM request ORDER BY rowid")
        for (key,), received in zip(keys, site.bodies, strict=True):
            raw = snapshots[key]
            assert sha256(raw).hexdigest() == key
            assert json.loads(raw) == received["tools"]
            assert b"private-" not in raw
    finally:
        db.close()


async def test_a_live_observer_can_fail_without_losing_the_reply(serve) -> None:
    site = serve()
    route = _route(site.says(Answer(status=429, body=b"{}"), _answered({})), attempts=(0.0,))
    seen: list[TransportEvent] = []

    def observe(event: TransportEvent) -> None:
        seen.append(event)
        raise RuntimeError("observer disconnected")

    reply = await Posted(Routes([route]), debug=observe).respond(_request())
    assert reply.text == "hello"
    assert [(event.outcome, event.status) for event in seen] == [
        ("pending", None),
        ("rate", 429),
        ("pending", None),
        ("ok", 200),
    ]
    assert seen[0].key == seen[1].key != seen[2].key == seen[3].key


async def test_concurrent_turns_keep_separate_transport_records(serve, tmp_path: Path) -> None:
    path = tmp_path / "debug.db"
    turns = range(1, 9)
    model = Posted(Routes([_route(serve().says(*(_answered({}) for _ in turns)))]))

    async def ask(turn: int) -> None:
        with location.set(Location(path, f"child-{turn}", turn, None)):
            assert (await model.respond(_request())).text == "hello"

    await asyncio.gather(*(ask(turn) for turn in turns))
    db = sqlite3.connect(path)
    try:
        rows = db.execute("SELECT session,turn,status FROM request ORDER BY turn").fetchall()
        assert rows == [(f"child-{turn}", turn, "ok") for turn in turns]
    finally:
        db.close()


async def test_a_locked_debug_database_leaves_the_answer_intact(serve, tmp_path: Path) -> None:
    path = tmp_path / "debug.db"
    model = Posted(Routes([_route(serve().says(_answered({})))]))
    db = sqlite3.connect(path)
    try:
        _ = db.execute("BEGIN IMMEDIATE")
        with location.set(Location(path, "main", 1, None)):
            assert (await model.respond(_request())).text == "hello"
    finally:
        db.close()


@pytest.mark.parametrize("streaming", [False, True])
async def test_cancelling_a_network_wait_closes_the_debug_row(serve, tmp_path: Path, streaming: bool) -> None:
    site = serve()
    arrived, gate = threading.Event(), threading.Event()
    model = Posted(Routes([_route(site.says(Answer(arrived=arrived, gate=gate)))]))
    path = tmp_path / "debug.db"

    async def ask() -> None:
        with location.set(Location(path, "main", 1, None)):
            if streaming:
                async for _ in model.stream(_request()):
                    pass
            else:
                _ = await model.respond(_request())

    try:
        async with asyncio.TaskGroup() as tasks:
            task = tasks.create_task(ask())
            assert await asyncio.to_thread(arrived.wait, PATIENCE)
            _ = task.cancel()
    finally:
        gate.set()
    assert task.cancelled()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT streaming, status FROM request").fetchall() == [(streaming, "cancelled")]


@pytest.mark.parametrize("stop", ["exit", "cancel"])
def test_interruption_after_a_stream_fragment_leaves_the_attempt_pending(serve, tmp_path: Path, stop: str) -> None:
    body = b'data: {"choices":[{"delta":{"content":"first"},"index":0}]}\n\ndata: [DONE]\n\n'
    base = serve().says(Answer(status=200, body=body))
    path = tmp_path / "debug.db"
    program = """import asyncio, os, sys
from pathlib import Path
from tests.test_kernel.test_route import Location, Posted, Routes, _request, _route, location

async def run():
    model = Posted(Routes([_route(sys.argv[1])]))
    with location.set(Location(Path(sys.argv[2]), "main", 7, "e12")):
        stream = model.stream(_request())
        assert (await anext(stream)).text == "first"
        if sys.argv[3] == "exit":
            os._exit(73)
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

try:
    asyncio.run(run())
except asyncio.CancelledError:
    sys.exit(74)
"""
    result = subprocess.run([sys.executable, "-c", program, base, str(path), stop], timeout=PATIENCE, check=False)
    assert result.returncode == (73 if stop == "exit" else 74)
    db = sqlite3.connect(path)
    try:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("SELECT session,turn,cursor,status FROM request").fetchall() == [
            ("main", 7, "e12", "pending")
        ]
    finally:
        db.close()


async def test_a_damaged_debug_database_leaves_the_answer_intact(serve, tmp_path: Path) -> None:
    path = tmp_path / "debug.db"
    _ = path.write_bytes(b"broken")
    site = serve()
    route = _route(site.says(_answered({})))
    with location.set(Location(path, "main", 1, None)):
        reply = await Posted(Routes([route])).respond(_request())
    assert reply.text == "hello"
    assert path.read_bytes() == b"broken"
