"""Routing: what one asking costs, what a person is told when it could not be made, and which route
answers.

A story reads the consequences of a route without a route: the model is still scripted, and what is
scripted is the *answer* a route would have produced — including the answer "I could not ask". That keeps
these stories about the turn's end and the screen, which is what a story is for, while the HTTP side of a
route is tested where a body and a status can be asserted (``tests/test_kernel/test_route.py``).

The other two faces a route has are here because they are exactly the two a story can see: **what the
model was asked** (which route, and which cache key) and **what the screen said** about it. The cost of a
request is here for the same reason — it has no place in the history — and so is what became of an answer
that was cut short, which reaches the history as a line to the model.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from plyngent.cli.profile import Profile, read, write
from plyngent.kernel.failure import Failure
from plyngent.kernel.lm import Caps
from plyngent.kernel.lm.route import ModelEntry, Route
from plyngent.kernel.model import Assistant, Call, Note, Picture, Reply, Result, Stop, Usage, User
from plyngent.kernel.trail import NOTICE_MARKER, Attempt, StateChange
from plyngent.kernel.turn import Turn
from plyngent.wire.command import SetModel
from plyngent_creative.model import Failing, ScriptedModel, calling, text
from tests.loopback import listed
from tests.stories.driver import Story

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    type Scripted = Callable[..., Awaitable[Story]]


def _route(name: str, dialect: str = "messages", *, pictures: bool = False) -> Route:
    """One endpoint a story can name, with nothing behind it: the scripted model answers."""
    return Route(
        name=name,
        dialect=dialect,
        base=f"http://{name}.invalid/v1",
        models=(ModelEntry(name="m", caps=Caps(max_output=64, pictures=pictures)),),
    )


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
"""A picture, as the bytes a file would hold: the signature is what says what it is."""


async def test_a_turn_that_could_not_ask_says_which_kind_of_trouble_it_met(story_with: Scripted) -> None:
    """A model that could not be asked ends the turn with the kind and the sentence, and the session goes on.

    The kind is the word a program switches on and the sentence is what a person reads, and both have to
    arrive: a terminal that only said "the turn failed" is where ``main`` ended up, with the reason
    somewhere in a traceback nobody was allowed to print.
    """
    story = await story_with(
        Failing(Failure.PERMISSION, "local answered 401: the key was not accepted"),
        text("and then it worked"),
    )

    await story.type("a first thought")
    await story.until("Turn 1 failed (permission)")
    await story.type("a second thought")
    await story.finished(2)

    assert story.screen()[:3] == (
        "Turn 1 started (chat)",
        "Turn 1 failed (permission): local answered 401: the key was not accepted",
        "Turn 2 started (chat)",
    ), "the failure is reported and the session is not held by it"
    assert story.screen()[-1] == "Turn 2 finished"
    assert len(story.requests()) == 2, "the second turn really asked again"


async def test_what_one_asking_cost_is_on_the_screen(story_with: Scripted) -> None:
    """The cache numbers, said out loud: what was sent, what came back, and what was cached.

    ``cached`` is shown only when the endpoint reported one, because a provider that said nothing and a
    provider that reported a miss are different facts and one line cannot carry both.
    """
    story = await story_with(
        Reply(text="costly", usage=Usage(prompt=1200, completion=30, cached=900)),
        Reply(text="silent", usage=Usage(prompt=1300, completion=20)),
    )

    await story.type("first")
    await story.finished(1)
    await story.type("second")
    await story.finished(2)

    assert "Turn 1 tokens 1200+30 (900 cached)" in story.screen()
    assert "Turn 2 tokens 1300+20" in story.screen()
    assert "Turn 2 tokens 1300+20 (" not in "".join(story.screen()), "a silent provider says nothing"


async def test_an_answer_cut_at_the_limit_says_so(story_with: Scripted) -> None:
    """An answer that hit its output limit is one a person is told about, before the turn's own end.

    The cut is not the end of the turn — the history keeps what was said and the next round continues from
    it — so the line arrives between the words and the finish, which is where a reader needs it.
    """
    story = await story_with(Reply(text="half a sen", stop=Stop.LENGTH), text("the rest of it"))

    await story.type("say something long")
    await story.finished()

    assert story.screen()[:3] == (
        "Turn 1 started (chat)",
        "Turn 1 answer was cut short (length)",
        "half a sen",
    ), "the cut is said before the text, because that is when it is worth knowing"


async def test_an_ending_this_build_does_not_know_is_kept_and_said(story_with: Scripted) -> None:
    """A word nobody here has read is not the same fact as an answer that finished.

    The answer is kept — it is the model's words either way — and the person is told the ending is
    not one this build knows. Nothing about it is written into the history, because the turn
    continues from that answer like any other.
    """
    story = await story_with(Reply(text="half a sen", stop=Stop.UNKNOWN, ended="turn_limit_reached"))

    await story.type("say something long")
    await story.finished()

    assert "Turn 1 answer stopped early, and this build does not know why" in story.screen()
    assert "half a sen" in story.screen()


async def test_an_unknown_ending_with_nothing_said_names_the_word(story_with: Scripted) -> None:
    """The one place the endpoint's word survives: a turn that failed for want of a reading of it."""
    story = await story_with(Reply(stop=Stop.UNKNOWN, ended="turn_limit_reached"))

    await story.type("say something long")
    await story.until("Turn 1 failed")

    failed = [line for line in story.screen() if line.startswith("Turn 1 failed")]
    assert failed == [
        "Turn 1 failed (stream): the model answered with nothing: no words, and no call to run; "
        "its word for why, which this build has no reading for, was 'turn_limit_reached'"
    ], f"the word is the whole of what is known: {story.screen()!r}"


async def test_a_cut_answer_is_asked_again_in_the_same_turn(story_with: Scripted) -> None:
    """An answer that ran out of room is one with more to say, and the person is already waiting.

    So the turn asks again before it ends: what was said is kept, the model is told where it stopped,
    and the next request continues from that answer.
    """
    story = await story_with(Reply(text="half a sen", stop=Stop.LENGTH), text("the rest of it"))

    await story.type("say something long")
    await story.finished(1)

    first, second = story.requests()
    assert first.messages == (User(text="say something long"),)
    assert second.messages == (
        User(text="say something long"),
        Assistant(text="half a sen"),
        Note(text=f"{NOTICE_MARKER}\nthe answer you gave last stopped at the output limit, so it ended mid-thought"),
    ), "the model is told where it stopped, and the round continues from what it said"
    assert "the rest of it" in story.screen()
    assert "written: the last answer hit the output limit" in "\n".join(story.screen()), (
        "and a person reads the same fact in their own words"
    )


async def test_half_a_call_in_a_cut_answer_is_not_run(story_with: Scripted) -> None:
    """A call is a value only when its arguments are whole, so half of one is nothing to act on."""
    story = await story_with(
        Reply(text="looking", calls=(Call(id="c1", tool="listdir", arguments='{"path":'),), stop=Stop.LENGTH),
        text("done"),
    )

    await story.type("look")
    await story.finished()

    _first, second = story.requests()
    assert not any(isinstance(message, Result) for message in second.messages), "no tool ran"
    assert second.messages[1] == Assistant(text="looking"), "the words it did say are kept; the call is not"


async def test_a_paused_answer_is_asked_again_without_waiting(story_with: Scripted) -> None:
    """``pause_turn`` is the endpoint pausing its own work, and the same request continues it."""
    story = await story_with(Reply(text="half", stop=Stop.PAUSED), text("the rest"))

    await story.type("go on")
    await story.finished(1)

    _first, second = story.requests()
    assert second.messages[1] == Assistant(text="half")
    assert second.messages[2].text.endswith("where the server paused its own work, so it ended mid-thought")


async def test_a_turn_asks_again_only_as_often_as_it_was_told(story_with: Scripted) -> None:
    """`[turn] retry_depth` is the count for a cut answer too: two allows two continuations and no more."""
    story = await story_with(
        *(Reply(text=f"part {number}", stop=Stop.LENGTH) for number in range(3)), turn=Turn(retry_depth=2)
    )

    await story.type("say something long")
    await story.finished()

    assert len(story.requests()) == 3, "the third answer is the last one the turn pays for"
    assert "part 2" in story.screen()


async def test_a_cut_the_provider_chose_is_not_something_to_carry_on_from(story_with: Scripted) -> None:
    """A refused answer is a cut too, and it is the one a model must not be told to continue.

    ``Stop.REFUSED`` is the provider deciding not to say the rest; "it ended mid-thought" would be this
    kernel telling a model to say what somebody else stopped it from saying.
    """
    story = await story_with(Reply(text="no", stop=Stop.REFUSED), text("fine"))

    await story.type("say something long")
    await story.finished(1)
    await story.type("go on")
    await story.finished(2)

    _first, second = story.requests()
    assert not any(isinstance(message, Note) for message in second.messages), "nothing was said about it"


async def test_an_answer_cut_before_it_said_anything_names_the_room_it_used(story_with: Scripted) -> None:
    """A cut is not an answer by itself: one that stopped having said nothing is a turn that failed.

    The kind is the endpoint's own — it named the limit, so the limit is what a person and a program are
    told — and the sentence carries the number that explains the shape: the answer used the whole room it
    was given, on something nobody can read.
    """
    story = await story_with(
        Reply(stop=Stop.LENGTH, usage=Usage(prompt=20, completion=64)), routes=[_route("one")], turn=Turn(retry_depth=0)
    )

    await story.type("say something long")
    await story.until("Turn 1 failed")

    failed = [line for line in story.screen() if line.startswith("Turn 1 failed")]
    assert failed == [
        "Turn 1 failed (limit): the model answered with nothing: no words, and no call to run; "
        "it used all 64 tokens the answer was given"
    ], f"the cut names itself and the room it spent: {story.screen()!r}"


async def test_a_session_is_asked_by_the_route_it_names(story_with: Scripted) -> None:
    """The name a session chose is what reaches the model, and changing it is one line on the screen.

    The route is read at the boundary of each request, which is what makes a change legal mid-turn and
    what makes the assertion possible at all: the story reads the request the model was asked, and the
    route is a field of it.
    """
    story = await story_with(text("first"), text("second"), routes=[_route("one"), _route("two")], route="one")

    await story.type("a thought")
    await story.finished(1)
    await story.type("/route two")
    await story.until("Route: two (epoch 2)")
    await story.type("another thought")
    await story.finished(2)

    assert story.requests()[0].route == "one", "a session that never chose asks the host's default"
    assert story.requests()[1].route == "two"
    assert "Route: two (epoch 2)" in story.screen(), "the change is said out loud, with its epoch"


async def test_a_route_that_does_not_exist_is_refused_and_nothing_moves(story_with: Scripted) -> None:
    """A name this kernel does not have is answered where it was asked, and the session keeps asking.

    No third state: a route either exists here or is refused, and a refusal writes nothing — the next
    request goes where the last one went.
    """
    story = await story_with(text("first"), text("second"), routes=[_route("one")], route="one")

    await story.type("a thought")
    await story.finished(1)
    await story.type("/route nowhere")
    await story.until("Route refused: no route named 'nowhere' here")
    await story.type("another thought")
    await story.finished(2)

    assert "Route refused: no route named 'nowhere' here" in story.screen()
    assert [asked.route for asked in story.requests()] == ["one", "one"]


async def test_the_cache_key_stays_with_the_session_as_its_prompt_moves(story_with: Scripted) -> None:
    """Tool disclosures and a compaction move the prefix, and leave the provider key with the session.

    The key identifies one conversation, not one prompt version; the local epoch counters stay available
    for diagnosing why a prefix changed.
    """
    story = await story_with(text("one"), text("two"), text("three"), routes=[_route("one")], route="one")

    await story.type("a thought")
    await story.finished(1)
    await story.type("/compact --text settled")
    await story.until("Summary e")
    await story.require("fs")
    await story.type("another thought")
    await story.finished(2)

    keys = [asked.cache_key for asked in story.requests()]
    assert len(keys) == 2 and len(set(keys)) == 1, "one conversation keeps one opaque key"
    assert keys[0] and "main" not in keys[0], "the provider key does not expose the local session name"
    assert [asked.session_key for asked in story.requests()] == keys, (
        "the request carries the same identity for headers"
    )
    assert story.plan_epoch == 1, "the local prefix counter still records the compaction"


async def test_the_route_a_session_chose_outlives_a_restart(tmp_path: Path) -> None:
    """A route is a setting: reopening the conversation reopens the choice.

    Without this a restarted client would quietly fall back to the default model, and the conversation
    would continue in a voice nobody asked for.
    """
    journal = tmp_path / "journal.db"
    root = tmp_path / "workspace"
    routes = [
        _route("one"),
        Route(
            name="two",
            dialect="messages",
            base="http://two.invalid/v1",
            models=(
                ModelEntry(name="small", caps=Caps(max_output=64)),
                ModelEntry(name="big", caps=Caps(max_output=64)),
            ),
        ),
    ]

    first = await Story.start(root, model=ScriptedModel([text("first")]), routes=routes, route="one", journal=journal)
    try:
        await first.opened()
        initial = first.session_key
        await first.type("a thought")
        await first.finished()
        assert first.requests()[0].cache_key == initial
        await first.type("/route two")
        await first.until("Route: two")
        await first.type("/model use small")
        await first.chose("small")
        first_key = first.requests()[0].cache_key
    finally:
        await first.close()

    second = await Story.start(
        root, model=ScriptedModel([text("second")]), routes=routes, route="one", journal=journal, choosing=True
    )
    try:
        await second.opened()
        await second.completions("route", "model")
        assert set(second.editor.known["route"]) == {"one", "two"}
        assert set(second.editor.known["model"]) == {"small", "big"}
        await second.type("another thought")
        await second.finished(2)

        assert second.requests()[0].route == "two", "the session remembered which route it chose"
        assert second.requests()[0].cache_key == first_key, (
            "and the provider key resumes from the journal with the same conversation identity"
        )
    finally:
        await second.close()


async def test_a_stream_that_stopped_early_says_the_same_call_may_work(story_with: Scripted) -> None:
    """The endpoint stopped talking, and nothing about the request was wrong.

    That is a different fact from "the request was written wrong", and it is the one a retry decides
    on: the world may fix this, so the next move is the same call.
    """
    story = await story_with(
        Failing(Failure.STREAM, "the stream ended before its last frame"), turn=Turn(retry_depth=0)
    )

    await story.type("a thought")
    await story.until("Turn 1 failed")

    (attempt,) = await _attempts(story)
    assert (attempt.failure, attempt.retry) == ("stream", "same_call")
    assert "Turn 1 failed (stream): the stream ended before its last frame" in story.screen()


async def _attempts(story: Story) -> tuple[Attempt, ...]:
    """Every attempt row this session's journal holds, found the way a reader would: as its roots.

    An attempt is written with no parent, so it sits beside the conversation— which is
    why the roots are where to look, and why finding one here also proves it cannot have become a place
    the conversation continues from.
    """
    trail = story.host.trail
    shape = await trail.shape(story.session)
    rows = [await trail.entry(story.session, one) for one in shape.roots]
    return tuple(row.payload for row in rows if row is not None and isinstance(row.payload, Attempt))


async def test_a_failed_attempt_is_a_row_a_restart_can_read(tmp_path: Path) -> None:
    """A request nobody answered is written down, with the route epoch that was in force.

    R4 asked for attempts to be first-class, and this is their first writer: the setting says which route
    a session asks *now*, and the row says which one it asked when it tried — the only way "which model
    was that" is answerable after a restart.
    """
    journal = tmp_path / "journal.db"
    root = tmp_path / "workspace"

    first = await Story.start(
        root,
        model=ScriptedModel([Failing(Failure.BUSY, "one answered 429: slow down")]),
        routes=[_route("one"), _route("two")],
        route="one",
        journal=journal,
        turn=Turn(retry_depth=0),
    )
    try:
        await first.type("a thought")
        await first.until("Turn 1 failed")
        await first.type("/route two")
        await first.until("Route: two")
    finally:
        await first.close()

    second = await Story.start(
        root,
        model=ScriptedModel([text("later")]),
        routes=[_route("one"), _route("two")],
        route="one",
        journal=journal,
    )
    try:
        (attempt,) = await _attempts(second)

        assert attempt.turn == 1
        assert attempt.route == "one", "the route it asked, not the one the session chose afterwards"
        assert attempt.epoch == 1, "and the epoch that route stood at: the client picked one as it started"
        assert (attempt.failure, attempt.retry) == ("busy", "same_call"), (
            "the closed-set words, so a row outlives a change to either set"
        )
        assert attempt.says == "one answered 429: slow down"
    finally:
        await second.close()


async def test_an_attempt_beside_the_chain_does_not_move_where_the_conversation_continues(story_with: Scripted) -> None:
    """The row is a root, so a conversation that ended in a failure continues exactly where it was.

    The failure arrives after the person's line was written, so the history is one entry — and the
    attempt, written beside it, must not become the tip a restarted client would continue from. The kind
    here is one the world cannot lift, because a retried failure asks again before anybody types.
    """
    story = await story_with(Failing(Failure.PROTOCOL, "local answered nonsense"), text("after"))

    await story.type("a thought")
    await story.until("Turn 1 failed")
    await story.type("another thought")
    await story.finished(2)

    assert story.requests()[1].messages[0].text == "a thought", "the second turn continued the chain"
    assert len(story.requests()[1].messages) == 2, "both lines, and no row in between"


async def test_a_conversation_tells_the_endpoint_which_of_its_models_it_asks(story_with: Scripted) -> None:
    """The model is a setting of the conversation, and the request carries the id it names.

    Two models behind one route, and another chosen mid-conversation: the next request asks for that id,
    which is the whole of what the endpoint is told about the choice, and the choice itself is one more
    row on the chain. Nothing about the route moves.
    """
    route = Route(
        name="local",
        dialect="messages",
        base="http://local.invalid/v1",
        models=(
            ModelEntry(name="small", caps=Caps(max_output=64)),
            ModelEntry(name="big", caps=Caps(max_output=4096)),
        ),
    )
    story = await story_with(text("hello"), text("and again"), routes=[route], route="local")

    await story.type("a first thought")
    await story.finished(1)
    other = await story.another_client()
    assert other.submit(SetModel(session=story.session, model="big")), "a second connection moves the setting"
    await story.chose("big")
    await story.type("a second thought")
    await story.finished(2)

    assert [request.model for request in story.requests()] == ["small", "big"], (
        "the id the client chose first, and then the one it moved to"
    )
    chosen = [
        json.loads(entry.payload.value)
        for entry in await story.host.trail.entries(story.session)
        if isinstance(entry.payload, StateChange) and entry.payload.key == "model"
    ]
    assert chosen == [{"name": "small", "epoch": 1}, {"name": "big", "epoch": 2}], (
        "the choice is a setting on the chain, not a turn"
    )


async def test_the_model_word_says_what_answers_and_what_could(story_with: Scripted) -> None:
    """One word, one sentence and one table — and the table is the kernel's answer.

    ``/model`` is what this conversation asks for, ``/model list`` is every id its route offers with the
    one it is asking for marked, and ``/model use`` moves it, which the next request carries.
    """
    route = Route(
        name="local",
        dialect="messages",
        base="http://local.invalid/v1",
        models=(
            ModelEntry(name="small", caps=Caps(max_output=64)),
            ModelEntry(name="big", caps=Caps(max_output=4096)),
        ),
    )
    story = await story_with(text("hello"), text("and again"), routes=[route], route="local")

    await story.type("/model")
    await story.wrote("local: small")

    before = len(story.notices())
    await story.type("/model list")
    await story.wrote("big  answers up to 4096")
    assert story.notices()[before:] == (
        "local: small",
        "  small  answers up to 64  (this conversation)",
        "  big  answers up to 4096",
    ), "every id the route offers, and which of them is this conversation's"

    await story.type("/model use big")
    await story.until("Model: big")
    await story.type("a thought")
    await story.finished()

    assert story.requests()[-1].model == "big", "and the next request asks for it"


async def test_the_route_word_says_which_endpoint_answers_and_which_there_are(story_with: Scripted) -> None:
    """One word, one sentence and one table, and the table is the kernel's answer.

    ``/route`` is what this conversation asks, and it is a read of the route table:
    a model table, a route that describes no model still has a name and a dialect, and "where am I being
    answered" does not depend on whether the file said which ids it has.
    """
    routes = [
        Route(name="one", dialect="chat-completions", base="http://one.invalid/v1"),
        Route(
            name="two",
            dialect="messages",
            base="http://two.invalid/v1",
            provider="gateway",
            models=(ModelEntry(name="m", caps=Caps(max_output=64)),),
        ),
    ]
    story = await story_with(text("hello"), routes=routes, route="two")

    await story.type("/route")
    await story.wrote("This conversation asks two")
    assert story.notices()[-3:] == (
        "This conversation asks two",
        "  one  chat-completions",
        "  two  messages, gateway  (this conversation)",
    ), "every endpoint there is, and which one this conversation asks"

    await story.type("a thought")
    await story.finished()


async def test_a_client_asks_for_the_model_its_profile_remembers(tmp_path: Path) -> None:
    """The choice lives in the client's own memory, and the kernel is told with one command.

    A run that has chosen before says the same id again without asking, which is the whole of what the
    profile is for — and the request is what proves it reached the kernel.
    """
    route = Route(
        name="local",
        dialect="messages",
        base="http://local.invalid/v1",
        models=(
            ModelEntry(name="small", caps=Caps(max_output=64)),
            ModelEntry(name="big", caps=Caps(max_output=4096)),
        ),
    )
    profile = tmp_path / "profile.toml"
    write(profile, route="local", model="big")

    story = await Story.start(
        tmp_path / "ws",
        model=ScriptedModel([text("hello")]),
        routes=[route],
        route="local",
        journal=tmp_path / "journal.db",
        profile=profile,
        choosing=True,
        interactive=False,
    )
    try:
        await story.type("a thought")
        await story.finished()

        assert story.requests()[-1].model == "big", "the remembered id is what the endpoint is asked for"
        assert not story.editor.asked, "and nothing was asked, because the profile answered"
    finally:
        await story.close()


async def test_a_client_with_nobody_to_ask_lists_the_models_it_could_have_meant(tmp_path: Path) -> None:
    """A pipe is not a person, so the run says which ids there are and lets the turn refuse.

    The kernel's own refusal is what a turn with no model gets; this line exists so the person who reads
    the output knows what to type next, and so a script fails.
    """
    route = Route(
        name="local",
        dialect="messages",
        base="http://local.invalid/v1",
        models=(ModelEntry(name="small", caps=Caps(max_output=64)),),
    )

    story = await Story.start(
        tmp_path / "ws",
        model=ScriptedModel([text("hello")]),
        routes=[route],
        route="local",
        journal=tmp_path / "journal.db",
        profile=tmp_path / "profile.toml",
        choosing=True,
        interactive=False,
    )
    try:
        await story.type("a thought")
        await story.wrote("no model chosen for local: say /model use <id>, and it offers small")
        await story.until("no model to ask")
        said = [line for line in story.notices() if not line.startswith("main")]
        assert said == ["no model chosen for local: say /model use <id>, and it offers small"], (
            "the one line this run says, beside the status rows every run has"
        )
        assert "no model to ask" in story.screen()[-1], "and the turn is the kernel's own refusal"
    finally:
        await story.close()


async def test_a_client_with_no_memory_asks_which_model_to_ask_for(tmp_path: Path) -> None:
    """With nothing remembered and a person in front of it, the run asks — and writes the answer down.

    The question is the same shape every other one in this client is (a ``Selection``), so a terminal asks
    it the one way it asks anything, and the next run does not have to ask at all.
    """
    route = Route(
        name="local",
        dialect="messages",
        base="http://local.invalid/v1",
        models=(
            ModelEntry(name="small", caps=Caps(max_output=64)),
            ModelEntry(name="big", caps=Caps(max_output=4096)),
        ),
    )
    profile = tmp_path / "profile.toml"

    story = await Story.start(
        tmp_path / "ws",
        model=ScriptedModel([text("hello")]),
        routes=[route],
        route="local",
        journal=tmp_path / "journal.db",
        profile=profile,
        choosing=True,
    )
    try:
        await story.answer("big")
        await story.type("a thought")
        await story.finished()

        assert [question.prompt for question in story.editor.asked] == ["Which model should local answer with"]
        assert story.requests()[-1].model == "big"
        assert read(profile) == Profile(route="local", model="big"), "and the next run says it without asking"
    finally:
        await story.close()


async def test_a_route_that_describes_no_model_asks_a_person_for_the_id(tmp_path: Path, serve) -> None:
    """Nothing to choose from is not nothing to ask: the person is asked for the id itself.

    A new profile names an endpoint and no model, because the ids are the endpoint's fact and rarely
    something a person can type from memory. The endpoint is asked first — a menu of what it says beats a
    prompt to type a word — and a route whose endpoint says it has nothing falls back to prose, because a
    list of no options is a question with no answer. What the person says becomes the id the next request
    carries, exactly as a remembered one would.
    """
    site = serve()
    base = site.says(listed())
    route = Route(name="local", dialect="messages", base=f"{base}/v1")
    profile = tmp_path / "profile.toml"

    story = await Story.start(
        tmp_path / "ws",
        model=ScriptedModel([text("hello")]),
        routes=[route],
        route="local",
        journal=tmp_path / "journal.db",
        profile=profile,
        choosing=True,
    )
    try:
        await story.answer("some-id")
        await story.type("a thought")
        await story.finished()

        assert [question.prompt for question in story.editor.asked] == ["Which model should local answer with"]
        assert site.asked == ["/v1/models"], "the endpoint was asked first, and it had nothing to offer"
        assert story.requests()[-1].model == "some-id", "the id the person gave is what the endpoint is asked for"
        assert read(profile) == Profile(route="local", model="some-id"), "and it is remembered like any other"
    finally:
        await story.close()


async def _read_a_picture(story: Story) -> Result:
    """Put a picture in the workspace, read it, and answer the message the model was left with.

    Waits for the turn to end: reading a picture is a
    file read, which a tool hands to a thread, and the request the answer belongs to is assembled after
    that thread reports back.
    """
    (story.workspace / "pic.png").write_bytes(PNG)
    await story.type("look at the picture")
    await story.finished()
    last = story.requests()[-1].messages[-1]
    assert isinstance(last, Result), "the second request ends with what the read came back with"
    return last


async def test_a_route_that_cannot_see_is_told_about_a_picture_in_words(story_with: Scripted) -> None:
    """A blind route reads the handle, and nothing is fetched on its behalf.

    The words are true either way — the format, the size, and where it went — which is why `read` no
    longer says a picture cannot be shown: down one route it can, and down another the sentence would be
    a lie the same result had to live with.
    """
    story = await story_with(
        calling("read", {"path": "pic.png"}),
        text("say it in words"),
        routes=[_route("blind")],
        route="blind",
    )

    seen = await _read_a_picture(story)

    assert seen.pictures == (), "a model that cannot read pixels is not sent any"
    assert seen.documents == ("d1",), "the handle is still the machine-readable half of the answer"
    assert "kept as d1" in seen.text


async def test_a_route_that_can_see_is_given_the_bytes(story_with: Scripted) -> None:
    """A route that can see is handed the image itself, fetched from the store at request time.

    Both gates have to be open: the route's model must read pictures *and* its dialect must have a channel
    for one. The third case in this story is the second gate on its own — a seeing model behind a
    text-only wire — and it is answered the same way as a blind one.
    """
    story = await story_with(
        calling("read", {"path": "pic.png"}),
        text("what is it?"),
        routes=[_route("seeing", pictures=True)],
        route="seeing",
    )

    seen = await _read_a_picture(story)

    assert seen.pictures == (Picture(media="image/png", data=PNG),), "the bytes, with the type they are"
    assert seen.documents == ("d1",), "and the handle stays, because the row is what a restart reads"

    text_only = await story_with(
        calling("read", {"path": "pic.png"}),
        text("what is it?"),
        routes=[_route("old", dialect="chat-completions-legacy", pictures=True)],
        route="old",
    )
    unwired = await _read_a_picture(text_only)
    assert unwired.pictures == (), "a dialect with no image channel does not get a picture either"
