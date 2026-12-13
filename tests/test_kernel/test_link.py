"""One connection's lanes: what a link takes, what it hands over, and what it drops.

A story can see a question answered and a call returned. What it cannot see is a *late* one: a stale
answer has no effect anywhere outside the connection, because the deadline already wrote the history. That
is the whole of this file — the drops, and the pairing by id that makes them necessary. It is also where a
rule stopped being written *where the question was asked*: settling now happens on the side that reads the
answer lane, so one process and one socket settle an answer the same way.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from msgspec.structs import replace

from plyngent.kernel import link as link_module
from plyngent.kernel.channel import InProcChannel
from plyngent.kernel.ledger import Ledger
from plyngent.kernel.link import Link
from plyngent.wire.ask import (
    Agreed,
    By,
    CallSettled,
    Confirmation,
    FreeText,
    Invocation,
    Returned,
    Selection,
    Settled,
    Severity,
    Written,
)
from plyngent.wire.bind import Bind
from plyngent.wire.command import Cancel, Open
from plyngent.wire.event import Deleted, TurnStarted
from plyngent.wire.flow import Ack, Mark
from plyngent.wire.manifest import KernelManifest

if TYPE_CHECKING:
    from plyngent.wire.ask import AnyAnswer, AnyAsk


def _link(
    ledger: Ledger | None = None,
    *,
    manifest: KernelManifest | None = None,
    ledgers: dict[str, Ledger] | None = None,
    call_timeout: float | None = 0.5,
) -> Link:
    """One connection to nothing in particular: a channel, and the link the kernel's half would hold."""
    link = Link(
        InProcChannel(),
        manifest=manifest,
        ledger=ledger,
        ledgers=ledgers,
        timeout=0.5,
        call_timeout=call_timeout,
    )
    link.start()
    return link


async def _asked(link: Link, *, prompt: str, patience: float) -> tuple[AnyAsk, asyncio.Task[AnyAnswer]]:
    """One question asked, the question a client would read, and the word that it reached a person."""
    asking = asyncio.create_task(link.ask(FreeText(prompt=prompt, default="", timeout=patience)))
    asked = await anext(link.questions())
    assert link.ready(asked.id) is True, "the question has been handed over, so a client could say it landed"
    return asked, asking


async def _written(asking: asyncio.Task[AnyAnswer]) -> str | None:
    """What a finished ask came to, insisting it came to an answer of the written kind."""
    answer = await asking
    assert isinstance(answer, Written), answer
    return answer.text


def _quick(**overrides: float) -> KernelManifest:
    """A manifest whose clocks are short enough for a test to wait through, and nothing else changed."""
    return replace(KernelManifest(), **overrides)


async def test_a_client_that_answers_pings_is_asked_and_the_answer_is_kept() -> None:
    """The round trip is the connection's own clock, and the kernel is the one counting it."""
    link = Link(InProcChannel(), manifest=_quick(ack_interval=0.01, dead_after=0.5))
    link.start()
    try:
        _ = link.bind(Bind(pings=True))
        assert (await link.declared()) is not None

        ping = await asyncio.wait_for(anext(link.pings()), 1.0)
        assert ping.id > 0, "the number is the kernel's, handed over for the client to repeat"

        assert link.pong(ping.id) is True
        await asyncio.sleep(0.02)

        assert not link.gone(), "an answered round trip is a client that is there"
    finally:
        link.close()


async def test_a_client_that_stops_answering_is_hung_up_on() -> None:
    """A frozen client is the case no ack could catch: nothing is queued, and nothing is being drawn."""
    link = Link(InProcChannel(), manifest=_quick(ack_interval=0.01, dead_after=0.03))
    link.start()
    try:
        _ = link.bind(Bind(pings=True))
        assert (await link.declared()) is not None

        _ = await asyncio.wait_for(anext(link.pings()), 1.0)
        for _ in range(200):
            if link.dead:
                break
            await asyncio.sleep(0.005)

        assert link.dead, "the client never answered, so the connection was dropped"
    finally:
        link.close()


async def test_a_client_that_said_it_does_not_answer_pings_is_never_asked() -> None:
    """Being old is not the same as being gone: a client that declined is judged the way it always was."""
    link = Link(InProcChannel(), manifest=_quick(ack_interval=0.01, dead_after=0.03))
    link.start()
    try:
        _ = link.bind(Bind())
        assert (await link.declared()) is not None

        with pytest.raises(TimeoutError):
            _ = await asyncio.wait_for(anext(link.pings()), 0.2)

        assert not link.dead, "and it is not dropped for not answering a question nobody asked it"
    finally:
        link.close()


async def test_a_client_that_answers_pings_is_not_judged_by_its_backlog() -> None:
    """Keeping up and being there are two facts, and the ack is only the first of them."""
    link = Link(InProcChannel(), manifest=_quick(ack_interval=0.01, dead_after=0.5), backlog=1)
    link.start()
    try:
        _ = link.bind(Bind(pings=True))
        assert (await link.declared()) is not None

        for _ in range(5):
            link.emit(TurnStarted())
        ping = await asyncio.wait_for(anext(link.pings()), 1.0)
        assert link.pong(ping.id) is True

        assert not link.gone(), "behind and answering is a slow client, and a slow client is a client"
    finally:
        link.close()


async def test_an_answer_the_kernel_no_longer_wants_changes_nothing() -> None:
    """The connection takes it; the question it names is over, so nothing is answered."""
    link = _link()
    try:
        (asked, waiting) = await _asked(link, prompt="what next?", patience=0.01)
        assert await _written(waiting) is None, "the deadline arrived first"

        assert link.answer(Written(id=asked.id, text="late", by=By.HUMAN)) is True, (
            "handing it over is all this side can say; whether that id still has a question is the other's"
        )
        await asyncio.sleep(0.01)

        assert waiting.done(), "a stale answer starts no wait of its own"
    finally:
        link.close()


async def test_two_questions_are_answered_by_id_and_not_by_order() -> None:
    """Two asks at once, answered backwards: each wait gets the one that names it."""
    link = _link()
    try:
        (first, waiting_first) = await _asked(link, prompt="first", patience=0.5)
        (second, waiting_second) = await _asked(link, prompt="second", patience=0.5)

        _ = link.answer(Written(id=second.id, text="for the second", by=By.HUMAN))
        _ = link.answer(Written(id=first.id, text="for the first", by=By.HUMAN))

        assert await _written(waiting_second) == "for the second"
        assert await _written(waiting_first) == "for the first"
    finally:
        link.close()


async def test_an_answer_of_the_wrong_kind_leaves_the_question_waiting() -> None:
    """A yes is not an answer to "say something", so it is dropped and the deadline still decides."""
    link = _link()
    try:
        (asked, waiting) = await _asked(link, prompt="what next?", patience=0.02)

        assert link.answer(Agreed(id=asked.id, accepted=True, by=By.HUMAN)) is True, "it was taken"
        assert await _written(waiting) is None, "and it answered nothing: a wrong kind ends no wait"
    finally:
        link.close()


async def test_a_result_the_kernel_stopped_waiting_for_is_dropped() -> None:
    """A call whose deadline passed is answered by the deadline, and a late result cannot amend that."""
    link = _link()
    try:
        called = asyncio.create_task(link.invoke(Invocation(tool="lookup", arguments="{}")))
        invocation = await anext(link.invocations())

        assert await called == Returned(ok=False), "the wait ended because the connection's own clock did"
        assert link.completed(Returned(id=invocation.id, ok=True)) is True, (
            "the connection still takes a result; there is nothing left to give it to"
        )
    finally:
        link.close()


async def test_a_call_the_clock_ended_is_said_out_loud() -> None:
    """The client holds the form, so the client is the one that has to be told the call is over."""
    link = _link()
    try:
        read = asyncio.create_task(anext(link.call_settlements()))
        called = asyncio.create_task(link.invoke(Invocation(tool="lookup", arguments="{}")))
        invocation = await anext(link.invocations())

        assert await called == Returned(ok=False)
        assert await asyncio.wait_for(read, 1.0) == CallSettled(id=invocation.id), (
            "one frame, naming the call whose form is standing"
        )
    finally:
        link.close()


async def test_a_call_that_was_answered_says_nothing_about_being_over() -> None:
    """Nothing was given up on, so there is no form to take down and no frame to send."""
    link = _link()
    try:
        read = asyncio.create_task(anext(link.call_settlements()))
        called = asyncio.create_task(link.invoke(Invocation(tool="lookup", arguments="{}")))
        invocation = await anext(link.invocations())

        assert link.completed(Returned(id=invocation.id, ok=True, text="Biscuit")) is True
        assert await called == Returned(id=invocation.id, ok=True, text="Biscuit")
        await asyncio.sleep(0.01)
        assert not read.done(), "a call that came back was never given up on"
        read.cancel()
    finally:
        link.close()


async def test_a_call_is_still_waiting_long_after_the_backlog_clock_would_have_given_up() -> None:
    """The two clocks are two: a form somebody is filling in outlives a queue that is not moving.

    A call is a person, and the connection's ``timeout`` is about a client that is behind. Reading them
    as one number would end every call at the moment a queued question would have been given up on,
    while the person was still reading the form.
    """
    link = Link(InProcChannel(), timeout=0.02, call_timeout=5.0)
    link.start()
    try:
        called = asyncio.create_task(link.invoke(Invocation(tool="lookup", arguments="{}")))
        invocation = await anext(link.invocations())
        await asyncio.sleep(0.1)

        assert not called.done(), "the backlog clock does not end a call"
        assert link.completed(Returned(id=invocation.id, ok=True, text="Biscuit")) is True
        assert await called == Returned(id=invocation.id, ok=True, text="Biscuit"), "and the answer stands"
    finally:
        link.close()


async def test_a_call_that_is_never_answered_ends_at_its_own_deadline() -> None:
    """With no clock on a call at all, nobody waiting on it is nobody to give up on it."""
    link = _link(call_timeout=None)
    try:
        called = asyncio.create_task(link.invoke(Invocation(tool="lookup", arguments="{}")))
        _ = await anext(link.invocations())
        await asyncio.sleep(0.1)

        assert not called.done(), "no deadline is not a deadline that already passed"
        called.cancel()
    finally:
        link.close()


async def test_a_closed_connection_ends_the_call_it_was_carrying() -> None:
    """The channel is shut with the connection, so an answer cannot come and the wait must not run on.

    The call's own deadline is for a client that is alive and silent. Over a closed channel there is no
    such client, and a turn behind this call would pay the whole of it for an answer that cannot arrive.
    """
    link = Link(InProcChannel(), call_timeout=30.0)
    link.start()
    called = asyncio.create_task(link.invoke(Invocation(tool="lookup", arguments="{}")))
    invocation = await anext(link.invocations())

    link.close()

    assert await asyncio.wait_for(called, 1.0) == Returned(ok=False), "released now, not in thirty seconds"
    assert link.completed(Returned(id=invocation.id, ok=True, text="late")) is False, (
        "and there was never a way for that answer to arrive"
    )


async def test_a_connection_whose_far_end_vanished_ends_the_call_too() -> None:
    """The same fact with the other cause: the lanes ended, so nothing this client sends can be read."""
    channel = InProcChannel()
    link = Link(channel, call_timeout=30.0)
    link.start()
    try:
        called = asyncio.create_task(link.invoke(Invocation(tool="lookup", arguments="{}")))
        _ = await anext(link.invocations())

        channel.close()

        assert await asyncio.wait_for(called, 1.0) == Returned(ok=False)
    finally:
        link.close()


async def test_a_connection_that_ends_refuses_the_question_that_was_waiting() -> None:
    """The far end going away is not a deadline: nobody can answer it, so the wait ends there and then.

    Over a socket this is the ordinary way a wait ends — the client left — and it is the lane ending, not
    the link being closed, that says so, which is why the refusal belongs to whoever reads those lanes to
    the end.
    """
    channel = InProcChannel()
    link = Link(channel, timeout=30.0)
    link.start()
    try:
        asking = asyncio.create_task(link.ask(FreeText(prompt="what next?")))
        _ = await anext(link.questions())

        channel.close()

        refused = await asyncio.wait_for(asking, 1.0)
        assert isinstance(refused, Written)
        assert (refused.text, refused.by) == (None, By.NOBODY), "refused, and not by the clock"
    finally:
        link.close()


async def test_a_claim_is_answered_once_and_never_again() -> None:
    """The ring answers the one claim a connection makes about the past; a second claim is just an ack.

    A number this kernel did not say is the same nothing: it names a count somebody else made.
    """
    ledger = Ledger()
    link = _link(ledger)
    try:
        link.emit(TurnStarted())
        link.emit(TurnStarted())
        _ = [await anext(link.events()) for _ in range(2)]

        link.ack(Ack(marks=(Mark(seq=1),), resume=True))
        link.ack(Ack(marks=(Mark(seq=40),), resume=True))

        assert (await asyncio.wait_for(anext(link.events()), 1.0)).seq == 2, "the first claim was answered"
        with pytest.raises(TimeoutError):
            _ = await asyncio.wait_for(anext(link.events()), 0.05)
    finally:
        link.close()


async def _settled(link: Link, *, want: int) -> bool:
    """Whether the connection read the ack it was sent, waiting a bounded number of turns for it."""
    for _ in range(200):
        if link.acked == want:
            return True
        await asyncio.sleep(0.001)
    return False


async def test_an_ack_moves_the_watermark_the_lane_that_judges_silence_reads() -> None:
    """The watermark is the kernel's own count: it moves when the lane is read."""
    link = _link()
    try:
        link.ack(Ack(marks=(Mark(seq=7),)))

        assert await _settled(link, want=7), "an ack is handed over, and the reading side is what applies it"
    finally:
        link.close()


async def test_a_mark_names_the_tree_whose_count_it_carries() -> None:
    """A count is a tree's, so a claim about this one is answered and a claim about another is not.

    What a connection may number is the table of counts it holds: a tree
    opened after the greeting is one this connection can read, and a name no count answers is one whose
    replay would be somebody else's words.
    """
    for workspace, replayed in (("/w", True), ("/elsewhere", False)):
        counted = Ledger()
        link = _link(ledgers={"/w": counted})
        try:
            link.emit(TurnStarted())
            _ = await anext(link.events())

            link.ack(Ack(marks=(Mark(workspace=workspace, seq=0),), resume=True))

            if replayed:
                assert (await asyncio.wait_for(anext(link.events()), 1.0)).seq == 1, "this tree's own count"
            else:
                with pytest.raises(TimeoutError):
                    _ = await asyncio.wait_for(anext(link.events()), 0.05)
        finally:
            link.close()


async def test_a_command_is_handed_over_with_the_number_an_answer_will_carry() -> None:
    """Every command this client sends gets a number of its own, and the one it arrives with is kept.

    The number is the link's for the same reason a read's is: it is what pairs a command with the answer
    only its sender is told (:class:`~plyngent.wire.event.Answer`), so a caller cannot choose one. The
    return is not a receipt — ``0`` is the connection already being gone, and nothing else is a refusal.
    """
    link = _link()
    try:
        first = link.submit(Open(session="main"))
        second = link.submit(Open(session="main"))
        mine = link.submit(Open(session="main", id=41))

        assert (first, second) == (1, 2), "two commands, two numbers, in the order they were sent"
        assert mine == 41, "and a number that arrived on the value is the one it travels with"

        handed = await asyncio.wait_for(anext(link.commands()), 1.0)
        assert handed.id == 1, "what crossed the lane carries the number, which is what an answer names"

        link.close()
        assert link.submit(Open(session="main")) == 0, "a gone connection takes nothing, and says so with no number"
    finally:
        link.close()


async def test_an_answer_is_told_apart_from_what_a_whole_tree_hears() -> None:
    """The two halves of one connection: an answer arrives stamped with a command, a turn's news does not."""
    link = _link()
    try:
        number = link.submit(Cancel(session="main"))
        link.emit(Deleted(session="main", cause=number))
        link.emit(TurnStarted(session="main", turn=1))

        heard = [await asyncio.wait_for(anext(link.events()), 1.0) for _ in range(2)]

        assert [type(one).__name__ for one in heard] == ["Deleted", "TurnStarted"]
        assert heard[0].cause == number, "only the answer says which command it belongs to"
        assert "cause" not in TurnStarted.__struct_fields__, "and a broadcast event has no field to carry one"
    finally:
        link.close()


async def test_an_event_with_no_tree_gets_a_number_and_a_mark_for_no_tree_gets_the_count_back() -> None:
    """A connection that declared no tree keeps a count of its own, and an empty mark means the only one.

    Two shapes of the same rule: a kernel serving one tree answers "the tree I mean" with that tree, while
    a connection made on its own — a test's, a client's half — has no table at all and numbers what it
    says here. What must not happen is silence: a value with no number is one the client cannot ack.
    """
    link = _link()
    try:
        link.emit(TurnStarted())
        first = await anext(link.events())

        assert first.seq == 1, "an event about no tree is still numbered"

        link.ack(Ack(marks=(Mark(seq=0),), resume=True))

        again = await asyncio.wait_for(anext(link.events()), 1.0)

        assert again.seq == 1, "and the claim about no tree is answered from that same count"
    finally:
        link.close()


# -- the two clocks: a question's own, and the one a backlog waits under ---------------------------


async def test_a_question_nobody_was_told_about_is_given_up_on_by_the_connection() -> None:
    """A question the client never said it reached a person runs under the connection's clock, and it
    is ``nobody``: a question put to nobody is not a question whose silence says anything.
    """
    link = Link(InProcChannel(), timeout=0.02)
    link.start()
    try:
        asking = asyncio.create_task(link.ask(FreeText(prompt="what next?", default="", timeout=5.0)))
        _ = await anext(link.questions())

        refused = await asyncio.wait_for(asking, 1.0)

        assert isinstance(refused, Written)
        assert (refused.text, refused.by) == (None, By.NOBODY), (
            "the backlog's clock ended it long before the question's own five seconds could"
        )
    finally:
        link.close()


async def test_a_question_a_person_was_shown_holds_the_backlogs_clock_still() -> None:
    """A backlog only advances one question at a time: while somebody is being asked, its clock is
    stopped, and answering restarts it from the beginning.
    """
    link = Link(InProcChannel(), timeout=0.02)
    link.start()
    try:
        (first, waiting_first) = await _asked(link, prompt="first", patience=0.5)
        second_asking = asyncio.create_task(link.ask(FreeText(prompt="second", default="", timeout=0.5)))
        second = await anext(link.questions())

        await asyncio.sleep(0.1)  # five backlog clocks long, and nobody has been asked the second
        assert not waiting_first.done(), "the question a person was shown has its own clock"
        assert not second_asking.done(), "and the backlog does not run while somebody is being asked"

        _ = link.answer(Written(id=first.id, text="one", by=By.HUMAN))
        assert await _written(waiting_first) == "one"

        refused = await asyncio.wait_for(second_asking, 1.0)
        assert isinstance(refused, Written)
        assert (refused.text, refused.by, refused.id) == (None, By.NOBODY, second.id), (
            "the backlog starts over from the answer, and ends what nobody was shown"
        )
    finally:
        link.close()


async def test_saying_a_question_reached_a_person_twice_does_not_buy_more_time() -> None:
    """The word starts a clock; it is not a heartbeat, so a repeat leaves that clock alone."""
    link = Link(InProcChannel(), timeout=10.0)
    link.start()
    try:
        (asked, waiting) = await _asked(link, prompt="what next?", patience=0.05)

        await asyncio.sleep(0.04)
        assert link.ready(asked.id) is True, "a repeat is taken by the connection"
        await asyncio.sleep(0.03)

        assert waiting.done(), "the clock started once, at the first word"
        assert (await waiting).by is By.TIMEOUT
    finally:
        link.close()


async def test_a_question_that_ran_out_is_told_to_the_client_holding_its_row() -> None:
    """The kernel ends a wait on its own clock, and the row is the client's to take down.

    Without this the prompt for a settled question stands until somebody uses it, and the answer they
    give belongs to a wait that is over. Only a question that reached a person has a row to take down,
    which is why the notice waits for :meth:`ready`.
    """
    link = Link(InProcChannel(), timeout=10.0)
    link.start()
    try:
        (asked, waiting) = await _asked(link, prompt="what next?", patience=0.05)

        assert (await waiting).by is By.TIMEOUT
        told = await asyncio.wait_for(anext(link.settled()), 1.0)

        assert told == Settled(id=asked.id, by=By.TIMEOUT), "the id it names is the one whose row is up"
    finally:
        link.close()


async def test_a_question_nobody_was_shown_is_told_to_nobody() -> None:
    """A backlogged question has no row on any screen, so the clock that ends it says nothing outward.

    The distinction is ``asked_at``: a question still in the queue was never put to a person, and a client
    that was never shown it has nothing to take down.
    """
    link = Link(InProcChannel(), timeout=0.02)
    link.start()
    try:
        asking = asyncio.create_task(link.ask(FreeText(prompt="what next?", default="", timeout=5.0)))
        _ = await anext(link.questions())

        assert (await asyncio.wait_for(asking, 1.0)).by is By.NOBODY
        with pytest.raises(TimeoutError):
            _ = await asyncio.wait_for(anext(link.settled()), 0.05)
    finally:
        link.close()


async def test_a_word_about_a_question_this_connection_is_not_waiting_on_changes_nothing() -> None:
    """An id nobody is waiting on is dropped where it arrives, and the waiting question keeps its clock."""
    link = Link(InProcChannel(), timeout=0.02)
    link.start()
    try:
        asking = asyncio.create_task(link.ask(FreeText(prompt="what next?", default="", timeout=5.0)))
        asked = await anext(link.questions())

        assert link.ready(asked.id + 100) is True, "the connection took it, so nothing was refused"

        refused = await asyncio.wait_for(asking, 1.0)
        assert isinstance(refused, Written)
        assert refused.by is By.NOBODY, "a word about somebody else's question did not start this one's clock"
    finally:
        link.close()


async def test_a_connection_that_ends_refuses_the_backlog_and_stops_its_clock() -> None:
    """Closing is not a deadline: nobody can answer any more, and no clock is left running."""
    link = Link(InProcChannel(), timeout=30.0)
    link.start()
    try:
        asking = asyncio.create_task(link.ask(FreeText(prompt="what next?")))
        _ = await anext(link.questions())

        link.close()

        refused = await asyncio.wait_for(asking, 1.0)
        assert isinstance(refused, Written)
        assert (refused.text, refused.by) == (None, By.NOBODY)
        assert link._expiry is None, "a connection that ended has no task waiting out a deadline"
    finally:
        link.close()


# -- the clock a level has, and what a question has to have for one to be put on it ----------------


async def test_a_level_with_no_grade_leaves_the_question_waiting() -> None:
    """No grade and no number from the caller is no clock at all: a question put to a person waits."""
    link = _link()
    try:
        asking = asyncio.create_task(link.ask(FreeText(prompt="what next?")))
        asked = await anext(link.questions())

        assert asked.timeout is None, "the connection's own clock is the connection's, and it is not this"
        assert link.ready(asked.id) is True
        await asyncio.sleep(0.05)

        assert not asking.done(), "a question nobody has answered yet is not one to give up on"
        _ = link.answer(Written(id=asked.id, text="here", by=By.HUMAN))
        assert (await asyncio.wait_for(asking, 1.0)).text == "here"
    finally:
        link.close()


async def test_a_question_that_silence_cannot_answer_may_not_carry_a_clock() -> None:
    """The bug this catches is a deadline put on a question nobody could ever have answered in words."""
    link = _link()
    try:
        with pytest.raises(AssertionError, match="may not carry a clock"):
            _ = link._patience(FreeText(prompt="what next?", timeout=1.0))
    finally:
        link.close()


async def test_a_deadline_the_question_writes_down_is_the_one_exception() -> None:
    """``wait`` is the one question whose clock is its product, and the sentence it asks says so."""
    link = _link()
    try:
        assert link._patience(FreeText(prompt="Waiting up to 5s — are you there?", timeout=5.0)) == 5.0
    finally:
        link.close()


async def test_the_caller_says_what_its_silence_means_and_the_level_only_when_it_did_not() -> None:
    """``timeout_default`` is the caller's word first, and the level's table only where it said nothing.

    The round wall is the case that made this a field: a ``routine`` question whose silence is *not* a
    yes, because an unattended run must not keep going past the wall it was given. What the client is
    handed says that, and it is one word at the call site rather than an entry in a table.
    """
    link = _link()
    try:
        asking = asyncio.create_task(
            link.ask(
                Selection(
                    prompt="keep going?",
                    options=("again", "stop"),
                    default="again",
                    severity=Severity.ROUTINE,
                    timeout_default=False,
                )
            )
        )
        asked = await anext(link.questions())

        assert asked.timeout_default is False, "the caller said so, and the level's table does not overrule it"
        _ = link.answer(Written(id=asked.id, text="no", by=By.HUMAN))
        _ = await asyncio.wait_for(asking, 1.0)
    finally:
        link.close()


async def test_a_level_the_caller_said_nothing_about_still_says_what_silence_means() -> None:
    """The other half of the same rule: no word from the caller, and the table is filled in for it."""
    link = _link()
    try:
        asking = asyncio.create_task(link.ask(Confirmation(prompt="write it?", severity=Severity.ROUTINE)))
        asked = await anext(link.questions())

        assert asked.timeout_default is True, "a light question a person was asked is a yes when it runs out"
        _ = link.answer(Agreed(id=asked.id, accepted=True, by=By.HUMAN))
        _ = await asyncio.wait_for(asking, 1.0)
    finally:
        link.close()


async def test_a_person_sitting_in_front_of_a_question_stops_its_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """One word from the client buys a pause, and the pause is what the person reads in."""
    monkeypatch.setattr(link_module, "HOLD_SECONDS", 0.2)
    link = _link()
    try:
        asked, asking = await _asked(link, prompt="go on?", patience=0.05)
        assert link.presence(asked.id) is True

        held = await asyncio.wait_for(anext(link.held()), 1.0)
        assert (held.id, held.held, held.for_seconds) == (asked.id, True, 0.2), "the kernel says how long"

        await asyncio.sleep(0.1)  # twice the question's patience, and inside the pause
        assert not asking.done(), "a person is here, so the wait is not being counted down"

        _ = link.answer(Written(id=asked.id, text="yes", by=By.HUMAN))
        assert await _written(asking) == "yes"
    finally:
        link.close()


async def test_a_pause_nobody_renewed_ends_and_the_clock_goes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pause is five seconds and not a budget: when it runs out the clock counts again, and says so."""
    monkeypatch.setattr(link_module, "HOLD_SECONDS", 0.05)
    link = _link()
    try:
        asked, asking = await _asked(link, prompt="go on?", patience=0.05)
        _ = link.presence(asked.id)
        assert (await asyncio.wait_for(anext(link.held()), 1.0)).held is True

        resumed = await asyncio.wait_for(anext(link.held()), 1.0)
        assert (resumed.held, resumed.why) == (False, "nobody said anybody was here for five seconds")

        answer = await asyncio.wait_for(asking, 1.0)
        assert isinstance(answer, Written) and answer.by is By.TIMEOUT, (
            "the clock ended it, and the pause only delayed that"
        )
    finally:
        link.close()


async def test_a_second_word_while_the_clock_is_stopped_moves_the_end_of_the_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Renewing says nothing new to the client, and still buys the extra seconds it was sent for."""
    monkeypatch.setattr(link_module, "HOLD_SECONDS", 0.08)
    loop = asyncio.get_running_loop()
    link = _link()
    try:
        asked, asking = await _asked(link, prompt="go on?", patience=0.2)
        _ = link.presence(asked.id)
        reading = link.held()
        assert (await asyncio.wait_for(anext(reading), 1.0)).held is True

        await asyncio.sleep(0.05)
        _ = link.presence(asked.id)  # three hundredths of the first pause were left
        renewed_at = loop.time()

        resumed = await asyncio.wait_for(anext(reading), 1.0)
        assert resumed.held is False
        assert loop.time() - renewed_at >= 0.06, "the pause was moved out to its own length from the renewal"
        assert not asking.done(), "the question's own two hundred milliseconds are still most of what is left"
    finally:
        link.close()


async def test_the_person_leaving_starts_the_clock_again_and_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    """A client that knows the person walked away ends the pause itself, without waiting it out."""
    monkeypatch.setattr(link_module, "HOLD_SECONDS", 30.0)
    link = _link()
    try:
        asked, asking = await _asked(link, prompt="go on?", patience=0.05)
        _ = link.presence(asked.id)
        _ = await asyncio.wait_for(anext(link.held()), 1.0)

        _ = link.presence(asked.id, present=False)
        gone = await asyncio.wait_for(anext(link.held()), 1.0)
        assert (gone.held, gone.why) == (False, "the person left")

        answer = await asyncio.wait_for(asking, 1.0)
        assert isinstance(answer, Written) and answer.by is By.TIMEOUT
    finally:
        link.close()


async def test_a_question_with_no_clock_is_never_paused(monkeypatch: pytest.MonkeyPatch) -> None:
    """There is no deadline to slide, so presence has nothing to stop and nothing to say about it."""
    monkeypatch.setattr(link_module, "HOLD_SECONDS", 0.02)
    link = _link()
    try:
        asking = asyncio.create_task(link.ask(FreeText(prompt="go on?", timeout=None)))
        asked = await anext(link.questions())
        assert link.ready(asked.id) is True
        _ = link.presence(asked.id)

        with pytest.raises(TimeoutError):
            _ = await asyncio.wait_for(anext(link.held()), 0.05)

        assert not asking.done(), "no clock is not a clock that ran out"
        _ = link.answer(Written(id=asked.id, text="yes", by=By.HUMAN))
        assert await _written(asking) == "yes"
    finally:
        link.close()
