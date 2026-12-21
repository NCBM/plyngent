"""How many subagents one conversation may hold, and when opening one becomes a heavier question."""

from __future__ import annotations

import asyncio

import pytest

from plyngent.kernel.subagents import (
    DEFAULT_QUOTA,
    Child,
    Escalation,
    NoRoom,
    Nursery,
    OpenRequest,
    Quota,
    Room,
    State,
    Tally,
)


def test_the_table_a_child_is_given_holds_reads_and_its_own_scratch_writes() -> None:
    """A child reaches its own scratch, and every tool that reaches past that leaves the table by itself."""
    from plyngent.kernel.catalog import BUILTIN, ToolCatalog, ToolTable
    from plyngent.kernel.serving import _reading_table

    parent = ToolTable(catalog=ToolCatalog(BUILTIN), available=(), gone=())
    child = _reading_table(parent)
    kept = set(child.catalog.names())

    assert "listdir" in kept, "reading is what a child is for"
    assert {"write_file", "edit_replace", "new_temporary_workspace", "run_toolscript"} <= kept, (
        "its scratch is its own to fill, and a program over this table reaches no more"
    )
    assert not kept & {"execute", "open_pty", "client_fetch", "request_directory_access"}, (
        "a tool that runs or reaches out is not handed to a child"
    )
    assert not kept & {"subagent_open", "subagent_close", "subagent_read"}, "a child does not spend its owner's places"
    assert {"subagent_send", "subagent_notice", "subagent_status"} <= kept, "a child asks, watches and reads"
    assert kept <= set(parent.catalog.names()), "a child reaches nothing its parent could not"


def test_a_child_made_past_the_open_quota_could_not_be_asked_about_and_is_refused() -> None:
    """The refusal names the setting that raises the line, and nothing was taken to make it."""
    nursery = Nursery(Quota(quota=4, open_quota=0))
    placement = nursery.begin("one", intention="look at the tree", branch="")

    assert placement.cost is Room.ESCALATED, "the first child already costs the heavier question"
    placement.drop()

    refusal = Escalation(nursery.tally("one").opened, nursery.quota.openings)
    assert "open_quota" in str(refusal), "the sentence names the setting that raises the line"
    assert nursery.listing("one") == (), "and no record was left behind"
    assert nursery.tally("one").open == 0


def _opened(tally: Tally, count: int) -> list[Room]:
    """Open *count* children and keep them, answering what each one cost."""
    costs: list[Room] = []
    for _ in range(count):
        slot = tally.place()
        costs.append(slot.cost)
        slot.keep()
    return costs


def test_four_children_stand_open_unless_the_file_says_otherwise() -> None:
    assert DEFAULT_QUOTA == 4
    assert Quota().quota == 4
    assert Tally(Quota()).open == 0


def test_one_past_the_ceiling_is_refused_and_nothing_is_taken() -> None:
    tally = Tally(Quota(quota=2))

    _opened(tally, 2)

    with pytest.raises(NoRoom) as caught:
        tally.place()
    assert caught.value.limit == 2, "the refusal carries the number, so a model can say both"
    assert tally.open == 2, "and the count did not move"


def test_the_open_quota_is_twice_the_ceiling_when_the_file_states_one_number() -> None:
    quota = Quota(quota=4)

    assert quota.openings == 8
    assert Quota(quota=0).openings == 0
    assert Quota(quota=2, open_quota=5).openings == 5


@pytest.mark.parametrize("grant", [True, False])
async def test_parallel_openings_share_one_batch_decision(grant: bool) -> None:
    tally = Tally(Quota(quota=5, open_quota=2))
    _opened(tally, 2)
    asked: list[tuple[int, int]] = []

    async def approve(limit: int, batch: int) -> bool:
        asked.append((limit, batch))
        await asyncio.sleep(0)
        return grant

    async def attempt() -> None:
        slot = tally.place()
        try:
            await tally.authorize(OpenRequest("review", "review", approve=approve))
        except Escalation:
            slot.drop()
        else:
            slot.keep()

    await asyncio.gather(attempt(), attempt())
    assert asked == [(2, 2)]
    assert tally.opened == (4 if grant else 2)
    await attempt()
    assert asked[-1] == (tally.opened - int(grant), 2)
    assert len(asked) == 2


def test_every_child_past_the_open_quota_costs_a_heavier_question() -> None:
    tally = Tally(Quota(quota=8, open_quota=3))

    costs = _opened(tally, 4)

    assert costs == [Room.ORDINARY, Room.ORDINARY, Room.ORDINARY, Room.ESCALATED]
    assert tally.opened == 4


def test_closing_a_child_gives_its_place_back_and_leaves_the_count_that_escalates() -> None:
    tally = Tally(Quota(quota=2))

    _opened(tally, 2)
    tally.release()

    assert tally.open == 1
    assert tally.opened == 2, "the child that ended was still made, and that is what open_quota counts"
    slot = tally.place()
    assert slot.cost is Room.ORDINARY
    slot.keep()
    assert tally.open == 2


def test_a_child_that_never_came_to_exist_gives_its_place_back_and_is_not_counted() -> None:
    tally = Tally(Quota(quota=1))

    slot = tally.place()
    assert tally.open == 1, "the place is taken while the child is prepared, so two opens cannot both fit"
    slot.drop()

    assert tally.open == 0
    assert tally.opened == 0
    assert tally.full is False


def test_a_child_still_being_made_counts_toward_the_line_that_escalates() -> None:
    """Two opens prepared at once read the same threshold, so the second one has to see the first."""
    tally = Tally(Quota(quota=4, open_quota=2))

    first = tally.place()
    second = tally.place()
    third = tally.place()

    assert [first.cost, second.cost, third.cost] == [Room.ORDINARY, Room.ORDINARY, Room.ESCALATED]
    assert tally.preparing == 3
    second.drop()
    assert tally.preparing == 2, "a place that went back is not an opening anybody has to be told about"
    assert tally.opened == 0


def test_a_placement_that_is_dropped_leaves_no_record_behind() -> None:
    nursery = Nursery(Quota(quota=2))

    placement = nursery.begin("one", intention="read the tree", branch="")
    assert [one.number for one in nursery.listing("one")] == [1], "it is listed while it is being made"
    placement.drop()

    assert nursery.listing("one") == ()
    assert nursery.tally("one").open == 0


def test_a_place_is_settled_once() -> None:
    tally = Tally(Quota())

    slot = tally.place()
    slot.keep()
    with pytest.raises(RuntimeError):
        slot.drop()
    assert tally.open == 1


def test_a_conversation_that_may_hold_no_child_refuses_the_first() -> None:
    tally = Tally(Quota(quota=0))

    assert tally.full is True
    with pytest.raises(NoRoom):
        tally.place()


def test_two_refusals_the_file_can_state() -> None:
    with pytest.raises(ValueError, match="holds none"):
        Quota(quota=-1)
    with pytest.raises(ValueError, match="cannot be negative"):
        Quota(quota=4, open_quota=-1)


def test_nothing_open_cannot_be_released() -> None:
    with pytest.raises(RuntimeError):
        Tally(Quota()).release()


def _state(nursery: Nursery, parent: str, number: int) -> State:
    """Where one child stands, read without repeating the missing check in every test."""
    found = nursery.find(parent, number)
    assert found is not None
    return found.state


def _made(nursery: Nursery, parent: str, count: int, branch: str = "task") -> list[Child]:
    """Make *count* children of *parent*, each place kept, and answer the records."""
    return [nursery.begin(parent, intention=f"task {at}", branch=branch).kept() for at in range(count)]


async def test_a_conversation_calls_its_children_by_numbers_it_never_gives_back() -> None:
    nursery = Nursery(Quota(quota=4))

    first, second = _made(nursery, "one", 2)
    await nursery.close("one", first.number)
    third = _made(nursery, "one", 1)[0]

    assert (first.number, second.number, third.number) == (1, 2, 3)
    closed = nursery.find("one", 1)
    assert closed is not None and closed.state is State.CLOSED, "a closed child is still readable by number"
    assert [one.number for one in nursery.listing("one")] == [2, 3], "and it is out of the open list"
    assert nursery.listing("one")[0].number == 2


def test_two_conversations_count_and_number_their_own_children() -> None:
    nursery = Nursery(Quota(quota=1))

    _made(nursery, "one", 1)

    assert nursery.tally("two").full is False, "the ceiling is a fact about one conversation"
    assert _made(nursery, "two", 1)[0].number == 1, "and the numbers are per conversation too"


async def test_a_child_that_ended_keeps_its_place_until_it_is_closed() -> None:
    nursery = Nursery(Quota(quota=1))
    (child,) = _made(nursery, "one", 1)

    nursery.settle("one", child.number, State.COMPLETED)

    assert nursery.tally("one").open == 1, "an ended child is work nobody has read yet"
    assert nursery.tally("one").full is True
    await nursery.close("one", child.number)
    assert nursery.tally("one").open == 0


async def test_closing_a_child_twice_hands_back_one_place() -> None:
    nursery = Nursery(Quota(quota=4))
    (first, second) = _made(nursery, "one", 2)

    await nursery.close("one", first.number)
    again = await nursery.close("one", first.number)

    assert again.state is State.CLOSED
    assert nursery.tally("one").open == 1, "the second close released nothing"
    assert nursery.find("one", second.number) is not None


def test_a_child_that_ended_does_not_go_back_to_work() -> None:
    nursery = Nursery(Quota())
    (child,) = _made(nursery, "one", 1)
    nursery.settle("one", child.number, State.COMPLETED)

    with pytest.raises(RuntimeError, match="cannot go back"):
        nursery.settle("one", child.number, State.RUNNING)


def test_only_close_moves_a_child_to_closed() -> None:
    nursery = Nursery(Quota())
    (child,) = _made(nursery, "one", 1)

    with pytest.raises(RuntimeError, match="gives its place back"):
        nursery.settle("one", child.number, State.CLOSED)
    assert nursery.tally("one").open == 1, "and nothing was released behind its back"


async def test_a_child_still_holds_its_place_while_its_round_is_stopped() -> None:
    """A place is held until the round has stopped, and what is held is what the listing shows."""
    nursery = Nursery(Quota(quota=1))
    (child,) = _made(nursery, "one", 1)
    running = asyncio.create_task(asyncio.sleep(10))
    gate = asyncio.Event()

    async def stop() -> None:
        await gate.wait()

    nursery.attach("one", child.number, running, stop)
    closing = asyncio.create_task(nursery.close("one", child.number))
    await asyncio.sleep(0.01)

    assert _state(nursery, "one", child.number) is State.CLOSING
    assert nursery.tally("one").open == 1, "closing is not yet closed"
    assert [one.number for one in nursery.listing("one")] == [1], "and what holds a place is what is listed"

    gate.set()
    _ = await closing

    assert _state(nursery, "one", child.number) is State.CLOSED
    assert nursery.tally("one").open == 0
    assert nursery.listing("one") == ()
    assert running.cancelled()


async def test_two_closes_at_once_share_the_one_stop_and_its_answer() -> None:
    """A parent that asks twice gets one stop and one place back, and neither answer comes early."""
    nursery = Nursery(Quota(quota=1))
    (child,) = _made(nursery, "one", 1)
    gate = asyncio.Event()
    stops = 0

    async def stop() -> None:
        nonlocal stops
        stops += 1
        await gate.wait()

    nursery.attach("one", child.number, asyncio.create_task(asyncio.sleep(10)), stop)
    first = asyncio.create_task(nursery.close("one", child.number))
    second = asyncio.create_task(nursery.close("one", child.number))
    await asyncio.sleep(0.01)

    assert not first.done() and not second.done(), "neither answers before the round has stopped"

    gate.set()
    one, two = await asyncio.gather(first, second)

    assert one.state is two.state is State.CLOSED
    assert stops == 1, "the round is stopped once, whoever asked"
    assert nursery.tally("one").open == 0
    assert nursery.tally("one").opened == 1, "and one place came back, not two"


async def test_a_close_that_stops_waiting_leaves_the_reclaiming_to_finish() -> None:
    """What the close promised still happens after the caller is gone: the place is back, the child closed."""
    nursery = Nursery(Quota(quota=1))
    (child,) = _made(nursery, "one", 1)
    gate = asyncio.Event()

    async def stop() -> None:
        await gate.wait()

    nursery.attach("one", child.number, asyncio.create_task(asyncio.sleep(10)), stop)
    waiter = asyncio.create_task(nursery.close("one", child.number))
    await asyncio.sleep(0.01)
    _ = waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    gate.set()
    for _ in range(200):
        if _state(nursery, "one", child.number) is State.CLOSED:
            break
        await asyncio.sleep(0.01)

    assert _state(nursery, "one", child.number) is State.CLOSED
    assert nursery.tally("one").open == 0, "and the place is still given back"


async def test_a_closed_child_has_no_state_left_to_move() -> None:
    nursery = Nursery(Quota())
    (child,) = _made(nursery, "one", 1)
    await nursery.close("one", child.number)

    with pytest.raises(RuntimeError, match="closed"):
        nursery.settle("one", child.number, State.RUNNING)


async def test_a_number_no_child_of_this_conversation_has_is_a_lookup_error() -> None:
    nursery = Nursery(Quota())

    with pytest.raises(LookupError, match="no subagent 7"):
        await nursery.close("one", 7)


async def test_a_wait_on_a_child_that_closed_answers_at_once() -> None:
    """A closed child will not move again, so waiting on it is waiting for nothing."""
    nursery = Nursery(Quota())
    (child,) = _made(nursery, "one", 1)
    await nursery.close("one", child.number)

    started = asyncio.get_running_loop().time()
    (answered,) = await nursery.until_moved("one", (child.number,), wait=5)
    waited = asyncio.get_running_loop().time() - started

    assert answered.state is State.CLOSED
    assert waited < 0.5


async def test_a_wait_on_the_last_child_ends_when_it_closes() -> None:
    """The set a parent waits on can empty while it waits, and that is the answer it was waiting for."""
    nursery = Nursery(Quota())
    (child,) = _made(nursery, "one", 1)

    async def closing() -> None:
        await asyncio.sleep(0.01)
        _ = await nursery.close("one", child.number)

    go = asyncio.create_task(closing())
    started = asyncio.get_running_loop().time()
    answered = await nursery.until_moved("one", (), wait=5)
    waited = asyncio.get_running_loop().time() - started

    await go
    assert answered == ()
    assert waited < 1.0, "the wait ends when there is nothing left in it"


async def test_a_wait_that_arrives_after_a_close_still_hears_about_it() -> None:
    """Two parents watching the same child are both woken, whenever they started watching."""
    nursery = Nursery(Quota())
    (child,) = _made(nursery, "one", 1)

    async def closing() -> None:
        await asyncio.sleep(0.01)
        _ = await nursery.close("one", child.number)

    go = asyncio.create_task(closing())
    first = asyncio.create_task(nursery.until_moved("one", (child.number,), wait=5))
    second = asyncio.create_task(nursery.until_moved("one", (child.number,), wait=5))

    _ = await go
    one, two = await asyncio.gather(first, second)

    assert one[0].state is two[0].state is State.CLOSED


async def test_a_wait_with_nobody_to_wait_for_answers_at_once() -> None:
    """No child will move, so a wait would only be a pause."""
    nursery = Nursery(Quota())

    started = asyncio.get_running_loop().time()
    answered = await nursery.until_moved("one", (), wait=5)
    waited = asyncio.get_running_loop().time() - started

    assert answered == ()
    assert waited < 0.5, "the wait is for a child, and there is none"


async def test_status_names_the_children_asked_for_in_the_order_they_were_made() -> None:
    nursery = Nursery(Quota())
    _ = _made(nursery, "one", 3)

    picked = await nursery.until_moved("one", (3, 1), wait=0)

    assert [one.number for one in picked] == [1, 3], "a parent reads them in the order the listing gave"


async def test_status_answers_at_once_when_nothing_is_waited_for() -> None:
    """A parent asking "where does it stand" gets an answer without a wall passing."""
    nursery = Nursery(Quota())
    (child,) = _made(nursery, "one", 1)

    (answered,) = await nursery.until_moved("one", (child.number,), wait=0)

    assert answered.state is State.STARTING


async def test_status_wakes_the_moment_one_child_moves() -> None:
    """The check and the wake-up are one object, so a child that ends between two looks cannot be missed."""
    nursery = Nursery(Quota())
    (first, second) = _made(nursery, "one", 2)

    async def settle() -> None:
        await asyncio.sleep(0.01)
        nursery.ended("one", second.number, State.COMPLETED)

    mover = asyncio.create_task(settle())
    answered = await nursery.until_moved("one", (first.number, second.number), wait=2)

    await mover
    assert [one.state for one in answered] == [State.STARTING, State.COMPLETED]
    assert answered[1].why == "", "a child that finished has nothing to explain"


async def test_status_gives_up_when_the_wait_runs_out_and_says_where_things_stand() -> None:
    nursery = Nursery(Quota())
    (child,) = _made(nursery, "one", 1)

    started = asyncio.get_running_loop().time()
    (answered,) = await nursery.until_moved("one", (child.number,), wait=0.05)
    waited = asyncio.get_running_loop().time() - started

    assert answered.state is State.STARTING
    assert 0.04 < waited < 1.0, "the wait is a bound, and nothing else keeps the call waiting"


async def test_a_child_that_ended_says_why() -> None:
    """What a parent reads in a listing is what it acts on, so the reason travels with the state."""
    nursery = Nursery(Quota())
    (child,) = _made(nursery, "one", 1)

    nursery.ended("one", child.number, State.FAILED, "timeout")

    found = nursery.find("one", child.number)
    assert found is not None and found.why == "timeout"


def test_a_listing_is_the_children_still_open_in_the_order_they_were_made() -> None:
    nursery = Nursery(Quota(quota=4))
    made = _made(nursery, "one", 3)
    nursery.settle("one", made[1].number, State.ASKING)

    listed = nursery.listing("one")

    assert [one.number for one in listed] == [1, 2, 3]
    assert listed[1].state is State.ASKING
