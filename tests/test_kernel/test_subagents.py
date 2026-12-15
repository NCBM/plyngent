"""How many subagents one conversation may hold, and when opening one becomes a heavier question."""

from __future__ import annotations

import pytest

from plyngent.kernel.subagents import DEFAULT_QUOTA, NoRoom, Quota, Room, Tally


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
