"""The ladder a turn waits out between attempts, and the one read of how deep it may go.

The numbers are the whole of this module, so the table is what is asserted: four attempts at each
spacing, the next spacing starting one step past the last, and an hour between every attempt once the
ladder has reached the top. Nothing here sleeps — a ladder that could only be checked by waiting would
be a ladder nobody checks.
"""

from __future__ import annotations

import pytest

from plyngent.kernel.retry import CAP, DEFAULT_RETRY_DEPTH, again, delay, waiting


def test_the_ladder_is_four_steps_at_a_time_and_then_wider() -> None:
    """Each spacing holds for four attempts, and the next one begins one step past the last."""
    assert [delay(attempt) for attempt in range(1, 9)] == [5, 10, 15, 20, 30, 40, 50, 60]
    assert [delay(attempt) for attempt in range(9, 13)] == [90, 120, 150, 180]
    assert delay(13) == 240, "the fourth rung begins where the third one ended"
    assert delay(20) == 1620, "the last of the five-minute attempts"
    assert delay(24) == 4020, "the last of the ten-minute attempts"
    assert delay(28) == 11220, "the last of the half-hour attempts"


def test_the_ladder_stops_growing_at_an_hour_and_goes_on_for_ever() -> None:
    """An hour between attempts, and no table of rungs past it: the last one repeats."""
    assert delay(29) == 14820, "the first hour-long wait"
    assert delay(200) == 14820 + 171 * CAP
    assert delay(10_000) == delay(9_999) + CAP, "the gap is the cap, however far down the ladder"


def test_the_first_wait_is_the_first_wait() -> None:
    """Zero and one are one answer: there is no attempt before the first retry to wait for."""
    assert delay(1) == 5.0
    assert delay(0) == delay(-1) == 5.0


def test_a_depth_says_how_many_attempts_are_allowed_and_a_negative_one_never_runs_out() -> None:
    """``[turn] retry_depth`` is the count, zero is none, and below zero is "until somebody stops it"."""
    assert not again(0, 0), "a program that said zero retries is not retried"
    assert again(4, 0) and again(4, 3), "four retries are four"
    assert not again(4, 4), "the fifth is past the depth"

    assert all(again(-1, attempt) for attempt in (0, 4, 10_000)), "and a negative depth never ends"
    assert again(-7, 10_000) == again(-1, 10_000), "every negative number is the same answer"


def test_the_default_is_four_attempts_inside_a_minute() -> None:
    """What a program that wrote nothing down gets: 5, 10, 15 and 20 seconds."""
    assert DEFAULT_RETRY_DEPTH == 4
    assert [delay(attempt) for attempt in range(1, DEFAULT_RETRY_DEPTH + 1)] == [5, 10, 15, 20]


@pytest.mark.parametrize("attempt", [1, 4, 5, 8, 12, 29, 200])
def test_the_ladder_never_goes_backwards(attempt: int) -> None:
    """A wait that got shorter would be a retry storm wearing a ladder's name."""
    assert delay(attempt + 1) > delay(attempt)


def test_the_wait_is_the_ladder_unless_the_endpoint_asked_for_more() -> None:
    """A ``Retry-After`` that is longer than the rung wins, and the cap still holds both of them.

    The endpoint knows how long its meter wants; this side knows how long it is willing to wait. The wait
    taken is the larger of the two numbers the first question gives, and no more than the second.
    """
    assert waiting(1) == delay(1) == 5.0
    assert waiting(1, asked=None) == 5.0, "an endpoint that named no wait leaves the ladder alone"
    assert waiting(1, asked=60.0) == 60.0, "the endpoint asked for longer than the first rung"
    assert waiting(1, asked=1.0) == 5.0, "and a shorter one is a number this side already beats"
    assert waiting(200, asked=86_400.0) == CAP, "a claim from the other side does not outlast the cap"
