"""What a question answers when there is nobody to answer it, and why that is not one answer.

Two ways of nobody: a deadline arriving is an answer of a kind — the question settles as it said it
would — and nobody being there at all is never a yes. Both are written down once, in
:func:`plyngent.wire.ask.unanswered`, and the two ends of it are what this file checks.
"""

from __future__ import annotations

import msgspec
import pytest
from msgspec.structs import replace

from plyngent.kernel.events import NoSink
from plyngent.wire.ask import (
    SEVERITIES,
    SILENCE,
    Agreed,
    AnyAnswer,
    By,
    Confirmation,
    FreeText,
    Picked,
    Secret,
    Selection,
    Severity,
    Written,
    unanswered,
)


# Both tests are about a question, so the levels they span are the ones that can become one: ``NONE``
# never is one, and a fallback for a question that is never asked would be a value nothing reads.
@pytest.mark.parametrize("severity", SEVERITIES, ids=str)
async def test_nobody_is_never_a_yes_whatever_the_level(severity: Severity) -> None:
    """A question put to nobody was not allowed, and the light level does not change that."""
    agreed = await NoSink().confirm(prompt="run the tests?", severity=severity)

    assert agreed.accepted is False
    assert agreed.by is By.NOBODY, "the record says nobody was asked, not that somebody said no"


async def test_nobody_also_wrote_nothing_and_picked_nothing() -> None:
    sink = NoSink()

    assert await sink.text(prompt="what next?") == Written(by=By.NOBODY)
    assert await sink.secret(prompt="the password?") == Written(by=By.NOBODY), "and no default is suggested"
    assert await sink.choose(prompt="which?", options=("a", "b")) == Picked(by=By.NOBODY)


@pytest.mark.parametrize("severity", SEVERITIES, ids=str)
def test_a_deadline_falls_back_to_what_the_level_said(severity: Severity) -> None:
    """The connection fills ``timeout_default`` from the level where the caller said nothing, and this is
    the one place it is read."""
    question = Confirmation(id=7, severity=severity, timeout_default=SILENCE[severity])

    agreed = unanswered(question)

    assert isinstance(agreed, Agreed), "a yes-or-no question is answered with a yes or a no"
    assert agreed.id == 7, "the answer names the question it belongs to"
    assert agreed.accepted is SILENCE[severity], "the light question is a yes; the two heavier ones are not"
    assert agreed.by is By.TIMEOUT


def test_the_other_kinds_of_question_answer_nothing_unless_they_said_otherwise() -> None:
    """A line and a choice have a silence to read only where the question named what it would take."""
    assert unanswered(FreeText(id=3)) == Written(id=3, by=By.TIMEOUT)
    assert unanswered(Secret(id=4)) == Written(id=4, by=By.TIMEOUT)
    assert unanswered(Selection(id=5)) == Picked(id=5, by=By.TIMEOUT)


def test_a_line_with_a_default_takes_it_when_its_clock_runs_out() -> None:
    """The question said silence is an answer and named it, so the deadline arrives as that line."""
    assert unanswered(FreeText(id=3, default="carry on", timeout_default=True)) == Written(
        id=3, text="carry on", by=By.TIMEOUT
    )
    assert unanswered(FreeText(id=3, default="carry on", timeout_default=False)) == Written(id=3, by=By.TIMEOUT), (
        "a question that said its silence is not an answer takes nothing, whatever default it offered"
    )


def test_a_choice_with_a_default_takes_that_option_when_its_clock_runs_out() -> None:
    """One option for a question answered once, and a one-element list for one answered several times."""
    question = Selection(id=5, options=("a", "b"), default="a", timeout_default=True)

    assert unanswered(question) == Picked(id=5, value="a", by=By.TIMEOUT)
    assert unanswered(replace(question, multiple=True)) == Picked(id=5, values=("a",), by=By.TIMEOUT)
    assert unanswered(replace(question, default="c")) == Picked(id=5, by=By.TIMEOUT), "an option nobody offered is not"


def test_only_a_question_that_has_an_answer_for_its_clock_may_carry_one() -> None:
    """The test a caller that wants a deadline has to pass, asked where the question is built."""
    assert Confirmation().settles_when_silent(), "two words are the whole of what a person can say"
    assert not Selection(options=("a", "b")).settles_when_silent(), "no default is nothing to settle with"
    assert Selection(options=("a",), default="a").settles_when_silent()
    assert not Selection(options=("a",), default="b").settles_when_silent(), "a default that is no option is no answer"
    assert not FreeText().settles_when_silent()
    assert FreeText(default="").settles_when_silent(), "an empty line is a line somebody named"
    assert not Secret().settles_when_silent(), "nothing may suggest a value, so nothing may settle one"


def test_an_answer_travels_with_who_gave_it() -> None:
    """The record says a person, a policy by name, a deadline, or nobody — and never says nothing."""
    politer = Agreed(id=3, accepted=True, by=By.POLICY, policy="afk")

    assert msgspec.json.decode(msgspec.json.encode(politer), type=AnyAnswer) == politer
    with pytest.raises(msgspec.ValidationError):
        _ = msgspec.json.decode('{"answer": "agreed", "id": 3, "accepted": true}', type=AnyAnswer)
