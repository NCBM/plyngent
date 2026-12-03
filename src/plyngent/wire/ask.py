"""The one channel by which the kernel asks somebody outside it for something, and the shape of the answer.

Two things travel here and they are one idea asked of two different people: a **question** for whoever
is talking to the kernel (:class:`Ask` and :class:`Answer`), and an **invocation** of a tool that a
client offered (:class:`Invocation` and :class:`Returned`). They share the lane because they share the
property the lane exists for — neither may be dropped, and both are paired with one reply — and they
are kept apart because a question's answer is a person's words while a call's answer is whatever
happened: every reader of an answer asks "did a person say yes" of it, and a fifth kind of question
would make that question unanswerable.

This is its own lane, and the reason is measurable: events may be coalesced or dropped when a client
falls behind, and a question may not. An ``Ask`` that disappeared would leave the kernel waiting on an
answer nobody can give, and the
deadline would turn that into a silent refusal. So the two travel separately, and the transport
gives this lane a lossless path.

**A question is a kind.** One struct carrying ``secret`` / ``choices``
/ ``default`` spells four different questions, and nothing in the data says which word counts as
"yes" — so the one place a safety decision is made reads a bool off the answer, on a convention
written nowhere. Four questions and three answers instead:

===============================  ==========================  =================================
question                         answer                      when nobody answers
===============================  ==========================  =================================
``Confirmation(prompt)``         ``Agreed(accepted)``        the level's fallback (``timeout``)
``Selection(prompt, options)``   ``Picked(value|values)``    ``Picked(value=None)``
``FreeText(prompt)``             ``Written(text)``           ``Written(text=None)``
``Secret(prompt)``               ``Written(text)``           ``Written(text=None)``
===============================  ==========================  =================================

Three more rules the shape is built around:

* **The kind says what an answer is.** A yes/no question's answer is a bool because the question is
  one; a free line's empty string is an answer and ``None`` is the absence of one. Nothing has to be
  inferred from the order of a tuple.
* **A question names its place.** ``session`` / ``turn`` / ``scope`` are what lets a frontend that
  holds several sessions show the question under the right one, and what lets a disconnect refuse
  exactly the questions that client was asked, and nobody else's.
* **Nobody to ask is not the same as an unanswered question.** A deadline arriving is one thing and a
  headless run (or a client that went away) is another: the first falls back to the level's answer,
  the second is never a yes. Every answer says which of them it was (:class:`By`), and
  :func:`unanswered` is the one place either is written.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated

from msgspec import Meta, Struct

if TYPE_CHECKING:
    from collections.abc import Mapping

DEFAULT_ASK_TIMEOUT_SECONDS = 30.0
"""How long a question waits before it counts as refused — the same budget the denylist confirm has."""


class Severity(StrEnum):
    """How heavy the question is, in the levels a person answers differently.

    ``NONE`` is a call that is not put to anybody: the work still happens, and nobody is asked first.
    It is not one of the levels a policy may raise or lower. ``ROUTINE`` is what a call asks when it
    is only being careful — an ordinary write inside the workspace. ``CONFIRM`` is the ordinary "is
    this the one you meant". ``DANGER`` is the level at which nobody's silence is an answer: a
    program, a live terminal, something that leaves the workspace or cannot be undone, and the
    network reaching where it should not.

    It lives on this side of the wire because a question carries it: the
    level is what a client shows, what a policy outsources to an absence, and what a timeout falls
    back to. A call at ``NONE`` never becomes that question.
    """

    NONE = "none"
    ROUTINE = "routine"
    CONFIRM = "confirm"
    DANGER = "danger"


SEVERITIES: tuple[Severity, ...] = (Severity.ROUTINE, Severity.CONFIRM, Severity.DANGER)
"""The three levels from the lightest to the heaviest, which is the one thing this file fixes about
them: a policy may raise a level and never lower it, and "raise" means this direction.
"""

SILENCE: Mapping[Severity, bool] = {
    Severity.ROUTINE: True,
    Severity.CONFIRM: False,
    Severity.DANGER: False,
}
"""What each level's yes-or-no question answers when the deadline arrives and nobody spoke: the light
question falls back to yes, and the two heavier ones never do. It is a table because the client
shows it ("nobody answers ⇒ …") before the deadline and the kernel acts on it after: both read
this, so the two cannot say different things.
"""


class By(StrEnum):
    """Who answered — which is the difference between "no" and "nobody was there to ask".

    A person saying no and a deadline arriving have different consequences (a refusal is final, a
    timeout is worth another try under a different call), and a policy answering on somebody's behalf
    is a third thing again: it is allowed by configuration, and the record has to say so. ``NOBODY``
    is the fourth and the only one that never agrees to anything: a headless run and a client that
    left are not a person who did not pick up.
    """

    HUMAN = "human"
    POLICY = "policy"
    TIMEOUT = "timeout"
    NOBODY = "nobody"


@dataclass(frozen=True, slots=True)
class Grades:
    """How long a question of each level waits, as one installable value.

    Same move as ``Limits``: three numbers that only ever travel together, decided where the program
    is started and nowhere further in. ``None`` means "the connection's own clock", so ``danger`` says
    the kernel sets no ceiling of its own for the heaviest question — a person being asked whether to
    run a program is worth waiting for.

    The defaults are the numbers this tree ships with: five seconds is enough to answer "write this
    file?" and too short to answer anything heavier, so the levels sit an order of magnitude apart.
    """

    routine: float | None = 5.0
    confirm: float | None = 30.0
    danger: float | None = None

    def patience(self, severity: Severity) -> float | None:
        """The seconds this level gets, or ``None`` when the connection's own deadline is the answer."""
        match severity:
            case Severity.ROUTINE:
                return self.routine
            case Severity.CONFIRM:
                return self.confirm
            case _:
                return self.danger


class AskSite(Struct, frozen=True, kw_only=True):
    """Where a question belongs: the three fields a caller has to look up.

    A tool knows its turn, so it names its own place and passes it; the transport only fills in what
    the human has to read. As a value, a policy, a tool and a test double can talk about "where this
    question is" without carrying a `Session` around.
    """

    session: str = ""
    turn: int = 0
    scope: str = ""
    """The cancel address the question is asked under, as :class:`~plyngent.wire.scope.CancelScope`
    renders it. Empty when the question is not under a turn (a handshake, a session-level approval).
    """


class Ask(Struct, frozen=True, kw_only=True, tag_field="ask"):
    """Where a question belongs, who is waiting for it, and the one line to show the human.

    Never instantiated as itself: the four kinds below are what a client reads, and the field set
    shared here is what every kind has in common. ``id`` is unique within one connection and is what
    an answer names, so two questions may be outstanding at once.

    ``prompt`` is what to show the human. It is not the secret itself, ever: the caller passes the
    label, and the value travels back in the answer and straight out to where it was needed.

    ``timeout`` is how long this question is worth waiting for, in seconds, and ``None`` is the
    connection's own deadline. A caller that cannot wait the whole of it — a tool that promised to
    wait one minute, no longer — says so here, and the connection resolves the two into the one number
    it acts on before the question is sent, so the kernel and the client never count down to different
    moments and no second clock is kept on the side.

    ``severity`` is how heavy the question is, and ``timeout_default`` is what it answers if that
    moment arrives with nobody having spoken. Both are resolved by the connection before the question
    is sent — the level comes from whoever asks, the fallback from the level, and the deadline from
    :class:`Grades` and the caller's own ``timeout`` — so a client can say what silence will mean
    without a second opinion, and a caller cannot quietly choose it.
    """

    session: str = ""
    turn: int = 0
    scope: str = ""
    """The cancel address the question was asked under, as :class:`~plyngent.wire.scope.CancelScope`
    renders it. Empty when the question is not under a turn (a handshake, a session-level approval).
    """
    id: int = 0
    prompt: Annotated[str, Meta(min_length=1, max_length=1000)] = ""
    timeout: float | None = None
    severity: Severity = Severity.CONFIRM
    timeout_default: bool = False
    """What this question answers when the deadline arrives unanswered, where that can be said as one
    word: a yes-or-no question falls back to whatever its level says, and the other three answer
    "nothing" whatever it is (see :func:`unanswered`).
    """
    label: str = ""
    """What this answer is *called*, when several are gathered at once: the kernel's asking tool is one
    array of questions, and a form's answer is one line per question — this is the word that line
    starts with. Empty is "this answer has no name of its own", which is what a single question put on
    its own has: the person is looking at one question and a prefix would be noise.
    """


class Confirmation(Ask, tag="confirmation", frozen=True, kw_only=True):
    """A yes or a no — the only question whose answer is a bool.

    ``default`` is what to put in front of the human (a suggested answer, or the line they were
    typing when this question took the cursor): that is
    :attr:`Ask.timeout_default`'s business, which follows the level. No
    default at all means a blank line is not an answer, so the client asks again.

    ``executable_code`` is what the person is being asked to allow, when what is being allowed is code: a
    program a tool is about to run, or the script an interpreter is about to read. Empty is the ordinary
    question, which is about an action. It carries that code as it will run, and
    nothing here trims it: how much of it one screen shows is the client's own business, because the person
    agreeing to a program is agreeing to the text they were shown.
    """

    default: bool | None = None
    executable_code: str = ""


class Selection(Ask, tag="selection", frozen=True, kw_only=True):
    """Pick from ``options``: one of them, or — with ``multiple`` — any number of them.

    ``Picked.value`` is the single pick; ``Picked.values`` is several, in the order the person gave
    them. One field for each is a decision: a question that can only be answered once has no list to
    read, and an envelope would make every caller ask "which field is the answer".

    ``multiple`` changes what one line means, so it is the *question's* fact: a
    person picking several types several, and the client's own syntax for that is its business.

    ``default`` is suggested to the human and lives outside ``options`` (it is a pre-filled line, not
    an option), so no default means a blank line is not an answer.
    """

    options: tuple[str, ...] = ()
    default: str | None = None
    multiple: bool = False
    """Whether more than one option may be picked. A question that can only be answered once is the
    ordinary case, so this is off unless somebody says so.
    """


class FreeText(Ask, tag="free-text", frozen=True, kw_only=True):
    """A line of prose. The empty string is a legitimate answer; ``None`` is the absence of one."""

    default: str | None = None


class Secret(Ask, tag="secret", frozen=True, kw_only=True):
    """A line the client must not echo — a passphrase, a token typed into a session.

    Three rules, and they are why this is a kind of its own: the client reads it without echo, it is
    never carried into an event, a result or a journal, and nothing suggests a value for it. There is
    no default, and the buffer the human happened to be typing when this question took the cursor is
    refused.
    """


class Answer(Struct, frozen=True, kw_only=True, tag_field="answer"):
    """What was said, named after the question it answers, and who said it.

    Not instantiated as itself: the three kinds below are what a client writes, and ``id`` is what a
    connection matches them against the question it is waiting on.

    ``by`` has no default on purpose. Every answer names its author, because "no" from a person is
    final, "no" from a deadline is worth retrying differently, and "no" from a policy is a
    configuration someone can point at. A default here would be the one place a silent answer could
    pass itself off as a person's.

    ``policy`` names the client-side policy that answered, and only when ``by`` is ``POLICY``; the
    level is not repeated because it is the question's (:attr:`Ask.severity`). "Which danger questions
    did the away policy answer?" is then one question to the record, and nothing has to infer it.
    """

    id: int = 0
    by: By
    policy: str = ""


class Agreed(Answer, tag="agreed", frozen=True, kw_only=True):
    """The answer to a :class:`Confirmation`."""

    accepted: bool = False


class Picked(Answer, tag="picked", frozen=True, kw_only=True):
    """The answer to a :class:`Selection`; ``None`` when nobody picked anything.

    ``value`` is one option and ``values`` several — which one is filled is the question's
    (``Selection.multiple``), and a client that was asked for several and answered with one is answering
    a question nobody asked. Both empty is nobody picking anything, which is not the same as picking the
    empty string: an option is a word somebody offered, and none of them is empty.
    """

    value: str | None = None
    values: tuple[str, ...] = ()


class Written(Answer, tag="written", frozen=True, kw_only=True):
    """The answer to a :class:`FreeText` or a :class:`Secret`; ``None`` when nobody wrote anything."""

    text: str | None = None


type AnyAsk = Confirmation | Selection | FreeText | Secret
"""The union to decode into: msgspec dispatches on the tag for a union."""

type AnyAnswer = Agreed | Picked | Written
"""The three answers those four questions can produce."""


class ReadyAsk(Struct, frozen=True, kw_only=True):
    """One question has reached the person it was put to, said by the end that can see them.

    A question's deadline is counted from this, not from the moment the kernel handed it over: a client
    with one cursor puts questions to a person one at a time, so the second of four asked at once has
    been put to nobody until the first is answered. Until this arrives the question is *backlogged*, and
    the connection's own clock covers a backlog as a whole.

    A duplicate is not a second start, and an id this connection is not waiting on changes nothing:
    saying it twice cannot buy a question more time.
    """

    id: int = 0


def answer_kind(ask: AnyAsk) -> type[AnyAnswer]:
    """Which answer this question admits.

    A connection keeps this beside the question it is waiting on, so an answer of the wrong kind is
    refused where it arrives, and nothing can read it as the silence a deadline counts.
    """
    match ask:
        case Confirmation():
            return Agreed
        case Selection():
            return Picked
        case FreeText() | Secret():
            return Written


def as_agreed(answer: AnyAnswer) -> Agreed:
    """A yes-or-no answer, read as the one kind its question admits.

    :func:`answer_kind` says a question of one kind is answered in its own kind, so a caller that asked a
    ``Confirmation`` is handed an ``Agreed`` — and this is the line that says so once,
    so no caller narrows the union by hand. An answer of another kind is a channel
    answering something nobody asked, and it reads as nobody at all: the one answer that can never be
    taken for consent.
    """
    return answer if isinstance(answer, Agreed) else Agreed(by=By.NOBODY)


def as_written(answer: AnyAnswer) -> Written:
    """A line of prose or a secret, read the same way: ``None`` is the absence of an answer."""
    return answer if isinstance(answer, Written) else Written(by=By.NOBODY)


def as_picked(answer: AnyAnswer) -> Picked:
    """A pick from a set, read the same way; nothing picked is both fields empty."""
    return answer if isinstance(answer, Picked) else Picked(by=By.NOBODY)


def unanswered(ask: AnyAsk, *, by: By = By.TIMEOUT) -> AnyAnswer:
    """What a question answers when nobody answered it, and who that silence belongs to.

    Two kinds of nobody, and they are not the same answer. A deadline arriving is an answer of a kind:
    the question falls back to what it said it would (:attr:`Ask.timeout_default`), which for the
    lightest level is a yes. Nobody being there at all — a headless run, a client that left, a
    connection that closed — is never a yes, whatever the level: a question put to nobody is not a
    question that was allowed.

    The answer names the question it belongs to, so a caller never has to invent an id. This is the
    one place the "nobody" policy is written, and both ways of nobody read it here.
    """
    match ask:
        case Confirmation():
            return Agreed(id=ask.id, accepted=by is By.TIMEOUT and ask.timeout_default, by=by)
        case Selection():
            return Picked(id=ask.id, by=by)
        case FreeText() | Secret():
            return Written(id=ask.id, by=by)


class Invocation(Struct, frozen=True, kw_only=True):
    """The kernel asking a client to run one of the tools that client offered.

    ``session`` and ``turn`` are where the call belongs, for the same reason a question names its
    place: a frontend holding several sessions shows the call under the right one. ``tool`` is the
    name the client offered, and ``arguments`` is the model's own JSON text, unread by the kernel
    beyond "it is an object" — the schema the client declared is what it is valid against.

    An ``id`` of ``0`` means "name this one for me", exactly as it does for a question: uniqueness
    within one connection is the connection's promise.
    """

    session: str = ""
    turn: int = 0
    id: int = 0
    tool: str = ""
    arguments: str = ""


class Returned(Struct, frozen=True, kw_only=True):
    """What a client's tool came back with: whether it ran, and the text it would have shown a model.

    ``text`` is untrusted. It is a client's words about its own work, so the kernel sends it on as
    prose and reads no status, no path and no next step out of it: a client may not forge a
    hint, and may not claim it changed a file.
    """

    id: int = 0
    ok: bool = False
    text: str = ""
