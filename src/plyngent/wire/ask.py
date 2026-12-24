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
``Confirmation(prompt)``         ``Agreed(accepted)``        ``timeout_default``
``Selection(prompt, options)``   ``Picked(value|values)``    its ``default``, when silence is an answer
``FreeText(prompt)``             ``Written(text)``           its ``default``, when silence is an answer
``Secret(prompt)``               ``Written(text)``           ``Written(text=None)``, always
===============================  ==========================  =================================

The last column is one word for a yes-or-no question and a value for the other kinds: a question with
two answers settles silence as one of them, and a question asked in words settles it as the option or
the line it already named, or as nothing at all (:func:`unanswered`).

Three more rules the shape is built around:

* **The kind says what an answer is.** A yes/no question's answer is a bool because the question is
  one; a free line's empty string is an answer and ``None`` is the absence of one. Nothing has to be
  inferred from the order of a tuple.
* **A question names its place.** ``session`` / ``turn`` / ``scope`` are what lets a frontend that
  holds several sessions show the question under the right one, and what lets a disconnect refuse
  exactly the questions that client was asked, and nobody else's.
* **Nobody to ask is not the same as an unanswered question.** A deadline arriving is one thing and a
  headless run (or a client that went away) is another: the first falls back to the answer the
  question declared, the second is never a yes. Every answer says which of them it was
  (:class:`By`), and :func:`unanswered` is the one place either is written.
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
"""How long a connection waits for a client, and nothing about how long a question waits for a person.

It is the clock on what has not reached anybody yet: a question still queued behind another one. That is
not a person thinking — a question put to somebody has its own ``timeout``, which no level hands out by
default.
"""

DEFAULT_CALL_TIMEOUT_SECONDS = 600.0
"""How long a connection waits for one of the client's own tools to come back.

A different clock from the one above, and for a different reason. A call is a person in front of a form:
the client answers it by asking whoever is there, one question at a time, and a form nobody has finished
signing is not a client that is behind. Ten minutes is long enough for somebody to read a block and
decide, and short enough that a frontend which never answers does not hold a turn open all afternoon.
"""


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
    is started and nowhere further in. ``None`` means "this level has no clock of its own", and that is
    what all three say until a program says otherwise: a question is put to a person, and a person is
    worth waiting for. A deadline is something a caller asks for where it cannot wait forever.

    Being a value with three numbers is what keeps the decision in one place for a host or a test that
    wants to put a clock on a level without touching every call site.
    """

    routine: float | None = None
    confirm: float | None = None
    danger: float | None = None

    def patience(self, severity: Severity) -> float | None:
        """The seconds this level gets, or ``None`` when it has no clock of its own."""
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

    ``timeout`` is how long this question is worth waiting for, in seconds, and ``None`` is a question
    nobody has to answer by any moment. A question is put to a person, and a person is worth waiting
    for; a caller that cannot wait forever — a tool that promised to wait one minute, no longer — says
    so here, and the connection resolves that number with its level's grade into the one number it acts
    on before the question is sent, so the kernel and the client never count down to different moments
    and no second clock is kept on the side.

    ``severity`` is how heavy the question is, and ``timeout_default`` is what it answers if that
    moment arrives with nobody having spoken. Both are resolved by the connection before the question
    is sent — the level comes from whoever asks, and the fallback from the caller where it said one and
    from the level (``SILENCE``) otherwise — so a client can say what silence will mean without a
    second opinion.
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
    timeout_default: bool | None = None
    """What this question answers when the moment arrives unanswered, where that can be said as one
    word: a yes-or-no question settles it as whichever way it goes, and the other kinds settle it as
    their own ``default`` where they named one, and as nothing where they did not (see
    :func:`unanswered`).

    ``None`` is "the level's answer" (:data:`SILENCE`), which is the only value that reaches the wire:
    the connection fills this in before the question is sent. A caller says ``False`` for a question
    whose silence is not a yes, whatever the level — the round wall's, and anything asked before
    something irreversible.
    """
    label: str = ""
    """What this answer is *called*, when several are gathered at once: the kernel's asking tool is one
    array of questions, and a form's answer is one line per question — this is the word that line
    starts with. Empty is "this answer has no name of its own", which is what a single question put on
    its own has: the person is looking at one question and a prefix would be noise.
    """

    def settles_when_silent(self) -> bool:
        """Whether silence at a deadline is an answer this question can be given.

        A deadline is only a clock; what arrives when it rings has to be an answer of the question's
        own kind, and this is the test of whether there is one. A yes-or-no question always has it —
        the two words are the whole of what a person may say, so nobody saying either is one of them.
        A choice has it only when it names the option it would take, and a line of prose only when it
        names the line: "nothing" is not an answer to a question asked in words, and a client that
        asked one can only wait for the person. A secret never has it, and may not: nothing here may
        suggest a value, so nothing here may settle one.
        This is what a caller that wants a clock has to satisfy, and the connection refuses the
        question where the two meet (:meth:`plyngent.kernel.link.Link._patience`) — a question nobody
        can answer in words is the one thing a deadline must not be put on.
        """
        match self:
            case Confirmation():
                return True
            case Selection(default=default, options=options):
                return default is not None and default in options
            case FreeText(default=default):
                return default is not None
            case _:
                # A secret, and anything else that was never one of the four: nothing here may suggest a
                # value, so nothing here may settle one.
                return False


class Confirmation(Ask, tag="confirmation", frozen=True, kw_only=True):
    """A yes or a no — the only question whose answer is a bool.

    ``default`` is what to put in front of the human (a suggested answer, or the line they were
    typing when this question took the cursor). No default at all means a blank line is not an
    answer, so the client asks again. What silence answers is a separate fact
    (:attr:`Ask.timeout_default`), and every question of this kind has one: the two words are the
    whole of what a person can say.

    ``executable_code`` is what the person is being asked to allow, when what is being allowed is code: a
    program a tool is about to run, or the script an interpreter is about to read. Empty is the ordinary
    question, which is about an action. It carries that code as it will run, and
    nothing here trims it: how much of it one screen shows is the client's own business, because the person
    agreeing to a program is agreeing to the text they were shown.

    ``language`` is what that text is written in, said by the producer because the producer is the only side
    that knows: the tool asking for ``sh -c`` knows it is a shell command and a client reading the question
    does not. Empty means nobody said, and a client that is not told paints the text as plain — a guess from
    the words would be worse than no colour at all.
    """

    default: bool | None = None
    executable_code: str = ""
    language: str = ""


class Selection(Ask, tag="selection", frozen=True, kw_only=True):
    """Pick from ``options``: one of them, or — with ``multiple`` — any number of them.

    ``Picked.value`` is the single pick; ``Picked.values`` is several, in the order the person gave
    them. One field for each is a decision: a question that can only be answered once has no list to
    read, and an envelope would make every caller ask "which field is the answer".

    ``multiple`` changes what one line means, so it is the *question's* fact: a
    person picking several types several, and the client's own syntax for that is its business.

    ``default`` is suggested to the human and lives outside ``options`` (it is a pre-filled line, not
    an option), so no default means a blank line is not an answer.

    ``yes`` names the option that allows what the question is about, for the answers nobody gives in
    words: a policy that says yes to this level picks it, and the record then says the same thing the
    option does. Empty means the question has no such option, so a policy answers only its default.
    """

    executable_code: str = ""
    language: str = ""
    options: tuple[str, ...] = ()
    default: str | None = None
    yes: str = ""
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

    ``wrote`` is the part of this answer nobody offered: what a person typed on after the option they
    picked, and — with ``value``/``values`` empty — the whole of an answer they wrote themselves. One field
    for both, because they are the same thing: an option is a word somebody offered, and this is the rest.
    """

    value: str | None = None
    values: tuple[str, ...] = ()
    wrote: str = ""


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
    the connection's own clock covers a backlog as a whole — that clock is about a client keeping up, and
    says nothing about how long a person may think.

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

    Two kinds of nobody, and a question is answered differently by each. A deadline arriving is an
    answer of a kind: the question settles as it said it would (:attr:`Ask.timeout_default`), which for
    the lightest level is a yes. Nobody being there at all — a headless run, a client that left, a
    connection that closed — is never a yes, whatever the level: a question put to nobody is not a
    question that was allowed.

    ``timeout_default`` is ``False`` on a question whose silence is not a yes, and the same word settles
    it for the other kinds: silence is the ``default`` where the question named one and said silence is
    an answer, and nothing at all where it did not. Nothing is a real answer for a choice — no option
    picked — and for a line — no line written — but it is not the empty string, which somebody typed.

    The answer names the question it belongs to, so a caller never has to invent an id. This is the
    one place the "nobody" policy is written, and both ways of nobody read it here.
    """
    settles = by is By.TIMEOUT and ask.timeout_default is True
    match ask:
        case Confirmation():
            return Agreed(id=ask.id, accepted=settles, by=by)
        case Selection(default=default, options=options, multiple=multiple):
            if not settles or default is None or default not in options:
                return Picked(id=ask.id, by=by)
            return Picked(id=ask.id, values=(default,), by=by) if multiple else Picked(id=ask.id, value=default, by=by)
        case FreeText(default=default):
            return Written(id=ask.id, text=default if settles else None, by=by)
        case Secret():
            return Written(id=ask.id, by=by)


class Settled(Struct, frozen=True, kw_only=True):
    """One question the kernel has finished waiting for, and which nobody on this client has to answer.

    A question is the kernel's wait, and the kernel ends it on its own clock when nobody answered in time.
    The client is the only end that can take a row off a screen, so it has to be told: without this the
    prompt for a settled question stands until the person uses it, and the answer they then give belongs
    to a wait that is over.

    It is not an answer and carries no answer's value. What the kernel did with the silence is its own
    decision (:func:`unanswered`), already taken by the time this is sent; this says only that the row is
    the client's to take down, and ``by`` says what the line on the screen should call it.
    """

    id: int
    by: By = By.TIMEOUT


class Presence(Struct, frozen=True, kw_only=True):
    """One client saying whether a person is here, with this question in front of them.

    A question's clock covers the wait for somebody to decide, and the deciding is the part that takes
    minutes: reading a script that is longer than the screen, or thinking about the sentence on the
    prompt. Both are the same fact to a kernel, which is why this names neither reading nor typing.

    ``present`` is that fact. It starts when the question's row goes up in front of somebody, and it ends
    when they answer or when the row is taken down. A client that never sends it keeps the clock it
    always had: the kernel holds nothing for a connection that said nothing.
    """

    session: str = ""
    id: int = 0
    present: bool = True


class Held(Struct, frozen=True, kw_only=True):
    """One question's clock, stopped while a person is here, and started again after.

    Sent when the state changes and not on every frame: a client can then say on the row that the wait is
    not being counted down, and a person does not have to guess whether the kernel is still there.

    ``held`` is the state, and ``why`` says what ended a hold — nobody said anybody was here for five
    seconds, the person left the question, or the answer came in. It is empty while ``held`` is true.
    ``for_seconds`` is how long this hold lasts, so a client paces its own deliveries from the kernel's
    number, and it keeps no copy of it. The length is the kernel's to set and never the client's to
    ask for, which is why one delivery buys one short pause and never a longer one.
    """

    id: int = 0
    held: bool = True
    why: str = ""
    for_seconds: float = 0.0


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


class CallSettled(Struct, frozen=True, kw_only=True):
    """One call the kernel has stopped waiting for, and which nobody on this client has to answer.

    The other half of :class:`Settled`, for the other kind of asking. A call is a form somebody is in the
    middle of filling in, and the kernel ends it on that call's own clock; the client is the only end that
    can take the form down, so it has to be told. Without this the rows stand for a wait that is over, and
    what the person then types is an answer to nothing.

    It carries no ``Returned``: the kernel already wrote what the silence amounted to, and a result
    arriving after that would be a second answer to one call (:meth:`~plyngent.kernel.link.Link.invoke`).
    """

    id: int = 0
