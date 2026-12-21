"""The questions this client answers by itself, and what it leaves on the screen for them.

A person who started the program with ``--yolo`` or ``--afk`` has said what to do about being
interrupted, and that is a fact about *this* frontend, which the kernel never hears: nothing below
``cli/`` knows either word, and a kernel that did would be a kernel with a mode. What a policy may
answer is deliberately narrow — a yes-or-no question, at a level it was told about, and never a
password — because every other question wants a person's words, and a policy cannot supply those.
The one exception is a choice that already says what its own silence picks: answering it with that
option is answering it the way an empty line would, and a question with no default stays the person's.

Two names for two promises:

* ``--yolo`` answers the light and the ordinary question with a yes, and stops there. It is not a
  promise to run programs nobody was asked about. A delete into the system trash is an ordinary
  question — a person can take it back — so it is answered here; the same delete for good is not.
* ``--afk`` answers by level: the light question is allowed, the ordinary one is answered as its own
  silence would have answered it, and the heaviest is refused. ``--afk danger`` is this switch at its
  loudest, which allows the heaviest too, because "I am not here" and "I am not here and you may run anything"
  are different things to have said — and it says so once when the program starts.

Both may be on at once, and then the first one with an answer gives it: ``--yolo`` is consulted first
because it is the one that says yes. Every answer leaves its own line — ``afk: refused`` — so the
person in front of the screen reads each question being settled as it happens. The run does not count
them up at the end: what happened here is a fact of the record, where every question that was answered
wrote a row naming the policy that answered it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING

from plyngent.wire.ask import SILENCE, Agreed, AnyAsk, By, Confirmation, Picked, Selection, Severity

if TYPE_CHECKING:
    from plyngent.wire.ask import AnyAnswer

YOLO = "yolo"
"""What each flag is called in the record: the answer carries one of these, so "which policy said yes
to a ``danger`` question?" is answered by the record, and needs no inference.
"""
AFK = "afk"

AFK_DANGER = "afk-danger"
"""The loudest afk setting is a *mode*, and what it answers is still ``afk``: a question it answers is
answered by ``afk``, but a run that was started with it is a different run to be in, and the status
line says which one this is. That line says this word alone, since ``danger`` already means the
switch is on.
"""


class AfkMode(StrEnum):
    """How this run answers the questions put to it while nobody is at the terminal.

    Three words, and they are also the ones a person types: a switch with no name for its state is a
    switch nobody can read, and a state with no word is one nobody can ask for. ``danger`` is not a
    third switch but the loudest setting of this one, which is why it implies ``on``.
    """

    OFF = "off"
    ON = "on"
    DANGER = "danger"


class YoloMode(StrEnum):
    """Whether this run answers the light and ordinary questions with a yes.

    Two words, because the switch is on or it is not: it stopped at the two lighter levels when it was a
    flag, and a mode with a third state would be promising something the flag never did.
    """

    OFF = "off"
    ON = "on"


@dataclass(frozen=True, slots=True, kw_only=True)
class Answered:
    """One answer a policy gave: whether it agreed, which policy it was, and the option it picked.

    ``picked`` is filled only where the question was a choice and it named its own default — the one
    shape of a choice a policy may answer. A yes-or-no question leaves it empty, and the answer
    is then the bool it always was.
    """

    accepted: bool
    policy: str
    picked: str = ""

    def reply(self, question: AnyAsk) -> AnyAnswer:
        """The answer to send, in the shape of the question it answers."""
        if isinstance(question, Selection):
            return Picked(id=question.id, value=self.picked or None, by=By.POLICY, policy=self.policy)
        return Agreed(id=question.id, accepted=self.accepted, by=By.POLICY, policy=self.policy)


@dataclass(frozen=True, slots=True)
class Policy:
    """Which of the kernel's questions this client answers itself, and in which direction."""

    yolo: bool = False
    afk: bool = False
    afk_danger: bool = False

    def answers(self, ask: AnyAsk) -> Answered | None:
        """What this client answers, or ``None`` when the person in front of the machine decides.

        A yes-or-no question is answered by level, and a secret never: what neither name knows is words,
        and both were promises about permission. A choice is answered only where the question already
        says what its own silence would pick — the option in front of the person is the same one an
        empty line gives, so answering it is not a policy choosing on somebody's behalf, which is why a
        choice with no default stays the person's.
        """
        if isinstance(ask, Selection):
            return self._chosen(ask)
        if not isinstance(ask, Confirmation):
            return None
        return self._confirmed(ask)

    def _confirmed(self, ask: Confirmation) -> Answered | None:
        """A yes or a no, answered by the level the question says it is at — or not answered at all."""
        if self.yolo and ask.severity is not Severity.DANGER:
            return Answered(accepted=True, policy=YOLO)
        if not self.afk:
            return None
        if ask.severity is Severity.DANGER:
            return Answered(accepted=self.afk_danger, policy=AFK)
        if ask.severity is Severity.CONFIRM:
            # "Answer it now, as its own silence would have": the two levels differ in what waiting
            # means, and an afk policy is not a second opinion about that.
            return Answered(accepted=SILENCE[ask.severity], policy=AFK)
        return Answered(accepted=True, policy=AFK)

    def _chosen(self, ask: Selection) -> Answered | None:
        """A choice answered by whichever switch is on: its yes where the level allows one, its default else."""
        if ask.default is None or ask.default not in ask.options:
            return None
        if self.yolo and ask.severity is not Severity.DANGER:
            return Answered(accepted=True, policy=YOLO, picked=ask.yes or ask.default)
        if not self.afk:
            return None
        if ask.severity is Severity.DANGER and not self.afk_danger:
            return Answered(accepted=False, policy=AFK, picked=ask.default)
        return Answered(accepted=True, policy=AFK, picked=ask.yes or ask.default)

    @property
    def speaking(self) -> bool:
        """Whether anything is being answered here at all — a program with no policy says nothing."""
        return self.yolo or self.afk

    @property
    def afk_mode(self) -> AfkMode:
        """Which of the three states the afk switch is in, as the word this run is described by."""
        if self.afk_danger:
            return AfkMode.DANGER
        return AfkMode.ON if self.afk else AfkMode.OFF

    def with_afk(self, mode: AfkMode) -> Policy:
        """This policy with the afk switch set to *mode*, and every other switch left where it is.

        One word for the switch means one state at a time: ``off`` takes the loudest setting with it,
        and ``danger`` sets what it implies.
        """
        return replace(self, afk=mode is not AfkMode.OFF, afk_danger=mode is AfkMode.DANGER)

    def away(self) -> Policy:
        """This policy as it stands for a run nobody is in front of: the afk switch on, the rest untouched.

        A run reading a pipe or sending one message has nobody to ask, so something has to answer, and the
        afk answer is the one that behaves the way this build already did for such a run — the light
        question allowed, the ordinary one as its own silence would have it, the heaviest refused. It is
        a switch because the two ends have to agree: what answers and what the
        record names as having answered are the same fact (:data:`AFK`).
        """
        return self if self.afk else replace(self, afk=True)

    @property
    def yolo_mode(self) -> YoloMode:
        """Which of the two states the yolo switch is in, as the word this run is described by."""
        return YoloMode.ON if self.yolo else YoloMode.OFF

    def with_yolo(self, mode: YoloMode) -> Policy:
        """This policy with the yolo switch set to *mode*, and every other switch left where it is."""
        return replace(self, yolo=mode is YoloMode.ON)

    @property
    def mode(self) -> str:
        """What to call this run's answering, for a status line: the switches, in the order they read.

        It is a word about *this* frontend, which is why it is named here and
        why the screen may say it: a person who left ``--yolo`` on three hours ago should be able to see
        it without reading their own shell history. The loudest switch is one word of its own, since
        ``danger`` already says the switch is on.
        """
        named = [name for name, on in ((YOLO, self.yolo), (AFK, self.afk)) if on]
        if self.afk_danger:
            return AFK_DANGER
        return " ".join(named)

    def opening(self) -> str:
        """What the program says about itself when it is started with the loudest switch.

        Once, at the start, because a person who typed ``--afk danger`` needs to know it took effect
        — and it is the one line that says what every later ``afk: allowed`` on a heavy question means.
        """
        return "Afk: the heaviest questions are answered with a yes too"

    def said(self, answered: Answered) -> str:
        """The line one answered question leaves: which policy, and which way it went."""
        return f"{answered.policy.capitalize()}: {'allowed' if answered.accepted else 'refused'}"
