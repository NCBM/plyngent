"""The questions this client answers for a person, and the lines it leaves for having done it.

The kernel asks and is answered; which of the two answered is the frontend's business, and these are
the frontend's own rules — a level it may speak at, a kind of question it may never speak for, and the
one line each answer leaves on the screen.
"""

from __future__ import annotations

from plyngent.cli.policy import AFK, YOLO, AfkMode, Answered, Policy, YoloMode
from plyngent.wire.ask import Agreed, By, Confirmation, FreeText, Picked, Secret, Selection, Severity


def test_a_policy_answers_yes_or_no_questions_and_nothing_else() -> None:
    """A permission is what both names were promises about: words and choices are still the person's."""
    everything = Policy(yolo=True, afk=True, afk_danger=True)

    assert everything.answers(Secret(prompt="the api key?")) is None, "a password is never somebody's policy"
    assert everything.answers(FreeText(prompt="what next?")) is None
    assert everything.answers(Selection(prompt="which one?", options=("a", "b"))) is None
    assert everything.answers(Confirmation(prompt="write it?")) is not None


def test_yolo_says_yes_to_the_two_light_levels_and_stops() -> None:
    yolo = Policy(yolo=True)

    assert yolo.answers(Confirmation(prompt="?", severity=Severity.ROUTINE)) == Answered(accepted=True, policy=YOLO)
    assert yolo.answers(Confirmation(prompt="?", severity=Severity.CONFIRM)) == Answered(accepted=True, policy=YOLO)
    assert yolo.answers(Confirmation(prompt="?", severity=Severity.DANGER)) is None, (
        "it is not a promise to run programs nobody was asked about"
    )


def test_afk_answers_each_level_as_its_own_silence_would_have() -> None:
    """The light question is a yes while it waits; the ordinary one is not."""
    afk = Policy(afk=True)

    assert afk.answers(Confirmation(prompt="?", severity=Severity.ROUTINE)) == Answered(accepted=True, policy=AFK)
    assert afk.answers(Confirmation(prompt="?", severity=Severity.CONFIRM)) == Answered(accepted=False, policy=AFK)
    assert afk.answers(Confirmation(prompt="?", severity=Severity.DANGER)) == Answered(accepted=False, policy=AFK)


def test_answering_a_dangerous_question_with_a_yes_is_a_second_switch() -> None:
    """ "I am not here" and "I am not here and you may run anything" are different things to have said."""
    answered = Policy(afk=True, afk_danger=True).answers(Confirmation(prompt="?", severity=Severity.DANGER))

    assert answered == Answered(accepted=True, policy=AFK)


def test_both_on_at_once_is_the_first_one_with_an_answer() -> None:
    """``--yolo`` is consulted first because it is the one that says yes; afk never overwrites it."""
    both = Policy(yolo=True, afk=True)

    assert both.answers(Confirmation(prompt="?", severity=Severity.CONFIRM)) == Answered(accepted=True, policy=YOLO), (
        "afk would have refused this one, and it does not get the chance to"
    )
    assert both.answers(Confirmation(prompt="?", severity=Severity.DANGER)) == Answered(accepted=False, policy=AFK), (
        "the heaviest question is afk's, because yolo has nothing to say about it"
    )


def test_an_answer_carries_the_policy_that_gave_it() -> None:
    question = Confirmation(id=9, prompt="?", severity=Severity.ROUTINE)

    answered = Policy(yolo=True).answers(question)
    assert answered is not None

    reply = answered.reply(question)
    assert reply == Agreed(id=9, accepted=True, by=By.POLICY, policy=YOLO), (
        "a yes from a program is not a yes from a person, and the record says which"
    )


def test_a_choice_that_names_its_own_default_is_answered_with_it() -> None:
    """The question says what its silence picks, so a policy repeats it.

    This is the one narrowing of "an option nobody offered is not one a policy may pick": the option is
    in front of the person already — it is what an empty line gives — so answering it is not a policy
    deciding on their behalf. Both switches answer it, and ``--yolo`` first, for the reason it is first
    everywhere else.
    """
    question = Selection(prompt="keep going?", options=("again", "stop"), default="again")

    answered = Policy(afk=True).answers(question)
    assert answered == Answered(accepted=True, policy=AFK, picked="again")
    assert answered is not None and answered.reply(question) == Picked(id=0, value="again", by=By.POLICY, policy=AFK)

    assert Policy(yolo=True).answers(question) == Answered(accepted=True, policy=YOLO, picked="again")
    assert Policy(yolo=True, afk=True).answers(question) == Answered(accepted=True, policy=YOLO, picked="again"), (
        "the first one with an answer gives it, which is the rule a confirmation already follows"
    )


def test_the_yolo_switch_is_moved_where_it_stands_and_leaves_afk_alone() -> None:
    """``/yolo on`` turns it on mid-run, and it is the same switch the flag set, so the flag follows."""
    off = Policy()
    assert off.yolo_mode is YoloMode.OFF

    on = off.with_yolo(YoloMode.ON)
    assert on.yolo_mode is YoloMode.ON
    assert on.yolo is True, "the switch is the flag, whichever way it was thrown"
    assert on == Policy(yolo=True), "and turning it on is exactly what starting with the flag did"

    back = on.with_yolo(YoloMode.OFF)
    assert back.yolo_mode is YoloMode.OFF
    assert back.yolo is False


def test_moving_the_yolo_switch_leaves_the_afk_switch_where_it_was() -> None:
    """Two switches, two words: one of them moving is not the other one changing."""
    both = Policy(afk=True, afk_danger=True)

    flipped = both.with_yolo(YoloMode.ON)

    assert flipped.afk is True and flipped.afk_danger is True, "the afk switch is not touched by the yolo one"


def test_a_choice_with_nothing_in_front_of_the_person_stays_theirs() -> None:
    """No default, or a default that is not one of the options: nobody is offered anything, so nobody speaks."""
    everything = Policy(yolo=True, afk=True, afk_danger=True)

    assert everything.answers(Selection(prompt="?", options=("a", "b"))) is None
    assert everything.answers(Selection(prompt="?", options=("a", "b"), default="c")) is None, (
        "a suggested line that is not an option is not an offer either"
    )


def test_the_afk_switch_carries_its_loudest_setting_with_it() -> None:
    """One switch with three states: off, on, and the one that allows what nothing here can undo."""
    assert Policy().with_afk(AfkMode.ON) == Policy(afk=True)
    assert Policy().with_afk(AfkMode.DANGER) == Policy(afk=True, afk_danger=True)
    assert Policy(afk=True, afk_danger=True).with_afk(AfkMode.OFF) == Policy()


def test_the_command_line_takes_the_afk_state_as_a_word() -> None:
    """``--afk`` on its own is the switch on, and ``--afk danger`` is the same word at its loudest."""
    from plyngent.__main__ import main

    option = next(one for one in main.params if one.name == "afk")

    assert option.flag_value == AfkMode.ON.value, "the bare option is a state, not a flag of its own"
    assert set(option.type.choices) == {"off", "on", "danger"}, "and it takes the words a person types"


def test_a_run_with_nobody_in_front_of_it_answers_as_the_away_switch_would() -> None:
    """A pipe and ``-p`` install the afk switch, because the answers have to come from somewhere.

    What it must not do is move the other switch: a run started with ``--yolo`` keeps saying yes to the
    light levels, and the away answer is added beside it.
    """
    assert Policy().away() == Policy(afk=True), "the switch, and only the switch"
    assert Policy(afk=True).away() == Policy(afk=True), "already on is already the answer"
    assert Policy(yolo=True).away() == Policy(yolo=True, afk=True), "the second switch stays where it was"
    assert Policy(afk_danger=True).away() == Policy(afk=True, afk_danger=True), "the loudest setting is kept"
