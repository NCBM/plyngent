"""What plan mode is: every call that changes something waits for a person, and nothing else does.

The mode is a switch a person throws, like the goal beside it, and a model is told it exists by one thing
only: the sentence of a refusal. So the stories that matter are the ones about what does *not* move — a
read that runs unasked, a prompt with no word about the mode in it — and about the refusal that says
where it stands.

The deadline is the other half: a question put at the heaviest level is refused when nobody answers in
time, because a run nobody is watching is not a run that waits forever.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent.kernel.model import Result
from plyngent.kernel.toolresult import Status
from plyngent.kernel.turn import DEFAULT_PLAN_WAIT_EDIT_SECONDS, Turn
from plyngent.wire.ask import Confirmation, Severity
from plyngent_creative.model import calling, text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from tests.stories.driver import Story

    type Scripted = Callable[..., Awaitable[Story]]


def _answered(story: Story) -> Result:
    """What the model was told last, as the answer to the call it asked for."""
    said = story.requests()[-1].messages[-1]
    assert isinstance(said, Result), "the answer after a call carries what came of it"
    return said


async def test_a_write_waits_for_a_person_at_the_heaviest_level(story_with: Scripted) -> None:
    """One call, one question: it is asked about at ``DANGER`` and waits ten seconds for an answer."""
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "fresh\n"}),
        text("written"),
    )

    await story.type("/plan on")
    await story.until("Plan on: a write waits for a person's yes")
    await story.type("write the notes")
    await story.asked_a_question()

    (question,) = story.questions()
    assert isinstance(question, Confirmation), "the question a write asks is a yes or no"
    assert question.severity is Severity.DANGER, "the one level a policy cannot answer on somebody's behalf"
    assert question.timeout == DEFAULT_PLAN_WAIT_EDIT_SECONDS, "and the deadline this program was started with"

    await story.answer("y")
    await story.finished()
    assert (story.workspace / "notes.txt").read_text(encoding="utf-8") == "fresh\n"


async def test_a_read_runs_unasked_and_the_mode_is_in_no_prompt(story_with: Scripted) -> None:
    """A call that changes nothing is not put to a person, and no prompt says the mode exists."""
    story = await story_with(calling("read", {"path": "notes.txt"}), text("read"))
    _ = (story.workspace / "notes.txt").write_text("one\n", encoding="utf-8")

    await story.type("/plan on")
    await story.until("Plan on: a write waits for a person's yes")
    await story.type("read the notes")
    await story.finished()

    assert story.questions() == (), "a read is not a write, and the mode is about writes"
    asked = story.requests()[-1]
    assert "plan mode" not in asked.system, "the mode is never in the prompt"
    assert all("plan mode" not in tool.schema for tool in asked.tools), "nor in a tool's description"
    told = " ".join(message.text for message in asked.messages if not isinstance(message, Result))
    assert "plan mode" not in told, "and it is not a notice a model reads"


async def test_a_refusal_names_the_mode_and_says_what_to_do(story_with: Scripted) -> None:
    """The refusal is the one place a model learns the mode exists, so its sentence says both things."""
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "fresh\n"}),
        text("understood"),
    )

    await story.type("/plan on")
    await story.until("Plan on: a write waits for a person's yes")
    await story.type("write the notes")
    await story.answer("n")
    await story.finished()

    said = _answered(story)
    assert said.status is Status.REFUSED, "a no is a refusal, and not a failure of the call"
    assert "plan mode" in said.text, "the mode is named where the model can read it"
    assert "ask the person and wait for their yes" in said.text, "and the clause says what to do about it"
    assert not (story.workspace / "notes.txt").exists(), "and nothing was written"


async def test_a_command_nobody_can_prove_read_only_still_asks(story_with: Scripted) -> None:
    """The gate is where a command is judged, and plan mode leaves that judgement where it is.

    The call itself is not asked about a second time: a program decides per node whether it writes, so
    its own gate is the one question — asked at the heaviest level, with the program's deadline.
    """
    story = await story_with(
        calling("execute", {"steps": [{"argv": ["sh", "-c", "echo one"]}], "intention": "say one"}),
        text("done"),
    )

    await story.type("/plan on")
    await story.until("Plan on: a write waits for a person's yes")
    await story.type("say one")
    await story.asked_a_question()

    (question,) = story.questions()
    assert isinstance(question, Confirmation)
    assert question.timeout == DEFAULT_PLAN_WAIT_EDIT_SECONDS, "the gate's question waits the program's deadline"
    assert "Run sh -c '<script>'" in question.prompt, "and it is the command, not the tool, that is asked about"
    assert question.executable_code == "echo one", "with the program itself as the block the question is about"

    await story.answer("n")
    await story.finished()
    assert "plan mode" in _answered(story).text


async def test_a_question_nobody_answers_in_time_is_a_no(story_with: Scripted) -> None:
    """The deadline is the kernel's, so a run with nobody in front of it refuses rather than waiting."""
    story = await story_with(
        calling("write_file", {"path": "notes.txt", "content": "fresh\n"}),
        text("understood"),
        turn=Turn(plan_wait_edit_seconds=0.05),
    )

    await story.type("/plan on")
    await story.until("Plan on: a write waits for a person's yes")
    await story.type("write the notes")
    await story.finished()

    said = _answered(story)
    assert said.status is Status.REFUSED
    assert "nobody answered in time" in said.text, "an unanswered question is a no, and says which no it was"
    assert "plan mode" in said.text
    assert not (story.workspace / "notes.txt").exists()
