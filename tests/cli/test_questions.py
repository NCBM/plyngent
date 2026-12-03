"""What this client tells the kernel about the questions it puts to a person.

A question's deadline is counted from the moment a person has been asked it, and only this client can
see a person — so the word that it landed is the client's to send. Where it is sent is the whole of
what is asserted here: a policy answers first, and it never says a person saw anything.
"""

from __future__ import annotations

import asyncio
import io

from plyngent.cli.app import App
from plyngent.cli.grammar import build
from plyngent.cli.line import Cancelled, EndOfInput, Line, Typed, answer_to
from plyngent.cli.policy import Policy
from plyngent.kernel.channel import InProcChannel
from plyngent.kernel.link import Link
from plyngent.wire.ask import AnyAnswer, AnyAsk, By, Confirmation, FreeText, ReadyAsk, Severity, Written
from plyngent.wire.frame import Wire
from plyngent.wire.manifest import KernelManifest


class _Editor:
    """A cursor nobody types at: it keeps one question until the test hands it a line."""

    asked: list[AnyAsk]
    answers: asyncio.Queue[Line]

    def __init__(self) -> None:
        self.asked = []
        self.answers = asyncio.Queue()

    async def read_line(self) -> Line:
        return EndOfInput()

    async def ask(self, question: AnyAsk) -> AnyAnswer:
        """Put the question up, and take the first line that answers it."""
        self.asked.append(question)
        while True:
            answered = answer_to(question, await self.answers.get())
            if answered is not None:
                return answered

    async def compose(self) -> Line:
        return Cancelled()

    def let_go(self) -> None:
        """Take the question back; nothing here is waiting for a second place to answer it."""


def _app(link: Link, editor: _Editor, *, policy: Policy | None = None) -> App:
    """The client's own loop, over a link that is only this end's: no kernel is reading it."""
    manifest = link.manifest
    return App(
        link,
        session="main",
        catalog=build(manifest, session="main"),
        editor=editor,
        out=io.StringIO(),
        err=io.StringIO(),
        policy=policy,
    )


async def _until_asked(editor: _Editor) -> None:
    """Wait until the prompt is showing a question, which is the moment a person is looking at one."""
    for _ in range(100):
        if editor.asked:
            return
        await asyncio.sleep(0)
    msg = "the question was never put at the cursor"
    raise AssertionError(msg)


async def test_a_policy_answering_a_question_does_not_say_a_person_was_asked() -> None:
    """A policy answers instead of a person, so nothing reached one and no clock should start."""
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    app = _app(link, _Editor(), policy=Policy(yolo=True))

    answered = await app._answered(Confirmation(prompt="write it?", severity=Severity.CONFIRM))

    assert answered.by is By.POLICY
    assert channel.backlog(Wire.READY) == 0, "the kernel hears nothing, so nobody was said to have been asked"


async def test_a_question_at_the_cursor_is_said_to_have_reached_the_person_before_it_is_asked() -> None:
    """The word goes out with the prompt, not with the answer: the clock starts while the person reads."""
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    editor = _Editor()
    app = _app(link, editor)

    asking = asyncio.create_task(app._answered(FreeText(id=7, prompt="what next?")))
    await _until_asked(editor)

    ready = await asyncio.wait_for(anext(channel.read(Wire.READY)), 1.0)

    assert isinstance(ready, ReadyAsk) and ready.id == 7, "the question the cursor is holding, named by its id"

    editor.answers.put_nowait(Typed("go on"))
    answered = await asyncio.wait_for(asking, 1.0)

    assert isinstance(answered, Written) and answered.text == "go on"
