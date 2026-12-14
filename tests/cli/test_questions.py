"""What this client tells the kernel about the questions it puts to a person.

A question's deadline is counted from the moment a person has been asked it, and only this client can
see a person — so the word that it landed is the client's to send. Where it is sent is the whole of
what is asserted here: a policy answers first, and it never says a person saw anything.
"""

from __future__ import annotations

import asyncio
import io
from typing import override

from plyngent.cli.app import App
from plyngent.cli.grammar import build
from plyngent.cli.known import Live
from plyngent.cli.line import Cancelled, EndOfInput, Line, Typed, answer_to
from plyngent.cli.policy import Policy
from plyngent.kernel.channel import InProcChannel
from plyngent.kernel.link import Link
from plyngent.wire.ask import (
    AnyAnswer,
    AnyAsk,
    By,
    CallSettled,
    Confirmation,
    FreeText,
    Held,
    Invocation,
    Presence,
    ReadyAsk,
    Settled,
    Severity,
    Written,
)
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

    def stopped(self) -> bool:
        """Never: nothing here has a key to press, and a test that wants a stop presses one itself."""
        return False

    def retold(self, live: Live) -> None:
        """Nothing to keep: this stand-in draws no prompt, so nothing is ever completed here."""
        del live


def _app(link: Link, editor: _Editor, *, policy: Policy | None = None) -> App:
    """The client's own loop, over a link that is only this end's: no kernel is reading it."""
    manifest = link.manifest
    return App(
        link,
        session="main",
        catalog=build(manifest),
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


async def test_a_second_word_about_a_paused_clock_does_not_say_it_again() -> None:
    """The row carries the sentence once per question, so the client keeps which one it has said it for."""
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    app = _app(link, _Editor())
    holding = asyncio.create_task(app._held())
    try:
        _ = channel.send(Wire.HELD, Held(id=7, held=True, for_seconds=5.0))
        _ = channel.send(Wire.HELD, Held(id=7, held=True, for_seconds=5.0))
        for _ in range(100):
            if app._held_said:
                break
            await asyncio.sleep(0)
        await asyncio.sleep(0.05)

        assert app._held_said == 7, "the question the sentence has been said for"
        assert app._held_seconds == 5.0, "and the number the kernel put on it"
    finally:
        _ = holding.cancel()
        _ = await asyncio.gather(holding, return_exceptions=True)


async def test_the_client_says_a_person_is_here_while_a_question_is_up() -> None:
    """The row going up in front of somebody is what the kernel is told, before anything is typed."""
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    editor = _Editor()
    app = _app(link, editor)

    asking = asyncio.create_task(app._answered(FreeText(id=7, prompt="what next?")))
    await _until_asked(editor)

    word = await asyncio.wait_for(anext(channel.read(Wire.PRESENCE)), 1.0)

    assert isinstance(word, Presence), word
    assert (word.id, word.present) == (7, True), "the question the cursor is holding, and a person at it"

    editor.answers.put_nowait(Typed("go on"))
    answered = await asyncio.wait_for(asking, 1.0)

    assert isinstance(answered, Written) and answered.text == "go on"


async def test_the_client_says_it_again_only_as_often_as_the_kernel_says() -> None:
    """The length of a pause is the kernel's number: the client waits it, and says the same thing again."""
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    editor = _Editor()
    app = _app(link, editor)
    holding = asyncio.create_task(app._held())

    asking = asyncio.create_task(app._answered(FreeText(id=7, prompt="what next?")))
    try:
        await _until_asked(editor)
        _ = await asyncio.wait_for(anext(channel.read(Wire.PRESENCE)), 1.0)

        _ = channel.send(Wire.HELD, Held(id=7, held=True, for_seconds=0.05))
        second = await asyncio.wait_for(anext(channel.read(Wire.PRESENCE)), 1.0)

        assert isinstance(second, Presence) and (second.id, second.present) == (7, True)

        editor.answers.put_nowait(Typed("go on"))
        _ = await asyncio.wait_for(asking, 1.0)
    finally:
        _ = holding.cancel()
        _ = await asyncio.gather(holding, return_exceptions=True)


class _TakingDown(_Editor):
    """A cursor that records being let go, and settles its question the way a prompt's own exit does."""

    let_go_calls: int

    def __init__(self) -> None:
        super().__init__()
        self.let_go_calls = 0

    @override
    def let_go(self) -> None:
        self.let_go_calls += 1
        self.answers.put_nowait(EndOfInput())


async def test_a_question_waits_until_what_arrived_before_it_has_been_drawn() -> None:
    """A call runs only after the answer it belongs to was written, so a question mid-answer is the lane behind.

    Drawing the prompt then would put its row among rows still being written, and the viewport it displaced
    could no longer be taken back. Waiting is one turn of the event loop and not a poll: the lane says so.
    """
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    app = _app(link, _Editor())
    app._seen = 4
    app._drawn_to = 1

    waiting = asyncio.create_task(app._caught_up())
    await asyncio.sleep(0)
    assert not waiting.done(), "three events of the lane are still being painted"

    app._drawn_to = 4
    app._stirred.set()
    await asyncio.wait_for(waiting, 1.0)

    assert waiting.done(), "the prompt may be drawn once nothing is left behind it"


async def test_a_question_waits_for_nothing_when_the_lane_is_already_drawn() -> None:
    """The ordinary case: nothing arrived with the question, so the prompt is drawn at once."""
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    app = _app(link, _Editor())
    app._seen = app._drawn_to = 7

    await asyncio.wait_for(app._caught_up(), 1.0)


async def test_a_question_the_kernel_stopped_waiting_for_takes_its_row_down() -> None:
    """The kernel's clock can end a wait while the prompt is up, and only this client can take it down.

    Left untold, the row stands until somebody answers a wait that is over. The answer this client then
    sends is the one the question said silence meant, because the kernel already decided that: what
    arrives here is a notice, and what leaves is ``unanswered``.
    """
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    editor = _TakingDown()
    app = _app(link, editor)
    reading = asyncio.create_task(app._settlements())
    asking = asyncio.create_task(app._answered(FreeText(id=4, prompt="what next?", default="", timeout=2.0)))
    try:
        await _until_asked(editor)

        _ = channel.send(Wire.SETTLED, Settled(id=4, by=By.TIMEOUT))
        answered = await asyncio.wait_for(asking, 1.0)

        assert editor.let_go_calls == 1, "the row the prompt drew is the prompt's to take down"
        assert (answered.id, answered.by, answered.text) == (4, By.TIMEOUT, None), (
            "nobody answered it here, and nothing was written: this question's silence is not a yes"
        )
    finally:
        for task in (asking, reading):
            _ = task.cancel()
        _ = await asyncio.gather(asking, reading, return_exceptions=True)


async def test_a_notice_about_another_question_leaves_the_row_where_it_is() -> None:
    """Ids are the connection's, and one question is up at a time: a notice for another id is not this one's."""
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    editor = _TakingDown()
    app = _app(link, editor)
    reading = asyncio.create_task(app._settlements())
    asking = asyncio.create_task(app._answered(FreeText(id=4, prompt="what next?")))
    try:
        await _until_asked(editor)

        _ = channel.send(Wire.SETTLED, Settled(id=9, by=By.TIMEOUT))
        await asyncio.sleep(0.01)

        assert editor.let_go_calls == 0, "the question on screen is a different one"
        assert not asking.done(), "and it is still waiting for the person in front of it"
    finally:
        for task in (asking, reading):
            _ = task.cancel()
        _ = await asyncio.gather(asking, reading, return_exceptions=True)


async def test_a_question_is_not_left_waiting_for_a_lane_that_ended() -> None:
    """A dead lane draws nothing more, and a question nobody will draw for is still a question."""
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    app = _app(link, _Editor())
    app._seen = 9
    app._drawn_to = 2
    app._leaving.set()

    await asyncio.wait_for(app._caught_up(), 1.0)


async def test_a_deadline_takes_the_question_down_instead_of_leaving_it_standing() -> None:
    """The row a prompt drew is finished by the library that drew it, so nothing is left under the answer.

    A wait cancelled from outside leaves that row standing, and whatever is written next lands inside it —
    which is why the deadline asks the editor to take its own question down before the wait ends.
    """
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    editor = _TakingDown()
    app = _app(link, editor)

    asking = asyncio.create_task(app._answered(FreeText(id=3, prompt="what next?", timeout=0.05)))
    await _until_asked(editor)

    answered = await asyncio.wait_for(asking, 1.0)

    assert answered.by is By.TIMEOUT, "the deadline passed, so the silence is the clock's"
    assert editor.let_go_calls == 1, "and the prompt was taken down through its own exit, not cancelled away"


async def test_a_call_the_kernel_gave_up_on_takes_its_form_down() -> None:
    """A call is a form somebody is halfway through, so the kernel says when it is no longer wanted.

    The client answers anyway — a client that stayed silent would be one thing the kernel could not tell
    from one that died — and what it answers is "nothing was written", which is what a form taken down
    half filled in amounts to.
    """
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    editor = _TakingDown()
    app = _app(link, editor)
    reading = asyncio.create_task(app._call_settlements())
    asking = asyncio.create_task(
        app._take_call(Invocation(id=6, tool="ask_user", arguments='{"questions": [{"ask": "free-text"}]}'))
    )
    try:
        await _until_asked(editor)

        _ = channel.send(Wire.CALL_SETTLED, CallSettled(id=6))
        answered = await asyncio.wait_for(asking, 1.0)

        assert editor.let_go_calls == 1, (
            "the form belongs to this client, and this client is the only one that draws it"
        )
        assert (answered.id, answered.ok, answered.text) == (6, False, ""), (
            "half a form is not an answer, and the kernel already decided what its silence meant"
        )
    finally:
        for task in (asking, reading):
            _ = task.cancel()
        _ = await asyncio.gather(asking, reading, return_exceptions=True)


async def test_a_call_the_kernel_is_still_waiting_for_leaves_the_form_up() -> None:
    """One call is up at a time here, and a notice naming another id is not this one's."""
    channel = InProcChannel()
    link = Link(channel, manifest=KernelManifest())
    editor = _TakingDown()
    app = _app(link, editor)
    reading = asyncio.create_task(app._call_settlements())
    asking = asyncio.create_task(
        app._take_call(Invocation(id=6, tool="ask_user", arguments='{"questions": [{"ask": "free-text"}]}'))
    )
    try:
        await _until_asked(editor)

        _ = channel.send(Wire.CALL_SETTLED, CallSettled(id=9))
        await asyncio.sleep(0.01)

        assert editor.let_go_calls == 0, "the form on screen is a different call"
        assert not asking.done(), "and it is still waiting for the person in front of it"
    finally:
        for task in (asking, reading):
            _ = task.cancel()
        _ = await asyncio.gather(asking, reading, return_exceptions=True)
