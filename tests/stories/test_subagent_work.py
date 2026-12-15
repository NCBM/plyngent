"""A child conversation made real: its own turn, its own table, and the work it is asked for.

Two conversations make requests in an order the kernel decides, so a script written as a list would be a
race dressed as a test. What the model here reads instead is *which* conversation is asking: the task the
child was given is in its messages and in nobody else's, so each round is answered by what it is, whatever
order the two arrive in.
"""

from __future__ import annotations

import asyncio
import inspect
from typing import TYPE_CHECKING, override

from plyngent.kernel.model import Model, Reply, Result
from plyngent.kernel.toolresult import Status
from plyngent_creative.model import Held, calling, text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from plyngent.kernel.model import Request

type Step = Reply | Held | Callable[[Request], Reply | Awaitable[Reply]]
"""One reply of a script: what the model says, a reply that waits, or the rule that decides which."""


class _TwoSided(Model):
    """A parent and the child it opens, answered by which of the two is asking.

    ``task`` is the prompt the child is started with, and the one message that tells the two apart: it is the
    child's first message, compared whole, so a person's line that happens to mention the same words is still
    the parent's. A call's arguments are never a message's text, so the parent's history does not carry it.
    """

    def __init__(
        self, task: str, *, parent: list[Step], child: list[Step], waiting: asyncio.Event | None = None
    ) -> None:
        self._task = task
        self._parent = list(parent)
        self._child = list(child)
        self.asked: list[tuple[str, Request]] = []
        self.waiting = asyncio.Event() if waiting is None else waiting
        """Set the moment a held reply is being waited on, which is how a story orders a close after it."""
        self.cancelled = 0
        """How many replies were still waiting when the conversation they belonged to was stopped."""

    @property
    def by_child(self) -> list[Request]:
        """Every request the child made, in the order it made them."""
        return [request for who, request in self.asked if who == "child"]

    @property
    def by_parent(self) -> list[Request]:
        """Every request the parent made, in the order it made them."""
        return [request for who, request in self.asked if who == "parent"]

    @override
    async def respond(self, request: Request) -> Reply:
        """Answer the next reply of whichever conversation this is, or fail loudly if it was not scripted."""
        mine = "child" if any(one.text == self._task for one in request.messages) else "parent"
        self.asked.append((mine, request))
        steps = self._child if mine == "child" else self._parent
        if not steps:
            msg = f"the {mine} was asked more times than the story scripted"
            raise AssertionError(msg)
        return await self._answered(steps.pop(0), request)

    async def _answered(self, step: Step, request: Request) -> Reply:
        """One step of a script, read the way a model reads it: a reply, a held reply, or a rule for one."""
        if callable(step):
            made = step(request)
            step = await made if inspect.isawaitable(made) else made
        if isinstance(step, Held):
            self.waiting.set()
            try:
                _ = await step.ready.wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
            return step.reply
        return step


async def test_a_child_runs_its_own_turn_with_a_table_that_only_reads(tmp_path: Path, transport: str) -> None:
    """The point of the whole group: a second conversation does the reading, and cannot do more than read.

    What the child is handed is asserted on the request it was asked with — the tools it was offered — and
    the refusal is asserted where a model would read it: the answer to the call it should not have been able
    to make. A boundary nobody ever crossed is a boundary nobody has checked.
    """
    from tests.stories.driver import Story

    task = "count the files in the workspace root"
    model = _TwoSided(
        task,
        parent=[
            calling("subagent_open", {"intention": "count the files", "prompt": task}),
            text("the child is on it"),
        ],
        child=[
            calling("listdir", {"path": "."}),
            calling("write_file", {"path": "made.txt", "content": "no"}),
            text("one file"),
        ],
    )
    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=model,
        journal=tmp_path / "journal.db",
    )
    try:
        _ = (story.workspace / "notes.txt").write_text("hi", encoding="utf-8")
        await story.require("subagent")
        await story.type("who can count the files for me?")

        await story.until("the child is on it")
        await _until_asked(model, 5)
        assert len(model.by_child) == 3, "the child ran its own rounds, on its own conversation"
        assert len(model.by_parent) == 2, "and the parent's turn went on beside it"

        offered = {tool.name for tool in model.by_child[0].tools}
        assert "listdir" in offered, "a child is given the tools it needs to read"
        assert not offered & {"write_file", "edit_replace", "execute", "open_pty", "tool_require"}, (
            f"and nothing that writes, runs, or opens more: {sorted(offered)}"
        )

        refused = model.by_child[2].messages[-1]
        assert isinstance(refused, Result) and refused.status is not Status.OK, (
            f"a call to a tool the child was not given is answered, not run: {refused.text}"
        )
        assert "subagent 1" in model.by_parent[1].messages[-1].text, (
            "the parent was told the number it calls the child by"
        )
    finally:
        await story.close()


async def test_closing_a_child_stops_its_round_and_gives_the_place_back(tmp_path: Path, transport: str) -> None:
    """A parent that has finished with a child says so, and the place comes back at once.

    The child's answer is held, so the close arrives while a round is genuinely in flight — the case where a
    place released early would leave a number saying "closed" over a turn still writing. What the parent
    reads next is the price of that place: the count escalation is decided on moved, and the count of what
    stands open did not.
    """
    from tests.stories.driver import Story

    task = "read the notes"
    waiting = asyncio.Event()
    model = _TwoSided(
        task,
        parent=[
            calling("subagent_open", {"intention": "read the notes", "prompt": task}),
            _close_when_the_child_waits(waiting),
            calling("subagent_list", {}),
            text("closed it"),
        ],
        child=[Held(text("halfway through"))],
        waiting=waiting,
    )
    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=model,
        journal=tmp_path / "journal.db",
    )
    try:
        await story.require("subagent")
        await story.type("read the notes for me")

        await story.until("closed it")
        await _until_asked(model, 4)
        answers = [request.messages[-1].text for request in model.by_parent]
        assert "subagent 1 is closed" in answers[2], f"the close names where the child ended: {answers[2]}"
        assert model.cancelled == 1, "the child's model call was still waiting when the close reached it"
        assert "0/4 open, 1 opened" in answers[3], f"the place came back: {answers[3]}"
    finally:
        await story.close()


def _close_when_the_child_waits(waiting: asyncio.Event) -> Step:
    """The parent's second reply, produced only once the child's model call is genuinely in flight."""

    async def closing(request: Request) -> Reply:
        _ = request
        await waiting.wait()
        return calling("subagent_close", {"number": 1})

    return closing


async def test_a_parent_waits_for_the_child_it_opened_and_reads_where_it_ended(tmp_path: Path, transport: str) -> None:
    """The wait is the point: a parent that opened a child asks once and is answered when there is news.

    Whichever of the two runs first, the answer is the same — the child finished, and the line says so — so
    this story is not a race: a status call that arrives early waits, and one that arrives late reads what
    the record already says.
    """
    from tests.stories.driver import Story

    task = "count the files in the workspace root"
    model = _TwoSided(
        task,
        parent=[
            calling("subagent_open", {"intention": "count the files", "prompt": task}),
            calling("subagent_status", {"numbers": [1], "wait": 5.0}),
            text("the child is done"),
        ],
        child=[text("there is one file")],
    )
    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=model,
        journal=tmp_path / "journal.db",
    )
    try:
        _ = (story.workspace / "notes.txt").write_text("hi", encoding="utf-8")
        await story.require("subagent")
        await story.type("how many files are there?")

        await story.until("the child is done")
        await _until_asked(model, 4)
        told = model.by_parent[2].messages[-1].text
        assert "completed" in told, f"the wait answered with where the child ended: {told}"
        assert "count the files" in told, "and with the task it was given, which is what a parent recognises"
    finally:
        await story.close()


async def _until_asked(model: _TwoSided, count: int, *, tries: int = 400) -> None:
    """Wait until *count* requests have been made in all.

    The two conversations are real turns on one loop, so the story waits for them the way it waits for the
    screen: by looking again. Nothing here waits for a wall to pass, only for a round to arrive.
    """
    for _ in range(tries):
        if len(model.asked) >= count:
            return
        await asyncio.sleep(0.01)
    msg = f"only {len(model.asked)} of {count} requests were made"
    raise AssertionError(msg)
