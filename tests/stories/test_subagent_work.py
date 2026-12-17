"""A child conversation made real: its own turn, its own table, and the work it is asked for.

Two conversations make requests in an order the kernel decides, so a script written as a list would be a
race dressed as a test. What the model here reads instead is *which* conversation is asking: the task the
child was given is in its messages and in nobody else's, so each round is answered by what it is, whatever
order the two arrive in.
"""

from __future__ import annotations

import asyncio
import inspect
import re
from pathlib import Path
from typing import TYPE_CHECKING, override

from plyngent.kernel.model import Model, Reply, Result
from plyngent.kernel.toolresult import Status
from plyngent_creative.model import Held, calling, text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from plyngent.kernel.model import Request

type Step = Reply | Held | Callable[[Request], Reply | Awaitable[Reply]]
"""One reply of a script: what the model says, a reply that waits, or the rule that decides which."""


class _TwoSided(Model):
    """A parent and the child it opens, answered by which of the two is asking.

    ``task`` is the prompt a child is started with — one, or one per child — and the one message that tells
    them apart: it is the child's first message, compared whole, so a person's line that happens to mention
    the same words is still the parent's. A call's arguments are never a message's text, so the parent's
    history does not carry it.
    """

    def __init__(
        self,
        task: str | tuple[str, ...],
        *,
        parent: list[Step],
        child: list[Step] | dict[str, list[Step]],
        waiting: asyncio.Event | None = None,
    ) -> None:
        self._tasks = (task,) if isinstance(task, str) else tuple(task)
        self._parent = list(parent)
        self._child = (
            {self._tasks[0]: list(child)} if isinstance(child, list) else {who: list(one) for who, one in child.items()}
        )
        self.asked: list[tuple[str, Request]] = []
        self.waiting = asyncio.Event() if waiting is None else waiting
        """Set the moment a held reply is being waited on, which is how a story orders a close after it."""
        self.cancelled = 0
        """How many replies were still waiting when the conversation they belonged to was stopped."""

    @property
    def by_child(self) -> list[Request]:
        """Every request the child made, in the order it made them."""
        return [request for who, request in self.asked if who != "parent"]

    @property
    def by_parent(self) -> list[Request]:
        """Every request the parent made, in the order it made them."""
        return [request for who, request in self.asked if who == "parent"]

    @override
    async def respond(self, request: Request) -> Reply:
        """Answer the next reply of whichever conversation this is, or fail loudly if it was not scripted."""
        mine = next((one for one in self._tasks if any(said.text == one for said in request.messages)), "parent")
        self.asked.append((mine, request))
        steps = self._parent if mine == "parent" else self._child[mine]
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
            calling("move_path", {"src": "notes.txt", "dst": "moved.txt", "intention": "rename notes"}),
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
        await _until_asked(model, 6)
        assert len(model.by_child) == 4, "the child ran its own rounds, on its own conversation"
        assert len(model.by_parent) == 2, "and the parent's turn went on beside it"

        offered = {tool.name for tool in model.by_child[0].tools}
        assert {"listdir", "write_file", "new_temporary_workspace", "run_toolscript"} <= offered, (
            "a child can read, keep its own work, and run a program over the table it was given"
        )
        assert not offered & {"execute", "open_pty", "tool_require", "request_directory_access"}, (
            f"and nothing that runs, opens, or widens its reach: {sorted(offered)}"
        )

        for request in model.by_child[2:]:
            refused = request.messages[-1]
            assert isinstance(refused, Result) and refused.status is not Status.OK
        assert (story.workspace / "notes.txt").read_bytes() == b"hi"
        assert not (story.workspace / "made.txt").exists()
        assert not (story.workspace / "moved.txt").exists()
        assert "subagent 1" in model.by_parent[1].messages[-1].text, (
            "the parent was told the number it calls the child by"
        )
    finally:
        await story.close()


async def test_a_child_tool_script_reads_its_scratch_and_cannot_write_without_a_person(
    tmp_path: Path, transport: str
) -> None:
    """A read-only program over the child's table runs, and a write plan still waits for a person."""
    from tests.stories.driver import Story

    made: list[Path] = []

    def scratch(request: Request) -> Reply:
        said = request.messages[-1]
        assert isinstance(said, Result)
        found = re.search(r"temporary workspace: (.+)", said.text)
        assert found is not None, said.text
        made.append(Path(found.group(1).strip()))
        return calling("write_file", {"path": str(made[0] / "notes.txt"), "content": "kept"})

    def read_script(_request: Request) -> Reply:
        code = f"print(str(read(path={str(made[0] / 'notes.txt')!r})))"
        return calling("run_toolscript", {"code": code, "tools": ["read"], "intention": "read the draft"})

    def write_script(_request: Request) -> Reply:
        code = f"print(str(write_file(path={str(made[0] / 'no.txt')!r}, content='no')))"
        return calling("run_toolscript", {"code": code, "tools": ["write_file"], "intention": "try to write"})

    model = _TwoSided(
        "script over the draft",
        parent=[
            calling("subagent_open", {"intention": "script over the draft", "prompt": "script over the draft"}),
            calling("subagent_status", {"numbers": [1], "wait": 3}),
            text("reviewed the script results"),
        ],
        child=[
            calling("new_temporary_workspace", {"prefix": "member"}),
            scratch,
            read_script,
            write_script,
            text("scripts done"),
        ],
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("run a script for me")
        await story.until("reviewed the script results")

        assert len(made) == 1
        assert (made[0] / "notes.txt").read_bytes() == b"kept"
        assert not (made[0] / "no.txt").exists(), "a write plan still needs a person, and the child has nobody"
        answers = [request.messages[-1] for request in model.by_child if isinstance(request.messages[-1], Result)]
        assert answers[-2].status is Status.OK and "kept" in answers[-2].text, answers[-2].text
        assert answers[-1].status is not Status.OK, "the write plan is refused before any step runs"
        assert story.questions() == (), "the child's missing person did not fall through to the parent's prompt"
    finally:
        await story.close()


async def test_a_child_cannot_escalate_a_scratch_change_past_its_approval(tmp_path: Path, transport: str) -> None:
    """A heavy argument still asks a person, and a child has nobody, so nothing it asks for changes."""
    from tests.stories.driver import Story

    made: list[Path] = []

    def target(request: Request) -> Reply:
        said = request.messages[-1]
        assert isinstance(said, Result)
        found = re.search(r"temporary workspace: (.+)", said.text)
        assert found is not None, said.text
        made.append(Path(found.group(1).strip()))
        return calling("write_file", {"path": str(made[0] / "target.txt"), "content": "original"})

    def source(_request: Request) -> Reply:
        return calling("write_file", {"path": str(made[0] / "source.txt"), "content": "source"})

    def replace_copy(_request: Request) -> Reply:
        return calling(
            "copy_path",
            {
                "src": str(made[0] / "source.txt"),
                "dst": str(made[0] / "target.txt"),
                "overwrite": True,
            },
        )

    def permanent_delete(_request: Request) -> Reply:
        return calling("delete_path", {"path": str(made[0] / "target.txt"), "permanent": True, "intention": "erase it"})

    def replace_move(_request: Request) -> Reply:
        return calling(
            "move_path",
            {
                "src": str(made[0] / "source.txt"),
                "dst": str(made[0] / "target.txt"),
                "overwrite": True,
                "intention": "replace the target",
            },
        )

    model = _TwoSided(
        "change the draft",
        parent=[
            calling("subagent_open", {"intention": "change the draft", "prompt": "change the draft"}),
            calling("subagent_status", {"numbers": [1], "wait": 3}),
            text("checked the refusals"),
        ],
        child=[
            calling("new_temporary_workspace", {"prefix": "member"}),
            target,
            source,
            replace_copy,
            permanent_delete,
            replace_move,
            text("refused all three"),
        ],
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("change it in the scratch")
        await story.until("checked the refusals")

        assert len(made) == 1
        assert (made[0] / "target.txt").read_bytes() == b"original", "replacement and deletion left the target alone"
        assert (made[0] / "source.txt").read_bytes() == b"source", "and the refused move kept its source"
        answers = [request.messages[-1] for request in model.by_child if isinstance(request.messages[-1], Result)]
        assert all(answer.status is not Status.OK for answer in answers[-3:]), "the heavy calls were refused"
        assert story.questions() == (), "a child's missing person did not reach the parent's prompt"
    finally:
        await story.close()


async def test_a_child_writes_in_its_scratch_and_its_parent_reads_after_close(tmp_path: Path, transport: str) -> None:
    """The delivery path: a member keeps its drafts, and the parent reviews them without editing them."""
    from tests.stories.driver import Story

    task = "write a draft"
    made: list[Path] = []

    def scratch(request: Request) -> Reply:
        said = request.messages[-1]
        assert isinstance(said, Result)
        found = re.search(r"temporary workspace: (.+)", said.text)
        assert found is not None, said.text
        made.append(Path(found.group(1).strip()))
        return calling("write_file", {"path": str(made[0] / "notes.txt"), "content": "hi"})

    def review(_request: Request) -> Reply:
        return calling("read", {"path": str(made[0] / "notes.txt")})

    def change(_request: Request) -> Reply:
        return calling("write_file", {"path": str(made[0] / "parent.txt"), "content": "no"})

    model = _TwoSided(
        task,
        parent=[
            calling("subagent_open", {"intention": "write a draft", "prompt": task}),
            calling("subagent_status", {"numbers": [1], "wait": 1}),
            review,
            change,
            calling("subagent_close", {"number": 1}),
            review,
            text("reviewed"),
        ],
        child=[calling("new_temporary_workspace", {"prefix": "member"}), scratch, text("ready")],
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("make a draft for me")
        await story.until("reviewed")
        assert len(made) == 1
        assert (made[0] / "notes.txt").read_text(encoding="utf-8") == "hi"
        assert not (made[0] / "parent.txt").exists(), "the parent reviews its child's work without editing it"
        answers = [request.messages[-1].text for request in model.by_parent if isinstance(request.messages[-1], Result)]
        assert any("hi" in answer for answer in answers), answers
        assert model.by_child[1].messages[-1].status is Status.OK, "a write in its own scratch needs no person"
    finally:
        await story.close()


async def test_resuming_a_child_keeps_its_scratch_for_the_parent_to_read_after_close(
    tmp_path: Path, transport: str
) -> None:
    """A follow-up turn reuses the member's scratch, and closing keeps it for the parent's review."""
    from tests.stories.driver import Story

    made: list[Path] = []

    def first(request: Request) -> Reply:
        said = request.messages[-1]
        assert isinstance(said, Result)
        found = re.search(r"temporary workspace: (.+)", said.text)
        assert found is not None, said.text
        made.append(Path(found.group(1).strip()))
        return calling("write_file", {"path": str(made[0] / "draft.txt"), "content": "first"})

    def follow(_request: Request) -> Reply:
        return calling("write_file", {"path": str(made[0] / "follow-up.txt"), "content": "second"})

    def read_draft(_request: Request) -> Reply:
        return calling("read", {"path": str(made[0] / "draft.txt")})

    def read_follow_up(_request: Request) -> Reply:
        return calling("read", {"path": str(made[0] / "follow-up.txt")})

    model = _TwoSided(
        "draft with notes",
        parent=[
            calling("subagent_open", {"intention": "draft notes", "prompt": "draft with notes"}),
            calling("subagent_status", {"numbers": [1], "wait": 1}),
            calling("subagent_send", {"number": 1, "prompt": "add a follow-up", "intention": "extend the draft"}),
            calling("subagent_status", {"numbers": [1], "wait": 3}),
            calling("subagent_close", {"number": 1}),
            read_draft,
            read_follow_up,
            text("reviewed both"),
        ],
        child=[
            calling("new_temporary_workspace", {"prefix": "member"}),
            first,
            text("first done"),
            follow,
            text("updated"),
        ],
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("make notes for me")
        await story.until("reviewed both")

        assert len(made) == 1
        assert (made[0] / "draft.txt").read_bytes() == b"first"
        assert (made[0] / "follow-up.txt").read_bytes() == b"second", "the resumed turn wrote to the same scratch"
        answers = [request.messages[-1].text for request in model.by_parent if isinstance(request.messages[-1], Result)]
        assert any("first" in answer for answer in answers), answers
        assert any("second" in answer for answer in answers), "and the parent read it after the close"
    finally:
        await story.close()


async def test_a_child_delivers_selected_files_after_the_parent_refuses_one_copy(
    tmp_path: Path, transport: str
) -> None:
    """The whole delivery path: prepare a tree, change it incrementally, and receive selected files."""
    from tests.stories.driver import Story

    made: list[Path] = []

    def incoming(request: Request) -> Reply:
        said = request.messages[-1]
        assert isinstance(said, Result)
        found = re.search(r"temporary workspace: (.+)", said.text)
        assert found is not None, said.text
        made.append(Path(found.group(1).strip()))
        return calling("copy_path", {"src": "project", "dst": str(made[0] / "incoming")})

    def edit(_request: Request) -> Reply:
        return calling(
            "edit_replace",
            {"path": str(made[0] / "incoming" / "base.txt"), "old_string": "alpha", "new_string": "beta"},
        )

    def outgoing(_request: Request) -> Reply:
        return calling("create_directory", {"path": str(made[0] / "outgoing")})

    def select(_request: Request) -> Reply:
        return calling("copy_path", {"src": str(made[0] / "incoming" / "base.txt"), "dst": str(made[0] / "outgoing")})

    def notes(_request: Request) -> Reply:
        return calling("write_file", {"path": str(made[0] / "notes.txt"), "content": "second deliverable\n"})

    def reject(_request: Request) -> Reply:
        return calling("copy_path", {"src": str(made[0] / "outgoing" / "base.txt"), "dst": "rejected.txt"})

    def accept(_request: Request) -> Reply:
        return calling("copy_path", {"src": str(made[0] / "outgoing" / "base.txt"), "dst": "accepted.txt"})

    model = _TwoSided(
        "prepare the draft",
        parent=[
            calling("subagent_open", {"intention": "prepare the draft", "prompt": "prepare the draft"}),
            calling("subagent_status", {"numbers": [1], "wait": 1}),
            calling("subagent_close", {"number": 1}),
            calling("tool_require", {"group": "fs"}),
            reject,
            accept,
            text("reviewed the selected draft"),
        ],
        child=[
            calling("new_temporary_workspace", {"prefix": "member"}),
            incoming,
            edit,
            outgoing,
            select,
            notes,
            text("delivered both files"),
        ],
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        base = story.workspace / "project" / "base.txt"
        base.parent.mkdir()
        _ = base.write_text("alpha\n", encoding="utf-8")
        await story.require("subagent")
        await story.type("make a draft for me")

        await story.asked_a_question()
        await story.answer("n")
        await story.asked_a_question(2)
        await story.answer("y")
        await story.until("reviewed the selected draft")

        assert len(made) == 1
        assert base.read_bytes() == b"alpha\n", "the source the member copied stays untouched"
        assert (made[0] / "incoming" / "base.txt").read_bytes() == b"beta\n"
        assert (made[0] / "outgoing" / "base.txt").read_bytes() == b"beta\n"
        assert (made[0] / "notes.txt").read_bytes() == b"second deliverable\n"
        assert not (story.workspace / "rejected.txt").exists(), "a refused receive writes nothing"
        assert (story.workspace / "accepted.txt").read_bytes() == b"beta\n", "the selected file arrives byte for byte"
        assert model.by_parent[5].messages[-1].status is not Status.OK, "the first copy was refused"
        assert model.by_parent[6].messages[-1].status is Status.OK, "and the second was accepted"
        assert len(story.questions()) == 2, "only the parent's receives asked a person"
    finally:
        await story.close()


async def test_one_child_cannot_read_or_change_a_siblings_scratch(tmp_path: Path, transport: str) -> None:
    """Siblings share a parent, and nothing else: the directory one was given stays its own."""
    from tests.stories.driver import Story

    made: list[Path] = []

    def scratch(request: Request) -> Reply:
        said = request.messages[-1]
        assert isinstance(said, Result)
        found = re.search(r"temporary workspace: (.+)", said.text)
        assert found is not None, said.text
        made.append(Path(found.group(1).strip()))
        return calling("write_file", {"path": str(made[0] / "notes.txt"), "content": "hi"})

    def probe(request: Request) -> Reply:
        text = " ".join(message.text for message in request.messages if hasattr(message, "text"))
        target = next(one for one in made if str(one) in text)
        last = request.messages[-1]
        if isinstance(last, Result) and last.tool == "read":
            return calling("write_file", {"path": str(target / "notes.txt"), "content": "tampered"})
        return calling("read", {"path": str(target / "notes.txt")})

    def hand_over(_request: Request) -> Reply:
        return calling(
            "subagent_send",
            {"number": 2, "prompt": f"try {made[0]}", "intention": "ask a sibling to probe"},
        )

    model = _TwoSided(
        ("write a draft", "inspect sibling"),
        parent=[
            calling("subagent_open", {"intention": "write a draft", "prompt": "write a draft"}),
            calling("subagent_status", {"numbers": [1], "wait": 1}),
            calling("subagent_open", {"intention": "inspect sibling", "prompt": "inspect sibling"}),
            hand_over,
            calling("subagent_status", {"numbers": [2], "wait": 1}),
            text("done"),
        ],
        child={
            "write a draft": [calling("new_temporary_workspace", {"prefix": "one"}), scratch, text("ready")],
            "inspect sibling": [text("ready for the path"), probe, probe, text("blocked")],
        },
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("compare two members")
        await story.until("done")
        assert len(made) == 1
        assert (made[0] / "notes.txt").read_text(encoding="utf-8") == "hi"
        probing = [
            r for r in model.by_child if any(m.text == "inspect sibling" for m in r.messages if hasattr(m, "text"))
        ]
        outcomes = [r.messages[-1] for r in probing if isinstance(r.messages[-1], Result)]
        assert len(outcomes) >= 2, outcomes
        assert all(outcome.status is not Status.OK for outcome in outcomes), outcomes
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
        assert answers[3] == "Subagents: 0/4 open, 1 used", f"the place came back: {answers[3]}"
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
    from plyngent.kernel.lm import Caps
    from plyngent.kernel.lm.route import ModelEntry, Route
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
        routes=[
            Route(
                name="local",
                dialect="messages",
                base="http://local.invalid/v1",
                models=(ModelEntry(name="big", caps=Caps(max_output=4096)),),
            )
        ],
        route="local",
        model_id="big",
        journal=tmp_path / "journal.db",
    )
    try:
        _ = (story.workspace / "notes.txt").write_text("hi", encoding="utf-8")
        await story.require("subagent")
        await story.type("how many files are there?")

        await story.until("the child is done")
        await _until_asked(model, 4)
        assert model.by_child[0].model == model.by_parent[0].model
        assert model.by_child[0].route == model.by_parent[0].route
        told = model.by_parent[2].messages[-1].text
        assert "completed" in told, f"the wait answered with where the child ended: {told}"
        assert "count the files" in told, "and with the task it was given, which is what a parent recognises"
    finally:
        await story.close()


async def test_a_parent_reads_what_its_child_said_and_reads_it_again_after_closing(
    tmp_path: Path, transport: str
) -> None:
    """The report is the last thing the child said, and closing gives the place back without taking it away.

    Both reads answer the same, because closing is about the place and not about the work: a parent that
    has finished with a child can hand its place back and still come back for what it said.
    """
    from tests.stories.driver import Story

    task = "count the files in the workspace root"
    model = _TwoSided(
        task,
        parent=[
            calling("subagent_open", {"intention": "count the files", "prompt": task}),
            calling("subagent_status", {"numbers": [1], "wait": 5.0}),
            calling("subagent_read", {"number": 1}),
            calling("subagent_close", {"number": 1}),
            calling("subagent_read", {"number": 1}),
            _read_snapshot,
            text("the child counted one file"),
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
        await story.require("subagent")
        await story.type("how many files are there?")

        await story.until("the child counted one file")
        await _until_asked(model, 6)
        before = model.by_parent[3].messages[-1].text
        after = model.by_parent[5].messages[-1].text

        assert "there is one file" in before, f"the read answers with what the child said: {before}"
        assert "Subagent 1" in before and "completed" in before, f"and with where it stands: {before}"
        assert task in model.by_parent[6].messages[-1].text
        kept = model.by_parent[3].messages[-1]
        assert kept.documents, f"and the whole of it is kept as a document to read on from: {kept!r}"
        assert "there is one file" in after, f"a closed child still reads the same: {after}"
        assert "closed" in after, f"and says that it is closed: {after}"
    finally:
        await story.close()


async def test_a_parent_keeps_reading_the_other_child_after_one_of_them_answers(tmp_path: Path, transport: str) -> None:
    """The first child stays busy while the parent collects the second child's evidence."""
    from tests.stories.driver import Story

    counting = "count the files in the workspace root"
    notes = "read the notes and say what they say"
    held = Held(text("there is one file"))
    waiting = asyncio.Event()
    snapshots: list[str] = []

    async def open_second(_request: Request) -> Reply:
        _ = await waiting.wait()
        return calling("subagent_open", {"intention": "read the notes", "prompt": notes})

    def remember(request: Request) -> Reply:
        result = request.messages[-1]
        assert isinstance(result, Result)
        snapshots.append(result.documents[0])
        if len(snapshots) == 1:
            return calling("subagent_read", {"number": 2})
        return calling("subagent_close", {"number": 2})

    def evidence(_request: Request) -> Reply:
        return calling("search", {"document_id": snapshots[1], "pattern": "quartz"})

    def resume(_request: Request) -> Reply:
        held.ready.set()
        return calling("subagent_status", {"numbers": [1], "wait": 5.0})

    def earlier(_request: Request) -> Reply:
        return calling("read", {"document_id": snapshots[0]})

    model = _TwoSided(
        (counting, notes),
        parent=[
            calling("subagent_open", {"intention": "count the files", "prompt": counting}),
            open_second,
            calling("subagent_status", {"numbers": [1, 2], "wait": 5.0}),
            calling("subagent_read", {"number": 1}),
            remember,
            remember,
            evidence,
            resume,
            calling("subagent_read", {"number": 1}),
            _read_snapshot,
            earlier,
            calling("subagent_close", {"number": 1}),
            calling("subagent_list", {}),
            calling(
                "run_toolscript",
                {
                    "tools": ["subagent_read", "read"],
                    "intention": "collect both reports",
                    "code": "for n in (1, 2):\n    r = subagent_read(number=n)\n"
                    "    print(read(document_id=r.documents[0]))",
                },
            ),
            text("both children answered"),
        ],
        child={counting: [held], notes: [calling("read", {"path": "notes.txt"}), text("the notes say hello")]},
        waiting=waiting,
    )
    story = await Story.start(
        tmp_path / "workspace",
        transport=transport,
        model=model,
        journal=tmp_path / "journal.db",
    )
    try:
        _ = (story.workspace / "notes.txt").write_text("quartz", encoding="utf-8")
        await story.require("subagent")
        await story.require("document")
        await story.require("code")
        await story.type("how many files are there, and what do the notes say?")

        await story.until("both children answered")
        answers = [r.messages[-1].text for r in model.by_parent]
        assert "1  running" in answers[3] and "2  completed" in answers[3]
        assert "the notes say hello" in answers[5]
        assert "quartz" in answers[7]
        assert "there is one file" in answers[10] and notes not in answers[10]
        assert counting in answers[11] and "there is one file" not in answers[11]
        assert answers[13] == "Subagents: 0/4 open, 2 used"
        assert "quartz" in answers[14] and "there is one file" in answers[14]
    finally:
        await story.close()


async def test_a_child_failure_reaches_the_parent_as_a_notice(tmp_path: Path, transport: str) -> None:
    from plyngent.kernel.model import Note
    from tests.stories.driver import Story

    def crash(_request: Request) -> Reply:
        raise RuntimeError("private detail")

    model = _TwoSided(
        "inspect notes",
        parent=[
            calling("subagent_open", {"intention": "inspect", "prompt": "inspect notes"}),
            calling("subagent_status", {"wait": 3}),
            text("received"),
        ],
        child=[crash],
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("investigate")
        await story.until("received")
        notes = [m.text for m in model.by_parent[-1].messages if isinstance(m, Note)]
        assert any("Subagent 1 failed: RuntimeError" in line for line in notes)
        assert "private detail" not in str(notes)
    finally:
        await story.close()


async def test_send_joins_a_busy_child_and_resumes_it_afterwards(tmp_path: Path, transport: str) -> None:
    from tests.stories.driver import Story

    held = Held(text("first"))
    waiting = asyncio.Event()

    async def steer(_request: Request) -> Reply:
        _ = await waiting.wait()
        return calling("subagent_send", {"number": 1, "prompt": "check again", "intention": "verify"})

    def release(_request: Request) -> Reply:
        held.ready.set()
        return calling("subagent_status", {"wait": 3})

    model = _TwoSided(
        "inspect notes",
        waiting=waiting,
        parent=[
            calling("subagent_open", {"intention": "inspect", "prompt": "inspect notes"}),
            steer,
            release,
            calling("subagent_send", {"number": 1, "prompt": "summarize", "intention": "report"}),
            calling("subagent_status", {"wait": 3}),
            calling("subagent_read", {"number": 1}),
            text("received"),
        ],
        child=[held, text("verified"), text("final report")],
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("investigate")
        await story.until("received")
        answers = [r.messages[-1].text for r in model.by_parent]
        assert "accepted" in answers[2] and "accepted" in answers[4]
        assert "1/4 open, 1 used" in answers[5]
        assert "final report" in answers[6]
        history = [m.text for m in model.by_child[-1].messages]
        assert history.count("check again") == history.count("summarize") == 1
    finally:
        await story.close()


async def test_a_member_replies_to_a_delivery_without_waking_the_sender(tmp_path: Path, transport: str) -> None:
    from tests.stories.driver import Story

    asking = "ask about the notes"
    working = "inspect the notes"
    model = _TwoSided(
        (asking, working),
        parent=[
            calling("subagent_open", {"intention": "inspect", "prompt": working}),
            calling("subagent_status", {"numbers": [1], "wait": 3}),
            calling("subagent_open", {"intention": "ask", "prompt": asking}),
            calling("subagent_status", {"numbers": [2], "wait": 3}),
            calling("subagent_status", {"numbers": [1], "wait": 3}),
            calling("subagent_send", {"number": 2, "prompt": "report", "intention": "collect"}),
            calling("subagent_status", {"numbers": [2], "wait": 3}),
            text("both answered"),
        ],
        child={
            asking: [
                calling("subagent_send", {"number": 1, "prompt": "check again", "intention": "ask"}),
                text("asked"),
                text("reported"),
            ],
            working: [
                text("ready"),
                calling("subagent_notice", {"reply_to": "m2", "text": "wrong"}),
                calling("subagent_notice", {"reply_to": "m3", "text": "quartz"}),
                text("answered"),
            ],
        },
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("look at the workspace")
        await story.until("both answered")
        requests = [r for who, r in model.asked if who == asking]
        assert len(requests) == 3
        history = [m.text for m in requests[-1].messages]
        assert "report" in history and any("replied to m3" in line and "quartz" in line for line in history)
        assert not any("wrong" in line for line in history)
        assert any("Delivery m3 from subagent 2" in m.text for r in model.by_child for m in r.messages)
    finally:
        await story.close()


async def test_closing_a_child_that_never_read_a_message_tells_its_sender(tmp_path: Path, transport: str) -> None:
    """The kernel took the message over, so it owes the sender a word when the child is closed unread."""
    from plyngent.kernel.model import Note
    from tests.stories.driver import Story

    held = Held(text("first"))
    waiting = asyncio.Event()

    async def close_while_held(_request: Request) -> Reply:
        _ = await waiting.wait()
        return calling("subagent_close", {"number": 1})

    model = _TwoSided(
        "inspect notes",
        waiting=waiting,
        parent=[
            calling("subagent_open", {"intention": "inspect", "prompt": "inspect notes"}),
            calling("subagent_send", {"number": 1, "prompt": "also check the logs", "intention": "extend"}),
            close_while_held,
            text("closed it"),
        ],
        child=[held],
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("inspect the notes")
        await story.until("closed it")
        notes = [m.text for m in model.by_parent[-1].messages if isinstance(m, Note)]
        assert any("closed without reading your message" in line for line in notes), notes
    finally:
        await story.close()


async def test_a_failure_answers_everyone_whose_message_the_child_took_up(tmp_path: Path, transport: str) -> None:
    """A turn can carry a message from a sibling, and both senders hear that it did not finish."""
    from plyngent.kernel.model import Note
    from tests.stories.driver import Story

    asking = "count the files in the workspace root"
    working = "inspect the notes"
    held = Held(text("first"))
    waiting = asyncio.Event()

    def crash(_request: Request) -> Reply:
        raise RuntimeError("private detail")

    async def ask(_request: Request) -> Reply:
        _ = await waiting.wait()
        return calling("subagent_send", {"number": 2, "prompt": "check the logs too", "intention": "ask"})

    def release(_request: Request) -> Reply:
        held.ready.set()
        return calling("subagent_status", {"numbers": [2], "wait": 3})

    model = _TwoSided(
        (asking, working),
        waiting=waiting,
        parent=[
            calling("subagent_open", {"intention": "count", "prompt": asking}),
            calling("subagent_open", {"intention": "inspect", "prompt": working}),
            calling("subagent_status", {"numbers": [1], "wait": 3}),
            release,
            calling("subagent_send", {"number": 1, "prompt": "what happened?", "intention": "ask"}),
            calling("subagent_status", {"numbers": [1], "wait": 3}),
            text("received"),
        ],
        child={
            asking: [
                ask,
                text("asked my sibling"),
                text("the child failed"),
            ],
            working: [held, crash],
        },
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("have a look")
        await story.until("received")
        asked = [r for who, r in model.asked if who == asking]
        assert len(asked) == 3
        notes = [m.text for m in asked[-1].messages if isinstance(m, Note)]
        assert any("Subagent 2 failed while handling your message" in line for line in notes), notes
    finally:
        await story.close()


async def test_a_child_sees_the_group_it_belongs_to_and_marks_itself(tmp_path: Path, transport: str) -> None:
    """A member reads the group's numbers, which are its owner's numbers, and finds itself among them."""
    from tests.stories.driver import Story

    counting = "count the files in the workspace root"
    reading = "read the notes"
    model = _TwoSided(
        (counting, reading),
        parent=[
            calling("subagent_open", {"intention": "count", "prompt": counting}),
            calling("subagent_open", {"intention": "read", "prompt": reading}),
            calling("subagent_status", {"numbers": [1], "wait": 5}),
            text("done"),
        ],
        child={
            counting: [calling("subagent_list", {}), text("I can see my siblings")],
            reading: [calling("subagent_list", {})],
        },
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("look at the workspace")
        await story.until("done")
        seen = [r.messages[-1].text for r in model.by_child if r.messages[-1].text.startswith("Subagents:")]
        assert seen, [r.messages[-1].text for r in model.by_child]
        assert any("(you)" in one for one in seen), seen
        assert all("1  running" in one or "1  completed" in one for one in seen), seen
    finally:
        await story.close()


async def test_a_full_host_returns_the_place_and_allows_a_retry(tmp_path: Path, transport: str) -> None:
    from plyngent.kernel.turn import Turn
    from tests.stories.driver import Story

    held = Held(text("ready"))

    def release(_request: Request) -> Reply:
        held.ready.set()
        return calling("subagent_status", {"numbers": [1], "wait": 3})

    retry = calling("subagent_open", {"intention": "second", "prompt": "second task"})
    model = _TwoSided(
        ("first task", "second task"),
        parent=[
            calling("subagent_open", {"intention": "first", "prompt": "first task"}),
            retry,
            release,
            retry,
            calling("subagent_status", {"numbers": [3], "wait": 3}),
            text("retried"),
        ],
        child={"first task": [held], "second task": [text("finished")]},
    )
    story = await Story.start(
        tmp_path / "workspace", transport=transport, model=model, turn=Turn(running=2), journal=tmp_path / "journal.db"
    )
    try:
        await story.require("subagent")
        await story.type("try twice")
        await story.until("retried")
        answers = [r.messages[-1].text for r in model.by_parent]
        assert "Wait for a running turn" in answers[2]
        assert "1/4 open, 1 used" in answers[3]
        assert "2/4 open, 2 used" in answers[5] and "3  completed" in answers[5]
    finally:
        await story.close()


async def test_four_members_can_work_while_the_owner_is_running(tmp_path: Path, transport: str) -> None:
    from tests.stories.driver import Story

    tasks = tuple(f"task {n}" for n in range(4))
    barrier = asyncio.Barrier(5)

    async def arrive(_request: Request) -> Reply:
        _ = await barrier.wait()
        return text("finished")

    async def check(_request: Request) -> Reply:
        _ = await barrier.wait()
        return calling("subagent_list", {})

    model = _TwoSided(
        tasks,
        parent=[
            *(calling("subagent_open", {"intention": task, "prompt": task}) for task in tasks),
            check,
            text("all arrived"),
        ],
        child={task: [arrive] for task in tasks},
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("work together")
        await story.until("all arrived")
        assert "4/4 open, 4 used" in model.by_parent[-1].messages[-1].text
    finally:
        await story.close()


async def test_restart_keeps_child_numbers_and_starts_a_fresh_count(tmp_path: Path, transport: str) -> None:
    from tests.stories.driver import Story

    for n in (1, 2):
        task = f"inspect {n}"
        model = _TwoSided(
            task,
            parent=[
                calling("subagent_list", {}),
                calling("subagent_open", {"intention": "inspect", "prompt": task}),
                calling("subagent_status", {"numbers": [n], "wait": 3}),
                calling("subagent_read", {"number": 1}),
                text(f"done {n}"),
            ],
            child=[text(f"evidence {n}")],
        )
        story = await Story.start(
            tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db"
        )
        try:
            await story.require("subagent")
            await story.type(f"investigation {n}")
            await story.until(f"done {n}")
            answers = [r.messages[-1].text for r in model.by_parent]
            assert "0/4 open, 0 used" in answers[1]
            assert "1/4 open, 1 used" in answers[3] and f"{n}  completed" in answers[3]
            assert "evidence 1" in answers[4]
            if n == 2:
                assert "Last turn: completed" in answers[4]
        finally:
            await story.close()


async def test_restart_continues_delivery_ids_instead_of_repeating_them(tmp_path: Path, transport: str) -> None:
    """An id names one message for good, so a restarted kernel must not hand the same one out twice."""
    from plyngent.kernel.model import Note
    from tests.stories.driver import Story

    task = "inspect"
    first = _TwoSided(
        task,
        parent=[
            calling("subagent_open", {"intention": "inspect", "prompt": task}),
            calling("subagent_send", {"number": 1, "prompt": "again", "intention": "extend"}),
            calling("subagent_status", {"numbers": [1], "wait": 3}),
            text("first run"),
        ],
        child=[text("ready"), text("again")],
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=first, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("start")
        await story.until("first run")
        assert any("Delivery m2 from" in m.text for r in first.by_child for m in r.messages)
    finally:
        await story.close()

    second = _TwoSided(
        "inspect",
        parent=[
            calling("subagent_open", {"intention": "inspect", "prompt": task}),
            calling("subagent_send", {"number": 2, "prompt": "again", "intention": "extend"}),
            calling("subagent_status", {"numbers": [2], "wait": 3}),
            text("second run"),
        ],
        child={"inspect": [text("ready"), text("again")]},
    )
    story = await Story.start(
        tmp_path / "workspace", transport=transport, model=second, journal=tmp_path / "journal.db"
    )
    try:
        await story.require("subagent")
        await story.type("start again")
        await story.until("second run")
        notes = [m.text for r in second.by_child for m in r.messages if isinstance(m, Note)]
        assert any("Delivery m3 from" in line for line in notes), notes
        assert any("Delivery m4 from" in line for line in notes), notes
        assert not any("Delivery m1 from" in line or "Delivery m2 from" in line for line in notes), notes
        said = [m.text for request in second.by_parent for m in request.messages if isinstance(m, Note)]
        assert not any("was taken up by a kernel" in line for line in said), "an answered message is not owed"
        listing = next(
            r.messages[-1].text for r in reversed(second.by_parent) if r.messages[-1].text.startswith("Subagents:")
        )
        assert "2  completed" in listing and "1/4 open, 1 used" in listing, listing
    finally:
        await story.close()


async def test_two_sends_in_one_round_leave_the_higher_delivery_count(tmp_path: Path, transport: str) -> None:
    """The count is written by whoever finishes last, so it has to be a maximum and not a value."""
    from plyngent.kernel.model import Note
    from tests.stories.driver import Story

    tasks = ("inspect one", "inspect two")
    parent = [
        *(calling("subagent_open", {"intention": task, "prompt": task}) for task in tasks),
        calling("subagent_send", {"number": 1, "prompt": "again one", "intention": "extend"}),
        calling("subagent_send", {"number": 2, "prompt": "again two", "intention": "extend"}),
        calling("subagent_status", {"numbers": [1, 2], "wait": 3}),
        text("first run"),
    ]
    first = _TwoSided(
        tasks, parent=parent, child={"inspect one": [text("a"), text("b")], "inspect two": [text("c"), text("d")]}
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=first, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("start")
        await story.until("first run")
    finally:
        await story.close()

    again = _TwoSided(
        "inspect one",
        parent=[
            calling("subagent_open", {"intention": "inspect one", "prompt": "inspect one"}),
            calling("subagent_status", {"numbers": [3], "wait": 3}),
            text("second run"),
        ],
        child=[text("ready")],
    )
    story = await Story.start(tmp_path / "workspace", transport=transport, model=again, journal=tmp_path / "journal.db")
    try:
        await story.require("subagent")
        await story.type("start again")
        await story.until("second run")
        notes = [m.text for r in again.by_child for m in r.messages if isinstance(m, Note)]
        assert any("Delivery m5 from" in line for line in notes), notes
        assert not any("Delivery m4 from" in line for line in notes), notes
    finally:
        await story.close()


async def test_a_message_a_dead_kernel_took_up_is_reported_once(tmp_path: Path, transport: str) -> None:
    """A message the kernel promised to deliver is owed an outcome, even when the process died holding it."""
    from plyngent.kernel.journal import SqliteTrail
    from plyngent.kernel.model import Note
    from plyngent.kernel.trail import StateChange
    from tests.stories.driver import Story

    trail = SqliteTrail(tmp_path / "journal.db")
    await trail.open()
    try:
        _ = await trail.append("main", StateChange(key="delivery:m9", value='"someone"'))
    finally:
        await trail.close()

    for round_number in (1, 2):
        model = _TwoSided("look", parent=[text(f"read {round_number}")], child={})
        story = await Story.start(
            tmp_path / "workspace", transport=transport, model=model, journal=tmp_path / "journal.db"
        )
        try:
            await story.require("subagent")
            await story.type("what happened")
            await story.until(f"read {round_number}")
            notes = [m.text for m in model.by_parent[0].messages if isinstance(m, Note)]
            assert sum(line.count("Delivery m9 was interrupted") for line in notes) == 1, notes
        finally:
            await story.close()


def _read_snapshot(request: Request) -> Reply:
    result = request.messages[-1]
    assert isinstance(result, Result)
    return calling("read", {"document_id": result.documents[0]})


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
