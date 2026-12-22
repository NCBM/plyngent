"""What a batch is: the paths each call holds, what that lets run at once, and what order it answers in.

A batch orders the calls of one answer by what they do to a path, and a lock keeps two of them off it at
once — both read the same answer, so "which paths" and "doing what to them" have to be one thing here. What the graph
decides is asserted through handlers that wait for each other: a batch that
serialized calls it could have overlapped cannot pass without hanging.

The versions a call leaves are the other half, and what a person can see of them is a story: that a
change is shown, that the model is told nothing, that a read is not a version, that a rollback puts back
what the last call left. What stays here is what no story can see from outside — which role a path was
held under, that a refused path does not take its siblings with it, and that a version is taken inside
the call's own lock.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import pytest

from plyngent.kernel.cancel import CancelToken
from plyngent.kernel.catalog import ToolCatalog, ToolTable
from plyngent.kernel.env import Env
from plyngent.kernel.events import NoSink
from plyngent.kernel.executor import ToolExecutor, _fix, _paths
from plyngent.kernel.failure import Failure, Retry
from plyngent.kernel.history import History, HistoryLimits
from plyngent.kernel.listing import walk
from plyngent.kernel.lm.route import Route, Routes
from plyngent.kernel.locks import Locks
from plyngent.kernel.model import Call
from plyngent.kernel.paths import key
from plyngent.kernel.process import Execution, FromFile
from plyngent.kernel.redact import MARK
from plyngent.kernel.render import render
from plyngent.kernel.session import Plan, TurnCtx
from plyngent.kernel.toolresult import Effects, Status, Text, ToolResult
from plyngent.kernel.tools import fs
from plyngent.kernel.tools.process.execution import ExecuteArgs
from plyngent.kernel.toolspec import Group, Mutation, Posture, Res, Role, ToolArgs, ToolSpec
from plyngent.kernel.trail import Effect
from plyngent.kernel.workspace import Workspace
from plyngent.wire.ask import AskSite, Confirmation, Severity, unanswered
from plyngent.wire.event import TurnKind
from tests import repositories

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from plyngent.kernel.access import AccessMode
    from plyngent.kernel.cancel import Scope, Segments
    from plyngent.kernel.session import TurnCtx
    from plyngent.wire.ask import AnyAnswer, AnyAsk

    type Run = Callable[[Env, object], Awaitable[ToolResult]]


@dataclass(frozen=True)
class _Row:
    """What a journal answers with: an id these tests read."""

    id: str


@dataclass
class _Trail:
    """A journal that keeps what was written, so a test can say which row a call left."""

    rows: list[object] = field(default_factory=list)
    debug_path: Path | None = None

    async def append(self, session: str, payload: object, *, begin_after: str | None = None, turn: int = 0) -> _Row:
        _ = (session, begin_after, turn)
        self.rows.append(payload)
        return _Row(str(len(self.rows)))


@dataclass(frozen=True)
class _Host:
    """The parts of a host a call reaches: the workspace it resolves through, its locks, its human."""

    workspace: Workspace
    locks: Locks = field(default_factory=Locks)
    human: NoSink = field(default_factory=NoSink)
    history: History | None = None
    """Where versions are kept. Most of these tests have none: a store is only reached for by a call
    that changed a path, and only one test here changes one on purpose.
    """
    trail: _Trail = field(default_factory=_Trail)
    """The journal, as these tests see it: the payload of every row, in the order it was written."""
    routes: Routes = field(default_factory=Routes)
    """The credentials this kernel was started with. None, in most of these: a test of the scheduler holds
    no route, and a redaction over no route is the identity.
    """


@dataclass(frozen=True)
class _Session:
    """The three things a call reads off its session: which conversation it belongs to, what it has
    been shown, and which paths outside the workspace it was allowed.

    ``fs`` is shown because that is the group these tests put their own tools in: a view hides what a
    session was never shown, and a test of the scheduler is not a test of the disclosure. No
    grants, because a test of the scheduler is not a test of the grant table either.
    """

    session_id: str = "s1"
    disclosed: frozenset[str] = frozenset({"fs"})
    grants: dict[Path, AccessMode] = field(default_factory=dict)
    plan: Plan = field(default_factory=Plan)


@dataclass
class _Recording:
    """Who answers a question in these tests: it keeps what it was asked, and answers the way nobody does."""

    asked: list[AnyAsk] = field(default_factory=list)

    async def put(self, question: AnyAsk, *, site: AskSite | None = None) -> AnyAnswer:
        _ = site
        self.asked.append(question)
        return unanswered(question)


@dataclass(frozen=True)
class _Ctx:
    """One turn's address, and the host it works through."""

    host: _Host
    session: _Session = field(default_factory=_Session)
    turn_id: int = 1
    kind: TurnKind = TurnKind.CHAT
    whole: bool = False
    """Whether the round this stands for sent the program's whole table; the refusals read it."""
    asker: _Recording = field(default_factory=_Recording)

    def scope(self, *segments: str) -> Scope:
        return CancelToken().at("1", "r0", *segments)

    def site(self, *segments: str) -> AskSite:
        return AskSite(session=self.session.session_id, turn=self.turn_id, scope="/".join(("1", "r0", *segments)))

    effect = TurnCtx.effect
    """The row a call leaves, as the turn itself assembles it: what a step writes is not a second copy."""
    ask = TurnCtx.ask
    """A question, as the turn puts it: the same two readers a real kernel's question has."""


def _ctx(root: Path, *, history: object = None, routes: Routes | None = None, trail: _Trail | None = None) -> TurnCtx:
    return cast(
        "TurnCtx",
        cast(
            "object",
            _Ctx(_Host(Workspace(root), history=history, routes=routes or Routes(), trail=trail or _Trail())),
        ),
    )


# -- the paths a call holds ------------------------------------------------------------


def test_a_call_holds_what_it_resolved_with_the_role_it_declared(tmp_path) -> None:
    copy = ToolCatalog().get("copy_path")
    assert copy is not None

    held, refused = _paths(_ctx(tmp_path), copy, fs.CopyArgs(src="a.txt", dst="b.txt"))

    assert [(item.role, key(item.path)) for item in held] == [
        (Role.READ, key(tmp_path / "a.txt")),
        (Role.WRITE, key(tmp_path / "b.txt")),
    ], "both paths, each with what the call does to it"
    assert not refused


def test_a_command_holds_the_files_its_tree_names(tmp_path) -> None:
    """``roles`` names one field and a tree has none, so ``execute`` walks its own: the two files the gate
    resolves for a node — the input it reads and where a redirect writes.

    The order is the order the model wrote them, because that is the order the graph reads: a batch that
    could not see these would let a call read a file another call was still writing.
    """
    execute = ToolCatalog().get("execute")
    assert execute is not None
    args = ExecuteArgs(
        steps=[
            Execution(argv=["echo", "hi"], pipe="out.txt"),
            Execution(argv=["cat"], stdin=FromFile(path="in.txt"), cwd="sub"),
        ]
    )

    held, refused = _paths(_ctx(tmp_path), execute, args)

    assert [(item.role, key(item.path)) for item in held] == [
        (Role.WRITE, key(tmp_path / "out.txt")),
        (Role.READ, key(tmp_path / "in.txt")),
    ], "each node's files, and nothing about the directory it runs in"
    assert not refused


def test_a_refused_path_does_not_take_the_others_with_it(tmp_path) -> None:
    copy = ToolCatalog().get("copy_path")
    assert copy is not None

    held, refused = _paths(_ctx(tmp_path), copy, fs.CopyArgs(src="a.txt", dst="../elsewhere/b.txt"))

    assert [(item.role, key(item.path)) for item in held] == [(Role.READ, key(tmp_path / "a.txt"))], (
        "the path that resolved is still held: the call will read it before it refuses the other"
    )
    assert refused, "and the one the workspace will not resolve is reported, not dropped"


# -- the calls an answer lets overlap --------------------------------------------------


class _PathArgs(ToolArgs, kw_only=True):
    """One path, read: the smallest declaration that still puts a call in the file graph."""

    path: str = ""


class _CommandArgs(ToolArgs, kw_only=True):
    """A tool that may run a program, and therefore has to say why it was called (``Res.EXEC``)."""

    path: str = ""
    intention: str = ""


def _holding(name: str, run: Run) -> ToolSpec:
    """A tool that reads one path, so a batch has to put it in the graph."""
    return ToolSpec(name=name, group=Group.FS, args=_PathArgs, run=run, uses=Res.PATHS, roles={"path": Role.READ})


def _asked(address: str, tool: str, path: str) -> tuple[Segments, Call]:
    """One call as a turn hands it over: its address, and what the model asked for."""
    return (address,), Call(id=address, tool=tool, arguments=json.dumps({"path": path}))


async def test_a_call_nobody_could_be_asked_about_is_that_calls_failure(tmp_path) -> None:
    """The approval table is the client's half of a question, and a client that cannot answer is a call
    that did not run — not a turn that dies with the name of nothing.

    The answer says which call it was waiting on and that nothing about the arguments was wrong, and the
    traceback goes in the debug store: a bug here is worth finding, and the turn being over is the one
    place a stack cannot be printed.
    """

    class _Broken(_Session):
        """A session whose approval table is a fault, which is what a client going wrong looks like here."""

        class approvals:  # noqa: N801 — the name the executor reads off a session
            @staticmethod
            def needs(*_: object, **__: object) -> bool:
                raise RuntimeError("the approval table went away")

    async def writing(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        return ToolResult.ok("wrote")

    async def reading(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        return ToolResult.ok("read it")

    store = tmp_path / "debug.db"
    context = cast(
        "TurnCtx",
        cast(
            "object",
            _Ctx(
                _Host(Workspace(tmp_path), trail=_Trail(debug_path=store)),
                session=_Broken(),
            ),
        ),
    )
    spec = ToolSpec(
        name="write",
        group=Group.FS,
        args=_PathArgs,
        run=writing,
        uses=Res.PATHS,
        mutates=Mutation.WORKSPACE,
        roles={"path": Role.WRITE},
    )
    executor = ToolExecutor(ToolTable(ToolCatalog([spec, _holding("read", reading)])))

    results = await executor.batch(context, [_asked("tool-1", "write", "a.txt"), _asked("tool-2", "read", "b.txt")])

    assert [one.status for one in results] == [Status.FAILED, Status.OK], "the call beside it still ran"
    assert results[0].failure is Failure.BUSY, "nothing about the arguments was wrong: asking again is the answer"
    assert "write was not put to anybody: RuntimeError: the approval table went away" in results[0].summary

    with sqlite3.connect(store) as db:
        rows = db.execute("select kind, message, traceback from fault").fetchall()
    assert [(kind, message) for kind, message, _ in rows] == [("RuntimeError", "the approval table went away")]
    assert "Traceback (most recent call last)" in rows[0][2]


async def test_a_tool_that_raises_is_that_calls_failure_and_not_a_dead_turn(tmp_path) -> None:
    """A handler is this program's code and somebody else's program behind it, and either can raise.

    An exception out of here used to take the turn down with it: the model never heard of the call, and a
    person got one word about a turn that failed. What it reads now is the call's own failure, with the
    exception's words in it.
    """

    async def burst(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        raise RuntimeError("the provider went away")

    async def calm(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        return ToolResult.ok("read it")

    executor = ToolExecutor(ToolTable(ToolCatalog([_holding("burst", burst), _holding("calm", calm)])))

    results = await executor.batch(
        _ctx(tmp_path), [_asked("tool-1", "burst", "a.txt"), _asked("tool-2", "calm", "b.txt")]
    )

    assert [one.status for one in results] == [Status.FAILED, Status.OK], "the call beside it still ran"
    assert results[0].failure is Failure.TOOL, "a tool that raised is a tool that failed"
    assert "RuntimeError: the provider went away" in results[0].summary, "and it says what it raised"


async def test_two_calls_that_read_different_files_are_in_their_handlers_together(tmp_path) -> None:
    """Each handler waits for the other, so this passes only if the batch ran both at the same time."""
    mine, theirs = asyncio.Event(), asyncio.Event()

    async def first(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        mine.set()
        await asyncio.wait_for(theirs.wait(), timeout=1.0)
        return ToolResult.ok("first")

    async def second(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        theirs.set()
        await asyncio.wait_for(mine.wait(), timeout=1.0)
        return ToolResult.ok("second")

    executor = ToolExecutor(ToolTable(ToolCatalog([_holding("first", first), _holding("second", second)])))

    results = await executor.batch(
        _ctx(tmp_path), [_asked("tool-1", "first", "a.txt"), _asked("tool-2", "second", "b.txt")]
    )

    assert [result.summary for result in results] == ["first", "second"]


async def test_an_answer_is_written_in_the_order_the_model_asked(tmp_path) -> None:
    """The second call finishes first, and the answer is still in the model's order: the history is a function
    of the answer."""
    done = asyncio.Event()

    async def slow(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        await asyncio.wait_for(done.wait(), timeout=1.0)
        return ToolResult.ok("slow")

    async def quick(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        done.set()
        return ToolResult.ok("quick")

    executor = ToolExecutor(ToolTable(ToolCatalog([_holding("slow", slow), _holding("quick", quick)])))

    results = await executor.batch(
        _ctx(tmp_path), [_asked("tool-1", "slow", "a.txt"), _asked("tool-2", "quick", "b.txt")]
    )

    assert [result.summary for result in results] == ["slow", "quick"], "the model's order, not the finish order"


async def test_a_read_waits_for_a_write_the_answer_asked_for_first(tmp_path) -> None:
    seen: list[str] = []

    async def write(env: Env, args: object) -> ToolResult:
        _ = args
        (env.workspace.root / "notes.txt").write_bytes(b"hi")
        seen.append("wrote")
        return ToolResult.ok("wrote")

    async def read(env: Env, args: object) -> ToolResult:
        _ = args
        seen.append((env.workspace.root / "notes.txt").read_text(encoding="utf-8"))
        return ToolResult.ok("read")

    writing = ToolSpec(
        name="write", group=Group.FS, args=_PathArgs, run=write, uses=Res.PATHS, roles={"path": Role.WRITE}
    )
    reading = ToolSpec(name="read", group=Group.FS, args=_PathArgs, run=read, uses=Res.PATHS, roles={"path": Role.READ})
    executor = ToolExecutor(ToolTable(ToolCatalog([writing, reading])))

    results = await executor.batch(
        _ctx(tmp_path), [_asked("tool-1", "write", "notes.txt"), _asked("tool-2", "read", "notes.txt")]
    )

    assert seen == ["wrote", "hi"], "the read ran after the write, and saw what it wrote"
    assert [result.summary for result in results] == ["wrote", "read"]


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
async def test_what_a_write_left_is_kept_as_one_version(tmp_path) -> None:
    """The version is taken inside the call's own lock, and the result carries the id it was kept under.

    Taken inside because the lock is the only promise that the bytes being hashed are still the ones this
    call left: released first, the next call in the same answer may already have written over them, and a
    version would then hold a state that no call ever produced.
    """

    async def write(env: Env, args: object) -> ToolResult:
        leaf = env.workspace.root / "notes.txt"
        leaf.write_bytes(b"hi\n")
        _ = args
        return ToolResult.ok("wrote", effects=Effects(changed=(leaf,)))

    spec = ToolSpec(name="write", group=Group.FS, args=_PathArgs, run=write, uses=Res.PATHS, roles={"path": Role.WRITE})
    store = History(tmp_path, tmp_path.parent / f"{tmp_path.name}-history.git")
    executor = ToolExecutor(ToolTable(ToolCatalog([spec])))

    results = await executor.batch(_ctx(tmp_path, history=store), [_asked("tool-1", "write", "notes.txt")])

    revision = results[0].effects.revision
    assert revision, "a call that changed a path is a version"
    assert await store.blob(revision, "notes.txt") == b"hi\n", "and the store holds what the call left"


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
async def test_a_program_that_cannot_say_what_it_wrote_is_swept(tmp_path) -> None:
    """A command's argv names no files, so the tree is the witness: what it wrote is found by comparing."""

    async def ran(env: Env, args: object) -> ToolResult:
        _ = args
        (env.workspace.root / "built.txt").write_bytes(b"made by a program\n")
        return ToolResult.ok("ran", effects=Effects(external=("ran: make",)))

    spec = ToolSpec(
        name="execute",
        group=Group.PROCESS,
        args=_CommandArgs,
        run=ran,
        uses=Res.EXEC | Res.PATHS,
        mutates=Mutation.WORKSPACE,
        posture=Posture.AUTO,
    )
    store = History(tmp_path, tmp_path.parent / f"{tmp_path.name}-history.git")
    executor = ToolExecutor(ToolTable(ToolCatalog([spec])))
    asked = (("tool-1",), Call(id="tool-1", tool="execute", arguments=json.dumps({"path": "x", "intention": "build"})))

    results = await executor.batch(_ctx(tmp_path, history=store), [asked])

    revision = results[0].effects.revision
    assert revision, (results[0],)
    assert await store.blob(revision, "built.txt") == b"made by a program\n"


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
async def test_what_somebody_else_wrote_before_a_round_is_not_blamed_on_its_call(tmp_path) -> None:
    """A tree can be written between two runs of this program, and the first sweep must not claim it.

    A sweep compares the tree with the version in force, so without a baseline the first mutating call
    after a restart would report every change an editor, a formatter or another program had made in the
    meantime — and the version it wrote would say this call did all of it. The baseline is taken at the
    round's head, so the row a person reads answers for the call and nothing else.
    """
    _ = (tmp_path / "stale.txt").write_bytes(b"written while nobody was running\n")
    _ = (tmp_path / "touched.txt").write_bytes(b"also not this call's\n")

    async def ran(env: Env, args: object) -> ToolResult:
        _ = args
        (env.workspace.root / "built.txt").write_bytes(b"made by the call\n")
        return ToolResult.ok("ran", effects=Effects(external=("ran: make",)))

    spec = ToolSpec(
        name="execute",
        group=Group.PROCESS,
        args=_CommandArgs,
        run=ran,
        uses=Res.EXEC | Res.PATHS,
        mutates=Mutation.WORKSPACE,
        posture=Posture.AUTO,
    )
    store = History(tmp_path, tmp_path.parent / f"{tmp_path.name}-history.git")
    executor = ToolExecutor(ToolTable(ToolCatalog([spec])))
    ctx = _ctx(tmp_path, history=store)
    asked = (("tool-1",), Call(id="tool-1", tool="execute", arguments=json.dumps({"path": "x", "intention": "build"})))

    _ = await executor.baselined(ctx, scope=ctx.scope("baseline"))
    results = await executor.batch(ctx, [asked])

    revision = results[0].effects.revision
    assert revision, (results[0],)
    assert await store.changed(revision) == ("built.txt",), (
        "the version this call wrote holds what the call left, and not what was already there"
    )


async def test_a_step_of_a_plan_is_one_call_that_asks_nothing_and_leaves_its_own_row(tmp_path) -> None:
    """A program's step goes through the same envelope a round's call does, under the plan's own name.

    Two things differ. The plan's question already allowed this call, so nothing is put to a person here —
    a question would be answered by nobody in this test, and a refusal is what that means. And the row is
    a root of its own, because a step leaves no result in the history for it to sit below.
    """
    ran: list[str] = []

    async def write(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        ran.append("wrote")
        return ToolResult.ok("wrote it", effects=Effects(changed=("notes.txt",)))

    spec = ToolSpec(
        name="write",
        group=Group.FS,
        args=_PathArgs,
        run=write,
        uses=Res.PATHS,
        mutates=Mutation.WORKSPACE,
        roles={"path": Role.WRITE},
    )
    executor = ToolExecutor(ToolTable(ToolCatalog([spec])))
    ctx = _ctx(tmp_path)

    result = await executor.one(ctx, "write", json.dumps({"path": "notes.txt"}), segments=("tool-3", "s1"))

    assert result.status is Status.OK, "the call ran: a question here would have been answered by nobody"
    assert ran == ["wrote"]
    trail = cast("_Trail", cast("object", ctx.host.trail))
    (row,) = [one for one in trail.rows if isinstance(one, Effect)]
    assert (row.call, row.tool, row.changed) == ("tool-3/s1", "write", ("notes.txt",)), (
        "the row names the step the plan named, and says it on its own"
    )


async def test_a_program_cannot_write_around_the_mode(tmp_path) -> None:
    """A step of a program does not ask, so under plan mode it is refused before it runs.

    The program's own question covered every step, and under plan mode there was no program-wide yes to
    cover one: a step that would write is refused, and the sentence says where the call can go instead.
    """
    ran: list[str] = []

    async def write(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        ran.append("wrote")
        return ToolResult.ok("wrote it")

    spec = ToolSpec(
        name="write",
        group=Group.FS,
        args=_PathArgs,
        run=write,
        uses=Res.PATHS,
        mutates=Mutation.WORKSPACE,
        roles={"path": Role.WRITE},
    )
    executor = ToolExecutor(ToolTable(ToolCatalog([spec])))
    asking = _Ctx(_Host(Workspace(tmp_path)), session=_Session(plan=Plan(on=True)))
    ctx = cast("TurnCtx", cast("object", asking))

    result = await executor.one(ctx, "write", json.dumps({"path": "notes.txt"}), segments=("tool-3", "s1"))

    assert ran == [], "the write never happened"
    assert (result.status, result.retry) == (Status.REFUSED, Retry.NEVER), "and it is not worth trying again"
    assert "plan mode" in result.summary and "make the call in the round" in result.summary, (
        "the mode is named, and so is the one place the call can go"
    )


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
async def test_a_sweep_keeps_files_after_an_oversized_file(tmp_path) -> None:
    limits = HistoryLimits(max_file_bytes=3, max_sweep_bytes=3)
    store = History(tmp_path, tmp_path.parent / f"{tmp_path.name}-history.git", limits=limits)
    executor = ToolExecutor(ToolTable(ToolCatalog([])))
    ctx = _ctx(tmp_path, history=store)
    scope = ctx.scope("baseline")
    first = tmp_path / "a"
    first.write_bytes(b"old")
    _ = await store.record([first], scope=scope)
    first.write_bytes(b"large")
    (tmp_path / "b").write_bytes(b"large")
    (tmp_path / "c").write_bytes(b"new")
    assert await executor.baselined(ctx, scope=scope)
    head = await store.head(scope=scope)
    assert await store.changed(head) == ("c",)
    assert await store.blob(head, "a") == b"old"


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
async def test_a_sweep_at_exactly_every_bound_keeps_a_version(tmp_path) -> None:
    limits = HistoryLimits(max_files=2, max_file_bytes=5, max_sweep_bytes=10)
    store = History(tmp_path, tmp_path.parent / f"{tmp_path.name}-history.git", limits=limits)
    executor = ToolExecutor(ToolTable(ToolCatalog([])))
    ctx = _ctx(tmp_path, history=store)
    scope = ctx.scope("baseline")
    for name in ("a", "b"):
        (tmp_path / name).write_bytes(b"12345")
    assert await executor.baselined(ctx, scope=scope)
    head = await store.head(scope=scope)
    assert await store.changed(head) == ("a", "b"), "each limit is a ceiling and not one below it"


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
async def test_a_delegating_call_does_not_sweep_what_its_steps_already_kept(tmp_path, monkeypatch) -> None:
    async def write(env: Env, args: object) -> ToolResult:
        _ = args
        leaf = env.workspace.root / "notes.txt"
        leaf.write_bytes(b"hi\n")
        return ToolResult.ok("wrote", effects=Effects(changed=(leaf,)))

    inner = ToolSpec(
        name="write",
        group=Group.FS,
        args=_PathArgs,
        run=write,
        uses=Res.PATHS,
        mutates=Mutation.WORKSPACE,
        roles={"path": Role.WRITE},
    )

    async def program(env: Env, args: object) -> ToolResult:
        _ = args
        assert (await env.dispatch("write", json.dumps({"path": "notes.txt"}), step=1)).ok
        return ToolResult.ok("printed it")

    outer = ToolSpec(
        name="program",
        group=Group.FS,
        args=_Word,
        run=program,
        uses=Res.TOOLS,
        mutates=Mutation.WORKSPACE,
        delegates=True,
    )

    def swept(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("the delegated call swept what its step had already kept")

    monkeypatch.setattr("plyngent.kernel.executor.walk", swept)
    store = History(tmp_path, tmp_path.parent / f"{tmp_path.name}-history.git")
    executor = ToolExecutor(ToolTable(ToolCatalog([inner, outer])))
    ctx = _ctx(tmp_path, history=store)

    result = await executor.one(ctx, "program", json.dumps({"note": "x"}), segments=("tool-1",))

    assert result.ok
    assert result.effects.revision == "", "the call itself changed nothing, so it names no version"
    head = await store.head(scope=ctx.scope())
    assert await store.blob(head, "notes.txt") == b"hi\n", "the step's own version is what the store holds"


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
async def test_a_delegating_call_still_sweeps_when_a_step_left_no_version(tmp_path, monkeypatch) -> None:
    async def nothing(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        return ToolResult.of(Failure.LIMIT, "stopped")

    inner = ToolSpec(
        name="write",
        group=Group.FS,
        args=_PathArgs,
        run=nothing,
        uses=Res.PATHS,
        mutates=Mutation.WORKSPACE,
        roles={"path": Role.WRITE},
    )

    async def program(env: Env, args: object) -> ToolResult:
        _ = args
        _ = await env.dispatch("write", json.dumps({"path": "notes.txt"}), step=1)
        return ToolResult.ok("printed it")

    outer = ToolSpec(
        name="program",
        group=Group.FS,
        args=_Word,
        run=program,
        uses=Res.TOOLS,
        mutates=Mutation.WORKSPACE,
        delegates=True,
    )

    calls: list[str] = []

    def counted(*args: object, **kwargs: object) -> object:
        calls.append("walk")
        return walk(*args, **kwargs)

    monkeypatch.setattr("plyngent.kernel.executor.walk", counted)
    store = History(tmp_path, tmp_path.parent / f"{tmp_path.name}-history.git")
    executor = ToolExecutor(ToolTable(ToolCatalog([inner, outer])))
    ctx = _ctx(tmp_path, history=store)
    (tmp_path / "notes.txt").write_bytes(b"keep\n")
    _ = await store.record([tmp_path / "notes.txt"], scope=ctx.scope())

    result = await executor.one(ctx, "program", json.dumps({"note": "x"}), segments=("tool-1",))

    assert result.ok
    assert len(calls) == 2, "one sweep behind the step that kept nothing, and one behind its caller"


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
async def test_auto_sweep_can_be_turned_off_without_stopping_explicit_versions(tmp_path, monkeypatch) -> None:
    async def ran(env: Env, args: object) -> ToolResult:
        _ = args
        (env.workspace.root / "built.txt").write_bytes(b"made by a program\n")
        return ToolResult.ok("ran", effects=Effects(external=("ran: make",)))

    async def write(env: Env, args: object) -> ToolResult:
        _ = args
        leaf = env.workspace.root / "notes.txt"
        leaf.write_bytes(b"hi\n")
        return ToolResult.ok("wrote", effects=Effects(changed=(leaf,)))

    execute = ToolSpec(
        name="execute",
        group=Group.PROCESS,
        args=_CommandArgs,
        run=ran,
        uses=Res.EXEC | Res.PATHS,
        mutates=Mutation.WORKSPACE,
        posture=Posture.AUTO,
    )
    writing = ToolSpec(
        name="write",
        group=Group.FS,
        args=_PathArgs,
        run=write,
        uses=Res.PATHS,
        mutates=Mutation.WORKSPACE,
        roles={"path": Role.WRITE},
        posture=Posture.AUTO,
    )

    def swept(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("auto sweep is off, and nothing here asked for one")

    monkeypatch.setattr("plyngent.kernel.executor.walk", swept)
    store = History(tmp_path, tmp_path.parent / f"{tmp_path.name}-history.git", limits=HistoryLimits(auto_sweep=False))
    executor = ToolExecutor(ToolTable(ToolCatalog([execute, writing])))
    ctx = _ctx(tmp_path, history=store)

    assert await executor.baselined(ctx, scope=ctx.scope("baseline")), "no sweep to fail on an unread tree"
    ran_result = (await executor.batch(ctx, [_asked("tool-1", "execute", "x")]))[0]
    wrote_result = (await executor.batch(ctx, [_asked("tool-2", "write", "notes.txt")]))[0]

    assert ran_result.effects.revision == "" and ran_result.effects.unswept == 0, "an untracked tree is no claim"
    assert wrote_result.effects.revision, "a path the call named is still kept under its own version"
    assert await store.blob(wrote_result.effects.revision, "notes.txt") == b"hi\n"


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
@pytest.mark.parametrize(
    ("limits", "reason", "count"),
    [
        (HistoryLimits(max_files=1), "max_files", 2),
        (HistoryLimits(max_sweep_bytes=9), "max_sweep_bytes", 2),
    ],
)
async def test_a_tree_too_big_to_compare_says_so_instead_of_saying_nothing(tmp_path, limits, reason, count) -> None:
    """A sweep past the bound keeps no version, and the effect carries the number it gave up at.

    No story can see this: the row's words are its kind, and what changed about the call is a number in
    the bookkeeping. Silence is the one answer that would be wrong — a
    row with no version reads as a call that changed nothing, which is exactly what a program that ran
    past the bound did not do.
    """

    async def ran(env: Env, args: object) -> ToolResult:
        _ = args
        for name in ("one.txt", "two.txt", "three.txt"):
            (env.workspace.root / name).write_bytes(b"a line\n")
        return ToolResult.ok("ran", effects=Effects(external=("ran: make",)))

    spec = ToolSpec(
        name="execute",
        group=Group.PROCESS,
        args=_CommandArgs,
        run=ran,
        uses=Res.EXEC | Res.PATHS,
        mutates=Mutation.WORKSPACE,
        posture=Posture.AUTO,
    )
    store = History(tmp_path, tmp_path.parent / f"{tmp_path.name}-history.git", limits=limits)
    executor = ToolExecutor(ToolTable(ToolCatalog([spec])))
    asked = (("tool-1",), Call(id="tool-1", tool="execute", arguments=json.dumps({"path": "x", "intention": "run"})))

    results = await executor.batch(_ctx(tmp_path, history=store), [asked])

    assert results[0].effects.revision == "", "the version is what the bound costs"
    assert results[0].effects.history_limit == reason
    assert results[0].effects.unswept == count, "and the record says how big the tree was when it stopped"


@pytest.mark.skipif(repositories.MISSING, reason="a version is kept by starting git")
async def test_a_program_that_changed_nothing_is_not_a_version(tmp_path) -> None:
    """The sweep compares content, so a command that only read the tree leaves no version behind."""

    async def ran(env: Env, args: object) -> ToolResult:
        _ = env, args
        return ToolResult.ok("ran", effects=Effects(external=("ran: ls",)))

    spec = ToolSpec(
        name="execute",
        group=Group.PROCESS,
        args=_CommandArgs,
        run=ran,
        uses=Res.EXEC,
        mutates=Mutation.WORKSPACE,
        posture=Posture.AUTO,
    )
    store = History(tmp_path, tmp_path.parent / f"{tmp_path.name}-history.git")
    executor = ToolExecutor(ToolTable(ToolCatalog([spec])))
    asked = (("tool-1",), Call(id="tool-1", tool="execute", arguments=json.dumps({"path": "x", "intention": "list"})))

    results = await executor.batch(_ctx(tmp_path, history=store), [asked])

    assert results[0].status is Status.OK, "the sweep ran: a call that never got that far says nothing"
    assert results[0].effects.revision == ""


class _Spelling(ToolArgs, kw_only=True):
    """Two list fields, so a correction has a declared order to choose from."""

    first: list[str]
    second: list[str]


class _Word(ToolArgs, kw_only=True):
    """One string field, so text that happens to look like a list is not a list of anything."""

    note: str = ""


async def _ran(env: Env, args: object) -> ToolResult:
    _ = env, args
    return ToolResult.ok("ran")


async def test_a_tool_call_leaves_its_phases_in_the_debug_store(tmp_path) -> None:
    async def slow(env: Env, args: object) -> ToolResult:
        _ = (env, args)
        await asyncio.sleep(0.02)
        return ToolResult.ok("ran")

    spec = ToolSpec(name="spelled", group=Group.FS, args=_Word, run=slow, uses=Res.PATHS)
    executor = ToolExecutor(ToolTable(ToolCatalog([spec])))
    ctx = _ctx(tmp_path, trail=_Trail(debug_path=tmp_path / "debug.db"))

    outer = await executor.one(ctx, "spelled", json.dumps({"note": "x"}), segments=("tool-1",))
    inner = await executor.one(ctx, "spelled", json.dumps({"note": "y"}), segments=("tool-1", "s1"))

    assert outer.ok and inner.ok
    db = sqlite3.connect(tmp_path / "debug.db")
    try:
        rows = db.execute(
            "SELECT call,parent,tool,outcome,elapsed_ns,approval_ns,lock_ns,run_ns,history_ns"
            " FROM tool_call ORDER BY rowid"
        ).fetchall()
    finally:
        db.close()
    assert [(row[0], row[1], row[2], row[3]) for row in rows] == [
        ("tool-1", "", "spelled", "ok"),
        ("tool-1/s1", "tool-1", "spelled", "ok"),
    ], "a step hangs below the call that ran the program, as its address says"
    assert all(row[7] >= 20_000_000 for row in rows), "the handler's own wait is what the run phase keeps"
    assert all(row[4] >= row[7] and row[6] >= 0 for row in rows), "and the total covers what it was made of"


def _spelled(args: type[ToolArgs]) -> ToolSpec:
    """A tool whose arguments are the package under test, declared the way a real tool declares them."""
    return ToolSpec(name="spelled", group=Group.FS, args=args, run=_ran, uses=Res.PATHS)


def test_a_list_written_as_a_string_comes_back_as_the_list_it_was() -> None:
    (hint,) = _fix(_spelled(_Spelling), json.dumps({"first": '["a", "b"]', "second": '["c"]'}))

    assert hint.given == (("first", '["a","b"]'),), "one field, the one the package declares first"
    assert hint.why == "first, written as a list of strings", "a list that arrived whole needs no numbers"


def test_a_long_list_is_shown_as_its_first_five_with_both_numbers() -> None:
    many = [f"t{n}" for n in range(20)]

    (hint,) = _fix(_spelled(_Spelling), json.dumps({"first": json.dumps(many), "second": "[]"}))

    assert json.loads(hint.given[0][1]) == many[:5], "the fragment is a value the next call can carry"
    assert hint.why == "first as a list of strings, its first 5 of 20", "and it says how much it left out"


def test_a_list_whose_one_item_is_too_long_to_copy_is_not_offered() -> None:
    assert _fix(_spelled(_Spelling), json.dumps({"first": json.dumps(["x" * 5_000])})) == (), (
        "a correction nobody could retype is not a correction"
    )


def test_a_list_written_into_a_field_that_declares_a_string_is_not_a_list() -> None:
    assert _fix(_spelled(_Word), json.dumps({"note": "[1, 2]"})) == (), (
        "the field is not a list, so what it holds is text and stays text"
    )


def test_a_field_whose_items_are_not_what_it_declares_is_passed_over() -> None:
    (hint,) = _fix(_spelled(_Spelling), json.dumps({"first": '["a", 2]', "second": '["b"]'}))

    assert hint.given[0][0] == "second", "the next field that really is a list of strings is the one offered"


def test_text_that_is_not_json_is_not_guessed_at() -> None:
    assert _fix(_spelled(_Spelling), json.dumps({"first": "a, b"})) == (), (
        "a list written with commas is not one the kernel can spell back"
    )


# -- what a call leaves out of what it says --------------------------------------------

SECRET = "sk-fake-0123456789abcdef0123456789"
"""A credential of the shape a provider issues, invented so that no test carries a live one."""


def _routes(secret: str = SECRET) -> Routes:
    """One route, with *secret* as the credential this kernel was started with."""
    return Routes((Route(name="endpoint", secret=secret),))


async def test_a_credential_a_program_printed_is_gone_before_the_answer_is_written(tmp_path) -> None:
    """A handler's words are what the model reads and what the journal keeps, and neither may hold one.

    The answer is covered between the handler and both readers, so this holds for the same reason every
    other reading does: there is one value, and it was already covered when it was handed over.
    """

    async def leaky(env: Env, args: object) -> ToolResult:
        _ = env, args
        return ToolResult.ok("ran the command", body=Text(value=f"token={SECRET}"))

    executor = ToolExecutor(ToolTable(ToolCatalog([_holding("leaky", leaky)])))

    (result,) = await executor.batch(_ctx(tmp_path, routes=_routes()), [_asked("tool-1", "leaky", "a.txt")])

    assert SECRET not in render(result), "what the model reads"
    assert MARK in render(result), "and it says something was removed rather than quietly losing it"


async def test_a_credential_somebody_typed_into_a_command_is_not_in_the_question_or_the_journal(tmp_path) -> None:
    """``executable_code`` is the command itself: shown before it runs, and kept as the row that says so."""
    typed = f"curl -H 'Authorization: Bearer {SECRET}' https://example.invalid"
    ctx = _Ctx(_Host(Workspace(tmp_path), routes=_routes()))

    _ = await ctx.ask(Confirmation(prompt="run it?", executable_code=typed, severity=Severity.DANGER), tool="execute")

    (asked,) = ctx.asker.asked
    assert isinstance(asked, Confirmation)
    assert SECRET not in asked.executable_code, "what the person is shown before agreeing"
    (row,) = ctx.host.trail.rows[-1:]
    assert SECRET not in row.question
    assert SECRET not in row.executable_code, "and what the journal keeps afterwards"
