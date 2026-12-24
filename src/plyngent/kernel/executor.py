"""One answer's tool calls, from the text a model wrote to the results three readers share.

This is the only place that knows both halves — the catalog's declarations and a handler's expectations
— and it exists so that neither has to know about the other. Four things happen to a call, in this order,
and the order is the design:

* **decode.** The model's text becomes the tool's argument package, and text that is not one is an
  argument error *of that tool*: the call never ran, so nothing is owed and the fix is a different call.
* **approve.** The posture a tool's declarations ask for (:meth:`ToolSpec.approval`) is put to a person
  through the host's approval table: once per what the tool is remembered by, or every time when it says
  so. The table is the host's, so an approval is not asked again by the next session — and one scoped to
  a session names its session in the key, so there is one table.
* **run, under the call's own address.** The handler is handed an
  :class:`~plyngent.kernel.env.Env` built from the resources the tool declared, so it reaches exactly
  what its declaration says. Every await inside it goes through the turn's cancellation token
  through that address, so a turn that is stopped stops its tool too — and the tool's result still comes
  back, because a cancelled call that ran is a result the history is owed (``LIMIT``, never retried).
* **say so.** :class:`~plyngent.wire.event.ToolCalled` and
  :class:`~plyngent.wire.event.ToolReturned` are emitted here, around the run. This is the only layer
  that knows both what the model meant by the call and what came of it, and the one field a person
  needs while a call is running — the model's own reason — is inside the arguments, which only this
  layer has decoded.

**One answer is a batch, and a batch is a small graph**. Every call is decoded before any of them
runs, because the paths a call will touch are read out of its arguments — and those paths are what decides
which calls may overlap: a write conflicts with every call on that path, a read only with a write on it,
the direction is the order the model wrote them in, and a call that names no path at all waits for this
answer's file work before it starts. The graph says what *may* run at once; the host's locks
(:mod:`plyngent.kernel.locks`) are what actually hold, so two turns of two conversations obey the same
rule. The results are collected in the model's order: one answer
has to produce one history, whoever finished first.

Three tools ask through a policy, because their question is about run state
this layer cannot see: whether a program is on the denylist (a command policy that reads the argv),
whether a terminal is still alive (a PTY policy that reads the session). They declare ``Posture.AUTO``
where the baseline would otherwise ask, so that one call never becomes two questions. The day those
policies raise a posture, the override goes.

What is *not* here: a cap on the result. ``meta.chars`` already measures what the model will read, and
truncation is "move the body to the document store and keep the handle" — which needs the store, so it
is not a number this layer invents. The paths inside an ``execute`` are here, though: a tool whose
arguments are a tree declares what it finds in it (:attr:`~plyngent.kernel.toolspec.ToolSpec.holds`), so
the graph sees the file a node reads and the file a redirect writes, and two calls that touch one of
those are ordered like any other two. What it still cannot see is a path a program chooses while it
runs: a call that spells none and lets its argv decide is invisible to the schedule, and two of those
that depend on each other are two answers.
"""

from __future__ import annotations

import asyncio
import time
import traceback
from contextlib import suppress
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import TYPE_CHECKING, Any, cast, get_args, get_origin

import msgspec

from plyngent.kernel.access import AccessMode
from plyngent.kernel.cancel import Cancelled
from plyngent.kernel.client import declared
from plyngent.kernel.diagnostics import ToolTrace, record_edit, record_fault, record_tool
from plyngent.kernel.env import Env
from plyngent.kernel.failure import Failure
from plyngent.kernel.file_decisions import FileDecisions, FileRule, Lifetime, shared_scopes
from plyngent.kernel.file_decisions import Scope as FileScope
from plyngent.kernel.history import History, HistoryLimitError, SweepBudget, Unreadable
from plyngent.kernel.listing import walk
from plyngent.kernel.model import Call
from plyngent.kernel.paths import display, key, normalize
from plyngent.kernel.recovery import continuity, lineage
from plyngent.kernel.redact import Redaction
from plyngent.kernel.toolresult import DenialKind, Document, Effects, Hint, ToolResult
from plyngent.kernel.toolspec import ArgsError, ExternalArgs, Mutation, Posture, Remember, Res, Role, argument
from plyngent.kernel.workspace import PathRefused
from plyngent.wire.ask import By, Confirmation, Selection, Severity, as_agreed, as_picked
from plyngent.wire.event import Changed, DocumentStored, ToolCalled, ToolReturned, TurnKind

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from pathlib import Path

    from plyngent.kernel.cancel import Scope, Segments
    from plyngent.kernel.catalog import ToolCatalog, ToolTable, ToolView
    from plyngent.kernel.providing import Brought
    from plyngent.kernel.session import TurnCtx
    from plyngent.kernel.subagents import Spawning
    from plyngent.kernel.toolresult import Part
    from plyngent.kernel.toolspec import ToolSpec
    from plyngent.wire.event import AnyEvent

_ACCESS: dict[Role, AccessMode] = {Role.READ: AccessMode.READ, Role.WRITE: AccessMode.WRITE}
"""Which access a path argument is resolved with, when it is resolved for an approval's key."""

CONCURRENCY = 8
"""How many calls of one answer may run at the same time. A cap: the graph decides
what may overlap, and this decides how much of it is worth doing at once — a batch of forty reads is
forty open files, which is a number to bound.
"""

ASKING = "tool_require"
"""The one tool name this layer may write into a hint: showing a group is what a refusal for a tool
nobody has been shown points at, and that tool exists to be named by exactly such a line.
"""

PATCH_CHARS = 4_000
"""How much of one difference an event carries: about one screen of text, and no more.

Past this the patch is cut and the event says so; the whole of it is still in the store under the version
the event names, so nothing is lost — this is a limit on what crosses one wire, and a wall to scroll past
is not what an event is for.
"""

FIX_ITEMS = 5
"""How many items of a list a correction shows: enough of it to be the value, few enough to copy."""

FIX_CHARS = 500
"""How long a correction may be before it stops being something a caller can copy."""

_ITEM_WORDS: dict[type, str] = {str: "strings", int: "integers", float: "numbers", bool: "true or false"}
"""What a list of these is called in a sentence, one item at a time: the element types a correction can
check as it decodes, and the word that says which one it was.
"""


@dataclass(frozen=True, slots=True)
class Held:
    """One path a call declared, resolved, and the role the declaration gave it.

    The role is kept: a batch orders the calls of one answer by what they do to a
    path, and a lock that forgets whether a call reads or writes has nothing to order by.
    """

    path: Path
    role: Role


@dataclass(slots=True)
class _Call:
    """One call of a batch, as the schedule sees it: what it touches, what it waits for, what came out."""

    segments: Segments
    """This call's place, as the segments of the turn's address: ``("tool-3",)``, and ``("tool-3", "s1")``
    for one step of a program. Being segments is what lets a step be cancelled under the call that runs
    the program, since a cancellation segment may hold no slash.
    """
    name: str
    spec: ToolSpec | None
    args: object
    raw: str = ""
    """The arguments as the model spelled them. Kept because a call that leaves this process has to
    declare what it sent, and the decoded package is not that text.
    """
    refusal: ToolResult | None = None
    """The answer when nothing runs — a name nobody has, arguments that are not this tool's."""
    held: tuple[Held, ...] = ()
    refused: bool = False
    """Whether the workspace refused a path this call named, which its own handler is about to report."""
    script: FileDecisions | None = None
    after: set[int] = field(default_factory=set)
    """The calls that have to finish before this one may start."""
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    result: ToolResult | None = None

    @property
    def call(self) -> str:
        """This call's place as one address (``tool-1``, ``tool-3/s1``): what events and rows name it by."""
        return "/".join(self.segments)

    @property
    def runs(self) -> bool:
        """Whether this call has a handler to reach: one that answers without running does not."""
        return self.refusal is None

    @property
    def touches_files(self) -> bool:
        """Whether this call changes or reads the workspace, as far as its own declaration says."""
        return bool(self.held) or self.refused


@dataclass(slots=True)
class _Timing:
    """How long each phase of one call took, handed down to where the phases are waited on."""

    started: int
    wall: int
    approval: int = 0
    lock: int = 0
    run: int = 0
    history: int = 0


class ToolExecutor:
    """Runs one call at a time, against one catalog.

    A batch — several calls from one answer, ordered by the paths they touch — is the scheduler's
    business: one call is the unit here, and it is the unit every caller has.
    """

    _table: ToolTable
    _materialise: Callable[[str], Awaitable[Brought]] | None
    _subagents: Spawning | None

    def __init__(
        self,
        table: ToolTable,
        *,
        materialise: Callable[[str], Awaitable[Brought]] | None = None,
        subagents: Spawning | None = None,
    ) -> None:
        self._table = table
        self._materialise = materialise
        self._subagents = subagents

    async def batch(self, ctx: TurnCtx, calls: Sequence[tuple[Segments, Call]]) -> tuple[ToolResult, ...]:
        """Run one answer's calls as far in parallel as the paths they hold allow.

        ``calls`` are ``(segments, call)`` pairs in the order the model asked for them, and the answers come
        back in that order whatever order they finished in: an answer's results are part of the history,
        and two runs of one script have to write the same history. ``segments`` is this call's place in the
        turn's scope (``("tool-1",)``) — the turn knows how many calls it has made — and the same place is
        what a frontend pairs :class:`~plyngent.wire.event.ToolCalled` with
        :class:`~plyngent.wire.event.ToolReturned` by.

        What a call may reach is the session's view, built once for the batch: the tools the round was
        asked with. A call naming a tool it cannot see is answered with a refusal, and the answer says
        which group that tool is in — naming it here is this layer's job, because it is the only one
        that holds both the registry and the session.
        """
        view = self._table.view(ctx.session.disclosed, reading=ctx.kind is TurnKind.ASIDE, whole=ctx.whole)
        nodes = _prepared(ctx, self._table.catalog, view, calls)
        _ordered(nodes)
        await self._run(ctx, nodes, view)
        answered: list[ToolResult] = []
        for node in nodes:
            result = node.result
            assert result is not None, "a batch answers every call it was given"
            answered.append(result)
        return tuple(answered)

    async def one(
        self, ctx: TurnCtx, name: str, arguments: str, *, segments: Segments, script: FileDecisions | None = None
    ) -> ToolResult:
        """Run one call a plan asked for, under the place the plan gave it.

        A program's step is one call: it goes through the same envelope a round's call does
        — the arguments read, the paths held, the version kept — so nothing about approvals, locks, effects
        or versions is implemented twice. Two things differ. The program covers ordinary steps. A step whose
        arguments escalate asks for itself. And what it leaves is written as an effect row of its
        own, a root, since a step has no result in the history to hang below.

        A name this session was not shown is answered with the refusal a round would answer with, which is
        how a plan finds out that the tool it wanted is not there.
        """
        view = self._table.view(ctx.session.disclosed, reading=ctx.kind is TurnKind.ASIDE, whole=ctx.whole)
        inside = Call(id="/".join(segments), tool=name, arguments=arguments)
        (node,) = _prepared(ctx, self._table.catalog, view, [(segments, inside)])
        if node.refusal is None:
            node.refusal = _asking_every_time(node)
        node.script = script if script is not None else FileDecisions(ctx.host.workspace.root)
        result = await self._answer(ctx, node, view)
        row = ctx.effect(tool=name, call=segments, effects=result.effects)
        if row is not None:
            entry = await ctx.host.trail.append(ctx.session.session_id, row, turn=ctx.turn_id)
            result = replace(result, effects=replace(result.effects, step_ids=(entry.id,)))
        return result

    async def _run(self, ctx: TurnCtx, nodes: list[_Call], view: ToolView) -> None:
        """Start each call once what it waits for has finished, and no more than ``CONCURRENCY`` at once."""
        breathing = asyncio.Semaphore(CONCURRENCY)

        async def start(index: int) -> None:
            node = nodes[index]
            try:
                for waited in sorted(node.after):
                    _ = await nodes[waited].finished.wait()
                async with breathing:
                    node.result = await self._answer(ctx, node, view)
            finally:
                # Set even by a cancellation: a call that stopped is still finished as far as the calls
                # waiting behind it are concerned, and leaving them waiting would hang the batch.
                node.finished.set()

        _ = await asyncio.gather(*(start(index) for index in range(len(nodes))))

    # -- one call --------------------------------------------------------------------

    async def _answer(self, ctx: TurnCtx, node: _Call, view: ToolView) -> ToolResult:
        """Say what this call is about to do, then run it — or answer what it is instead."""
        session, turn = ctx.session.session_id, ctx.turn_id
        self._emit(
            ctx,
            ToolCalled(session=session, turn=turn, call=node.call, tool=node.name, intention=_why(node.args)),
        )
        timing = _Timing(time.monotonic_ns(), time.time_ns())
        result = node.refusal if node.refusal is not None else await self._ran(ctx, node, view, timing)
        result = _reachable(result, self._table.catalog, view)
        # What a tool printed belongs to the model that reads it and to the journal that keeps it; a
        # credential it happened to print belongs to neither. Taken out here, between the handler and both
        # readers, so no road past this point can carry one.
        result = Redaction.over(ctx.host.routes).result(result)
        self._emit(
            ctx,
            ToolReturned(
                session=session,
                turn=turn,
                call=node.call,
                tool=node.name,
                status=result.status.value,
                summary=result.summary,
                elapsed_ms=result.meta.elapsed_ms,
            ),
        )
        # A body that did not fit was written to the store by the tool that produced it, before this
        # result existed, so a handle that is here names content that is already there. Saying it out
        # loud is for the person watching: what they are not seeing still exists, under this name.
        for part in result.body:
            if isinstance(part, Document):
                self._emit(ctx, DocumentStored(session=session, document=part.document_id, chars=part.chars))
        await self._shown(ctx, node, result)
        await self._traced(ctx, node, result, timing)
        return result

    async def _shown(self, ctx: TurnCtx, node: _Call, result: ToolResult) -> None:
        """Tell whoever is watching what this call left different, and tell the model nothing.

        The model's account of a call is its result, in the tool's own words; a second account would be a
        second thing to read and to keep in step. This is the other reader's: the difference itself, out
        of the store, so the answer cannot drift from what the call did.

        A store that cannot answer leaves this unsaid, and the call is not failed: the change happened,
        and a viewer that is missing one difference is a viewer.
        """
        store, revision = ctx.host.history, result.effects.revision
        if store is None or not revision:
            return
        try:
            patch = await store.patch(revision)
            paths = await store.changed(revision)
        except Unreadable:
            return
        self._emit(
            ctx,
            Changed(
                session=ctx.session.session_id,
                turn=ctx.turn_id,
                call=node.call,
                tool=node.name,
                revision=revision,
                paths=paths,
                patch=patch[:PATCH_CHARS],
                truncated=len(patch) > PATCH_CHARS,
            ),
        )

    async def _traced(self, ctx: TurnCtx, node: _Call, result: ToolResult, timing: _Timing) -> None:
        """Keep this call's timings when the workspace has a debug store, and never fail a call over it."""
        path = getattr(ctx.host.trail, "debug_path", None)
        if path is None:
            return
        await record_tool(
            ToolTrace(
                path=path,
                session=ctx.session.session_id,
                turn=ctx.turn_id,
                call=node.call,
                parent="/".join(node.segments[:-1]),
                tool=node.name,
                started_ns=timing.wall,
                elapsed_ns=time.monotonic_ns() - timing.started,
                approval_ns=timing.approval,
                lock_ns=timing.lock,
                run_ns=timing.run,
                history_ns=timing.history,
                outcome=result.status.value,
                revision=result.effects.revision,
                history_limit=result.effects.history_limit,
                unswept=result.effects.unswept,
            )
        )

        if result.effects.before_digest and len(result.effects.changed) == 1:
            await _observe_edit(ctx, node, result.effects, timing.wall, path)

    async def _ran(self, ctx: TurnCtx, node: _Call, view: ToolView, timing: _Timing) -> ToolResult:
        """Ask about this call if its declarations say to, then run it — or answer the refusal."""
        spec, args = node.spec, node.args
        assert spec is not None, "a call with nothing to run is answered without reaching here"
        try:
            rehearsed = self._rehearsed(ctx, node)
            if rehearsed is not None:
                return rehearsed
            asked = time.monotonic_ns()
            turned_down = await self._approve(ctx, node)
            timing.approval = time.monotonic_ns() - asked
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 — a question nobody could answer is a result, not a dead turn
            # The call never ran: what failed is this program's own way of putting it to somebody, and a
            # client that cannot answer must not take the turn with it. The model is told which call it was
            # waiting on, and it is told to ask again — nothing about the arguments was wrong.
            return await self._faulted(ctx, Failure.BUSY, f"{spec.name} was not put to anybody", exc)
        if turned_down is not None:
            return turned_down
        reads, writes = _locks(node.held)
        env = Env(
            ctx,
            spec.uses,
            node.segments,
            tool=spec.name,
            tools=view,
            materialise=self._materialise,
            dispatch=self,
            subagents=self._subagents,
        )
        try:
            # The lock is the host's, so this is where two turns in two conversations agree about one file
            # — the graph above only orders the calls of a single answer.
            locked = time.monotonic_ns()
            async with ctx.host.locks.hold(reads=reads, writes=writes):
                timing.lock = time.monotonic_ns() - locked
                started = time.monotonic_ns()
                result = await env.scope().guard(spec.run(env, args))
                timing.run = time.monotonic_ns() - started
                # Inside the lock on purpose: a version has to be taken while the paths still hold what
                # this call left, and a lock released first is a file another call may have written.
                started = time.monotonic_ns()
                final = await self._versioned(
                    ctx, node, result, scope=env.scope(), accounted=bool(spec.delegates and env.steps_accounted)
                )
                if env.step_ids:
                    final = replace(final, effects=replace(final.effects, step_ids=tuple(env.step_ids)))
                timing.history = time.monotonic_ns() - started
                return final
        except Cancelled:
            # A call that was stopped still left this process, so it still declares what it sent. The
            # handler normally records that, and a stopped call never gets as far as a result of its own.
            return ToolResult.of(Failure.LIMIT, "stopped", effects=_sent(spec, node.raw))
        except Exception as exc:  # noqa: BLE001 — a handler that raised is a result, not a dead turn
            # A tool is this program's own code and somebody else's program behind it, and either can
            # raise. What a person gets is that call's failure with its own words in it: an exception that
            # escaped here would take the turn down with it, and the model would never hear of the call.
            return await self._faulted(ctx, Failure.TOOL, f"{node.name} stopped", exc)

    async def _faulted(self, ctx: TurnCtx, failure: Failure, said: str, exc: Exception) -> ToolResult:
        """One call's answer for a fault of this program, and the traceback kept beside the diagnostics.

        The answer is what the model acts on, and the row is what a person reads afterwards: a tool that
        raised is a bug worth finding, and a turn that is over is a place a stack cannot be printed. The
        row is written first and never at the answer's expense — a store that is not there, or that will not
        take the write, leaves the answer as it is.
        """
        path = getattr(ctx.host.trail, "debug_path", None)
        if path is not None:
            with suppress(Exception):
                await record_fault(
                    path,
                    session=ctx.session.session_id,
                    turn=ctx.turn_id,
                    kind=type(exc).__name__,
                    message=str(exc),
                    traceback="".join(traceback.format_exception(exc)),
                )
        return ToolResult.of(failure, f"{said}: {type(exc).__name__}: {exc}")

    async def _versioned(
        self, ctx: TurnCtx, node: _Call, result: ToolResult, *, scope: Scope, accounted: bool = False
    ) -> ToolResult:
        """Keep what this call changed as one version, and answer the result that names it.

        A store that is not there, a call that changed no path, and a store that could not be written
        all leave the effect as it was — with no version — because the change happened whether or not
        anything managed to keep it, and a result that failed over a bookkeeping problem would be
        reporting the wrong thing about the call.

        The paths come from the handler's own ``Effects``, which is the list this kernel trusts for
        "what is no longer what you last saw". A tool that cannot say what it changed — a program was
        started, and its argv names no files — is swept instead: the tree is enumerated by the
        kernel's own rules and compared with the version in force, so what a build or a formatter wrote
        is still kept, under the same one-version-per-call rule.

        A sweep that gave up says so in the effect (:attr:`~plyngent.kernel.toolresult.Effects.unswept`),
        because "there is no version" and "this call was too big to compare" are not the same fact and a
        person reading the log later is the one who has to know which of the two happened.
        """
        store = ctx.host.history
        if store is None:
            return result
        changed = result.effects.changed
        try:
            if (
                not changed
                and node.spec is not None
                and node.spec.mutates & Mutation.WORKSPACE
                and not accounted
                and store.limits.auto_sweep
            ):
                changed = await self._swept(ctx, store, scope=scope)
            if not changed:
                return result
            revision = await store.record(changed, says=f"{node.name} {node.call}", scope=scope)
        except HistoryLimitError as exc:
            return replace(result, effects=replace(result.effects, unswept=exc.counted, history_limit=exc.detail))
        except Unreadable:
            return result
        return replace(result, effects=replace(result.effects, revision=revision))

    async def baselined(self, ctx: TurnCtx, *, scope: Scope) -> bool:
        """Keep the tree as this round found it, so what a sweep sees afterwards is this round's doing.

        A version is recorded for what somebody else changed before the round began — an editor, a
        formatter, another program, or an earlier run of this one. Nothing is kept when the tree already
        matches the last version, which is the ordinary case and leaves no commit behind.

        ``False`` is a store that could not be read or written: the baseline is a kindness to the sweep,
        and a bookkeeping problem is not a reason to fail a round before it asks anything.
        """
        store = ctx.host.history
        if store is None:
            return False
        if not store.limits.auto_sweep:
            return True
        try:
            stray = await self._swept(ctx, store, scope=scope)
            if not stray:
                return True
            _ = await store.record(stray, says="the tree as this round found it", scope=scope)
        except Unreadable:
            return False
        return True

    async def _swept(self, ctx: TurnCtx, store: History, *, scope: Scope) -> tuple[Path, ...]:
        """What a program left behind, read off the tree because the call cannot say.

        The walk is the kernel's own (the same one a listing uses: its ignore rules, its hidden
        directories, its denylist), never ``git add`` — a sweep by git would apply a second set of
        ignore rules to the same tree and record files this kernel deliberately does not look at.

        A tree too big to compare is not compared: the effect still says the program ran, and the call
        costs no stall. That bound is the honest one — a version nobody could afford to take is worse
        than a record that says where it stopped — and the number it gives up at is the answer, because a
        log that says nothing about a version reads like a call that changed
        nothing.
        """
        root = ctx.host.workspace.root
        listing = await scope.blocking(walk, ctx.host.workspace, root, visit_file=SweepBudget(store.limits).visit)
        files = [root / entry.relative for entry in listing.entries if not entry.is_dir]
        return await store.differing(await store.head(scope=scope), files, scope=scope)

    def _rehearsed(self, ctx: TurnCtx, node: _Call) -> ToolResult | None:
        """What this call would find by running, when finding it costs nobody a question.

        A call is put to a person before it runs, so a call that cannot work spends that yes on a
        failure: the model wrote an anchor from memory, the person agreed, and nothing was written. The
        half of the run a read decides therefore goes first, and it is the tool's own worst case —
        :attr:`~plyngent.kernel.toolspec.ToolSpec.rehearse`.

        Only paths inside the workspace are read. A path outside it is agreed to before it is looked at
        (:meth:`_approve` says why), so a call that holds one waits for its question like any other.
        """
        spec = node.spec
        if spec is None or spec.rehearse is None:
            return None
        root = ctx.host.workspace.root
        if not all(item.path.is_relative_to(root) for item in node.held):
            return None
        return spec.rehearse(node.args, tuple((item.role, item.path) for item in node.held))

    async def _approve(self, ctx: TurnCtx, node: _Call) -> ToolResult | None:
        """Put this call to a person when its posture says to; ``None`` when nothing has to be asked.

        A call naming a path the workspace will not resolve is let through unasked and refused by its own
        handler: asking somebody to allow a path that is refused before it is looked at would be the wrong
        question.

        Plan mode is the other axis, and it is not a posture: it says that a call which *changes* something
        is put to a person whatever the table remembers, at the heaviest level, with the deadline this
        program was started with — so a run nobody is watching refuses it. Nothing is
        written down from that answer, because a yes to one write is not a yes to the next one.
        """
        spec, args = node.spec, node.args
        assert spec is not None
        plan = ctx.session.plan
        # A program decides per node whether it changes something, and its gate is where that is asked:
        # asking here as well would put one call to a person twice, and the second answer would be about
        # a command line the first one never saw.
        writing = plan.on and spec.mutates is not Mutation.NONE and not spec.uses & Res.EXEC
        asking = spec.asking(args)
        if node.script is not None and writing:
            return ToolResult.denied(DenialKind.RULE, _PLAN_STEP)
        # A scratch belongs to one conversation for its entire lifetime.
        writes = tuple(item.path for item in node.held if item.role is Role.WRITE)
        confined = ctx.host.workspace.temps.is_child(ctx.session.session_id)
        scratch = (
            asking.posture is Posture.ONCE
            and (confined or asking.severity is Severity.ROUTINE)
            and not writing
            and (
                (confined and spec.name == "new_temporary_workspace")
                or (
                    writes
                    and all(
                        ctx.host.workspace.temps.access_to(path, ctx.session.session_id, AccessMode.WRITE) is True
                        for path in writes
                    )
                )
            )
        )
        if scratch or node.refused or (asking.posture is Posture.AUTO and not writing):
            return None
        escalated = _addressed(ctx, spec.name, node.args, writes) if asking.escalated and not writing else None
        if escalated is not None and not confined:
            return await _decided(ctx, node.segments, node.script, escalated, asking.severity)
        subjects, scoped = _subjects(ctx, spec, node.args, asking.remember, node.held)
        approvals = ctx.session.approvals
        if not writing and not approvals.needs(
            asking.posture, remember=asking.remember, key=scoped, severity=asking.severity
        ):
            return None
        question = f"Allow {spec.name}" + (f" on {subjects}" if subjects else "") + "?"
        # Plan mode is the one case here that puts a clock on the question, and it says what that clock
        # means: nobody answering is not permission to write. Every other question is a person's to
        # answer in their own time, so it says nothing about silence and the level's table stands.
        clock = plan.wait_edit_seconds if writing else None
        answer = as_agreed(
            await ctx.ask(
                Confirmation(
                    prompt=question,
                    severity=Severity.DANGER if writing else asking.severity,
                    timeout=clock,
                    timeout_default=None if clock is None else False,
                ),
                tool=spec.name,
                call=node.segments,
                at="approve",
            )
        )
        if not answer.accepted:
            return ToolResult.unagreed(answer, about="this call", plan=writing)
        if answer.by is not By.POLICY and not writing:
            # A policy's yes is not a person's: it is what this program was started to do, so it says
            # nothing about the next call and is not written into what this conversation has been told.
            row = approvals.agree(asking.posture, remember=asking.remember, key=scoped, severity=asking.severity)
            if row is not None:
                # The workspace's own file, not this process's memory: a question repeated after a restart
                # is not a second decision, and the row is what keeps it from being put again.
                await ctx.host.trail.approve(row)
        return None

    def _emit(self, ctx: TurnCtx, event: AnyEvent) -> None:
        """Say what a call is doing, through the same channel every other claim travels on."""
        ctx.host.human.emit(event)


def _sent(spec: ToolSpec, arguments: str) -> Effects:
    """What this call sent out of this process, or nothing when it stayed here.

    A tool that declares :attr:`~plyngent.kernel.toolspec.Res.CLIENT` has its effect in somebody
    else's process, so the only honest record is the declaration that it was asked for — which is why
    it is written even for a call that was stopped before it could come back.
    """
    if not spec.uses & Res.CLIENT:
        return Effects()
    return Effects(external=(declared(spec, arguments),))


def _read(spec: ToolSpec, arguments: str) -> tuple[object, None] | tuple[None, ToolResult]:
    """The call's arguments, or what to answer without running anything."""
    try:
        return spec.decode(arguments), None
    except ArgsError as exc:
        return None, ToolResult.of(Failure.ARGS, str(exc), hints=_fix(spec, arguments))


def _fix(spec: ToolSpec, arguments: str) -> tuple[Hint, ...]:
    """The one argument this call spelled as JSON text, offered back as the list it should have been.

    A caller that writes a list as a string has already written the values, so the kernel rewrites
    them and shows the result: what runs is still the call that comes next. One field is picked, the
    first in the order the package declares them, and only where the text really is a list of the
    type that field declares — a rewrite of something else would teach the wrong shape.
    """
    if isinstance(spec.args, ExternalArgs):
        return ()
    try:
        package = msgspec.json.decode(arguments)
    except msgspec.DecodeError:
        return ()
    if not isinstance(package, dict):
        return ()
    written = cast("dict[str, object]", package)
    for each in msgspec.structs.fields(spec.args):
        item = _item_of(_plain(each.type))
        said = written.get(each.name)
        if item is None or not isinstance(said, str):
            continue
        try:
            values = msgspec.json.decode(said)
        except msgspec.DecodeError:
            continue
        if not isinstance(values, list):
            continue
        items = cast("list[object]", values)
        if not all(_item_fits(item, one) for one in items):
            continue
        return _correction(spec.name, each.name, item, items)
    return ()


def _plain(kind: object) -> object:
    """One declared type with its ``Annotated`` wrapper taken off, since the wrapper says how to encode."""
    metadata = getattr(kind, "__metadata__", None)
    return cast("Any", kind).__origin__ if metadata is not None else kind


def _item_of(kind: object) -> type | None:
    """The element type of a declared list or tuple, or ``None`` for anything a correction cannot check."""
    origin = get_origin(kind)
    args = get_args(kind)
    if origin is list and len(args) == 1:
        return args[0] if args[0] in _ITEM_WORDS else None
    if origin is tuple and len(args) > 1 and args[-1] is Ellipsis:
        return args[0] if args[0] in _ITEM_WORDS else None
    return None


def _item_fits(item: type, one: object) -> bool:
    """Whether one decoded item is what the field declares, with a bool not counted as a number."""
    if item is bool:
        return isinstance(one, bool)
    if item is int:
        return isinstance(one, int) and not isinstance(one, bool)
    if item is float:
        return isinstance(one, int | float) and not isinstance(one, bool)
    return isinstance(one, item)


def _correction(tool: str, name: str, item: type, values: list[object]) -> tuple[Hint, ...]:
    """One field's values as a list that can be copied, or nothing where that list is too long to copy."""
    shown = values[:FIX_ITEMS]
    snippet = msgspec.json.encode(shown).decode("utf-8")
    if len(snippet) > FIX_CHARS:
        return ()
    kind = _ITEM_WORDS[item]
    if len(values) > FIX_ITEMS:
        why = f"{name} as a list of {kind}, its first {len(shown)} of {len(values)}"
    else:
        why = f"{name}, written as a list of {kind}"
    return (Hint(tool=tool, given=((name, snippet),), why=why),)


def _why(args: object) -> str:
    """The model's own account of why it is calling, or nothing when the tool does not ask for one."""
    return str(argument(args, "intention") or "").strip()


def _subjects(
    ctx: TurnCtx, spec: ToolSpec, args: object, remember: Remember | None, held: tuple[Held, ...]
) -> tuple[str, tuple[str, ...]]:
    """What an approval of this call is about: something to say, and something to remember it by.

    A path is keyed by :func:`~plyngent.kernel.paths.key` — the same normalization a lock uses — so
    ``a/../b`` and ``b`` are one approval. A conversation-wide approval is keyed by nothing, because the
    table it is written into already belongs to that conversation; its row still differs from a
    ``Remember.HOST`` one, since the scope a person meant is part of the key.

    A tool whose subject is one of its arguments (:attr:`~plyngent.kernel.toolspec.ToolSpec.subject`)
    names that value instead, so the person is asked about the one skill or directory the call is about.

    A tool that says where its own paths are (:attr:`~plyngent.kernel.toolspec.ToolSpec.holds`) is keyed
    by them like any other: the question a batch's locks answer and the question a person answers have to
    be about the same paths, or a yes would be remembered for something the call never touched.
    """
    if spec.holds is not None or any(role in _ACCESS for role in (spec.roles or {}).values()):
        if not held:
            return "", ()
        names = ", ".join(display(item.path, root=ctx.host.workspace.root) for item in held)
        return names, tuple(sorted(key(item.path) for item in held))
    if spec.subject:
        named = argument(args, spec.subject)
        if isinstance(named, str) and named:
            return named, (named,)
    if remember is Remember.SESSION:
        # The table is this conversation's, so "this session" needs no name in the key; the sentence a
        # person reads still says which conversation, because that is what is being asked about.
        return ctx.session.session_id, ()
    return "", ()


def _paths(ctx: TurnCtx, spec: ToolSpec, args: object) -> tuple[tuple[Held, ...], bool]:
    """Every path this call declares, resolved with its role, and whether any of them was refused.

    A call's paths come from one of two places and are resolved the same way either way: a table of
    argument names (:attr:`~plyngent.kernel.toolspec.ToolSpec.roles`) for a tool whose paths are its own
    fields, and a walk over its arguments (:attr:`~plyngent.kernel.toolspec.ToolSpec.holds`) for one whose
    arguments are a tree. Resolution is per path: a call naming two paths and
    getting one refused still reads or writes the other, so what it holds is the paths it will really
    touch — under the role it declared for each, because that is what a batch orders calls by. An argument
    that is empty names no path at all: a tool with two locators leaves the other one blank, and a blank is
    not a request for the workspace root. A refused path is reported: nothing
    touches a path the workspace will not resolve, so there is no lock to take for it, but "this call named
    a path and it was refused" is a different fact from "this call named no path", and both the approval
    and the batch read the difference.
    """
    workspace = ctx.host.workspace
    grants = ctx.session.grants
    held: list[Held] = []
    refused = False
    named = [(argument(args, name), role) for name, role in (spec.roles or {}).items()]
    if spec.holds is not None:
        named.extend((reach.value, reach.role) for reach in spec.holds(args))
    for value, role in named:
        if role not in _ACCESS or not isinstance(value, str) or not value:
            continue
        try:
            held.append(
                Held(
                    workspace.resolve(value, _ACCESS[role], grants=grants, scratch=ctx.session.session_id),
                    role,
                )
            )
        except PathRefused:
            refused = True
    return tuple(held), refused


def _prepared(
    ctx: TurnCtx, catalog: ToolCatalog, view: ToolView, calls: Sequence[tuple[Segments, Call]]
) -> list[_Call]:
    """Read every call of one answer before any of them runs.

    A batch has to be decoded as a whole, because what a call will touch is inside its arguments and the
    schedule is made of that. Answers come out of it here— a name this session cannot see,
    a name nobody has, and arguments that are not this tool's are all answered without running, and a
    call that answers without running touches nothing, so the schedule leaves it out.

    The two ways a name can be unknown are answered differently on purpose: a tool this kernel has but
    this session was never shown says which group it is in, because that is the one thing the caller can
    do something about; a tool nobody has says so and nothing more.
    """
    nodes: list[_Call] = []
    for address, call in calls:
        spec = view.get(call.tool)
        if spec is None:
            unanswered = _unreachable(catalog, view, call.tool)
            nodes.append(_Call(segments=address, name=call.tool, spec=None, args=None, refusal=unanswered))
            continue
        args, refusal = _read(spec, call.arguments)
        node = _Call(segments=address, name=call.tool, spec=spec, args=args, refusal=refusal, raw=call.arguments)
        if args is not None:
            node.held, node.refused = _paths(ctx, spec, args)
        nodes.append(node)
    return nodes


def _reachable(result: ToolResult, catalog: ToolCatalog, view: ToolView) -> ToolResult:
    """A result whose hints point at tools this session can actually call.

    A hint names the call that would have worked, and a hint naming a tool nobody was shown is a
    suggestion the model cannot take: it would be told to use ``listdir`` by a kernel that did not offer
    it. So the hint is rewritten to the one call that does work — the group, and the tool that shows it
    — and it is rewritten here, because no handler knows what the session was
    shown, and forty handlers deciding it again is forty answers.

    Nothing else about a hint changes: the reason survives, because the reason is what makes the hint
    worth following, and the argument patch does not, because it belonged to a call nobody can make.

    A turn that writes nothing holds no mutating tool at all, so the rewrite would name the one tool that
    turn refuses as well: there the hint keeps its own words, and the refusal of that call says why.
    """
    if view.reading:
        return result
    if not any(isinstance(part, Hint) and part.tool not in view for part in result.body):
        return result
    body = tuple(_reachable_part(part, catalog, view) for part in result.body)
    return replace(result, body=body, meta=replace(result.meta, chars=0))


def _reachable_part(part: Part, catalog: ToolCatalog, view: ToolView) -> Part:
    """One part of a body, with a hint about an unreachable tool pointing at the group instead."""
    if not isinstance(part, Hint) or part.tool in view:
        return part
    group = catalog.group_of(part.tool)
    if group is None:
        return part
    return Hint(tool=ASKING, given=(("group", group),), why=part.why)


_PLAN_STEP = (
    "this conversation is in plan mode, so a program's step may not change anything: make the call in the "
    "round, where the person is asked"
)
"""What a program's step is told when plan mode stops it: the mode, and the one place the call can go."""


async def _observe_edit(ctx: TurnCtx, node: _Call, effects: Effects, started: int, path: Path) -> None:
    target = effects.changed[0]
    seen = ctx.reads.seen(target)
    numbered = len(ctx.reads.lines(target)) if seen and seen[1] == effects.before_digest else 0
    parent = ""
    matched = None
    store = ctx.host.history
    if store and effects.revision and target.is_relative_to(store.root):
        try:
            parent = await store.parent(effects.revision)
            if parent:
                blob = await store.blob(parent, target.relative_to(store.root).as_posix())
                if blob is not None:
                    matched = sha256(blob).digest() == effects.before_digest
        except Unreadable:
            pass
    linked, origin = 0, "unknown"
    try:
        records = await lineage(ctx.host.trail, ctx.session.session_id, ctx.observation_cursor, target)
        linked, origin, _ = continuity(records, effects.before_digest.hex())
    except Exception:  # noqa: BLE001 — optional diagnostics must preserve a completed edit
        pass
    await record_edit(
        path,
        linked=linked,
        origin=origin,
        session=ctx.session.session_id,
        turn=ctx.turn_id,
        call=node.call,
        started=started,
        size=effects.before_size,
        numbered=numbered,
        parent=parent,
        matched=matched,
    )


_SAYS: dict[str, str] = {
    "overwrite": "Overwrite",
    "delete": "Delete",
    "move": "Replace",
    "copy": "Replace",
}


_CAPABILITY: dict[str, str | None] = {
    "write_file": "overwrite",
    "delete_path": "delete",
    "move_path": "move",
    "copy_path": "copy",
}

_ADDRESSED: dict[str, str] = {
    "write_file": "path",
    "delete_path": "path",
    "move_path": "dst",
    "copy_path": "dst",
}
"""Which argument names the thing an escalated call changes, for the question about it."""
"""What a file call is remembered by when it is the escalated form of that call, and nothing for a call
whose escalated form is still an ordinary write."""


def _addressed(ctx: TurnCtx, name: str, args: object, writes: tuple[Path, ...]) -> tuple[str, Path] | None:
    """What an escalated file call is about: the capability it is asked as, and the path it changes.

    A write and a delete name the one thing they touch, so the path a call held is the answer. A move and
    a copy name two, and the one the question is about is the destination — the case that says this is
    the call that replaces something.
    """
    capability = _CAPABILITY.get(name)
    field = _ADDRESSED.get(name)
    if capability is None or field is None:
        return None
    if field == "path":
        return (capability, writes[0]) if len(writes) == 1 else None
    said = argument(args, field)
    if not isinstance(said, str) or not said:
        return None
    target = normalize(said, base=ctx.host.workspace.root)
    return (capability, target) if target.is_relative_to(ctx.host.workspace.root) else None


async def _decided(
    ctx: TurnCtx,
    call: Segments,
    script: FileDecisions | None,
    escalated: tuple[str, Path],
    severity: Severity,
) -> ToolResult | None:
    shared = ctx.host.file_decisions
    scopes = {label: (shared, scope) for label, scope in shared_scopes(ctx.session.session_key).items()}
    if script is not None:
        scopes["this script"] = (script, FileScope(Lifetime.SCRIPT, "current"))
    capability, path = escalated
    decisions = {table.decide(frozenset({scope}), capability, path) for table, scope in scopes.values()}
    if False in decisions:
        return ToolResult.denied(DenialKind.RULE, f"an active rule denies this {capability}")
    allowed = True in decisions
    if not allowed:
        root = ctx.host.workspace.root
        directory = display(path.parent, root=root)
        choices = {"Deny once": False, "Allow once": True}
        rules: dict[str, tuple[FileDecisions, FileRule]] = {}
        for lifetime, (table, scope) in reversed(scopes.items()):
            for label, target, subtree in (("this file", path, False), (f"under {directory}", path.parent, True)):
                for verb, grant in (("Deny", False), ("Allow", True)):
                    option = f"{verb} {label} for {lifetime}"
                    choices[option] = grant
                    rules[option] = table, FileRule(scope, capability, target, subtree, grant)
        answer = as_picked(
            await ctx.ask(
                Selection(
                    prompt=(
                        f"{_SAYS[capability]} {display(path, root=root)}?"
                        " Session and workspace choices survive restart."
                    ),
                    default="Deny once",
                    yes="Allow once",
                    options=tuple(choices),
                    severity=severity,
                ),
                tool=capability,
                call=call,
                at="approve",
            )
        )
        choice = answer.value
        allowed = choices.get(choice or "", False)
        if choice and choice in rules:
            table, rule = rules[choice]
            if rule.scope.lifetime in (Lifetime.SESSION, Lifetime.WORKSPACE):
                await ctx.host.trail.approve(table.row(rule))
            table.record(rule)
    if allowed:
        return None
    return ToolResult.denied(DenialKind.RULE, f"{capability} denied for this call")


def _asking_every_time(node: _Call) -> ToolResult | None:
    """Only argument-driven exceptions can ask inside a program. Client tools stay outside."""
    spec, args = node.spec, node.args
    if spec is None:
        return None
    asking = spec.asking(args)
    if asking.posture is not Posture.ALWAYS or asking.escalated:
        return None
    return ToolResult.denied(
        DenialKind.RULE,
        f"{spec.name} asks a person every time, and a step of a program cannot: make this call in the round",
    )


def _unreachable(catalog: ToolCatalog, view: ToolView, name: str) -> ToolResult:
    """What to answer a call naming a tool this turn cannot reach.

    A tool that exists in another group is the interesting case: the model was told there are groups it
    has not been shown, so the answer names the group and the one call that shows it. Naming
    :data:`ASKING` here is this layer's privilege— the tool it names is the one whose
    whole purpose is to be named by the kernel's own refusals.

    An aside is the other case, and it has two of its own: a turn that writes nothing withholds every tool
    that changes anything, so naming a group would send the model to a call this turn refuses too. What it
    is told is which of the two it met — a tool this turn withholds for what it does, or a tool in a group
    nobody has shown, which this turn cannot show either.

    A round that sent the program's whole table has a third: the asking tool itself is not in the block,
    because nothing is left for it to add and no group's section has to be fetched. A name from that block
    that arrives here is the asking call, and the answer says what it met.
    """
    group = catalog.group_of(name)
    spec = catalog.get(name)
    if group is None or spec is None:
        return ToolResult.of(Failure.ARGS, f"no tool is named {name!r}")
    if view.reading:
        return ToolResult.of(Failure.ARGS, _nothing_written(spec, group))
    if view.whole:
        return ToolResult.of(
            Failure.ARGS,
            f"{name!r} is not offered in this round: every tool of this program's own is callable from the "
            f"first request, and this prompt already says how to use each group",
        )
    return ToolResult.of(
        Failure.ARGS,
        f"{name!r} is not available yet: it is in the {group!r} group",
        hints=(Hint(tool=ASKING, given=(("group", group),), why="show that group first"),),
    )


def _nothing_written(spec: ToolSpec, group: str) -> str:
    """Why a reading turn has no offer for this call: what the tool changes, or the group it is in.

    Both sentences end the same way, because the one thing a model can do about either is the same: a turn
    that writes nothing cannot show a group either, so the call belongs in the conversation itself.
    """
    asked_again = "Make this call in the conversation itself."
    if spec.mutates is Mutation.NONE:
        return f"{spec.name!r} is in the {group!r} group, and this turn writes nothing. {asked_again}"
    return f"{spec.name!r} changes something, and this turn writes nothing. {asked_again}"


def _ordered(nodes: list[_Call]) -> None:
    """Give every call of a batch the calls it has to wait for.

    Three rules, and the third is the one that is easy to get wrong: a call that names no path waits for
    *every* file call of the answer. A command's own paths are
    invisible here — ``execute`` keeps them inside a tree — so the only honest thing to promise it is the
    file state the whole answer produces.
    """
    file_work = {index for index, node in enumerate(nodes) if node.runs and node.touches_files}
    for index, node in enumerate(nodes):
        if not node.runs:
            continue
        if not node.touches_files:
            node.after = set(file_work)
            continue
        node.after = {earlier for earlier in range(index) if earlier in file_work and _conflict(nodes[earlier], node)}


def _conflict(earlier: _Call, later: _Call) -> bool:
    """Whether these two calls cannot run at the same time, given that ``earlier`` was written first.

    A write conflicts with every call on its path; a read only with a write on it. The direction is the
    model's own order, which is what makes "write then read one file" read the write and "read then
    write" read what was there before it.
    """
    return bool(_written(earlier.held) & _touched(later.held) or _written(later.held) & _touched(earlier.held))


def _touched(held: tuple[Held, ...]) -> set[str]:
    """Every path key these paths name, read or written."""
    return {key(item.path) for item in held}


def _written(held: tuple[Held, ...]) -> set[str]:
    """The path keys these paths name as writes."""
    return {key(item.path) for item in held if item.role is Role.WRITE}


def _locks(held: tuple[Held, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The lock keys this call reads and the ones it writes; a path it writes is never also read."""
    writes = _written(held)
    reads = {key(item.path) for item in held if item.role is Role.READ}.difference(writes)
    return tuple(sorted(reads)), tuple(sorted(writes))
