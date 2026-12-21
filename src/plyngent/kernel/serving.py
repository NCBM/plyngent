# As in `render`: the `case _ as never: assert_never(never)` at the end of the command match is the
# assertion that a new command must be handled here. pyright calls that pattern redundant because it has
# itself proved the union is covered. The redundancy *is* the assertion.
# pyright: reportUnnecessaryComparison=false

"""The kernel's half of one tree, as one connection sees it: what was asked there, done, and said back.

A connection with one tree is one of these and no routing; a connection with several has one per tree,
all sharing its link, and which one a command reaches is
:class:`~plyngent.kernel.connection.Connection`'s decision. This is the answer side, and it is
the only place that holds the two things a frontend must not: the assembly, and the right to admit a
session into it. Everything it needs to *say* goes out through the kernel face of the link with this
tree's path stamped on it, so no part of this file knows there is a terminal on the other end — and a
frontend reading two trees can tell their events apart.

Two rules shape it:

* **A command is an intent.** ``Open`` admits a session, ``Close`` evicts it, ``Submit``
  starts a turn — the dispatcher decides, and the client learns the outcome from the event lane. There
  is no reply to correlate, so a command whose meaning has not landed yet is *accepted and
  silent* — nothing invents an event for it.
* **The human belongs to the connection, and the audience to the tree.** A question is asked by a turn,
  and it goes back to the connection that started that turn (``TurnCtx.asker``), so what a frontend
  answers is what its own work asked. What a tree *says* goes to everyone watching it:
  :meth:`~Serving.begin` joins the audience and :meth:`~Serving.end` leaves it, so a second frontend on
  one tree is a second view of the same stream.

What the commands do not yet have: ``Resume`` answers with what it is missing, because reattaching a
session to another journal needs a *second* store and this build keeps one journal per tree — so a
conversation is resumed by opening it, and ``Open(seed_from=)`` is the other thing that reads one
conversation into another. Nothing is accepted in silence any more: each command is answered, even where
the answer is a refusal. ``Compact``, ``Prune`` and ``Export`` are not turns — the first two write one
bookkeeping row where the conversation ends, the third writes a document and moves nothing — so none of
them takes the session's single turn slot.
"""

from __future__ import annotations

import asyncio
import secrets
import time
from functools import partial
from typing import TYPE_CHECKING, assert_never, final

from composat import Declaration
from msgspec.structs import replace

from plyngent.kernel.answers import stamped
from plyngent.kernel.catalog import BUILTIN, RESIDENT, ToolCatalog, ToolTable
from plyngent.kernel.client import ClientOffers, Offers, specs_from
from plyngent.kernel.documents import MAX_TEXT_CHARS
from plyngent.kernel.events import HumanChannel, NoSink
from plyngent.kernel.executor import ToolExecutor
from plyngent.kernel.failure import Failure
from plyngent.kernel.file_decisions import Lifetime
from plyngent.kernel.history import Unreadable, Unwilling
from plyngent.kernel.host import Host
from plyngent.kernel.link import LinkHuman
from plyngent.kernel.lm.route import LISTED_TIMEOUT, Route
from plyngent.kernel.model import ModelFailed
from plyngent.kernel.notices import (
    ABSENT,
    ELIDED,
    EMPTY,
    PROVIDERS,
    UNAVAILABLE,
    elided,
    elision_summary,
    providers,
)
from plyngent.kernel.paths import display, normalize
from plyngent.kernel.providing import Brought, Tools
from plyngent.kernel.retry import again, waiting
from plyngent.kernel.running import TooManyTurns
from plyngent.kernel.session import Session
from plyngent.kernel.space import point, unpoint
from plyngent.kernel.subagents import ENDED, SHUT, Child, OpenRequest, Room, State
from plyngent.kernel.toolspec import Mutation, Res
from plyngent.kernel.trail import (
    BY_PERSON,
    DELETED_TAG,
    TURN_ENDED_TAG,
    Attempt,
    Summary,
    TurnEnded,
    Withheld,
    kind_of,
    preview,
    transcript,
)
from plyngent.kernel.trail import Deleted as DeletedRecord
from plyngent.kernel.turn import FAILED, UNENDED, Paused, TurnEnd, TurnRunner, mend
from plyngent.kernel.workspace import MAX_TREES, Workspace
from plyngent.wire.command import (
    Cancel,
    Close,
    Compact,
    Delete,
    Export,
    Goal,
    Inherit,
    ListSessions,
    Offer,
    Open,
    PersistModels,
    Plan,
    Prune,
    Rename,
    Resume,
    Retry,
    Rollback,
    SetModel,
    SetRoute,
    Space,
    Steer,
    Submit,
    Ungrant,
)
from plyngent.wire.event import (
    Compacted,
    CompactRefused,
    Deleted,
    DocumentStored,
    Entry,
    ExportRefused,
    GoalMode,
    GoalRefused,
    GoalSet,
    GrantRevoked,
    ListedSession,
    ModelSet,
    OfferRefused,
    Persisted,
    PersistProblem,
    PersistRefused,
    PlanMode,
    PlanSet,
    Pruned,
    PruneRefused,
    Refusal,
    Renamed,
    ResumeRefused,
    RollbackRefused,
    RolledBack,
    Routed,
    RouteRefused,
    Seeded,
    SeedRefused,
    SessionRefused,
    SessionsListed,
    SpaceSet,
    SpaceVerb,
    TreeRow,
    TurnKind,
    TurnRefused,
    WorkspaceRefused,
)
from plyngent.wire.manifest import CLIENT_OFFER
from plyngent.wire.query import (
    Forest,
    Grants,
    GrantTable,
    Listed,
    Listing,
    LiveTurn,
    LiveTurns,
    MissingRoot,
    ModelRow,
    Models,
    ModelTable,
    Reached,
    RouteRow,
    Routes,
    RouteTable,
    ShadowedSkill,
    SkillRow,
    Skills,
    SkillTable,
    Trajectory,
    Turns,
)
from plyngent.wire.scope import CancelReason, CancelScope

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from composat import Assembly

    from plyngent.kernel.model import AnyMessage
    from plyngent.kernel.session import TurnCtx
    from plyngent.kernel.subagents import Placement, Spawning, Tally
    from plyngent.kernel.toolspec import ToolSpec
    from plyngent.kernel.trail import Trail
    from plyngent.wire.command import OfferedTool, TreeCommand
    from plyngent.wire.event import AnyEvent
    from plyngent.wire.link import KernelSide
    from plyngent.wire.query import AnyReply, TreeQuery


_KERNELS_OWN: dict[TurnKind, Refusal] = {
    TurnKind.GOAL: Refusal.NO_GOAL,
    TurnKind.RETRY: Refusal.NO_RETRY,
}
"""The turn kinds this kernel starts and a client may not: each is named by its own command, and a
``Submit`` asking for the kind is refused with the reason that belongs to it.
"""

RETRIED: frozenset[Failure] = frozenset({Failure.TIMEOUT, Failure.BUSY, Failure.STREAM, Failure.NETWORK, Failure.RATE})
"""The kinds of trouble a whole turn is asked again for.

Each is the world's answer: the endpoint was slow, it was busy, it is metering
this caller, it stopped talking part-way, or the connection never carried the request there. A failure the
same request would meet again — arguments, a key that was refused, a directory that is not there — is left
where it is, because waiting changes none of them.

``PROTOCOL`` is left with those on purpose: an answer this build could not read is its own trouble or a
version the endpoint speaks and this build does not, and a second attempt says the same sentence a minute
later. The transient half of a broken answer already has its own kind — a stream that stopped is
``STREAM``, and a connection that went away is ``NETWORK``.
"""

NOT_RETRIED: frozenset[TurnKind] = frozenset({TurnKind.ASIDE, TurnKind.COMPACT})
"""The turns a failure leaves alone, whatever kind of trouble it was: a summary row and a reading that
writes nothing are answers of their own kind, and the turn a retry starts is an ordinary one that would
neither summarize nor stay out of the history.
"""


class Serving:
    """One tree, as one connection sees it: what this client asked for there, and what happened said back.

    A connection with several trees has one of these per tree, and they share its link: the
    routing between them is :class:`~plyngent.kernel.connection.Connection`'s, and what a *tree* means by
    a command is here. That is why ``workspace`` exists as well as ``host``: ``host`` is the qualifier
    this tree's components are declared under (``ws``, and ``ws2`` for the second one), while
    ``workspace`` is how the wire names the tree — its path, the same spelling the greeting uses and the
    one stamped onto every event that leaves here.

    It is handed the tool set as a tuple of declarations, because it is the one place that adds to it:
    a client offering its tools appends to this table and rebuilds the catalog and the executor around
    the new set. A turn that already started holds the table it began with, which is what makes
    "the tools do not change inside a round" true by construction.
    """

    assembly: Assembly
    host: str
    workspace: str
    link: KernelSide
    _asker: LinkHuman
    _human: Declaration
    _offers: Declaration
    _watching: bool
    _client_id: str | None
    _detached: bool
    _specs: tuple[ToolSpec, ...]
    _attached: tuple[ToolSpec, ...]
    _resident: frozenset[str]
    _epoch: int
    _made: tuple[ToolTable, ToolExecutor] | None
    _made_key: tuple[int, int] | None
    _turns: set[asyncio.Task[None]]
    _recovering: dict[str, asyncio.Task[None]]
    serial: asyncio.Lock
    """The connection's turn at changing something, shared by every tree this connection serves: ordering
    is one property — what one client sent, in the order it sent it — so it is one lock, and what is
    never held across a wait on another machine is this.
    """
    _background: set[asyncio.Task[None]]
    """The work this connection started that outlives the command which started it — a write-back whose
    answer arrives after the command that asked for it has been dealt with.
    """

    def __init__(
        self,
        assembly: Assembly,
        *,
        host: str,
        workspace: str,
        link: KernelSide,
        serial: asyncio.Lock,
        specs: tuple[ToolSpec, ...] = BUILTIN,
    ) -> None:
        self.assembly = assembly
        self.host = host
        self.workspace = workspace
        self.link = link
        self.serial = serial
        # Who a turn this tree starts asks: this connection, always. It is not a component and does not
        # move, because the answer to "where does this turn's question go" may not depend on who else is
        # attached — and it is stamped with this tree, so what it says is countable there.
        self._asker = LinkHuman(link, workspace=workspace)
        self._human = Declaration(HumanChannel, instance=host)
        self._offers = Declaration(Offers, instance=host)
        self._watching = False
        self._client_id = None
        self._detached = False
        # What this kernel serves whether or not a client is attached: its own tools. What a client
        # offers arrives beside them, and what a provider has brought is the process's — the three are
        # joined into one table per round, which is what `table` builds.
        self._specs = specs
        self._attached = ()
        self._resident = frozenset()
        self._epoch = 0
        self._made = None
        self._made_key = None
        self._turns = set()
        self._recovering = {}
        self._background = set()

    # -- the audience --------------------------------------------------------------

    def begin(self) -> None:
        """Join this tree's audience, so that what happens here reaches this connection.

        Joining is a set: a second frontend on the same tree is a second view of one
        conversation and both are told what happens. Questions are *not* part of this — a turn
        asks the connection that started it (:attr:`_asker`), so a second watcher never takes a question
        away from the frontend whose own work asked it.
        """
        channel = self._channel()
        if channel is None:
            return
        channel.join(self._asker)
        self._watching = True

    async def end(self) -> None:
        """Leave the audience, and put back what this connection was the owner of.

        What the connection held ends with it, and both halves are undone here for the same reason: it
        is gone, so nobody is there to hear the events or to run the tools it offered. The session in the
        history is told its tool set moved, which is what makes the next connection's first request miss
        the prefix exactly once.
        """
        if self._detached:
            return
        self._detached = True
        for session in tuple(self._recovering):
            self._forget_recovery(session)
        if self._watching:
            channel = self._channel()
            if channel is not None:
                channel.leave(self._asker)
            self._watching = False
        if self._client_id is None:
            return
        current = self._offers_now()
        if current.attached is None or current.attached.id != self._client_id:
            return
        _ = await self.assembly.replace(
            self._offers.key, Declaration(Offers, instance=self.host, kwargs={"issued": current.issued})
        )
        await self._notice()

    def _channel(self) -> HumanChannel | None:
        """This tree's audience, or ``None`` when the assembly has the host down."""
        found = self.assembly.instance(self._human.key)
        return found if isinstance(found, HumanChannel) else None

    def _say(self, event: AnyEvent) -> None:
        """Say one event about this tree, named as the greeting names a tree: its path.

        An answer is stamped with the command it belongs to, read off the context the command's task
        runs in (:mod:`plyngent.kernel.answers`): a client that sent several commands at once has no
        other way to tell which of its own questions an answer belongs to.
        """
        said = stamped(event)
        self.link.emit(said if not self.workspace else replace(said, workspace=self.workspace))

    # -- what a command means ------------------------------------------------------

    async def handle(self, command: TreeCommand) -> None:
        """Do what one command asks of this tree, or say why it cannot be done yet.

        The caller holds :attr:`serial`, because commands are dealt with one at a time and in the order
        they arrived: a connection's lane takes the lock before it starts this, and hands the release to
        the task it runs here (:meth:`plyngent.kernel.connection.Connection._dispatch`). So everything one
        command changes is seen whole by the next, and the only thing this method may not do is wait on
        another machine — that is what a task of its own is for.
        """
        match command:
            case Open() | Close() | Space():
                await self._serving(command)
            case ListSessions():
                self._say(SessionsListed(sessions=await self._served()))
            case Cancel(session=session, scope=scope, reason=reason, detail=detail):
                await self._cancel(session, scope, reason, detail)
            case Submit() | Retry() | Steer():
                await self._turning(command)
            case Offer(tools=tools):
                await self._offer(tools)
            case Compact() | Prune():
                await self._bookkeeping(command)
            case Export(session=session, begin_after=begin_after):
                await self._export(session, begin_after)
            case SetRoute() | SetModel() | PersistModels() | Ungrant() | Goal() | Plan() | Rename() | Delete():
                await self._setting(command)
            case Resume() | Rollback():
                await self._past(command)
            case _ as never:
                # Every command a client may send has an answer here, even where the answer is "there is
                # nowhere to resume from": a new command must be a decision at this match.
                assert_never(never)

    async def answered(self, query: TreeQuery) -> AnyReply:  # noqa: PLR0911 — one kind of answer, on purpose
        """What one read is told.

        A read is never refused with an event: its answer is the same kind as the question. The one case
        with nothing to say — a session this tree is not serving — answers with the empty value, which is
        the truth about a conversation that holds no grants.
        """
        match query:
            case Grants(session=session):
                found = self._session(session)
                held = (
                    ()
                    if found is None
                    else tuple(
                        Reached(path=display(path, root=found.host.workspace.root), mode=mode.name.lower())
                        for path, mode in found.grants.items()
                    )
                )
                decisions = (
                    ()
                    if found is None
                    else (
                        *(
                            (
                                token,
                                "allow" if rule.allow else "deny",
                                rule.scope.lifetime.value,
                                rule.capability,
                                "directory" if rule.subtree else "file",
                                display(rule.target, root=found.host.workspace.root),
                            )
                            for token, rule in found.host.file_decisions.visible(found.session_key).items()
                        ),
                        *(
                            (
                                token,
                                "allow" if rule.allow else "deny",
                                rule.scope.lifetime.value,
                                "run",
                                "program",
                                rule.key,
                            )
                            for token, rule in found.host.workspace.command_decisions.visible(found.session_key).items()
                        ),
                    )
                )
                return GrantTable(id=query.id, reached=held, decisions=decisions)
            case Models(session=session):
                return self._models(query.id, session)
            case Routes(session=session):
                return self._routes(query.id, session)
            case Listed(session=session):
                return await self._listed(query.id, session)
            case Trajectory(session=session):
                entries = await self._trajectory(session)
                return Forest(id=query.id, entries=entries, unfinished=_unfinished(entries))
            case Skills():
                return self._skills(query.id)
            case Turns(session=session):
                return self._live(query.id, session)

    @staticmethod
    def nothing(query: TreeQuery) -> AnyReply:  # noqa: PLR0911 — one empty answer per kind, on purpose
        """The empty answer of a read's own kind: what a tree nothing has opened is told.

        Not a refusal, because a read has no lane to refuse on —: a tree this kernel
        does not serve holds no conversations, no grants and no turns.
        """
        match query:
            case Grants():
                return GrantTable(id=query.id)
            case Models():
                return ModelTable(id=query.id)
            case Routes():
                return RouteTable(id=query.id)
            case Listed():
                return Listing(id=query.id)
            case Trajectory():
                return Forest(id=query.id)
            case Skills():
                return SkillTable(id=query.id)
            case Turns():
                return LiveTurns(id=query.id)

    async def _trajectory(self, session: str) -> tuple[Entry, ...]:
        """One conversation's rows, as the forest a person walks: what each one is, and what it continues.

        The journal answers arrival order and parents, and everything else here is said *about* a row:
        ``kind`` is the record's own tag, ``preview`` is one line for somebody picking a place to
        continue from, and ``children`` is a count over the same tuple — which is what makes
        "nothing continues this one" visible without a second read (the head is the row whose count is
        zero). A session this kernel is not serving holds no rows here, for the reason a grant table does
        not either: it is a conversation nobody opened.
        """
        found = self._session(session)
        if found is None:
            return ()
        rows = await found.host.trail.entries(session)
        continued: dict[str, int] = {}
        for row in rows:
            if row.begin_after is not None:
                continued[row.begin_after] = continued.get(row.begin_after, 0) + 1
        return tuple(
            Entry(
                id=row.id,
                begin_after=row.begin_after,
                kind=kind_of(row.payload),
                session=row.session,
                turn=row.turn,
                preview=preview(row.payload),
                children=continued.get(row.id, 0),
            )
            for row in rows
        )

    def _live(self, number: int, session: str) -> LiveTurns:
        """The turns this conversation is running, and nothing about where its history stands.

        A session this kernel is not serving runs nothing here, for the reason its grant table is empty:
        it is a conversation nobody opened. What is *not* here is the journal's shape, because that is a
        different question with its own read (``Trajectory``), and an answer that carried both would make
        every client that only wants "is it done yet" ask for the whole forest.
        """
        found = self._session(session)
        if found is None:
            return LiveTurns(id=number)
        return LiveTurns(
            id=number,
            turns=tuple(
                LiveTurn(
                    turn=turn.turn_id,
                    kind=str(turn.kind),
                    begin_after=turn.begin_after,
                    elapsed_ms=max(0, int((time.monotonic() - turn.since) * 1000)) if turn.since else None,
                )
                for turn in found.turns()
            ),
        )

    def _models(self, number: int, session: str) -> ModelTable:
        """Which models the route answering *session* offers, and which one it is asked for.

        Read off the route table and the session's setting every time, because both move: a route may be
        changed and a model chosen, and a client that was told once would print what used to be true. A
        conversation this kernel does not serve answers with the empty table, for the same reason a grant
        table does not: it is a conversation nobody opened.
        """
        found = self._session(session)
        route = None if found is None else found.host.routes.resolve(found.route)
        if found is None or route is None:
            return ModelTable(id=number)
        return ModelTable(
            id=number,
            route=route.name,
            current=found.model,
            models=tuple(
                ModelRow(
                    name=one.name,
                    max_output=asked.caps.max_output,
                    context_window=asked.caps.context_window,
                )
                for one in route.models
                if (asked := route.asking(one.name)) is not None
            ),
        )

    def _routes(self, number: int, session: str) -> RouteTable:
        """Every endpoint this tree may post to, and which one *session* asks.

        Read off the host's table every time, because the file's write-back moves it while the process
        runs: a client that was told once would be reading the names the program started with, and the
        whole point of the greeting no longer carrying them is that this answer is the current one. A
        conversation this kernel does not serve still gets the table, with nothing current — a client
        picking a route for a session it has not opened yet is asking about the program, not about one
        conversation.
        """
        host = self._host()
        if host is None:
            return RouteTable(id=number)
        found = self._session(session)
        table = host.routes
        return RouteTable(
            id=number,
            current="" if found is None or table.resolve(found.route) is None else found.route,
            routes=tuple(RouteRow(name=one.name, dialect=one.dialect, provider=one.provider) for one in table.routes),
        )

    async def _listed(self, number: int, session: str) -> Listing:
        """Which ids this conversation's endpoint says it has, or why it did not say.

        The one read that leaves this process, and the deadline is the read's own: an endpoint that never
        answers must not leave a client waiting while this kernel holds a connection open for it. A
        conversation with no route, or this kernel not serving it, answers with no route named and no ids
        — there is nothing to ask, and that is not a failure of the asking.
        """
        found = self._session(session)
        route = None if found is None else found.host.routes.resolve(found.route)
        if route is None:
            return Listing(id=number)
        try:
            listed = await route.listed(timeout=LISTED_TIMEOUT)
            return Listing(id=number, route=route.name, ids=tuple(one.name for one in listed))
        except ModelFailed as failed:
            return Listing(id=number, route=route.name, problem=_listing_problem(failed))

    def _skills(self, number: int) -> SkillTable:
        """Every skill this host can see, said as values: the rows, the shadows, and the roots that are not.

        Read out of the discovery every time: it re-reads its roots on every question on purpose,
        so a table cached here would be the one thing in this tree that a person's new skill file could
        not change. A host with no store answers with the empty table, which is the truth about a
        program that was started without one.
        """
        host = self._host()
        if host is None or host.skills is None:
            return SkillTable(id=number)
        store = host.skills
        skills = store.visible()
        return SkillTable(
            id=number,
            skills=tuple(
                SkillRow(
                    name=skill.name,
                    root=skill.root.label,
                    path=str(skill.path),
                    description=skill.description,
                    issues=tuple(skill.issues),
                )
                for skill in skills
            ),
            shadowed=tuple(
                ShadowedSkill(name=name, winner=copies[0].root.label, copied=tuple(c.root.label for c in copies[1:]))
                for name, copies in store.shadowed().items()
            ),
            absent=tuple(MissingRoot(path=str(root.path), label=root.label) for root in store.absent()),
        )

    # -- what a command says about this tree ---------------------------------------

    async def _serving(self, command: Open | Close | Space) -> None:
        """The commands about this tree itself: admit a conversation, evict one, or change what it reaches."""
        match command:
            case Open(session=session, seed_from=seed, inherit=inherit):
                await self._open(session, seed, inherit)
            case Close(session=session):
                await self._close(session)
            case Space():
                await self._space(command)

    async def _setting(
        self, command: SetRoute | SetModel | PersistModels | Ungrant | Goal | Plan | Rename | Delete
    ) -> None:
        """The commands that move or read what a session says about itself, and touch nothing outside it."""
        match command:
            case SetRoute(session=session, route=route):
                await self._route(session, route)
            case SetModel(session=session, model=model):
                await self._model(session, model)
            case PersistModels(session=session):
                await self._persisting(session)
            case Ungrant(session=session, path=path, decision=token) if token:
                await self._remove_decision(session, token, path)
            case Ungrant(session=session, path=path):
                await self._ungrant(session, path)
            case Goal(session=session, mode=mode, depth=depth):
                await self._goal(session, mode, depth)
            case Plan(session=session, mode=mode):
                await self._plan(session, mode)
            case Rename(session=session, name=name):
                await self._rename(session, name)
            case Delete(session=session):
                await self._delete(session)

    async def _rename(self, session: str, name: str) -> None:
        """Name a conversation, or take its name away with an empty one.

        One refusal, which is the one every command about a session has: a conversation this kernel does
        not serve. The answer is the name the conversation now *has*, so the same event answers both halves
        of the word — where it is called and what it is called — the way ``Goal`` does for its switch.
        """
        found = self._session(session)
        if found is None:
            self._say(SessionRefused(session=session, reason=Refusal.NO_SESSION))
            return
        self._say(Renamed(session=session, name=await found.set_name(name.strip())))

    async def _delete(self, session: str) -> None:
        """Take a conversation out of the list, and leave every row it holds where it is.

        The row goes where the conversation ends, because that is where a reader of its own log finds what
        was decided about it from the outside. Nothing is un-said, so a turn may still continue from the
        entry above it: what changed is the set of conversations a listing shows.
        """
        found = self._session(session)
        if found is None:
            self._say(SessionRefused(session=session, reason=Refusal.NO_SESSION))
            return
        head = await found.host.trail.head(session)
        _ = await found.host.trail.append(session, DeletedRecord(), begin_after=None if head is None else head.id)
        self._say(Deleted(session=session))

    async def _goal(self, session: str, mode: GoalMode | None, depth: int | None) -> None:
        """Answer where the switch stands, or move it — and the floor under it — first.

        One refusal, which is the one every setting has: a conversation this kernel does not serve. What
        the answer says is what the session now *has*, so the same event answers both halves of the word —
        a question and a move — and a person reading a screen is told where the switch is either way.

        ``mode`` and ``depth`` are two settings that move one at a time: ``None`` is this call saying
        nothing about that one, which is why ``/goal --depth 2`` leaves the switch where it was.
        """
        found = self._session(session)
        if found is None:
            self._say(GoalRefused(session=session, reason=Refusal.NO_SESSION))
            return
        if mode is not None:
            _ = await found.set_goal(mode)
        if depth is not None:
            _ = await found.set_goal_depth(depth)
        self._say_goal(found)

    def _say_goal(self, found: Session) -> None:
        """Say where the switch stands, what floor it drives from, and how deep the plan goes now."""
        self._say(
            GoalSet(
                session=found.session_id,
                mode=found.mode,
                depth=found.goal_depth,
                top=found.todos.top_depth(),
            )
        )

    async def _plan(self, session: str, mode: PlanMode | None) -> None:
        """Answer whether a write waits for a person here, or move the switch first.

        One refusal, the one every setting has: a conversation this kernel does not serve. What the
        answer says is what the session now *has*, so the same event answers both halves of the word.
        """
        found = self._session(session)
        if found is None:
            self._say(SessionRefused(session=session, reason=Refusal.NO_SESSION))
            return
        if mode is not None:
            _ = await found.set_plan(mode)
        self._say(PlanSet(session=found.session_id, mode=found.plan_mode))

    async def _remove_decision(self, session: str, token: str, path: str) -> None:
        found = self._session(session)
        removed = False
        if found is not None and not path:
            files = found.host.file_decisions
            file_rule = files.visible(found.session_key).get(token)
            programs = found.host.workspace.command_decisions
            program_rule = programs.visible(found.session_key).get(token)
            if file_rule is not None:
                if file_rule.scope.lifetime is not Lifetime.RUN:
                    await found.host.trail.forget_approval(files.row(file_rule))
                files.remove(file_rule)
                removed = True
            elif program_rule is not None:
                if program_rule.scope.lifetime is not Lifetime.RUN:
                    await found.host.trail.forget_approval(programs.row(program_rule))
                programs.remove(program_rule)
                removed = True
        self._say(GrantRevoked(session=session, decision=token, revoked=removed))

    async def _ungrant(self, session: str, path: str) -> None:
        """Take back one path this conversation was allowed, and say which of the two happened.

        The path is resolved the way every path tool resolves one, against the workspace the session's
        host works in, because that is what the tool that granted it wrote down: a grant is a row keyed
        by an absolute path, and "the same path spelled differently" is not a second row.
        """
        found = self._session(session)
        if found is None:
            self._say(GrantRevoked(session=session, path=path, revoked=False))
            return
        target = normalize(path, base=found.host.workspace.root)
        taken = await found.revoke(target)
        self._say(GrantRevoked(session=session, path=display(target, root=found.host.workspace.root), revoked=taken))

    async def _cancel(self, session: str, scope: str | None, reason: CancelReason, detail: str) -> None:
        """Stop what one session is doing, as narrowly as the scope says.

        A cancel naming a session this kernel does not serve is a message that arrived too late or from a
        frontend that guessed, and both are answered by doing nothing — which is why the check is here
        and the wire carries no refusal.
        """
        found = self._session(session)
        if found is not None:
            _ = found.cancel(CancelScope.parse(scope) if scope is not None else None, reason, detail)

    async def _resume(self, session: str, store: str) -> None:
        """Reattach this session to another journal, which this build has none of, so say what is missing.

        The command's shape is R4's: replacing what a session reads from invalidates the history basis of
        anything already running, so nothing about it may happen beside a live turn. What it waits for is
        a *second* store — another journal a conversation could be pointed at — and this build keeps one
        per workspace, so "resume" is what opening a conversation already does. Until there is a second
        one the answer is a refusal naming the missing piece, which is more use than the silence this
        command used to keep: a person who typed it learns that the conversation in front of them is
        still the one they were reading.
        """
        found = self._session(session)
        if found is None:
            self._say(ResumeRefused(session=session, reason=Refusal.NO_SESSION))
            return
        self._say(
            ResumeRefused(
                session=session,
                reason=Refusal.UNKNOWN_STORE if store else Refusal.NO_SECOND_STORE,
                store=store,
            )
        )

    async def _space(self, command: Space) -> None:
        """Read the trees this one reaches, gather another into them, or take one out.

        A space belongs to the tree that keeps the rows, so it is this tree's file that answers: a member
        opened as a tree of its own has no members of its own, and nothing about whose space it is in is
        written into it. What the command widens is what every conversation of this tree may reach, which
        is why the act and the read are the same event: a client that asked for a table and one that
        changed it both need the table that is true now.
        """
        found = self._host()
        if found is None:
            self._say(WorkspaceRefused(workspace="", reason=Refusal.NO_HOST))
            return
        space = found.workspace
        match command.verb:
            case SpaceVerb.LIST:
                self._say(self._space_set(SpaceVerb.LIST, "", space.members))
            case SpaceVerb.ADD:
                await self._gathered(space, command.path, command.label)
            case SpaceVerb.DROP:
                await self._dropped(space, command.path)

    def _space_set(self, verb: SpaceVerb, changed: str, members: tuple[Path, ...]) -> SpaceSet:
        """One answer about the space, built from what the host holds."""
        return SpaceSet(
            verb=verb,
            changed=changed,
            members=tuple(TreeRow(path=str(one), label=one.name) for one in members),
        )

    async def _gathered(self, workspace: Workspace, path: str, label: str) -> None:
        """Gather one tree into this space, or say which of the four facts refused it.

        The four are checked in the order they can be answered, and each is a fact about a different thing:
        the path is a directory, it overlaps nothing the space already reaches, the space has room for one
        more tree, and no other space in this person's data directory already holds it.
        """
        tree = normalize(path, base=workspace.root)
        refused = self._may_gather(workspace, tree)
        if refused is not None:
            self._say(WorkspaceRefused(workspace=str(tree), reason=refused))
            return
        host = self._host()
        assert host is not None
        already = tree in workspace.members
        await host.trail.add_member(str(tree), label or tree.name)
        workspace.gather([*(one for one in workspace.members), tree] if not already else workspace.members)
        _ = point(tree, workspace.root)
        self._say(self._space_set(SpaceVerb.ADD, str(tree), workspace.members))

    def _may_gather(self, workspace: Workspace, tree: Path) -> Refusal | None:
        """Which structural rule says a tree may not join this space, or ``None`` when it may.

        The overlap rule is ``Open``'s, and for the same reason: two trees over one set of files would each
        keep their own locks and their own versions. The ceiling is the same number, because a member costs
        a broker subprocess the moment anything runs in it. The last one is a space's own: a tree belongs to
        one space, and it is answered from this person's data directory — a space on another machine is not
        something this program can see.
        """
        if not tree.is_dir():
            return Refusal.NOT_A_WORKSPACE
        reached = (workspace.root, *workspace.members)
        if any(tree in one.parents or one in tree.parents for one in reached):
            return Refusal.OVERLAPS_SPACE
        if len(workspace.members) + 1 > MAX_TREES:
            return Refusal.TOO_MANY_WORKSPACES
        return None

    async def _dropped(self, workspace: Workspace, path: str) -> None:
        """Take one tree out of this space, and say nothing when it was not in it."""
        tree = normalize(path, base=workspace.root)
        host = self._host()
        assert host is not None
        if not await host.trail.drop_member(str(tree)):
            self._say(WorkspaceRefused(workspace=str(tree), reason=Refusal.NOT_A_MEMBER))
            return
        workspace.gather([one for one in workspace.members if one != tree])
        _ = unpoint(tree)
        self._say(self._space_set(SpaceVerb.DROP, str(tree), workspace.members))

    async def _past(self, command: Resume | Rollback) -> None:
        """The two commands about what this session and its workspace already were.

        Read together because they are one question asked of two records — a conversation's trajectory
        and a workspace's versions — and both are refused while a turn is live for the same reason.
        """
        match command:
            case Resume(session=session, store=store):
                await self._resume(session, store)
            case Rollback(session=session, version=version, paths=paths, force=force):
                await self._rollback(session, version, paths, force=force)

    async def _rollback(self, session: str, version: str, paths: tuple[str, ...], *, force: bool) -> None:
        """Put the workspace back a version, if this kernel keeps versions and nothing is running.

        A rollback is refused while a turn is live, and for the reason ``Resume`` is: the bytes on disk
        are what that turn's calls are producing, so putting older ones under them would make every
        later result describe a file nobody has. Nothing here asks a person: the command *is* the person,
        and what it touches is what this kernel itself wrote a moment ago.
        """
        found = self._session(session)
        if found is None:
            self._say(RollbackRefused(session=session, reason=Refusal.NO_SESSION))
            return
        store = found.host.history
        if store is None:
            self._say(RollbackRefused(session=session, reason=Refusal.NO_VERSIONS))
            return
        if found.turns():
            self._say(RollbackRefused(session=session, reason=Refusal.TURN_RUNNING))
            return
        try:
            undone = await store.undo(version=version, paths=paths, force=force)
        except (Unreadable, Unwilling) as exc:
            self._say(
                RollbackRefused(
                    session=session,
                    reason=exc.reason,
                    path=getattr(exc, "path", ""),
                    version=getattr(exc, "version", ""),
                    detail=getattr(exc, "detail", ""),
                )
            )
            return
        self._say(RolledBack(session=session, revision=undone.revision, target=undone.target, restored=undone.restored))

    async def _bookkeeping(self, command: Compact | Prune) -> None:
        """The two commands that write one row where the conversation ends.

        Neither is a turn, and neither is exclusive: a row does not take the session's single turn slot, so
        a compaction or a prune can be written while a chat is running — which is the same rule the
        summary's arrival already rests on. They are read apart from the rest because they are the same
        shape: a command whose whole outcome is one entry plus one event.
        """
        match command:
            case Compact(session=session, begin_after=begin_after, replaces=replaces, text=text):
                await self._compact(session, begin_after, replaces, text)
            case Prune(session=session, targets=targets, reason=reason):
                await self._prune(session, targets, reason)

    async def _open(self, session: str, seed_from: tuple[str, str] | None, inherit: Inherit) -> None:
        """Start serving a session, unless it is already served — and, if asked, from another's text.

        ``Open`` is idempotent because a frontend that reattaches has the same session in mind; what it
        may not have is a second copy of it. Seeding is the one form that needs entries to point at, so it
        is done first: a copy that refused has written nothing, and the session is not admitted either,
        because an empty conversation would be a worse answer than the reason.

        ``inherit`` is what the new conversation is told to carry besides the text, and
        ``Inherit.APPROVALS`` is the only value that carries anything: the answers the source was given
        move into the new conversation's table. It happens after the session is admitted because a
        conversation's approvals are the session's own; a source this kernel is not serving has no
        table to carry, which is the same answer as asking about a conversation nobody has open.

        The opening answers with the route this session stands at, whether or not it was already
        served: a client that has just attached is told where it is, with no question to ask, and the
        answer is the same one ``SetRoute`` gives so a client reads both lines with one rule.

        What a killed process left open is repaired first (:func:`~plyngent.kernel.turn.mend`). Opening
        is the one place a conversation is picked up, and a repair that arrived after a turn had begun
        would be a repair the request it was meant for had already gone out without.
        """
        host = self._host()
        if host is not None:
            _ = await mend(host.trail, session)
        if seed_from is not None and not await self._seed(session, *seed_from):
            return
        declaration = self._declaration(session)
        declared = self.assembly.keys()
        if declaration.key not in declared:
            _ = await self.assembly.admit(declaration)
            # A conversation that is being admitted may have asked for groups in an earlier process; the
            # bringing back starts here so the first round finds it done.
            self._begin_recovery(session)
        if seed_from is not None and inherit is Inherit.APPROVALS:
            self._carry_approvals(session, seed_from[0])
        await self._admitted(session, *(seed_from or ()))
        self._say_route(session)

    async def _admitted(self, session: str, *seeded: str) -> None:
        """Say that this conversation, and whatever it was copied from, has been used.

        Two acts say nothing in the log and are still uses: opening a conversation, and copying its text
        into a new one. What decides "nobody needs this any more" weighs both, so both are recorded here,
        where both are known.
        """
        host = self._host()
        if host is None:
            return
        for one in (session, *seeded):
            await host.trail.admitted(one)

    def _carry_approvals(self, session: str, source: str) -> None:
        """Give *session* every answer *source* was given.

        Two sessions this kernel is not serving have nothing to move between them, so a missing one is
        not a refusal: the conversation that is here simply starts with the questions still to be asked,
        which is the conservative half of the same rule.
        """
        target = self._session(session)
        earlier = self._session(source)
        if target is None or earlier is None:
            return
        target.approvals.inherit(earlier.approvals)

    async def _seed(self, session: str, source: str, entry: str) -> bool:
        """Fill a conversation with another one's text, and answer whether it happened.

        **The text travels.** ``derive`` is the projection — the messages a model would
        have been given from that entry to its root — and each of those is appended here as a row of its
        own, chained in order. No pointer to the other session, no grants, no todo, no route, no name: a
        new conversation inheriting another's approvals would be a privilege escalation dressed as
        convenience, and one that inherited its todo list would be a session somebody else is holding.

        Three refusals, and each is a different sentence: an entry this session does not have, a source
        that projects to nothing, and a conversation this kernel is already serving — where copying again
        would either duplicate what is there or interleave with a turn that is using it.

        The projection is asked for as it is, with every thought: a copy is meant to be the conversation,
        and what a later request carries of it is `[turn] trim_old_thinking`'s business. The rows written
        here carry turn ``0`` — they belong to no turn of this session — so a copy whose rule is
        ``eager`` or ``lazy`` treats everything it inherited as an older turn from its first request on.
        """
        if self._session(session) is not None:
            self._say(SeedRefused(session=session, reason=Refusal.ALREADY_OPEN))
            return False
        host = self._host()
        if host is None:
            self._say(SeedRefused(session=session, reason=Refusal.NO_HOST))
            return False
        trail = host.trail
        if await trail.entry(source, entry) is None:
            self._say(SeedRefused(session=session, reason=Refusal.NO_SUCH_SOURCE, source=source, entry=entry))
            return False
        try:
            carried = await trail.derive(source, entry)
        except ValueError:
            self._say(SeedRefused(session=session, reason=Refusal.CHAIN_BROKEN, source=source, entry=entry))
            return False
        if not carried:
            self._say(SeedRefused(session=session, reason=Refusal.NOTHING_TO_CARRY))
            return False
        parent: str | None = None
        for message in carried:
            parent = (await trail.append(session, message, begin_after=parent)).id
        assert parent is not None
        self._say(Seeded(session=session, source=source, from_entry=entry, entry=parent, count=len(carried)))
        return True

    def _say_route(self, session: str) -> None:
        """Say which route answers *session*, and which model it asks of it."""
        found = self._session(session)
        if found is None:
            return
        asked = found.host.routes.resolve(found.route)
        self._say(
            Routed(
                session=session,
                route="" if asked is None else asked.name,
                epoch=found.route_epoch,
                opening=True,
            )
        )
        self._say_model(found, opening=True)

    def _say_model(self, found: Session, *, opening: bool = False) -> None:
        """Say which model *found* asks for, and how much room that model has."""
        asked = found.host.routes.asking(found.route, found.model)
        self._say(
            ModelSet(
                session=found.session_id,
                model="" if asked is None else asked.model,
                epoch=found.model_epoch,
                opening=opening,
                context_window=0 if asked is None else asked.caps.context_window,
            )
        )

    async def _close(self, session: str) -> None:
        """Stop serving a session: its PTYs go back to the host, and its scratch goes with it.

        Scratch outlives a turn, so this is where it is reclaimed: the
        directories were made for this session and no other conversation could reach them, and keeping
        them until the host went down would hold the slots of sessions nobody has open any more.
        """
        declaration = self._declaration(session)
        declared = self.assembly.keys()
        self._forget_recovery(session)
        if declaration.key not in declared:
            return
        found = self._session(session)
        workspace = None if found is None else found.host.workspace
        _ = await self.assembly.evict(declaration.key)
        if workspace is not None:
            _ = workspace.temps.clear(owner=session)

    # -- what a client offers ------------------------------------------------------

    async def _offer(self, tools: tuple[OfferedTool, ...]) -> None:
        """Take what this client can run, or say one tool at a time why it was not taken.

        Attaching changes what every session in this kernel is shown, so nothing about it is silent:
        each refusal is an event with the rule it broke, and each session's tool set epoch moves once
        for the whole offer, whatever the number of tools.

        A second ``Offer`` on one connection replaces the first — the client is the same client, and
        what it can run is whatever it last said. An offer that attaches nothing and finds nothing
        attached is the one case that leaves the table alone: there is no change to count.
        """
        if CLIENT_OFFER not in self.link.manifest.caps:
            self._say(OfferRefused(reason=Refusal.NO_CAPABILITY))
            return
        before = self._offers_now()
        client = before.attached.id if before.attached is not None else f"c{before.issued + 1}"
        attached, refused = specs_from(client, tools, taken={spec.name for spec in self._specs})
        for name, reason in refused:
            self._say(OfferRefused(name=name, reason=reason))
        if not attached and (tools or before.attached is None):
            # Nothing was taken: either every tool offered was refused — and a refusal is not a
            # withdrawal — or the client offered nothing and there was nothing to withdraw.
            return
        offered = ClientOffers(
            id=client,
            tools=attached,
            resident=_resident(tools, attached),
            link=self.link,
        )
        issued = before.issued if before.attached is not None else before.issued + 1
        self._client_id = client if attached else None
        _ = await self.assembly.replace(
            self._offers.key,
            Declaration(
                Offers,
                instance=self.host,
                kwargs={"attached": offered if attached else None, "issued": issued},
            ),
        )
        self._retable(attached, offered.resident)
        await self._notice()

    def _retable(self, attached: tuple[ToolSpec, ...], resident: frozenset[str]) -> None:
        """Take what this client now serves, and let the next round build the table around it.

        A new table and a new executor, made lazily on the round that reads it: a turn in flight keeps
        the table it was asked with, so "a call runs with the tools the round was asked with" is true for
        the rounds already running, without anything having to check.
        """
        self._attached = attached
        self._resident = resident
        self._epoch += 1
        self._made = None
        self._made_key = None

    # -- what a round is given -----------------------------------------------------

    def table(self) -> tuple[ToolTable, ToolExecutor]:
        """The table this round is asked with: the program's tools, what a provider brought, and what a
        client offers.

        Rebuilt when either side moved — the process's set (a group materialised) or this connection's
        (an offer, a withdrawal) — and kept otherwise, because a table is what a round reads once and two
        rounds of one tool set must be the same bytes. The materialising handed to the executor is the
        process's own: a group a round asks for is brought up once for everybody.
        """
        tools = self._tools()
        if tools is not None:
            # A group whose server died, or said its list moved, is not something this round tells the
            # model it has: taking it out here is what makes the next ask a real ask.
            tools.reap()
        grew = 0 if tools is None else tools.version
        key = (grew, self._epoch)
        if self._made is None or self._made_key != key:
            base = self._specs if tools is None else tools.specs()
            available = () if tools is None else tools.available()
            gone = () if tools is None else tools.gone()
            catalog = ToolCatalog((*base, *self._attached), resident=(*RESIDENT, *self._resident))
            table = ToolTable(catalog=catalog, available=available, gone=gone)
            # The waiting a round is willing to do is the table's, and it is bound here because this is
            # where a round asks: a group still coming up must not hold one for longer than that.
            waiting = None if tools is None else partial(tools.materialise, wait=tools.wait)
            self._made = (table, ToolExecutor(table, materialise=waiting, subagents=self))
            self._made_key = key
        return self._made

    def _tools(self) -> Tools | None:
        """The process's tool table, or ``None`` for an assembly that has none — a hand-built one.

        Read from the assembly, because it is the process's: two
        connections to one kernel ask one table for a group, and that is the point of it being a
        component of the process.
        """
        found = self.assembly.instance(Declaration(Tools).key)
        return found if isinstance(found, Tools) else None

    # -- bringing back what a conversation asked for -------------------------------

    async def ready(self, session: str) -> None:
        """Wait until *session*'s groups are back, or until this program stops waiting for them.

        Shielded, because the wait is a turn's convenience and the work is the tree's: a turn stopped
        while its tools are still coming up stops waiting, and the groups arrive for whatever asks next.

        The bound is the file's ``[mcp] wait_seconds``, the same number a round gives an ask of its own, and
        it is a bound on the waiting here for the same reason: a conversation whose first request waited
        for three minutes could not tell a slow server from a broken one. What did not come back keeps
        coming, and the round after it arrives carries it.
        """
        pending = self._recovering.get(session)
        tools = self._tools()
        if pending is None or tools is None:
            return
        try:
            async with asyncio.timeout(tools.wait):
                _ = await asyncio.gather(asyncio.shield(pending), return_exceptions=True)
        except TimeoutError:
            return

    def brought(self, group: str) -> Brought | None:
        """What one group brought if this process has it up right now, or ``None`` while it does not."""
        tools = self._tools()
        return None if tools is None else tools.brought(group)

    def recovering(self) -> frozenset[str]:
        """The groups this process is bringing up right now."""
        tools = self._tools()
        return frozenset() if tools is None else tools.recovering()

    def _begin_recovery(self, session: str) -> None:
        """Start bringing back what this conversation asked for, without waiting for it.

        Started when the session is opened: ``Open`` has to answer now, and a
        session nobody talks to should not hold a connection open. What waits for it is the first round
        (:meth:`ready`), so the first request of a reopened conversation already has the tools it had.
        """
        self._recovering[session] = asyncio.create_task(self._recover(session))

    def _forget_recovery(self, session: str) -> None:
        """Stop bringing back a conversation's groups: it closed, or this connection left.

        What it costs is one group arriving for nobody — the materialising is the process's and is not
        cancelled with the wait — which is cheaper than a task per closed conversation.
        """
        pending = self._recovering.pop(session, None)
        if pending is not None:
            _ = pending.cancel()

    async def _recover(self, session: str) -> None:
        """Bring back every group this conversation asked for, in parallel, and say what did not come.

        The range is two sets and their difference: what the conversation asked for, against what this
        program can still bring up. A group on the wrong side of that is a group the program no longer
        has, which is a failure worth saying — silence would leave a model calling a name that will never
        answer again.

        Neither answer here refuses ``Open`` or fails a turn: the groups that came are in the table, and
        the ones that did not are one notice for the model to read. A recovery that raised would be a
        task nobody awaits, so nothing in it is allowed out.
        """
        try:
            await self._brought_back(session)
        except Exception:  # noqa: BLE001 — a background task that raised would print where nobody reads
            return

    async def _brought_back(self, session: str) -> None:
        """The work :meth:`_recover` does, in a body that may raise."""
        tools = self._tools()
        found = self._session(session)
        if tools is None or found is None:
            return
        available = {group for group, _summary in tools.available()}
        known = available | {group for group, _members in self.table()[0].catalog.groups()}
        failed: list[tuple[str, str]] = [(group, ABSENT) for group in sorted(found.disclosed - known)]
        wanted = sorted(found.disclosed & available)
        answers = await asyncio.gather(*(tools.materialise(group) for group in wanted), return_exceptions=True)
        brought = False
        for group, answer in zip(wanted, answers, strict=True):
            if isinstance(answer, BaseException):
                failed.append((group, UNAVAILABLE))
            elif not answer.specs:
                failed.append((group, EMPTY))
            else:
                brought = True
        if brought:
            # The block this conversation is asked with moved, and the fold is what the next process
            # reads its groups out of.
            _ = await found.notice_tools()
            _ = await found.host.trail.snapshot(session)
        if failed:
            text, summary = providers(failed)
            found.notices.say(PROVIDERS, text, summary=summary)

    async def _notice(self) -> None:
        """Tell every session this kernel serves that its tool set moved — once.

        The sessions are the ones admitted, which is the whole list: a session that arrived while the
        client was attached was born with these tools and has nothing to be told, and one that is not
        admitted has no tool set to have changed.
        """
        for session in self._sessions():
            _ = await session.notice_tools()

    def _offers_now(self) -> Offers:
        """What this host currently offers: the component, as it stands."""
        found = self.assembly.instance(self._offers.key)
        return found if isinstance(found, Offers) else Offers()

    # -- what a compaction writes --------------------------------------------------

    async def _route(self, session: str, route: str) -> None:
        """Point one session at a route, or say why nothing moved.

        Two refusals and no third: a session this kernel does not serve, and a name it does not have. An
        empty name is not a refusal — it is "this conversation is pointed nowhere", which is a state a
        client may put it back into; what asks next is then refused by a turn, not by this command. What
        the session ends up asking is answered as the name it now carries, because the host has no default
        of its own to fall back to.

        Nothing here asks the model anything or waits for a turn: the setting moves, and a turn already
        in flight keeps the route it started with — the change lands at the next request, which is the
        boundary that makes a mid-turn route change legal.
        """
        found = self._session(session)
        if found is None:
            self._say(RouteRefused(session=session, reason=Refusal.NO_SESSION))
            return
        known = found.host.routes
        if route and known.named(route) is None:
            self._say(RouteRefused(session=session, reason=Refusal.NO_ROUTE, route=route))
            return
        name, epoch = await found.set_route(route)
        asked = known.resolve(name)
        self._say(
            Routed(
                session=session,
                route="" if asked is None else asked.name,
                epoch=epoch,
            )
        )
        # A route that moved may not serve the model this conversation was asking for, so what it stands
        # at now is said again, resolved against the route it moved to.
        self._say_model(found)

    async def _persisting(self, session: str) -> None:
        """Write this conversation's route's table into the file, or say why the file was left alone.

        The ids come from the endpoint, because that is whose fact they are: a file's table says what room
        some ids get, and which ids exist is answered by ``GET {base}/models``. What goes into the file is
        therefore what the endpoint said, with the numbers a person had already chosen kept on the ids they
        still name — so a write-back adds ids and never throws away a decision somebody wrote down.

        The kernel writes the file it was started from, wherever that file is: a client connected over a
        socket asks here and the write happens on the machine serving it, which is the only machine where
        the answer means anything. Every refusal is either the endpoint's own or the writer's — a route
        that cannot be resolved is one the file does not declare, and an endpoint that cannot be reached is
        a listing that never arrived.

        **The asking is a task of its own.** An endpoint may take as long as it likes and this connection
        has other work to hear: a command awaited here would hold the lane, and a `cancel` would wait
        behind a network round trip it has nothing to do with. What the answer needs is the number
        on the command, and the task inherits it.
        """
        found = self._session(session)
        if found is None:
            self._say(SessionRefused(session=session, reason=Refusal.NO_SESSION))
            return
        route = found.host.routes.resolve(found.route)
        if found.host.writing is None or route is None:
            name = "" if route is None else route.name
            self._say(PersistRefused(session=session, route=name, problem=PersistProblem.NO_FILE))
            return
        writing = asyncio.create_task(self._writing_back(session, route))
        self._background.add(writing)
        writing.add_done_callback(self._background.discard)

    async def _writing_back(self, session: str, route: Route) -> None:
        """Ask one endpoint for its ids, write them into the file, and say what became of it.

        The endpoint is asked **outside** the connection's turn and the file is written inside it: the wait
        is on another machine and nothing this tree holds changes because of it, while the write and the
        table it replaces are one step that no command of this connection may stand in the middle of.
        """
        try:
            offered = await route.listed(timeout=LISTED_TIMEOUT)
        except ModelFailed as failed:
            self._say(PersistRefused(session=session, route=route.name, problem=_listing_problem(failed)))
            return
        described = route.described(offered)
        async with self.serial:
            found = self._session(session)
            if found is None or found.host.writing is None:
                self._say(PersistRefused(session=session, route=route.name, problem=PersistProblem.NO_FILE))
                return
            written = found.host.writing.write_models(route.name, described, route.unlisted)
            if written.problem is not None:
                self._say(PersistRefused(session=session, route=route.name, problem=written.problem))
                return
            # What the file now says is what this tree answers from the next question on: the ids came
            # from the endpoint, they were just written, and asking the endpoint again to learn what this
            # call already knows would be a second answer to one question.
            found.host.routes = found.host.routes.with_models(route.name, described)
            self._say(Persisted(session=session, route=route.name, path=written.path))

    async def _model(self, session: str, model: str) -> None:
        """Point one session at a model of its route, or say why nothing moved.

        One refusal: a session this kernel does not serve. Everything else is the endpoint's to answer,
        because the file lists what a person wanted to name and a gateway may serve more.
        """
        found = self._session(session)
        if found is None:
            self._say(SessionRefused(session=session, reason=Refusal.NO_SESSION))
            return
        _ = await found.set_model(model)
        self._say_model(found)

    async def _compact(
        self,
        session: str,
        begin_after: str | None,
        replaces: tuple[str, str] | None,
        text: str,
    ) -> None:
        """Write one summary entry, or say why nothing was written.

        **Not a turn**, and that is the whole shape of it: a summary is one row, so a compaction neither
        takes the session's single turn slot nor waits for whoever holds it — a chat and a compaction can
        be in the journal at once, which is what the entry granularity is for.

        ``begin_after=None`` is the ordinary case: the summary is a root, so the conversation continues
        past the whole stretch it stands for. Naming an entry keeps that much of the prefix on the chain
        instead, and naming nothing at all is refused by the journal, whose own sentence is passed on
        unchanged — a parent pointer into nothing is one fact and it is already said once.

        ``replaces`` is bookkeeping, and it names two entries of *this* conversation
        reads it — so a name that is not here would be a claim nothing could ever check
        again. It is refused the way the parent pointer is, before anything is written.
        """
        found = self._session(session)
        if found is None:
            self._say(CompactRefused(session=session, reason=Refusal.NO_SESSION))
            return
        if not text:
            self._say(CompactRefused(session=session, reason=Refusal.NOTHING_TO_KEEP))
            return
        if replaces is not None:
            missing = [named for named in replaces if await found.host.trail.entry(session, named) is None]
            if missing:
                self._say(CompactRefused(session=session, reason=Refusal.NOT_A_SPAN, entry=missing[0]))
                return
        try:
            entry = await found.host.trail.append(
                session, Summary(text=text, replaces=replaces), begin_after=begin_after
            )
        except ValueError:
            self._say(CompactRefused(session=session, reason=Refusal.NO_SUCH_ENTRY, entry=begin_after or ""))
            return
        _ = await found.note_history()
        self._say(Compacted(session=session, entry=entry.id, chars=len(text)))

    async def _export(self, session: str, begin_after: str | None) -> None:
        """Write this conversation out as a document, or say why nothing was written.

        A projection, so nothing moves: the messages the next turn would be given are written to the
        document store and answered with the handle that reaches them back. ``begin_after`` names where
        to read from — ``None`` is the end of the conversation — and the kernel writes no files of its
        own, because a path in a command would be a write behind the policy every tool goes through.

        What a person gets is :class:`DocumentStored`, the same event a tool result earns when it is too
        long to send: a document was kept, and its handle is the way back to it.
        """
        found = self._session(session)
        if found is None:
            self._say(ExportRefused(session=session, reason=Refusal.NO_SESSION))
            return
        trail = found.host.trail
        end = begin_after
        if end is None:
            head = await trail.head(session)
            end = None if head is None else head.id
        try:
            messages = await trail.derive(session, end)
        except ValueError:
            self._say(ExportRefused(session=session, reason=Refusal.CHAIN_BROKEN, entry=end or ""))
            return
        if not messages:
            self._say(ExportRefused(session=session, reason=Refusal.NOTHING_TO_EXPORT))
            return
        transcript_text = transcript(messages)
        if len(transcript_text) > MAX_TEXT_CHARS:
            self._say(
                ExportRefused(session=session, reason=Refusal.TOO_BIG, chars=len(transcript_text), limit=MAX_TEXT_CHARS)
            )
            return
        kept = await found.host.documents.put(
            session, transcript_text, summary=f"conversation exported ({len(messages)} messages)"
        )
        self._say(DocumentStored(session=session, document=kept.id, chars=kept.chars))

    async def _prune(self, session: str, targets: tuple[str, ...], reason: str) -> None:
        """Write one entry saying these entries are no longer shown, or say why nothing was written.

        The prune goes where the conversation ends — its parent is the current head — because that is the
        only placement a projection can honour: a turn continues from the entry it is given and walks up
        from there, so a prune written anywhere else would hide nothing from the turn that follows it.
        That also makes the prune the new head, which is what a client's cursor moves to.

        Every target is checked before anything is written: a list naming one entry this session does not
        have writes nothing at all, because a prune that half happened is a history nobody can account
        for.

        What the model is told about it is a line the session *owes*: the command may arrive while a turn
        is in flight, and a message appended inside a round would sit between an answer and its results.
        So the elision is one sentence on the next boundary, and a
        history that stops showing something stops quietly no more.
        """
        found = self._session(session)
        if found is None:
            self._say(PruneRefused(session=session, reason=Refusal.NO_SESSION))
            return
        if not targets:
            self._say(PruneRefused(session=session, reason=Refusal.NOTHING_TO_PRUNE))
            return
        trail = found.host.trail
        for target in targets:
            if await trail.entry(session, target) is None:
                self._say(PruneRefused(session=session, reason=Refusal.NO_SUCH_TARGET, entry=target))
                return
        head = await trail.head(session)
        entry = await trail.append(
            session,
            Withheld(targets=targets, reason=reason, by=BY_PERSON),
            begin_after=None if head is None else head.id,
        )
        # What the model is told is owed and written at the next boundary: a prune may land while a turn
        # is in flight, and a message appended inside a round would sit between an answer and its results.
        found.notices.say(
            ELIDED,
            elided(len(targets), by=BY_PERSON, reason=reason),
            summary=elision_summary(len(targets), by=BY_PERSON),
        )
        # The conversation under the prompt moved, so the number a provider cache keys on moves with it:
        # a prune is one of the things that makes a prefix miss, and a miss nobody counted is a miss
        # nobody can account for.
        _ = await found.note_history()
        self._say(Pruned(session=session, entry=entry.id, targets=targets, reason=reason))

    # -- turns ---------------------------------------------------------------------

    async def _turning(self, command: Submit | Retry | Steer) -> None:
        """The three commands about a turn: one that starts it, one that asks again, and one that joins it.

        The two that start a turn go through :meth:`_submit`, so "one turn at a time in a session" and the
        kernel's own ceiling answer a retry exactly as they answer a message. A steer joins the turn that
        is already running, and has nothing to join when there is none.
        """
        match command:
            case Submit(session=session, text=text, kind=kind, begin_after=begin_after):
                await self._submit(session, text, kind, begin_after)
            case Retry(session=session, begin_after=begin_after):
                await self._retry(session, begin_after)
            case Steer(session=session, text=text):
                self._steer(session, text)

    def _steer(self, session: str, text: str) -> None:
        """Give a person's line to the turn that is running, or say there is no turn to give it to.

        Nothing here awaits: the line goes into a queue the running turn reads at its own seam, so the
        command lane is free again at once — a line said to a turn must not hold the lane that a
        ``Cancel`` arrives on. A conversation with nothing in flight is told so, because a line that went
        nowhere is worse than a line that was refused: the person's next message is a message of its own.
        """
        found = self._session(session)
        if found is None:
            self._say(TurnRefused(session=session, reason=Refusal.NO_SESSION, holder=0))
            return
        live = found.turns()
        if not live:
            self._say(TurnRefused(session=session, reason=Refusal.NOTHING_TO_STEER, holder=0))
            return
        found.steers.append(text)

    async def _retry(self, session: str, begin_after: str | None) -> None:
        """Ask the model again from the chain's end,.

        A retry that names no place continues where the conversation stands, which is what "again" means;
        a conversation with nothing in it has nothing to ask again, and is told so, with no request
        carrying an empty history.
        """
        found = self._session(session)
        if found is None:
            self._say(TurnRefused(session=session, reason=Refusal.NO_SESSION, holder=0))
            return
        if begin_after is None:
            head = await found.host.trail.head(session)
            if head is None:
                self._say(TurnRefused(session=session, reason=Refusal.NOTHING_TO_RETRY, holder=0))
                return
            begin_after = head.id
        await self._start(found, session, "", TurnKind.RETRY, begin_after)

    async def _submit(self, session: str, text: str, kind: TurnKind, begin_after: str | None) -> None:
        """Start a turn in the background, or say why no turn started.

        In the background because :meth:`run`'s ``async for`` is the only place a ``Cancel`` is read: a
        turn awaited inline would hold the command lane, and Ctrl+C would arrive as a message nobody was
        listening for — the one bug this whole shape exists to make impossible.

        One turn at a time per session. Two would interleave in one journal, and while a forest allows
        that, a frontend's cursor does not: it continues one chain. A compaction *written by a person* is
        not a turn at all — it is one row, written where commands are, so the narrower rule ("a chat and a
        compaction may coexist") is already true without anything being relaxed here. A compaction a
        *model* writes is a turn (``kind=COMPACT``): it is a request, it costs what a request costs, and
        it takes this slot like any other. ``holder`` names the turn in the way, so a client can say
        "waiting on turn 7", with no message invented.

        A turn is also refused when the kernel is already running as many as it may, which is a different
        answer from ``busy``: that one is about *this* conversation, and the ceiling is about the process.
        Nothing is queued for either — a turn that cannot start is said so at once.
        """
        found = self._session(session)
        if found is None:
            self._say(TurnRefused(session=session, reason=Refusal.NO_SESSION, holder=0))
            return
        if kind in _KERNELS_OWN:
            # Two kinds are this kernel's to start and never a client's to name: a goal turn is the plan
            # saying the work is not done, and a retry is a person saying "ask again" through the command
            # of that name. An aside is a client's to ask for — it is a message that writes
            # nothing the conversation keeps — so it arrives here as a ``Submit``.
            self._say(TurnRefused(session=session, reason=_KERNELS_OWN[kind], holder=0))
            return
        await self._start(found, session, text, kind, begin_after)

    async def _start(self, found: Session, session: str, text: str, kind: TurnKind, begin_after: str | None) -> None:
        """What every turn takes, whoever asked it: a model to ask, the session's one slot, a place in the
        kernel's budget — and then a task of its own.

        It is separate from :meth:`_submit` because a retry is this kernel's own kind: what a client may
        not name, the kernel may start, and the checks afterwards are the same ones either way.
        """
        if not found.host.model.installed:
            self._say(TurnRefused(session=session, reason=Refusal.NO_MODEL, holder=0))
            return
        route = found.host.routes.resolve(found.route)
        if route is not None and route.asking(found.model) is None:
            # Nothing to ask: this conversation never chose a model of its route, or the file no longer
            # lists the one it chose. Refused before a turn begins, so no prompt is built for a request
            # that has no id to carry. A tree with no route at all is a different absence, and it
            # is answered where the request is built.
            self._say(TurnRefused(session=session, reason=Refusal.NO_MODEL, holder=0))
            return
        live = found.turns()
        if live:
            self._say(TurnRefused(session=session, reason=Refusal.BUSY, holder=live[0].turn_id))
            return
        turned = await self._begun(found, session, kind, begin_after)
        if turned is None:
            return
        task = asyncio.create_task(self._turn(turned, text))
        self._turns.add(task)
        task.add_done_callback(self._turns.discard)

    async def _begun(self, found: Session, session: str, kind: TurnKind, begin_after: str | None) -> TurnCtx | None:
        """Start the turn, or say why there is none: an entry that is not there, or a kernel at its ceiling.

        The two refusals are different facts and are said as such: ``no-such-entry`` is about the argument
        a client sent, and ``too-many-turns`` is about this kernel's budget — a client that switches on
        the reason can retry one and must not retry the other.
        """
        try:
            return await found.begin_turn(asker=self._asker, begin_after=begin_after, kind=kind)
        except ValueError:
            self._say(TurnRefused(session=session, reason=Refusal.NO_SUCH_ENTRY, entry=begin_after or ""))
            return None
        except TooManyTurns as refused:
            self._say(TurnRefused(session=session, reason=Refusal.TOO_MANY_TURNS, limit=refused.limit))
            return None

    async def _turn(self, turned: TurnCtx, text: str) -> None:
        """Run one turn to its end, and then whatever the goal switch says about the next one.

        A turn that raised has already announced that it ended badly and has already stopped being the
        session's live turn — the runner's ``finally`` does both — so there is nothing left to close
        here. Letting the exception out of the task instead would only hand it to a task nobody awaits,
        where the loop's default handler would print it onto the terminal the kernel is not allowed to
        write to.

        The chain is here, because this is where a turn is *started*: a goal turn
        is one more turn, with its own address, its own cost and its own end row. A retry is the other
        kind of link, and it comes first: a turn that could not reach the model is asked again before
        anything reads what it left, and a plan that was waiting on it is not switched off by a failure
        the world may lift.
        """
        paused: Paused | None = None
        while True:
            runner = TurnRunner(turned, giving=self)
            try:
                end = await runner.run(text, paused=paused)
            except Exception:  # noqa: BLE001 — a turn's failure is reported as an event
                return
            retried = await self._retried(turned, end)
            if retried is not None:
                turned, text, paused = retried
                continue
            following = await self._following(turned, end)
            if following is None:
                return
            turned, text = following, ""

    async def _retried(self, turned: TurnCtx, end: TurnEnd) -> tuple[TurnCtx, str, Paused] | None:
        """The turn a failure asks for, when the world is what failed, and how long it waits first.

        Five kinds are tried again, and each is the world's answer: an endpoint
        that timed out, one that was busy, one that is metering this caller, a stream that stopped early, and
        a connection that never carried the request. What is left is left where it is — a turn somebody
        stopped is an end of its own, a request written wrong meets the same refusal however often it is
        sent, and an answer nobody here could read is this build and the endpoint's version disagreeing
        and not a moment passing.

        An aside and a compaction are left alone whatever the trouble was: the turn a retry starts asks the
        chain an ordinary question, which is neither the summary a compaction owes the log nor a reading
        that writes nothing.

        The wait is the ladder's, and the endpoint's own number wins when it asked for more: a meter that
        says sixty seconds knows something the ladder does not. It is capped like every other wait here,
        because a number the other side chose is still a number this side waits out.

        How deep the run already is comes off the log, and not out of a session: the attempts at the
        tail of the chain are the turns that were asked and got nothing, so a kernel restarted halfway
        up the ladder carries on from where the last process left it, and ``/trajectory`` answers "how
        many times was this tried" without a second bookkeeping place.

        A turn that cannot be started at all — an entry that is gone, this process at its ceiling — is
        the same answer as no retry: nothing is said and nothing is queued.
        """
        if end.failure not in RETRIED or turned.kind in NOT_RETRIED:
            return None
        session = turned.session
        made = await self._attempts(session)
        if not again(turned.host.retry_depth, made - 1):
            return None
        try:
            started = await session.begin_turn(asker=turned.asker, begin_after=end.ends_at, kind=TurnKind.RETRY)
        except ValueError, TooManyTurns:
            return None
        waited = waiting(made, asked=end.after)
        return started, "", Paused(attempt=made, seconds=waited, depth=turned.host.retry_depth)

    async def _attempts(self, session: Session) -> int:
        """How many turns in a row have been asked and got no answer, read off the log's tail.

        An attempt is a root, written beside the conversation, so the tail is where
        the count lives: after the last turn that ran to its own end, every attempt belongs to the run
        of failures this one is part of. Reading it costs one pass over the log and remembers nothing,
        which is what makes the number survive a restart.
        """
        count = 0
        for row in reversed(await session.host.trail.entries(session.session_id)):
            if isinstance(row.payload, Attempt):
                count += 1
            elif isinstance(row.payload, TurnEnded) and row.payload.reason:
                continue
            else:
                break
        return count

    async def _following(self, turned: TurnCtx, end: TurnEnd) -> TurnCtx | None:
        """The turn a goal asks for, or ``None`` when nothing should be started.

        Seven answers, in two kinds. **Not this time** — the switch is off, a person typed while this turn
        was finishing, or the turn was an aside or a compaction — is a moment where the plan is not what is
        being asked about, so nothing is written: a switch somebody threw has to survive somebody saying a
        word beside it.

        **The chain is over** is the other five, and each is a way of not insisting: the plan is finished
        (:attr:`~plyngent.kernel.session.Session.unfinished`, which is open work and nothing else), the turn
        was stopped or failed (an end other than the empty reason), it acted on nothing — a model that
        answered without calling anything has nothing a second turn could carry on from — it has driven as
        many turns as this program allows, or the plan is broken down less deeply than the floor a plan may
        drive from. Each of them writes the switch back to ``off`` and says so, which is what keeps a plan
        nobody can act on from leaving "goal on" on the screen forever.

        A pause waiting to be recorded is the one thing that is neither: the kernel promised a turn for it,
        so it drives one more whatever the floor says, and that turn is where the plan records it.

        A turn that cannot be started at all — an entry that is gone, a kernel already at its ceiling — is
        neither: it is this process's ceiling, so the switch is left as it is.
        """
        session = turned.session
        if not session.goal or turned.kind in (TurnKind.ASIDE, TurnKind.COMPACT) or session.turns():
            return None
        if end.reason or not end.acted or not session.unfinished:
            return await self._stopped(session)
        if turned.host.goals and session.goals >= turned.host.goals:
            return await self._stopped(session)
        if not session.pause_asked and session.todos.top_depth() < session.goal_depth:
            return await self._stopped(session)
        try:
            started = await session.begin_turn(asker=turned.asker, begin_after=end.ends_at, kind=TurnKind.GOAL)
        except ValueError, TooManyTurns:
            return None
        _ = await session.land_pause(turn=started.turn_id)
        return started

    async def _stopped(self, session: Session) -> None:
        """Turn the switch off because the chain this turn belonged to is over, and say both out loud.

        The row and the event are one act: a person who reads "the plan waits" is reading the setting the
        next turn will obey, and a client that only heard the event would draw a switch this kernel is not
        holding.
        """
        _ = await session.set_goal(GoalMode.OFF)
        self._say_goal(session)

    # -- the addresses -------------------------------------------------------------

    def _declaration(self, session: str) -> Declaration:
        """How a session with this id is declared: under the host, with the id as its tail."""
        return Declaration(Session, instance=f"{self.host}/{session}", kwargs={"session_id": session})

    def _host(self) -> Host | None:
        """The host this kernel serves under, or ``None`` when the assembly has it down.

        What a read of another conversation needs and a served session does not: seeding writes rows for
        a session this kernel has not admitted, so the journal is reached through the host, since there
        is no session to point at it.
        """
        found = self.assembly.instance(Declaration(Host, instance=self.host).key)
        return found if isinstance(found, Host) else None

    def _session(self, session: str) -> Session | None:
        """The live session with this id, or ``None``.

        A cancel naming a session this kernel does not serve is not an error: it is a message that
        arrived too late or from a frontend that guessed, and both are answered by doing nothing.
        """
        found = self.assembly.instance(self._declaration(session).key)
        return found if isinstance(found, Session) else None

    def _sessions(self) -> tuple[Session, ...]:
        """Every session this *tree* serves, in the order they were admitted.

        The same walk a listing does, narrowed to this host: sessions are declared as ``ws/name``, so the
        qualifier is what tells one tree's conversation from another's. A bare identity match would find
        every tree's, and an offer made to one tree would tell the others their tool set moved.
        """
        identity = Declaration(Session).identity
        declared = self.assembly.keys()
        prefix = f"{self.host}/"
        found = [
            self.assembly.instance(key)
            for key in declared
            if key.identity == identity and key.instance.startswith(prefix)
        ]
        return tuple(session for session in found if isinstance(session, Session))

    async def _served(self) -> tuple[ListedSession, ...]:
        """Every conversation this journal holds, and where each one ends.

        A listing answers two questions at once because a person has both: which conversations exist, and
        which entry each of them can be continued from. The set is the **journal's**:
        a conversation outlives the connection, the process and the turn, and one nobody has opened since
        is exactly the one somebody is looking for.

        What the journal has nothing for is a conversation that has been opened, and it
        is listed too, at the end, with no head — "I am here" is a fact about a conversation before
        anything is said in it, and a listing that hid it would hide the session a person just made.
        """
        host = self._host()
        if host is None:
            return ()
        held = await host.trail.sessions()
        listed: list[tuple[str, str, str]] = []
        for name in held:
            state = await host.trail.state_of(name)
            listed.append((name, await self._head(host.trail, name), state.get("name", "")))
        gone = set(held)
        for session in self._sessions():
            if session.session_id in gone:
                continue
            # An open conversation the journal does not list is either one nothing was said in yet — which
            # is "I am here" and belongs in the listing — or one somebody deleted, which does not.
            rows = await host.trail.entries(session.session_id)
            if any(kind_of(row.payload) == DELETED_TAG for row in rows):
                continue
            listed.append((session.session_id, "", session.name))
        return tuple(ListedSession(session=name, head=head, name=called) for name, head, called in listed)

    @staticmethod
    async def _head(trail: Trail, session: str) -> str:
        """Where one conversation ends: the newest entry a turn may grow from, or nothing.

        The newest entry is always a leaf — a child would have arrived after it — so this is a place a
        turn may grow. Which branch a frontend is reading stays
        the frontend's own state.
        """
        entry = await trail.head(session)
        return "" if entry is None else entry.id

    # -- the children this conversation opens --------------------------------------

    async def spawn(self, parent: str, request: OpenRequest) -> Child:
        """Make one child of *parent*, start its first round, and answer the record the parent keeps.

        Three things happen in one order and each can fail without leaving anything behind: a place is
        taken (which is where a full conversation is refused), a conversation of its own is admitted to the
        journal, and a turn is started on it with nobody to ask. A place that was taken and then not kept
        goes back, so a child that could not be made costs the parent nothing.

        The child is given a table that only reads, and it is given nobody to ask: a question it cannot put
        comes back as an answer saying no one was there, which is what makes an unattended round report what
        it was blocked on and not hang. Every write is therefore refused inside the child rather than by a
        rule somebody has to remember, and what a parent may grant later is one table away.
        """
        host = self._host()
        if host is None:
            msg = "no host is up, so no child can be made"
            raise RuntimeError(msg)
        nursery = host.nursery
        placement = nursery.begin(parent, intention=request.intention, branch=request.branch)
        owner = self._session(parent)
        await self._reserved(owner, placement)
        session_id = f"{parent}/{placement.child.number}-{secrets.token_hex(3)}"
        try:
            if placement.cost is Room.ESCALATED:
                await nursery.tally(parent).authorize(request)
            _ = await self.assembly.admit(self._declaration(session_id))
        except BaseException:
            placement.drop()
            raise
        found = self._session(session_id)
        if found is None:
            placement.drop()
            msg = f"the assembly admitted {session_id} without a conversation behind it"
            raise RuntimeError(msg)
        try:
            if owner is not None:
                route, model = owner.route, owner.model
                _ = await found.set_route(route)
                _ = await found.set_model(model)
            initial = nursery.delivery(parent, request.prompt)
            if owner is not None:
                await owner.remember_said(nursery.said)
                await owner.remember_delivery(initial, session_id)
            turned = await found.begin_turn(asker=NoSink())
        except BaseException:
            placement.drop()
            raise
        found.host.workspace.temps.relate(session_id, parent)
        child = nursery.settle(parent, placement.kept().number, State.RUNNING, session=session_id)
        found.inbox.append(initial)
        giving = _ChildGiving(_reading_table(self.table()[0]), self)
        task = asyncio.create_task(self._child(turned, giving, parent, child.number))
        nursery.attach(parent, child.number, task, partial(self._stopping, turned))
        if owner is not None:
            await owner.remember_child(child.number, child)
        return child

    @staticmethod
    async def _reserved(owner: Session | None, placement: Placement) -> None:
        """Write the reservation down before the child exists, so a restart cannot hand its number out."""
        if owner is None:
            return
        try:
            await owner.remember_child(placement.child.number)
        except BaseException:
            placement.drop()
            raise

    async def _settle_messages(self, session: Session) -> None:
        for item in session.accepted:
            sender = self._session(item.sender)
            if sender is not None:
                await sender.forget_deliveries((item,))

    @staticmethod
    async def _stopping(turned: TurnCtx) -> None:
        """Stop one child's round the way a person stopping a turn does, and wait until it has stopped.

        Cancelling the task around a round ends the waiting and leaves the model request being made, because
        a turn's call runs under a scope of its own. This is the token that scope listens to, so this is what
        stops the request.
        """
        address = turned.turn_address()
        _ = turned.cancel.fire(address, CancelReason.USER)
        _ = await turned.cancel.settle(address)

    async def send(self, parent: str, number: int, prompt: str) -> None:
        """Accept the message before yielding to the worker or a competing close."""
        host = self._host()
        if host is None:
            msg = "host unavailable"
            raise RuntimeError(msg)
        nursery = host.nursery
        group = nursery.owner_of(parent) or parent
        child = nursery.find(group, number)
        if child is None:
            msg = f"no subagent {number} belongs to this conversation"
            raise LookupError(msg)
        if child.session == parent:
            msg = "a child cannot send a message to itself"
            raise RuntimeError(msg)
        session = self._session(child.session) if child.session else None
        if session is None or child.state in SHUT:
            msg = f"subagent {number} is {child.state}"
            raise RuntimeError(msg)
        owner = self._session(group)
        source = self._session(parent)
        if owner is None or source is None:
            msg = "the sending group has closed"
            raise RuntimeError(msg)
        delivery = nursery.delivery(parent, prompt)
        await owner.remember_said(nursery.said)
        await source.remember_delivery(delivery, child.session)
        current = nursery.find(group, number)
        if current is None or current.state in SHUT:
            await source.forget_deliveries((delivery,))
            msg = f"subagent {number} has closed"
            raise RuntimeError(msg)
        session.inbox.append(delivery)
        self._continue_child(group, number)

    async def _stop_follow(self, session: Session) -> None:
        for turn in session.turns():
            await self._stopping(turn)

    async def _follow(self, session: Session, parent: str, number: int) -> None:
        try:
            head = await session.host.trail.head(session.session_id)
            giving = _ChildGiving(_reading_table(self.table()[0]), self)
            turned = await session.begin_turn(asker=NoSink(), begin_after=head.id if head else None)
        except Exception as error:  # noqa: BLE001 — report startup failure to the owner
            self._failed(parent, number, type(error).__name__, ())
            session.host.nursery.ended(parent, number, State.FAILED, type(error).__name__)
            self._lost(session, number)
            return
        await self._child(turned, giving, parent, number)

    def tally(self, group: str) -> Tally:
        """The count *group* is held against, read through the host the group lives in."""
        host = self._host()
        if host is None:
            msg = "host unavailable"
            raise RuntimeError(msg)
        return host.nursery.tally(group)

    def hears(self, sender: str, reply_to: str, text: str) -> None:
        host = self._host()
        source = self._session(sender)
        target = source.replies.get(reply_to) if source else None
        heard = self._session(target) if target else None
        if host is None or heard is None:
            msg = f"no live sender for {reply_to}"
            raise LookupError(msg)
        nursery = host.nursery
        number = nursery.number_of(sender)
        group = nursery.owner_of(sender)
        if number is None or group is None:
            msg = "only a member can reply to a delivery"
            raise RuntimeError(msg)
        if target != group and all(c.session != target or c.state in SHUT for c in nursery.listing(group)):
            msg = "the sender has closed"
            raise RuntimeError(msg)
        heard.notices.from_child(number, reply_to, text)

    def listing(self, group: str) -> tuple[Child, ...]:
        """Every child of *group* that is still open, oldest first."""
        host = self._host()
        if host is None:
            msg = "host unavailable"
            raise RuntimeError(msg)
        return host.nursery.listing(group)

    async def watching(self, group: str, numbers: tuple[int, ...], *, wait: float) -> tuple[Child, ...]:
        """The records of *numbers*, answered as soon as one of them stopped or is asking."""
        host = self._host()
        if host is None:
            msg = "host unavailable"
            raise RuntimeError(msg)
        return await host.nursery.until_moved(group, numbers, wait=wait)

    async def snapshot(self, group: str, number: int) -> tuple[Child, tuple[AnyMessage, ...]] | None:
        """One child of *group*, and its visible history pinned to one head while its round continues."""
        host = self._host()
        if host is None:
            msg = "host unavailable"
            raise RuntimeError(msg)
        child = host.nursery.find(group, number)
        if child is None:
            return None
        if not child.session:
            return child, ()
        trail = host.trail
        head = await trail.head(child.session)
        if child.state is State.CLOSED:
            # A released place and the outcome of its last turn are independent facts.
            entries = await trail.entries(child.session)
            end = next((row.payload for row in reversed(entries) if row.turn), None)
            if not isinstance(end, TurnEnded) or end.reason == UNENDED:
                outcome = "interrupted"
            elif end.failure or end.reason == FAILED:
                outcome = f"failed: {end.failure or end.reason}"
            elif end.reason:
                outcome = f"cancelled: {end.reason}"
            else:
                outcome = "completed"
            child = child.with_outcome(outcome)
        return child, () if head is None else await trail.derive(child.session, head.id)

    async def dismiss(self, parent: str, number: int) -> Child:
        """Stop one child of *parent* and give its place back, once it has stopped.

        The answer is the record, so a parent reads where the child ended: closing one that had already
        finished is the same answer as closing one still working, and a parent that retried a call it never
        read cannot hand one place back twice.
        """
        host = self._host()
        if host is None:
            msg = "no host is up, so no child can be stopped"
            raise RuntimeError(msg)
        child = host.nursery.find(parent, number)
        session = self._session(child.session) if child is not None and child.session else None
        try:
            return await host.nursery.close(parent, number)
        finally:
            if session is not None:
                self._lost(session, number)

    async def _child(self, turned: TurnCtx, giving: _ChildGiving, parent: str, number: int) -> None:
        """Run one child's first round to its end, and say where it ended.

        The state is moved here rather than by whoever reads the record, because a child that ends has
        ended whether or not anyone is looking: a parent that comes back finds the answer already written.
        A round that was cancelled out of its wait is a turn that stopped, which is not a failure of the
        child's work.
        """
        nursery = turned.host.nursery
        session = turned.session
        saying = session.inbox.pop(0)
        session.accepted.append(saying)
        session.received(saying)
        try:
            end = await TurnRunner(turned, giving=giving).run(saying.prompt)
        except asyncio.CancelledError:
            nursery.ended(parent, number, State.CANCELLED)
            raise
        except Exception as error:  # noqa: BLE001 — the record is the report, and a child never fails its parent's turn
            why = type(error).__name__
        else:
            if end.failure is None:
                await self._settle_messages(session)
                nursery.ended(parent, number, State.COMPLETED)
                self._continue_child(parent, number)
                return
            why = str(end.failure)
        taken = [one.sender for one in session.accepted]
        await self._settle_messages(session)
        self._failed(parent, number, why, tuple(taken))
        nursery.ended(parent, number, State.FAILED, why)
        self._continue_child(parent, number)

    def _failed(self, parent: str, number: int, why: str, senders: tuple[str, ...]) -> None:
        """Tell the owner it failed and tell whoever handed it the work, once each.

        A parent coordinating the count and a conversation waiting on its own task need different words: the
        owner is told which child failed, and a sender that is not the owner is told that what it handed over
        did not finish.
        """
        for who in dict.fromkeys((parent, *senders)):
            session = self._session(who)
            if session is not None:
                session.notices.child_failed(number, why, mine=who == parent)

    def _lost(self, session: Session, number: int) -> None:
        """Tell every sender whose message will never be read, once each.

        A message the kernel has taken over is a promise, so a child that closes with one still waiting is
        the one case where nothing else would ever say what became of it.
        """
        taken = list(session.inbox)
        session.inbox.clear()
        for who in dict.fromkeys(one.sender for one in taken):
            found = self._session(who)
            if found is not None:
                found.notices.child_unread(number)

    def _continue_child(self, parent: str, number: int) -> None:
        host = self._host()
        if host is None:
            return
        child = host.nursery.find(parent, number)
        if child is None or child.state not in ENDED:
            return
        session = self._session(child.session)
        if session is not None and session.inbox:
            host.nursery.resume(parent, number)
            task = asyncio.create_task(self._follow(session, parent, number))
            host.nursery.attach(parent, number, task, partial(self._stop_follow, session))


@final
class _ChildGiving:
    """What one child's rounds are asked and answered with: a table that only reads.

    It is a table built once and held, because a child is not given the deal a session gets — nothing is
    brought into it while it runs, and no group it asks for arrives later. What that leaves out is the
    recovery a session waits for at its first round: a child has asked for nothing in an earlier process,
    so the wait is over before it starts.
    """

    __slots__ = ("_executor", "_table")

    def __init__(self, table: ToolTable, subagents: Spawning) -> None:
        self._table = table
        self._executor = ToolExecutor(table, subagents=subagents)

    def table(self) -> tuple[ToolTable, ToolExecutor]:
        """The one table this child is asked with, and the executor behind it."""
        return (self._table, self._executor)

    async def ready(self, session: str) -> None:
        """Answer at once: a child asks for no group before its first round, so there is nothing to wait for."""
        _ = session

    def brought(self, group: str) -> Brought | None:
        """Nothing is being brought up: this child's table does not grow."""
        _ = group
        return None

    def recovering(self) -> frozenset[str]:
        """No group of this child's is on its way, which is what a round reads to stop saying it is."""
        return frozenset()


def _reading_table(parent: ToolTable) -> ToolTable:
    """The table a child is given: what the parent has that reads the world, and files in its own scratch.

    Read as a property of each tool rather than as a list of names, because a list is what falls behind the
    catalog: a tool that changes nothing and reaches no keyboard, no terminal, no network and no client is
    the definition of what can be left alone with a child. ``subagent_*`` is taken out even where it only
    reads, so a child cannot open children of its own.

    Everything kept is resident, so the whole set arrives in the child's first request. Disclosure is about a
    catalog too large to send; this one is a handful of tools, and a child spending a round asking for
    ``fs`` would be spending a model request on what the parent already decided. A writing tool is kept only
    when the whole of its reach is a path, because the executor confines those to the child's scratch. A
    tool script is kept because its program can call only the tools in this table, with every step coming
    back through the same confinement and approval checks.
    """
    catalog = parent.catalog
    kept = tuple(spec for name in catalog.names() if (spec := catalog.get(name)) is not None and _child_may(spec))
    return ToolTable(catalog=ToolCatalog(kept, resident=[spec.name for spec in kept]), available=(), gone=())


SCRATCH_WRITES = frozenset(
    {
        "new_temporary_workspace",
        "write_file",
        "edit_replace",
        "edit_lineno",
        "create_directory",
        "copy_path",
        "move_path",
        "delete_path",
    }
)
"""What a child may change: only tools whose entire reach is a path the executor confines to its scratch."""


CONSULTS = frozenset({"subagent_send", "subagent_notice", "subagent_status", "subagent_list"})
"""What a child keeps of its owner's subagent tools: it may ask, watch and read, and may not open or close.

Named, because the difference is a decision about who manages the group and not a property a tool carries:
opening and closing spend the owner's places, and a place is the owner's to spend.
"""


def _child_may(spec: ToolSpec) -> bool:
    """Whether one tool may be handed to a child: it reaches nobody but this machine, and any writes it
    makes are confined to the child's own scratch."""
    if spec.name in CONSULTS:
        return True
    if spec.name == "run_toolscript":
        # Its program can call only the tools in this table, and every step returns through the same
        # confinement and approval checks; a plan that writes still puts its one DANGER question, which
        # a child has nobody to answer.
        return True
    if spec.name in SCRATCH_WRITES:
        return spec.uses == Res.PATHS
    if spec.mutates != Mutation.NONE:
        return False
    if spec.uses & (Res.EXEC | Res.PTY | Res.NET | Res.HUMAN | Res.CLIENT):
        return False
    return not spec.name.startswith("subagent_")


def _unfinished(entries: Sequence[Entry]) -> tuple[int, ...]:
    """Which turns of this conversation have rows and no end row of their own.

    A value: a turn that is running right now has no end row
    for the same reason a turn a killed process left behind does not, and which of the two it is is a
    different question with its own read (``Turns``). What this answers is the one thing a journal can:
    which turns in *this* log nothing has yet said the end of.
    """
    ended = {entry.turn for entry in entries if entry.kind == TURN_ENDED_TAG}
    return tuple(sorted({entry.turn for entry in entries if entry.turn} - ended))


def _listing_problem(failed: ModelFailed) -> PersistProblem:
    """What a listing that never arrived means, as the word this wire already has for it.

    Two kinds, and the difference is what a person does next: an endpoint that answered something this
    build cannot read has a gateway to check (``INVALID``), and one that refused the request or could not
    be reached at all has a route to look at (``REFUSED``).
    """
    return PersistProblem.INVALID if failed.failure is Failure.PROTOCOL else PersistProblem.REFUSED


def _resident(offered: Iterable[OfferedTool], attached: tuple[ToolSpec, ...]) -> frozenset[str]:
    """Which names are resident: the ones the offer says are, and only the ones that were taken.

    A refusal has to be able to keep the flag out of the set: a client that offered a resident tool the
    kernel declined would otherwise leave a name that is always there and never exists.
    """
    names = {spec.name for spec in attached}
    return frozenset(tool.name for tool in offered if tool.resident and tool.name in names)
