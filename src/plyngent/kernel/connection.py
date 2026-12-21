"""One connection, however many trees it is looking at: which one a command reaches, and what it hears back.

A kernel serves a set of trees that grows while it runs, and a client may work in any of them over
one connection: that is the whole of why this module exists as a thing of its own. What it does is three
answers:

* **Which tree a command or a read means.** A value names one with ``workspace``, spelled as the greeting
  spells a tree's path; the empty name is the tree this connection declared on its first frame. Naming a
  tree nothing has opened is not an error the connection can recover from by guessing — opening is
  ``Open``'s job and only its own — so a command is refused with :class:`~plyngent.wire.event.Refusal`
  and a read is answered with the empty value of its kind.
* **What a client is told.** Events, questions and the two faces of the link are the connection's; what
  happens in a tree is said by that tree's
  :class:`~plyngent.kernel.serving.Serving`, which stamps the tree onto every event.
* **When it is over.** One lane read per thing that arrives, one task for the reads, and one goodbye:
  :meth:`stop` says the kernel is leaving and ends the lanes, which is why it belongs here and to no one
  tree.
* **When a tree goes away.** ``CloseWorkspace`` is the one command about a tree
  conversation, so it is answered here: what it takes away is the serving it would otherwise have been
  handed to, and every connection holding one is told.

The trees are found through a *foundry* — a callable that hands back a tree this process serves, opening
one it does not, or saying which of the three structural refusals applies. It is a callable, because
opening a tree is the composition root's decision: it is the only place that knows how a tree is declared
and what a process may hold at once.
"""

from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

from composat import Declaration

from plyngent.kernel.answers import answering, stamped
from plyngent.kernel.providing import Tools, ToolSet
from plyngent.kernel.serving import Serving
from plyngent.wire.command import CloseWorkspace, Open
from plyngent.wire.event import KernelLeaving, Refusal, WorkspaceClosed, WorkspaceRefused
from plyngent.wire.manifest import PROTOCOL_VERSION
from plyngent.wire.query import PluginRow, Plugins, PluginState, PluginTable, ServerRow, Servers, ServerTable

if TYPE_CHECKING:
    from collections.abc import Sequence

    from composat import Assembly

    from plyngent.kernel.providing import ToolProvider
    from plyngent.kernel.toolspec import ToolSpec
    from plyngent.wire.bind import Bind
    from plyngent.wire.command import AnyCommand
    from plyngent.wire.link import KernelSide
    from plyngent.wire.query import AnyQuery, AnyReply


class TreeRef(NamedTuple):
    """One tree, as the wire names it and as the assembly does.

    Two spellings because they answer two questions: ``path`` is what a client names a tree by and what
    an event carries, while ``qualifier`` is the prefix every component of that tree is declared under
    (``ws``, ``ws2``) and therefore the prefix a session's address has. They are not derivable from each
    other — the qualifier is a counter, the path is wherever the tree is — so both are passed around.
    """

    path: str
    qualifier: str


class Foundry(Protocol):
    """Where a connection finds a tree, how one that is not there yet comes to exist, and how one goes."""

    async def find(self, where: str) -> TreeRef | Refusal:
        """The tree at ``where``, opening it if this process can, or the reason it will not be opened."""
        ...

    async def close(self, where: str) -> tuple[str, ...] | Refusal:
        """Close the tree at ``where`` and answer the conversations that went with it, or the reason not."""
        ...


class Connection:
    """One connection to a kernel: the link, the trees it is reading, and the one loop both share.

    The trees are made as they are first named, and each is kept until the process stops or a command
    closes it: a tree opened on a client's behalf is not closed by that client leaving, because the
    conversations in it are not the client's. What *is* the client's ends here — its
    membership of each tree's audience (:meth:`~plyngent.kernel.serving.Serving.end`), and its offer of
    tools.
    """

    assembly: Assembly
    link: KernelSide
    _foundry: Foundry
    _specs: tuple[ToolSpec, ...]
    _bound: str
    _servings: dict[str, Serving]
    serial: asyncio.Lock
    _pending: dict[int, asyncio.Task[None]]
    _reads: set[asyncio.Task[None]]
    _stopped: bool

    def __init__(
        self,
        assembly: Assembly,
        *,
        link: KernelSide,
        foundry: Foundry,
        specs: tuple[ToolSpec, ...],
    ) -> None:
        self.assembly = assembly
        self.link = link
        self._foundry = foundry
        self._specs = specs
        self._bound = ""
        self._servings = {}
        # Every command and every read this connection is doing, by number and as a set: a task of its own
        # apiece, because what one of them waits for may be another machine and the lanes must not.
        self._pending = {}
        self._reads = set()
        # The connection's turn: one command at a time, in the order they arrived, and a write-back
        # takes it again for the stretch that writes. Never held across a wait on another machine.
        self.serial = asyncio.Lock()
        self._stopped = False

    # -- the loop ------------------------------------------------------------------

    async def run(self) -> None:
        """Be this connection's kernel until the client stops asking, then let every tree go.

        The first thing it does is read what the client declared itself to be, because a connection this
        kernel cannot read is not one it may serve: a client that speaks another version of the contract
        has not sent a command these shapes describe, and a client that says nothing has agreed to
        nothing. Both are answered the same way — the connection ends before a session exists — and
        neither is answered *in words*, because a refusal would have to be written in the contract, and
        this is the one case where the two ends have not agreed about it. The kernel's own version is in
        the greeting, so which of the two is out of date is the client's to say.

        The loop ends for one of two reasons and both mean the same thing here: the client closed the
        connection, or :meth:`stop` did. Either way the questions in flight have already been refused by
        the link, and the only thing left to undo is who was watching what.

        Reads are on their own task, because they are on their own lane and because a read must not wait
        behind a turn: a client asking what it may reach is answered while a model is still thinking, and
        neither question is the other's business.

        A command and a read are each a task of their own, and for the same reason the turn is: what one
        of them waits for may be another machine, and a `cancel` that arrived behind a network round trip
        would be a message nobody was in time to hear. What that costs is a receipt the client has to keep
        itself — an answer says which command it belongs to (:mod:`plyngent.kernel.answers`).
        """
        declared = await self.link.declared()
        if declared is None or declared.protocol_version != PROTOCOL_VERSION:
            self.link.close()
            return
        await self._declared(declared)
        rebinding = asyncio.create_task(self._rebinding())
        reading = asyncio.create_task(self._reading())
        try:
            async for command in self.link.commands():
                await self._dispatch(command)
        finally:
            for task in (rebinding, reading):
                _ = task.cancel()
            _ = await asyncio.gather(rebinding, reading, return_exceptions=True)
            await self._finishing()
            await self._leaving()

    async def _finishing(self) -> None:
        """Take back every task this connection started: nothing of theirs is owed to a client that left.

        The work is stopped, for the reason :meth:`plyngent.kernel.link.Link.close`
        stops a question: an answer to it has nowhere to go, and a write-back that was waiting on an
        endpoint would hold this process open for as long as that endpoint liked.
        """
        reading = tuple(self._reads)
        pending = tuple(self._pending.values())
        for task in (*pending, *reading):
            _ = task.cancel()
        _ = await asyncio.gather(*pending, *reading, return_exceptions=True)
        self._pending.clear()
        self._reads.clear()

    async def _rebinding(self) -> None:
        """Take a client's later declarations: the same client, saying which tree it means now.

        A declaration carries no receipt, so nothing here answers one — what changes is only what a value
        that names no tree means from then on. A version this kernel does not speak is ignored: the
        connection already exists, and the first frame is where that question was answered.
        """
        async for bind in self.link.bindings():
            if bind.protocol_version == PROTOCOL_VERSION:
                await self._declared(bind)

    async def _declared(self, bind: Bind) -> None:
        """Take what a client said it is: the tree it means, in both places that need to agree about it.

        Reading the declaration is also when this connection *joins* that tree's audience, before it has
        asked for anything: a frontend that connects is watching, and a second frontend on one tree that
        only heard events after its first command would be a viewer of half the conversation. A
        tree that is not open yet is one nothing can be watched in — joining it happens when ``Open``
        opens it.
        """
        self._bound = _named(bind.workspace)
        self.link.bound = self._bound
        _ = await self._tree(self._bound)

    def stop(self, reason: str = "") -> None:
        """Leave: say so, then close the lanes the loop is reading.

        ``KernelLeaving`` first, because D20 makes "the kernel is going down" an event
        to catch: a client that sees its event lane end knows why it ended. One goodbye per connection and
        not one per tree, because a connection is what ended.
        """
        if self._stopped:
            return
        self._stopped = True
        self.link.emit(KernelLeaving(reason=reason))
        self.link.close()

    async def _leaving(self) -> None:
        """Leave every tree's audience: what this connection was watching ends with it."""
        for serving in self._servings.values():
            await serving.end()
        self._servings.clear()

    # -- which tree ----------------------------------------------------------------

    async def _dispatch(self, command: AnyCommand) -> None:
        """Start one command in a task, having taken this connection's turn.

        The lock is taken **here**, in the lane, so that commands are handled in the order they arrived
        whatever each of them waits for inside: a client's `offer` before its first `submit` is a promise
        about what that turn is given, and a `close-workspace` sent after an `open` is about the tree the
        open named. The task owns the release, which is what lets the lane go on reading while a body is
        in the middle of something — and a command whose answer comes later (a write-back) says which
        command it was by the number the link stamped on it.

        The turn is the *connection's*, and it is handed to every tree's serving as well: a write-back
        takes it again for the stretch that writes, and that stretch is a change to this tree like any
        command. One lock, because ordering is one property — what one client sent, in the order it
        sent it.
        """
        found: Serving | Refusal | None = None
        if not isinstance(command, CloseWorkspace):
            found = await self._tree(command.workspace, opening=isinstance(command, Open))
        _ = await self.serial.acquire()
        task = asyncio.create_task(self._handled(command, found))
        self._pending[command.id] = task
        task.add_done_callback(partial(self._forgotten, command.id))

    def _forgotten(self, number: int, task: asyncio.Task[None]) -> None:
        """Take one finished command off the table, and take its outcome with it.

        A command reports its own refusals and turns report their own failures, so an exception here is
        this kernel's own mistake, and it has nowhere to go that a person may read: the kernel does not
        write to a terminal. It is retrieved and dropped, the same treatment a turn's task gets.
        """
        _ = self._pending.pop(number, None)
        if not task.cancelled():
            _ = task.exception()

    async def _handled(self, command: AnyCommand, found: Serving | Refusal | None) -> None:
        """Give one command to the tree it names, or say which tree it could not reach.

        The refusal names the tree the command *meant*: a connection that declared its tree sends values
        with no tree in them, and a sentence about the tree that was refused is the one a person can act
        on. Closing a tree is the one command that does not reach one, since what it takes away is
        the serving it would have been given.
        """
        answering(command.id)
        try:
            if isinstance(command, CloseWorkspace):
                await self._closing(command)
            elif isinstance(found, Serving):
                await found.handle(command)
            else:
                meant = _named(command.workspace) or self._bound
                reason = found if isinstance(found, Refusal) else Refusal.NO_WORKSPACE
                self.link.emit(stamped(WorkspaceRefused(session=command.session, workspace=meant, reason=reason)))
        finally:
            self.serial.release()

    async def _closing(self, command: CloseWorkspace) -> None:
        """Close one tree, or say why this connection will not.

        An empty name means the tree this connection declared, and it means nothing when it declared none:
        closing whatever happens to be open would be the guess every other empty name refuses, and
        a connection with no tree of its own has not said which one it is done with.
        """
        meant = _named(command.workspace) or self._bound
        closed: tuple[str, ...] | Refusal = Refusal.NO_WORKSPACE
        if meant:
            closed = await self._foundry.close(meant)
        if isinstance(closed, Refusal):
            self.link.emit(stamped(WorkspaceRefused(session=command.session, workspace=meant, reason=closed)))

    async def forget(self, workspace: str) -> None:
        """Stop watching a tree this kernel is closing: what this connection held there ends with it.

        Awaitable and told apart from :meth:`_leaving`, because the two happen at different times: a tree
        goes down while its journal is still open, so leaving its audience has to be finished before the
        kernel takes that tree's components away.
        """
        serving = self._servings.pop(workspace, None)
        if serving is not None:
            await serving.end()

    def workspace_closed(self, workspace: str, sessions: tuple[str, ...]) -> None:
        """Say that a tree is gone, and which conversations went with it.

        Said to every connection: a greeting is a snapshot, so the
        client that never touched this tree is the one whose next command would otherwise name a tree the
        greeting still listed.
        """
        self.link.emit(WorkspaceClosed(workspace=workspace, sessions=sessions))

    async def _reading(self) -> None:
        """Answer every read this client asks, each in a task of its own, until its lane ends.

        A task apiece for the reason a command has one, and one more: a read that waits on an endpoint
        (`listed`) must not stand in front of the reads behind it. Which answer is which is the number on
        it (:meth:`plyngent.kernel.link.Link.replied`), so the order they finish in says nothing.
        """
        async for query in self.link.queries():
            task = asyncio.create_task(self._replied(query))
            self._reads.add(task)
            task.add_done_callback(self._reads.discard)

    async def _replied(self, query: AnyQuery) -> None:
        """Answer one read, and hand it back on the lane it arrived on."""
        _ = self.link.replied(await self._answered(query))

    async def _answered(self, query: AnyQuery) -> AnyReply:
        """Give one read the answer it asks for.

        ``Plugins`` is the one read that is not about a tree: a plugin is a component of the
        process, so it is answered here, where the process's assembly is — handing it to a tree's serving
        would make a tree nobody opened answer "no plugins", which would be a lie about this program.
        Everything else goes to the tree it names, and a tree nothing opened answers the empty value of
        its kind.
        """
        if isinstance(query, Plugins):
            return self._plugins(query)
        if isinstance(query, Servers):
            return self._servers(query)
        found = await self._tree(query.workspace)
        if isinstance(found, Refusal):
            return Serving.nothing(query)
        return await found.answered(query)

    def _plugins(self, query: Plugins) -> PluginTable:
        """What this program was started with, read out of the assembly as it stands.

        Derived: ``up`` is the assembly's own answer at this moment, and the groups are the
        providers' own lists, so there is no second table to keep in step with a plugin that was declared
        after this connection was made.
        """
        tools = self.assembly.instance(Declaration(Tools).key)
        grown = tools if isinstance(tools, Tools) else None
        rows: list[PluginRow] = []
        declared = self.assembly.keys()
        for key in declared:
            if not issubclass(self.assembly.declaration(key).component_class, ToolSet):
                continue
            found = self.assembly.instance(key)
            declared = found if isinstance(found, ToolSet) else None
            providers = () if declared is None else declared.providers
            rows.append(
                PluginRow(
                    name=key.instance,
                    origin="" if declared is None else declared.origin,
                    brought=str(key),
                    state=_state_of(providers, grown),
                    groups=tuple(dict.fromkeys(one.group for one in providers)),
                )
            )
        return PluginTable(id=query.id, plugins=tuple(rows))

    def _servers(self, query: Servers) -> ServerTable:
        """What every group this process can give is doing, and the names each was handed.

        Read out of the providers themselves, for the reason the plugin table is: a group that is up, one
        that failed and one nothing has asked for differ in what each provider knows, and a second table
        here would be a second answer to keep in step. A provider with nothing to say about itself says
        nothing, which is what the program's own tools do.
        """
        tools = self.assembly.instance(Declaration(Tools).key)
        grown = tools if isinstance(tools, Tools) else None
        rows = (
            ()
            if grown is None
            else tuple(
                ServerRow(name=one.name, state=one.state, tools=one.tools, given=one.given, said=one.said)
                for one in grown.reports()
            )
        )
        return ServerTable(id=query.id, servers=rows)

    async def _tree(self, given: str, *, opening: bool = False) -> Serving | Refusal:
        """The serving for the tree ``given`` names, or the reason there is none.

        Only ``Open`` opens: a command that names a tree nothing has opened is answered with a refusal,
        because opening a tree is a change a client asks for by name
        asking about a conversation. Everything else reaches a tree that is already up.

        A name that is empty *and* undeclared is not a refusal, because a kernel serving one tree has one
        tree a client that named none can only mean: the foundry answers that one, and answers nothing
        ambiguous when there are several.
        """
        name = _named(given) or self._bound
        found = self._servings.get(name)
        if found is not None:
            return found
        if not opening and name:
            return Refusal.NO_WORKSPACE
        looked = await self._foundry.find(name)
        if not isinstance(looked, TreeRef):
            return looked
        return self._serving(looked)

    def _serving(self, looked: TreeRef) -> Serving:
        """This connection's half of one tree, made the first time it is named and joined once.

        Idempotent, because a tree may be named again by any later command: what a second naming gets is
        the same object, already listening.
        """
        found = self._servings.get(looked.path)
        if found is not None:
            return found
        serving = Serving(
            self.assembly,
            host=looked.qualifier,
            workspace=looked.path,
            link=self.link,
            specs=self._specs,
            serial=self.serial,
        )
        serving.begin()
        self._servings[looked.path] = serving
        return serving


def _state_of(providers: Sequence[ToolProvider], tools: Tools | None) -> PluginState:
    """What became of one plugin's groups, in the three words there are.

    ``up`` is "any of its tools are in the table": a plugin that has arrived can be
    asked for its other groups, and a read that said "absent" about it would be telling a person to
    reinstall something that is working. ``recovering`` is the one state in between — asked for, not
    answered yet — and it is why the read exists at all: without it, "not yet" and "never" look alike.
    """
    groups = {one.group for one in providers}
    if not groups:
        return PluginState.UP
    if tools is None:
        return PluginState.ABSENT
    if any(up for group, up in tools.states() if group in groups):
        return PluginState.UP
    return PluginState.RECOVERING if groups & tools.recovering() else PluginState.ABSENT


def _named(where: str) -> str:
    """One spelling of a tree: a path as the greeting would write it, or the empty name for "no tree".

    Resolving here is what makes "the same tree, spelled two ways" one tree: a client that sends
    ``/a/b`` once and ``/a/b/`` later is looking at one tree, and a
    relative path resolves against this process's directory — which is what makes a single-run kernel's
    own tree reachable by ``.``.
    """
    return "" if not where else str(Path(where).expanduser().resolve())
