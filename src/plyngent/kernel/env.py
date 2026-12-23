"""What one tool call may reach: the resources its tool declared, and its own address.

A handler is handed this, and that is the whole design of it. A resource a tool did not
declare must not merely be "not to be touched" — it must not be *reachable*, so that reading it fails at
the top of the handler, with the attribute's own name, and no call that has already started changing
something fails somewhere inside it. The declaration then answers "what does this tool touch" without
anybody reading its source.

Three things are always there, because they are the address: which session the call belongs to, which
route the conversation is speaking on, and the cancellation scope a piece of work under it is stopped
through. A question's place is not a fourth: it is built from the call's own
address plus the segment the asker names (:meth:`Env.ask`), so no caller can put a question under
somebody else's turn. Everything else is one property per resource, granted by the flag.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, final, override

from plyngent.kernel.access import AccessMode
from plyngent.kernel.client import NO_CLIENT
from plyngent.kernel.file_decisions import FileDecisions
from plyngent.kernel.redact import Redaction
from plyngent.kernel.toolspec import Mutation, Res
from plyngent.kernel.versions import browse
from plyngent.wire.query import Versions

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping
    from pathlib import Path

    from plyngent.kernel.approvals import Approved
    from plyngent.kernel.cancel import Scope, Segments
    from plyngent.kernel.catalog import ToolView
    from plyngent.kernel.client import Client
    from plyngent.kernel.documents import Documents
    from plyngent.kernel.executor import ToolExecutor
    from plyngent.kernel.model import AnyMessage
    from plyngent.kernel.net.policy import NetPolicy
    from plyngent.kernel.net.web import Engines
    from plyngent.kernel.providing import Brought
    from plyngent.kernel.pty.policy import PtyPolicy
    from plyngent.kernel.pty.registry import PtyRegistry
    from plyngent.kernel.reads import Reads
    from plyngent.kernel.session import Plan, Session, TurnCtx
    from plyngent.kernel.skills import Skills
    from plyngent.kernel.subagents import Child, Nursery, OpenRequest, Spawning, Tally
    from plyngent.kernel.toolresult import ToolResult
    from plyngent.kernel.workspace import Workspace
    from plyngent.wire.ask import AnyAnswer, AnyAsk, AskSite

ASKING: Res = Res.HUMAN | Res.EXEC | Res.PTY | Res.NET
"""The resources that may put a question to a person, and why each of them does.
``HUMAN`` is the tool that *is* the question. ``EXEC`` is a command whose danger only the command
policy can judge, so the tool has to be able to ask about the one program it is about to start.
``PTY`` is a live process, where a write cannot be taken back and asking first is the only way to
have agreed to it. ``NET`` is a request that leaves this machine: whether it may be made is a judgement
about a destination nobody can see from the arguments alone. Those four are not four spellings
of one thing: they are the reasons a tool legitimately asks a person, and a tool with none cannot.
They grant one verb (:meth:`Env.ask`) because the reason is about *whether* a tool may ask
which of the four questions it has.
"""


@final
class Mine:
    """One conversation's children, as a tool sees them: the parent filled in, so a call cannot name another.

    The two verbs are the protocol's, less the identity they took: what a tool says is *what* it wants done,
    and *whose* child it is was decided when the environment was built.
    """

    __slots__ = ("_group", "_parent", "_spawning")

    def __init__(self, parent: str, group: str, spawning: Spawning) -> None:
        self._parent = parent
        self._group = group
        self._spawning = spawning

    @property
    def session(self) -> str:
        """The conversation asking: what a listing marks as ``you``."""
        return self._parent

    @property
    def group(self) -> str:
        """Whose numbers these are: a child speaks to its siblings by the numbers its owner gave them."""
        return self._group

    async def spawn(self, request: OpenRequest) -> Child:
        """Make one child of this conversation and start its first round."""
        return await self._spawning.spawn(self._parent, request)

    async def send(self, number: int, prompt: str) -> None:
        """Hand one message to a child of this group, and let the kernel see it delivered."""
        await self._spawning.send(self._parent, number, prompt)

    def notice(self, reply_to: str, text: str) -> None:
        """Say something to a member of this group without starting its turn."""
        self._spawning.hears(self._parent, reply_to, text)

    async def dismiss(self, number: int) -> Child:
        """Stop one child of this conversation and give its place back, once it has stopped."""
        return await self._spawning.dismiss(self._parent, number)

    def listing(self) -> tuple[Child, ...]:
        """Every child of this group that is still open, oldest first."""
        return self._spawning.listing(self._group)

    async def watching(self, numbers: tuple[int, ...], *, wait: float) -> tuple[Child, ...]:
        """The records of *numbers*, answered as soon as one of them stopped or is asking."""
        return await self._spawning.watching(self._group, numbers, wait=wait)

    async def snapshot(self, number: int) -> tuple[Child, tuple[AnyMessage, ...]] | None:
        """One child of this group, and its visible history pinned to one head."""
        return await self._spawning.snapshot(self._parent, number)

    def tally(self) -> Tally:
        """The count this group is held against: the owner's, wherever the question came from."""
        return self._spawning.tally(self._group)


@final
class Env:
    """One call's world: its address, plus whatever its declaration granted.

    Built by the executor from the specification, once per call, and never stored: a value that outlived
    the call would be a second way to reach the same resources that no declaration is checked against.
    """

    __slots__ = (
        "_accounted",
        "_ctx",
        "_dispatch",
        "_materialise",
        "_script_files",
        "_segments",
        "_subagents",
        "_tool",
        "_tools",
        "_uses",
        "step_ids",
    )

    def __init__(
        self,
        ctx: TurnCtx,
        uses: Res,
        segments: Segments,
        *,
        tool: str,
        tools: ToolView,
        materialise: Callable[[str], Awaitable[Brought]] | None = None,
        dispatch: ToolExecutor | None = None,
        subagents: Spawning | None = None,
    ) -> None:
        self._ctx = ctx
        self._script_files: FileDecisions | None = None
        self._uses = uses
        # This call's place in the turn's address, as its segments — ``("tool-1",)``, and ``("tool-3", "s1")``
        # for one step of a program. Segments, because a cancellation segment may hold no
        # slash, and being a path is what lets a step be addressed under the call that runs it.
        self._segments = segments
        # The tool being run, which is what a question asked from here is recorded under: "somebody
        # asked" is not an audit until it says who.
        self._tool = tool
        # What this session can reach, as the round it runs in saw it. Handed in, because the answer
        # belongs to one round's request and nothing here may ask twice.
        self._tools = tools
        # The one way to ask this process for a group that is not up yet. Handed in, because the table
        # is the process's and the view is this round's: what a call may ask *for* is not what it may
        # reach.
        self._materialise = materialise
        # What runs one call for a tool that runs other calls: the executor this environment was built
        # by, so a program's step goes through the same envelope as any other call.
        self.step_ids: list[str] = []
        self._dispatch = dispatch
        # What a parent does with its children. Handed in for the reason every reach is: the kernel side of
        # making one is the host's, and a tool that opens a conversation says so in its declaration.
        self._subagents = subagents
        # Whether every step dispatched from here that could change the workspace has kept its version.
        # A step that changed something without one makes this false, and the caller sweeps behind it.
        self._accounted = True

    @property
    def steps_accounted(self) -> bool:
        """Whether the dispatched steps already keep every workspace change they could have made."""
        return self._accounted

    # -- the address, which is not a resource --------------------------------------

    @property
    def session(self) -> str:
        """Which session this call belongs to, for a tool that records its owner (a terminal does)."""
        return self._ctx.session.session_id

    @property
    def session_key(self) -> str:
        """This conversation's stable identity, for a decision that is kept for it and nothing else."""
        return self._ctx.session.session_key

    @property
    def route(self) -> str:
        """Which of the host's routes this conversation is speaking on, or nothing when it never chose.

        Part of the address: it is the channel the turn is answerable on, which is
        what a web engine asks about when it decides whose account pays for a search. A route's *name* is
        not a credential — the key is the route's own and never leaves it.
        """
        return self._ctx.session.route

    @property
    def turn(self) -> int:
        """Which turn this call belongs to — the same number its results are written under.

        Part of the address, and a tool asks for it when "now" and "the next turn" are two different
        answers: a plan that records something at the next turn has to know which one it is in.
        """
        return self._ctx.turn_id

    @property
    def plan(self) -> Plan:
        """Whether this conversation asks before it writes, and how long one of its questions waits.

        Part of the address in the sense :attr:`route` is: it is what this conversation is doing, not a
        resource a tool is granted. The gate reads it to decide how long its own question waits and how
        its refusal reads; the executor puts the question for a writing call and reads the session
        itself.
        """
        return self._ctx.session.plan

    @property
    def reads(self) -> Reads:
        """What this turn has already shown with line numbers.

        A record of the turn: it is here, because the turn is
        this call's address, and because a record on the turn cannot outlive it or be shared with
        another one.
        """
        return self._ctx.reads

    def scope(self, *segments: str) -> Scope:
        """The cancellation handle for one piece of work under this call."""
        return self._ctx.scope(*self._segments, *segments)

    def address(self, *segments: str) -> AskSite:
        """Where something asked from here belongs: under this call, under this turn.

        The place half of the address, for the two things that leave the process and come back — a
        question to a person (:meth:`ask`) and a call to a client — so both are put where the call is
        and neither can guess.
        """
        return self._ctx.site(*self._segments, *segments)

    @override
    def __repr__(self) -> str:
        return f"Env({'/'.join(self._segments)}, {self._uses})"

    # -- what the declaration grants -----------------------------------------------

    @property
    def workspace(self) -> Workspace:
        """The paths this call resolves and changes. Granted by :attr:`Res.PATHS`."""
        self._granted(Res.PATHS, "workspace")
        return self._ctx.host.workspace

    async def versions(self, *, action: str, version: str, older: str, path: str, limit: int) -> str:
        self._granted(Res.PATHS, "versions")
        query = Versions(
            session=self.session,
            cursor=self._ctx.observation_cursor,
            action=action,
            version=version,
            older=older,
            path=path,
            limit=limit,
        )
        return await browse(self._ctx.host, query, reads=self._ctx.reads)

    def resolve(self, path: str | Path, need: AccessMode = AccessMode.WRITE) -> Path:
        """Resolve *path* the way every path tool does: with this conversation's own grants.

        The one way to ask, so that a path a person allowed once resolves the same way in every tool —
        and so that no tool has to remember to pass a table it cannot reach. ``scratch`` is the same
        conversation's own temporary workspaces, which is the only scratch this call may reach: one
        conversation cannot read another's. Granted by :attr:`Res.PATHS`, because the grants
        belong to a path tool.
        """
        self._granted(Res.PATHS, "resolve")
        return self._ctx.host.workspace.resolve(
            path, need, grants=self._ctx.session.grants, scratch=self._ctx.session.session_id
        )

    @property
    def scratch(self) -> str:
        """Which conversation's scratch space this call belongs to.

        The name a temporary workspace is made for, and the one whose directories :meth:`resolve` will
        reach: a scratch belongs to whoever asked for it, so the tool that makes one has to say who is
        asking. Granted by :attr:`Res.PATHS`.
        """
        self._granted(Res.PATHS, "scratch")
        return self._ctx.session.session_id

    @property
    def grants(self) -> Mapping[Path, AccessMode]:
        """Which paths outside the workspace this conversation may reach, and how far.

        The same table :meth:`resolve` reads, for the one tool that adds to it: a tool that may resolve
        a path outside the root is the only one that can say what is still missing.
        """
        self._granted(Res.PATHS, "grants")
        return self._ctx.session.grants

    async def grant(self, path: Path, need: AccessMode) -> bool:
        """Allow *need* on *path* for the rest of this conversation; ``False`` when it already did."""
        self._granted(Res.PATHS, "grant")
        return await self._ctx.session.grant(path, need)

    @property
    def trash_enabled(self) -> bool:
        """Whether a delete goes to the system trash where a human can take it back.

        A path tool's question, so :attr:`Res.PATHS` answers it: the
        only tools that can ask it are the ones that delete paths.
        """
        self._granted(Res.PATHS, "trash_enabled")
        return self._ctx.host.trash_enabled

    @property
    def pty(self) -> PtyRegistry:
        """The terminals this host owns. Granted by :attr:`Res.PTY`."""
        self._granted(Res.PTY, "pty")
        return self._ctx.host.pty

    @property
    def pty_policy(self) -> PtyPolicy:
        """Which live sessions have already been agreed to. Granted by :attr:`Res.PTY`."""
        self._granted(Res.PTY, "pty_policy")
        return self._ctx.host.pty_policy

    @property
    def tools(self) -> ToolView:
        """What this session can reach, and what it has not been shown. Granted by :attr:`Res.TOOLS`.

        A view: a tool may see the set it is part of, and may not reach every tool
        this kernel has — that difference is the whole point.
        """
        self._granted(Res.TOOLS, "tools")
        return self._tools

    async def materialise(self, group: str) -> Brought:
        """Ask this process to bring one group up, and answer the tools that arrived.

        The same resource as :attr:`tools`, because it is the same fact seen from the other side: what a
        session may reach is the view, and what it may ask *for* is the table the view was built from.
        Only ``tool_require`` may ask, and a group that is already up costs nothing — the table dedups
        the work, so two calls of one round that ask for one group open it once.
        """
        self._granted(Res.TOOLS, "materialise")
        if self._materialise is None:
            msg = "materialise is not reachable from an environment built without a process table for it"
            raise AttributeError(msg)
        return await self._materialise(group)

    @property
    def subagents(self) -> Mine:
        """What makes and stops this conversation's children. Granted by :attr:`Res.SUBAGENT`.

        The parent's identity is filled in here, because a tool cannot be trusted with it and does not need
        it: the environment knows which conversation it belongs to, and another parent's child is not this
        call's to reach.
        """
        self._granted(Res.SUBAGENT, "subagents")
        if self._subagents is None:
            msg = "subagents is not reachable from an environment built without a host's nursery behind it"
            raise AttributeError(msg)
        return Mine(self.session, self._group(), self._subagents)

    async def dispatch(self, name: str, arguments: str, *, step: int) -> ToolResult:
        """Run one call a program asked for, named as a step under this call. Granted by :attr:`Res.TOOLS`.

        The one way a tool reaches another call of the same executor, so that a step goes through the same
        envelope as a round's call — arguments read, paths held, locks taken, version kept — and nothing
        about a call is implemented twice. It is declared for the reason every reach is: what a tool may do
        is what it said it does, and a tool that runs programs says so.
        """
        self._granted(Res.TOOLS, "dispatch")
        if self._dispatch is None:
            msg = "dispatch is not reachable from an environment built without an executor behind it"
            raise AttributeError(msg)
        if self._script_files is None:
            self._script_files = FileDecisions(self._ctx.host.workspace.root)
        result = await self._dispatch.one(
            self._ctx, name, arguments, segments=(*self._segments, f"s{step}"), script=self._script_files
        )
        self.step_ids.extend(result.effects.step_ids)
        spec = self._tools.get(name)
        if (
            spec is not None
            and spec.mutates & Mutation.WORKSPACE
            and not (result.effects.revision or result.effects.unswept)
        ):
            self._accounted = False
        return result

    @property
    def engines(self) -> Engines:
        """The web engines this host was given, or an empty table.

        Granted by :attr:`Res.NET`, because it is the other half of what a network tool reaches: a tool
        that reads a page through somebody else's network is still a tool that touches a network, and one
        resource is what the declaration is about.
        """
        self._granted(Res.NET, "engines")
        return self._ctx.host.engines

    async def remember(self, row: Approved) -> None:
        """Write one answer into this workspace's own file. Granted by :attr:`Res.EXEC`.

        Narrow on purpose: what a tool keeps here is a row about something a person agreed to while a
        program was being started — a hook script somebody read — and the row is what keeps the next
        process from putting the same question. A call that is not starting anything has nothing to
        remember, which is why this is not part of the broader history the session keeps.
        """
        self._granted(Res.EXEC, "remember")
        await self._ctx.host.trail.approve(row)

    @property
    def session_state(self) -> Session:
        """What this session knows about itself, and the one way to add to it. Granted by :attr:`Res.HISTORY`.

        The name says "the record": what a tool may reach here is the
        conversation's own memory — which groups it has been shown, what its plan is — and adding to it
        is an append to the journal, which is why it takes the same flag as anything else that reads
        history.
        """
        self._granted(Res.HISTORY, "session_state")
        return self._ctx.session

    @property
    def redaction(self) -> Redaction:
        """What takes a credential out of text on its way into the store. Granted by :attr:`Res.DOCUMENT`.

        The executor covers what a result carries and runs after the handler, so by then a body too long
        for the conversation is already written down: the file is the one reader that pass never reaches.
        Granted with the store because it is the same act — what may write a body is what has to say that
        nothing in it was left behind.
        """
        self._granted(Res.DOCUMENT, "redaction")
        return Redaction.over(self._ctx.host.routes)

    @property
    def documents(self) -> Documents:
        """Where a body too long for the conversation is kept. Granted by :attr:`Res.DOCUMENT`."""
        self._granted(Res.DOCUMENT, "documents")
        return self._ctx.host.documents

    def _group(self) -> str:
        """Whose numbers this conversation speaks in: its own, or its owner's when it is somebody's child."""
        nursery = self._ctx.host.nursery
        return nursery.owner_of(self.session) or self.session

    async def child_snapshot(self, number: int) -> tuple[Child, tuple[AnyMessage, ...]] | None:
        """Pin the child's visible history to one head while its round continues."""
        child = self.nursery.find(self.session, number)
        if child is None:
            return None
        if not child.session:
            return child, ()
        trail = self._ctx.host.trail
        head = await trail.head(child.session)
        return child, () if head is None else await trail.derive(child.session, head.id)

    @property
    def nursery(self) -> Nursery:
        """The children this conversation has made, and the count it is held to.

        The host's, so a child opened through one connection is the same child through another: what it
        answers is a fact about the conversation, which no connection owns.
        """
        self._granted(Res.SUBAGENT, "nursery")
        return self._ctx.host.nursery

    @property
    def skills(self) -> Skills:
        """The skills this host can read, and where a new one is written. Granted by :attr:`Res.SKILLS`.

        A host started without a store has none, and that is a fact about the kernel
        this call: the tools that reach here are the ones a kernel serves only when it was given one, so
        a handler asking anyway is asking an object for something it does not have.
        """
        self._granted(Res.SKILLS, "skills")
        found = self._ctx.host.skills
        if found is None:
            msg = "skills is not reachable from this host: it was started with no skills directory to read"
            raise AttributeError(msg)
        return found

    @property
    def net(self) -> NetPolicy:
        """Which machines have already been agreed to, and what a request has to ask about.

        Granted by :attr:`Res.NET`, because the policy *is* the resource: a tool that may contact a
        network is the only one that can be told a destination is private, and the only one that records
        what a person said about it.
        """
        self._granted(Res.NET, "net")
        return self._ctx.host.net

    async def ask(self, question: AnyAsk, *, at: str = "") -> AnyAnswer:
        """Put one question to a person outside this process: a call's only way out of it.

        One verb for four questions, because what differs between them is a
        *value* — which kind of question this is —. A form with one method per
        kind would be four names a tool could learn separately and four places to remember that a
        question is what the audit is about; ``execute`` is one tool with one entry for the same reason.

        ``at`` names the part of this call the question belongs under (``gate``, ``consent``), and it is
        a segment on purpose: the call's own address is this object's, so a
        question cannot be put under a turn it was not asked from.

        Granted by whichever of :data:`ASKING` this tool declared. A tool that may not ask anybody
        cannot reach this at all, and is told so the same way a missing resource tells it.
        """
        if not self._uses & ASKING:
            self._refused("ask", ASKING)
        return await self._ctx.ask(question, tool=self._tool, call=self._segments, at=at)

    @property
    def client(self) -> Client:
        """The client that offered this tool, and the one way to run one of its tools.

        Granted by :attr:`Res.CLIENT`, which is the resource with the least certainty attached to it:
        the call happens in another process, this one records that it was declared and cannot know
        whether it happened. Nobody offering is :data:`~plyngent.kernel.client.NO_CLIENT`,
        which is an answer: a tool that reaches here without a client attached is a call that lost its
        client, and that is a fact worth saying.
        """
        self._granted(Res.CLIENT, "client")
        attached = self._ctx.host.offers.attached
        return NO_CLIENT if attached is None else attached

    def _granted(self, resource: Res, name: str) -> None:
        if not self._uses & resource:
            self._refused(name, resource)

    def _refused(self, name: str, resource: Res) -> None:
        """Say which attribute is not reachable here, and which declaration would have made it so.

        An ``AttributeError``, because that is what it is: the handler
        asked an object for something it does not have, and a `getattr` that would have answered ``None``
        must fail the same way.
        """
        msg = f"{name} is not reachable from a tool that declared {self._uses or 'nothing'}; it takes {resource}"
        raise AttributeError(msg)
