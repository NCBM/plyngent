"""The host: what one workspace owns for as long as the process lives.

A host is not replaced within a process, and that is the reason its fields may hold resources that
have to be withdrawn explicitly — a child on a terminal, an fd, a remote lease. A replacement has to
be able to let go of everything it carried by itself, which is why those live here
``Session``.

The rest of what a host owns arrives with the parts that need it: the path/command policy, the
network policy, the human, the clock. Each one is a field here, never a module-level bag.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from composat import Component, require

# Not type-only imports: ``require()`` resolves each field's annotation from this module's globals.
from plyngent.kernel.client import Offers  # noqa: TC001
from plyngent.kernel.documents import Documents  # noqa: TC001
from plyngent.kernel.events import HumanChannel  # noqa: TC001
from plyngent.kernel.file_decisions import FileDecisions
from plyngent.kernel.history import History  # noqa: TC001
from plyngent.kernel.journal import Journal  # noqa: TC001
from plyngent.kernel.lm.route import Routes
from plyngent.kernel.locks import Locks
from plyngent.kernel.model import ModelChannel  # noqa: TC001
from plyngent.kernel.net.policy import NetPolicy
from plyngent.kernel.net.web import Engines
from plyngent.kernel.notices import marked, stopping
from plyngent.kernel.prompt import PromptPlan
from plyngent.kernel.pty.policy import PtyPolicy
from plyngent.kernel.pty.registry import PtyRegistry  # noqa: TC001
from plyngent.kernel.retry import DEFAULT_RETRY_DEPTH
from plyngent.kernel.running import DEFAULT_RUNNING, Running
from plyngent.kernel.skills import Skills  # noqa: TC001
from plyngent.kernel.subagents import Nursery, Quota
from plyngent.kernel.trail import Notice, TrimOldThinking
from plyngent.kernel.turn import (
    DEFAULT_DEPTH,
    DEFAULT_GOAL_DEPTH,
    DEFAULT_GOALS,
    DEFAULT_PLAN_WAIT_EDIT_SECONDS,
    DEFAULT_ROUNDS,
    DEFAULT_TRUNCATION_CONTINUES,
)
from plyngent.kernel.workspace import Workspace, WorkspaceConfig
from plyngent.kernel.writing import Persisting  # noqa: TC001 — a component's field annotation is resolved here

if TYPE_CHECKING:
    import ipaddress
    from collections.abc import Sequence
    from pathlib import Path


class Host(Component):
    """One workspace's share of the process."""

    pty: PtyRegistry = require()
    # How an event reaches a person, and where a question with no turn behind it goes. A component,
    # so that attaching a client and detaching it are the same move (`replace`) and two hosts cannot tell
    # each other's clients. Nobody attached is a channel that answers "no" and drops events
    # one. A turn's own questions do not travel this way:
    # they go back to the connection that started it (`TurnCtx.asker`).
    human: HumanChannel = require()
    # The tools the connection serving this host offers, and the way to call them. A component for the
    # same reason the human channel is one: attaching a client's tools and detaching them are one
    # `replace` each, and a reader never sees half of an offer. Nobody offering is a value
    # missing field.
    offers: Offers = require()
    # The model a turn asks. A channel like the human's, so that installing one is a declaration and
    # swapping it is a `replace`; nothing installed is a value (`None`), so a turn can be refused before
    # it starts, and no first request fails.
    model: ModelChannel = require()
    # The web half of what a network tool can do: the engines this program was given, in the order a
    # search asks them. A plain field, like the routes and for the same reason — a table of engines has no
    # lifecycle, and which of them exist is decided where the kernel is assembled. Empty is a value: it is
    # what decides whether `web_fetch` and `web_search` exist at all.
    engines: Engines
    # The conversation's journal. Held as the component that owns a backend, because a requirement is
    # answered by the class that was declared; everything that reads or appends takes `Trail`, so which
    # backend answers it is a declaration in `boot`.
    trail: Journal = require()
    # Where a body too long for the conversation is kept. A component of its own, in a file of its own,
    # because content has a different lifecycle from history: it can be expired, indexed or moved to a
    # blob store without a migration that has to know what a transcript is.
    documents: Documents = require()
    # Not a component: the root is the host's own identity, so it is stored once, here.
    workspace: Workspace
    file_decisions: FileDecisions
    # Whether a delete goes to the system trash, where the human can take it back, or straight away.
    # It is the host's field because it decides what one verb does: a
    # workspace does not stop having a trash when a config value changes.
    trash_enabled: bool
    # Which terminal sessions this host has already been allowed to change. It is the host's
    # registry's: the registry holds children, and a decision about whether a person has to agree is not
    # a fact about a child.
    pty_policy: PtyPolicy
    # Which machines this host has already been told it may contact, and which requests have to be agreed
    # to at all. Its own table: an agreement here is about one machine at one port, which is not one of the
    # four things an approval is remembered by.
    net: NetPolicy
    # One lock per path, across every session on this host: two turns in two conversations that touch one
    # file take turns. It is the host's because a session comes and goes while a file is still a file.
    locks: Locks
    # How many turns this host is running, and how many it may. The count is the host's, because the
    # number is a budget for the process: `[turn] running` is what this machine will do at once, whichever
    # client asked.
    running: Running
    # The children this host's conversations have made, and the count each conversation is held to. One
    # value for the whole host, because two connections are two doors into the same conversations.
    nursery: Nursery
    # How many times one turn may ask the model before it reaches a wall, and whether the wall asks the
    # person first. `0` is "this program never said", so a turn ends when the model is done, and no
    # count stops it; the wall itself is counted per turn, which is why only the policy lives here.
    rounds: int
    soft: bool
    # How many turns one plan may start by itself, and how deep the todo stack may go. Both are numbers
    # this program was started with and both bound a chain that drives itself: the first how far it goes,
    # the second how much breakdown it may write down. `0` for the first is "never said".
    goals: int
    depth: int
    # The lowest group a plan may drive from. Unlike ``goals``, `0` here is a real floor — the bottom
    # group — because a plan whose TOP group is the bottom one is still a plan.
    goal_depth: int
    # How long plan mode's question waits before it counts as a no. A number of this program's, because
    # it is how long a person is given before the kernel decides, and plan mode has to run without
    # blocking. Without it, a plan set to ask before every write would wait forever on a client that
    # will never answer.
    plan_wait_edit_seconds: float
    # How many times one turn asks again for an answer that stopped mid-thought. The count is the
    # turn's, like the round wall's, and this is what a program is willing to spend on an endpoint that
    # keeps running out of room.
    truncation_continues: int
    # How many times one turn is tried again after a failure the world may lift. A negative number is
    # "until somebody stops it": only a cancellation or this process going away ends that chain.
    retry_depth: int
    # How far back an older answer's thinking travels into a request. A plain word: ``no`` keeps all of
    # it, and the log keeps every thought whichever word is chosen.
    trim_old_thinking: TrimOldThinking
    # The skills this host can read, or ``None`` when it was started without any. A plain field: a skill
    # has no lifecycle, so there is nothing to open or close and nothing that a component would answer.
    # ``None`` is a value — a kernel with no skills directory has no skill tools at all, which is decided
    # where the tools are assembled.
    skills: Skills | None
    # The endpoints this program can ask a model at, and which of them answers a session that has not
    # chosen. A plain field, like the skills directory and for the same reason: a table of routes has no
    # lifecycle. What *does* have one is the model channel, because swapping the model is a `replace`.
    # It is also the one field a command moves: a write-back replaces it with the table the file now
    # holds, so the answer to "which ids does this route have" changes without a restart.
    routes: Routes
    # What every request to a model begins with: the sections that do not come from the conversation. A
    prompt: PromptPlan
    # Where this workspace's versions are kept, or ``None`` when nothing keeps them — a machine with no
    # git, or a program started without them. A plain field for the reason the skills are: a store is a
    # directory and a program, with no lifecycle to open. ``None`` is a value, and it is decided where the
    # kernel is assembled, because what exists is decided there — a call that would have kept
    # a version writes none, and the call does not fail.
    history: History | None
    # The one door into the file this program was started from, or ``None`` when it was started without
    # one. A value: writing is not a lifecycle, and what it may write is one method. Whoever assembled
    # the host put it here, so a client at the far end of a socket writes the file on the machine the
    # kernel runs on.
    writing: Persisting | None

    def __init__(
        self,
        root: Path | str,
        *,
        trash_enabled: bool = True,
        skills: Skills | None = None,
        routes: Routes | None = None,
        engines: Engines | None = None,
        prompt: PromptPlan | None = None,
        history: History | None = None,
        running: int = DEFAULT_RUNNING,
        rounds: int = DEFAULT_ROUNDS,
        soft: bool = False,
        goals: int = DEFAULT_GOALS,
        depth: int = DEFAULT_DEPTH,
        goal_depth: int = DEFAULT_GOAL_DEPTH,
        subagents: Quota | None = None,
        plan_wait_edit_seconds: float = DEFAULT_PLAN_WAIT_EDIT_SECONDS,
        truncation_continues: int = DEFAULT_TRUNCATION_CONTINUES,
        retry_depth: int = DEFAULT_RETRY_DEPTH,
        trim_old_thinking: TrimOldThinking = TrimOldThinking.NO,
        workspace_config: WorkspaceConfig | None = None,
        writing: Persisting | None = None,
        assume_public: Sequence[ipaddress.IPv4Network | ipaddress.IPv6Network] = (),
    ) -> None:
        super().__init__()
        self.workspace = Workspace(root, workspace_config)
        self.file_decisions = FileDecisions(self.workspace.root)
        self.trash_enabled = trash_enabled
        self.pty_policy = PtyPolicy()
        self.running = Running(running)
        self.rounds = rounds
        self.soft = soft
        self.goals = goals
        self.depth = depth
        self.goal_depth = goal_depth
        self.nursery = Nursery(Quota() if subagents is None else subagents)
        self.plan_wait_edit_seconds = plan_wait_edit_seconds
        self.truncation_continues = truncation_continues
        self.retry_depth = retry_depth
        self.trim_old_thinking = trim_old_thinking
        self.net = NetPolicy(assume_public=assume_public)
        self.locks = Locks()
        self.skills = skills
        self.routes = Routes() if routes is None else routes
        self.engines = Engines() if engines is None else engines
        self.prompt = PromptPlan() if prompt is None else prompt
        self.history = history
        self.writing = writing

    @override
    async def load(self) -> None:
        """Read which trees this space reaches, from the journal this host keeps.

        At load, because the answer is a fact about the tree from the moment its host
        is up: a path tool resolving a member's directory before anybody asked the space anything must get
        the same answer it gets after. The journal is a requirement and is already open here — a host whose
        journal is not up has nowhere to write a conversation either.
        """
        self.workspace.gather(one.path for one in await self.trail.members())
        # What this tree has already read and agreed to. A fingerprint names the exact text a person was
        # shown, so one stored from a hook edited since never matches what the gate computes now — the row
        # costs a string and answers nothing, which is the safe half of the same rule.
        rows = await self.trail.approved()
        self.workspace.commands.take_fingerprints(rows)
        self.file_decisions.load(rows)
        self.workspace.command_decisions.load(rows)

    @override
    async def unload(self) -> None:
        """Give back what the workspace owns: its scratch directories yet."""
        self.workspace.close()

    async def stopping(self) -> None:
        """Tell every conversation what it is about to lose, while its log is still open.

        The two things this kernel holds on a conversation's behalf and cannot hand over are a child on a
        terminal and a scratch directory, and both go with the tree that holds them — when this process
        stops, and when a command closes the tree while the process runs. This is said **now**,
        because now is when it is true: "this tree is going away" is a fact here, while "the last one
        died" is only provable by a timestamp this tree does not keep, and by a start-up that reads every
        journal to guess.

        Only the conversations that really lose something are told — the answer to "who" is the two tables
        that hold what is lost, so a conversation that never opened a terminal is not told that its
        terminals are gone. Each row is written into the chain where the conversation ended, and nothing is
        emitted: whoever is reading the screen is on their way out, and the row is for the model that comes
        back.

        A process that is killed skips this and says nothing, which is the same thing an absent
        ``turn-ended`` already means. The gap is accepted: one call spends itself finding out what this
        sentence would have said.
        """
        owners = self.pty.owners() | self.workspace.temps.owners()
        for owner in sorted(owners):
            terminals = self.pty.count_for(owner)
            scratch = self.workspace.temps.count_for(owner)
            if not terminals and not scratch:
                continue
            body, summary = stopping(terminals, scratch)
            head = await self.trail.head(owner)
            _ = await self.trail.append(
                owner,
                Notice(text=marked(body), summary=summary),
                begin_after=None if head is None else head.id,
            )
