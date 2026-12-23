"""A conversation, and the address of one of its turns.

A session is a component so that the design's questions about it have answers of its own: it comes up
and goes down with ``admit`` / ``evict``, its ``drain`` is where the turns it still has are told to
stop, and ``in_transit`` / ``state`` say what it is doing without a flag somewhere in the CLI. Its
requirements are read one level up the address — a session at ``ws-a/s1``
takes ``ws-a``'s host — which is what ``answering_from_the_root(..., below=ancestors)`` lays out.

What a session does *not* hold is anything that has to be withdrawn explicitly. A child on a terminal,
an fd, a remote lease belong to the host, because the host is not replaced within a process and a
session is: a session may carry only what stops working when nobody holds it.

A turn is not a component. It is an address and a token, handed to the code that runs it — turns are
far too frequent and too short-lived for a lifecycle, and everything a turn owns is already reachable
through the host and the session it was taken from.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast, override
from uuid import uuid4

import msgspec
from composat import Component, require

from plyngent.kernel.access import AccessMode, mode_covers, parse_access_mode
from plyngent.kernel.approvals import Approvals
from plyngent.kernel.cancel import CancelToken, Scope, Segments

# Not a type-only import: ``require()`` resolves the field's annotation from this module's globals.
from plyngent.kernel.host import Host  # noqa: TC001
from plyngent.kernel.notices import PLAN, Notices
from plyngent.kernel.reads import Reads
from plyngent.kernel.redact import Redaction
from plyngent.kernel.subagents import Child
from plyngent.kernel.todos import Todos
from plyngent.kernel.trail import Consent, Effect, Notice, StateChange, TurnEnded
from plyngent.kernel.turn import DEFAULT_PLAN_WAIT_EDIT_SECONDS
from plyngent.wire.ask import Agreed, AskSite, Confirmation
from plyngent.wire.event import GoalMode, PlanMode, TurnKind
from plyngent.wire.scope import CancelReason, CancelScope

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from plyngent.kernel.events import Human
    from plyngent.kernel.subagents import Delivery
    from plyngent.kernel.toolresult import Effects
    from plyngent.wire.ask import AnyAnswer, AnyAsk

DISCLOSURE = "disclosure"
"""The key a session's tool disclosure is written under. One key in the journal's state vocabulary, and
the first one written: what a session has been shown, and the epoch that says which tool set it is.
"""

TODOS = "todos"
"""The key the todo stack is written under. A second key in the same vocabulary, because it is the same
kind of thing: something true about this conversation that no model is sent and that comes back when
the conversation is opened again.
"""

PROMPT_PLAN = "prompt-plan"
"""The key the compaction ledger is written under: how many times a summary changed the shape of what
the next prompt holds. A third key in the same vocabulary, and the second of the two numbers a
provider cache keys on: the tools move, and the plan moves, and neither has to move for the
other to.
"""

SESSION_KEY = "session-key"
"""The key a conversation's stable opaque identity is written under: one random value per session,
persisted before its first request and reused for provider routing and prompt cache keys."""

GOAL = "goal"
"""The key the goal switch is written under: whether an unfinished plan keeps this conversation going.
A setting like the plan itself, and beside it for the same reason — it is something this conversation
is doing.
"""

PLAN_MODE = "plan"
"""The key plan mode is written under: whether a write in this conversation waits for a person's yes.
Its own key, and not a mode of the goal switch: a goal keeps a conversation going after a turn, and
this decides whether one call may happen at all — different readers at different times.
"""

GOAL_DEPTH = "goal-depth"
"""The key the goal's own floor is written under: the lowest group a plan may drive from, when this
conversation wants a different answer from the one the program was started with. Beside the switch
because it is the same question — under what conditions the plan keeps this conversation going — and a
setting of its own because it moves alone: a person moves the floor without touching the switch.
"""

CHILD_KEY = "child:"
SAID_KEY = "children:said"
DELIVERY_KEY = "delivery:"
SETTLED_DELIVERY = frozenset({'""'})

ROUTE = "route"
"""The key the session's route is written under: which of the host's endpoints answers it, and the epoch
that says when that changed. A fourth key in the same vocabulary, and the first one whose value is a
*choice* — which is why the epoch is written
beside the name: an attempt records the epoch it ran under, so "which model answered this" is answerable
after the fact.
"""

MODEL = "model"
"""The key the session's model is written under: which id of its route's table answers, and the epoch
beside it for the same reason the route's has one. A second setting,
because they move for different reasons: a route is an address and a bill, a model is what answers the
words.
"""

NAME = "name"
"""The key the session's own name is written under: what a person called this conversation, read back in
the listing and nowhere else. One value, folded last-write-wins like the rest, so renaming twice
leaves the second name and a cleared name is an empty value.
"""

GRANTS = "grants"
"""The key the session's own path grants are written under: which paths outside the workspace this
conversation may reach, and how far. A fifth key, and the only one whose subject is the world outside
this conversation — it is written because a person said yes once, and it has to outlive the
process for that to mean anything.
"""


@dataclass(frozen=True, slots=True)
class Plan:
    """What plan mode is right now: whether a write waits for a person, and how long that wait is.

    One value because the two are read together at both places that put the question — the executor for
    a call, the gate for a program — and neither may see the switch from one turn and the deadline from
    another. ``wait_edit_seconds`` is the host's number, not this conversation's: how long a person is
    given is a fact about the program, like the round's wall.
    """

    on: bool = False
    wait_edit_seconds: float = DEFAULT_PLAN_WAIT_EDIT_SECONDS


@dataclass(frozen=True, slots=True)
class TurnCtx:
    """One turn's address: the session and host it works through, and where its cancellation lives.

    The host is captured when the turn begins: ``Session.host`` is a live read that raises once the
    assembly is down, and a turn that already started still has to settle its results into the history
    after the session has begun to leave.

    ``begin_after`` is the entry this turn continues, and ``None`` is a root. It is recorded here and
    carried on ``TurnStarted``; which branch a frontend is looking at is the frontend's own state, so
    nothing here answers "where am I".
    """

    session: Session
    host: Host
    turn_id: int
    round_id: int
    cancel: CancelToken
    asker: Human
    """Where this turn's questions go: the connection that started it, so a frontend is asked by the
    turns it began and by no other. Carried, because a host may be
    serving several connections at once, and "whoever is attached" is not an answer to "who is
    waiting for this".
    """
    kind: TurnKind = TurnKind.CHAT
    begin_after: str | None = None
    whole: bool = False
    """Whether this round sent the program's whole tool table.

    It is the round's, not the turn's, because which block a round writes is read at the boundary that
    builds a request: a route change or a switch may move it between two rounds, and a call has to be
    refused by the same answer the block was written with.
    """
    since: float = 0.0
    reads: Reads = field(default_factory=Reads)
    observation_cursor: str | None = None
    """What this turn has shown with line numbers, so ``edit_lineno`` can tell a range it may change
    from a range nobody read. It is mutable and shared by every round of the turn — the rounds are
    one turn, and "read in round one" is not unread in round two.
    """

    def turn_address(self) -> CancelScope:
        """Where a whole turn is cancelled — the first segment every other address here shares."""
        return CancelScope((str(self.turn_id),))

    def address(self, *segments: str) -> CancelScope:
        """An address under this turn's current round."""
        return self.turn_address().child(f"r{self.round_id}", *segments)

    def scope(self, *segments: str) -> Scope:
        """The cancellation handle for one piece of work under this turn's current round."""
        return self.cancel.scope(self.address(*segments))

    def site(self, *segments: str) -> AskSite:
        """Where a question asked from here belongs, as the value the human channel takes.

        The caller names its own place — a tool passes the segment it is working under — so the
        transport never has to guess which turn a question came from, and no ambient state has to
        carry it.
        """
        return AskSite(session=self.session.session_id, turn=self.turn_id, scope=str(self.address(*segments)))

    async def ask(self, question: AnyAsk, *, tool: str, call: Segments = (), at: str = "") -> AnyAnswer:
        """Put one question to whoever is outside, write down what came back, and answer it.

        The one place a question leaves the kernel: a tool reaches it through
        :meth:`~plyngent.kernel.env.Env.ask`, the executor through its own approval
        asks — so "this process asked somebody" has one meaning, no second road can grow beside it, and
        no question can be answered without a :class:`~plyngent.kernel.trail.Consent` row.

        ``tool`` names who asked and ``call`` is that call's place as its segments — the same two the row
        carries, joined there into one address (``tool-3/s1``) — while ``at`` is the part of that call the
        question belongs to (``gate``, ``consent``, ``approve``). The place the question is put under is
        built from those segments, so where a frontend shows it and what the journal
        says about it cannot disagree.

        The row is written **after** the answer, because ``by`` is a fact about an answer
        a question: a question nobody got to answer — the turn was stopped while it was out — leaves no
        row, and every row is a row about something a person, a policy or a silence said.
        """
        site = self.site(*call, *((at,) if at else ()))
        # The other place a credential could travel: a question is shown to a person and written into the
        # journal, and the program a confirmation carries is the whole of what somebody typed into a command.
        asked = Redaction.over(self.host.routes).ask(question)
        answer = await self.asker.put(asked, site=site)
        _ = await self.host.trail.append(
            self.session.session_id,
            Consent(
                turn=self.turn_id,
                call="/".join(call),
                tool=tool,
                kind=str(asked.__struct_config__.tag),
                severity=str(asked.severity) if isinstance(asked, Confirmation) else "",
                question=asked.prompt,
                executable_code=asked.executable_code if isinstance(asked, Confirmation) else "",
                language=asked.language if isinstance(asked, Confirmation) else "",
                by=str(answer.by),
                policy=answer.policy,
                accepted=answer.accepted if isinstance(answer, Agreed) else None,
            ),
            turn=self.turn_id,
        )
        return answer

    def effect(self, *, tool: str, call: Segments, effects: Effects) -> Effect | None:
        """One call's effect as the row it becomes, or ``None`` when it left nothing to say.

        The one assembly of an :class:`~plyngent.kernel.trail.Effect`, because two places write one: a
        round puts it below the result it belongs to, and a step of a program writes it on its own, as a
        root, since a step leaves no result in the history to hang below.
        """
        if not (effects.step_ids or effects.changed or effects.external or effects.approvals or effects.unswept):
            return None
        return Effect(
            turn=self.turn_id,
            call="/".join(call),
            tool=tool,
            revision=effects.revision,
            step_ids=effects.step_ids,
            created=effects.created,
            before_digest=effects.before_digest.hex(),
            after_digest=effects.after_digest.hex(),
            changed=tuple(str(one) for one in effects.changed),
            external=effects.external,
            approvals=effects.approvals,
            history_limit=effects.history_limit,
            unswept=effects.unswept,
        )

    def round_scope(self) -> Scope:
        """The cancellation handle for the round itself."""
        return self.cancel.scope(self.turn_address().child(f"r{self.round_id}"))

    def next_round(self) -> TurnCtx:
        """The same turn, one round on — a new value, so a round cannot be advanced in place."""
        return TurnCtx(
            session=self.session,
            host=self.host,
            turn_id=self.turn_id,
            round_id=self.round_id + 1,
            cancel=self.cancel,
            asker=self.asker,
            kind=self.kind,
            begin_after=self.begin_after,
            whole=self.whole,
            since=self.since,
            reads=self.reads,
        )

    def end(self) -> None:
        """Close this turn: its token is kept by nothing afterwards."""
        self.session.end_turn(self)


@dataclass(frozen=True, slots=True)
class Pause:
    """One task a turn asked to set aside, and the turn that asked.

    ``turn`` is what makes the two halves one rule: a pause asked for in a turn is recorded at the
    next turn the kernel starts, and a request that is this turn's own is the one it must not record
    early — recording it now would end the plan's own chain at the moment the model said "not this one".
    """

    turn: int
    group: int
    number: int


class Session(Component):
    """One conversation: the turns it has, and the cancellation they are addressed through.

    ``session_id`` is the tail of the qualifier the session is declared at (``ws-a/s1``); it is the
    same string a ``Cancel`` message carries as the first segment of a scope.

    A session keeps no "current branch": every turn records the entry it continues (``begin_after``),
    and nothing here decides what a frontend is looking at — so two frontends may read two branches of
    the same conversation and neither is wrong.

    What it does keep is what it has been told about itself: the tool groups it has been shown, how
    often its tool set has changed, the todo stack, the paths it may reach outside the workspace, and
    what it has already been allowed to do in them. Those live here: a turn is too short to be shown
    anything and too frequent to be the record of it, and they come back from the journal in
    :meth:`load` so that reopening a conversation does not mean asking for the same groups again or
    losing its plan.

    They are kept as **one kind of thing**: a setting, spelled as a key and a whole JSON value, written
    by :meth:`change` and read back by :meth:`state`. The properties beside it are decoders of that
    value, so there is one fact in one place and no second copy to keep in step with the journal.
    """

    host: Host = require()
    session_id: str
    notices: Notices
    """What this conversation still owes the model: the sentences fired since the last line was written,
    and the order they are said in (:class:`~plyngent.kernel.notices.Notices`).
    """
    approvals: Approvals
    """What this conversation has already been told it may do, and at which level. In memory
    setting: a yes is a convenience for the conversation that gave it, so a reopened conversation asks
    again — the safe direction — and only a compaction that says so carries the answers over.
    """
    calibration: tuple[int, int] | None
    """The last answered request, counted twice: what this build estimated it at, and what the provider
    charged for it. The ratio between them is what turns a character estimate into a number a budget can
    act on (:meth:`plyngent.kernel.budget.calibrated`), and it is *this process's* measurement, which
    a setting could not be: a reopened conversation re-learns it in one request. ``None`` until it has
    asked.
    """
    goals: int
    """How many turns this conversation's plan has started by itself since somebody last spoke. In memory
    : it is how far *this* chain has got, so a plan that drove three turns before the
    process ended is a plan that may drive three more, and a person's own line starts the count again
    .
    """
    pause_asked: list[Pause]
    """The pauses this conversation asked for and the plan has not recorded yet, oldest first — the one
    thing about a plan that is a *request* before it is a state. In memory for the reason the count
    above is: a process that ends between the asking and the recording loses the request, and the item
    stays open, which is the direction that asks nobody to trust a promise nobody kept.
    """
    arriving: set[str]
    """The groups this conversation asked for while they were still coming up: what a round says when one
    of them arrives. In memory, because the fact it stands for is one round's — a conversation that
    ends between asking and arriving learns about it the next time it asks.
    """
    steers: list[str]
    """What a person said to the turn that was running, oldest first, waiting for the next round's seam.

    In memory: a line said to a turn belongs to that turn, and a process that ends before the seam writes
    it has no turn left to steer — the person says it again, as their next message.
    """
    _draining: bool
    _turns: dict[int, TurnCtx]
    _initial_key: str
    _state: dict[str, str]
    _lock: asyncio.Lock

    def __init__(self, session_id: str) -> None:
        super().__init__()
        self.session_id = session_id
        self.notices = Notices()
        self.approvals = Approvals()
        self.calibration = None
        self.goals = 0
        self.pause_asked = []
        self.arriving = set()
        self.steers = []
        self.replies: dict[str, str] = {}
        self.inbox: list[Delivery] = []
        self.accepted: list[Delivery] = []
        """What this conversation's current turn has taken up: the senders are told if it ends badly."""
        """Parent messages survive the last steer boundary and start the next turn."""
        self._draining = False
        self._initial_key = uuid4().hex
        self._turns = {}
        self._state = {}
        self._lock = asyncio.Lock()

    # -- what it knows about itself -------------------------------------------------

    def setting(self, key: str) -> str | None:
        """The value this session last wrote under *key*, or ``None`` when it never wrote one.

        A read: the fold happened once, in :meth:`load`, and what it produced is this
        process's answer until a write replaces it. That is why reading it is synchronous — there is
        nothing to wait for, and a tool that had to await its own setting would be a tool racing itself.

        It is not called ``state`` because :class:`~composat.Component` already has that name, and a
        session's own facts are not the component's lifecycle.
        """
        return self._state.get(key)

    async def remember_child(self, number: int, child: Child | None = None) -> None:
        """Each reservation has its own key so concurrent openings may finish in either order."""
        value = msgspec.json.encode(child).decode()
        _ = await self.change(f"{CHILD_KEY}{number}", lambda _: (value, None))

    async def remember_said(self, said: int) -> None:
        """Written after the delivery exists, so a restart resumes rather than repeats an id.

        Two sends in one round reach this out of order, so the higher of the two wins: a count that went
        backwards would hand the same id out again after a restart.
        """

        def mutate(before: str | None) -> tuple[str, None]:
            known = 0 if before is None else msgspec.json.decode(before)
            return msgspec.json.encode(max(known, said)).decode(), None

        _ = await self.change(SAID_KEY, mutate)

    async def remember_delivery(self, delivery: Delivery, target: str) -> None:
        """A message already promised gets a row, so a kernel that dies in the middle is not silent about it."""
        value = msgspec.json.encode(target).decode()
        _ = await self.change(f"{DELIVERY_KEY}{delivery.id}", lambda _: (value, None))

    async def forget_deliveries(self, deliveries: Iterable[Delivery]) -> None:
        """Each answered message stops being owed: the row stays and says it is settled."""
        for one in deliveries:
            _ = await self.change(f"{DELIVERY_KEY}{one.id}", lambda _: ('""', None))

    async def change[T](self, key: str, mutate: Callable[[str | None], tuple[str | None, T]]) -> T:
        """Read one setting, change it, write it back, and answer what *mutate* answered.

        The read-modify-write happens under this session's lock, and the answer is returned from
        inside it because that is the only place the value it was computed from is true: two calls in
        one answer that both read the todo stack outside a lock would each write down the group they
        saw, and one of them would be gone.

        ``None`` for the new value means the call changed nothing; so does a value equal to the one
        already written. Neither writes an entry, because a setting that did not move must not make
        the history say something happened — and because a journal is read by people.
        """
        async with self._lock:
            before = self._state.get(key)
            after, answer = mutate(before)
            if after is None or after == before:
                return answer
            _ = await self.host.trail.append(self.session_id, StateChange(key=key, value=after))
            self._state[key] = after
            return answer

    # -- what it has been shown ----------------------------------------------------

    @property
    def disclosed(self) -> frozenset[str]:
        """The tool groups this session has been shown, beside the residents it always has."""
        return _disclosure(self._state.get(DISCLOSURE))[0]

    @property
    def toolset_epoch(self) -> int:
        """How many times this session's tool set has changed.

        A local prefix counter: it moves when the tools block moves, so a cache miss can be attributed
        to a disclosure. It counts the changes we made on purpose — a disclosure, and later a relist or
        a client attaching — because a change we cannot name is a change we cannot account for.
        """
        return _disclosure(self._state.get(DISCLOSURE))[1]

    async def disclose(self, groups: Iterable[str]) -> frozenset[str]:
        """Show this session these groups, and answer which of them it had not seen.

        The whole set is written, so reading it back is one value: a fold that had to apply deltas in
        order would be a second projector to keep in step. Nothing is written when nothing is new, which
        is what makes two calls asking for one group in one answer cost a single epoch — the second call
        is answered from the state the first one left.
        """
        asked = frozenset(groups)

        def mutate(before: str | None) -> tuple[str | None, frozenset[str]]:
            shown, epoch = _disclosure(before)
            fresh = asked - shown
            if not fresh:
                return None, frozenset()
            return _disclosure_value(shown | fresh, epoch + 1), fresh

        return await self.change(DISCLOSURE, mutate)

    async def notice_tools(self) -> int:
        """Say this session's tool set moved without it asking, and answer the number it stands at.

        Two things move a session's tool set besides its own asking, and neither is something it can
        write itself: a client attaching its tools and a client leaving with them. Both change the
        block the next request carries, so both have to change the number a provider cache keys on —
        otherwise the prefix moves quietly, and a miss we caused is a miss we cannot account for.

        The disclosure's groups are rewritten unchanged: what moved is the set.
        """

        def mutate(before: str | None) -> tuple[str | None, int]:
            shown, epoch = _disclosure(before)
            return _disclosure_value(shown, epoch + 1), epoch + 1

        return await self.change(DISCLOSURE, mutate)

    # -- what the prompt plan is made of -------------------------------------------

    @property
    def prompt_plan_epoch(self) -> int:
        """How many times what the next prompt holds has changed — a compaction, an elision, so far.

        The second of the two numbers a provider cache keys on, and a separate one because the
        two move for different reasons: a disclosure changes the tools block, and a change to the
        conversation under it — a summary written, a stretch put aside — changes the rest. Keeping them
        apart is what makes a cache miss attributable to one of them: "something happened" is not a
        diagnosis.
        """
        return _epoch(self._state.get(PROMPT_PLAN))

    async def note_history(self) -> int:
        """Say the conversation under the prompt just changed, and answer the number it stands at.

        Written by whoever changed it — the writer of a summary, the turn that checkpointed — because the
        count lives beside the history it counts: a session reopened afterwards has to know the plan
        moved, or the first request of the new process would claim a prefix no provider ever answered for.
        """

        def mutate(before: str | None) -> tuple[str | None, int]:
            epoch = _epoch(before) + 1
            return msgspec.json.encode({"epoch": epoch}).decode(), epoch

        return await self.change(PROMPT_PLAN, mutate)

    # -- which route answers this session -----------------------------------------

    @property
    def route(self) -> str:
        """The route this session chose, or nothing when nobody has pointed it anywhere yet.

        Read at the boundary of every request and never remembered by a turn: that is what lets a route
        change take effect at the next request, with nobody refused (R7's ``SetRoute``). An empty name is
        a conversation that is going nowhere yet, and a turn is refused. Nothing is sent somewhere nobody
        named — the client that attached is the half that chooses.
        """
        return _chosen(self._state.get(ROUTE))[0]

    @property
    def route_epoch(self) -> int:
        """How many times this session's route has changed — the number an attempt records."""
        return _chosen(self._state.get(ROUTE))[1]

    async def set_route(self, name: str) -> tuple[str, int]:
        """Point this session at *name*, and answer the name and epoch it now stands at.

        No change writes nothing, and that is not an optimisation: a setting that did not move must not
        make the history say something happened. An empty name is a choice too — it says "this conversation
        is pointed nowhere", which is a state a client may put it back into and a different fact from the
        name it happens to resolve to. Nothing is asked until a name is there, and that is refused where a
        turn begins: pointing a conversation at nothing is not an error.

        A route that moved is a model that counts differently, so what was measured about the old one is
        dropped: a correction learned on one tokenizer applied to another is worse than none.
        """

        def mutate(before: str | None) -> tuple[str | None, tuple[str, int]]:
            current, epoch = _chosen(before)
            if current == name:
                return None, (current, epoch)
            return msgspec.json.encode({"name": name, "epoch": epoch + 1}).decode(), (name, epoch + 1)

        answer = await self.change(ROUTE, mutate)
        self.calibration = None
        return answer

    # -- which model this session asks for on that route ---------------------------

    @property
    def model(self) -> str:
        """The model this session asks for, or nothing when it never picked one.

        An id of its route's table: which ids exist is the route's
        business, and a conversation that names one is saying "that one, there".
        """
        return _chosen(self._state.get(MODEL))[0]

    @property
    def model_epoch(self) -> int:
        """How many times this session's model has changed — the number an attempt records."""
        return _chosen(self._state.get(MODEL))[1]

    async def set_model(self, name: str) -> tuple[str, int]:
        """Point this session at model *name*, and answer the name and epoch it now stands at.

        The same mechanism as the route and for the same reason: it lands at the next request, so nobody
        is refused mid-turn. A model that moved counts differently, so a correction measured on the old
        one is dropped here too.
        """

        def mutate(before: str | None) -> tuple[str | None, tuple[str, int]]:
            current, epoch = _chosen(before)
            if current == name:
                return None, (current, epoch)
            return msgspec.json.encode({"name": name, "epoch": epoch + 1}).decode(), (name, epoch + 1)

        answer = await self.change(MODEL, mutate)
        self.calibration = None
        return answer

    # -- whether unfinished work keeps the conversation going -----------------------

    @property
    def mode(self) -> GoalMode:
        """Where the goal switch stands, as the word a person reads it as.

        A setting nobody wrote is ``off``: a conversation does not start driving itself, and "never chose"
        and "chose off" are the same thing to everyone who reads it (unlike a route, where an empty name
        means "whatever the host default is").
        """
        return GoalMode.ON if self._state.get(GOAL) == GoalMode.ON.value else GoalMode.OFF

    @property
    def goal(self) -> bool:
        """Whether a plan that is not finished drives the next turn by itself.

        Read after a turn ends and nowhere else: the switch moves whenever a person moves it, and what it
        changes is whether the kernel starts another turn — a decision about *time*, which is the one
        thing a session is allowed to ask of a host.
        """
        return self.mode is GoalMode.ON

    async def set_goal(self, mode: GoalMode) -> GoalMode:
        """Turn the switch on or off, and answer what it is now. A mode it already has writes nothing."""

        def mutate(before: str | None) -> tuple[str | None, GoalMode]:
            if before == mode.value:
                return None, mode
            return mode.value, mode

        return await self.change(GOAL, mutate)

    @property
    def plan_mode(self) -> PlanMode:
        """Whether this conversation asks before it writes: the switch a person threw."""
        return PlanMode.ON if self._state.get(PLAN_MODE) == PlanMode.ON.value else PlanMode.OFF

    @property
    def plan(self) -> Plan:
        """Whether this conversation asks before it writes, and how long one of its questions waits.

        Read where a call is about to happen and nowhere else: the two places that put a question — a
        writing call and a program the scanner cannot prove is read-only — so what the mode changes is
        one call, not a turn.
        """
        return Plan(on=self.plan_mode is PlanMode.ON, wait_edit_seconds=self.host.plan_wait_edit_seconds)

    async def set_plan(self, mode: PlanMode) -> PlanMode:
        """Turn plan mode on or off, and answer what it is now. A mode it already has writes nothing."""

        def mutate(before: str | None) -> tuple[str | None, PlanMode]:
            if before == mode.value:
                return None, mode
            return mode.value, mode

        return await self.change(PLAN_MODE, mutate)

    @property
    def goal_depth(self) -> int:
        """The lowest group a plan may drive from: this conversation's own answer, or the program's.

        ``0`` is a real floor here: the bottom group is a group, and a plan whose TOP
        group is the bottom one is a plan. So the absence of a session value is spelled as ``None`` in the
        stored text and answered from the host, which is the one place the two sources can meet.
        """
        written = self._state.get(GOAL_DEPTH)
        return self.host.goal_depth if written is None else _floor(written)

    async def set_goal_depth(self, depth: int) -> int:
        """Put the floor at *depth*, and answer what it is now. A floor it already has writes nothing.

        What it "already has" is read the way :attr:`goal_depth` reads it, because a conversation whose own
        floor equals the program's is one where writing the row would say something happened and nothing
        would.
        """

        def mutate(before: str | None) -> tuple[str | None, int]:
            held = self.host.goal_depth if before is None else _floor(before)
            return None if held == depth else msgspec.json.encode({"depth": depth}).decode(), depth

        return await self.change(GOAL_DEPTH, mutate)

    @property
    def name(self) -> str:
        """What a person called this conversation, or nothing when nobody did."""
        return self._state.get(NAME, "")

    async def set_name(self, name: str) -> str:
        """Name this conversation, and answer what it is called now. A name it already has writes nothing."""

        def mutate(before: str | None) -> tuple[str | None, str]:
            if before == name:
                return None, name
            return name, name

        return await self.change(NAME, mutate)

    @property
    def todos(self) -> Todos:
        """The plan this conversation wrote down, as the stack it is.

        The same decoder the todo tools read, in the same place they read it from: one setting, one value,
        and one reader that folds it here, so no caller folds its own.
        """
        return Todos.load(self._state.get(TODOS))

    @property
    def unfinished(self) -> bool:
        """Whether this conversation still owes its plan anything: open work, or a pause to record.

        The pause is the one term the stack cannot answer, because it is not a state of the plan yet: a
        chain that stopped while the last open item was waiting to be set aside would leave the request
        unrecorded forever, so the request itself is a reason to start one more turn.
        """
        return self.todos.has_work() or bool(self.pause_asked)

    def pause(self, turn: int, group: int, number: int) -> Pause:
        """Ask the plan to set one task aside, and answer the request as it was recorded.

        A request is a value and the recording is a later turn's business, which is why this only touches
        the list: the same task asked for twice is one request, and asking again in a later turn is a
        second one.
        """
        for asked in self.pause_asked:
            if asked.group == group and asked.number == number:
                return asked
        asked = Pause(turn=turn, group=group, number=number)
        self.pause_asked.append(asked)
        return asked

    async def land_pause(self, *, turn: int) -> bool:
        """Record every pause asked for before *turn*, and tell the model what the plan is now.

        Written through the same setting the todo tools write, in one row for all of them: the plan is one
        value, and two pauses recorded in a turn are one change to it. The reminder is fired here for the
        reason every other plan change fires one — a plan the model is not told about is a plan it works
        from memory.

        ``turn`` is what keeps the two halves of the rule apart: a request this turn made is still being
        made, and the caller that is asking for it is the one that must not see it recorded.
        """
        asked = [one for one in self.pause_asked if one.turn < turn]
        if not asked:
            return False
        self.pause_asked = [one for one in self.pause_asked if one.turn >= turn]

        def mutate(before: str | None) -> tuple[str | None, bool]:
            todos = Todos.load(before)
            landed = [one for one in asked if todos.pause(one.group, one.number) is not None]
            return (todos.dump(), True) if landed else (None, False)

        if not await self.change(TODOS, mutate):
            return False
        left = self.todos.reminder()
        self.notices.say(PLAN, left, summary=left or "nothing is left on the plan")
        return True

    # -- which paths this conversation may reach -----------------------------------

    @property
    def grants(self) -> Mapping[Path, AccessMode]:
        """The paths outside the workspace this conversation is allowed, and how far.

        Read by every path tool through ``Env.resolve``, which is what makes one "yes" mean the rest of
        the conversation, and the call that asked is where it started. A grant is a gate in
        front of a resolving tool and never a sandbox: what runs inside a granted directory is still
        judged by the command policy, and a path the denylist refuses is refused whatever this says.
        """
        return _grants(self._state.get(GRANTS))

    async def grant(self, path: Path, need: AccessMode) -> bool:
        """Allow *need* on *path* for the rest of this conversation; ``False`` when it already did.

        The whole table is written, for the same reason the disclosure set is: reading it back is one
        value, with no replay of differences. A narrower need leaves a wider grant alone, so a second
        "yes" never makes the first one smaller.
        """

        def mutate(before: str | None) -> tuple[str | None, bool]:
            held = _grants(before)
            have = held.get(path)
            if have is not None and mode_covers(have, need):
                return None, False
            held[path] = need if have is None else max(have, need)
            return _grants_value(held), True

        return await self.change(GRANTS, mutate)

    async def revoke(self, path: Path) -> bool:
        """Take back this conversation's permission for *path*; ``False`` when it held nothing.

        The row is removed, because a grant is one row and "how far" is the whole of it: a person who
        says "not any more" is not asking for a smaller permission. One path— a
        directory's entries are not separate rows, so nothing else is left behind.
        """

        def mutate(before: str | None) -> tuple[str | None, bool]:
            held = _grants(before)
            if path not in held:
                return None, False
            del held[path]
            return _grants_value(held), True

        return await self.change(GRANTS, mutate)

    @property
    def prefix_epoch(self) -> tuple[int, int]:
        """The two local counters that record where the prompt prefix stood.

        A pair: the two move for different reasons and a miss has to be attributable to one of them — a
        disclosure moves the tool block, a compaction moves the conversation under it.
        """
        return (self.toolset_epoch, self.prompt_plan_epoch)

    @property
    def session_key(self) -> str:
        """This conversation's stable opaque identity, generated once and persisted in the journal."""
        return _identity(self._state.get(SESSION_KEY)) or self._initial_key

    @property
    def cache_key(self) -> str:
        """The provider cache key: this conversation's stable identity, shared by routing and caching."""
        return self.session_key

    async def _ensure_identity(self) -> str:
        """Persist and answer this conversation's identity before a request can name it."""

        def mutate(before: str | None) -> tuple[str | None, str]:
            known = _identity(before)
            if known is not None:
                return None, known
            fresh = self._initial_key
            return _identity_value(fresh), fresh

        return await self.change(SESSION_KEY, mutate)

    # -- turns ---------------------------------------------------------------------

    def received(self, delivery: Delivery) -> None:
        self.replies[delivery.id] = delivery.sender
        number = self.host.nursery.number_of(delivery.sender)
        who = f"subagent {number}" if number else "your owner"
        self.notices.delivery(delivery.id, who)

    async def begin_turn(
        self, *, asker: Human, begin_after: str | None = None, kind: TurnKind = TurnKind.CHAT
    ) -> TurnCtx:
        """Address a new turn and record it as live.

        Reading ``self.host`` here is the one place the session touches its host for a turn: a
        requirement answers at whatever generation is serving, so the turn works through the host that
        was up when it started, with no field that may be gone by the time it settles.

        ``asker`` is who this turn's questions go to, and it has no default on purpose: the answer is
        the connection the turn came from, and a caller that cannot name it has not thought about who is
        waiting. A question asked under a turn therefore comes back to the frontend that started that
        turn, whatever else is attached to the host.

        ``begin_after`` is the entry the turn continues, and the only rule is that such an entry must
        exist — the turn is otherwise free to grow from anywhere, which is what makes branching a
        frontend's decision, with no command for it. The id itself is the journal's to allocate, because
        a stored log has to resume the count where the last process left it (D17).

        A turn also takes one of the places the host has for running turns, and raises
        :class:`~plyngent.kernel.running.TooManyTurns` when there is none: the ceiling is a budget for
        the process, so it is counted here, and no caller keeps its own count.
        """
        self._require_open()
        host = self.host
        if begin_after is not None and (await host.trail.entry(self.session_id, begin_after)) is None:
            msg = (
                f"no entry {begin_after!r} in session {self.session_id}: a turn can only continue an entry that exists"
            )
            raise ValueError(msg)
        _ = await self._ensure_identity()
        # Drain can start while the journal is answering. Admission and registration must stay together.
        self._require_open()
        self.accepted = []
        # The last thing checked and the first thing taken: this turn's place among the ones the host is
        # running. A turn that finds none is refused, with nothing queued behind it.
        host.running.start()
        turn = TurnCtx(
            session=self,
            host=host,
            turn_id=await host.trail.next_turn(self.session_id),
            round_id=0,
            cancel=CancelToken(),
            asker=asker,
            kind=kind,
            begin_after=begin_after,
            since=time.monotonic(),
        )
        self._turns[turn.turn_id] = turn
        self._count(turn)
        return turn

    def end_turn(self, turn: TurnCtx) -> None:
        """Forget a turn, and give back the place it took; a scope that names it afterwards fires nothing."""
        if self._turns.pop(turn.turn_id, None) is not None:
            turn.host.running.stop()

    def _count(self, turn: TurnCtx) -> None:
        """Count this turn against the plan's wall, or clear the count because somebody spoke.

        The two halves are one rule: a chain is the run of turns one plan started, so a turn nobody's plan
        asked for is where the next chain begins. Counting here, where a turn becomes live, is what makes
        the number follow the chain and no row: it is how far *this* run got.
        """
        if turn.kind is TurnKind.GOAL:
            self.goals += 1
        else:
            self.goals = 0

    def _require_open(self) -> None:
        if self._draining:
            msg = f"session {self.session_id!r} is shutting down"
            raise ValueError(msg)

    def turns(self) -> tuple[TurnCtx, ...]:
        """The turns still live, oldest first.

        The one thing a client cannot work out for itself: a turn is started by a command and ends by an
        event, so "is this conversation still working" is a fact the kernel has and the reader does not
        (``Turns`` is the read that hands it out).
        """
        return tuple(self._turns[key] for key in sorted(self._turns))

    # -- cancellation --------------------------------------------------------------

    def cancel(self, scope: CancelScope | None, reason: CancelReason, detail: str = "") -> bool:
        """Cancel ``scope``, or the whole session when it is ``None``; ``False`` when nothing moved.

        The turn is the first segment because that is what makes the address portable: a consumer that
        knows only a session and a turn id can name any scope under it. A scope naming no turn of this
        session fires nothing — a cancel that arrived too late is not an error, and a consumer that
        guessed a turn id is told the same thing.

        Session-wide means every live turn, and only the live ones: a turn that already ended has
        nothing left to stop, and firing at it would claim it was cancelled, which it was not.
        """
        if scope is None:
            moved = False
            for turn in self.turns():
                moved = turn.cancel.fire(turn.turn_address(), reason, detail) or moved
            return moved
        try:
            turn_id = int(scope.path[0])
        except ValueError:
            return False
        turn = self._turns.get(turn_id)
        if turn is None:
            return False
        return turn.cancel.fire(scope, reason, detail)

    # -- lifecycle -----------------------------------------------------------------

    @override
    @override
    async def load(self) -> None:
        """Read back what this session already knows about itself, before its first turn.

        A session is admitted fresh every time a client opens it, so anything it learned in an earlier
        process has to come out of the journal: which tool groups it was shown, how many times its tool
        set has changed, and what its plan was. The fold is the journal's — the last value written per
        key — so this is one read.

        A conversation picked out of the journal is handed a tool set of its own: what this process will
        offer is not the block the last one sent, and a number that claimed otherwise would make a
        provider answer a prefix we changed with a cache entry about a prefix it no longer has.
        "Picked out of the journal" is anything written about this conversation — a setting or a line
        somebody said — and the count moves here and is written with the next setting that does, so a
        process that opens a conversation and asks nothing leaves no row behind.

        A stored value this build cannot read is skipped, and skipping it is each decoder's job: a
        conversation that cannot be opened at all is worse than one that forgot a setting.
        """
        stored = await self.host.trail.state_of(self.session_id)
        self._state.update(stored)
        owed = [
            key.removeprefix(DELIVERY_KEY)
            for key, value in stored.items()
            if key.startswith(DELIVERY_KEY) and value not in SETTLED_DELIVERY
        ]
        if owed:
            entries = await self.host.trail.entries(self.session_id)
            reported = {
                ident for row in entries if isinstance(row.payload, Notice) for ident in row.payload.interrupted
            }
            pending: list[str] = []
            for ident in sorted(set(owed) - reported):
                target = msgspec.json.decode(stored[f"{DELIVERY_KEY}{ident}"], type=str)
                history = await self.host.trail.entries(target)
                if not any(isinstance(row.payload, TurnEnded) and ident in row.payload.deliveries for row in history):
                    pending.append(ident)
            if pending:
                self.notices.interrupted(pending)
        if SAID_KEY in stored:
            self.host.nursery.reserve_deliveries(msgspec.json.decode(stored[SAID_KEY]))
        for key, value in stored.items():
            if key.startswith(CHILD_KEY):
                number = int(key.removeprefix(CHILD_KEY))
                child = msgspec.json.decode(value, type=Child | None)
                self.host.nursery.restore(self.session_id, number, child)
        if stored or await self.host.trail.head(self.session_id) is not None:
            shown, epoch = _disclosure(self._state.get(DISCLOSURE))
            self._state[DISCLOSURE] = _disclosure_value(shown, epoch + 1)
        # The answers this workspace has given, read once: they are the tree's and outlive the process
        # that took them, which is what keeps a question from being put again after a restart.
        self.approvals.load(await self.host.trail.approved())

    @override
    async def drain(self) -> None:
        """Tell every live turn the session is going down, then wait for their work to report.

        The order matters and cannot be moved: ``disable`` runs after this hook, so a turn cannot be
        asked to stop later — the reason has to arrive here, and the settle that lets a cancelled tool
        write its result into the history has to happen here too.

        The terminals this session opened go back to the host *after* that settle, and through the
        host, because a child on a terminal outlives no host but does outlive the turn that started it.
        A slot nobody returns is a slot the next session with this id inherits as already spent.
        """
        self._draining = True
        turns = self.turns()
        for turn in turns:
            _ = turn.cancel.fire(turn.turn_address(), CancelReason.LEAVING)
        for turn in turns:
            _ = await turn.cancel.settle(turn.turn_address())
        _ = await self.host.pty.close_owned(self.session_id)

    @override
    async def unload(self) -> None:
        """Let go of the turns: nothing may be cancelled through a session that is down."""
        self._turns.clear()


def _disclosure(value: str | None) -> tuple[frozenset[str], int]:
    """The groups a disclosure setting holds, and the epoch it was written with.

    A value this build cannot read answers "nothing has been shown", and it is decoded here, away from
    :meth:`Session.load`, so that a stored value a later build cannot parse costs a forgotten setting and
    not an unopenable conversation.
    """
    if not value:
        return frozenset(), 0
    try:
        record = msgspec.json.decode(value)
    except msgspec.DecodeError:
        return frozenset(), 0
    if not isinstance(record, dict):
        return frozenset(), 0
    stored = cast("dict[str, object]", record)
    groups = stored.get("groups")
    shown = (
        frozenset(str(name) for name in cast("list[object]", groups)) if isinstance(groups, list) else frozenset[str]()
    )
    epoch = stored.get("toolset_epoch")
    return shown, epoch if isinstance(epoch, int) else len(shown)


def _disclosure_value(shown: frozenset[str], epoch: int) -> str:
    """One disclosure setting as the text written under its key — the whole set."""
    return msgspec.json.encode({"groups": sorted(shown), "toolset_epoch": epoch}).decode()


def _floor(value: str) -> int:
    """The group a goal floor setting holds; a value this build cannot read is the bottom one.

    Decoded here, away from :meth:`Session.load`, for the reason the other decoders are: a stored value a
    later build cannot parse costs a floor at the bottom group, which is the widest reading and the one a
    conversation with no setting at all gets.
    """
    try:
        record = msgspec.json.decode(value)
    except msgspec.DecodeError:
        return 0
    if not isinstance(record, dict):
        return 0
    depth = cast("dict[str, object]", record).get("depth")
    return depth if isinstance(depth, int) and depth >= 0 else 0


def _identity(value: str | None) -> str | None:
    """One stored session identity: a non-empty JSON string, or nothing when unreadable."""
    if not value:
        return None
    try:
        found = msgspec.json.decode(value, type=str)
    except msgspec.DecodeError:
        return None
    return found or None


def _identity_value(identity: str) -> str:
    """One session identity as the JSON value written in the journal."""
    return msgspec.json.encode(identity).decode()


def _epoch(value: str | None) -> int:
    """The number a counter setting holds; a value this build cannot read is a counter at zero.

    Decoded here, away from :meth:`Session.load`, for the same reason a disclosure is: a stored value a
    later build cannot parse costs a forgotten count.
    """
    if not value:
        return 0
    try:
        record = msgspec.json.decode(value)
    except msgspec.DecodeError:
        return 0
    if not isinstance(record, dict):
        return 0
    epoch = cast("dict[str, object]", record).get("epoch")
    return epoch if isinstance(epoch, int) else 0


def _grants(value: str | None) -> dict[Path, AccessMode]:
    """The path grants a setting holds; a value this build cannot read is no grants at all.

    Decoded here, away from :meth:`Session.load`, for the same reason the other decoders are: a stored
    value a later build cannot parse costs a forgotten grant, and a forgotten grant is refused — the
    direction that is safe to be wrong in.
    """
    if not value:
        return {}
    try:
        record = msgspec.json.decode(value)
    except msgspec.DecodeError:
        return {}
    if not isinstance(record, dict):
        return {}
    stored = cast("dict[str, object]", record).get("paths")
    if not isinstance(stored, dict):
        return {}
    held: dict[Path, AccessMode] = {}
    for path, mode in cast("dict[str, object]", stored).items():
        grant = parse_access_mode(str(mode))
        if grant is not None:
            held[Path(path)] = grant
    return held


def _grants_value(held: Mapping[Path, AccessMode]) -> str:
    """One grants setting as the text written under its key — the whole table, in path order."""
    paths = {str(path): mode.name.lower() for path, mode in sorted(held.items())}
    return msgspec.json.encode({"paths": paths}).decode()


def _chosen(value: str | None) -> tuple[str, int]:
    """One setting that names a choice, as the name it chose and the epoch it was written at.

    The route and the model are both this: a name somebody picked and a counter beside it, so that an
    attempt can record which one was in force when it was made.

    A value this build cannot read is "never chose", which lands the session on the host's default — the
    same forgiveness every setting here gets, and the one that matters most: a conversation must not become
    unopenable because a model was retired.
    """
    if not value:
        return "", 0
    try:
        record = msgspec.json.decode(value)
    except msgspec.DecodeError:
        return "", 0
    if not isinstance(record, dict):
        return "", 0
    stored = cast("dict[str, object]", record)
    name = stored.get("name")
    epoch = stored.get("epoch")
    return (name if isinstance(name, str) else "", epoch if isinstance(epoch, int) else 0)
