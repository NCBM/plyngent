"""One turn, run: four stages between what a person said and what the journal holds.

``assemble → call → dispatch → settle``, in that order, over one :class:`TurnState`. Each stage is one
method and does one thing, which is the whole point of the shape: a question about a request is asked in
:meth:`~TurnRunner.assemble`, a question about an answer in :meth:`~TurnRunner.dispatch`, and what
happens when somebody interrupts is decided once, in :meth:`~TurnRunner.run`.

Nothing else writes to the journal during a turn. The person's line, the model's answer and every tool
result go through :meth:`~TurnRunner._append`, so "what the history holds" has one author and a turn
that stops halfway still leaves a chain somebody can resume from — and a line the session owes the model
goes through :meth:`~TurnRunner._notice`, which is the one row that has to announce where it landed.

Two rules this file is built around:

* **Every await is guarded.** A request, a tool call, and the round they run under are all addressed in
  the turn's cancellation scope, so the token is the only thing that stops them — an
  ``asyncio.CancelledError`` raised elsewhere in the process is not — and a stopped turn still reports its
  reason; a turn that vanished would leave the reader guessing.
* **A cancelled turn is settled.** The results of calls that were in flight are still owed
  to the history, so the turn waits for the work it started before it says it finished.

What is deliberately *not* here yet: hooks (``before_request`` / ``after_response`` / ``before_tool``).
The stages are the places they will attach, and each is a single method so that one can be added without
moving anything else — but a hook nobody installs is a signature somebody designs around, and nothing
installs one today.
"""

from __future__ import annotations

import asyncio
import traceback
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from msgspec.structs import replace as replaced

from plyngent.kernel.budget import calibrated, estimate
from plyngent.kernel.cancel import Cancelled
from plyngent.kernel.deferral import Block, Deferral, decide
from plyngent.kernel.diagnostics import Location, location, record_fault
from plyngent.kernel.documents import picture_media
from plyngent.kernel.failure import Failure
from plyngent.kernel.model import (
    Assistant,
    Call,
    Delta,
    ModelFailed,
    Part,
    Picture,
    Reply,
    Request,
    Result,
    Stop,
    User,
)
from plyngent.kernel.notices import (
    BROUGHT,
    ELIDED,
    LIMIT,
    TERMINALS,
    brought,
    elided,
    elision_summary,
    lost_terminals,
    lost_terminals_summary,
)
from plyngent.kernel.render import render
from plyngent.kernel.retry import DEFAULT_RETRY_DEPTH, RETRIED, again, waiting
from plyngent.kernel.running import DEFAULT_RUNNING
from plyngent.kernel.toolresult import OUTCOMES, Status, ToolResult
from plyngent.kernel.trail import (
    BY_BUDGET,
    Attempt,
    Dispatched,
    Notice,
    Promoted,
    Summary,
    TrimOldThinking,
    TurnEnded,
    Withheld,
    as_message,
    trimmed,
    without_thinking,
)
from plyngent.kernel.trail import Usage as UsageRow
from plyngent.kernel.words import counted
from plyngent.wire.ask import By, Confirmation, Selection, Severity, as_agreed, as_picked
from plyngent.wire.event import (
    AnswerCut,
    AssistantDelta,
    AssistantText,
    AssistantThought,
    Compacted,
    Noticed,
    Pruned,
    Refusal,
    Retrying,
    Steered,
    TurnFinished,
    TurnKind,
    TurnRefused,
    TurnStarted,
    Usage,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from plyngent.kernel.catalog import ToolTable
    from plyngent.kernel.executor import ToolExecutor
    from plyngent.kernel.model import AnyMessage, ToolDecl
    from plyngent.kernel.notices import Pending
    from plyngent.kernel.providing import Brought
    from plyngent.kernel.session import TurnCtx
    from plyngent.kernel.trail import AnyRecord, Entry, Trail
    from plyngent.wire.event import AnyEvent

FAILED = "the turn failed"
"""Why a turn that ended without being cancelled did not run to its own end."""

OUTGREW = "the conversation outgrew what this route can hold"
"""The reason written on a checkpoint the budget asked for, so a reader of the log can tell it from a
person's prune without decoding who asked (:data:`plyngent.kernel.trail.BY_BUDGET` says that).
"""

_NOTHING_SAID: dict[Stop, Failure] = {
    Stop.LENGTH: Failure.LIMIT,
    Stop.REFUSED: Failure.DENIED,
    Stop.PAUSED: Failure.STREAM,
    Stop.FAILED: Failure.STREAM,
    Stop.UNKNOWN: Failure.STREAM,
}
"""What kind of failure a turn that said and asked for nothing ended with, by how the answer ended.

``Stop.DONE`` and ``Stop.CALLS`` are absent: a reply that says nothing and asks for nothing while
claiming either is the endpoint's mistake, which is ``PROTOCOL``. ``LENGTH`` and ``REFUSED`` are the
two words a person and a program already switch on. The other three are ``STREAM``: the answer
stopped, and nothing about the request was wrong — which is a different fact from "the request was
written wrong", and the one the retry decides on.
"""

DEFAULT_ROUNDS = 0
"""How many times a turn may ask the model before it stops, unless `[turn] rounds` says otherwise.
Zero is "this program never said", the reading ``Caps.context_window`` gets: a turn ends when the
model has nothing more to ask for, and nothing here counts them.
"""

DEFAULT_GOALS = 3
"""How many turns one plan may start by itself before the chain stops, unless `[turn] goals` says
otherwise. Zero is the same reading ``DEFAULT_ROUNDS`` gets: this program never said, so a finished
turn with work left in the plan is followed by another one for as long as the plan holds.
"""

DEFAULT_DEPTH = 3
"""How many groups the todo stack may hold, unless `[turn] depth` says otherwise. It is the stack's own
ceiling: past it a push is refused, because a plan broken down more finely than this
is a plan whose top group is not the thing being worked on.
"""

DEFAULT_GOAL_DEPTH = 0
"""The lowest group a plan may drive from when the session says nothing, unless `[turn] goal_depth` says
otherwise. **Zero is a real value here**: the bottom group is a place to drive
from, so a plan whose TOP group is the bottom one still keeps the conversation going.
"""

DEFAULT_PLAN_WAIT_EDIT_SECONDS = 30.0
"""How long a plan mode's question waits, unless `[turn] plan_wait_edit_seconds` says otherwise. Thirty
seconds is long enough for a person who is looking at the screen to decide about a write, and short
enough that a run nobody is watching is not sitting on a question that cannot be answered: the worst
case is a client that will never say yes.
"""

NO_MORE_ROUNDS = "no more limit for this turn"
"""The two of the three answers to the round wall's question that are not another window: a person
saying "this turn, no more counting" and a person saying "not any more". The words are the question's
own options, so the screen and the answer cannot disagree about them.
"""
STOP_ROUNDS = "stop here"


@dataclass(frozen=True, slots=True)
class Turn:
    """How far a turn may go, as one value: the ten answers `[turn]` names.

    One value because they are ten answers to the same question — "how much of this host may one
    conversation take" — and a composition root with a parameter per number is the signature that shape
    exists to end. ``running`` bounds the process and the other nine bound one turn, and they
    travel together because a program is configured as a whole: the defaults are this value's, so a
    program with no file is the program it always was.
    """

    running: int = DEFAULT_RUNNING
    rounds: int = DEFAULT_ROUNDS
    """How many times one turn may ask the model before the wall, and ``0`` is "this program never said"."""
    soft: bool = False
    """Whether the wall asks the person before it ends the turn, once per window."""
    goals: int = DEFAULT_GOALS
    """How many turns one plan may start by itself before the chain stops, ``0`` being "never said too"."""
    depth: int = DEFAULT_DEPTH
    """How many groups the todo stack may hold."""
    goal_depth: int = DEFAULT_GOAL_DEPTH
    """The lowest group a plan may drive from, and ``0`` is the bottom one — a real answer here."""
    plan_wait_edit_seconds: float = DEFAULT_PLAN_WAIT_EDIT_SECONDS
    """How long one of plan mode's questions waits before it counts as a no."""
    retry_depth: int = DEFAULT_RETRY_DEPTH
    """How many times one turn is tried again after a failure the world may lift, ``-1`` for ever."""
    trim_old_thinking: TrimOldThinking = TrimOldThinking.NO
    """How far back an older answer's thinking travels into a request."""

    def declared(self) -> dict[str, int | bool | float | TrimOldThinking]:
        """The keyword arguments a host is declared from — the one place these ten names are spelled.

        It exists so that the composition root hands over a value and does not restate the field names,
        which is the same move as handing over a ``Limits``.
        """
        return {
            "running": self.running,
            "rounds": self.rounds,
            "soft": self.soft,
            "goals": self.goals,
            "depth": self.depth,
            "goal_depth": self.goal_depth,
            "plan_wait_edit_seconds": self.plan_wait_edit_seconds,
            "retry_depth": self.retry_depth,
            "trim_old_thinking": self.trim_old_thinking,
        }


class _WalledError(Exception):
    """The turn cannot go on: the conversation does not fit the room, or it has run as far as it may.

    Not a ``ModelFailed``: no request was made, so there is no attempt to write down — the turn ended
    before it asked anything. It becomes one sentence and a turn-end of its own kind
    (:meth:`TurnRunner.run`), and ``failure`` says which kind: a request too large for the route is
    ``LIMIT``, and a window that ran out is ``WALL``. That difference is what a person does next — a
    smaller ask, or a longer window — so the failure carries it and the sentence only says the numbers.
    """

    failure: Failure

    def __init__(self, says: str, *, failure: Failure = Failure.WALL) -> None:
        super().__init__(says)
        self.failure = failure


def _said(payload: AnyRecord) -> bool:
    """Whether this row is something one of the two speakers said; a line about the log is bookkeeping.

    A summary and a reminder project to messages as well, and neither is a round's: one is the compressed
    past, which a budget that hid it would be hiding the beginning of the conversation to make room for
    its end, and the other is the harness speaking at a boundary it chose.
    """
    return isinstance(payload, User | Assistant | Result)


def _rounds(
    chain: Sequence[Entry],
    *,
    hidden: Collection[str],
    skipping: int,
) -> list[list[tuple[Entry, AnyMessage]]]:
    """The chain's still-shown messages, oldest first, grouped into the rounds that wrote them.

    A round is the unit a checkpoint works in, because it is the unit both readers already have: half of
    one is a question with no answer or an answer to nothing. ``hidden`` is what an earlier checkpoint
    took away, and ``skipping`` is the turn being run — a round that has not finished being written is
    not a round yet, and the person's line it began with is the question being answered.
    """
    rounds: list[list[tuple[Entry, AnyMessage]]] = []
    for row in reversed(chain):
        if row.id in hidden or row.turn == skipping or not _said(row.payload):
            continue
        message = as_message(row.payload)
        if message is None:  # pragma: no cover — every record `_said` keeps projects to a message
            continue
        if rounds and rounds[-1][0][0].turn == row.turn:
            rounds[-1].append((row, message))
        else:
            rounds.append([(row, message)])
    return rounds


INTERRUPTED = "the process stopped while this call ran, so what it did is unknown"
"""What a result says for a call a killed process left open, in the two cases the log can tell apart: a
tool it had handed the call to, and one it never got to.
"""
UNSTARTED = "the process stopped before this call was handed to a tool, so nothing ran"

UNENDED = "this turn never said it ended"
"""The reason a repaired turn's end row carries. It says what the log showed, which is the whole of what a
repair knows: nothing here can say whether the process was killed or the machine lost power.
"""


async def mend(trail: Trail, session: str) -> tuple[Entry, ...]:
    """Close every call a killed process left open, and say the turn it belonged to ended.

    A turn is one row per thing that happened, and the last of them — ``turn-ended`` — is written by the
    turn itself when it finishes. A process that dies in the middle of a batch leaves a turn with rows and
    no end row, and a history whose last answer has a call nothing answered: the next request carries it,
    and a provider reads an unanswered call as a broken conversation.

    Nothing is rewritten here, since nothing ever is. What the turn owed the history is appended: an error
    result for each call the answer asked for and never got, and the end row over the top, so the chain
    reads as a turn that was interrupted. Which of the two sentences a call gets is decided by the row the
    dispatcher wrote before the tool ran (:class:`~plyngent.kernel.trail.Dispatched`).

    It is a function of the log and it is idempotent: a turn with an end row is left alone, and so is a
    call whose result is already there. Running it twice therefore repairs once, which is what lets it be
    called wherever a conversation is picked up.
    """
    rows = await trail.entries(session)
    ended = {row.turn for row in rows if isinstance(row.payload, TurnEnded)}
    mended: list[Entry] = []
    for turn in sorted({row.turn for row in rows if row.turn} - ended):
        mine = [row for row in rows if row.turn == turn]
        mended.extend(await _closed(trail, session, mine, turn))
    return tuple(mended)


async def _closed(trail: Trail, session: str, rows: Sequence[Entry], turn: int) -> list[Entry]:
    """Answer the calls one unfinished turn left open, and write the end row below its last one.

    The rows go where the turn stopped, which is below its last entry — so a later message that continued
    from that answer now reads the repaired history, and the repair is not a branch of its own.
    """
    began = {row.payload.call for row in rows if isinstance(row.payload, Dispatched)}
    answered = {row.payload.call for row in rows if isinstance(row.payload, Result)}
    turn_kind = next((row.payload.kind for row in rows if isinstance(row.payload, Dispatched)), "")
    at = rows[-1].id
    written: list[Entry] = []
    for row in rows:
        if not isinstance(row.payload, Assistant):
            continue
        for call in row.payload.calls:
            if call.id in answered:
                continue
            result = Result(
                call=call.id,
                tool=call.tool,
                status=Status.FAILED,
                failure=Failure.INTERRUPTED,
                text=INTERRUPTED if call.id in began else UNSTARTED,
            )
            entry = await trail.append(session, result, begin_after=at, turn=turn)
            at = entry.id
            written.append(entry)
    written.append(
        await trail.append(session, TurnEnded(turn=turn, reason=UNENDED, kind=turn_kind), begin_after=at, turn=turn)
    )
    return written


@dataclass(frozen=True, slots=True)
class TurnState:
    """What a turn carries from one stage to the next.

    ``cursor`` is the entry the conversation ends at right now, and it is the only thing that moves as
    the turn goes on: a stage answers a *new* state and the one it was handed stays put, so no stage can be
    surprised by a cursor a later stage replaced. ``more`` is whether another round is owed — a reply
    that asked for no tool ends the turn.
    """

    ctx: TurnCtx
    cursor: str | None
    text: str = ""
    more: bool = False
    sources: tuple[tuple[str, bool], ...] = ()


@dataclass(frozen=True, slots=True)
class Paused:
    """The wait before a turn asks again, as the value the turn says and then sits through.

    ``attempt`` is which retry this is, counting from one, and ``depth`` how many this program allows —
    a client draws "1/4" out of the two, and a negative depth as "one of as many as it takes". The
    seconds are worked out where the retry is decided (:func:`plyngent.kernel.retry.delay`, and the wait an
    endpoint asked for when it asked for a longer one), so the turn says and waits for one number and
    cannot disagree with itself.
    """

    attempt: int
    seconds: float
    depth: int


@dataclass(frozen=True, slots=True)
class TurnEnd:
    """Where a turn ended, and whether it did anything while it ran.

    ``acted`` is "it asked for at least one tool", and it exists for the one reader that has to decide
    whether to start another turn: a goal turn that only talked changed nothing a second turn could carry
    on from, so it does not start one. ``reason`` is the row's
    own answer to "did it end on its own", because a turn that was stopped or that failed is a turn a
    person is done with. ``failure`` is which kind of trouble it was, when a model could not be asked —
    the fact a retry is decided on, and one a sentence cannot answer.
    """

    ends_at: str
    acted: bool
    reason: str = ""
    failure: Failure | None = None
    after: float | None = None
    """The wait the endpoint asked for, when it asked for one: the one number a retry cannot work out for
    itself, because it belongs to the other side's meter.
    """


def faulted(running: tuple[str, ...], exc: BaseException) -> str:
    """What a person reads about a turn that raised, naming the calls that were in flight.

    The name is the whole of what a person can act on: "the turn failed" says nothing about where, and a
    call that was running is the one place to look. Each tool is named once, in the order the answer asked
    for them, because a batch of one tool four times is not four facts.
    """
    during = f" during {', '.join(dict.fromkeys(running))}" if running else ""
    return f"the turn stopped on a fault{during}: {exc}"


NOT_RETRIED: frozenset[TurnKind] = frozenset({TurnKind.ASIDE, TurnKind.COMPACT})
"""The turns a failure leaves alone, whatever kind of trouble it was.

A summary row and a reading that writes nothing are answers of their own kind, and asking them again
would neither summarize nor stay out of the history: the same request asked twice is the same answer.
"""


class Giving(Protocol):
    """What one tree gives a round: the table to use, and the one thing a turn waits for first.

     The table is a *call*, because a round has to read it at its own top: a group
     materialised during a round arrives in the next one, and a runner that held the table it was built
     with would be holding what the turn started with.

     ``ready`` is the recovery this conversation was opened with. Awaiting it at the first round's head is
     what puts the groups it asked for in an earlier process into the first request, as far as the file's
     wait allows: a server slower than that arrives for a later round, which is one round of not having it
     in place of a first request that waits for minutes.

     ``brought`` and ``recovering`` are the two answers a round asks about a group the conversation asked
     for while it was still coming up: it is here, or it is still on its way. Both are the table's to know
    , so they are asked here on the way to it.
    """

    def table(self) -> tuple[ToolTable, ToolExecutor]:
        """The table this round is asked and answered with, and the executor that runs it."""
        ...

    async def ready(self, session: str) -> None:
        """Wait until what *session* asked for in an earlier process is back, or until the wait is over."""
        ...

    def brought(self, group: str) -> Brought | None:
        """What one group brought if it is up right now, and ``None`` while it is not."""
        ...

    def recovering(self) -> frozenset[str]:
        """The groups still being brought up, which is neither absent nor up."""
        ...


class TurnRunner:
    """One turn, from the person's line to the last entry it wrote.

    Built per turn and thrown away: it holds what the tree it belongs to gives a round (the tools it may
    reach, the executor that runs them, and the recovery it waits for once) plus a counter for naming
    calls, and nothing that outlives the turn.
    """

    _ctx: TurnCtx
    _giving: Giving
    _table: ToolTable
    _executor: ToolExecutor
    _calls: int
    _ran: int
    """How many rounds this turn has run, and how many it may before the wall — ``None`` for a turn with
    no wall at all. Both are this runner's alone: a window is a fact about one turn, so it is not a
    setting, and a goal turn started afterwards begins with a fresh one.
    """
    _continued: int
    """How many answers this turn has asked again for, after one that stopped mid-thought.

    The count is the turn's, like the round wall's, and the ceiling is the same one every other request
    this turn makes is held to: `[turn] retry_depth`.
    """
    _allowed: int | None
    _thought_said: bool
    """Whether this round's thinking has already been said in pieces, so dispatch does not say it twice."""

    def __init__(self, ctx: TurnCtx, *, giving: Giving) -> None:
        self._ctx = ctx
        self._giving = giving
        self._table, self._executor = giving.table()
        self._calls = 0
        self._ran = 0
        self._continued = 0
        self._allowed = ctx.host.rounds or None
        self._thought_said = False
        self._running: tuple[str, ...] = ()
        self._tries: int = 0
        self._recorded: ModelFailed | None = None
        """The last failure whose attempt row is already written, so the end does not write a second one."""
        """How many requests this turn made that were never answered. The turn's own count, so the ladder
        it climbs is the turn's: `[turn] retry_depth` says how many more this one may make."""

    async def run(self, text: str) -> TurnEnd:
        """Run the turn to its end, which is an answer, a refusal, or somebody stopping it.

        The three ends are all one path: the rounds leave when an answer asked for nothing and was not
        continued, a cancellation is caught and becomes the reason the turn finished, and the ``finally``
        is what makes every end look the same to the outside — the work joined, what the session owes the
        model said, the finish announced, the turn forgotten.

        ``paused`` is the wait a retry sits through before it asks anything. It is waited here rather
        than where the retry was decided, because a turn's address exists from the moment it does: a wait
        between two turns would be a wait nobody can stop.

        A ``GOAL`` turn writes no line of its own: nothing new was said, so what it reads comes from the
        prompt (:meth:`assemble`) and its history is the one the turn before it left. A ``RETRY``
        turn is the same shape for the other reason: nobody said anything new, they asked the same
        question again, so it adds no message and asks the model against the chain as it stands.
        """
        ctx = self._ctx
        session = ctx.session.session_id
        state = TurnState(ctx=ctx, cursor=ctx.begin_after, text=text)
        self._emit(TurnStarted(session=session, turn=ctx.turn_id, begin_after=ctx.begin_after, kind=ctx.kind))
        reason = ""
        failure: Failure | None = None
        after: float | None = None
        ended = ""
        try:
            if ctx.kind is TurnKind.COMPACT:
                state = await self._summarized(state)
            else:
                state = await self._opening(state, text)
                await self._based(state)
                while True:
                    await self._walled(state)
                    self._terminals_gone(state)
                    await self._recovered()
                    await self._arrived(state)
                    state = await self._told(state)
                    state, request = await self.assemble(state)
                    reply = await self._tried(state, request)
                    reply, again = self._unfinished(reply)
                    state = await self.dispatch(state, reply)
                    state, steered = await self._steered(state)
                    if not (state.more or again or steered):
                        break
                    state = replace(state, ctx=state.ctx.next_round())
                if ctx.kind is TurnKind.ASIDE:
                    state = await self._promoted(state)
        except Cancelled as stopped:
            reason = str(stopped.reason)
        except _WalledError as walled:
            # Nothing was asked, so this is not an attempt: the turn ends having said why it could not
            # go on — the room it does not fit, or the rounds it has run.
            failure = walled.failure
            reason = str(walled)
        except ModelFailed as unmet:
            # A model that could not be asked is a *result*: the turn ends having done what
            # it could, and says which kind of trouble it met so a person can act on it (and a program
            # can switch on it). Nothing is re-raised — a turn that raised would be handed to a task
            # nobody awaits, and the one place that prints is a terminal the kernel may not write to.
            failure = unmet.failure
            reason = unmet.says
            after = unmet.after
            if unmet is not self._recorded:
                await self._attempted(state, unmet)
        except Exception as exc:
            # A turn that raised is a bug, and the turn still has to stop being the session's live one:
            # every later `Submit` is refused while a turn is live, so a turn that vanished would take
            # the session with it. What it raised is said in the two places it can be read afterwards: a
            # notice whose summary a person sees, and the traceback in the workspace's debug store.
            reason = FAILED
            await self._faulted(state, exc)
            raise
        finally:
            ended = await self._closing(state, reason=reason, failure=failure)
        return TurnEnd(ends_at=ended, acted=self._calls > 0, reason=reason, failure=failure, after=after)

    async def _opening(self, state: TurnState, text: str) -> TurnState:
        """What a turn that talks does before its first round: wait when it is a retry, and write the line.

        A goal turn and a retry have no line of their own — nobody said anything new — so what they are
        asked to do lives in the prompt and in the chain they continue. Everything else is a person
        speaking, which is one row.
        """
        if state.ctx.kind in (TurnKind.GOAL, TurnKind.RETRY):
            return state
        return await self._append(state, User(text=text))

    async def _closing(self, state: TurnState, *, reason: str, failure: Failure | None) -> str:
        """What every end owes the world: the work joined, the turn's row, and the announcement.

        The turn stops being live before the world is told it ended. A ``TurnFinished`` the world reads
        while the kernel still counts the turn would be read by the very next ``Submit`` as "a turn is
        already running" (``Refusal.BUSY``), and a client that waits for the row it can see would then be
        refused by the row's own words.
        """
        ctx = self._ctx
        _ = await ctx.cancel.settle(ctx.turn_address())
        self._dropped()
        ended = await self._ended((await self._told(state)).cursor, reason=reason, failure=failure)
        ctx.end()
        self._emit(
            TurnFinished(
                session=ctx.session.session_id,
                turn=ctx.turn_id,
                reason=reason,
                ends_at=ended,
                failure="" if failure is None else str(failure),
            ),
        )
        return ended

    async def _pausing(self, ctx: TurnCtx, paused: Paused, says: str = "") -> None:
        """Say how long the next attempt waits, and sit through it where a stop can reach it.

        The wait is the turn's own, addressed like everything else under it, so ``Ctrl+G`` and
        ``/cancel`` arrive here and end the turn. The row the
        turn leaves is the one the attempt writes; a wait that finished is not a fact worth keeping.
        """
        self._emit(
            Retrying(
                session=ctx.session.session_id,
                turn=ctx.turn_id,
                attempt=paused.attempt,
                delay=paused.seconds,
                depth=paused.depth,
                says=says,
            ),
        )
        await ctx.cancel.scope(ctx.turn_address()).guard(asyncio.sleep(paused.seconds))

    # -- the round wall -------------------------------------------------------------
    async def _walled(self, state: TurnState) -> None:
        """Count one round, and at the wall either open another window or end the turn there.

        A turn that keeps asking is a turn nothing inside it stops: the model asks for a tool, the tool
        answers, so the loop goes round again, and the only thing that could say "not this many times" is
        a number somebody chose. `[turn] rounds` is that number and ``0`` is nobody having chosen one, so
        an unconfigured program is the program it always was.

        The wall has two shapes. Hard, it ends the turn — ``WALL``, the kind that says a turn here has run
        as far as it may, so the next move is a longer window or a narrower ask. Soft, it asks the person
        first, and what came back is the new window: another ``rounds``, no limit for this turn at all, or
        stop. The window is this runner's, so nothing about it is written down: it is a fact about one turn,
        and a goal turn started afterwards is a new turn with a new one.
        """
        limit = state.ctx.host.rounds
        allowed = self._allowed
        if limit and allowed is not None and self._ran >= allowed:
            if not state.ctx.host.soft:
                msg = (
                    f"this turn ran {counted(self._ran, 'round')}, which is the "
                    f"{counted(limit, 'round')} this program runs before it stops"
                )
                raise _WalledError(msg)
            self._allowed = await self._asked_for_more(state, allowed, limit)
        self._ran += 1

    async def _asked_for_more(self, state: TurnState, allowed: int, limit: int) -> int | None:
        """Ask whether this turn may keep going, and answer the window that came back — or end the turn.

        Three answers, and the third one is why this is a choice: a person watching a turn that is getting
        somewhere says "no more counting" and means it, while a person who wants to look at what it did
        says stop. The question is asked at the lightest level
        with its own default in front of the person, so a client left to answer by itself repeats the
        option an empty line would have given — which is what keeps an unattended run inside the ceiling
        it was given, with the wall still a wall for a client that answers alone.

        Nobody answering is the wall: an answer with no option in it is not "again", and a question put
        to a client that is not there is never permission to go on. The question says so itself
        (:attr:`~plyngent.wire.ask.Ask.timeout_default` is ``False``), so what silence means here is a
        word at this call site and not an entry in a level's table.
        """
        again = f"another {counted(limit, 'round')}"
        answer = as_picked(
            await state.ctx.ask(
                Selection(
                    prompt=(
                        f"This turn has run {counted(self._ran, 'round')}, which is the "
                        f"{counted(limit, 'round')} this program asks about — keep going?"
                    ),
                    options=(again, NO_MORE_ROUNDS, STOP_ROUNDS),
                    default=again,
                    severity=Severity.ROUTINE,
                    timeout_default=False,
                ),
                tool="",
                call=("rounds",),
            )
        )
        match answer.value:
            case _ if answer.value == again:
                return allowed + limit
            case _ if answer.value == NO_MORE_ROUNDS:
                return None
            case _ if answer.value == STOP_ROUNDS:
                msg = f"this turn was stopped after {counted(self._ran, 'round')}, which is where it asked"
                raise _WalledError(msg)
            case _ if answer.by is By.TIMEOUT or answer.by is By.NOBODY:
                msg = (
                    f"this turn ran {counted(self._ran, 'round')}, and nobody said to go past the "
                    f"{counted(limit, 'round')} this program asks about"
                )
                raise _WalledError(msg)
            case _:
                msg = (
                    f"this turn ran {counted(self._ran, 'round')}, and the answer about the "
                    f"{counted(limit, 'round')} this program asks about was not one of the choices"
                )
                raise _WalledError(msg)

    async def _promoted(self, state: TurnState) -> TurnState:
        """Ask whether this aside stays in the conversation, and write the row that says it does.

        The question is asked at ``CONFIRM`` because that level's silence is "no": an aside is a thought
        beside the work, and an unattended run that kept every one of them would fill the conversation its
        person left alone. A yes writes one row where the conversation stands — the aside's own rows are
        already in the log, and this is the fact that tells a projection to read them.
        """
        ctx = state.ctx
        agreed = as_agreed(
            await ctx.ask(
                Confirmation(prompt="Keep this in the main conversation?", default=False, severity=Severity.CONFIRM),
                tool="",
                call=("aside",),
            )
        )
        if not agreed.accepted:
            return state
        return await self._append(state, Promoted(turn=ctx.turn_id))

    def _terminals_gone(self, state: TurnState) -> None:
        """Say the terminals a replaced broker took, if this conversation lost any.

        Taken at the top of a round, before anything is owed to the model, because it belongs with the
        other things said at a boundary: what a model needs to know before it chooses its next call. The
        refusal for an old id still stands, and this is the news arriving before the model would have
        spent a call on finding out.

        Nothing is written here: this fires a sentence, and :meth:`_told` is the one place a fired sentence
        becomes a row.
        """
        gone = state.ctx.host.pty.take_lost(state.ctx.session.session_id)
        if gone:
            state.ctx.session.notices.say(TERMINALS, lost_terminals(gone), summary=lost_terminals_summary(gone))

    async def _recovered(self) -> None:
        """Wait for what this conversation asked for in an earlier process, once at the round's head.

        A turn's first request is the whole reason this is here: the groups come back *before* the request
        is assembled, so a conversation that asked for them yesterday asks nothing today. What was slower
        than the file's wait arrives for a later round, and the sentence that says so is :meth:`_arrived`'s.

        Guarded by this round's scope like every other wait, so a turn stopped while the tools are still
        coming up ends there; the recovery itself was started by the tree, and another turn of another
        connection will find what it brought.
        """
        _ = await self._ctx.scope("tools").guard(self._giving.ready(self._ctx.session.session_id))

    async def _based(self, state: TurnState) -> None:
        """Keep what somebody else changed, so a sweep later cannot blame this turn's call for it.

        A call that cannot say what it touched is swept, and a sweep compares the tree with the version in
        force. Between two runs of this program the tree may have been written by anything — an editor, a
        formatter, another program — and that would arrive at the first mutating call as if the call had
        done it. So the tree is read before a turn asks anything, and what the last version does not hold
        is kept as a version of its own: it is a real change to this workspace, it just is not this turn's.

        A tree that is not there yet has nothing to compare, and a store that cannot answer leaves this
        unsaid for the reason a sweep gives up: a bookkeeping problem is not a reason to fail a turn.
        """
        if not state.ctx.host.workspace.root.exists():
            return
        _ = await self._executor.baselined(state.ctx, scope=state.ctx.scope("baseline"))

    async def _arrived(self, state: TurnState) -> None:
        """Say the groups that came up after the round asking for them had stopped waiting.

        Fired at the top of a round and written by :meth:`_told`, like every other sentence a boundary
        owes: what a model needs before it chooses its next call. Nothing is said while a group is still
        coming up, and nothing is said about one that stopped coming — the door it asked at refuses it by
        name, and a sentence here would be a second voice for one answer.

        The showing is not optional: the tools are in the process's table whether or not this session has
        been shown the group, and a model told about tools it cannot call is a model sent to a refusal.
        """
        ctx = state.ctx
        for group in sorted(ctx.session.arriving):
            if group in self._giving.recovering():
                continue
            came = self._giving.brought(group)
            ctx.session.arriving.discard(group)
            if came is None:
                continue
            if not await ctx.session.disclose([group]):
                # The group was shown in an earlier round or an earlier process, so there is no row to
                # write — but the block moved just now, and the count is what says so.
                _ = await ctx.session.notice_tools()
            _ = await ctx.host.trail.snapshot(ctx.session.session_id)
            text, summary = brought(group, len(came.specs), came.guide)
            ctx.session.notices.say(BROUGHT, text, summary=summary)

    async def _steered(self, state: TurnState) -> tuple[TurnState, bool]:
        """Write the lines a person said to this turn, in the seam between two of its rounds.

        The seam is the one place a row may be added without sitting inside the stretch a request was built
        from, so a line said while this turn is in flight is written here and read by the turn's next
        request. It changes nothing already decided: a call that went out has its result, and a program
        that is running is not interrupted. Answering true means there is a next round, because somebody
        said something after this one.

        The queue is emptied before the rows are written, so a line said during the writing waits for the
        next seam.
        """
        said = state.ctx.session.steers
        state.ctx.session.steers = []
        taken = state.ctx.session.inbox
        state.ctx.session.inbox = []
        state.ctx.session.accepted.extend(taken)
        for delivery in taken:
            state.ctx.session.received(delivery)
        said = [*said, *(one.prompt for one in taken)]
        for text in said:
            state = await self._append(state, User(text=text))
            self._emit(Steered(session=state.ctx.session.session_id, entry=state.cursor or ""))
        return state, bool(said)

    def _dropped(self) -> None:
        """Say that a line said too late for the last seam did not join this turn.

        A line that arrives after the final round has nowhere to be written — nothing may follow the turn's
        end row — and keeping it in the queue would put it into a later, unrelated turn. So it is dropped
        where the turn ends, and the person is told: a line that went nowhere has to be visible.
        """
        ctx = self._ctx
        late = ctx.session.steers
        ctx.session.steers = []
        if late:
            self._emit(TurnRefused(session=ctx.session.session_id, reason=Refusal.NOTHING_TO_STEER, holder=ctx.turn_id))

    async def _told(self, state: TurnState) -> TurnState:
        """Say the lines this session owes the model, at a boundary where nothing is being asked.

        Two boundaries and one rule. The top of every round, before the request is assembled, so that the
        model reads on *this* turn's next request what this turn just changed — a plan updated by a call
        is what the next round is for. And the settle, before the end row, so ``turn-ended`` stays the
        last line of a turn while the projection still ends with the reminder.

        Never in the middle of a round: a row appended between an answer and its results would sit inside
        the stretch a request was built from, and the next projection would read a conversation the
        request that produced it never saw.
        """
        ctx = state.ctx
        for _key, pending in ctx.session.notices.owed():
            state = await self._notice(state, pending)
        return state

    async def _notice(self, state: TurnState, pending: Pending) -> TurnState:
        """Write one line the session owes the model, and say where it landed.

        It appends for itself, because it is the one row that announces where it landed: the id is what a
        person's line names, so the call that writes the row answers with it, and the state is not read
        afterwards.
        """
        ctx = state.ctx
        entry = await ctx.host.trail.append(
            ctx.session.session_id,
            Notice(text=pending.body, summary=pending.summary, interrupted=pending.interrupted),
            begin_after=state.cursor,
            turn=ctx.turn_id,
        )
        self._emit(Noticed(session=ctx.session.session_id, entry=entry.id, summary=pending.summary))
        return replace(state, cursor=entry.id)

    async def _faulted(self, state: TurnState, exc: Exception) -> None:
        """Say what a turn raised, and keep its traceback where a reader can find it later.

        Both writes are best-effort and neither may replace the fault it is about: the turn is already on
        its way out with *exc*, and a diagnostic that raised on the way would hide it.
        """
        ctx = state.ctx
        summary = faulted(self._running, exc)
        with suppress(Exception):
            entry = await ctx.host.trail.append(
                ctx.session.session_id,
                Notice(text="", summary=summary),
                begin_after=state.cursor,
                turn=ctx.turn_id,
            )
            self._emit(Noticed(session=ctx.session.session_id, entry=entry.id, summary=summary))
        path = ctx.host.trail.debug_path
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

    async def _ended(self, cursor: str | None, *, reason: str, failure: Failure | None) -> str:
        """Write down that this turn ended, and answer the entry a reader finds it at.

        A row, for the reason a call's cost is a row: the event is for whoever is
        watching, and this is for whoever reads the log later. What it adds that nothing else has is that
        the turn *said* it ended — a journal whose rows simply stop cannot tell a turn that finished from
        a process that was killed in the middle of one, and the second is the case a person needs to know
        about, because nothing was settled.

        It hangs below the last entry of the turn, because a turn's end is a place the next message really
        does continue from. Nothing can be written after it: this is the last thing the turn does, which is
        what makes the row worth trusting as an answer — and it is why the cursor comes in as a parameter:
        what the session owed the model is written above it.
        """
        ctx = self._ctx
        entry = await ctx.host.trail.append(
            ctx.session.session_id,
            TurnEnded(
                turn=ctx.turn_id,
                deliveries=tuple(one.id for one in ctx.session.accepted),
                reason=reason,
                failure="" if failure is None else str(failure),
                kind=str(ctx.kind),
            ),
            begin_after=cursor,
            turn=ctx.turn_id,
        )
        return entry.id

    # -- the compaction -------------------------------------------------------------
    async def _summarized(self, state: TurnState) -> TurnState:
        """Ask the model for a summary of the stretch this turn was pointed at, and write that one row.

        A compaction is a turn because the request is one: it is cancelled like any other, it costs what
        it costs, and an endpoint that could not be reached still leaves an attempt. What it
        does *not* do is dispatch — a summary request carries no tools, and an answer that asked for one
        anyway is not something this turn can act on.

        The operator's line is a **directive**: the summary stands for the stretch below it,
        so a user row reading "please summarise this" would be a thing the model is told happened.

        The one request that cannot be checkpointed is this one. A compaction *is* what makes room, so
        putting a stretch aside to make room for it would be answering the question with itself; and its
        whole input is the conversation, so it can be too big before anything is asked. What is left is to
        cut the input and say so — the summary then begins partway through, and knows it
        (:meth:`_transcript`).
        """
        ctx = state.ctx
        system, instruction = ctx.host.prompt.summarize(state.text)
        shown = list(
            await self._seen(
                ctx,
                await ctx.host.trail.derive(ctx.session.session_id, state.cursor, thoughts=ctx.host.trim_old_thinking),
            )
        )
        room = self._room(state)
        shown, left = self._transcript(state, shown, system=system, instruction=instruction, room=room)
        if left:
            system, instruction = ctx.host.prompt.summarize(state.text, dropped=left)
        route = ctx.host.routes.resolve(ctx.session.route)
        ask = None if route is None else route.asking(ctx.session.model)
        request = Request(
            system=system,
            messages=(*shown, User(text=instruction)),
            tools=(),
            route="" if route is None else route.name,
            model="" if ask is None else ask.model,
            session_key=ctx.session.session_key,
            cache_key=ctx.session.cache_key,
        )
        if room and self._measure(state, request.messages, system=request.system) > room:
            msg = (
                f"a summary of this conversation needs {self._measure(state, request.messages, system=request.system)} "
                f"tokens and this route holds {room}, which is more than the instruction alone"
            )
            raise _WalledError(msg, failure=Failure.LIMIT)
        reply = await self.call(state, request)
        text = reply.text.strip()
        if not text:
            msg = "the model's summary was empty, so nothing was written"
            raise ModelFailed(Failure.PROTOCOL, msg)
        entry = await ctx.host.trail.append(
            ctx.session.session_id,
            Summary(text=text, replaces=await self._replaced(ctx.session.session_id, state.cursor)),
            turn=ctx.turn_id,
        )
        _ = await ctx.session.note_history()
        self._emit(Compacted(session=ctx.session.session_id, entry=entry.id, chars=len(text)))
        return replace(state, cursor=entry.id, more=False)

    async def _replaced(self, session: str, cursor: str | None) -> tuple[str, str] | None:
        """The stretch a summary stands for: the first and last rows of the chain it was given.

        ``replaces`` is bookkeeping a person reads ("this text stands for X..Y"), so it is worked out from
        the chain: the two ends of the very rows the request carried.
        """
        if cursor is None:
            return None
        rows = {row.id: row for row in await self._ctx.host.trail.entries(session)}
        chain: list[str] = []
        here: str | None = cursor
        while here is not None and here in rows:
            chain.append(here)
            here = rows[here].begin_after
        if not chain:
            return None
        return chain[-1], chain[0]

    # -- the stages ----------------------------------------------------------------

    async def assemble(self, state: TurnState) -> tuple[TurnState, Request]:
        """What the model is asked: the conversation up to ``cursor``, and the tools in name order.

        The conversation is the journal's projection, so a
        request is exactly "what the history says" and a second turn of the same session sees what the
        first one wrote without anything having to be handed over.

        The tools are the view this session has: the residents, plus the groups it has been shown, and
        the prompt the host was installed with says what that view means — the playbook of every group it
        can reach, and the index line naming the ones it cannot. A view is built per *round*,
        because a group asked for in one round arrives in the next — a block that changed inside
        a round would be a prefix that changed between two requests for no reason a provider could cache.

        ``route`` and ``cache_key`` are filled here for the same reason the tools are: both are facts
        about *this* request. Which route answers is read at this boundary, so a ``SetRoute`` lands on the
        next round, and a turn half way through keeps the route it started with: the key names the prefix by
        the session and the two counters that say where its prompt stands.

        The answer is the *state* as well as the request, because fitting a conversation to its route may
        write a row (:meth:`_fitted`): a checkpoint hides a stretch, so what the turn continues from is no
        longer what it was handed.
        """
        ctx = state.ctx
        self._table, self._executor = self._giving.table()
        route = ctx.host.routes.resolve(ctx.session.route)
        ask = None if route is None else route.asking(ctx.session.model)
        spoken = None if ask is None else ask.codec()
        deferred = Deferral()
        if spoken is not None and ask is not None:
            deferred = decide(
                codec=spoken,
                caps=ask.caps,
                switch=ctx.host.workspace.config.defer,
                always=ctx.host.workspace.config.always,
            )
        # Which block this round writes is the switch's answer: whole means every declaration is callable,
        # so a group arriving moves nothing; deferred means the catalog travels once and a reveal moves
        # permission; grows is the list this program used to write, rewritten on every reveal.
        whole = deferred.block is Block.WHOLE
        view = self._table.view(ctx.session.disclosed, reading=ctx.kind is TurnKind.ASIDE, whole=whole)
        system = ctx.host.prompt.compose(view, continuing=self._carrying_on(state))
        tools = view.prompts()
        if deferred.block is Block.DEFERRED:
            tools = view.offered(resident=self._table.catalog.resident, always=deferred.always)
        state = replace(state, ctx=replace(ctx, whole=whole))
        state, messages = await self._fitted(state, system=system, tools=tools)
        return state, Request(
            system=system,
            messages=messages,
            tools=tools,
            route="" if route is None else route.name,
            model="" if ask is None else ask.model,
            session_key=ctx.session.session_key,
            cache_key=ctx.session.cache_key,
        )

    async def _fitted(
        self,
        state: TurnState,
        *,
        system: str,
        tools: tuple[ToolDecl, ...],
    ) -> tuple[TurnState, tuple[AnyMessage, ...]]:
        """The conversation this request may carry: all of it, or all of it that still fits.

        A conversation has no size until somebody names a window, and only a route may: ``0`` is "this
        endpoint never said", and a denominator nobody stated is not a small one, so an unbudgeted route
        is sent its whole history however long it is.

        When the room is stated and the request outgrows it, the oldest **whole rounds** are put aside as
        a checkpoint. Three things here are decisions: the cut is by round, because half a
        round is a question with no answer or an answer to nothing; it goes *deep*, to half the room,
        because every checkpoint moves the prefix a provider
        cached and a shallow cut would move it every round; and it is written down, so the same history
        is read the same way twice and the entries are still there to travel back to. The line the model
        reads about it is a notice the session owes, said here because this is a boundary where no
        request is in flight.

        What is put aside is not kept anywhere else: it is out of the window and still in the log, which
        is a fact a person reads with ``/trajectory`` and ``/export``. The model is told the shape of what
        it is no longer shown (:meth:`_told`), and has no way to read the stretch back — a hole it must
        not mistake for nothing having happened, and one this build does not pretend is askable.

        What cannot be fitted even after that is the one case this refuses: a conversation whose newest
        round alone is too big ends the turn with ``LIMIT``. It is not sent to a provider that would
        reject it, and it is not pruned to nothing.
        """
        room = self._room(state)
        state, messages = await self._shown(state)
        size = self._measure(state, messages, system=system, tools=tools)
        if not room or size <= room:
            return state, messages
        taken = await self._put_aside(state, room=room, size=size)
        if not taken:
            msg = (
                f"this conversation needs {size} tokens and this route holds {room}, and nothing in it is "
                "old enough to put aside"
            )
            raise _WalledError(msg, failure=Failure.LIMIT)
        targets = tuple(row.id for row, _message in taken)
        ctx = state.ctx
        entry = await ctx.host.trail.append(
            ctx.session.session_id,
            Withheld(targets=targets, reason=OUTGREW, by=BY_BUDGET),
            begin_after=state.cursor,
            turn=ctx.turn_id,
        )
        # Said outward as well as written: a client's own cursor is where its next message continues from,
        # so a prune nobody announced is a stretch every other frontend would read back by growing from
        # below it.
        self._emit(Pruned(session=ctx.session.session_id, entry=entry.id, targets=targets, reason=OUTGREW))
        ctx.session.notices.say(
            ELIDED,
            elided(len(targets), by=BY_BUDGET),
            summary=elision_summary(len(targets), by=BY_BUDGET),
        )
        # The elision is the second number a provider's prefix cache keys on: what the next prompt holds
        # has changed, and a key that did not move would claim a prefix nobody answered for.
        _ = await ctx.session.note_history()
        state = await self._told(replace(state, cursor=entry.id))
        state, messages = await self._shown(state)
        left = self._measure(state, messages, system=system, tools=tools)
        if left > room:
            msg = (
                f"this conversation still needs {left} tokens and this route holds {room}, even after "
                f"putting {len(targets)} entries aside"
            )
            raise _WalledError(msg, failure=Failure.LIMIT)
        return state, messages

    def _measure(
        self,
        state: TurnState,
        messages: Sequence[AnyMessage],
        *,
        system: str = "",
        tools: Sequence[ToolDecl] = (),
    ) -> int:
        """How many tokens this request will be counted as, corrected by what the last one actually was.

        The character estimate is a rule of thumb; the provider's own count of the payload it was just
        handed is the correction, and :func:`~plyngent.kernel.budget.calibrated` applies it. A session that
        has asked nothing yet — or whose route just moved — has no correction and is measured as it is:
        off by whatever that request turns out to differ by, and the next one corrects it.
        """
        measured = estimate(messages, system=system, tools=tools)
        return calibrated(measured, state.ctx.session.calibration)

    def _room(self, state: TurnState) -> int:
        """How many tokens one request may be, or ``0`` when this route never said what it can hold.
        The room the answer will need is taken off the top: ``max_output`` is what a request is given for
        what it is about to say, and a budget that forgot it would fill the window exactly and then be cut
        off mid-sentence. A route whose window cannot even hold its own answer is a route whose numbers do
        not describe it, and nothing is invented from them: it is treated as one that never said a window.
        A route that asked for no limit has nothing taken off the top — what an answer may spend is the
        endpoint's decision — so the whole window is the request's.
        """
        asked = state.ctx.host.routes.asking(state.ctx.session.route, state.ctx.session.model)
        if asked is None or asked.caps.context_window <= 0:
            return 0
        room = asked.caps.context_window - asked.caps.max_output
        return max(0, room)

    async def _put_aside(
        self,
        state: TurnState,
        *,
        room: int,
        size: int,
    ) -> tuple[tuple[Entry, AnyMessage], ...]:
        """Which entries to put aside, and what they said: whole rounds, oldest first, to half the room.

        Read off the chain every time, because "what is still shown" is a fact
        about the log: an earlier checkpoint already hid a stretch, and what this one may hide is what
        that one left.

        The target is half the room: a conversation pruned exactly to the edge
        would be back at the wall within one answer, and every visit writes a row and moves a prefix.

        What each round is *measured* as is what the request would carry of it, which is the same
        :func:`~plyngent.kernel.trail.trimmed` rule the projection applies: counting a thought the
        request leaves out would free less than this promises, and the turn would end at the wall with a
        prune behind it.
        """
        ctx = state.ctx
        rows = {row.id: row for row in await ctx.host.trail.entries(ctx.session.session_id)}
        chain: list[Entry] = []
        here = state.cursor
        while here is not None and here in rows:
            chain.append(rows[here])
            here = rows[here].begin_after
        hidden = {target for row in chain if isinstance(row.payload, Withheld) for target in row.payload.targets}
        old = trimmed([(row.id, row.turn, row.payload) for row in reversed(chain)], ctx.host.trim_old_thinking)
        wanted, freed = size - room // 2, 0
        taken: list[tuple[Entry, AnyMessage]] = []
        for round_ in _rounds(chain, hidden=hidden, skipping=ctx.turn_id):
            if freed >= wanted:
                break
            for row, message in round_:
                taken.append((row, message))
                freed += self._measure(state, ((without_thinking(message) if row.id in old else message),))
        return tuple(taken)

    def _transcript(
        self,
        state: TurnState,
        messages: list[AnyMessage],
        *,
        system: str,
        instruction: str,
        room: int,
    ) -> tuple[list[AnyMessage], int]:
        """The newest part of a conversation that fits the room a summary is sent to, and how many were cut.

        Cut from the oldest, because a summary that begins partway through is still a summary of the part
        somebody is working on, while one that stops short is a summary of nothing anyone needs. Nothing is
        written down here and nothing is hidden: a compaction is already the last request a stretch is ever
        sent in, so what it leaves out is not kept from a later turn — it is simply not read aloud.
        """
        if not room:
            return messages, 0
        sizes = [self._measure(state, (message,)) for message in messages]
        total = self._measure(state, (*messages, User(text=instruction)), system=system)
        left = 0
        while left < len(messages) and total > room:
            total -= sizes[left]
            left += 1
        return messages[left:], left

    async def _shown(self, state: TurnState) -> tuple[TurnState, tuple[AnyMessage, ...]]:
        """The conversation as this route can read it, pictures and all — the value a request carries."""
        ctx = state.ctx
        sources: list[tuple[str, bool]] = []
        messages = await ctx.host.trail.derive(
            ctx.session.session_id, state.cursor, thoughts=ctx.host.trim_old_thinking, sources=sources
        )
        return replace(state, sources=tuple(sources)), await self._seen(ctx, messages)

    def _carrying_on(self, state: TurnState) -> str:
        """The section a turn the kernel started itself carries, and nothing for any other turn.

        A goal turn has no message of its own — nobody said anything — so what it is asked to do can only
        live in the prompt, and it is the one section that changes from one request to the next.
        """
        if state.ctx.kind is not TurnKind.GOAL:
            return ""
        return state.ctx.host.prompt.carrying_on(state.ctx.session.todos.reminder())

    async def _seen(self, ctx: TurnCtx, messages: tuple[AnyMessage, ...]) -> tuple[AnyMessage, ...]:
        """The conversation as this route can read it: a picture travels only where both sides can take it.

        Two gates, and both are needed. The *model's* ``pictures`` says what the model on the other end can
        read; the *dialect's* ``pictures`` says whether the wire has a channel for one at all — a row that
        declares none answers a tool with text alone. Where either says no, the handle stays in the words
        and nothing is fetched: the model reads what the tool said, which is true either way.

        The bytes are fetched here and stay out of the row, which is what keeps "a body never enters
        an entry" true while a model still sees an image.
        """
        asked = ctx.host.routes.asking(ctx.session.route, ctx.session.model)
        codec = None if asked is None else asked.codec()
        if asked is None or not asked.caps.pictures or codec is None or not codec.pictures:
            return messages
        seen: list[AnyMessage] = []
        for message in messages:
            if isinstance(message, Result) and message.documents:
                seen.append(await self._fetched(ctx, message))
            else:
                seen.append(message)
        return tuple(seen)

    async def _fetched(self, ctx: TurnCtx, message: Result) -> Result:
        """One tool result with the pictures among its handles filled in, and unchanged when there are none.

        A handle that is not a picture — a truncated body — is *not* attached: the whole point of the
        separation is that a handle says where content is and the media type says what it is, so only the
        ones the bytes identify as an image travel as an image.
        """
        pictures: list[Picture] = []
        for handle in message.documents:
            found = await ctx.host.documents.get(ctx.session.session_id, handle)
            if found is None:
                continue
            media = picture_media(found.data)
            if media is not None:
                pictures.append(Picture(media=media, data=found.data))
        return replaced(message, pictures=tuple(pictures)) if pictures else message

    async def call(self, state: TurnState, request: Request) -> Reply:
        """Ask the model for the next message, under the round's own address.

        The guard is what makes an interruption reach a request that is in flight: the round's scope sits
        under the turn's, so a cancel of either stops this, and the turn does not report itself finished
        while the request is still running.

        What the asking cost is said outward and written down here: every event on this lane is the
        kernel's to emit, and a model answers a value. An answer that stopped short
        is said the same way, because both are facts about the request that just came back and neither is
        the turn's end.

        What the model *is saying* is said outward while it is still saying it — one event per fragment,
        as they arrive — but the answer this returns is the whole one, because that is what the turn
        writes down. A model that cannot stream says one thing and no fragments, so this is
        one loop.
        """
        ctx = state.ctx
        path = ctx.host.trail.debug_path
        with location.set(
            Location(path, ctx.session.session_id, ctx.turn_id, state.cursor, state.sources) if path else None
        ):
            reply = await ctx.round_scope().guard(self._answered(state, request))
        if reply.usage.reported:
            await self._cost(state, reply, request)
        if reply.stop not in (Stop.DONE, Stop.CALLS):
            self._emit(
                AnswerCut(session=state.ctx.session.session_id, turn=state.ctx.turn_id, reason=str(reply.stop)),
            )
            self._cut_short(state, reply.stop)
        return reply

    def _cut_short(self, state: TurnState, stop: Stop) -> None:
        """Leave the model a line about the answer it gave that stopped before it was finished.

        A truncated answer is silent from the model's side: the next request carries half a thought as its
        own words, and nothing in the history says why it stops in the middle — so the model goes on as if
        it had finished. One reminder fixes that, written at the next boundary, because that is the
        first moment a request is not in flight.

        Only the two endings that say the answer stopped mid-thought are said: it reached the room it
        was given, or the endpoint paused its own work. A cut the provider chose — a content filter, a
        refusal — is not "there is more of this to say", and telling a model to carry on from a sentence
        it was stopped from saying would be this kernel giving advice about somebody else's decision.
        ``FAILED`` and ``UNKNOWN`` are not said either: the answer is kept and the word is recorded, and
        a word this build cannot read is no basis for telling a model what became of it.
        """
        if stop is Stop.LENGTH:
            said = "the answer you gave last stopped at the output limit, so it ended mid-thought"
            summary = "the last answer hit the output limit"
        elif stop is Stop.PAUSED:
            said = "the answer you gave last stopped where the server paused its own work, so it ended mid-thought"
            summary = "the last answer stopped where the server paused its own work"
        else:
            return
        state.ctx.session.notices.say(LIMIT, said, summary=summary)

    def _unfinished(self, reply: Reply) -> tuple[Reply, bool]:
        """An answer that stopped mid-thought, kept for what it said and asked again where it can be.

        Two decisions, and they are one function because the second depends on the first. The calls are
        dropped: a call is a value only when its arguments are whole, so an answer cut part way through
        one holds half a JSON text and nothing a tool may be run with — running it would be acting on
        arguments nobody finished writing.

        What is left is continued in this turn, because the person is already waiting and the answer has
        more to say: the reminder (:meth:`_cut_short`) tells the model where it stopped, and the next
        round asks from there. The count is the turn's own, and a turn that has spent its continuations
        ends here — which, for an answer that said nothing at all, is the failure it is.

        An answer that ended any other way is handed back untouched with no question asked.
        """
        if reply.stop not in (Stop.LENGTH, Stop.PAUSED):
            return reply, False
        said = replaced(reply, calls=())
        if not reply.text.strip():
            return said, False
        depth = self._ctx.host.retry_depth
        if not again(depth, self._tries):
            return said, False
        self._tries += 1
        return said, True

    async def _cost(self, state: TurnState, reply: Reply, request: Request) -> None:
        """Write down what this request cost, and what it was thought to cost, and then say it.

        The row comes first because the two are different readers: the event is the line a person sees
        while the turn is running, and the row is what makes "what has this conversation spent" a question
        that can be asked after the process that spent it is over. The price stays out of the kernel,
        so the three counts and the model that charged them are what is written — an outside reader adds
        up whatever a price list says, and cannot if the row does not name the model.

        ``estimate`` is of the very ``request`` this reply answers, which is the only payload its
        ``prompt`` count could belong to: pairing it with anything else would not measure this build's
        error but the difference between two decks of cards. The tool block is read from the same request
        for the same reason — how many declarations travelled, and under which disclosure state — because
        the block is the one part of a prefix this build moves while a conversation runs.
        """
        ctx = state.ctx
        usage = reply.usage
        sent = estimate(request.messages, system=request.system, tools=request.tools)
        tools_epoch, plan_epoch = ctx.session.prefix_epoch
        _ = await ctx.host.trail.append(
            ctx.session.session_id,
            UsageRow(
                turn=ctx.turn_id,
                route=ctx.session.route,
                epoch=ctx.session.route_epoch,
                prompt=usage.prompt,
                completion=usage.completion,
                cached=usage.cached,
                estimate=sent,
                tools=len(request.tools),
                tools_epoch=tools_epoch,
                plan_epoch=plan_epoch,
            ),
            turn=ctx.turn_id,
        )
        # What this conversation is carrying, beside the charge it came from: the provider's own count of
        # the payload and the answer, and the line pruning begins at. One row per conversation, and the
        # reader is a program with no kernel — it asks "is this big, and has anybody touched it lately"
        # about conclusions the log already reached.
        _ = await ctx.host.trail.weighed(
            ctx.session.session_id, live=usage.prompt + usage.completion, room=self._room(state)
        )
        # The same payload, counted twice: what this build said and what the provider charged. The ratio is
        # what the next decision is scaled by, so the session keeps it — and only while there is a charge
        # to compare against, since a route that reports nothing is not a route that charged nothing.
        if usage.prompt:
            ctx.session.calibration = (sent, usage.prompt)
        self._emit(
            Usage(
                session=ctx.session.session_id,
                turn=ctx.turn_id,
                prompt=usage.prompt,
                completion=usage.completion,
                cached=usage.cached,
            ),
        )

    async def _tried(self, state: TurnState, request: Request) -> Reply:
        """Ask, and ask again while the trouble is the world's and the ladder has a rung left.

        A turn asked again from inside costs the conversation no boundary at all: the failed request wrote
        an attempt and nothing else, the wait is sat through under this turn's own cancellation, and the
        request is the one that was already built. Only the last failure ends the turn, and that end is
        where a person reads what became of it.

        A kind the world may lift is the ladder's; a summary or an aside keeps the answer it got, because
        either is an answer of its own kind rather than a turn nobody could ask.
        """
        while True:
            try:
                reply = await self.call(state, request)
            except ModelFailed as unmet:
                await self._climbing(state, unmet)
                continue
            if reply.stop in (Stop.LENGTH, Stop.PAUSED) and not reply.text.strip():
                self._show_thoughts(state, reply)
                # An answer that ran out of room with nothing to continue from: the same request asked
                # again is the whole of the retry, because there is no sentence here to carry on with.
                await self._climbing(state, self._nothing_said(state, reply))
                continue
            return reply

    async def _climbing(self, state: TurnState, unmet: ModelFailed) -> None:
        """Write the attempt, then wait for the next one — or answer this failure, which ends the turn.

        The attempt row comes first because it is the record of a request nobody answered, and the ladder
        is the turn's: `[turn] retry_depth` counts how many of these one turn may write. The wait is under
        the turn's own address, so a stop reaches it while it is being sat through.
        """
        ctx = state.ctx
        await self._attempted(state, unmet)
        self._recorded = unmet
        if unmet.failure not in RETRIED or ctx.kind in NOT_RETRIED:
            raise unmet
        if not again(ctx.host.retry_depth, self._tries):
            raise unmet
        self._tries += 1
        waited = waiting(self._tries, asked=unmet.after)
        paused = Paused(attempt=self._tries, seconds=waited, depth=ctx.host.retry_depth)
        await self._pausing(ctx, paused, unmet.says)

    async def _answered(self, state: TurnState, request: Request) -> Reply:
        """Every fragment of the answer said outward as it arrives, and then the answer itself.

        A fragment is said in the vocabulary its half of the answer belongs to — words as
        :class:`~plyngent.wire.event.AssistantDelta`, thinking as
        :class:`~plyngent.wire.event.AssistantThought` — because the two are two things a person reads
        differently and a client may keep one and drop the other. What was said in pieces
        is remembered for the round so that a whole thought is not written twice (:meth:`dispatch`).
        """
        async for piece in state.ctx.host.model.stream(request):
            if isinstance(piece, Delta):
                self._spoken(state, piece)
                continue
            return piece
        msg = "the model's stream ended without the answer it was adding up to"
        raise ModelFailed(Failure.STREAM, msg)

    def _spoken(self, state: TurnState, piece: Delta) -> None:
        """One fragment outward, as the half of the answer it is a fragment of."""
        if not piece.text:
            return
        session, turn = state.ctx.session.session_id, state.ctx.turn_id
        if piece.part is Part.THOUGHT:
            self._thought_said = True
            self._emit(AssistantThought(session=session, turn=turn, text=piece.text))
            return
        self._emit(AssistantDelta(session=session, turn=turn, text=piece.text))

    def _show_thoughts(self, state: TurnState, reply: Reply) -> None:
        ctx = state.ctx
        thought = self._thought_said
        self._thought_said = False
        if not thought:
            # A route that does not stream its thinking said none of it yet: what it thought is said here,
            # in one piece each, so a person reads it whether or not the route could send it early.
            for one in reply.thoughts:
                if one.text:
                    self._emit(AssistantThought(session=ctx.session.session_id, turn=ctx.turn_id, text=one.text))

    async def dispatch(self, state: TurnState, reply: Reply) -> TurnState:
        """Write what the model answered, then run every call it asked for, as one batch.

        The answer is written before the first call runs, and that order is not a preference: a turn that
        stopped between the two would otherwise leave results whose question is nowhere in the history,
        and a model handed that history back would be reading answers to nothing.

        The calls run as far in parallel as the paths they hold allow
        (:meth:`~plyngent.kernel.executor.ToolExecutor.batch`), and their results are written in the order
        the model asked for them — one round has to leave one history, whichever call came back first.

        A reply that neither said nor asked anything writes no row: it is the one end of a round that is
        not an end, so the turn stops here saying the model answered nothing (:meth:`_nothing_said`).
        """
        ctx = state.ctx
        self._show_thoughts(state, reply)
        if not reply.text.strip() and not reply.calls:
            raise self._nothing_said(state, reply)
        said = await self._append(state, Assistant(text=reply.text, calls=reply.calls, thoughts=reply.thoughts))
        if reply.text:
            self._emit(AssistantText(session=ctx.session.session_id, turn=ctx.turn_id, text=reply.text))
        if not reply.calls:
            return replace(said, more=False)
        asked = [(self._addressing(), call) for call in reply.calls]
        # Written before anything is handed to a tool, so a process that dies mid-batch leaves a log
        # that says which calls it had started.
        for call in reply.calls:
            said = await self._append(said, Dispatched(turn=ctx.turn_id, call=call.id, kind=str(ctx.kind)))
        # Named before the first handler runs, because a fault in one of them is a sentence a person
        # reads: which call was in flight is the one thing that says where to look.
        self._running = tuple(call.tool for call in reply.calls)
        try:
            results = await self._executor.batch(ctx, asked)
        finally:
            self._running = ()
        for call, result in zip(reply.calls, results, strict=True):
            said = await self._changed(said, call, result)
            text = render(result)
            said = await self._append(
                said,
                Result(
                    call=call.id,
                    tool=call.tool,
                    status=result.status,
                    failure=result.failure,
                    text=text,
                    documents=result.handles,
                    reached=result.reached,
                ),
            )
        return replace(said, more=True)

    def _nothing_said(self, state: TurnState, reply: Reply) -> ModelFailed:
        """The failure a reply that neither said nor asked anything is, and why it is one.

        A model answers to be read or to be acted on, so a reply that does neither is not an answer at
        all: written into the history it would be a row nobody can read, and the round after it would ask
        the same question again. It is not a cut either — the endpoint said it had finished — so the kind
        is the one the answer's own ending implies, and ``PROTOCOL`` when it claimed an answer it did
        not give.

        The sentence names the one number that explains the shape: an answer that used its whole room and
        said nothing ran out of room in something nobody can read. Without it a person is left with a turn
        that ended and no reason, which is what makes an endpoint's silence look like a bug in here.

        An ending this build cannot read, and one the endpoint itself called a failure, carry that
        endpoint's own word as well: the log keeps no field for it, so a sentence is the only place it
        can be read later, and it is the one thing that answers "what does that word mean".
        """
        ctx = state.ctx
        said = "the model answered with nothing: no words, and no call to run"
        asked = ctx.host.routes.asking(ctx.session.route, ctx.session.model)
        allowed = 0 if asked is None else asked.caps.max_output
        if allowed and reply.usage.completion >= allowed:
            said = f"{said}; it used all {allowed} tokens the answer was given"
        if reply.ended:
            # The endpoint's own word, for the two endings where it is the only thing that can explain
            # the shape: one this build cannot read, and one where the endpoint says it broke.
            if reply.stop is Stop.UNKNOWN:
                said = f"{said}; its word for why, which this build has no reading for, was {reply.ended!r}"
            elif reply.stop is Stop.FAILED:
                said = f"{said}; the endpoint said the answer {reply.ended}"
        return ModelFailed(_NOTHING_SAID.get(reply.stop, Failure.PROTOCOL), said)

    async def _changed(self, state: TurnState, call: Call, result: ToolResult) -> TurnState:
        """Write what this call left different, directly below the result it belongs to.

        Below, and that is the whole of the ordering rule: the effect sits at the end of the
        chain the result ends, so the two are adjacent and neither names the other, while the row a turn
        continues from stays the result.

        A call that changed nothing writes nothing — the same rule a session's own settings follow — and a
        result produced without a store still records *what* changed with no version to read it back from,
        because "these paths are not what you last saw" is true whether or not this host keeps bytes.
        """
        row = state.ctx.effect(tool=call.tool, call=(call.id,), effects=result.effects)
        return state if row is None else await self._append(state, row)

    # -- the pieces ----------------------------------------------------------------

    async def _attempted(self, state: TurnState, unmet: ModelFailed) -> None:
        """Write down that a request was made and never answered, and under which route.

        A **root**, deliberately: an attempt is not a place a conversation continues from, so it goes
        beside the chain, and a turn that stopped here leaves the history it had, with no node every later
        message would descend from. It is also the only record of the
        route *epoch* that was in force — the setting says where the session is now, and this says where
        it was when it tried (R4's "attempt is a first-class citizen").
        """
        ctx = state.ctx
        route = ctx.host.routes.resolve(ctx.session.route)
        _ = await ctx.host.trail.append(
            ctx.session.session_id,
            Attempt(
                turn=ctx.turn_id,
                route="" if route is None else route.name,
                epoch=ctx.session.route_epoch,
                model=ctx.session.model,
                model_epoch=ctx.session.model_epoch,
                failure=str(unmet.failure),
                retry=str(OUTCOMES[unmet.failure][1]),
                says=unmet.says,
            ),
            turn=ctx.turn_id,
        )

    async def _append(self, state: TurnState, payload: AnyRecord) -> TurnState:
        """Write one entry at the end of the chain, and answer the state that continues from it.

        ``payload`` is one *record*, which is wider than a message: the bookkeeping this turn writes — an
        attempt, an effect — goes down the same road, so "what the history holds" still has one author.
        """
        ctx = state.ctx
        trail = ctx.host.trail
        entry = await trail.append(ctx.session.session_id, payload, begin_after=state.cursor, turn=ctx.turn_id)
        return replace(state, cursor=entry.id)

    def _addressing(self) -> tuple[str, ...]:
        """The segments the next call is named by — ``("tool-1",)``, ``("tool-2",)``, ….

        A tuple, because a call's place is a path: a program's step is named inside the
        call that runs the program (``tool-3/s1``), and being segments is what lets it be addressed at all
        — a cancellation segment may not hold a slash.
        """
        self._calls += 1
        return (f"tool-{self._calls}",)

    def _emit(self, event: AnyEvent) -> None:
        """Say something outward through the host's human channel, whether or not anybody is attached."""
        self._ctx.host.human.emit(event)
