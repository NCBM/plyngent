# As in `render`: the `case _ as never: assert_never(never)` at the end of the shell match is the
# assertion that a new event kind must fail to type-check in the half it belongs to. Pyright calls that
# pattern redundant because it has itself proved the union is covered. The redundancy *is* the assertion.
# pyright: reportUnnecessaryComparison=false

"""What the kernel said, in the words a person on a terminal reads.

The kernel says what happened; this module decides how it looks. :func:`render` is a pure function from
an event to the lines it produces, which is what lets a test compare the screen without a terminal and
what keeps the loop (:mod:`plyngent.cli.app`) from growing opinions about wording. :class:`Fold` is the
one stateful thing here, for the one case where an event does not have a line in it yet: an answer
arriving in pieces — as lines on a stream, or as markdown blocks and a window on a screen.

Three rules shape it:

* **Nothing about the terminal is decided here.** No width, no color, no cursor, no rewriting a line
  already drawn. A line here is a line; what it is *made of* is its text and its role, and a later layer
  turns the role into a style (:mod:`plyngent.cli.terminal`) or into nothing at all.
* **A role is what a line *is*.** The closed set (:data:`Role`) is the whole of what
  the renderer promises: the conversation itself, a tool's doing, the kernel's bookkeeping, a refusal,
  what an asking cost, or which way one row of a difference went. A color is one reader of it and a
  test is another.
* **The session is named only when it has to be.** One frontend may hold several sessions, so a line
  from the session in focus is bare, and a line from another one is prefixed with its name. The
  renderer does not assume there is only one session: the focus is an argument, and the default
  (:func:`focus`) is just what a single-session run passes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, assert_never

from msgspec.structs import replace
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from pygments.lexers import get_lexer_by_name  # pyright: ignore[reportUnknownVariableType] — untyped library
from pygments.styles import get_style_by_name  # pyright: ignore[reportUnknownVariableType]
from pygments.util import ClassNotFound

from plyngent.cli import markdown
from plyngent.wire.ask import Confirmation, FreeText, Secret, Selection, Severity
from plyngent.wire.event import (
    AnswerCut,
    AssistantDelta,
    AssistantText,
    AssistantThought,
    Batch,
    Changed,
    Compacted,
    CompactRefused,
    Deleted,
    DocumentStored,
    ExportRefused,
    GoalMode,
    GoalRefused,
    GoalSet,
    GrantRevoked,
    KernelLeaving,
    ModelSet,
    Noticed,
    OfferRefused,
    Persisted,
    PersistProblem,
    PersistRefused,
    PlanMode,
    PlanSet,
    Pruned,
    Refusal,
    Renamed,
    ResumeRefused,
    Retrying,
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
    Steered,
    ToolCalled,
    ToolReturned,
    TreeRow,
    TurnFinished,
    TurnRefused,
    TurnStarted,
    Usage,
    WorkspaceClosed,
    WorkspaceRefused,
)
from plyngent.wire.query import (
    AnyReply,
    Forest,
    GrantTable,
    Listing,
    LiveTurn,
    LiveTurns,
    MissingRoot,
    ModelBudget,
    ModelRow,
    ModelTable,
    PluginRow,
    PluginTable,
    RouteRow,
    RouteTable,
    ServerRow,
    ServerTable,
    ShadowedSkill,
    SkillRow,
    SkillTable,
    VersionPage,
)
from plyngent.wire.scope import CancelReason

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    # `pygments` has no public name for the type of a token, and this module says what it passes around:
    # the underscore is theirs, the alias is ours, and this is the one place it is reached for.
    from pygments.token import _TokenType as TokenKind  # pyright: ignore[reportPrivateUsage]

    from plyngent.wire.ask import AnyAsk
    from plyngent.wire.event import AnyEvent, ListedSession

type _Fragment = AssistantDelta | AssistantThought
"""One piece of one half of an answer, before the message it adds up to exists."""

DEFAULT_FOCUS = "main"
"""The session a single-session run shows bare."""

CODE_INDENT = "  "

YES = "Yes"
VIEW = "View"
NO = "No"
READ_OPTIONS = (YES, VIEW, NO)
"""The three things a person may do when a question's code is longer than the screen it stands on.

``View`` is not an answer: it opens the block on a screen of its own and comes back to the same question.
The other two are the words this program answers every yes-or-no question with, so what a menu takes is the
line a person could have typed.
"""

LONG_BLOCK = 24
"""How many lines of code a question shows under its sentence before the block goes to a screen of its own.

One screen of an ordinary terminal is about this many rows once the sentence, the prompt and the status
line have their own. The number is a threshold for a *shape*, not a limit on what may be read: past it the
person is offered the whole text in a pager, and nothing is shortened.
"""

THOUGHT_ROWS = 5
"""The most rows a thought is drawn in: the room a region gives it, and the whole of it, however much is said.

A thought that outgrows the room keeps its *end*, which is where it was going.
The room is not held open for a thought that does not fill it: what a region does not use is a row of the
conversation under it, and a thought one row long has nothing to put in the other four.
"""

MS_PER_SECOND = 1000
SECONDS_PER_MINUTE = 60
MINUTES_PER_HOUR = 60
"""The clock's own units, as the one place a duration is written down."""

DEFAULT_WIDTH = 80
"""How wide a screen is taken to be when nobody says: the classic terminal, and what a lane with no
screen to ask reads. A terminal passes its own every frame (:meth:`plyngent.cli.terminal.Terminal.width`).
"""

DIFF_ROWS = 40
"""How many rows of a change are shown: one screen, and no more.

A patch is read by the person watching and never by the model, so how long it may be is a question about a
screen and not about a wire. Forty rows is a screen at the height a terminal usually is; a change longer
than that is cut where it stops being readable in one look, and the row that says so names the version the
whole of it is kept under, which is what somebody needs to ask for the rest.
"""

type Thoughts = Literal["hide", "last5", "full"]
"""How much of what a model thought this run draws while it is thinking.

``hide`` draws none of it: a person who wants the conversation is not shown what led to it. ``last5``
draws the end of the thinking, in at most the five rows a region gives it (:data:`THOUGHT_ROWS`), and
takes the region down when the answer begins — so the screen it leaves behind is the one ``hide`` leaves,
and the reason to choose it is watching a slow model work. ``full`` draws every row of it and keeps it,
the way an answer is kept.

The words are declared here because they are three branches of :class:`Fold`; the file that sets one
names this type and never spells it again (:attr:`plyngent.cli.profile.THOUGHTS_WORDS`).
"""

DEFAULT_THOUGHTS: Thoughts = "last5"
"""What a run that was told nothing does: a thought is worth watching and worth dropping afterwards."""

type Role = Literal["assistant", "tool", "notice", "refusal", "usage", "thought", "added", "removed"]
"""What kind of line this is — the closed set the frontend chooses a style from.
``assistant`` is the conversation itself, ``tool`` is what a tool did, ``notice`` is the kernel's
account of its own bookkeeping, ``refusal`` is something that did not happen and why, ``usage``
is what an asking cost, ``thought`` is what the model thought before it said the answer, and
``added``/``removed`` are the two sides of a diff. The eight are kept apart because they are eight
different things to read, and a ninth has to be a decision, never a color that happens to fall
through.
"""


@dataclass(frozen=True, slots=True)
class Shown:
    """One line a person reads, and what kind of line it is.

    ``text`` is what is written; ``role`` is *why* it is written. They are two decisions that must not
    be mixed — a line's words are the event's, its look is the terminal's — so this is the last place
    the two travel together before one layer writes the text and the next chooses how it looks.

    ``spans`` is the one thing that is neither: an answer is markdown, and the parts of it that are bold or
    that are code words are the *event's* words too, laid out by the renderer that reads them. They are
    kept as the styles the answer was laid out with (:func:`styled` turns them into what a terminal
    paints), and they take no part in saying whether two rows are the same row: a row's identity is its
    words and its kind, and a frontend comparing two screens is comparing those.
    """

    text: str
    role: Role
    spans: tuple[tuple[str, str], ...] = field(default=(), compare=False)


type _Said = AssistantText | AssistantDelta | AssistantThought | ToolCalled | ToolReturned
"""What a turn said or did: the conversation itself, with the kernel's account of it kept apart below."""

type _Turned = TurnStarted | TurnFinished | TurnRefused | OfferRefused
"""What the kernel says about a turn: when it began, how it ended, and what it reported meanwhile."""

type _Reported = (
    KernelLeaving
    | SessionsListed
    | Renamed
    | Deleted
    | WorkspaceRefused
    | WorkspaceClosed
    | SpaceSet
    | Compacted
    | Pruned
    | DocumentStored
    | Routed
    | ModelSet
    | Persisted
    | PersistRefused
    | CompactRefused
    | ExportRefused
    | ResumeRefused
    | RouteRefused
    | RolledBack
    | RollbackRefused
    | GrantRevoked
    | Seeded
    | SeedRefused
    | Noticed
    | Steered
    | GoalSet
    | GoalRefused
    | PlanSet
    | SessionRefused
)
"""What the kernel reports about itself and the session it serves — every event that is not a turn's own
content, a fact about one asking, or a turn's shape. Written out by hand, with nothing inferred from
``AnyEvent``, so that a new kind of news fails at the branch that has to read it, in whichever third it
belongs to.
"""

type _Diffed = Changed
"""What one call left different. Its own reader because it is the one thing on this lane a person reads
in full, where every other row is a line: a difference is several rows, and it turns up between a call
and its result.
"""

type _Settled = (
    Compacted
    | Pruned
    | DocumentStored
    | Routed
    | ModelSet
    | Persisted
    | PersistRefused
    | RolledBack
    | GrantRevoked
    | Seeded
    | Noticed
    | Steered
    | GoalSet
    | PlanSet
    | Renamed
    | Deleted
)
"""What a session is now, said as one line: its summary, its route, what it stopped showing, what it
kept, and what the harness told the model — a line said to the turn in flight belongs here with the
reminder, because what both report is a row written where a person cannot see it being written. A document
belongs here kept may have been kept outside one.
"""

type _Declined = (
    CompactRefused
    | ExportRefused
    | ResumeRefused
    | RouteRefused
    | RollbackRefused
    | SeedRefused
    | GoalRefused
    | SessionRefused
    | WorkspaceRefused
)
"""What the kernel would not do, and why. One line each, and the same shape — a word for what was asked
for and the reason it did not happen — which is why they are read apart from what *is* true.
"""

type _Asked = Usage | AnswerCut | Retrying
"""What one request to a model cost, whether the answer it brought stopped short, and whether it is
about to be asked again."""

type _Row = tuple[str, Shown]
"""One line before it is named for the session on screen: whose it is, and the line itself."""


def focus(session: str | None) -> str:
    """The session a line is compared against: the one named, or the single-session default."""
    return DEFAULT_FOCUS if session is None else session


def render(event: AnyEvent, *, focus: str = DEFAULT_FOCUS, diff: bool = True) -> tuple[Shown, ...]:
    """The lines a person sees for one event, in the order they are written.

    A ``Batch`` is unfolded into the lines of its items: coalescing is a transport fact, and a person
    reads the same screen whether it happened or not.

    What a turn *said or did* is read apart from what the kernel *reports about it* — a message, a
    tool call and its result are the conversation itself, while the rest is bookkeeping about turns
    and sessions. Both halves are matched when every claim ends, so a new kind of news fails to
    type-check in the half it belongs to, and never goes silently unread.

    ``diff`` is whether a change is shown as the difference itself; a frontend told not to show patches
    still says that a call left something behind, because that is a fact about the workspace, and not
    about how much of it a screen can hold.
    """
    match event:
        case Batch(items=items):
            return tuple(line for item in items for line in render(item, focus=focus, diff=diff))
        case AssistantText() | AssistantDelta() | AssistantThought() | ToolCalled() | ToolReturned():
            rows = _said(event)
        case Usage() | AnswerCut() | Retrying():
            rows = _asking(event)
        case TurnStarted() | TurnFinished() | TurnRefused() | OfferRefused():
            rows = _turned(event)
        case Changed():
            rows = _diffed(event, diff=diff)
        case _ as rest:
            rows = _reported(rest, focus)
    return tuple(_named(session, focus, shown) for session, shown in rows)


@dataclass(frozen=True, slots=True)
class Painted:
    """What one event puts on the screen, in two degrees of finality.

    ``lines`` are whole and will never be written again. ``window`` is the block still being said, which
    the screen draws over itself on every frame — so it is a field of its own, kept out of ``lines``: a
    line that may be taken back is a different thing from one that may not.
    """

    lines: tuple[Shown, ...] = ()
    window: tuple[Shown, ...] = ()


class Fold:
    """What the kernel is saying, gathered until a piece of it is finished.

    A fragment is not a line. Written as one it becomes one, because a terminal puts nothing on the screen
    without a newline: ``one `` and ``line`` would arrive as two rows, and an answer said that way is a
    poem whose breaks are wherever the network split it. So fragments are gathered here, and only what is
    finished goes out — which is also what lets an answer be read while it is being said.

    What "finished" means is the one thing this class is told at birth:

    * **a lane that cannot move its cursor** finishes lines: a newline ends one, and there is nothing else
      it could do with a half-line but wait (:mod:`plyngent.cli.app` hands it to a stream).
    * **a screen** finishes blocks: the text is cut at blank lines, and every closed block is rendered as
      markdown once and never touched again. The block still being written is handed over as it stands, on
      every fragment, and drawn where it lies — the region that holds it belongs to the terminal, which
      erases exactly what it drew and never asks this object how many rows that was. Nothing here counts
      rows and nothing here bounds a block: how much of one fits is the screen's own answer
      (:attr:`plyngent.cli.terminal.Terminal.cap`), and a block that does not fit keeps its *end*.

    The whole message that follows the fragments is not laid out again: the pieces already were the answer,
    and what a person read stands as the blocks they closed. Whether a message was said in pieces is
    therefore this object's own bookkeeping — a frontend's picture is not part of the transcript, so the
    kernel is never asked. A message that was *not* said in pieces has nothing on the screen yet, and is
    laid out here.

    The other half of a streamed answer is what the model *thought*, and it is the second thing this class
    is told at birth (:data:`Thoughts`): it is not the conversation, so a screen may be told to keep none
    of it, to watch it in the region that is taken back on every frame, or to read it as the block of
    markdown it is. ``full`` is the only one of the three that borrows the rules above; ``hide`` draws no
    line at all, and ``last5`` draws the thought and lets it go when the answer begins.

    It is the loop's, one per client (:func:`render` stays a function of one event). A tail nobody
    finished is committed by the next event that has to go on the screen, so nothing stays unsaid behind
    a turn.
    """

    _markdown: bool
    _thoughts: Thoughts
    _text: str
    """The block being written, in the model's own words, and of one half of the answer."""
    _window: tuple[Shown, ...]
    """The rows that block was drawn as on the last fragment — the region, and never a line of history."""
    _tail: tuple[Shown, ...]
    """The rows a thought has already been drawn as, kept only so a long one is not laid out again.
    No row of this is history: it goes with the thinking it was showing (:meth:`_closed`).
    """
    _wrote: bool
    """Whether anything has been written, so that a block knows whether a blank line comes before it."""
    _who: str
    _turn: int
    _spoke: tuple[str, int] | None
    """The turn whose answer has already reached the screen as fragments.

    A turn says its answer twice — once in pieces, once as the message they add up to — and a person has
    read the first. So the whole message is not laid out again, and this is the only record that it was
    said. It is a pair and not a flag because the mark has to outlive a *block*: an answer whose blank
    line closed a block is still a turn whose message arrives as the whole of those fragments. It is read
    and cleared by the message it suppresses, so the next round of the same turn — a message of its own,
    which may arrive whole — is laid out.
    """
    _part: Role
    """Which half of the answer the text being held belongs to, so it is closed as what it was."""

    def __init__(self, *, markdown: bool = False, thoughts: Thoughts = DEFAULT_THOUGHTS) -> None:
        self._markdown = markdown
        self._thoughts = thoughts
        self._text = ""
        self._window = ()
        self._tail = ()
        self._wrote = False
        self._who = ""
        self._turn = 0
        self._spoke = None
        self._part = "assistant"

    def push(
        self, event: AnyEvent, *, focus: str = DEFAULT_FOCUS, width: int = DEFAULT_WIDTH, draw: bool = True
    ) -> Painted:
        """What this event puts on the screen, in the order it is written.

        Only the two kinds of message that arrive in pieces are read here; everything else is one event
        with its lines in it, and it is :func:`render`'s — so there is no match over the whole union here,
        and no closed set to keep in step with :func:`render`'s.

        A ``Batch`` is unfolded first, for the reason the renderer unfolds one: coalescing is a transport
        fact, and a fragment inside a batch is a fragment all the same. What it is unfolded into is the
        *runs* of fragments it holds (:func:`_runs`), so a message carrying a hundred pieces costs one block
        laid out, and a hundred pieces cost one block.

        ``draw`` is whether this frame is one a screen is going to show. A fragment that arrives between two
        frames is still *gathered* — the text is the block's, and nothing may be dropped — but the block is
        not laid out again until a frame that is drawn asks for it, because laying out a block costs what
        the block is long and not what the row added to it was (see :meth:`plyngent.cli.terminal.Terminal.due`).
        """
        if isinstance(event, Batch):
            lines: tuple[Shown, ...] = ()
            for item in _runs(event.items):
                lines += self.push(item, focus=focus, width=width, draw=draw).lines
            return Painted(lines, self._window)
        if isinstance(event, AssistantDelta):
            return self._gathered(event, "assistant", focus, width, draw=draw)
        if isinstance(event, AssistantThought):
            return self._thinking(event, focus, width, draw=draw)
        if isinstance(event, AssistantText):
            return self._answered(event, focus, width)
        closed = self._closed(focus, width)
        return Painted(closed.lines + render(event, focus=focus))

    def _answered(self, event: AssistantText, focus: str, width: int) -> Painted:
        """The whole message, which is what a person reads when the pieces were not read instead.

        The kernel says an answer twice: once in the fragments it arrived in, and once as the message they
        add up to, because the history has to have the second. A person has read the first, so the second is
        not laid out again — what is still being written is finished, and that is the whole of it. Whether
        an answer came in pieces is what :attr:`_spoke` remembers, and it is read and cleared here: the next
        round of the same turn is a message of its own, and may arrive whole.
        """
        spoke, self._spoke = self._spoke == (event.session, event.turn), None
        if spoke:
            return self._closed(focus, width)
        if not self._markdown:
            closed = self._closed(focus, width)
            return Painted((*closed.lines, *render(event, focus=focus)))
        return Painted(self._whole(event, focus, width))

    def close(self, *, focus: str = DEFAULT_FOCUS, width: int = DEFAULT_WIDTH) -> Painted:
        """Finish whatever is being held, so the next line begins where it should.

        A row this client writes under a call's result is not part of what the model said, so the tail
        still being held has to become final first — the same order :meth:`push` keeps for an event that
        is not a fragment.
        """
        return self._closed(focus, width)

    def disown(self) -> None:
        """Drop what is being held, without saying it again: somebody else has drawn a row under it.

        A prompt draws the whole terminal itself and the region comes down with it, so the words that were
        standing there have been read and are not history. Writing them again below the prompt would say the
        same sentence twice, so the text goes. What the prompt did *not* do is take back the blocks a blank
        line closed — those are rows of the transcript, and they stay.

        A lane with no region has written nothing yet, so there it is nothing at all: the line is still owed
        to the file or the pipe it is going to.
        """
        if not self._markdown:
            return
        self._text, self._window, self._tail = "", (), ()

    def _gathered(
        self,
        event: AssistantDelta | AssistantThought,
        part: Role,
        focus: str,
        width: int,
        *,
        draw: bool = True,
    ) -> Painted:
        """One fragment: whatever it finished becomes final, and the rest is the block still being written.

        ``part`` is which of the two a fragment belongs to, and it is the *closing* rule as well as the
        drawing one: a thought and the answer it led to are two blocks, so the thought is finished the
        moment the answer starts, and neither is held across the other.

        A frame that is not drawn adds the text and nothing else: what it would have laid out is laid out
        by the next frame that is, from the whole of what has been gathered by then.
        """
        # Another turn talking before this one closed: nothing can be held from two turns at once, because
        # the screen is one column and only one of them can be the open one. A new turn also starts its own
        # spacing — the blank line a block is set apart with belongs to the message it is in — and its own
        # answer, so an answer this turn read in pieces is not one the next turn has read (:attr:`_spoke` is
        # a pair, and another turn's pair does not match). The same goes for the other half of the answer,
        # whose block is finished when the half changes: a thought finishes when the words begin, and the
        # words finish when a thought begins.
        new_turn = (self._who, self._turn) != (event.session, event.turn)
        if new_turn or self._part != part:
            started = self._closed(focus, width).lines
            self._wrote = False
        else:
            started = ()
        self._who, self._turn, self._part = event.session, event.turn, part
        # Only a fragment of the *answer* makes the message that follows it one already said: a thought is
        # never said again as a whole, so it must not make the words that come after it disappear.
        if part == "assistant":
            self._spoke = (self._who, self._turn)
        self._text += event.text
        if not draw:
            return Painted(started, self._window)
        if not self._markdown:
            whole, self._text = _ended(self._text)
            return Painted(started + tuple(_named(event.session, focus, Shown(line, part)) for line in whole))
        blocks, self._text = markdown.chunks(self._text)
        lines = started + tuple(line for block in blocks for line in self._block(block, part, focus, width))
        window = self._rows(self._text, part, focus, width)
        self._window = window
        return Painted(lines, window)

    def _thinking(self, event: AssistantThought, focus: str, width: int, *, draw: bool = True) -> Painted:
        """One fragment of what the model is thinking, drawn the way this run asked for it.

        ``full`` is the machinery above, because a thought a run asked to read is kept the way an answer
        is. ``hide`` draws no line and finishes what is still being held first — a round that has begun
        thinking is a round whose words, if there were any, are over. ``last5`` draws the thought and lets
        it go.
        """
        if self._thoughts == "full":
            return self._gathered(event, "thought", focus, width, draw=draw)
        if self._thoughts == "hide":
            return self._closed(focus, width)
        return self._scrolled(event, focus, width, draw=draw)

    def _scrolled(self, event: AssistantThought, focus: str, width: int, *, draw: bool = True) -> Painted:
        """One fragment of a thought, drawn in the region and nowhere else.

        Nothing here becomes a line: the rows are the block still being written, and the screen takes them
        back on every frame. That is the whole difference from ``full``, and it is why no row of this
        reaches the transcript — a run that chose ``last5`` is left with the screen ``hide`` leaves.

        A *closed* block is laid out once and kept (:attr:`_tail`), so what one fragment costs is a frame's
        rendering of the block still being written. How much of all of it the screen shows is the
        terminal's own answer, and the end is the part it keeps.
        """
        lines: tuple[Shown, ...] = ()
        if (self._who, self._turn) != (event.session, event.turn) or self._part != "thought":
            lines = self._closed(focus, width).lines
        self._who, self._turn, self._part = event.session, event.turn, "thought"
        if not self._markdown:
            # No cursor, no region: a stream cannot take a row back, so there is nothing to scroll a
            # thought in, and ``last5`` shows this lane what ``hide`` shows it — nothing at all. ``full`` is
            # the setting that says the thinking itself belongs in the lane.
            return Painted(lines)
        self._text += event.text
        if not draw:
            return Painted(lines, self._window)
        blocks, self._text = markdown.chunks(self._text)
        for block in blocks:
            self._tail += self._rows(block, "thought", focus, width)
        window = self._room((*self._tail, *self._rows(self._text, "thought", focus, width)))
        self._window = window
        return Painted(lines, window)

    def _room(self, window: tuple[Shown, ...]) -> tuple[Shown, ...]:
        """One thought's rows, as many as it has and never more than the room it is given.

        A thought that outgrows the room (:data:`THOUGHT_ROWS`) keeps the *end*, which is what a reader of
        one needs. What it does not do is hold the room open: a thought one row long is one row, because
        the rows a region does not use are rows the conversation under it does not get back.
        """
        return window[-THOUGHT_ROWS:]

    def answering(self) -> bool:
        """Whether an answer is on the screen as a region, its rows not written out yet.

        A thought's region is not one, even though it stands in the same place: nothing of it reaches the
        transcript when it ends, so a row written under it is written where it belongs and is never said
        again. That is the whole difference the caller needs, and it is why this is not "a region is
        standing".
        """
        return self._part == "assistant" and bool(self._window)

    def _whole(self, event: AssistantText, focus: str, width: int) -> tuple[Shown, ...]:
        """A message that arrived all at once, as the blocks a streamed one would have made.

        The same two steps the stream takes, run on a text that is already finished: cut it at the blank
        lines that close a block, and lay each block out. What is different is only that nothing is left
        over — the last block is closed too, because there is no more to come.
        """
        # Whether a blank line belongs in front of the first block. The streamed lane starts its own
        # spacing whenever the half of the answer changes, so a thought never opens a gap above the words
        # it led to; the same fact decides it here, and it is read before ``_closed`` resets the part.
        spaced = self._wrote and self._part == "assistant"
        started = self._closed(focus, width).lines
        self._who, self._turn, self._part = event.session, event.turn, "assistant"
        blocks, rest = markdown.chunks(event.text)
        if rest.strip():
            blocks += (rest,)
        lines: tuple[Shown, ...] = started
        for block in blocks:
            rows = self._rows(block, "assistant", focus, width)
            if not rows:
                continue
            lines += (Shown("", "assistant"), *rows) if spaced and lines else rows
            spaced = True
        self._wrote = bool(lines)
        return lines

    def _closed(self, focus: str, width: int) -> Painted:
        """Everything still being held becomes final: a line in one lane, a block in the other.

        A thought reaches this with :data:`Thoughts` set to ``full``, and with nothing to finish under the
        other two: under ``last5`` the rows a region was drawing go with the thinking they were drawing —
        what a run that chose it is left with on the screen is what ``hide`` leaves there.
        """
        text, self._text, self._window = self._text, "", ()
        part, self._part = self._part, "assistant"
        if part == "thought" and self._thoughts == "last5":
            self._tail = ()
            return Painted()
        if not text:
            return Painted()
        if self._markdown:
            return Painted(self._block(text, part, focus, width))
        return Painted((_named(self._who, focus, Shown(text, part)),))

    def _block(self, block: str, part: Role, focus: str, width: int) -> tuple[Shown, ...]:
        """One closed block, set apart from what came before it the way markdown's blank line was."""
        rows = self._rows(block, part, focus, width)
        if not rows:
            return ()
        spaced = self._spaced(rows, part)
        self._wrote = True
        return spaced

    def _spaced(self, rows: tuple[Shown, ...], part: Role) -> tuple[Shown, ...]:
        """A block with the blank line in front of it that its own blank line stood for.

        A block is rendered on its own, so the separation markdown would have drawn between two of them is
        not in either one of them; it is written here, and only where something came before.
        """
        return (Shown("", part), *rows) if self._wrote else rows

    def _rows(self, text: str, part: Role, focus: str, width: int) -> tuple[Shown, ...]:
        """One piece of markdown as the rows it takes — a final block and a region are drawn alike.

        The prefix a line may wear is taken off the width before the text is laid out, because the width is
        the terminal's and the prefix is written into it: laid out for the whole width and prefixed after,
        every row of a named session runs over the edge and the terminal wraps it into more rows than were
        drawn.
        """
        if not text.strip():
            return ()
        inner = width - len(_prefix(self._who, focus))
        # An answer is a document and is written as one. A thought is not: it is the model's own working,
        # drawn in a strip that is replaced on every frame, and a heading in it would be louder than the
        # answer the thinking was for. So the runs are kept for the answer, and a thought is its role.
        written = part == "assistant"
        return tuple(
            _named(self._who, focus, Shown(markdown.plain(row), part, spans=row if written else ()))
            for row in markdown.runs(text, width=inner)
        )


@dataclass(frozen=True, slots=True)
class Frame:
    """What one event puts on the screen: the conversation, and what this client says about itself.

    The two are different streams and different hands. A kernel event is the conversation and goes
    where the conversation goes; what a frontend works out on its own — where this session is, what a
    turn has cost — goes to the notices, so a program driving this one over a pipe reads the kernel's
    own words.
    """

    said: Painted = Painted()
    told: tuple[Shown, ...] = ()


BAR = "│"
"""The bar a decorated row is drawn with, and the character the same row ends with."""
CORNER = "╰"

WORKSPACE_COLUMNS = 32
"""How wide the workspace's own name may be on a status line before its front is dropped."""


def workspace_label(root: str, /, *, home: str | None = None) -> str:
    """A workspace as a status line says it: under the home directory when it is, and short enough.

    A path is shortened at its *front*, because the end is the part that names the project: ``…/repo``
    says which workspace this is while ``/home/somebody/Projects/…`` does not. It is computed once, when
    the program starts,— which is why it is a function of a path
    the machine from inside a renderer.
    """
    place = Path(root)
    house = Path(home) if home is not None else Path.home()
    said = (
        "~/" + place.relative_to(house).as_posix()
        if place.is_relative_to(house) and place != house
        else place.as_posix()
    )
    if len(said) <= WORKSPACE_COLUMNS:
        return said
    parts = Path(said).parts
    label = "…/" + "/".join(parts[-2:])
    return label if len(label) <= WORKSPACE_COLUMNS else "…/" + parts[-1]


class Stage:
    """Where this conversation is, and what it has cost so far — the stateful half of the screen.

     :func:`render` is a function of one event, and that is what lets a screen be compared without a
     terminal; but "where am I" and "what did this turn cost" are questions about a *stretch* of events,
    , so they live here. One per client, like :class:`Fold`, and what it hands back
     is still lines and roles: nothing here decides a width, a color, or a cursor.

     Three things are added, each as a row of its own, and no row that already exists is rewritten. That
     is deliberate: a frontend's idea of how a call *reads* must not change what a call *said*, because
     those words are the kernel's, and the one place they are written is :func:`render`.

     * a **status line** where a turn starts and ends and where a route changes — the session, the
       workspace, the route answering it, the way this run answers questions, and how full the context
       was at the last ask;
     * a **cost row** under a call's result: how long it took, from the kernel's own measurement
       (:attr:`~plyngent.wire.event.ToolReturned.elapsed_ms`), because a number this client timed would
       be how long the *terminal* waited;
     * a **tally** where a turn ends: how many steps, how many calls, how many tokens.

     ``decorated`` is whether this lane may draw: the same rows carry a box-drawing bar here and the word
     that says the same thing on a stream that is not a terminal, which is the distinction
     :class:`~plyngent.cli.terminal.Terminal` already makes for a block that grows in place.
    """

    _fold: Fold
    _decorated: bool
    _diff: bool
    _session: str
    _workspace: str
    _mode: str
    _routes: dict[str, str]
    _models: dict[str, str]
    _held: tuple[Shown, ...]
    """Rows that arrived while the answer was still standing as a window, and wait for it to land.

    The window is the answer *being said*, and the screen redraws it on every frame. A row written while
    it stands would be drawn inside it and then taken back with it on the next frame — and forcing the
    window to land first is worse, because the last of the answer is still in there and would be written
    as final rows that the whole message then lays out again. So such a row waits here, and the frame
    that ends the window carries them out after it.
    """
    _turn: int
    _steps: int
    _calls: int
    _prompt: int
    _completion: int
    _context: int
    _window: int
    _debug: bool
    _thoughts: Thoughts
    _thought: bool
    """Whether a thought has arrived for the turn this stage is in the middle of.

    A run can be set to draw the thinking and be told nothing at all: an endpoint that never sends one
    leaves the screen exactly as ``hide`` would, and the two are the same picture. This is what tells them
    apart, and it is the one fact this client can vouch for — what arrived, and never why it did not.
    """

    def __init__(
        self,
        *,
        session: str,
        workspace: str = "",
        mode: str = "",
        decorated: bool = False,
        diff: bool = True,
        markdown: bool = False,
        thoughts: Thoughts = DEFAULT_THOUGHTS,
        debug: bool = False,
    ) -> None:
        self._fold = Fold(markdown=markdown, thoughts=thoughts)
        self._decorated = decorated
        self._diff = diff
        self._session = session
        self._workspace = workspace
        self._mode = mode
        self._routes = {}
        self._models = {}
        self._turn = 0
        self._steps = 0
        self._calls = 0
        self._prompt = 0
        self._completion = 0
        self._context = 0
        self._debug = debug
        self._thought = False
        self._context = 0
        # The denominator a route announced, or zero when it never said: a share is only said when both
        # halves of it are known, and a window nobody stated is not a small one.
        self._window = 0
        self._held = ()
        self._thoughts = thoughts

    def answering(self, mode: str) -> None:
        """Say which way this run answers questions now, for the next status line to read.

        It is the one row this stage cannot work out from an event: a policy is this frontend's own, so
        a person who turns it on mid-run is the only source for it, and a status line that kept the old
        word would be describing a run that is over.
        """
        self._mode = mode

    def push(self, event: AnyEvent, *, width: int = DEFAULT_WIDTH, draw: bool = True) -> Frame:
        """What this event puts on the screen, as the conversation and as this client's own rows.

        A ``Batch`` is read as the runs of fragments it is made of (:func:`_runs`): a hundred pieces of one
        answer are one piece of it, so the message a client was sent for being behind costs one block laid
        out.

        ``draw`` is whether this frame is one the screen is going to show. What a fragment arriving between
        two frames still does is gather its text — nothing is dropped for not being drawn — and the block it
        belongs to is laid out by the next frame that is (:meth:`Fold.push`).
        """
        if isinstance(event, Batch):
            frame = Frame()
            for item in _runs(event.items):
                one = self.push(item, width=width, draw=draw)
                frame = Frame(Painted(frame.said.lines + one.said.lines, one.said.window), (*frame.told, *one.told))
            return frame
        if isinstance(event, AssistantText | AssistantDelta | AssistantThought):
            # A fragment is the fold's in every respect, including the message it adds up to.
            if isinstance(event, AssistantThought) and event.session == self._session:
                # What a person was shown is the fold's answer; what a person was *sent* is this one, and
                # it is the only half of the pair this client can vouch for (:meth:`_unthought`).
                self._thought = True
            return Frame(said=self._said(event, width, draw=draw))
        if isinstance(event, Routed):
            return self._routed(event, width)
        if isinstance(event, ModelSet):
            return self._modeled(event, width)
        return Frame(said=self._said(event, width, draw=draw), told=self._noticed(event))

    def disown(self) -> None:
        """Drop what the answer is holding, for a prompt that is about to draw its row under it.

        This stage's own rows are not affected: they are about the turn, and a question does not change
        where the conversation stands.
        """
        self._fold.disown()

    def _routed(self, event: Routed, width: int) -> Frame:
        """A route, which is either where this conversation *is* or something that happened to it."""
        self._routes[event.session] = event.route
        if event.opening:
            # The answer to attaching is the state this client started in, and a row for it would say a
            # thing nobody did.
            return Frame()
        return Frame(said=self._fold.push(event, focus=self._session, width=width), told=(self._status(event.session),))

    def _modeled(self, event: ModelSet, width: int) -> Frame:
        """The model this conversation asks for: where it stands, or what a person just chose.

        The window is read here because it is the model's number, and the line a frontend draws is fuller
        or emptier as soon as a second model answers the same conversation.
        """
        self._models[event.session] = event.model
        if event.session == self._session:
            self._window = event.context_window
        if event.opening:
            return Frame()
        return Frame(said=self._fold.push(event, focus=self._session, width=width), told=(self._status(event.session),))

    def _said(self, event: AnyEvent, width: int, *, draw: bool = True) -> Painted:
        """The conversation's own rows for one event, with this stage's row where it belongs."""
        if isinstance(event, AssistantText | AssistantDelta | AssistantThought):
            # Only a fragment needs the fold's own rules: what it is holding, and the message it adds up
            # to. Everything else is one event with its rows in it, and this is what ``Fold``
            # would have done with it — with the one answer a stage has and a fold does not.
            said = self._fold.push(event, focus=self._session, width=width, draw=draw)
            if not isinstance(event, AssistantText) or self._fold.answering():
                return said
            # The message that ended the answer: the rows that were waiting for it go out after it, which
            # is where they belong — the answer is whole, and what it cost is written under it.
            held, self._held = self._held, ()
            return Painted((*said.lines, *held), said.window)
        if self._fold.answering() and not isinstance(event, AnswerCut | TurnFinished):
            # An answer is on the screen as a region, and a row written now would be drawn inside it and
            # taken back with it on the next frame. Landing the region first is worse: the last of the
            # answer is still in there, and it would be written as final rows that the whole message then
            # lays out again. So the row waits, and the frame that ends the region carries it out after.
            #
            # Two events end it themselves: a cut says the answer stopped where it stopped, and a turn's
            # end says nothing more is coming for it at all. Neither can be waited for, since the row that
            # says so would be the row that waits, and a sentence held for an answer that never resumes is
            # a sentence nobody reads.
            self._held = (*self._held, *render(event, focus=self._session, diff=self._diff))
            return Painted()
        closed = self._fold.close(focus=self._session, width=width)
        rows = (*closed.lines, *self._held, *render(event, focus=self._session, diff=self._diff))
        self._held = ()
        if isinstance(event, ToolReturned):
            rows = (*rows, _named(event.session, self._session, Shown(self._cost(event.elapsed_ms), "usage")))
        return Painted(rows)

    def _noticed(self, event: AnyEvent) -> tuple[Shown, ...]:
        """What this client has to say about the event: where it is, what the turn has cost, and — under
        ``--debug`` — the one thing a screen cannot show by not showing it."""
        if isinstance(event, TurnStarted) and event.session == self._session:
            self._turn, self._steps, self._calls, self._completion, self._prompt = event.turn, 0, 0, 0, 0
            self._thought = False
            return (self._status(event.session),)
        if isinstance(event, Usage) and event.session == self._session:
            self._steps += 1
            self._prompt = event.prompt
            self._completion += event.completion
            self._context = event.prompt
            return ()
        if isinstance(event, ToolCalled) and event.session == self._session:
            self._calls += 1
            return ()
        if isinstance(event, TurnFinished) and event.session == self._session:
            return (self._status(event.session), self._tally(event.turn), *self._unthought())
        return ()

    def _unthought(self) -> tuple[Shown, ...]:
        """The line a run that was told to draw the thinking owes when there was none to draw.

        A viewport with nothing in it is the same picture as a run told to hide the thinking, and a person
        looking at that picture cannot tell which of the two they are looking at. So one row says it, and
        only where somebody asked for the details: it is a fact about a run, not about a turn's content.

        What it says is what this client knows — nothing arrived in this turn — and never why. An endpoint
        that sent no reasoning is a guess, and a guess printed on the screen is worse than the silence it
        replaces.
        """
        missing = self._thoughts != "hide" and not self._thought
        self._thought = False
        if not (self._debug and missing):
            return ()
        return (notice("its answer carried no thinking: this run was sent none, so nothing was drawn"),)

    def _status(self, session: str) -> Shown:
        """One row saying where this conversation is: it, its workspace, its route, its model, and how full."""
        route = self._routes.get(session, "")
        model = self._models.get(session, "")
        fields = [session] if not self._workspace else [session, self._workspace]
        fields.append(f"route {route or '-'}")
        fields.append(f"model {model or '-'}")
        if self._mode:
            fields.append(self._mode)
        if self._context:
            fields.append(self._fullness())
        return self._bar("  ".join(fields))

    def _fullness(self) -> str:
        """How much of what the route can hold the last request used: a share when the window is known.

        Two numbers and a percentage, or the count alone — never a percentage against a window nobody
        announced, which would be a number this client made up.
        """
        if not self._window:
            return f"context {self._context} tokens"
        share = 100 * self._context // self._window
        return f"context {self._context}/{self._window} ({share}%)"

    def _tally(self, turn: int) -> Shown:
        """One row saying what the turn cost, in the three numbers a person can act on."""
        fields = [f"Turn {turn}", _counted(self._steps, "step"), _counted(self._calls, "call")]
        if self._steps:
            fields.append(f"{self._prompt}+{self._completion} tokens")
        return self._end("  ".join(fields))

    def _cost(self, elapsed_ms: int) -> str:
        """How long one call took, said the way this lane says a thing."""
        return f"{CORNER} {elapsed_ms} ms" if self._decorated else f"Took {elapsed_ms} ms"

    def _bar(self, text: str) -> Shown:
        """A row this client draws down the side of the screen, or the same row without a side."""
        return Shown(f"{BAR} {text}" if self._decorated else text, "notice")

    def _end(self, text: str) -> Shown:
        """A row that closes one — the corner a decorated lane ends a block with."""
        return Shown(f"{CORNER} {text}" if self._decorated else text, "notice")


def _counted(number: int, noun: str) -> str:
    """A number and its noun, said the way a person says one of something."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _said(event: _Said) -> tuple[_Row, ...]:
    """One turn's own words and doings, as its session and then the lines a person reads."""
    match event:
        case AssistantText(session=session, text=text):
            return tuple((session, Shown(line, "assistant")) for line in text.splitlines() or [""])
        case AssistantDelta(session=session, text=text):
            # A fragment on its own, which is what only a test asks for: the loop hands fragments to
            # :class:`Fold`, which holds them until a newline makes a line of them, because a fragment
            # has no line in it yet.
            return tuple((session, Shown(line, "assistant")) for line in (text.splitlines() or [""]))
        case AssistantThought(session=session, text=text):
            # A thought is drawn as one only where a person is reading a screen; :class:`Fold` is what
            # decides that, and this is the same line for a reader that asked for it directly.
            return tuple((session, Shown(line, "thought")) for line in (text.splitlines() or [""]))
        case ToolCalled(session=session, tool=tool, intention=intention):
            text = f"Calling {tool}" + (f": {intention}" if intention else "")
            return ((session, Shown(text, "tool")),)
        case ToolReturned(session=session, tool=tool, status=status, summary=summary):
            return ((session, Shown(f"{tool} {status}: {summary}", "tool")),)
        case _ as never:
            assert_never(never)


def _turned(event: _Turned) -> tuple[_Row, ...]:
    """How one turn went: when it began, when it ended and why, and what it left behind while running.

    A turn that failed is a refusal and a turn that ended is a notice: both are the kernel's account of
    one turn, and only one of them is something that did not happen.
    """
    match event:
        case TurnStarted(session=session, turn=turn, kind=kind):
            return ((session, Shown(f"Turn {turn} started ({kind})", "notice")),)
        case TurnFinished(session=session, turn=turn, reason=reason, failure=failure):
            said = f"Turn {turn} failed ({failure}): {reason}" if failure else _finished(turn, reason)
            return ((session, Shown(said, "refusal" if failure else "notice")),)
        case TurnRefused(session=session, reason=reason, holder=holder, entry=entry, limit=limit):
            holder_note = f" (turn {holder} is in the way)" if holder else ""
            said = _why(reason).format(entry=entry, session=session, limit=limit)
            return ((session, Shown(f"Turn refused: {said}{holder_note}", "refusal")),)
        case OfferRefused(name=name, reason=reason):
            said = f"Offer refused: {name} — {_why(reason)}" if name else f"Offer refused: {_why(reason)}"
            return (("", Shown(said, "refusal")),)
        case _ as never:
            assert_never(never)


def held(answer: AnyReply, *, brief: bool = False) -> tuple[str, ...]:  # noqa: C901, PLR0911 — one case per answer
    """What one read's answer says, as the lines this client prints for it.

    A row per path with the permission on it, because that is what a person has to be able to check
    against a question they once answered; and the word "nothing" when the table is empty,
    because an empty screen is indistinguishable from a read that never happened.

    A conversation reads as one line per entry: which row it is, what kind of row it is, and as much of
    what it says as fits on one. Nothing is drawn as a tree — a list of parents is a shape nobody can see
    in a terminal — so the rows are read in the order they were written, which is the one order that
    needs no picture.

    ``brief`` prints the first line of the answer, for the words that ask a question and
    want one sentence of it (``/model``). It is the client's decision: the
    answer is the same value either way.
    """
    match answer:
        case GrantTable(reached=reached, decisions=decisions):
            paths = tuple(f"{one.path}: {one.mode}" for one in reached)
            rows = list(paths or ("Nothing outside this workspace is allowed",))
            groups: dict[str, list[str]] = {}
            for token, verb, lifetime, does, kind, target in decisions:
                groups.setdefault(lifetime, []).append(f"{token}: {verb} {does} ({lifetime}) {kind} {target!r}")
            headings = {
                "session": "Session decisions (saved for this conversation)",
                "workspace": "Workspace decisions (shared across sessions and restarts)",
                "run": "Run decisions (until the kernel exits)",
            }
            for scope, rules in groups.items():
                rows.extend((headings.get(scope, scope), *rules))
            if groups:
                rows.append("Remove a decision with /ungrant decision <id>")
            return tuple(rows)
        case ModelTable(route=route, current=current, budget=ModelBudget() as budget):
            return _budget(route, current, budget)
        case ModelTable(route=route, current=current, models=models):
            return _model_table(route, current, models, brief=brief)
        case RouteTable(current=current, routes=routes):
            return _route_table(current, routes)
        case Listing(route=route, ids=ids, problem=problem):
            return _listing(route, ids, problem)
        case VersionPage(text=text):
            return (text,)
        case Forest(entries=entries):
            if not entries:
                return ("This conversation has nothing in it yet",)
            return tuple(
                f"{entry.id} {entry.kind}" + (f": {entry.preview}" if entry.preview else "") for entry in entries
            )
        case ServerTable(servers=servers):
            return _server_table(servers)
        case SkillTable(skills=skills, shadowed=shadowed, absent=absent):
            return _skill_table(skills, shadowed, absent)
        case LiveTurns(turns=turns):
            return _live(turns)
        case PluginTable(plugins=plugins):
            return _plugin_table(plugins)
        case _ as never:
            assert_never(never)


def _server_table(servers: tuple[ServerRow, ...]) -> tuple[str, ...]:
    """One line per group: what it is doing, how much it gives, and the names it was handed.

    The names and never the values, because this line is read on a screen beside other people. What the
    server itself said goes after the state it explains, since a failure with no reason is a puzzle.
    """
    if not servers:
        return ("This program was started with no server to ask",)
    lines: list[str] = []
    for one in servers:
        counted_tools = "" if not one.tools else f", {one.tools} tool" if one.tools == 1 else f", {one.tools} tools"
        given = f" — given {', '.join(one.given)}" if one.given else " — given nothing"
        said = f": {one.said}" if one.said else ""
        lines.append(f"{one.name}: {one.state}{counted_tools}{said}{given}")
    return tuple(lines)


def _budget(route: str, current: str, budget: ModelBudget) -> tuple[str, ...]:
    key = f"{budget.provider}/{budget.model}" if budget.provider else "no provider"
    ordinary = "unknown" if budget.conversation is None else f"{budget.conversation:,}"
    summary = "unknown" if budget.summary is None else f"{budget.summary:,}"
    return (
        f"Model: {current} on {route} ({budget.dialect})",
        f"Catalog: {key} ({budget.status})",
        *(f"{name}: {value:,} ({source})" for name, value, source in budget.limits),
        f"Reserved output: {budget.output:,}",
        f"Conversation input: {ordinary}",
        f"Summary input: {summary}",
    )


def _model_table(route: str, current: str, models: tuple[ModelRow, ...], *, brief: bool) -> tuple[str, ...]:
    """Which model answers a conversation, and — when the whole table is asked for — the ones it may.

    The first line is the same in both shapes, because that is the one sentence ``/model`` is: which
    route, and which of its ids this conversation asks for. An empty ``current`` is a conversation that
    has chosen nothing, which is a state a person can be in — the kernel never fills it in.
    """
    if not route:
        return ("No route answers this conversation",)
    said = f"{route}: {current or 'no model chosen'}"
    if brief:
        return (said,)
    if not models:
        return (said, "And it describes none: any id its endpoint knows may be named")
    return (said, *(f"  {one.name}{_room(one)}{_mine(one.name, current)}" for one in models))


def _route_table(current: str, routes: tuple[RouteRow, ...]) -> tuple[str, ...]:
    """Which endpoints this program has, and which one the conversation is asking.

    The first line is the conversation's own answer, because that is the question ``/route`` asks; the
    rows are the table that answer was chosen from. ``dialect`` is shown because two names pointing at the
    same gateway are told apart by nothing else, and ``provider`` only when the file named one.
    """
    said = f"This conversation asks {current}" if current else "This conversation asks no route"
    if not routes:
        return (said, "And this program has none: nothing can be asked")
    return (said, *(f"  {one.name}  {one.dialect}{_provider(one)}{_mine(one.name, current)}" for one in routes))


def _provider(one: RouteRow) -> str:
    """Who an endpoint says it is, when the file named it: a compatible gateway names nobody."""
    return f", {one.provider}" if one.provider else ""


def _listing(route: str, ids: tuple[str, ...], problem: PersistProblem | None) -> tuple[str, ...]:
    """Which ids an endpoint said it has, or the reason it did not say.

    The reason is printed as the closed set's own word: ``problem`` is a value a program switches on, and
    the sentences for a write-back describe a file — the same word here would be a claim about something
    that never existed.
    """
    if not route:
        return ("No route answers this conversation",)
    if problem is not None:
        return (f"{route} did not say which ids it has ({problem})",)
    if not ids:
        return (f"{route} answered no ids",)
    return (f"{route} says:", *(f"  {one}" for one in ids))


def _room(one: ModelRow) -> str:
    """How much room one model's answers get, and how much it holds when that was stated.

    Zero is a route that asked for none: the field leaves the request, so what an answer may spend is the
    endpoint's own room and not a number this program knows.
    """
    hold = f", holds {one.context_window}" if one.context_window else ""
    room = f"up to {one.max_output}" if one.max_output else "as much as the endpoint gives"
    return f"  answers {room}{hold}"


def _mine(name: str, current: str) -> str:
    """Whether this row is the one the conversation asks."""
    return "  (this conversation)" if name == current and current else ""


def unfinished(forest: Forest, live: tuple[LiveTurn, ...]) -> tuple[str, ...]:
    """The turns a journal has no end for, except the ones this kernel is still running.

    A journal says a turn ended by carrying a row that says so, so a turn with rows and no such row is one
    nothing finished — still working, or half-written by a process that died. Which of the two is a fact
    the kernel has and a log does not (:class:`~plyngent.wire.query.LiveTurns`), so the running ones are
    left out here and what remains is what somebody else's death left behind.

    One line per turn, and no count, because the number is only useful with the turn it names: what a
    person does with this line is go and look at that stretch of their log.
    """
    running = {turn.turn for turn in live}
    return tuple(
        f"Turn {number} has rows and no end: nothing settled it"
        for number in forest.unfinished
        if number not in running
    )


def _live(turns: tuple[LiveTurn, ...]) -> tuple[str, ...]:
    """Which turns of one conversation are still working, one line each — or the line that says none is.

    A row per turn, and no count, because more than one can be live only when one of them is a
    compaction somebody asked for beside a chat, and "two" would leave a person guessing which. The entry
    a turn continues is said only when the turn has one: a root has nothing to be after.
    """
    if not turns:
        return ("Nothing is running in this conversation",)
    return tuple(
        f"Turn {one.turn} {one.kind} is running"
        + (f" for {_elapsed(one.elapsed_ms)}" if one.elapsed_ms is not None else "")
        + (f", continuing {one.begin_after}" if one.begin_after else "")
        for one in turns
    )


def _elapsed(ms: int) -> str:
    """How long a running turn has been going, in the largest useful unit: ms, seconds, minutes or hours."""
    if ms < MS_PER_SECOND:
        return f"{ms} ms"
    seconds = ms / MS_PER_SECOND
    if seconds < SECONDS_PER_MINUTE:
        return f"{seconds:.1f}s"
    total = round(seconds)
    minutes, rest = divmod(total, SECONDS_PER_MINUTE)
    if minutes < MINUTES_PER_HOUR:
        return f"{minutes}m{rest:02d}s"
    hours, rest = divmod(minutes, MINUTES_PER_HOUR)
    return f"{hours}h{rest:02d}m"


def _skill_table(
    skills: tuple[SkillRow, ...], shadowed: tuple[ShadowedSkill, ...], absent: tuple[MissingRoot, ...]
) -> tuple[str, ...]:
    """The skills this program can see, as one row each, then what is here twice and where nothing was.

    The name column is padded to the widest name so the three columns after it line up: a person reading
    a table of paths is comparing them, and a ragged column is the one thing that makes that harder.
    """
    width = max((len(row.name) for row in skills), default=0)
    rows = [
        f"{row.name.ljust(width)}  [{row.root}]  {row.path} — {row.description or '(no description)'}" for row in skills
    ]
    if not skills:
        rows = ["No skills were found"]
    rows.extend(f"Shadowed: {one.name} — {one.winner} wins (also {', '.join(one.copied)})" for one in shadowed)
    rows.extend(f"{row.name}: {issue}" for row in skills for issue in row.issues)
    if absent:
        rows.append("Roots without a directory: " + ", ".join(f"{root.path} ({root.label})" for root in absent))
    return tuple(rows)


def _plugin_table(plugins: tuple[PluginRow, ...]) -> tuple[str, ...]:
    """The plugins this program was started with: what each is, where it came from, and whether it is up.

    One line per plugin, because that is the whole question a person asks of it — is the thing I installed
    running — and the groups after it, because "up" about a plugin whose second group is still missing is
    a sentence that needs the rest to be true.

    "The state word is the wire's": a plugin that has not been asked for says so, which is the ordinary
    state of one whose tools are only made when a conversation wants them.
    """
    if not plugins:
        return ("No plugins: this program was started with none",)
    return tuple(
        f"{row.name} [{row.state}] {row.origin or 'declared here'} — groups: "
        + (", ".join(row.groups) if row.groups else "none")
        for row in plugins
    )


def _reported(event: _Reported, focus: str) -> tuple[_Row, ...]:
    """What the kernel says about itself and the session it is serving, with no turn in the subject.

    Three subjects, read apart because they are three different claims: what the *connection* is doing
    (the kernel leaving, the sessions there are), what the session *is now* (its summary, its route, what
    it stopped showing, what it kept), and what it would not do and why. A claim with no session of its
    own answers the empty session, which :func:`_named` reads as "nothing to name".
    """
    match event:
        case KernelLeaving() | SessionsListed() | WorkspaceClosed() | SpaceSet():
            return _connection(event, focus)
        case (
            Compacted()
            | Pruned()
            | DocumentStored()
            | Routed()
            | ModelSet()
            | Persisted()
            | PersistRefused()
            | RolledBack()
            | GrantRevoked()
            | Seeded()
            | Noticed()
            | Steered()
            | GoalSet()
            | PlanSet()
            | Renamed()
            | Deleted()
        ):
            return _setting(event)
        case (
            CompactRefused()
            | ExportRefused()
            | ResumeRefused()
            | RouteRefused()
            | RollbackRefused()
            | SeedRefused()
            | GoalRefused()
            | SessionRefused()
            | WorkspaceRefused()
        ):
            return _declined(event)
        case _ as never:
            assert_never(never)


def _connection(event: KernelLeaving | SessionsListed | WorkspaceClosed | SpaceSet, focus: str) -> tuple[_Row, ...]:
    """The connection itself: the kernel going away, which conversations it serves, and a tree it closed.

    A space belongs here: what it says is what this whole tree reaches,
    which is a fact about the connection's tree and true of every conversation in it.
    """
    match event:
        case KernelLeaving(reason=reason):
            return (("", Shown(f"The kernel is leaving{': ' + reason if reason else ''}", "notice")),)
        case SessionsListed(sessions=sessions):
            said = f"Sessions: {', '.join(_listed(item, focus) for item in sessions) if sessions else 'none'}"
            return (("", Shown(said, "notice")),)
        case WorkspaceClosed(workspace=workspace, sessions=sessions):
            held = f"; it held {', '.join(sessions)}" if sessions else ""
            return (("", Shown(f"Closed {workspace}{held}", "notice")),)
        case SpaceSet(verb=verb, changed=changed, members=members):
            return (("", Shown(_space(verb, changed, members), "notice")),)
        case _ as never:
            assert_never(never)


def _space(verb: SpaceVerb, changed: str, members: tuple[TreeRow, ...]) -> str:
    """What a space reaches now, and which act made the table say so — one line either way.

    The table is printed whatever the verb was, because the answer to a read and the answer to an act are
    the same answer: a client that asked to gather a tree learns both that it happened and what the space
    holds now, and one that asked for the table gets it.
    """
    listed = ", ".join(f"{one.label} ({one.path})" for one in members) if members else "no other tree"
    if verb is SpaceVerb.LIST:
        return f"This space reaches: {listed}"
    act = "Gathered" if verb is SpaceVerb.ADD else "Let go"
    return f"{act} {changed}; this space reaches: {listed}"


def _setting(event: _Settled) -> tuple[_Row, ...]:  # noqa: PLR0911, C901 — one line per kind of news, on purpose
    """What one of this session's settings is now: what it was compressed into, what it hides, what it
    kept, which route answers it, what was copied into it, and what the harness told the model.

    A notice's line is the row's own summary, and no sentence is built here: what a reminder was about
    was decided where it was written, and this lane is not the place to work it out again.
    """
    match event:
        case Seeded(session=session, source=source, count=count):
            return ((session, Shown(f"Seeded {count} messages from {source}", "notice")),)
        case Compacted(session=session, entry=entry, chars=chars):
            return ((session, Shown(f"Summary {entry} written ({chars} chars)", "notice")),)
        case Pruned(session=session, entry=entry, targets=targets):
            return ((session, Shown(f"Window {entry} condensed ({_counted(len(targets), 'result')})", "notice")),)
        case DocumentStored(session=session, document=document, chars=chars):
            return ((session, Shown(f"Document {document} kept ({chars} chars)", "notice")),)
        case Routed(session=session, route=route, epoch=epoch):
            return ((session, Shown(f"Route: {route or 'none'} (epoch {epoch})", "notice")),)
        case ModelSet(session=session, model=model, epoch=epoch):
            return ((session, Shown(f"Model: {model or 'none'} (epoch {epoch})", "notice")),)
        case Persisted(session=session, route=route, path=path):
            return ((session, Shown(f"{route} written back to {path}", "notice")),)
        case PersistRefused(session=session, problem=problem):
            return ((session, Shown(f"Nothing was written: {_PERSIST_SENTENCES[problem]}", "refusal")),)
        case GoalSet(session=session, mode=mode, depth=depth, top=top):
            said = "an unfinished plan keeps this conversation going" if mode is GoalMode.ON else "the plan waits"
            here = "the plan is empty" if top < 0 else f"the top group is {top}"
            return ((session, Shown(f"Goal {mode}: {said} (from group {depth} up; {here})", "notice")),)
        case PlanSet(session=session, mode=mode):
            said = "a write waits for a person's yes" if mode is PlanMode.ON else "a write runs as it did"
            return ((session, Shown(f"Plan {mode}: {said}", "notice")),)
        case RolledBack(session=session, revision=revision, target=target, restored=restored):
            counted = "1 path" if len(restored) == 1 else f"{len(restored)} paths"
            said = f"Rolled back to {target[:8]}: {counted} put back ({revision[:8]})"
            return ((session, Shown(said, "notice")),)
        case GrantRevoked(session=session, decision=token, revoked=revoked) if token:
            said = f"Removed decision {token}" if revoked else "No matching decision"
            return ((session, Shown(said, "notice")),)
        case GrantRevoked(session=session, path=path, revoked=revoked):
            said = f"{path} is no longer allowed" if revoked else f"{path} was not allowed"
            return ((session, Shown(said, "notice")),)
        case Noticed(session=session, entry=entry, summary=summary):
            return ((session, Shown(f"Notice {entry} written: {summary}", "notice")),)
        case Steered(session=session, entry=entry):
            return ((session, Shown(f"Written into the turn at entry {entry}", "notice")),)
        case Renamed(session=session, name=name):
            said = f"Named {name}" if name else "Name cleared"
            return ((session, Shown(said, "notice")),)
        case Deleted(session=session):
            return ((session, Shown("Removed from the list, and its rows kept", "notice")),)
        case _ as never:
            assert_never(never)


def _diffed(event: _Diffed, *, diff: bool = True) -> tuple[_Row, ...]:
    """What one call left different, as the difference itself.

    One line saying which call and how many paths, then git's own unified diff under it — ``---``,
    ``+++`` and ``@@`` already say what a person needs, so nothing is rewritten here. Each row is read
    for what it *is*: an added line and a removed one are two different things to look at, and the
    frontend turns that into two colors. Nothing is added for the model either: this is the one place a
    change is read, and it is read by the person watching.
    """
    match event:
        case Changed(session=session, tool=tool, revision=revision, paths=paths, patch=patch, truncated=truncated):
            counted = "1 path" if len(paths) == 1 else f"{len(paths)} paths"
            rows = [(session, Shown(f"{tool} changed {counted} ({revision[:8]})", "tool"))]
            if diff:
                shown = patch.splitlines()
                rows.extend((session, Shown(line, _difference(line))) for line in shown[:DIFF_ROWS])
                if len(shown) > DIFF_ROWS:
                    # One screen is what a person reads at once: past it the difference stops being
                    # something to look at, and the version it is kept under is what asks for the rest.
                    rows.append(
                        (session, Shown(f"… {len(shown) - DIFF_ROWS} more rows in {revision[:8]}", "notice")),
                    )
            if truncated:
                rows.append((session, Shown(f"The rest is kept under {revision}", "notice")))
            return tuple(rows)
        case _ as never:
            assert_never(never)


def _difference(line: str) -> Role:
    """What one row of a patch is: a line added, a line taken away, or neither.

    ``+++`` and ``---`` are the patch's own headers, so they are read before the first
    character is: a header colored as an addition would say a file was written twice.
    """
    if line.startswith(("+++", "---")):
        return "assistant"
    if line.startswith("+"):
        return "added"
    if line.startswith("-"):
        return "removed"
    return "assistant"


def _declined(event: _Declined) -> tuple[_Row, ...]:  # noqa: PLR0911 — one word per refusal, on purpose
    """What the kernel would not do, and why: the same sentence with a different word at the front.

    The kernel sent a value :class:`~plyngent.wire.event.Refusal`), so the words are
    written here — ``_REFUSALS`` for the ones that need nothing but the kind, and the event's own fields
    where the refusal is *about* something: which entry, which route, how many characters.
    """
    match event:
        case CompactRefused(session=session, reason=reason, entry=entry):
            said = _why(reason).format(entry=entry, session=session)
            return ((session, Shown(f"Compact refused: {said}", "refusal")),)
        case ExportRefused(session=session, reason=reason, entry=entry, chars=chars, limit=limit):
            said = _why(reason).format(entry=entry, session=session, chars=chars, limit=limit)
            return ((session, Shown(f"Export refused: {said}", "refusal")),)
        case ResumeRefused(session=session, reason=reason, store=store):
            said = _why(reason).format(store=store, session=session)
            return ((session, Shown(f"Resume refused: {said}", "refusal")),)
        case SeedRefused(session=session, reason=reason, source=source, entry=entry):
            said = _why(reason).format(entry=entry, source=source, session=session)
            return ((session, Shown(f"Seed refused: {said}", "refusal")),)
        case RouteRefused(session=session, reason=reason, route=route):
            said = _why(reason).format(route=route, session=session)
            return ((session, Shown(f"Route refused: {said}", "refusal")),)
        case GoalRefused(session=session, reason=reason):
            said = _why(reason).format(session=session)
            return ((session, Shown(f"Goal refused: {said}", "refusal")),)
        case SessionRefused(session=session, reason=reason):
            said = _why(reason).format(session=session)
            return ((session, Shown(f"Session refused: {said}", "refusal")),)
        case RollbackRefused(session=session, reason=reason, path=path, version=version, detail=detail):
            said = _why(reason).format(
                path=path, version=version[:8], detail=f": {detail}" if detail else "", session=session
            )
            return ((session, Shown(f"Rollback refused: {said}", "refusal")),)
        case WorkspaceRefused(session=session, workspace=workspace, reason=reason):
            said = _why(reason).format(workspace=workspace, session=session)
            return ((session, Shown(f"Workspace refused: {said}", "refusal")),)
        case _ as never:
            assert_never(never)


_PERSIST_SENTENCES: Mapping[PersistProblem, str] = {
    PersistProblem.NO_FILE: "this program was started without a file, so there is nothing to write back",
    PersistProblem.STALE: "the file changed since this program read it",
    PersistProblem.NOT_IN_FILE: "the file declares no route of that name",
    PersistProblem.INVALID: "what was written would not read back as a configuration, so it was not written",
    PersistProblem.REFUSED: "the file could not be written",
}
"""What each reason a write-back did nothing says, in the words a person reads. One entry per member of
:class:`~plyngent.wire.event.PersistProblem` — a test holds the two sets equal — because a reason with
no sentence is a write-back that failed in silence, and a sentence with no reason is one nobody sends.
"""


_REFUSALS: Mapping[Refusal, str] = {
    Refusal.SESSION_EXISTS: "That session already exists. Use /switch to continue it",
    Refusal.NO_SESSION: "no such session here: open one first",
    Refusal.NO_MODEL: "this conversation has no model to ask: none is installed, or none was chosen",
    Refusal.BUSY: "a turn is already running in this session",
    Refusal.NO_HOST: "this kernel's host is not up, so there is nowhere to write a conversation",
    Refusal.NO_SUCH_ENTRY: "no entry {entry!r} in session {session}: an entry can only continue one that exists",
    Refusal.NOT_A_SPAN: "no entry {entry!r} in session {session}",
    Refusal.NO_SUCH_SOURCE: "no entry {entry!r} in session {source}: only a row that exists can be copied from",
    Refusal.CHAIN_BROKEN: "no entry {entry!r} in session {session}: the chain from that entry is broken",
    Refusal.NO_ROUTE: "no route named {route!r} here",
    Refusal.NO_SECOND_STORE: (
        "a conversation here is resumed by opening it: this workspace keeps one journal, and no second one"
    ),
    Refusal.UNKNOWN_STORE: "no store named {store!r}: this workspace keeps one journal, and nothing else to point at",
    Refusal.ALREADY_OPEN: "{session} is already open here, so nothing was copied into it",
    Refusal.NOTHING_TO_KEEP: "a summary with no text compresses nothing",
    Refusal.NOTHING_TO_EXPORT: "there is nothing to export: this conversation has no messages yet",
    Refusal.NOTHING_TO_CARRY: "there is nothing to copy: that conversation has no messages to carry",
    Refusal.TOO_BIG: "{chars} characters is more than this build will keep ({limit}): ask for a window of it instead",
    Refusal.NO_VERSIONS: "this kernel keeps no versions of this workspace",
    Refusal.NOTHING_KEPT: "this workspace has no versions to go back to",
    Refusal.NOTHING_MOVED: "nothing in that version changed a path, so there is nothing to put back",
    Refusal.DISK_MOVED: "{path} is not what version {version} left, so it was not put back",
    Refusal.OUTSIDE: "{path!r} is not a path a version of this workspace could hold",
    Refusal.STORE: "the store could not do that{detail}",
    Refusal.TURN_RUNNING: "a turn is running here, so the workspace is still being written",
    Refusal.NO_CAPABILITY: "this connection does not take offers from its client",
    Refusal.DUPLICATE: "a tool of this name already exists, and a name is how the model asks for one",
    Refusal.NAMELESS: "a tool without a name is one nothing could call",
    Refusal.NOT_YOURS: "the kernel has a shape for this name, and a client may not say what it is",
    Refusal.NO_SHAPE: "this kernel has no shape for that name yet, so there is nothing to offer",
    Refusal.NOT_AN_OBJECT: "the arguments of a client's tool are a JSON object, and this schema is not one",
    Refusal.NO_GOAL: "a turn is started by a person or by an unfinished plan, and not by a client asking for one",
    Refusal.TOO_MANY_TURNS: "this kernel is already running {limit} turns, which is as many as it runs at once",
    Refusal.NO_RETRY: "a retry is asked for by its own command, and not by naming the kind of turn",
    Refusal.NOTHING_TO_RETRY: "there is nothing to ask again: this conversation has no messages yet",
    Refusal.NOTHING_TO_STEER: (
        "no turn is running here to say that to: a line said between turns is a message of its own"
    ),
    Refusal.NO_WORKSPACE: "no tree is open here by that name: open one with /open",
    Refusal.NOT_A_WORKSPACE: "{workspace} is not a directory, so there is nothing there to work in",
    Refusal.NESTED_WORKSPACE: (
        "{workspace} overlaps a tree that is already open: two trees over one set of files would change "
        "each other's work"
    ),
    Refusal.TOO_MANY_WORKSPACES: "this kernel already has as many trees open as it opens at once",
    Refusal.OVERLAPS_SPACE: (
        "{workspace} overlaps a tree this space already reaches: two trees over one set of files would "
        "change each other's work"
    ),
    Refusal.IN_ANOTHER_SPACE: "{workspace} is already a member of another space, and a tree belongs to one",
    Refusal.NOT_A_MEMBER: "{workspace} is not a tree this space reaches, so there is nothing to let go of",
}
"""What each refusal says, in the words a person reads.
One entry per member of :class:`~plyngent.wire.event.Refusal` — a test holds the two sets equal — and
the braces are the event's own fields, formatted by the case above. Sentences that need nothing named
carry no braces at all, so a formatting call leaves them alone.
"""


def _why(reason: Refusal) -> str:
    """The words one refusal is written in, before anything is put in them."""
    return _REFUSALS[reason]


_STOPPED_BY: dict[str, str] = {
    CancelReason.USER: "you stopped it",
    CancelReason.TIMEOUT: "a deadline ran out",
    CancelReason.POLICY: "a rule stopped it",
    CancelReason.CLIENT_GONE: "the client went away",
    CancelReason.LEAVING: "the session was going down",
}
"""What each way of a turn being stopped reads as, in the words a person reads.

One entry per member of :class:`~plyngent.wire.scope.CancelReason`, and the enum is what the field
carries; the words are the rendering half. The record keeps the enum word, which is what a program
switches on, and three of these five are not things a person did — a screen that wrote ``client-gone``
would be telling somebody they stopped something they did not.
"""


_CUT_SHORT: dict[str, str] = {
    "length": "was cut short (length)",
    "refused": "was cut short (refused)",
    "paused": "was paused by the server (paused)",
    "failed": "stopped early (failed)",
    "unknown": "stopped early, and this build does not know why",
}
"""How each ending reads on the screen, in the words a person reads.

Two of them are a cut — the answer had more to say and no room or no permission to say it — and the
other three are the answer arriving wrong: it stopped early, and saying it "was cut short" would
claim a limit nobody hit. A word an older client sends and this build has no phrase for is still
shown, because a row a person cannot read is worse than one with a bracket in it.
"""


def _asking(event: _Asked) -> tuple[_Row, ...]:
    """What one request to a model cost, whether its answer stopped short, and whether it is asked again.

    Three facts with nothing in common but their subject: none belongs to the history, and all are
    about the asking.
    """
    match event:
        case Usage(session=session, turn=turn, prompt=prompt, completion=completion, cached=cached):
            return ((session, Shown(f"Turn {turn} tokens {prompt}+{completion}{_cache(cached)}", "usage")),)
        case AnswerCut(session=session, turn=turn, reason=reason):
            said = _CUT_SHORT.get(reason, f"stopped early ({reason})")
            return ((session, Shown(f"Turn {turn} answer {said}", "usage")),)
        case Retrying(session=session, turn=turn, attempt=attempt, delay=seconds, depth=depth, says=says):
            why = f" ({says})" if says else ""
            return (
                (session, Shown(f"Turn {turn} auto-retry {_retries(attempt, depth)} in {seconds:g}s{why}", "usage")),
            )
        case _ as never:
            assert_never(never)


def _retries(attempt: int, depth: int) -> str:
    """Which retry this is, out of how many — or just which, when there is no last one.

    A negative depth is "as many as it takes", and a client that wrote ``1/-1`` would be telling a
    person the opposite of what the kernel is doing.
    """
    return f"{attempt}/{depth}" if depth >= 0 else f"{attempt}"


def _finished(turn: int, reason: str) -> str:
    """A turn that ran, with the reason it stopped when it was stopped, and nothing when it ended by itself.

    Most reasons are already a sentence the kernel wrote — a wall, a budget that ran out, a model that
    could not be asked — and those are said as they are. The five words of :class:`~plyngent.wire.scope.CancelReason`
    are not: they are what a program switches on and they are kept that way in the record, so a person's
    screen reads the sentence instead (:func:`_stopped_by`).
    """
    return f"Turn {turn} finished" + (f": {_stopped_by(reason)}" if reason else "")


def _stopped_by(reason: str) -> str:
    """What one stopping reason reads as, and a sentence the kernel wrote passed through unchanged."""
    said = _STOPPED_BY.get(reason)
    return reason if said is None else said


def _cache(cached: int | None) -> str:
    """The cached share of a request, and nothing at all when the endpoint did not say.

    ``None`` and ``0`` are different answers: a provider that reported nothing must not read as
    one that reported a cache miss.
    """
    return "" if cached is None else f" ({cached} cached)"


def question(ask: AnyAsk, *, focus: str = DEFAULT_FOCUS) -> str:
    """The one line that asks the human something, with whatever default is on offer.

    The default is shown: confirming it is a keystroke, and a question with no default
    says so by offering a blank line, with no answer prefilled.

    A question that is about code carries the code underneath its sentence, indented as one block, and
    whole: a person agreeing to a program is agreeing to the text they read, so nothing here shortens it.
    """
    line = question_line(ask, focus=focus)
    code = code_block(ask)
    return line if not code else f"{line}\n{code}"


def question_line(
    ask: AnyAsk, *, focus: str = DEFAULT_FOCUS, width: int = DEFAULT_WIDTH, height: int = LONG_BLOCK
) -> str:
    """The sentence a question asks, and none of the code it is about.

    For a frontend that has somewhere else to put the code: a prompt that draws only the sentence and
    prints the block above itself before it reads.
    """
    match ask:
        case Confirmation(prompt=prompt, default=default):
            counted = _how_long(ask, width, height)
            return _joined(ask.session, focus, f"{prompt}{counted} [{_offered(default=default)}]{_weighed(ask)}")
        case Selection(prompt=prompt, options=options, default=default):
            choices = "/".join(options)
            return _joined(ask.session, focus, f"{prompt} ({choices}){_many(ask)}{_suggested(default)}")
        case FreeText(prompt=prompt, default=default):
            return _joined(ask.session, focus, prompt + _suggested(default))
        case Secret(prompt=prompt):
            return _joined(ask.session, focus, prompt)
        case _ as never:
            assert_never(never)


def code_spans(text: str, language: str) -> tuple[tuple[tuple[str, str], ...], ...]:
    """The text as the rows a screen shows it in, each row said as the pieces it is painted in.

    One lexer over the whole text and the split into rows afterwards: a quote, a heredoc or a bracketed
    block that runs over two lines is one token, and only the lexer knows that. The characters are the
    text's own — joining a row's pieces gives back the row it came from, and every row of the answer is a
    row here — because a picture of a program that quietly rewrote it is a picture of another program.

    A language nobody named, or one `pygments` has no lexer for, comes back as one plain piece a row. That
    is the honest answer to "we were not told": a guess from the words would paint a `sed -e` as prose.
    """
    rows = text.split("\n")
    if not language:
        return tuple((("", row),) for row in rows)
    try:
        lexer = get_lexer_by_name(language)
    except ClassNotFound:
        return tuple((("", row),) for row in rows)
    # The lexer's own two tidies: one strips a leading newline, the other appends one that was not there.
    # Both would move a character of what a person is being asked to agree to.
    lexer.stripnl = False
    lexer.ensurenl = False
    split: list[list[tuple[str, str]]] = [[]]
    for token, value in lexer.get_tokens(text):
        style = _token_style(token)
        for at, part in enumerate(value.split("\n")):
            if at:
                split.append([])
            if part:
                split[-1].append((style, part))
    return tuple(tuple(row) or (("", ""),) for row in split)


def _token_style(token: TokenKind) -> str:
    """One lexer token as the attributes a terminal writes it with, read off the style `pygments` ships.

    Read off, not written down: a palette of this program's own would be a second opinion about
    what a shell comment looks like, and the two would drift. Cached per token type because a token is
    asked about once a line and the table answers the same way every time.
    """
    found = _TOKEN_STYLES.get(token)
    if found is not None:
        return found
    style = _CODE_STYLE.style_for_token(token)
    parts = [f"fg:#{style['color']}"] if style["color"] else []
    if style["bgcolor"]:
        parts.append(f"bg:#{style['bgcolor']}")
    parts.extend(word for word in ("bold", "italic", "underline") if style[word])
    found = " ".join(parts)
    _TOKEN_STYLES[token] = found
    return found


_CODE_STYLE = get_style_by_name("default")
"""The palette a token is read off: the one `pygments` ships as its default, and not one of ours."""

_TOKEN_STYLES: dict[TokenKind, str] = {}
"""What each token type was found to look like, so a row of forty words is not forty lookups."""


def code_block(ask: AnyAsk) -> str:
    """The code this question is about, indented to read as one block under its sentence — or nothing.

    Two spaces added: enough to read as one block, and no room taken from a line a
    narrow terminal would have to wrap anyway.
    """
    return "\n".join(f"{CODE_INDENT}{one}" for one in code_lines(ask))


def code_lines(ask: AnyAsk) -> tuple[str, ...]:
    """The code this question is about, as the lines it is — the text a screen of its own would show.

    Kept whole and unwrapped: a person agrees to the text the kernel sends, so nothing here reflows it.
    """
    code = ask.executable_code if isinstance(ask, (Confirmation, Selection)) else ""
    return tuple(code.splitlines())


def read_on_its_own(ask: AnyAsk, *, width: int = DEFAULT_WIDTH, height: int = LONG_BLOCK) -> bool:
    """Whether this question's code is too long to stand under its sentence.

    A block longer than the screen cannot be read where the question stands: it pushes the sentence off the
    top and leaves the terminal's scrollback holding what nobody asked for. Past the threshold the sentence
    goes up alone, with the block's length in it and a way to read the whole of it.
    """
    return screen_rows(ask, width=width) > height


def screen_rows(ask: AnyAsk, *, width: int = DEFAULT_WIDTH) -> int:
    """How many rows the block takes on a screen this wide, which is what a person scrolls past.

    A single line longer than the screen is a screenful of rows however few lines it is, so counting lines
    would let one long command push the sentence off the top.
    """
    width = max(1, width)
    rows = 0
    for line in code_lines(ask):
        rows += 1
        column = 0
        for char in CODE_INDENT + line:
            cells = 8 - column % 8 if char == "\t" else get_cwidth(char)
            if column and cells and column + cells > width:
                rows += 1
                column = 0
            column += cells
    return rows


def _how_long(ask: Confirmation, width: int, height: int) -> str:
    """How long the block is, when the block is being read somewhere other than under this sentence.

    The number is what tells a person whether opening the whole text is worth a keystroke. A block that
    fits under the sentence says nothing here: its rows are the count.
    """
    rows = screen_rows(ask, width=width)
    if rows <= height:
        return ""
    return f" it is {rows} lines" if rows == len(code_lines(ask)) else f" it takes {rows} rows"


def _many(ask: Selection) -> str:
    """How a person says they want several: the one syntax a line has for a list.

    Nothing is added when one answer is what the question wants — a line that says "pick one" where one
    was the only thing it could mean is noise, and the person would read it as a question about several.
    """
    return "" if not ask.multiple else " [one or more, comma-separated]"


def _weighed(ask: Confirmation) -> str:
    """How heavy this yes-or-no question is, and what its own silence means.

    Both are things the person deciding needs in front of them and neither can be read off the sentence:
    a ``danger`` question is the one nothing here can undo, and a ``routine`` one with a clock is the
    only question whose silence is a yes — which is exactly the fact somebody must not discover
    afterwards. A question with no clock says nothing about silence, because no silence will arrive.
    The ordinary level says nothing, because putting a word on every write teaches the person to stop
    reading the line.
    """
    match ask.severity:
        case Severity.DANGER:
            return " [danger]"
        case Severity.ROUTINE if ask.timeout is not None and ask.timeout_default:
            return " [no answer is a yes]"
        case _:
            return ""


def notice(text: str) -> Shown:
    """One line this client says about itself, where the kernel said nothing: help, or a bad line.

    It is a notice because nothing was refused: the kernel never heard it, and a
    refusal on this screen means a thing the kernel would not do.
    """
    return Shown(text, "notice")


STYLES: dict[Role, str] = {
    "assistant": "",
    "tool": "ansicyan",
    "notice": "ansibrightblack",
    "refusal": "ansired",
    "usage": "ansibrightblack",
    "thought": "italic ansibrightblack",
    "added": "ansigreen",
    "removed": "ansired",
}
"""How each kind of line is written, as a style name a terminal understands.
A table, with no branch under it, keyed by the whole closed set: every role has an answer, so adding
one is a decision about how it looks, never a color it happens to fall through to. None of
these are honour system decoration — ``refusal`` says something did not happen, ``tool`` says who
did it, and the two grey ones are the kernel talking about itself.
The names are prompt_toolkit's ANSI palette, which is the only style grammar this frontend has; a
stream that is not a terminal never sees them, because the loop is told not to paint.
"""


def styled(row: Shown) -> tuple[tuple[str, str], ...]:
    """One row as the pieces a terminal paints, each with the style it is written in.

    The role's style is the ground and a run's style stands on it, which is why the two are written one
    after the other in the same string: of two colours named there, the one a reader sees is the last.
    """
    ground = STYLES[row.role]
    if not row.spans:
        return ((ground, row.text),)
    return tuple((f"{ground} {style}".strip(), text) for style, text in row.spans)


STYLING = Style(
    [
        # The library's own table leaves ``prompt`` with no style at all, so a prompt drawn with the
        # default looked like text the person had already sent: the one row that is this client's, and
        # the only thing saying the cursor is waiting, was the one row with nothing to say it.
        ("prompt", "ansibrightblack"),
        ("prompt-continuation", "ansibrightblack"),
        # A question is not an ordinary line: it is the row that stops until somebody answers.
        ("question", "bold"),
        # A menu's pointer and its check marks, which say what Enter would take and what is already taken.
        ("pointer", "fg:ansigreen noreverse"),
        ("checked", "fg:ansigreen noreverse"),
        ("completion-menu.completion", "ansibrightblack"),
        ("completion-menu.completion.current", "bg:ansiblue ansiwhite"),
        ("scrollbar.background", "bg:ansibrightblack"),
        ("scrollbar.button", "bg:ansiwhite"),
    ]
)
"""How the cursor's own rows are written: the prompt, a question, and the list offered while typing.

It lives here, beside :data:`STYLES`, because it is the same question asked of the other half of the
screen — a person reading a turn and a person reading their own prompt are looking at one terminal, and
the two tables sharing a palette is how that stays true. ``prompt_toolkit`` needs a ``Style``, and the
other side needs a role table, so the shape differs; the color names do not.
"""


def _listed(item: ListedSession, focus: str) -> str:
    """One session as a person reads it: what it is called, its id, and where its conversation ends.

    The name comes first because it is the part a person chose: a journal of ids alone says nothing about
    which conversation is the work. A conversation nobody named is its id, which is what it was before
    names existed.
    """
    called = f"{item.name} [{item.session}]" if item.name else item.session
    if item.session == focus:
        called = f"> {called}"
    return f"{called} ({item.head})" if item.head else called


def _suggested(default: str | None) -> str:
    """A suggested value, as the bracket a person sees — or nothing when there is none."""
    return "" if default is None else f" [{default}]"


def _offered(*, default: bool | None) -> str:
    """Which word is the suggested answer to a yes/no, and which is the other one."""
    if default is None:
        return "y/n"
    return "Y/n" if default else "y/N"


def _prefix(session: str, focus: str) -> str:
    """What stands in front of a line's own text: its session, when that is not the one in focus.

    One home for the rule, because two places need it and they need different things of it: the line
    writes it, and the layout has to know how wide it is before it wraps the text behind it.
    """
    return "" if not session or session == focus else f"[{session}] "


def _joined(session: str, focus: str, text: str) -> str:
    """One line, prefixed with its session when that session is not the one in focus."""
    return _prefix(session, focus) + text


def _ended(text: str) -> tuple[tuple[str, ...], str]:
    """The lines this text finished and the one after the last newline, which is not a line yet."""
    *whole, tail = text.split("\n")
    return tuple(whole), tail


def _named(session: str, focus: str, shown: Shown) -> Shown:
    """One line with its session named the way every line of that event is named.

    The name is a row of its own kind — the same grey the client says its own things in would do, but it is
    written in the row's own role here — so it goes in front as a run with no style of its own, which is
    what leaves it the role's colour and the answer's runs untouched.
    """
    prefix = _prefix(session, focus)
    if not prefix:
        return shown
    if not shown.spans:
        return Shown(prefix + shown.text, shown.role)
    return Shown(prefix + shown.text, shown.role, spans=(("", prefix), *shown.spans))


def _runs(items: Sequence[AnyEvent]) -> Iterator[AnyEvent]:
    """The items of a batch as the runs of one half of one turn that are in it.

    A batch is what a client that fell behind is sent, so the work of reading one must not grow with how
    many fragments it was made of: laying the block out once per fragment would make one batch cost a
    hundred layouts of the whole of it, and the client that could not afford one is then asked for a
    hundred. Consecutive pieces of one answer, of one turn, are therefore handed on as one fragment that
    carries both, which is the same text in the same order. Everything else keeps its place, because the
    order of a batch is the order it was said in.
    """
    run: list[_Fragment] = []
    for item in items:
        if isinstance(item, AssistantDelta | AssistantThought):
            if run and (type(item) is not type(run[0]) or (item.session, item.turn) != (run[0].session, run[0].turn)):
                yield _together(run)
                run = []
            run.append(item)
            continue
        if run:
            yield _together(run)
            run = []
        yield item
    if run:
        yield _together(run)


def _together(run: list[_Fragment]) -> AnyEvent:
    """One fragment carrying the words of several, numbered as the first of them was."""
    if len(run) == 1:
        return run[0]
    return replace(run[0], text="".join(piece.text for piece in run))
