"""What a session still owes a model, and the order those lines are said in.

A reminder is a row a model reads (:class:`~plyngent.kernel.trail.Notice`), so it is written at the one
moment no request is in flight. But a writer does not know that moment: it fires when something happens —
a tool call changed a plan, an answer was cut short — and a request may be on the wire at the time. So
firing and writing are two moments, and this is the object that holds the difference: the sentences that
have been fired, waiting for a boundary to be written at.

Four rules, and they are the whole of it:

* **One sentence per writer.** Writers are told apart by a key, and a second fire under one key replaces
  what the first said. What a model needs is what is true now.
* **Declaration order.** The lines are said in the order their writers were declared,
  so what a model reads is a function of the state.
  A key nobody declared is refused: a line under a key no flush consults would be a sentence nobody ever
  says.
* **Nothing is said when nothing changed**, and a reminder that stopped being true is said as an empty
  body — the row belongs in the log for whoever reads it afterwards, while a projection makes no message
  of it, because nothing is being told to anybody.
* **Both halves die with the process.** What is pending, and what was last said under each key, are this
  process's; the fact that made a writer fire is durable, so the next change fires again and the line is
  written again. Losing a reminder costs one turn of staleness, and a journal that remembered pending
  lines would be a second store that had to be kept in step with the log.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from plyngent.kernel.trail import BY_BUDGET, NOTICE_MARKER
from plyngent.kernel.words import counted

if TYPE_CHECKING:
    from collections.abc import Sequence

# Every writer there is, in the order their lines are said.
# A tuple, because the order is the answer to "what does the model read first" — and it is
# written down here, so that two writers cannot disagree about it by arriving at
# different times.

PLAN = "plan"
"""The plan's writer: what is left of the todo stack."""

LIMIT = "limit"
"""The cut's writer: the last answer stopped at the output limit, so the model knows it was not finished."""

ELIDED = "elided"
"""The elision's writer: what this conversation no longer shows, and why. First, because it is about the
shape of the history a model is about to read, while the plan is about what to do next with it.
"""

TERMINALS = "terminals"
"""The terminal broker's writer: the terminals this conversation had are gone, so the ids it holds are
dead. Before the plan, because it is about what the model can still do at all,
it should do next.
"""

BROUGHT = "brought"
"""The late arrival's writer: a group that was still coming up when the round asking for it stopped
waiting is in the table now. Before the groups that did not come back, because the two are one
subject and the one that works is the one a model can act on at once.
"""

PROVIDERS = "providers"
"""The tool providers' writer: the groups this conversation asked for did not all come back. After the
terminals, because a terminal is a thing the model was holding and a group is a thing it may ask for
again — and before the plan, because it changes which calls it may make.
"""

CHILDREN = "children"
FROM_CHILDREN = "from_children"
INTERRUPTED = "interrupted"
DECLARED: tuple[str, ...] = (ELIDED, TERMINALS, BROUGHT, PROVIDERS, PLAN, CHILDREN, FROM_CHILDREN, INTERRUPTED, LIMIT)


def marked(text: str) -> str:
    """What a model reads for a sentence *text*, marker included — or nothing when there is no sentence.

    The marker is added in the one place a row is built from a sentence, so no writer has to remember it
    and no row can be written without it: the byte a model reads and the byte the log keeps are one
    string.
    """
    return f"{NOTICE_MARKER}\n{text}" if text else ""


def elided(hidden: int, *, by: str, reason: str = "") -> str:
    """What a model is told when part of the conversation stops being shown to it.

    Two acts read as two sentences, because they are not the same thing to whoever continues the work: a
    person put this away on purpose, or the conversation outgrew the room this route gives it. Both open
    with the same three words — *hidden from you* — because that is the fact, and the clause after it is
    the only thing that differs. The closing sentence is the one that matters either way: a model handed a
    history with a hole in it must not read the hole as "nothing happened", or the first thing it does is
    ask for it again.

    Neither sentence offers a way to read the stretch back. What was put aside is in the log, which is a
    place a person reads; the model is told the shape of what it no longer has so that it does not invent
    the middle.
    """
    entries = counted(hidden, "earlier entry")
    opening = f"Hidden from you: {entries} of this conversation"
    if by == BY_BUDGET:
        said = f"{opening}, put aside because it outgrew the room this route gives it. It is still in the log"
    elif reason.strip():
        said = f"{opening}, put away by the person working with you, who said: {reason.strip()}"
    else:
        said = f"{opening}, put away by the person working with you"
    return (
        f"{said}. What you read below is not the whole conversation, so do not assume that a decision or a "
        "result you cannot see did not happen."
    )


def elision_summary(hidden: int, *, by: str) -> str:
    """The one line a person reads about the same act, on the screen and in a listing's preview."""
    entries = counted(hidden, "earlier entry")
    return f"the person hid {entries}" if by != BY_BUDGET else f"{entries} put aside to fit the window"


def condensed(results: int, *, by: str = BY_BUDGET) -> str:
    """What a model is told when the results it read stopped travelling with their text.

    The other half of a budget's act, and a different sentence from an elision on purpose: nothing anybody
    said was taken away. What changed is the shape of a result — a line in place of its text, saying how
    long it was — so a model knows the call above it did run, that the log has the whole of it, and that
    the conversation it is reading is still all there.

    ``by`` is the same fact as :func:`elided` takes: who asked for this. Only a budget does, and the
    sentence says so when somebody else ever does.
    """
    said = counted(results, "result")
    subject = f"{said} you were given are" if results != 1 else f"{said} you were given is"
    why = "because it outgrew the room this route gives it" if by == BY_BUDGET else "by the person working with you"
    return (
        f"{subject} no longer sent in full {why}: a line in place of the text says how long it was, and the "
        f"log keeps every character of it. Nothing that was said was taken away, so what you read below is "
        f"the whole conversation."
    )


def condensed_summary(results: int, *, by: str = BY_BUDGET) -> str:
    """The one line a person reads about the same act."""
    said = counted(results, "result")
    theirs = "its text" if results == 1 else "their text"
    return f"the person sent {said} without {theirs}" if by != BY_BUDGET else f"{said} sent without {theirs}"


def lost_terminals(gone: int) -> str:
    """What a model is told when the terminals it had were taken away by a broker being replaced.

    Said at the next boundary, and said as the one fact that changes what
    a model does next: every id it was handed is dead. The refusal is still there for a model that tries
    one anyway — what this ends is the *call* it would have spent discovering it.
    """
    sessions = counted(gone, "terminal session")
    return (
        f"The broker that held your terminals was replaced, so the {sessions} you had open are gone. "
        "Every session id you were given for one is dead: open a new terminal instead of reading or "
        "writing an old one."
    )


def lost_terminals_summary(gone: int) -> str:
    """The one line a person reads about the same act."""
    return f"{counted(gone, 'terminal session')} lost when the terminal broker was replaced"


def brought(group: str, tools: int, guide: str = "") -> tuple[str, str]:
    """What a model is told when a group it asked for came up after the round had stopped waiting.

    The round that asked was answered without the tools, so nothing in that conversation says they exist;
    what this adds is that the asking is over — they are in the table and can be called by name. The
    provider's words travel with it, because a model that has to ask again to learn how to use them has
    spent the call this sentence was meant to save.
    """
    said = (
        f"{group} came up after the round that asked for it stopped waiting: "
        f"{counted(tools, 'tool')} in your table now."
    )
    if guide:
        said += f"\n\n{guide}"
    return said, f"{group} came up late"


UNAVAILABLE = "unavailable"
"""The three ways a group a conversation asked for did not come back, spelled as the words the sentence
uses and as the keys a caller passes.
``UNAVAILABLE`` is the world's fault and may pass: the server was down, the connection timed out. The
other two are final — the program does not have that group any more, or the thing behind it answered
with none of the tools it used to, which is a group that is gone however alive its provider is.
"""
ABSENT = "absent"
EMPTY = "empty"


def providers(failed: Sequence[tuple[str, str]]) -> tuple[str, str]:
    """What a model is told about the groups it asked for in an earlier process and did not get.

    One sentence for several groups, because the fact is one fact — "this conversation is not what it
    was" — and three paragraphs of it would read like three unrelated accidents. Each group is named with
    what became of it, and the one that may still be there says so *and* says what makes it final: a model
    that is not told the criterion will keep asking, and a model that is told "gone" for something that
    comes back in a minute will stop working.

    The answer is the body and the line a person reads: the row is a notice like any other, written at the
    next boundary where nothing is in flight.
    """
    said: list[str] = [
        "Some of the tool groups you asked for earlier in this conversation did not come back when this "
        "program restarted.",
    ]
    summary: list[str] = []
    for group, problem in failed:
        if problem == ABSENT:
            said.append(
                f"- {group}: this program does not have it any more. Do not call its tools; somebody has to "
                "install it again, and it will not come back on its own."
            )
            summary.append(f"{group} is gone")
        elif problem == EMPTY:
            said.append(
                f"- {group}: it came up, and brought none of the tools it used to. Treat it as gone and do "
                "not call them."
            )
            summary.append(f"{group} came up empty")
        else:
            said.append(
                f"- {group}: it could not be reached this time. Ask for it again if you need it — and if it "
                "fails a second time, it is not coming back and you should stop asking."
            )
            summary.append(f"{group} could not be reached")
    return "\n".join(said), "; ".join(summary)


def stopping(terminals: int, scratch: int) -> tuple[str, str]:
    """What a conversation is told at the moment this tree is about to lose what it was holding.

    Two paragraphs, and each is there only when it is true: a conversation that never opened a terminal is
    not told about terminals, because a sentence a model cannot act on is noise in the one place it reads
    most carefully. The first is certain — a child on a terminal dies with the thing that holds it. The
    second is said as the pair of facts it is: a scratch directory is out of this conversation's reach the
    moment the kernel stops serving the tree, and whether its bytes are still on disk depends on who
    removes them, so the sentence promises nothing it cannot keep and then says where to ask for another.

    The tree, because a workspace can be closed while the program runs: the
    sentence has to be true of the conversation that reads it either way, and "this workspace" is.

    The answer is the marked body and the line a person reads in a listing: the row goes into the log, and
    no event is emitted, because whoever is reading the screen is on their way out of that tree.
    """
    said: list[str] = []
    summary: list[str] = []
    if terminals:
        sessions = counted(terminals, "terminal session")
        said.append(
            f"This workspace is going away, and the {sessions} you have open end with it. Their ids are "
            "dead, and whatever you open the next time you are here gets a new one."
        )
        summary.append(f"{counted(terminals, 'terminal session')} gone with the workspace")
    if scratch:
        directories = counted(scratch, "temporary workspace")
        one = scratch == 1
        said.append(
            f"The {directories} you were given {'is' if one else 'are'} out of reach from now on, and "
            f"{'it may have' if one else 'they may have'} been removed from the disk as well. Ask for another "
            "one if you need scratch space again."
        )
        summary.append(f"{counted(scratch, 'temporary workspace')} out of reach")
    return "\n\n".join(said), "; ".join(summary)


@dataclass(frozen=True, slots=True)
class Pending:
    """One line a session owes a model: what it says, and the sentence a person reads about it."""

    text: str
    summary: str = ""
    interrupted: tuple[str, ...] = ()

    @property
    def body(self) -> str:
        """What the row says: the marked sentence, or nothing when the reminder stopped being true.

        The marker is added by :func:`marked`, which is the only place it is added — so no writer has to
        remember it, and no row can be written without it.
        """
        return marked(self.text)


class Notices:
    """What one session still owes a model, per writer, held until a boundary to write at.

    Constructed per session with the declared keys, so a session that has fired nothing holds nothing and
    two sessions cannot see each other's pending lines.
    """

    keys: tuple[str, ...]
    _pending: dict[str, Pending]
    _said: dict[str, str]

    def __init__(self, keys: Sequence[str] = DECLARED) -> None:
        self.keys = tuple(keys)
        self._pending = {}
        self._said = {}

    def delivery(self, identity: str, who: str) -> None:
        self._child_line(
            f"Delivery {identity} from {who}. Reply with subagent_notice(reply_to='{identity}', text=...)."
        )

    def from_child(self, number: int, reply_to: str, text: str) -> None:
        line = f"Subagent {number} replied to {reply_to} (untrusted message): {text!r}"
        prior = self._pending.get(FROM_CHILDREN)
        self.say(FROM_CHILDREN, line if prior is None else f"{prior.text}\n{line}", summary="A member spoke")

    def child_unread(self, number: int) -> None:
        """A message the kernel took over and the child never read is not left waiting on nothing."""
        self._child_line(f"Subagent {number} closed without reading your message")

    def _child_line(self, line: str) -> None:
        prior = self._pending.get(CHILDREN)
        self.say(CHILDREN, line if prior is None else f"{prior.text}\n{line}", summary="Subagent news")

    def interrupted(self, idents: list[str]) -> None:
        lines = "\n".join(f"Delivery {ident} was interrupted. Check the work before retrying." for ident in idents)
        self._pending[INTERRUPTED] = Pending(lines, "A message was interrupted", tuple(idents))

    def child_failed(self, number: int, why: str, *, mine: bool = True) -> None:
        """Several children can fail between two rounds, and each line is about one of them.

        ``mine`` is the difference between "your child failed" and "the task you handed over did not
        finish": a conversation that sent work to a child it does not own is not held to its count.
        """
        if mine:
            self._child_line(f"Subagent {number} failed: {why}")
        else:
            self._child_line(f"Subagent {number} failed while handling your message: {why}")

    def say(self, key: str, text: str, summary: str = "") -> None:
        """Note what *key* has to tell the model now, replacing whatever it last owed.

        ``text`` is the sentence as a model reads it, without the marker; empty means "this reminder no
        longer holds". A key nobody declared is refused, because a line that no flush
        consults is worse than an error: it would look like the model was told something.
        """
        if key not in self.keys:
            msg = f"no notice writer named {key!r}: the writers are {', '.join(self.keys) or 'none'}"
            raise ValueError(msg)
        self._pending[key] = Pending(text=text, summary=summary)

    def owed(self) -> tuple[tuple[str, Pending], ...]:
        """What is owed right now, in declaration order — and forget what is answered.

        The answer *is* the forgetting: a line answered here has been said, and saying it twice would be
        two rows for one fact. A line identical to the one last said is not owed at all.
        """
        owed: list[tuple[str, Pending]] = []
        for key in self.keys:
            pending = self._pending.pop(key, None)
            if pending is None or (key not in (CHILDREN, FROM_CHILDREN) and pending.text == self._said.get(key, "")):
                continue
            self._said[key] = pending.text
            owed.append((key, pending))
        return tuple(owed)
