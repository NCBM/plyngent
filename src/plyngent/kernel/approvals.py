"""What one conversation has already been told it may do, keyed by what a person means by "don't ask again".

A path is not a program and neither is a conversation: an approval to change one file says nothing about
another, and one to type into a live terminal cannot be scoped to a file. So every entry is a
:class:`~plyngent.kernel.toolspec.Remember` together with the subjects it covers — and nothing else: no
expiry, no inheritance from a directory to the files under it, and no widening from one call to the next.

**An entry also remembers how heavy the question was.** A yes is an answer to the question that was put,
so it covers that call and anything no heavier: agreeing to create a file in a directory does not agree to
replace one there, and the two arrive at the same path with the same posture. Without the level in the
table, "once per path" is one permission however it was asked for.

**The table belongs to the workspace, and it is kept.** It used to be the conversation's, held in memory
for as long as one process served that conversation — so every restart put the same questions again: a
`git commit` was approved once per session, and the hook behind it approved once per session with it. A
question repeated after a restart is not a second decision, and a person who answers it the same way
every time is being asked to keep a promise the program already wrote down.

Two things make that safe, and both are why this is worth doing where a conversation's memory was not.
The file is the workspace's own, outside the tree (:func:`~plyngent.kernel.journal.journal_path`), so a
repository cannot carry its own permission slip: nothing a model may write into the tree can approve
anything. And every row carries a **fingerprint** of the thing it was agreed to — the argv, and for a
command that hands off to a git hook, the content of the hook scripts — so a row stops answering the
moment what it approved changes shape. A row that no longer matches is not an approval, and the question
is put again.

What does not change: ``ALWAYS`` is never written down, because "ask me every time" is the whole of what
it means; and a row is never widened — the scopes and the levels are the same ones
:meth:`Approvals.needs` compares.

Nothing here asks anybody. This answers what is already agreed to; the executor is what puts a question
when the answer is no.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from plyngent.kernel.toolspec import Posture, Remember
from plyngent.wire.ask import SEVERITIES, Severity

if TYPE_CHECKING:
    from collections.abc import Iterable

type Scoped = tuple[Remember, tuple[str, ...]]
"""What an approval is scoped to: the kind of subject, and the subjects one call covered.
The subjects are a tuple because one call may touch several — ``copy_path`` changes a source and a
destination, and an approval covering only one of them would let the other through unasked.
"""

TEXT = "text"
"""The scope a row about a *text* is kept under: a hook script somebody read and agreed to.

It is a scope and not a second table because the question is the same one — "has this been agreed to
already" — and the answer is kept in the same place for the same reason. What differs is what the subject
means: a path or a program name for the scopes of :class:`~plyngent.kernel.toolspec.Remember`, and one
fingerprint of the exact text a person was shown for this one.
"""


@dataclass(frozen=True)
class Approved:
    """One row of the table: what was agreed to, how heavily, when, and what that was about.

    ``subject`` is the argv or the paths the question named, spelled the way the executor spelled them,
    because the row is compared against a later call and a spelling that moved would ask again.
    ``at`` is when the person said yes — read by nobody in this process, kept so the file answers "who
    allowed this, and when" without a second table. ``fingerprint`` is what the row was agreed about: an
    empty one is a row that only the subject and the level hold together, which is what a call with no
    hooks behind it needs.
    """

    scope: str
    subject: tuple[str, ...]
    severity: Severity
    at: str = ""
    fingerprint: str = ""


class Approvals:
    """The approvals one conversation remembers, each with the level it was given at."""

    _once: dict[Scoped, Severity]

    def __init__(self) -> None:
        self._once = {}

    def needs(self, posture: Posture, *, remember: Remember | None, key: tuple[str, ...], severity: Severity) -> bool:
        """Whether this call has to be put to a person.

        ``AUTO`` never asks and ``ALWAYS`` always does — by definition. ``ONCE`` asks
        exactly when this scope has not been agreed to *at least this heavily*: a yes covers the call
        that was put and anything lighter, and nothing heavier.
        """
        match posture:
            case Posture.AUTO:
                return False
            case Posture.ALWAYS:
                return True
            case _:
                if remember is None:  # `ToolSpec` refuses this combination; asking is the safe reading
                    return True
                granted = self._once.get((remember, key))
                return granted is None or _rank(granted) < _rank(severity)

    def agree(
        self, posture: Posture, *, remember: Remember | None, key: tuple[str, ...], severity: Severity
    ) -> Approved | None:
        """Record that this call was allowed, and answer the row a caller may keep.

        ``None`` is "nothing was written down": an ``ALWAYS`` approval is remembered by nothing on purpose,
        because the word means the question is asked again next time and recording it would quietly turn it
        into a ``ONCE``. A scope agreed to more heavily than this call keeps the heavier answer — what was
        allowed is not taken back by a lighter question being asked afterwards — and the row comes back
        anyway, because the table it belongs in is the same one the heavier answer is in.

        The row carries no time and no fingerprint: the store stamps one and the caller that knows what the
        call was about fills the other, which is what keeps this class free of both clocks and files.
        """
        if posture is not Posture.ONCE or remember is None:
            return None
        scoped = (remember, key)
        granted = self._once.get(scoped)
        if granted is None or _rank(severity) > _rank(granted):
            self._once[scoped] = severity
            granted = severity
        return Approved(scope=remember.value, subject=key, severity=granted)

    def load(self, rows: Iterable[Approved]) -> None:
        """Take every row the workspace's file holds, keeping the heavier of two answers for one scope.

        A row whose level this build does not know is not read: a level is compared by its rank, and a word
        that is not in the table this build has is one it cannot place.
        """
        for row in rows:
            if row.severity not in SEVERITIES:
                continue
            scope = _scope_of(row.scope)
            if scope is None:
                continue
            scoped = (scope, row.subject)
            here = self._once.get(scoped)
            if here is None or _rank(row.severity) > _rank(here):
                self._once[scoped] = row.severity

    def inherit(self, earlier: Approvals) -> None:
        """Take every row *earlier* holds, keeping the heavier of two answers for one row.

        For the one caller that may ask: a new conversation seeded from an old one, with
        :class:`~plyngent.wire.command.Inherit.APPROVALS` on the command. A row that is already here is
        never made lighter — the merge is the same rule :meth:`agree` uses, applied twice over.
        """
        for scoped, granted in earlier._once.items():
            here = self._once.get(scoped)
            if here is None or _rank(granted) > _rank(here):
                self._once[scoped] = granted


def _rank(severity: Severity) -> int:
    """Where a level sits in :data:`~plyngent.wire.ask.SEVERITIES`, so "at least this heavy" compares."""
    return SEVERITIES.index(severity)


def _scope_of(spelled: str) -> Remember | None:
    """The scope a stored word names, or ``None`` for a word this build does not have.

    A row written by a later build may name a scope this one never heard of, and a scope it cannot place is
    one it must not read as some other scope: subclasses compare equal to their value, so a guess here
    would let the wrong kind of subject through.
    """
    for candidate in Remember:
        if candidate.value == spelled:
            return candidate
    return None
