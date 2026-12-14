"""What a command is judged to be, before anyone is asked about it.

Judging and asking are two steps, and keeping them apart is the point: a policy that called the
human would be a callback into the CLI, and the kernel does not have that seam. ``verdict`` reads an
argv, walks the wrapper chain, and answers one of three things — nothing in it needs asking (or every
denylisted program in it was already agreed to for this host), these programs need a human, or this is a
command the denylist cannot settle at all. The third is what a reason from
:func:`~plyngent.kernel.command_scan.reasons_for` makes: a program that is a guess or a shell that runs
text, where a person has to decide for this call and no yes can be kept. The tool that was refused asks,
through ``Host.human``, and reports the answer in its own result.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from plyngent.kernel.approvals import TEXT, Approved
from plyngent.kernel.command_scan import Reason, basename, reasons_for, unwrap_command

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

DEFAULT_COMMAND_DENYLIST: frozenset[str] = frozenset(
    {
        "sudo",
        "su",
        "doas",
        "pkexec",
        # Privileged systemd entry points: run0 is sudo's replacement,
        # systemd-run executes a command as a transient system unit.
        "run0",
        "systemd-run",
        "rm",
        "rmdir",
        "mkfs",
        "dd",
        # A process is not a file, and a signal is the one thing a version cannot put back.
        "kill",
        "killall",
        "pkill",
        "shutdown",
        "reboot",
        "poweroff",
        "halt",
        "useradd",
        "userdel",
        "passwd",
        "chmod",
        "chown",
        "mount",
        "umount",
        "init",
        "telinit",
        "kexec",
        "pm-suspend",
        "pm-hibernate",
        "s2disk",
        "s2ram",
        # Machine power state: only these systemctl/loginctl words are blocked,
        # so read-only calls (``systemctl status``) stay allowed.
        "systemctl reboot poweroff halt suspend hibernate hybrid-sleep "
        "suspend-then-hibernate soft-reboot kexec isolate rescue emergency default",
        "loginctl terminate-session terminate-user kill-session kill-user reboot poweroff soft-reboot",
    }
)

NEVER_REMEMBERED: frozenset[str] = frozenset(
    {
        "dd",
        "halt",
        "init",
        "kexec",
        "kill",
        "killall",
        "mkfs",
        "mount",
        "passwd",
        "pkill",
        "pm-hibernate",
        "pm-suspend",
        "poweroff",
        "reboot",
        "rm",
        "rmdir",
        "s2disk",
        "s2ram",
        "shutdown",
        "telinit",
        "umount",
        "useradd",
        "userdel",
    }
)
"""Programs whose yes is never kept, so every call naming one is asked about again.

A yes is kept by name because a name is what a person agreed to: they said yes to ``rm``, and the next
``rm`` is the same program. That holds while the program's damage can be taken back, and ``chmod`` and
``chown`` stay on the kept side for that reason — this store versions content and the bit beside it. What
is listed here ends something a version cannot bring back, or changes the machine rather than a file, so
the yes is worth this call and not the next: the argument that made it harmless an hour ago is not on this
command line. An entry that blocks a word rather than a program is never kept either, since the word is
the whole of what made it dangerous.

Privilege escalation is not here: those programs are already asked every time, because a reason travels
beside them and a reason makes a yes worth one call.
"""

# How long a human has to answer a denylist question before the answer is no.
DEFAULT_CONFIRM_TIMEOUT_SECONDS = 30.0


class Nudge(StrEnum):
    """Whether a command this program already has a tool for is worth a sentence.

    Two values and not three. Refusing the command would be a policy decision this program does not make —
    what a command may do is the denylist's answer and a person's — and a level for something that changes
    nothing would be a knob with no consequence behind it.
    """

    OFF = "off"
    REMIND = "remind"


@dataclass(frozen=True, slots=True)
class DenylistHit:
    """A denylist entry one program in the chain matches.

    ``entry`` is the configured line, ``program`` the basename to ask about, ``keyword`` the argument
    word that made a subcommand entry dangerous — ``None`` for an entry that blocks the whole program —
    and ``key`` the two together, which is what a yes is kept by.
    """

    entry: str
    program: str
    keyword: str | None = None

    @property
    def key(self) -> str:
        """What a yes to this hit is kept by: the program, and the word that made it dangerous."""
        return _key(self.program, self.keyword)

    @property
    def kept(self) -> bool:
        """Whether a yes to this hit may be kept for the rest of this host."""
        return self.keyword is None and self.program not in NEVER_REMEMBERED


@dataclass(frozen=True, slots=True)
class Allowed:
    """Nothing to ask about: the chain is clean, or every entry it matches was already agreed to."""


@dataclass(frozen=True, slots=True)
class NeedsHuman:
    """The denylisted programs a human has to allow, outermost first.

    ``reasons`` is what this build could not answer for besides them. It is carried here, because both
    are one question to one person — but it changes the answer's worth: a yes to a *named* entry is
    remembered by that name, and a yes to a command whose program is a
    guess is worth this call only, so a reason makes the whole thing asked again next time.
    """

    hits: tuple[DenylistHit, ...]
    reasons: tuple[Reason, ...] = ()

    @property
    def keys(self) -> tuple[str, ...]:
        """What a yes to each hit is kept by, in the order they were found."""
        return tuple(hit.key for hit in self.hits)


@dataclass(frozen=True, slots=True)
class NeedsReview:
    """Nothing on the denylist, and a command this build will not answer for by itself.

    Every call is asked: what is in doubt is not the program's name, so there is no name to remember a
    yes by. ``reasons`` says what it could not judge, in the order :func:`reasons_for` gives them.
    """

    reasons: tuple[Reason, ...]

    @property
    def says(self) -> str:
        """Everything that could not be judged, as one line for a person."""
        return "; ".join(reason.says() for reason in self.reasons)


type Verdict = Allowed | NeedsHuman | NeedsReview


def match(argv: Sequence[str], denylist: frozenset[str]) -> tuple[DenylistHit, ...]:
    """The denylist entries *argv* matches, outermost program first, one hit per program.

    An entry is a program basename, optionally followed by the argument words that make it
    dangerous (``systemctl reboot poweroff …``). A whole-program entry matches any program of the
    wrapper chain; a subcommand entry matches only the program that runs, whose own arguments are
    searched for one of its words — so ``systemctl reboot`` and ``systemctl start reboot.target`` are
    blocked while ``systemctl status`` is not.

    A program a command runs from inside its own arguments is matched as the same program, which is what
    makes ``find … -exec rm {} ;`` a call the denylist has an opinion about. It is judged on its own
    words, so ``find -exec systemctl status ;`` stays allowed while ``find -exec systemctl reboot ;``
    does not.
    """
    scan = unwrap_command(argv)
    words = _argument_words(scan.command)
    hits: list[DenylistHit] = []
    seen: set[str] = set()
    for name in (*scan.wrappers, scan.base):
        hit = _hit(name, base=scan.base, words=words, denylist=denylist)
        if hit is not None and hit.program not in seen:
            seen.add(hit.program)
            hits.append(hit)
    for nested in scan.nested:
        inner = unwrap_command(nested)
        own = _argument_words(inner.command)
        for name in (*inner.wrappers, inner.base):
            hit = _hit(name, base=inner.base, words=own, denylist=denylist)
            if hit is not None and hit.program not in seen:
                seen.add(hit.program)
                hits.append(hit)
    return tuple(hits)


def _hit(
    name: str,
    *,
    base: str,
    words: frozenset[str],
    denylist: frozenset[str],
) -> DenylistHit | None:
    """The first denylist entry matching program *name*, if any."""
    for entry in sorted(denylist):
        parts = entry.split()
        if not parts or basename(parts[0]) != name:
            continue
        if len(parts) == 1:
            return DenylistHit(entry=entry, program=name)
        if name != base:
            # Argument words describe the program that runs.
            continue
        keyword = next((word for word in parts[1:] if word.lower() in words), None)
        if keyword is not None:
            return DenylistHit(entry=entry, program=name, keyword=keyword.lower())
    return None


def _argument_words(command: Sequence[str]) -> frozenset[str]:
    """The lower-cased argument words of *command*, plus the stems of its ``*.target`` names."""
    words: set[str] = set()
    for part in command[1:]:
        token = part.lower()
        words.add(token)
        if token.endswith(".target"):
            words.add(token.removesuffix(".target"))
    return frozenset(words)


class CommandPolicy:
    """The denylist this host is judged by, and the entries already agreed to past it.

    An approval outlives the command that earned it — that is what a process-scoped grant is — and
    it is dropped when a new denylist stops covering it, so a stale answer can never be read as an
    approval of something the config now blocks. It is kept by *key* (:attr:`DenylistHit.key`), so a
    yes to ``systemctl reboot`` is not a yes to ``systemctl poweroff``, and it is not kept at all for an
    entry that ends something (:data:`NEVER_REMEMBERED`) or blocks a word rather than a program.
    """

    denylist: frozenset[str]
    _approved: set[str]
    _trusted: set[str]
    """The fingerprints a person has read and said yes to, one per exact text — see
    :attr:`~plyngent.kernel.hooks.Hooks.key`."""

    def __init__(
        self,
        denylist: Iterable[str] = DEFAULT_COMMAND_DENYLIST,
        *,
        approved: Iterable[str] = (),
    ) -> None:
        self.denylist = frozenset(denylist)
        self._approved = {_normalize(entry) for entry in approved} & _keys(self.denylist)
        self._trusted = set()

    def verdict(self, argv: Sequence[str]) -> Verdict:
        """Judge *argv* without asking anybody.

        ``ValueError`` is for an argv this policy cannot read at all (empty, or a shell line in place of
        an argv list): that is a bug in the caller
        allow. A model-facing complaint about the shape belongs to the tool that took the argument.

        A denylisted entry is the answer when there is one — it is a fact, and its yes is kept by key.
        Anything this build could not answer for comes beside it (and alone, when nothing is denylisted),
        and that is what makes the answer worth one call,.
        """
        if not argv:
            msg = "command argv must not be empty"
            raise ValueError(msg)
        pending = tuple(hit for hit in match(argv, self.denylist) if not self._agreed(hit))
        reasons = reasons_for(argv)
        if pending:
            return NeedsHuman(pending, reasons)
        if reasons:
            return NeedsReview(reasons)
        return Allowed()

    def _agreed(self, hit: DenylistHit) -> bool:
        """Whether this hit is one a yes has already covered, and one a yes may cover at all."""
        return hit.kept and hit.key in self._approved

    def approve(self, key: str) -> None:
        """Keep a yes to the entry *key* names, unless this policy keeps no yes for it."""
        name = _normalize(key)
        if name and name in _kept_keys(self.denylist):
            self._approved.add(name)

    def trust(self, key: str) -> None:
        """Keep a yes to the text *key* fingerprints.

        A fingerprint is a key of the same kind as an entry: it names the exact text a person read, so a
        file that changed asks again on its own, and nothing has to watch it for changes.
        """
        if key:
            self._trusted.add(key)

    def trusted(self, key: str) -> bool:
        """Whether the text *key* fingerprints has been read and agreed to already."""
        return key in self._trusted

    def trust_fingerprints(self) -> tuple[str, ...]:
        """The fingerprints this tree has read and agreed to, for a caller that keeps them somewhere."""
        return tuple(sorted(self._trusted))

    def take_fingerprints(self, rows: Iterable[Approved]) -> None:
        """Take back what an earlier process read and agreed to, so the same hook is not read twice.

        The rows are the workspace's own answers, so this asks each one what it is about: a row about a
        path is not a hook anybody read. A stored fingerprint names the exact text a person was shown, so
        one from a hook edited since never matches what the gate computes now — it is kept and never
        read, which is the honest outcome and costs one unused string.
        """
        self._trusted = {row.subject[0] for row in rows if row.scope == TEXT and row.subject and row.subject[0]}

    def approvals(self) -> tuple[str, ...]:
        """The entries allowed past the denylist, sorted, each a program or a program and its word."""
        return tuple(sorted(self._approved))

    def forget_approvals(self) -> None:
        """Drop every approval (a new chat, or the human switching policy off)."""
        self._approved.clear()
        self._trusted.clear()

    def use_denylist(self, denylist: Iterable[str]) -> None:
        """Judge by *denylist* from now on, keeping only the approvals it still covers."""
        self.denylist = frozenset(denylist)
        self._approved &= _keys(self.denylist)


def _key(program: str, keyword: str | None) -> str:
    """What a yes to *program* is kept by: its name, and the word beside it when there is one."""
    name = _normalize(program)
    return name if keyword is None else f"{name} {keyword.strip().lower()}"


def _keys(denylist: Iterable[str]) -> frozenset[str]:
    """Every key a yes against *denylist* could be kept by."""
    keys: set[str] = set()
    for entry in denylist:
        parts = entry.split()
        if not parts:
            continue
        program = basename(parts[0])
        keys.add(_normalize(program))
        keys.update(_key(program, word) for word in parts[1:])
    return frozenset(keys)


def _kept_keys(denylist: Iterable[str]) -> frozenset[str]:
    """The keys of *denylist* a yes may be kept for: a program, and no word beside it."""
    come_back = {_normalize(program) for program in NEVER_REMEMBERED}
    return frozenset(key for key in _keys(denylist) if " " not in key and key not in come_back)


def _normalize(program: str) -> str:
    """A program name, or a key, as the denylist and the hits spell it: lower-cased, a basename."""
    head, _, rest = program.strip().lower().partition(" ")
    name = basename(head)
    return name if not rest else f"{name} {rest.strip()}"
