"""The workspace's own versions: one bare repository beside the journal, one commit per changing call.

**Why a repository.** What a call left behind has to be readable back — as a difference
for a person, and as bytes to put back — and those two questions are the two git already answers from a
content-addressed object store. A table of blobs beside the journal would have to grow its own
deduplication, its own compression and its own diff, and would then be a worse copy of the thing git is.
So the store is a bare repository in this program's data directory, beside the journal, named for the
workspace the same way (:func:`history_path`). The workspace's own repository, if it has one, is a
different repository and is not read here: this is the record of what *this kernel's calls* did, and it
exists whether or not anybody ever ran `git init` in that tree.

**One commit per changing call.** A version is not a turn, a file, or a session — it is one call, which
is the unit a result is written for and the unit a person means by "undo that". The commits are a line:
each names the one before it, so the *previous* state of a path is a property of the store, and no
caller had to remember to keep it. Nothing here rewinds the line — a rollback restores
content and records a new commit — because the journal's own rule is that history is appended to.

**What enters a version is decided here.** ``record`` is handed the paths a call left
different and hashes exactly those; it does not ask git to sweep the tree, because a sweep would apply
git's own ignore rules and find files this kernel deliberately does not look at (a tree's hidden
directories, a denylisted path). The one caller that cannot name its paths — a program that was started
— enumerates them through the kernel's own walk and hands them over the same way. What this store
therefore cannot show is the same thing the kernel could not see: a path its rules hide, a path outside
the workspace, and a change a program made somewhere the walk never goes.

**Hardened like every other git this build starts.** The person's configuration is taken out of the way
(``GIT_CONFIG_GLOBAL`` and ``GIT_CONFIG_SYSTEM`` point at nothing), a commit is not signed, the
repository never takes optional locks, the locale is fixed, and the index is a file of this store's own
— so nothing here can rewrite the workspace's own ``.git/index`` or turn a read into a program somebody
else's configuration chose.

**One commit at a time.** A store is one tree's, and two conversations may be changing two files in it at
the same moment: what they must not do is read one head and move one branch between them. The head, the
private index and the ref are therefore behind one lock per store — a thread lock, because the work
is in a thread and a turn that was cancelled leaves its thread running.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from plyngent.wire.event import Refusal

if TYPE_CHECKING:
    from collections.abc import Sequence

    from plyngent.kernel.cancel import Scope

BRANCH = "workspace"
"""The branch every version is committed to. One line, and the only ref this store writes."""

LOCKLESS = ("--no-optional-locks",)
"""The option every call carries: a repository this build only reads from never takes the lock that
would leave a file behind in a directory it does not own.
"""

MADE_BY = "plyngent"
"""Who a version says it was made by — this program, because it was."""

GONE = "0" * 6 + " " + "0" * 40
"""The mode git gives a path that is not there. A removal in ``update-index`` is written as this."""

FILE_MODE = "100644"
"""What this build calls a regular file and a file somebody may execute."""
EXEC_MODE = "100755"
SYMLINK_MODE = "120000"
"""And a path that is a link: git keeps the target as text and this mode beside it."""

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
"""The empty tree id: what the very first version continues from, when there is no version yet."""


def available() -> bool:
    """Whether this machine has a git for the store to be built on.

    One answer in one place: the composition root decides whether a host keeps versions at all (what exists is decided
    at install), and a test asks the same question to know whether it can run.
    """
    return shutil.which("git") is not None


def history_path(journal: Path | str) -> Path:
    """Where one workspace's versions live: a bare repository beside the journal that names it.

    A sibling, because the two are the same record at two resolutions — the
    conversation, and the bytes its calls left — and both are kept out of the tree they are about.
    """
    return Path(journal).parent / "history.git"


class Unreadable(Exception):  # noqa: N818 — a store that cannot answer is a state
    """The store could not do what was asked, and why — a value, so the reader says it in words.

    ``detail`` is the store's own account when the store is what said no (a git that refused), because
    those are not this kernel's words to rewrite. Everything else is one of the refusals a reader knows.
    """

    reason: Refusal
    detail: str

    def __init__(self, reason: Refusal, *, detail: str = "") -> None:
        super().__init__(detail or str(reason))
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True, slots=True)
class HistoryLimits:
    max_files: int = 5_000
    max_file_bytes: int = 64 << 20
    max_sweep_bytes: int = 256 << 20
    auto_sweep: bool = True
    """Whether a call that cannot say what it changed compares the tree to find out. Off, an explicit
    path is still kept, and a program's own changes go untracked.
    """


DEFAULT_HISTORY_LIMITS = HistoryLimits()


class HistoryLimitError(Unreadable):
    counted: int

    def __init__(self, limit: str, counted: int) -> None:
        super().__init__(Refusal.STORE, detail=limit)
        self.counted = counted


@dataclass(slots=True)
class SweepBudget:
    limits: HistoryLimits
    counted: int = 0
    total: int = 0

    def visit(self, path: Path) -> bool:
        self.counted += 1
        if self.counted > self.limits.max_files:
            raise HistoryLimitError("max_files", self.counted)
        size = _size(path)
        if size > self.limits.max_file_bytes:
            return False
        self.total += size
        if self.total > self.limits.max_sweep_bytes:
            raise HistoryLimitError("max_sweep_bytes", self.counted)
        return True


def _size(path: Path) -> int:
    try:
        return path.lstat().st_size
    except FileNotFoundError:
        return 0
    except OSError as exc:
        raise Unreadable(Refusal.STORE, detail=str(exc)) from exc


class Unwilling(Exception):  # noqa: N818 — a rollback that would lose somebody's work is a refusal
    """The disk no longer holds what the version left, so putting it back would throw a change away.

    Carries the path and the version the refusal is about, because the sentence a person reads names
    both and the reader is the one that writes it.
    """

    reason: Refusal
    path: str
    version: str

    def __init__(self, reason: Refusal, *, path: str = "", version: str = "") -> None:
        super().__init__(str(reason))
        self.reason = reason
        self.path = path
        self.version = version


@dataclass(frozen=True, slots=True)
class Undone:
    """What one rollback left: the version it wrote, the one it took content from, and the paths moved."""

    revision: str
    target: str
    restored: tuple[str, ...] = ()
    """The store could not be read or written: git said no, and said why."""


class History:
    """One workspace's versions, in a bare repository beside its journal.

    Built from two absolute paths and nothing else: the tree the versions are *about*, and the store
    they are kept in. Neither has to exist yet — the store is made on the first version recorded, so a
    program that is opened and closed without changing anything leaves the data directory as it was.

    Every call here starts a process, so every call runs off the loop. The three a *turn* awaits —
    :meth:`record`, :meth:`head` and :meth:`differing` — take the call's scope, because a turn that was
    stopped still owes its history what it was in the middle of keeping, and settling waits for it. The
    rest answer commands and listings, which belong to no turn and so have nothing to be joined to.
    """

    root: Path
    path: Path
    limits: HistoryLimits
    _writing: threading.Lock

    def __init__(self, root: Path | str, path: Path | str, *, limits: HistoryLimits = DEFAULT_HISTORY_LIMITS) -> None:
        self.limits = limits
        self.root = Path(root).expanduser().resolve()
        self.path = Path(path)
        # What two conversations in one tree may not do at the same time: read the head, write this
        # store's private index, and move the branch. A store is one tree's, so this is one per tree
        # — and a thread lock, because the commit runs in a
        # thread: a cancelled turn's thread goes on working, and a lock released at the await would
        # let a second commit into a half-written index.
        self._writing = threading.Lock()

    # -- what a caller asks for -----------------------------------------------------

    async def record(self, changed: Sequence[Path], *, says: str = "", scope: Scope) -> str:
        """Keep these paths as one version and answer its id, or ``""`` when there was nothing to keep.

        ``changed`` is absolute and may name a path that is no longer there — that is a removal, and a
        version has to record it or a deleted file looks like one that never existed. A path outside the
        tree is not this store's to keep, and is dropped, which is the same line
        :class:`~plyngent.kernel.toolresult.Effects` already draws between ``changed`` and ``external``.

        Everything below happens in one thread hop: it is file system work and process starts, and the
        loop this kernel runs on has other children waiting.
        """
        # Both sides are compared the same way round inside the thread: a handler's path has been
        # through the workspace's own resolution and the root this store was built with may not have
        # been, so comparing them as given would call a path outside its own tree on a system whose
        # `/tmp` is a symlink.
        if not changed:
            return ""
        return await scope.blocking(self._recorded, tuple(changed), says)

    async def head(self, *, scope: Scope) -> str:
        """The version the last recorded call left, or ``""`` when nothing has been recorded."""
        return await scope.blocking(self._head)

    async def parent(self, revision: str) -> str:
        """The version ``revision`` continues from, or ``""`` when it is the first one."""
        return await asyncio.to_thread(self._parent, revision)

    async def changed(self, revision: str) -> tuple[str, ...]:
        """What one version changed, as repository-relative paths — the answer a listing needs."""
        return await asyncio.to_thread(self._changed, revision)

    async def patch(self, revision: str) -> str:
        """The patch for one recorded version, including a first version with no parent."""
        return await asyncio.to_thread(
            self._say,
            "show",
            "--format=",
            "--no-notes",
            "--no-show-signature",
            "--root",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--unified=3",
            revision,
            "--",
        )

    async def diff(self, older: str, newer: str, *, paths: Sequence[str] = (), context: int = 3) -> str:
        """The difference between two versions, read out of the store and never off the disk.

        This is what makes the answer stable: a file that has been written twice since is still the file
        these two versions hold, so a difference somebody asks for later is the difference that was
        made.
        """
        return await asyncio.to_thread(self._diff, older, newer, tuple(paths), context)

    async def blob(self, revision: str, path: str) -> bytes | None:
        """What one version holds for one path, in bytes; ``None`` when that version does not hold it."""
        return await asyncio.to_thread(self._blob, revision, path)

    async def differing(self, revision: str, paths: Sequence[Path], *, scope: Scope) -> tuple[Path, ...]:
        """Which of these paths ``revision`` does not already hold, plus the paths it holds that are gone.

        This is for the one caller that cannot say what it changed: a program was started, and its argv
        says nothing about the files it touched (a command's paths are not in the batch graph
        either). So the tree is enumerated by the caller's own rules and handed here, and the answer is a
        content comparison: a file written back to the same bytes is not a change,
        which is what keeps a build that touched everything from becoming a version of everything.

        Two lines are drawn and both are the store's: a path outside the tree is not compared at all, and
        a path the caller's rules hide is compared only if ``revision`` holds it *and* it is gone from
        disk — a file merely hidden from a walk keeps the version it had, because a store that deleted it
        would be a rollback that takes away a file nobody asked about.
        """
        return await scope.blocking(self._differing, revision, tuple(paths))

    async def undo(self, *, version: str = "", paths: Sequence[str] = (), force: bool = False) -> Undone:
        """Put the workspace back to the version before ``version``, and record the putting-back.

        The content comes from the store and nowhere else, so what is restored is what the version held,
        not a second guess at it. And it is restored as **a new version**, because the history here is
        appended to: "what it was before the rollback" stays where it was, and undoing a rollback is the
        same command one version further on.

        Three refusals, and the middle one is the reason this is not a one-liner: nothing has been kept
        yet, this version changed no path, and — the interesting one — the disk no longer holds what that
        version left. The last is not pedantry: putting old bytes over somebody's newer ones is exactly
        the quiet loss the approval gate exists to prevent, so it takes ``force`` to mean it.
        """
        return await asyncio.to_thread(self._undone, version, tuple(paths), force=force)

    # -- the pieces, off the loop ---------------------------------------------------

    def _recorded(self, changed: Sequence[Path], says: str) -> str:
        kept = [_absolute(one) for one in changed]
        ours = [one for one in kept if one.is_relative_to(self.root)]
        if not ours:
            return ""
        # One commit at a time per tree: the head this version continues from, the index it is built
        # in and the branch it lands on are all one tree's, and two conversations changing two files
        # at once would otherwise read one head and write one ref between them.
        with self._writing:
            return self._committed(ours, says)

    def _committed(self, ours: list[Path], says: str) -> str:
        """Record these absolute paths as one version; the store's lock is already held."""
        parent = self._head()
        self._made()
        tree = self._treed(parent, ours)
        message = f"{says}\n\npaths: {len(ours)}\n" if says else f"paths: {len(ours)}\n"
        commit = self._say("commit-tree", tree, *(() if not parent else ("-p", parent)), "-m", message)
        _ = self._say("update-ref", f"refs/heads/{BRANCH}", commit, parent)
        return commit

    def _made(self) -> None:
        """Make the store if it is not there, so a workspace nobody changed keeps no directory."""
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _ = self._run("init", "--bare", "-q", str(self.path), at=self.path.parent)

    def _treed(self, parent: str, changed: list[Path]) -> str:
        """The tree this version holds: the one before it, with these paths written over.

        Reading the previous version's tree and patching it means a version costs what a call changed,
        not what the tree holds — and it also means two calls that changed different files cannot
        disagree about the rest of the workspace.
        """
        if parent:
            _ = self._say("read-tree", parent)
        elif (self.path / "index").exists():
            # An interrupted first commit can leave staged paths behind.
            _ = self._say("read-tree", "--empty")
        self._indexed(parent, changed)
        return self._say("write-tree")

    def _indexed(self, parent: str, changed: list[Path]) -> None:
        """Put every one of these paths in the index: its current content, or its absence.

        A directory is not an entry in a git tree, so a path that is one now is written as an absence:
        that is how a version records a file replaced by a directory with files under it.
        """
        existing = [item for item in changed if item.is_symlink() or item.is_file()]
        lines = [f"{GONE}\t{_named(item, self.root)}" for item in changed if item not in existing]
        if existing:
            hashed = self._hashed(existing)
            for item, (mode, sha) in zip(existing, hashed, strict=True):
                lines.append(f"{mode} {sha}\t{_named(item, self.root)}")
        if lines:
            _ = self._say("update-index", "--index-info", stdin="\n".join(lines) + "\n")
        assert parent or lines, "a first version that changed nothing is not a version"

    def _hashed(self, existing: list[Path], *, write: bool = True) -> list[tuple[str, str]]:
        """The blob id and mode of each of these paths, in the order they were given.

        A symlink is the link's target as text, because that is what the path *is*; a file is its bytes.
        Both are asked of git, so the id this build stores is the same id any
        other git would store for the same content. ``write`` keeps the objects in the store; a comparison
        that only wants to know whether something moved computes the same id and keeps nothing.
        """
        files = [item for item in existing if not item.is_symlink()]
        if write:
            for counted, path in enumerate(files, 1):
                if _size(path) > self.limits.max_file_bytes:
                    raise HistoryLimitError("max_file_bytes", counted)
        keep = ("-w",) if write else ()
        shas: dict[str, str] = {}
        if files:
            said = self._say("hash-object", *keep, "--stdin-paths", stdin="\n".join(str(item) for item in files) + "\n")
            for item, sha in zip(files, said.split(), strict=True):
                shas[str(item)] = sha
        answer: list[tuple[str, str]] = []
        for item in existing:
            if item.is_symlink():
                target = os.fsencode(item.readlink())
                sha = self._run("hash-object", *keep, "--stdin", stdin=target).decode("ascii").strip()
                answer.append((SYMLINK_MODE, sha))
            else:
                executable = bool(item.stat().st_mode & 0o111)
                answer.append((EXEC_MODE if executable else FILE_MODE, shas[str(item)]))
        return answer

    def _differing(self, revision: str, paths: Sequence[Path]) -> tuple[Path, ...]:
        """Which of these paths the version does not hold as they are, and which of its own are gone."""
        known = self._held(revision)
        ours: dict[str, Path] = {}
        for one in paths:
            here = _absolute(one)
            if here.is_relative_to(self.root):
                ours[_named(here, self.root)] = here
        present = [one for one in ours.values() if one.exists() or one.is_symlink()]
        if not known:
            return tuple(self.root / name for name in sorted(_named(one, self.root) for one in present))
        hashed = self._hashed(present, write=False) if present else []
        now = dict(zip([_named(one, self.root) for one in present], hashed, strict=True))
        named = [name for name, pair in now.items() if known.get(name) != pair]
        named.extend(name for name in known if not (self.root / name).exists())
        return tuple(self.root / name for name in sorted(set(named)))

    def _held(self, revision: str) -> dict[str, tuple[str, str]]:
        """What one version holds, as path to (mode, blob) — the comparison a sweep is made of."""
        if not revision:
            return {}
        held: dict[str, tuple[str, str]] = {}
        for row in self._bytes("ls-tree", "-r", "-z", revision).split(b"\0"):
            if not row:
                continue
            meta, _, raw = row.partition(b"\t")
            mode, _kind, sha = meta.decode("ascii").split()
            held[os.fsdecode(raw)] = (mode, sha)
        return held

    def _head(self) -> str:
        if not self.path.exists():
            return ""
        return self._ask("rev-parse", "--verify", "--quiet", f"refs/heads/{BRANCH}")

    def _parent(self, revision: str) -> str:
        return self._ask("rev-parse", "--verify", "--quiet", f"{revision}^")

    def _changed(self, revision: str) -> tuple[str, ...]:
        said = self._bytes("diff-tree", "--no-commit-id", "--name-only", "-r", "--root", "-z", revision)
        return tuple(os.fsdecode(row) for row in said.split(b"\0") if row)

    def compare(self, name: str, raw: bytes) -> str:
        head = self.resolve_version("")
        entry = self._held(head).get(name)
        if entry is None:
            return "absent"
        mode, oid = entry
        if mode == SYMLINK_MODE:
            return "other file type"
        if int(self._say("cat-file", "-s", oid)) != len(raw):
            return "different"
        return "exact" if self._bytes("cat-file", "blob", oid) == raw else "different"

    def recent(self, limit: int, path: str) -> str:
        head = self.resolve_version("")
        paths = ("--", f":(literal){path}") if path else ()
        return self._say("log", "--format=%H %cs %s", f"-{limit}", head, *paths)

    def resolve_version(self, version: str) -> str:
        head = self._head()
        if not head:
            raise Unreadable(Refusal.NOTHING_KEPT)
        if not version:
            return head
        if re.fullmatch(r"[0-9a-fA-F]{4,64}", version):
            found = self._ask("rev-parse", "--verify", "--quiet", f"{version}^{{commit}}")
            if found and self._ask("merge-base", found, head) == found:
                return found
        raise Unreadable(Refusal.STORE, detail="Use an unambiguous workspace version id")

    def preview(self, version: str, paths: tuple[str, ...]) -> Undone:
        return self._undone(version, paths, force=False, preview=True)

    def _undone(self, version: str, paths: tuple[str, ...], *, force: bool, preview: bool = False) -> Undone:
        """The rollback itself: refuse what would be lost, put the bytes back, record that it happened."""
        undo = self.resolve_version(version)
        target = self._parent(undo)
        moved = paths or self._changed(undo)
        if not moved:
            raise Unreadable(Refusal.NOTHING_MOVED)
        # One rollback at a time with the commits: two undos of one tree must not interleave their
        # checks with each other's writes, and a commit must not start between the restore and its record.
        with self._writing:
            self._only_if_ours(undo, moved, force=force)
            modes = self._held(target)
            leaves = {name: self._inside(name) for name in moved}
            writes = {name: modes[name] for name in moved if name in modes}
            removes = {name for name in moved if name not in modes}
            self._clearable(leaves, writes, removes, undo)
            if preview:
                return Undone(revision="", target=target, restored=moved)
            restored: list[str] = []
            for name in sorted(removes, key=lambda one: one.count("/"), reverse=True):
                leaf = leaves[name]
                if leaf.is_dir() and not leaf.is_symlink():
                    _emptied(leaf)
                    restored.append(name)
                elif leaf.is_symlink() or leaf.exists():
                    leaf.unlink()
                    restored.append(name)
            for name in sorted(writes, key=lambda one: one.count("/")):
                mode, sha = writes[name]
                leaf = leaves[name]
                content = self._bytes("cat-file", "blob", sha)
                if leaf.is_dir() and not leaf.is_symlink():
                    _emptied(leaf)
                elif leaf.is_symlink() or leaf.exists():
                    leaf.unlink()
                leaf.parent.mkdir(parents=True, exist_ok=True)
                if mode == SYMLINK_MODE:
                    _symlinked(leaf, content)
                else:
                    _ = leaf.write_bytes(content)
                    leaf.chmod(0o755 if mode == EXEC_MODE else 0o644)
                restored.append(name)
            revision = (
                self._committed([self.root / name for name in restored], f"rollback {undo[:8]}") if restored else ""
            )
            return Undone(revision=revision, target=target, restored=tuple(restored))

    def _clearable(
        self,
        leaves: dict[str, Path],
        writes: dict[str, tuple[str, str]],
        removes: set[str],
        undo: str,
    ) -> None:
        """Refuse a rollback whose paths cannot be put back without taking away something else."""
        for name in writes:
            for parent in Path(name).parents:
                if parent == Path():
                    break
                above = self.root / parent
                if above.exists() and not above.is_dir() and parent.as_posix() not in removes:
                    raise Unwilling(Refusal.DISK_MOVED, path=name, version=undo)
        for name, leaf in leaves.items():
            if name not in writes and name not in removes:
                continue
            if leaf.is_dir() and not leaf.is_symlink():
                allowed = {other for other in removes if other.startswith(name + "/")}
                stray = self._stray(leaf, allowed)
                if stray:
                    raise Unwilling(Refusal.DISK_MOVED, path=stray, version=undo)

    def _stray(self, leaf: Path, allowed: set[str]) -> str:
        """A path under ``leaf`` the rollback does not take away, or ``""`` when everything is accounted for."""
        parents = {"/".join(one.split("/")[:count]) for one in allowed for count in range(1, one.count("/") + 1)}
        for here, dirs, files in os.walk(leaf, followlinks=False):
            for entry in (*dirs, *files):
                path = Path(here) / entry
                rel = _named(path, self.root)
                expected = rel in allowed if entry in files or path.is_symlink() else rel in parents
                if not expected:
                    return rel
        return ""

    def _only_if_ours(self, undo: str, names: tuple[str, ...], *, force: bool) -> None:
        """Refuse a rollback over bytes this version did not leave, unless the caller meant it."""
        held = self._held(undo)
        for name in names:
            leaf = self._inside(name)
            if leaf.is_dir() and not leaf.is_symlink():
                here = None
            elif leaf.exists() or leaf.is_symlink():
                here = self._hashed([leaf], write=False)[0]
            else:
                here = None
            if force or here == held.get(name):
                continue
            raise Unwilling(Refusal.DISK_MOVED, path=name, version=undo)

    def _inside(self, name: str) -> Path:
        """The path a version names, refusing one that is not the tree's or is behind a link."""
        named = Path(name)
        if named.is_absolute() or ".." in named.parts:
            raise Unwilling(Refusal.OUTSIDE, path=name)
        for parent in named.parents:
            if parent == Path():
                break
            if (self.root / parent).is_symlink():
                raise Unwilling(Refusal.OUTSIDE, path=name)
        return self.root / named

    def _diff(self, older: str, newer: str, paths: tuple[str, ...], context: int) -> str:
        return self._say(
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            f"--unified={context}",
            older or EMPTY_TREE,
            newer,
            *(() if not paths else ("--", *paths)),
        )

    def _blob(self, revision: str, path: str) -> bytes | None:
        try:
            return self._bytes("cat-file", "blob", f"{revision}:{path}")
        except Unreadable:
            return None

    # -- one git, hardened ----------------------------------------------------------

    def _say(self, *args: str, stdin: str | None = None) -> str:
        """One command that has to work, and what it said — an answer that is text."""
        return self._run(*args, stdin=stdin).decode("utf-8", "replace").strip()

    def _ask(self, *args: str) -> str:
        """One command whose refusal is an answer ("there is no such version")."""
        try:
            return self._say(*args)
        except Unreadable:
            return ""

    def _bytes(self, *args: str) -> bytes:
        return self._run(*args)

    def _run(self, *args: str, stdin: str | bytes | None = None, at: Path | None = None) -> bytes:
        """Start git once, in this store, with the environment this build always gives it."""
        done = subprocess.run(
            _git(self.path, *args),
            input=None if stdin is None else (stdin if isinstance(stdin, bytes) else os.fsencode(stdin)),
            cwd=str(at if at is not None else self.root),
            env=_environment(self.path),
            capture_output=True,
            check=False,
        )
        if done.returncode != 0:
            says = done.stderr.decode("utf-8", "replace").strip()
            raise Unreadable(Refusal.STORE, detail=says or f"git {args[0]} answered {done.returncode}")
        return done.stdout


def _git(git_dir: Path, *args: str) -> list[str]:
    """One git argv: the program, the options every call carries, this store, and the question."""
    return [
        "git",
        *LOCKLESS,
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.fsmonitor=false",
        "--git-dir",
        str(git_dir),
        *args,
    ]


def project_environment() -> dict[str, str]:
    return _environment(None)


def _environment(git_dir: Path | None) -> dict[str, str]:
    """What every call runs under: this process's environment, minus everybody else's configuration.

    ``GIT_INDEX_FILE`` is this store's own file: a workspace that happens to be a
    repository has an index of its own, and nothing here may write it. The identities are this
    program's, because a version made by a call is not a commit anybody authored by hand.
    """
    base = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    base.update(
        GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull, GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0"
    )
    if git_dir is None:
        return base
    return {
        **base,
        "GIT_INDEX_FILE": str(git_dir / "index"),
        "GIT_AUTHOR_NAME": MADE_BY,
        "GIT_AUTHOR_EMAIL": f"{MADE_BY}@localhost",
        "GIT_COMMITTER_NAME": MADE_BY,
        "GIT_COMMITTER_EMAIL": f"{MADE_BY}@localhost",
        "LC_ALL": "C",
    }


@dataclass(frozen=True, slots=True)
class Capacity:
    """What one version store costs on disk and how much of it there is, read without writing to it."""

    path: Path
    bytes: int
    versions: int
    head: str = ""
    loose: int = 0
    loose_bytes: int = 0
    packed: int = 0
    packed_bytes: int = 0


def capacity(store: Path) -> Capacity:
    """Read a version store's size and counts, leaving every file it is made of as it was."""
    if not store.is_dir():
        return Capacity(store, 0, 0)
    if shutil.which("git") is None:
        raise Unreadable(Refusal.STORE, detail="git is not available on this machine")
    try:
        total = sum(one.stat().st_size for one in store.rglob("*") if one.is_file())
    except OSError as exc:
        raise Unreadable(Refusal.STORE, detail=str(exc)) from exc
    counted = _captured(store, "count-objects", "-v")
    numbers: dict[str, int] = {}
    for line in counted.decode("utf-8", "replace").splitlines():
        key, _, value = line.partition(": ")
        if value.isdigit():
            numbers[key] = int(value)
    head = _captured(store, "rev-parse", "--verify", "--quiet", f"refs/heads/{BRANCH}", quiet=True)
    head = head.decode("ascii", "replace").strip()
    versions = int(_captured(store, "rev-list", "--count", head).decode("ascii").strip() or "0") if head else 0
    return Capacity(
        path=store,
        bytes=total,
        versions=versions,
        head=head,
        loose=numbers.get("count", 0),
        loose_bytes=numbers.get("size", 0) * 1024,
        packed=numbers.get("in-pack", 0),
        packed_bytes=numbers.get("size-pack", 0) * 1024,
    )


def _captured(store: Path, *args: str, quiet: bool = False) -> bytes:
    """One read-only git question about a store that needs no workspace, and its answer."""
    done = subprocess.run(
        _git(store, *args),
        cwd=str(store),
        env=_environment(store),
        capture_output=True,
        check=False,
    )
    if done.returncode != 0:
        if quiet:
            return b""
        says = done.stderr.decode("utf-8", "replace").strip()
        raise Unreadable(Refusal.STORE, detail=says or f"git {args[0]} answered {done.returncode}")
    return done.stdout


def _emptied(directory: Path) -> None:
    """Remove a directory whose files the rollback has already taken away, deepest directory first."""
    for here, dirs, _files in os.walk(directory, topdown=False, followlinks=False):
        for child in dirs:
            path = Path(here) / child
            if not path.is_symlink():
                path.rmdir()
    directory.rmdir()


def _symlinked(leaf: Path, target: bytes) -> None:
    """Put a link back with the target bytes git kept, even when they are not text in this locale."""
    try:
        leaf.symlink_to(target.decode())
    except UnicodeDecodeError:
        leaf.symlink_to(target)


def _absolute(path: Path) -> Path:
    """The path with its parent resolved, so a link is named by its own path and not its target."""
    return Path(path).parent.resolve() / Path(path).name


def _named(path: Path, root: Path) -> str:
    """A path the way a version names it: relative to the tree, with forward slashes on every platform."""
    return path.relative_to(root).as_posix()
