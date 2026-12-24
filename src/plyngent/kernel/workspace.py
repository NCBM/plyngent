"""What one workspace lets a path be: the root it resolves against, and the dots it refuses.

A path arrives from a model, as text, and leaves as a resolved :class:`~pathlib.Path` or as a
refusal. Everything in between is here, and nothing here asks anybody: a path is refused, not
negotiated — the human who can lift a refusal is reached through ``Host.human``, by the tool that
was refused, never from this module.

Two refusals, and the difference is the whole point of having two:

* :class:`OutsideWorkspace` — no root and no grant covers the path. A grant can lift it, so the tool
  layer that knows those tools says so. The names travel back on the refusal, with the one argument a
  refusal can fill in for each: this module does not compose sentences about tools it cannot see.
* :class:`Denied` — the configured path denylist matches. No grant lifts it, and a tool must not
  offer one.

A temporary workspace is not a root here: it belongs to the conversation that asked for it, so it is the
caller's own scratch that reaches it and nobody else's.

The root is taken as given: a root that is gone is a problem for the tools that
touch it, and a workspace whose directory was unmounted must not fail to exist.
"""

from __future__ import annotations

import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from plyngent.kernel.access import AccessMode, covers
from plyngent.kernel.command import DEFAULT_COMMAND_DENYLIST, DEFAULT_CONFIRM_TIMEOUT_SECONDS, CommandPolicy, Nudge
from plyngent.kernel.command_decisions import CommandDecisions
from plyngent.kernel.deferral import DeferralSwitch
from plyngent.kernel.ignore import Rules
from plyngent.kernel.paths import normalize
from plyngent.kernel.temps import TempWorkspaces

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


class PathRefused(Exception):  # noqa: N818 — a refusal is the workspace's answer
    """A path this workspace will not hand out. The subclasses say whether anything can lift it."""


MAX_TREES = 8
"""The most trees one process will work with: a tree carries a journal, a version store and its share of
terminals, so a number has to exist. One number, because opening a tree and gathering one
into a space cost the same thing — a kernel at its ceiling is at its ceiling either way — and it is a
constant until a setting asks for one.
"""


@dataclass(frozen=True, slots=True)
class Lift:
    """A tool that would let a refused path through, and the arguments a refusal can fill in for it.

    A name alone was not enough: the two ways to lift a refusal take different arguments, and a hint
    that names an argument its tool does not have is a call the model cannot make. What a refusal
    knows is the mode the call needed, so that is what a ``given`` patch may say — the tool that takes
    a ``mode`` is told it, and the tool that takes none is told nothing.
    """

    tool: str
    given: tuple[tuple[str, str], ...] = ()


class OutsideWorkspace(PathRefused):
    """No root and no grant covers the path; a grant or a temporary workspace would.

    ``related_tools`` names the tools that can lift this, with the arguments a refusal knows. The
    kernel raises it empty — a module that spells another module's tool names is a module that knows
    about the tool layer — and the tool layer attaches them with :meth:`with_tools` on the way out.
    """

    path: Path
    resolved: Path
    root: Path
    need: AccessMode
    related_tools: tuple[Lift, ...]

    def __init__(
        self,
        path: Path,
        *,
        resolved: Path,
        root: Path,
        need: AccessMode,
        related_tools: tuple[Lift, ...] = (),
    ) -> None:
        super().__init__(f"path escapes workspace root ({root}): {path}")
        self.path = path
        self.resolved = resolved
        self.root = root
        self.need = need
        self.related_tools = related_tools

    def with_tools(self, *lifters: Lift) -> OutsideWorkspace:
        """The same refusal, carrying the tools that can lift it (names and patches, never sentences)."""
        return OutsideWorkspace(
            self.path,
            resolved=self.resolved,
            root=self.root,
            need=self.need,
            related_tools=(*self.related_tools, *lifters),
        )


class ScratchRefused(PathRefused):
    """A temporary workspace belongs to its owner and, for reading, the owner's direct parent."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"temporary workspace is not reachable from this conversation: {path}")


class Confined(PathRefused):
    """A child conversation may change files only inside its own temporary workspaces."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"a child may write only inside its own temporary workspace: {path}")


class Denied(PathRefused):
    """The path denylist matches; nothing lifts it, so it is not offered as a thing to ask for."""

    path: Path
    pattern: str

    def __init__(self, path: Path, pattern: str) -> None:
        super().__init__(f"path denied by policy (matched {pattern!r}): {path}")
        self.path = path
        self.pattern = pattern


@dataclass(frozen=True, slots=True)
class WorkspaceConfig:
    """What the config file says about this workspace, as one value.

    A config reload replaces the whole value, so there is no moment where
    the denylist is half the old file and half the new one.
    """

    path_denylist: tuple[str, ...] = ()
    command_denylist: frozenset[str] = DEFAULT_COMMAND_DENYLIST
    project_scripts: tuple[str, ...] = ()
    hook_review: bool = True
    """Whether a command that runs a repository's hooks is a question — see
    :mod:`plyngent.kernel.hooks`."""
    confirm_timeout: float = DEFAULT_CONFIRM_TIMEOUT_SECONDS
    # What a listing under this root keeps back: names, and the ignore sources it reads.
    listing: Rules = field(default_factory=Rules)
    nudge: Nudge = Nudge.REMIND
    """Whether a command this program has a tool for is worth a sentence — see :class:`Nudge`."""

    defer: DeferralSwitch = DeferralSwitch.YES
    """Which block a round may write — see :mod:`plyngent.kernel.deferral`, which is where the gates are
    read and the three answers are named.
    """
    always: tuple[str, ...] = ()
    """The names a person keeps callable in a deferred block, on top of the residents."""


class Workspace:
    """One directory, and the rules for reading, writing and running under it.

    It is a plain field of :class:`~plyngent.kernel.host.Host`: the root is the
    host's own identity, and a second declaration site would be a second place for it to be written.

    ``root`` is the tree a relative path is resolved against, and it stays the only one even when the
    space has gathered members: a member is reachable, so folding a path to
    ``<label>/…`` would be a spelling this module could not resolve back.
    """

    root: Path
    config: WorkspaceConfig
    commands: CommandPolicy
    temps: TempWorkspaces
    listing: Rules
    members: tuple[Path, ...]
    """The other trees this space reaches, resolved, in the order they were added."""

    def __init__(self, root: Path | str, config: WorkspaceConfig | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.config = config if config is not None else WorkspaceConfig()
        self.commands = CommandPolicy(self.config.command_denylist)
        self.command_decisions: CommandDecisions = CommandDecisions(self.root)
        self.temps = TempWorkspaces()
        self.listing = self.config.listing
        self.members = ()
        self._apply(self.config)

    def gather(self, members: Iterable[str | Path]) -> None:
        """Take the set of trees this space reaches, as one value.

        A whole set, for the reason a config reload is: a caller that installed
        half of it would have a reachable set that was true of no moment.
        """
        self.members = tuple(Path(one).expanduser().resolve() for one in members)

    def configure(self, config: WorkspaceConfig) -> None:
        """Install a whole new config value (a reload never lands field by field)."""
        self.config = config
        self._apply(config)

    def close(self) -> None:
        """Let go of what the workspace owns; the host calls this on its way down.

        Every conversation's scratch goes with it, because the host is what counted them: a session that
        is closed reclaims its own (:meth:`~plyngent.kernel.serving.Serving._close`), and this is the one
        that catches the rest.
        """
        _ = self.temps.clear()

    def _apply(self, config: WorkspaceConfig) -> None:
        """Push a config value into the parts that are judged by it."""
        self.commands.use_denylist(config.command_denylist)
        self.listing = config.listing

    # -- paths ---------------------------------------------------------------------

    def resolve(
        self,
        path: str | Path,
        need: AccessMode = AccessMode.WRITE,
        *,
        grants: Mapping[Path, AccessMode] | None = None,
        scratch: str | None = None,
    ) -> Path:
        """Resolve *path* to an absolute path this workspace allows, or refuse it.

        Relative paths resolve against :attr:`root`; an absolute path is taken as it is. ``need`` is what
        the caller is about to do with the result, and ``grants`` is the table of whoever is asking — the
        conversation's, passed in, because a process holds none of its own. ``scratch`` is the caller's own
        conversation, and it is the only one whose temporary
        workspace this call may reach: a directory somebody else asked for is not a root, it is somebody
        else's.
        """
        resolved = normalize(path, base=self.root)
        access = self.temps.access_to(resolved, scratch, need)
        if access is False:
            raise ScratchRefused(resolved)
        if need > AccessMode.READ:
            linked = access is True and _hard_linked(resolved)
            if self.temps.is_child(scratch) and (access is not True or linked):
                raise Confined(resolved)
            if linked:
                raise ScratchRefused(resolved)
        if access is None and not self.under_roots(resolved) and not covers(grants, resolved, need):
            raise OutsideWorkspace(
                Path(path),
                resolved=resolved,
                root=self.root,
                need=need,
            )
        matched = self.denied_by(resolved)
        if matched is not None:
            raise Denied(resolved, matched)
        return resolved

    def under_roots(self, resolved: Path) -> bool:
        """Whether *resolved* is under the root every conversation of this host works in.

        The root and everything the space has gathered, which is what makes a member's directory the same
        answer a root's directory is: a tool that may work in the root may work in a member, without a
        second ``request_directory_access`` for a tree a person already put in the space by name.
        """
        return resolved == self.root or resolved.is_relative_to(self.root) or self._in_member(resolved)

    def _in_member(self, resolved: Path) -> bool:
        """Whether *resolved* is under one of the trees the space has gathered."""
        return any(resolved == one or resolved.is_relative_to(one) for one in self.members)

    def scratch_access(self, resolved: Path, owner: str | None, need: AccessMode) -> bool | None:
        """Whether the scratch table allows this path, or ``None`` when it is not scratch space."""
        return self.temps.access_to(resolved, owner, need)

    def under_scratch(self, resolved: Path, owner: str | None, need: AccessMode = AccessMode.READ) -> bool:
        """Whether *resolved* is readable by *owner* as the owner or direct parent of a scratch directory."""
        return bool(self.temps.access_to(resolved, owner, need))

    def denied_by(self, resolved: Path, *, directory: bool = False) -> str | None:
        """The denylist pattern *resolved* matches, or ``None``.

        Patterns are substrings of the resolved path, with ``/`` as the separator on every platform.
        ``directory`` appends a trailing separator, so a pattern written as ``/secret/`` matches the
        directory itself.
        """
        text = str(resolved).replace("\\", "/")
        if directory and not text.endswith("/"):
            text += "/"
        for pattern in self.config.path_denylist:
            if pattern and pattern.replace("\\", "/") in text:
                return pattern
        return None


def _hard_linked(path: Path) -> bool:
    """Whether *path* is a file with another link, which a scratch write could carry past its owner."""
    try:
        info = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_nlink > 1
