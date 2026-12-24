"""The one file a program is configured from, read into the values the composition root hands over.

Two functions and the shapes they agree on. :func:`load` answers "what does this file say" — it reads the
TOML, refuses anything it cannot understand, and resolves the two things a file cannot hold as text: a
credential that lives in the environment, and a relative path. :func:`install` is the other half: it turns
that answer into the arguments :func:`~plyngent.boot.install` takes, and brings a kernel up.

**The file is a fact about how this program was started, and it is the only such fact.** Flag beats file,
and there is no third layer: the environment is where a secret is kept, never a way to override a value. That is why
``load`` takes the environment as an argument, and nothing reads it where a
credential happens to be needed — one function reads ``os.environ``, it is this one, and everything past it
holds values.

**A file that says something this build does not understand is refused.** An unknown key is a
typo the person cannot see the effect of, a dialect this build does not speak is a route nothing can post to,
and a ``secret_from_env`` naming a variable that is not set is a conversation that would fail at the first
request, with nothing said at the start. All three are answered here, before a kernel exists, with the file's own
path in the sentence — a program that will not start is a program that says why.

**What a write-back may change is one table.** The parse keeps the document object beside the decoded
value (``tomlkit.parse``, because ``tomllib`` discards the document), because editing a file without
reflowing somebody's comments needs the document; nothing else in this module writes.
"""

from __future__ import annotations

import ipaddress
import os
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast

import msgspec
import tomlkit
from composat import Declaration
from msgspec import Struct
from tomlkit.exceptions import ParseError
from tomlkit.items import Table

from plyngent import places, plugins
from plyngent.boot import Configured, engines_for
from plyngent.boot import install as install_kernel
from plyngent.boot import serve as serve_kernel
from plyngent.kernel.command import DEFAULT_COMMAND_DENYLIST, Nudge
from plyngent.kernel.deferral import DeferralSwitch
from plyngent.kernel.documents import KEEP_CHARS
from plyngent.kernel.history import DEFAULT_HISTORY_LIMITS, HistoryLimits
from plyngent.kernel.journal import DEFAULT_CHECKPOINT_ROWS
from plyngent.kernel.lm import codec_named, directory
from plyngent.kernel.lm.caps import DEFAULT_MAX_OUTPUT, Caps, PromptUpdate, ToolCalls, ToolUpdate
from plyngent.kernel.lm.route import (
    DEFAULT_TIMEOUT,
    CapsOverride,
    ModelEntry,
    ModelRule,
    PrefixCache,
    Route,
    Routes,
    RouteWeb,
    trouble,
)
from plyngent.kernel.lm.thinking import Off, ThinkingSpec
from plyngent.kernel.mcp.server import McpServer
from plyngent.kernel.net.shipped import WEB_PROVIDERS, web_half
from plyngent.kernel.net.web import DEFAULT_COUNT, Web
from plyngent.kernel.net.web import DEFAULT_TIMEOUT as WEB_TIMEOUT
from plyngent.kernel.paths import normalize
from plyngent.kernel.prompt import PromptPlan
from plyngent.kernel.providing import DEFAULT_WAIT, ToolSet
from plyngent.kernel.pty.registry import (
    DEFAULT_MAX_PER_SESSION,
    DEFAULT_MAX_SESSIONS,
    DEFAULT_SESSION_OUTPUT_BUDGET,
    Limits,
)
from plyngent.kernel.resources import Root
from plyngent.kernel.retry import DEFAULT_RETRY_DEPTH
from plyngent.kernel.running import DEFAULT_RUNNING
from plyngent.kernel.skills import Skills
from plyngent.kernel.subagents import DEFAULT_QUOTA, Quota
from plyngent.kernel.trail import TrimOldThinking
from plyngent.kernel.turn import (
    DEFAULT_DEPTH,
    DEFAULT_GOAL_DEPTH,
    DEFAULT_GOALS,
    DEFAULT_PLAN_WAIT_EDIT_SECONDS,
    DEFAULT_ROUNDS,
    Turn,
)
from plyngent.kernel.workspace import WorkspaceConfig
from plyngent.kernel.writing import Written
from plyngent.wire.ask import Severity
from plyngent.wire.event import PersistProblem

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from tomlkit.toml_document import TOMLDocument

    from plyngent.boot import Daemon, Installed
    from plyngent.kernel.lm.codec import Codec
    from plyngent.kernel.model import Model

CONFIG_FILE = "config.toml"
"""What the file is called in the user's configuration directory — the root a person edits and a backup keeps
(:mod:`plyngent.places`), and the one the client's own file sits in as well.

Every table in it is read by the kernel: a client's own answers about its screen live in its own file
(:mod:`plyngent.cli.profile`), because a line the program ignores is a typo nobody can see.
"""

_HEADER_NAME_CHARS = frozenset("!#$%&'*+-.^_`|~0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_RESERVED_SESSION_HEADERS = frozenset(
    {"authorization", "content-type", "content-length", "host", "transfer-encoding", "connection"}
)

DEFAULT_MCP_WAIT = DEFAULT_WAIT
"""How long a round waits for a group that is still coming up before it goes on without it, which is the
same number the tool table falls back to: the file names it because how long a person will stand still
is not a fact about a protocol.
"""


class ConfigError(Exception):
    """A configuration file this program will not start with, worded as what is wrong with it.

    ``causes`` is what is behind the sentence when something else raised first — a plugin that will not
    load, most of all — as ``(where, exception)`` pairs, so whoever prints can say which and how much. A file with a
    typo has none: the sentence is the whole answer.
    """

    causes: tuple[tuple[str, BaseException], ...]

    def __init__(self, message: str, causes: tuple[tuple[str, BaseException], ...] = ()) -> None:
        super().__init__(message)
        self.causes = causes


class PtyFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[pty]``: how much of the host its terminals may take.

    Named for the thing the three numbers are about, where a "ceiling" would name an idea: everything
    here is a quota on a terminal — how many a host opens, how many one conversation holds, and how much
    of one session's output is kept — and the value they turn into is the one a
    :class:`~plyngent.kernel.pty.registry.PtyRegistry` is given. The last one is a window:
    the terminal is read while nobody is looking, and this is how much of what
    it said survives until somebody does.
    """

    max_sessions: int = DEFAULT_MAX_SESSIONS
    max_per_session: int = DEFAULT_MAX_PER_SESSION
    session_output_budget: int = DEFAULT_SESSION_OUTPUT_BUDGET

    def into_kernel(self) -> Limits:
        """These three numbers as the one value a host's terminals are budgeted with."""
        return Limits(
            max_sessions=self.max_sessions,
            max_per_session=self.max_per_session,
            session_output_budget=self.session_output_budget,
        )


class HistoryFile(Struct, forbid_unknown_fields=True, kw_only=True):
    max_files: Annotated[int, msgspec.Meta(ge=1)] = DEFAULT_HISTORY_LIMITS.max_files
    max_file_bytes: Annotated[int, msgspec.Meta(ge=1)] = DEFAULT_HISTORY_LIMITS.max_file_bytes
    max_sweep_bytes: Annotated[int, msgspec.Meta(ge=1)] = DEFAULT_HISTORY_LIMITS.max_sweep_bytes
    auto_sweep: bool = DEFAULT_HISTORY_LIMITS.auto_sweep

    def into_kernel(self) -> HistoryLimits:
        return HistoryLimits(self.max_files, self.max_file_bytes, self.max_sweep_bytes, self.auto_sweep)


class SandboxFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[sandbox]``: what this program will not touch, and what it will not run unasked.

    ``path_denylist`` is matched against a resolved path as a substring (``/secrets/``), and nothing
    lifts it, because it is the line drawn before anybody is
    asked. A command's own arguments are matched as they are written as well as when they resolve, since a
    policy names places and a place is what somebody may be about to create. ``command_denylist`` names
    programs a command policy has to ask about, and it is **added to**
    the ones this build ships with, which stay: a file that could take ``sudo`` off that
    list would be a way for a typo to run as root, and the safe direction for a list like this is to get
    longer.

    ``hook_review`` is the one switch here that takes something *off* the questions: a ``git commit`` runs
    the repository's own hooks, and a tree that keeps them for this program's benefit need not be asked
    about them every time.
    """

    path_denylist: tuple[str, ...] = ()
    command_denylist: tuple[str, ...] = ()
    project_scripts: tuple[str, ...] = ()
    hook_review: bool = True
    """Whether a command that runs a repository's own hooks is a question — see
    :mod:`plyngent.kernel.hooks`. Off is for a tree whose hooks are this program's own business."""

    def into_kernel(self, tools: ToolsFile | None = None) -> WorkspaceConfig:
        """This table as what a workspace refuses, with the programs this build ships with kept.

        The file's command names are **added to** the shipped ones, which stay: a file that could take
        ``sudo`` off that list would be a way for a typo to run as root.

        ``tools`` is the table beside this one, and it is here because both are what a *command* is judged
        by — that is the whole reason they share one value.
        """
        return WorkspaceConfig(
            path_denylist=self.path_denylist,
            command_denylist=DEFAULT_COMMAND_DENYLIST | frozenset(self.command_denylist),
            project_scripts=self.project_scripts,
            hook_review=self.hook_review,
            nudge=(tools or ToolsFile()).nudge,
            defer=(tools or ToolsFile()).defer,
            always=(tools or ToolsFile()).always,
        )


class ToolsFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[tools]``: what this program says about the tools it offers.

    ``nudge`` says whether a command whose job a tool already does is worth a sentence in the result — on
    by default, because a model that runs ``cat`` has not been told what this program can do, and a hint is
    how it is told. ``off`` is for a person who would rather see the commands.

    ``defer`` picks which of the three blocks a round may write, which :mod:`plyngent.kernel.deferral` names:
    it is about one thing, a tool block that does not move.
    ``"yes"``, the default, defers a declaration the session has not revealed yet, on the routes and models
    that can hold one back; where they cannot, it writes every declaration callable, which costs a bigger
    block and no loss.
    ``"no"`` writes every declaration callable on every route, so nothing about a group arriving moves the
    prefix and no wire has to carry the word.
    ``"force"`` defers where that is possible and falls back where it is not to the list this program used
    to write — the one that grows on every reveal, and the prefix with it.
    ``always`` is the names a person keeps callable in a deferred block, on top of the residents, which are
    never deferred because the call that asks for a group is one of them.
    """

    nudge: Nudge = Nudge.REMIND
    defer: DeferralSwitch = DeferralSwitch.YES
    always: tuple[str, ...] = ()


class TrashFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[trash]``: whether a delete goes where a person can take it back.

    ``enabled`` is the default and the whole table: a delete that cannot be undone is a decision a
    person makes with a flag of the run (``permanent``).
    """

    enabled: bool = True


class TurnFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[turn]``: how many turns this program runs at once, and how far one of them may go.

    ``running`` is a number for the *process*, and no conversation has one: four frontends on one
    kernel is what it is sized for. A fifth turn is refused, since a queue would
    make "what is running now" a lie.

    ``rounds`` is the other axis: how many times a turn may ask the model before it reaches a wall, and
    ``0`` is "this program never said", the same reading ``Caps.context_window`` gets. ``soft`` says what
    the wall does — ``false`` ends the turn there, and ``true`` asks the person first, once per window,
    so that a program left alone keeps the ceiling it was given, and never quietly runs past it.

    ``goals``, ``depth`` and ``goal_depth`` bound a conversation that drives itself, and they are here
    because they are the same kind of number as the round's: ``goals`` how many turns one plan may start
    before the chain stops (``0`` is "never said", so it goes on), ``depth`` how many groups the todo
    stack may hold, and ``goal_depth`` the lowest group a plan may drive from — where ``0``, unlike
    the others, is a real answer: the bottom group.

    ``plan_wait_edit_seconds`` is how long plan mode's own question waits: a write waits for a person,
    and a person who is not there is a no after this long, so a run nobody is watching is never waiting
    on a question that cannot be answered.

    ``retry_depth`` limits consecutive retries and continuations. A complete model response resets
    the count and backoff. Zero disables retries and a negative value permits unlimited retries.

    ``trim_old_thinking`` is how far back an answer's thinking travels into a later request
    (:class:`~plyngent.kernel.trail.TrimOldThinking`): ``no`` keeps all of it, which is what every
    build before this one did. Nothing is deleted either way — the log keeps every thought.
    """

    running: Annotated[int, msgspec.Meta(ge=1)] = DEFAULT_RUNNING
    rounds: Annotated[int, msgspec.Meta(ge=0)] = DEFAULT_ROUNDS
    soft: bool = False
    goals: Annotated[int, msgspec.Meta(ge=0)] = DEFAULT_GOALS
    depth: Annotated[int, msgspec.Meta(ge=0)] = DEFAULT_DEPTH
    goal_depth: Annotated[int, msgspec.Meta(ge=0)] = DEFAULT_GOAL_DEPTH
    plan_wait_edit_seconds: Annotated[float, msgspec.Meta(gt=0)] = DEFAULT_PLAN_WAIT_EDIT_SECONDS
    retry_depth: int = DEFAULT_RETRY_DEPTH
    """Deliberately unbounded below: a negative depth is "keep trying until somebody stops it"."""
    trim_old_thinking: TrimOldThinking = TrimOldThinking.NO

    def into_kernel(self) -> Turn:
        """These ten answers as the one value a host is told how far a turn may go with."""
        return Turn(
            running=self.running,
            rounds=self.rounds,
            soft=self.soft,
            goals=self.goals,
            depth=self.depth,
            goal_depth=self.goal_depth,
            plan_wait_edit_seconds=self.plan_wait_edit_seconds,
            retry_depth=self.retry_depth,
            trim_old_thinking=self.trim_old_thinking,
        )


class SubagentsFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[subagents]``: how many children one conversation may have, and when opening one asks harder.

    ``quota`` bounds what stands open at once, and ``0`` is a conversation that opens none. ``open_quota``
    sets the initial allowance and each approved increase. Zero asks for every child
    at ``DANGER``. A file that states only ``quota`` gets twice it, because the two counts bound
    different runs of the same thing and the second is the one worth a person's attention only once it
    has happened a few times.
    """

    quota: Annotated[int, msgspec.Meta(ge=0)] = DEFAULT_QUOTA
    open_quota: Annotated[int, msgspec.Meta(ge=0)] | None = None

    def into_kernel(self) -> Quota:
        """These two answers as the one value a conversation is counted against."""
        return Quota(quota=self.quota, open_quota=self.open_quota)


class JournalFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[journal]``: where the conversation is kept, as one file for the whole workspace.

    ``checkpoint_rows`` is how many rows one conversation may gather before the fold of it is written
    beside the log. It is a cadence: a smaller number makes opening a long conversation
    cheaper and writes more often, and ``64`` is what a program nobody configured gets.
    """

    path: str = ""
    checkpoint_rows: Annotated[int, msgspec.Meta(ge=1)] = DEFAULT_CHECKPOINT_ROWS


class PluginsFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[plugins]``: which installed plugins this program starts with.

    ``enable`` is a list of entry-point names of the group :data:`plyngent.plugins.PLUGIN_GROUP`, and it is
    a list a **person** writes: there is one writer in this program and it cannot reach this table, so no
    command and no model can add to it. What a name buys is the declarations that plugin brings — the same
    value a launcher passes, with the same reach.
    """

    enable: tuple[str, ...] = ()


class McpServerFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[[mcp.server]]``: one program this program may speak the Model Context Protocol to.

    ``command`` is a list of arguments and never a line, because a shell is a way to run something this
    build cannot read before running it: a file that wants one names the shell.

    ``env`` is what this file says the program is given, and it is the whole of what the file adds: a
    server is somebody else's program, and every secret this process happens to be holding is not its
    business. What it is given besides these is :data:`LENT` — the names a program needs to be found and
    to speak HTTP — and whatever ``inherit`` names, because a server that needs a token is a server whose
    file says which token. ``inherit_all`` is the one way to hand it everything, and it is written down
    because a file that did that meant to.

    ``cwd`` is resolved against this file, and an empty one runs where the program was started.
    ``severity`` is the level a call to this server's tools asks at — per server, because what one server
    is asked to do is nobody else's fact.
    """

    name: str
    command: tuple[str, ...]
    description: str = ""
    env: dict[str, str] = msgspec.field(default_factory=dict)
    inherit: tuple[str, ...] = ()
    inherit_all: bool = False
    cwd: str = ""
    severity: Severity = Severity.DANGER


class McpFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[mcp]``: the servers this program can ask, and how long a round waits for one to come up.

    ``wait_seconds`` answers "the group is still coming up" inside a round: a server that takes longer is
    left to arrive in the background, and the conversation is told when it does. ``0`` is a program that
    never waits, which is what a server somebody knows is slow asks for.
    """

    wait_seconds: Annotated[float, msgspec.Meta(ge=0)] = DEFAULT_MCP_WAIT
    server: list[McpServerFile] = msgspec.field(default_factory=list)

    def into_kernel(self, where: Path, environ: Mapping[str, str]) -> Mcp:
        """The servers as the kernel's value, each ``cwd`` taken against the file that wrote it.

        ``cwd`` empty is the directory this program was started in, which the kernel is never handed as
        a "wherever I am": the value carries a place, and ``None`` is the one thing it cannot say.

        The environment each one is handed is :meth:`given`'s answer, composed here because this is the
        one function that was handed an environment and nothing above it may read the process's own.
        """
        return Mcp(
            wait_seconds=self.wait_seconds,
            servers=tuple(
                McpLaunch(
                    name=one.name.strip(),
                    argv=one.command,
                    description=one.description,
                    env=_given(one, environ),
                    cwd=_resolved(one.cwd, where) if one.cwd else None,
                    severity=one.severity,
                )
                for one in self.server
            ),
        )


def _given(one: McpServerFile, environ: Mapping[str, str]) -> dict[str, str]:
    """The environment one server is handed: what is lent to every server, what it asked for, and the file.

    A name ``inherit`` asks for and this process does not have is refused, because a file that named it
    meant it: a server started without its token fails later, and about something else.
    """
    base = dict(environ) if one.inherit_all else _lent(environ)
    asked = tuple(said.strip() for said in one.inherit if said.strip())
    missing = tuple(name for name in asked if name not in environ)
    if missing:
        said = ", ".join(missing)
        msg = f"server {one.name.strip()!r} asks to inherit {said}, and this process does not have it"
        raise ConfigError(msg)
    return {**base, **{name: environ[name] for name in asked}, **one.env}


class SkillsFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[skills]``: extra roots to look in, and whether the standard three are still read."""

    paths: tuple[str, ...] = ()
    discover: bool = True


class WebFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[web]``: which engines a program has, in what order it asks them, and the numbers they share.

    ``engines`` is both an enable list and an order, because a rule that only sorted would leave "is this
    engine on at all" with two answers. Written, it is exactly the engines the program has — which is how a
    keyless one (``bing``) is installed at all, since nothing but this can name it. Absent, the program has
    every implementation one of its routes installs, in the order the routes were declared.
    """

    engines: tuple[str, ...] = ()
    count: Annotated[int, msgspec.Meta(ge=1)] = DEFAULT_COUNT
    timeout: Annotated[float, msgspec.Meta(gt=0)] = WEB_TIMEOUT

    def into_kernel(self, routes: Sequence[Route]) -> Web:
        """This table as the engines a program has, which is only a question once the routes are known.

        An empty ``engines`` is not an empty program: it is every implementation one of *these* routes
        installs, in the order they were declared, which is why the route table is handed in.
        """
        return web_half(routes, engines=self.engines or None, count=self.count, timeout=self.timeout)


class AgentFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[agent]``: the two prompt sections a program may replace, since the rest it inherits.

    ``None`` is "this file says nothing about it", which is not the same as an empty string: an empty one
    is a program with no persona or no playbook, and that section then is not there at all.
    """

    persona: str | None = None
    tool_directives: str | None = None
    thinking: ThinkingSpec | None = None
    """What a model inherits when neither its route nor its own table states the field. A stated field
    wins, including a thinking shape of ``off``: omission is the only way to take this one. A route
    whose dialect has no word for the shape here asks nothing: this row is
    a program's default, and a default one wire cannot honour is not a mistake to stop for.
    """
    max_output: Annotated[int, msgspec.Meta(ge=0)] | msgspec.UnsetType = msgspec.UNSET
    """How much room an answer gets. :data:`~plyngent.kernel.lm.caps.NO_LIMIT` is a route that asks for
    none, and only a dialect whose field is optional may say that: ``messages`` requires one, and a file
    that would ask for none on such a route is refused where it is read.
    """
    context_window: Annotated[int, msgspec.Meta(ge=0)] | msgspec.UnsetType = msgspec.UNSET
    max_input: Annotated[int, msgspec.Meta(ge=0)] | msgspec.UnsetType = msgspec.UNSET
    output_capacity: Annotated[int, msgspec.Meta(ge=0)] | msgspec.UnsetType = msgspec.UNSET
    context_limit: Annotated[int, msgspec.Meta(ge=0)] | msgspec.UnsetType = msgspec.UNSET
    max_tool_result_chars: Annotated[int, msgspec.Meta(ge=1)] = KEEP_CHARS

    def caps(self) -> Caps:
        """What this table says a model gets, as the row a route starts from and a program's own."""
        return Caps(
            thinking=Off() if self.thinking is None else self.thinking,
            max_output=DEFAULT_MAX_OUTPUT if self.max_output is msgspec.UNSET else self.max_output,
            context_window=0 if self.context_window is msgspec.UNSET else self.context_window,
            max_input=0 if self.max_input is msgspec.UNSET else self.max_input,
            output_capacity=0 if self.output_capacity is msgspec.UNSET else self.output_capacity,
            context_limit=0 if self.context_limit is msgspec.UNSET else self.context_limit,
        )


class NetFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[net]``: address ranges a resolver's synthetic answers are treated as public.

    ``assume_public`` is what :class:`~plyngent.kernel.net.policy.NetPolicy` already takes. A file names
    the ranges; the composition root installs them. Empty is the program this tree ships with.
    """

    assume_public: tuple[str, ...] = ()

    def into_kernel(self) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
        """The ranges these words name, or the sentence that says which one is not a range."""
        found: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
        for one in self.assume_public:
            try:
                found.append(ipaddress.ip_network(one, strict=False))
            except ValueError:
                msg = f"[net].assume_public names {one!r}, which is not an address range"
                raise ConfigError(msg) from None
        return tuple(found)


class ModelOverrideFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """The cap, protocol, and cache fields a model row or a model rule may override."""

    pictures: bool | msgspec.UnsetType = msgspec.UNSET
    tools: ToolCalls | msgspec.UnsetType = msgspec.UNSET
    thinking: ThinkingSpec | msgspec.UnsetType = msgspec.UNSET
    max_output: Annotated[int, msgspec.Meta(ge=0)] | msgspec.UnsetType = msgspec.UNSET
    context_window: Annotated[int, msgspec.Meta(ge=0)] | msgspec.UnsetType = msgspec.UNSET
    max_input: Annotated[int, msgspec.Meta(ge=0)] | msgspec.UnsetType = msgspec.UNSET
    output_capacity: Annotated[int, msgspec.Meta(ge=0)] | msgspec.UnsetType = msgspec.UNSET
    context_limit: Annotated[int, msgspec.Meta(ge=0)] | msgspec.UnsetType = msgspec.UNSET
    stream: bool | msgspec.UnsetType = msgspec.UNSET
    tool_update: ToolUpdate | msgspec.UnsetType = msgspec.UNSET
    prompt_update: PromptUpdate | msgspec.UnsetType = msgspec.UNSET
    catalog_provider: str = ""
    catalog_model: str = ""
    catalog: bool | None = None
    dialect: str = ""
    prefix_cache: PrefixCache | msgspec.UnsetType = msgspec.UNSET

    def override(self) -> CapsOverride:
        """Only the cap fields this row or rule states explicitly."""
        return CapsOverride(
            pictures=None if self.pictures is msgspec.UNSET else self.pictures,
            tools=None if self.tools is msgspec.UNSET else self.tools,
            thinking=None if self.thinking is msgspec.UNSET else self.thinking,
            max_output=None if self.max_output is msgspec.UNSET else self.max_output,
            context_window=None if self.context_window is msgspec.UNSET else self.context_window,
            max_input=None if self.max_input is msgspec.UNSET else self.max_input,
            output_capacity=None if self.output_capacity is msgspec.UNSET else self.output_capacity,
            context_limit=None if self.context_limit is msgspec.UNSET else self.context_limit,
            stream=None if self.stream is msgspec.UNSET else self.stream,
            tool_update=None if self.tool_update is msgspec.UNSET else self.tool_update,
            prompt_update=None if self.prompt_update is msgspec.UNSET else self.prompt_update,
        )


class ModelRuleFile(ModelOverrideFile):
    """One ``[[route.model_rule]]`` row: patterns and the fields to override when any matches."""

    match: tuple[str, ...] = ()

    def rule(self) -> ModelRule:
        """This file row as the kernel's ordered model rule."""
        return ModelRule(
            match=self.match,
            lookup=directory.Lookup(provider=self.catalog_provider, model=self.catalog_model, enabled=self.catalog),
            caps=self.override(),
            dialect=self.dialect,
            prefix_cache=None if self.prefix_cache is msgspec.UNSET else self.prefix_cache,
        )


class ModelFile(ModelOverrideFile):
    """One ``[route.models."<id>"]`` row: the caps it states, and nothing for the ones it leaves out.

    A field left out is the row its route asks an id it does not describe with, which is a different fact
    from a field set to the same value that row happens to have. ``msgspec.UNSET`` is how the decode keeps
    that difference, and :meth:`into_kernel` is the one place it is resolved.
    """

    def entry(self, name: str, fallback: Caps) -> ModelEntry:
        """One model row as the kernel's value: caps and explicit protocol/cache overrides."""
        return ModelEntry(
            name=name,
            caps=self.into_kernel(fallback),
            lookup=directory.Lookup(provider=self.catalog_provider, model=self.catalog_model, enabled=self.catalog),
            dialect=self.dialect,
            prefix_cache=None if self.prefix_cache is msgspec.UNSET else self.prefix_cache,
            overrides=self.override(),
        )

    def into_kernel(self, fallback: Caps) -> Caps:
        """One model's caps: what this row stated, and its route's row for every field it left out."""
        return Caps(
            pictures=fallback.pictures if self.pictures is msgspec.UNSET else self.pictures,
            tools=fallback.tools if self.tools is msgspec.UNSET else self.tools,
            thinking=fallback.thinking if self.thinking is msgspec.UNSET else self.thinking,
            max_output=fallback.max_output if self.max_output is msgspec.UNSET else self.max_output,
            context_window=fallback.context_window if self.context_window is msgspec.UNSET else self.context_window,
            max_input=fallback.max_input if self.max_input is msgspec.UNSET else self.max_input,
            output_capacity=fallback.output_capacity if self.output_capacity is msgspec.UNSET else self.output_capacity,
            context_limit=fallback.context_limit if self.context_limit is msgspec.UNSET else self.context_limit,
            stream=fallback.stream if self.stream is msgspec.UNSET else self.stream,
            tool_update=fallback.tool_update if self.tool_update is msgspec.UNSET else self.tool_update,
            prompt_update=fallback.prompt_update if self.prompt_update is msgspec.UNSET else self.prompt_update,
        )


class RouteWebFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[route.web]``: this endpoint's half of the web tools, when it has one.

    Written as a sub-table because it answers one question — "what may this endpoint's web half do" — and
    because a route that says nothing here has no web half at all, where three defaults would have to
    happen to be right.
    """

    share: bool = False
    count: Annotated[int, msgspec.Meta(ge=1)] | None = None
    timeout: Annotated[float, msgspec.Meta(gt=0)] | None = None


class RouteFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """``[[route]]``: one endpoint, spelled the way :class:`~plyngent.kernel.lm.route.Route` is.

    The fields are the route's, with two differences and both are the point of having a file at all: the
    credential arrives as the value itself or as *the name of the variable that holds it*, and ``base`` is
    the address the implementation gave when the file wrote none.

    ``[route.models."<id>"]`` describes the models a person wants numbers stated for: one gateway serves
    several ids, what one of them can do is nobody else's fact, and *which* of them answers a conversation
    is that conversation's setting. It is a table of descriptions and never an admission list — a route
    that names none is the ordinary new profile, and an id it does not name is asked with this route's own
    row (:meth:`row`). Requiring it would make a file that cannot be typed from memory the price of trying
    an endpoint out, and it is what ``--persist`` fills in by asking the endpoint.

    ``provider`` is a different axis from ``dialect``: the first says *who* the endpoint is (and so what its
    web half can do), the second how it talks. Empty is a plain compatible endpoint, which is what a
    third-party lookalike is — it needs no provider to be configured, and so it writes its own ``base``.

    A route that names a provider may leave ``base`` out: the implementation knows where its own model
    endpoints are, and that address is a complete one. One
    vendor's model API is one address per wire, so which address a route gets is a fact about the dialect
    it speaks. A base the file did write wins, which is how a lookalike gateway or another region is
    reached.
    """

    name: str
    dialect: str = ""
    base: str = ""
    """Where the endpoint is, in full — a file writes a complete address, and this program never appends to
    one. Empty is a provider's own default (``provider`` below), and a route with neither is refused: an
    endpoint nobody named cannot be posted to.
    """
    secret: str = ""
    """The credential itself. Mutually exclusive with ``secret_from_env``: a route has one credential,
    and which of the two forms the file used is said once, after the decode.
    """
    secret_from_env: str = ""
    auth: tuple[str, str] | None = None
    models: dict[str, ModelFile] = msgspec.field(default_factory=dict)
    """``[route.models."<id>"]``: the models this endpoint offers, each as its own caps."""
    model_rule: list[ModelRuleFile] = msgspec.field(default_factory=list)
    """``[[route.model_rule]]``: ordered glob rules applied before an exact model row."""
    thinking: ThinkingSpec | msgspec.UnsetType = msgspec.UNSET
    """How every model of this endpoint is asked to think, when its own row states nothing. One route is
    one wire, and the shapes a wire has for thinking are the wire's: two endpoints that want the same
    amount of thinking do not always have the same word for it, so a single program-wide shape would
    force a person to copy the other one down every model of the route that cannot say it. Omission is
    the ``[agent]`` shape, when this dialect spells it.
    """
    prefix_cache: PrefixCache = PrefixCache.NONE
    """How this endpoint is told to reuse the front of a prompt, which the model does not decide."""
    attempts: tuple[float, ...] = ()
    timeout: float = DEFAULT_TIMEOUT
    headers: dict[str, str] | None = None
    session_headers: tuple[str, ...] = ()
    """Header names that carry one conversation's stable identity on every model request."""
    provider: str = ""
    catalog_provider: str = ""
    catalog: bool | None = None
    web: RouteWebFile | None = None

    def row(self, agent: AgentFile) -> Caps:
        """What this route asks an id it does not describe with: this route's word, and the program's rest.

        ``thinking`` is the field a route answers for itself, because it is the one a wire spells and the
        routes of one program need not share a wire. A route that states none takes the program's shape
        when this dialect has a word for it and asks nothing when it has none: a program-wide default is
        a suggestion each endpoint may be unable to honour, and an incomplete row must not stop the
        program from starting. A shape the route *did* state is its author's claim about this endpoint,
        and that is checked where the file is read.
        """
        inherited = Off() if agent.thinking is None else agent.thinking
        codec = codec_named(self.dialect)
        able = codec is None or type(inherited) in codec.spells
        shape = self.thinking if self.thinking is not msgspec.UNSET else (inherited if able else Off())
        return msgspec.structs.replace(agent.caps(), thinking=shape)

    def into_kernel(self, environment: Mapping[str, str], agent: AgentFile) -> Route:
        """One declared route as the kernel's own value: the fields a file spells differently, and no judgement.

        The credential arrives as the value itself or as the name of the variable that holds it, and what
        that variable holds is read here and nowhere else — a route that went looking would be the second
        place that decides what this program talks to. The headers arrive as a table this file's order is
        read out of, into the tuple a request is sent with. The models arrive as a table of their own,
        whose order is the order the list is read in. And ``base`` is the file's own address, one for
        every wire, or the provider's root with the address of each wire that sits apart beside it: a
        request posts at whichever address its final protocol answers at, and never at one this program
        finished.

        ``unlisted`` is the same row an id this table does not name is asked with, and it is :meth:`row`
        says: a route that describes no model at all is a route whose every id is asked with the route's
        own numbers, which is the profile somebody writes to try an endpoint out. It is also the row a
        write-back compares against, which is why the two are one value: an id whose room nobody stated is
        written as a name and reads back as one.
        """
        fallback = self.row(agent)
        named = self.secret_from_env.strip()
        named_provider = self.provider.strip()
        written = self.base.strip()
        # A file that wrote a base keeps it whole, version segment and all, and nothing here appends to
        # one: an address that only sometimes carries its own version is an address nobody can read off
        # the file. Otherwise the provider knows where its own endpoints are: its root for every wire, and
        # the wire whose API sits elsewhere is named with the address it answers at — a vendor's
        # Anthropic-compatible API is a segment under the root its other wires answer at.
        known = None if written else WEB_PROVIDERS.named(named_provider)
        route = Route(
            name=self.name,
            dialect=self.dialect,
            base=written or ("" if known is None else known.base),
            wires=() if known is None else known.wires,
            secret=self.secret if self.secret.strip() else environment.get(named, ""),
            models=tuple(declared.entry(model, fallback) for model, declared in self.models.items()),
            model_rules=tuple(rule.rule() for rule in self.model_rule),
            unlisted=fallback,
            prefix_cache=self.prefix_cache,
            attempts=self.attempts,
            timeout=self.timeout,
            headers=tuple(self.headers.items()) if self.headers else (),
            session_headers=self.session_headers,
            provider=named_provider,
            lookup=directory.Lookup(provider=self.catalog_provider, enabled=self.catalog),
            web=None
            if self.web is None
            else RouteWeb(share=self.web.share, count=self.web.count, timeout=self.web.timeout),
        )
        return route if self.auth is None else msgspec.structs.replace(route, auth=self.auth)


class CatalogFile(Struct, forbid_unknown_fields=True, kw_only=True):
    enabled: bool = True
    auto_update: bool = False
    update_interval: Annotated[int, msgspec.Meta(ge=1)] = 86400


class ConfigFile(Struct, forbid_unknown_fields=True, kw_only=True):
    """The file as a whole: the routes, and the tables that follow.

    There is no "which one answers" key: a route is named by the conversation that asks, and the client
    that first attaches is the one that chooses. A program that named a favourite here would be deciding
    something for a person who is not in the file.
    """

    catalog: CatalogFile | None = None
    route: list[RouteFile] = msgspec.field(default_factory=list)
    agent: AgentFile | None = None
    skills: SkillsFile | None = None
    pty: PtyFile | None = None
    turn: TurnFile | None = None
    subagents: SubagentsFile | None = None
    history: HistoryFile | None = None
    sandbox: SandboxFile | None = None
    tools: ToolsFile | None = None
    trash: TrashFile | None = None
    journal: JournalFile | None = None
    plugins: PluginsFile | None = None
    mcp: McpFile | None = None
    web: WebFile | None = None
    net: NetFile | None = None


@dataclass(frozen=True, slots=True)
class McpLaunch:
    """One server as the file named it: the program, where it runs, and how heavy its calls are.

    A value, because the file says what to start and nothing about what was started:
    the group a server brings is a fact about the program on the other end, and it does not exist until
    somebody asks for it.
    """

    name: str
    argv: tuple[str, ...]
    description: str = ""
    env: Mapping[str, str] = field(default_factory=dict[str, str])
    cwd: Path | None = None
    severity: Severity = Severity.DANGER


@dataclass(frozen=True, slots=True)
class Mcp:
    """``[mcp]`` as the two answers a kernel needs: which servers, and how long one may take to come up."""

    wait_seconds: float = DEFAULT_MCP_WAIT
    servers: tuple[McpLaunch, ...] = ()


@dataclass(frozen=True, slots=True)
class Settings:
    """What a program was configured with, as the values it needs — read from a file, or the defaults.

    A settings value is what :func:`load` answers and what :func:`install` takes; the defaults are this
    tree's own, so a program started with no file is the program it always was: no route and nothing to
    ask, the standard skill directories, one journal per workspace, and the budgets it shipped with.

    ``skill_paths`` is text-to-be-resolved, and no store, because the standard roots depend on the
    workspace and the workspace is not known until a kernel is being started — which is what
    :meth:`skills` is for.
    """

    routes: Routes = field(default_factory=Routes)
    web: Web = field(default_factory=Web)
    persona: str | None = None
    directives: str | None = None
    skill_paths: tuple[Path, ...] = ()
    discover_skills: bool = True
    pty: Limits = field(default_factory=Limits)
    subagents: Quota = field(default_factory=Quota)
    """How many children one conversation may hold, and how many it may open before each one asks harder.
    """
    turn: Turn = field(default_factory=Turn)
    """How far one turn may go, and how many of them this program runs at once — one value, because they
    are six answers to the same question and only ever travel together.
    """
    history: HistoryLimits = DEFAULT_HISTORY_LIMITS
    sandbox: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    trash: bool = True
    journal: Path | None = None
    plugins: tuple[str, ...] = ()
    """The installed plugins this program starts with, in the order the file lists them. Names and not
    declarations: what a name brings is a fact about this machine, so it is resolved where the kernel
    is brought up.
    """
    mcp: Mcp = field(default_factory=Mcp)
    """The servers this program may ask, as the file named them, and how long a round waits for one to
    come up. Values, because the group a server brings is a fact about a program
    on the other end, which no file can know.
    """
    checkpoint_rows: int = DEFAULT_CHECKPOINT_ROWS
    """How many rows one conversation may gather before its fold is kept beside the log: the cadence
    ``[journal] checkpoint_rows`` sets, and the number a program nobody configured ships with.
    """
    max_tool_result_chars: int = KEEP_CHARS
    """How many characters of a tool result stay in the conversation. The file's number, or the one this
    store ships with when the file says nothing.
    """
    assume_public: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = ()
    """Address ranges treated as public. Empty is "a private address is private"."""
    document: TOMLDocument | None = field(default=None, compare=False, repr=False)
    """The document this value was read from, kept as the parser built it — comments, order and spacing
    included — so a later write-back can edit it, and never reflow somebody's file.
    ``None`` for a program nobody configured. It takes no part in equality: two settings values are the
    same when they say the same thing, and a document is how they came to say it.
    """
    source: Path | None = field(default=None, compare=False, repr=False)
    """Where that document was read from, and the text it was read as. The pair is what a write-back
    compares against: a file somebody edited since this process read it is not one to overwrite, and
    the text is the only way to notice (a file's mtime is a guess, and its content is not). Both take
    no part in equality, for the document's reason.
    """
    text: str = field(default="", compare=False, repr=False)

    def skills(self, workspace: Path | str | None = None) -> Skills:
        """The roots a new skill is written into and read from, in the order they are looked in.

        Configured roots come first and the standard ones follow, because a directory somebody wrote down
        is a directory they meant to take precedence over one another program installed. ``paths`` empty and
        ``discover`` on is exactly :meth:`Skills.standard` — byte for byte the list this tree had before
        there was a file to say otherwise — and ``discover = false`` is a host that reads only what it was
        told to. ``workspace`` is the tree whose own skills directory is the last root, and ``None`` is a
        program started without one, which is a daemon that a client tells about trees.
        """
        roots = [Root(path=path, origin="plyngent", scope="user") for path in self.skill_paths]
        if self.discover_skills:
            roots.extend(Skills.standard(workspace).roots)
        return Skills(tuple(roots))


def default_path() -> Path:
    """The file a program reads when it is not given one: ``config.toml`` in its configuration directory."""
    return places.config() / CONFIG_FILE


def load(path: Path | str | None = None, *, startup: bool = False, env: Mapping[str, str] | None = None) -> Settings:
    """The settings this file says, or this tree's own when there is no file at the default place.

    ``path`` is the file a flag named, and naming one that is not there is an error: a person who typed the
    path is a person who meant it, and starting with the defaults instead would be the program quietly
    ignoring them. ``None`` is the default place, and a default place with no file is simply a program
    somebody never configured.

    ``env`` is where a credential is looked for, as a mapping, and nothing reads the process's own, so a
    test can say what is set without setting it. It is the one place this program reads an environment at
    all, and carrying it as an argument is what makes that checkable.
    """
    environment = os.environ if env is None else env
    chosen = default_path() if path is None else Path(path).expanduser()
    try:
        text = chosen.read_text(encoding="utf-8")
    except FileNotFoundError:
        if path is None:
            return Settings()
        msg = f"{chosen} does not exist"
        raise ConfigError(msg) from None
    except OSError as exc:
        msg = f"{chosen} cannot be read: {exc}"
        raise ConfigError(msg) from exc
    parsed, document = _decoded(text, chosen)
    catalog = parsed.catalog
    if startup and catalog and catalog.enabled and catalog.auto_update:
        directory.check(places.cache() / "models.dev", interval=catalog.update_interval)
    return _settings(parsed, document, chosen, environment, text=text)


class Writer:
    """The file this program was started from, as the one thing the kernel may write into.

    Built from :func:`load`'s answer and handed to the kernel by :func:`install` or :func:`serve` — never
    by a frontend — so a client that connected over a socket writes the file on the machine the kernel
    runs on, which is the only file that decides anything.

    **One method is the surface.** A general setter could reach ``[sandbox]`` (the line drawn before a
    person was asked), ``[plugins]`` (a list only a person adds to) and ``[journal].path`` (which this
    process has already read and would go on honouring while writing somewhere else). No shape here can
    name a key, so none of the three can be reached, and a second edit is a decision somebody makes here.
    """

    path: Path
    _text: str

    def __init__(self, path: Path, text: str) -> None:
        self.path = path
        self._text = text

    def write_models(self, route: str, models: tuple[ModelEntry, ...], defaults: Caps) -> Written:
        """Write *models* as *route*'s table, or answer why the file was left exactly as it was.

        Four gates, in this order, because each is cheaper than the next and a later one would be working
        on a file that is already wrong: the text is the one this process read (``STALE``), the route is
        one the file declares (``NOT_IN_FILE``), the result reads back as a configuration (``INVALID``),
        and the write is a rename (``REFUSED``).

        ``defaults`` is the row this route asks an id it does not describe with, and it is what one row of
        the table is compared against: a value the route already says for every model it answers is not
        one somebody chose for this one, and spelling it out would turn one route's decision into as many
        model decisions as the endpoint has ids.
        """
        try:
            current = self.path.read_text(encoding="utf-8")
        except OSError:
            return Written(problem=PersistProblem.REFUSED)
        if current != self._text:
            return Written(problem=PersistProblem.STALE)
        try:
            source, document = _decoded(current, self.path)
            declared = _declared(document, route)
            if declared is None:
                return Written(problem=PersistProblem.NOT_IN_FILE)
            row = next(one for one in source.route if one.name == route)
            declared["models"] = _models_table(models, defaults, tuple(rule.rule() for rule in row.model_rule))
            written = tomlkit.dumps(document)
            _ = _decoded(written, self.path)
        except ConfigError:
            return Written(problem=PersistProblem.INVALID)
        if not _replaced(self.path, written):
            return Written(problem=PersistProblem.REFUSED)
        self._text = written
        return Written(path=str(self.path))


def _declared(document: TOMLDocument, route: str) -> Table | None:
    """The ``[[route]]`` element the file declares under *route*, or ``None`` when it declares none."""
    # A document is somebody else's tree of tables, and its types belong to ``tomlkit``: what is read here
    # is a shape, and what is answered is the element the caller may then edit.
    holder: Any = document
    declared = holder.get("route")
    if not isinstance(declared, list):
        return None
    for one in cast("list[object]", declared):
        if not isinstance(one, Table):
            continue
        row: Any = one
        if row.get("name") == route:
            return one
    return None


def _models_table(models: tuple[ModelEntry, ...], defaults: Caps, rules: tuple[ModelRule, ...]) -> Table:
    """One route's models as the file spells them: a table per id, and inside it the keys that speak.

    A model that states no field of its own is a name and nothing else, and that is written as an empty
    table: naming a model is one decision, stating a number for it is another. An id discovered from the
    endpoint is exactly that case — a listing says which ids exist and nothing about their room — so a
    table written by ``--persist`` is a list of names, which is the whole of what the endpoint said.
    """
    table = tomlkit.table()
    for one in models:
        entry = tomlkit.table()
        inherited = defaults
        if one.overrides is None:
            for rule in rules:
                if rule.applies(one.name):
                    inherited = rule.caps.applied(inherited)
        said_caps = _said_caps(one, inherited)
        if one.dialect:
            said_caps["dialect"] = one.dialect
        if one.prefix_cache is not None:
            said_caps["prefix_cache"] = str(one.prefix_cache)
        _put(entry, said_caps)
        table[one.name] = entry
    return table


def _said_caps(one: ModelEntry, defaults: Caps) -> dict[str, object]:
    """One model row as the keys a file needs: what the row states, or what the route does not say anyway.

    A row that states fields explicitly writes all of them, even where a value equals the route's own: a
    model rule matching the same id would take that field the moment the file was read again, so a
    write-back that compared against the route would quietly hand the id the rule's number. A row that is
    its whole description has nothing stated to keep, so it writes only what differs from the row *this
    route* asks an undescribed id with — a table restating every default would be a choice nobody made.
    """
    if one.overrides is not None:
        given = msgspec.structs.asdict(one.overrides)
        return {name: value for name, value in given.items() if value is not None}
    plain = msgspec.structs.asdict(defaults)
    said = msgspec.structs.asdict(one.caps)
    return {name: value for name, value in said.items() if value != plain[name]}


def _put(entry: Table, said: Mapping[str, object]) -> None:
    """Fill one table: the plain keys first, then the ones that become tables of their own.

    TOML has no way back from a sub-table to its parent, so a key written after one would land inside it.
    What turns into a table is what the wire keeps as a struct — a thinking shape today.
    """
    nested: dict[str, dict[str, object]] = {
        name: cast("dict[str, object]", value) for name, value in said.items() if isinstance(value, dict)
    }
    for name, value in said.items():
        if name not in nested:
            entry[name] = _built(value)
    for name, value in nested.items():
        inner = tomlkit.table()
        _put(inner, cast("Mapping[str, object]", msgspec.to_builtins(value)))
        entry[name] = inner


def _built(value: object) -> object:
    """One value as this file writes it: a closed set is its word is a struct."""
    return msgspec.to_builtins(value)


def _replaced(path: Path, text: str) -> bool:
    """Write *text* over *path* whole: a temporary file beside it, flushed, then renamed over it.

    The rename is the only step a reader can rely on — the file somebody opens is the old one or the new
    one, and never half of each — and the flush before it is what makes "written" true if the machine
    loses power in between. A failure here leaves the original untouched and the temporary gone.
    """
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            _ = handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _ = temporary.replace(path)
    except OSError:
        temporary.unlink(missing_ok=True)
        return False
    return True


def _decoded(text: str, path: Path) -> tuple[ConfigFile, TOMLDocument]:
    """The file as a whole value, with the document it was read out of — or the first thing it cannot be.

    The parse and the decode are two steps on purpose: ``tomlkit`` gives the line and the column a person
    can go to, and ``msgspec`` gives the path inside the document (``$.route[1].models.m.max_output``) that a
    missing or mistyped value is at. Both halves are kept: one answers what the file says, the other is what
    a write-back would edit.
    """
    try:
        document = tomlkit.parse(text)
    except ParseError as exc:
        msg = f"{path}: {exc}"
        raise ConfigError(msg) from exc
    try:
        return msgspec.convert(document.unwrap(), ConfigFile, strict=True), document
    except msgspec.ValidationError as exc:
        msg = f"{path}: {exc}"
        raise ConfigError(msg) from exc


LENT = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TZ",
        "LANG",
        "TMPDIR",
        "TEMP",
        "TMP",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "NODE_EXTRA_CA_CERTS",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "XDG_CONFIG_HOME",
        "XDG_CONFIG_DIRS",
        "XDG_DATA_HOME",
        "XDG_DATA_DIRS",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "XDG_RUNTIME_DIR",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XAUTHORITY",
        "XDG_SESSION_TYPE",
    }
)
"""What a server is given without the file saying so: finding a program, and speaking to one over HTTP.

A name here is one a program cannot work without — ``PATH`` is how ``npx`` is found at all — or one whose
absence turns a working server into a puzzling failure. Where this program runs is one of those: a server
that draws is a server that has to be told which display to draw on, and ``WAYLAND_DISPLAY`` is reached
through ``XDG_RUNTIME_DIR``, so the two travel together.

What is *not* here is anything that is a handle rather than a name: the session bus, the ssh agent and a
socket belong to the person, and a program given one can act as them. A server that needs to is a server
whose file says so, with ``inherit``, which is a sentence somebody wrote.
"""

LENT_PREFIXES = ("LC_",)
"""The family whose every member is lent, because a locale is a set of names and not one of them.

Nothing else is lent by prefix: a session's own ``XDG_SESSION_*`` says which login this is, and a program
that needs one is a program whose file names it.
"""


def _lent(environ: Mapping[str, str]) -> dict[str, str]:
    """The names :data:`LENT` says, from the environment this program was started with."""
    return {name: value for name, value in environ.items() if name.upper() in LENT or name.startswith(LENT_PREFIXES)}


def _settings(
    parsed: ConfigFile, document: TOMLDocument, path: Path, environment: Mapping[str, str], *, text: str
) -> Settings:
    """One decoded file as the values a kernel is started with, once what it got wrong has been said.

    Two steps and no third: :func:`_refused` says what cannot be a configuration at all, then every table
    that is not already a value converts itself (:meth:`RouteFile.into_kernel` and the eight beside it).
    What is left here is assembly — a field read, and the one path rule a table cannot apply to itself
    because it does not know where the file is (:func:`_resolved`). Everything a *declaration* can say is
    said by a type — a closed set, a field that must be stated — so the sentence about it comes out of the
    decode that was going to happen anyway.
    """
    snapshot = directory.load(places.cache() / "models.dev") if (parsed.catalog or CatalogFile()).enabled else {}
    parsed = msgspec.structs.replace(parsed, route=[_protocol(one, snapshot) for one in parsed.route])
    _refused(parsed, environment, snapshot)
    agent = parsed.agent or AgentFile()
    local = CapsOverride(
        max_output=None if agent.max_output is msgspec.UNSET else agent.max_output,
        context_limit=None if agent.context_limit is msgspec.UNSET else agent.context_limit,
        context_window=None if agent.context_window is msgspec.UNSET else agent.context_window,
        max_input=None if agent.max_input is msgspec.UNSET else agent.max_input,
        output_capacity=None if agent.output_capacity is msgspec.UNSET else agent.output_capacity,
    )
    routes = tuple(
        msgspec.structs.replace(one.into_kernel(environment, agent), directory=snapshot or None, local_limits=local)
        for one in parsed.route
    )
    skills = parsed.skills or SkillsFile()
    journal = parsed.journal or JournalFile()
    return Settings(
        routes=Routes(routes),
        web=(parsed.web or WebFile()).into_kernel(routes),
        persona=agent.persona,
        directives=agent.tool_directives,
        skill_paths=tuple(_resolved(one, path) for one in skills.paths),
        discover_skills=skills.discover,
        pty=(parsed.pty or PtyFile()).into_kernel(),
        turn=(parsed.turn or TurnFile()).into_kernel(),
        subagents=(parsed.subagents or SubagentsFile()).into_kernel(),
        history=(parsed.history or HistoryFile()).into_kernel(),
        sandbox=(parsed.sandbox or SandboxFile()).into_kernel(parsed.tools),
        trash=(parsed.trash or TrashFile()).enabled,
        journal=_resolved(journal.path, path) if journal.path else None,
        checkpoint_rows=journal.checkpoint_rows,
        max_tool_result_chars=agent.max_tool_result_chars,
        assume_public=(parsed.net or NetFile()).into_kernel(),
        plugins=(parsed.plugins or PluginsFile()).enable,
        mcp=(parsed.mcp or McpFile()).into_kernel(path, environment),
        document=document,
        source=path,
        text=text,
    )


def _protocol(one: RouteFile, snapshot: directory.Directory) -> RouteFile:
    if one.dialect:
        return one
    name = one.provider.strip()
    known = WEB_PROVIDERS.named(name)
    source = snapshot.get(name) if one.catalog is not False else None
    if known and known.dialects:
        return msgspec.structs.replace(one, dialect=known.dialects[0])
    if source and source.dialect:
        return msgspec.structs.replace(one, dialect=source.dialect)
    msg = f"Route {one.name!r} needs an explicit dialect"
    raise ConfigError(msg)


def _refused(parsed: ConfigFile, environment: Mapping[str, str], snapshot: directory.Directory) -> None:
    """Every way one decoded file is not one this program will start with, said before anything is built.

    One pass on purpose. What is here is the residue no field can carry — a name written twice, a dialect
    this build does not speak, a variable the file names and the environment does not hold — and each of
    them belongs to *two* fields or to the file as a whole, which is why it is stated once, here, with the
    sentence a person reads.
    """
    agent = AgentFile() if parsed.agent is None else parsed.agent
    seen: set[str] = set()
    for one in parsed.route:
        _once(one.name, seen, f"two routes are named {one.name!r}; a session's setting could mean either")
        codec = codec_named(one.dialect)
        if codec is None:
            msg = f"route {one.name!r} names the dialect {one.dialect!r}, which this build does not speak"
            raise ConfigError(msg)
        for model, declared in one.models.items():
            if declared.dialect and codec_named(declared.dialect) is None:
                msg = (
                    f"model {model!r} of route {one.name!r} names the dialect {declared.dialect!r}, "
                    "which this build does not speak"
                )
                raise ConfigError(msg)
        _rules_refused(one)
        _provider_refused(one, snapshot)
        _base_refused(one)
        _credential_refused(one, environment)
        _session_headers_refused(one)
        _capabilities_refused(one, one.into_kernel(environment, agent), codec)
    for name in parsed.web.engines if parsed.web is not None else ():
        _engine_refused(name)
    servers: set[str] = set()
    for server in parsed.mcp.server if parsed.mcp is not None else ():
        name = server.name.strip()
        _once(
            name,
            servers,
            f"[mcp] names two servers {name!r}: a tool call would have no way to say which one it meant",
        )
        _server_refused(server, name)


def _rules_refused(one: RouteFile) -> None:
    """Refuse a model rule whose match or dialect cannot name a usable model."""
    for index, rule in enumerate(one.model_rule, 1):
        if not rule.match or any(not pattern for pattern in rule.match):
            msg = f"model rule {index} of route {one.name!r} has no match pattern for any model id"
            raise ConfigError(msg)
        if rule.dialect and codec_named(rule.dialect) is None:
            msg = (
                f"model rule {index} of route {one.name!r} names the dialect {rule.dialect!r}, "
                "which this build does not speak"
            )
            raise ConfigError(msg)


def _session_headers_refused(one: RouteFile) -> None:
    """Refuse session header names that are invalid, repeated, or collide with fixed request headers."""
    fixed = set(_RESERVED_SESSION_HEADERS)
    fixed.add((one.auth[0] if one.auth else "Authorization").lower())
    fixed.update(name.lower() for name in (one.headers or {}))
    seen: set[str] = set()
    for raw in one.session_headers:
        if not raw or any(character not in _HEADER_NAME_CHARS for character in raw):
            msg = f"route {one.name!r} session header {raw!r} is not a valid HTTP header name"
            raise ConfigError(msg)
        lowered = raw.lower()
        if lowered in seen:
            msg = f"route {one.name!r} names session header {raw!r} more than once, ignoring case"
            raise ConfigError(msg)
        if lowered in fixed:
            msg = f"route {one.name!r} session header {raw!r} collides with another request header"
            raise ConfigError(msg)
        seen.add(lowered)


def _credential_refused(one: RouteFile, environment: Mapping[str, str]) -> None:
    """A route has one credential: the value itself, or the name of the variable that holds it."""
    literal = one.secret.strip()
    name = one.secret_from_env.strip()
    if literal and name:
        msg = f"route {one.name!r} names both secret and secret_from_env; a route has one credential"
        raise ConfigError(msg)
    if name and not environment.get(name):
        msg = f"route {one.name!r} takes its secret from {name}, and that variable is not set"
        raise ConfigError(msg)


def _capabilities_refused(one: RouteFile, route: Route, codec: Codec) -> None:
    """Refuse a route or a model whose final protocol and caps disagree.

    Dialect and caps come from more than one row of the file, so what is checked is the pair after every
    matching rule and the exact row have had their say: a rule naming the protocol beside another naming
    the room is one model's answer. An id the file never names is resolved at request time, where the same
    test answers it.
    """
    complaint = trouble(codec, route.unlisted)
    if complaint is not None:
        msg = f"route {one.name!r} {complaint}"
        raise ConfigError(msg)
    for model in route.models:
        asked = route.asking(model.name)
        model_codec = None if asked is None else asked.codec()
        if asked is None or model_codec is None:
            continue
        complaint = trouble(model_codec, asked.caps)
        if complaint is not None:
            msg = f"model {model.name!r} of route {one.name!r} {complaint}"
            raise ConfigError(msg)


def _server_refused(server: McpServerFile, name: str) -> None:
    """Refuse a server this program could not ask, on the two things that are about its name.

    A server's name is the half of every tool name it brings, so a name holding ``__`` would make the tool
    say two servers where there is one, and a space would leave a name no schema and no call could spell.
    A row with no command is refused here as well, because a server is a program and a program is
    arguments.
    """
    if not name:
        msg = "[mcp.server] has no name: the name is half of every tool the server brings"
        raise ConfigError(msg)
    if "__" in name:
        msg = f"[mcp.server] {name!r} holds `__`, which is what separates a server from a tool in one name"
        raise ConfigError(msg)
    if any(part.isspace() for part in name):
        msg = f"[mcp.server] {name!r} holds a space, and a name a tool can be called by cannot"
        raise ConfigError(msg)
    if not server.command:
        msg = f"[mcp.server] {name!r} has no command: a server is a program, written as a list of arguments"
        raise ConfigError(msg)


def _engine_refused(name: str) -> None:
    """Refuse an engine this build does not have, naming the ones it does."""
    if WEB_PROVIDERS.named(name) is None:
        msg = f"[web].engines names {name!r}, which this build does not have; it has {WEB_PROVIDERS.names()}"
        raise ConfigError(msg)


def _once(name: str, seen: set[str], said: str) -> None:
    """Refuse *name* when it is already in *seen*, and remember it: a name is a fact only once.

    The one shape a table of rows cannot state, because it is about the table.
    """
    if name in seen:
        raise ConfigError(said)
    seen.add(name)


def _provider_refused(one: RouteFile, snapshot: directory.Directory) -> None:
    """Refuse a route whose provider cannot serve it, before anything is asked of it.

    Three things a file can get wrong here, and none of them would be visible until a request failed: a
    provider this build does not have, one no route can be configured with (an engine that has no endpoint
    and is installed by name instead), and a pair that does not exist — the provider declares the dialects
    it arrives in, because a web engine and a wire format are two axes and the implementation knows both.

    A route that names no provider is a plain compatible endpoint, and this build speaks three of those:
    what the pair would restrict is the half that is not there.
    """
    name = one.provider.strip()
    if not name:
        return
    known = WEB_PROVIDERS.named(name)
    if known is None and name in snapshot and one.catalog is not False and one.web is None:
        return
    if known is None:
        msg = (
            f"route {one.name!r} names the provider {name!r}, which this build does not have; "
            f"it has {WEB_PROVIDERS.names()}"
        )
        raise ConfigError(msg)
    if not known.routed:
        msg = (
            f"route {one.name!r} names the provider {name!r}, which no route can be served by: "
            f"{name!r} has no endpoint to configure, and is named in [web].engines instead"
        )
        raise ConfigError(msg)
    if one.dialect not in known.dialects:
        msg = f"route {one.name!r} speaks {one.dialect!r}, and {name!r} answers in {' or '.join(known.dialects)}"
        raise ConfigError(msg)
    for model, declared in one.models.items():
        if declared.dialect and declared.dialect not in known.dialects:
            msg = (
                f"model {model!r} of route {one.name!r} speaks {declared.dialect!r}, and {name!r} answers in "
                f"{' or '.join(known.dialects)}"
            )
            raise ConfigError(msg)
    for index, rule in enumerate(one.model_rule, 1):
        if rule.dialect and rule.dialect not in known.dialects:
            msg = (
                f"model rule {index} of route {one.name!r} speaks {rule.dialect!r}, and {name!r} answers in "
                f"{' or '.join(known.dialects)}"
            )
            raise ConfigError(msg)


def _base_refused(one: RouteFile) -> None:
    """Refuse a route with nowhere to post, before anything is asked of it.

    The one field a file may leave to its provider, and the one thing that is still the file's to say when
    there is no provider: an address. A route with neither is a name, a dialect and no endpoint — an
    address per wire means a provider has to have one for the wire the route speaks, not just a name.
    """
    if one.base.strip():
        return
    named = one.provider.strip()
    known = WEB_PROVIDERS.named(named) if named else None
    if known is not None and known.at(one.dialect):
        return
    msg = f"route {one.name!r} writes no base, so there is nowhere to post; add a base or name a provider"
    raise ConfigError(msg)


def _resolved(written: str, path: Path) -> Path:
    """A path in the file: ``~`` expanded, and a relative one taken against the file that wrote it.

    Against the file, because the file is the thing the
    person wrote and the directory a program happens to be started in is not part of what it says. It then
    lands on one absolute path by the tree's own rule for that (:func:`plyngent.kernel.paths.normalize`),
    so ``../mine`` and the directory it names are one root.
    """
    return normalize(written, base=path.parent)


async def install(
    root: Path | str,
    settings: Settings,
    *,
    model: Model | None = None,
    transport: str = "inproc",
    components: Iterable[Declaration] = (),
) -> Installed:
    """Bring a kernel up configured by *settings*, which is what a program does at its one entry point.

    The file becomes one value, ``program`` — the routes, the skills roots, the prompt plan with the
    sections the file replaced, the journal, and the numbers a host runs on — and this function is only
    the crossing: everything that value says, it says as :class:`~plyngent.boot.Configured`, so the list
    of what a file may say is that type's fields and nothing here decides anything.

    ``model`` is the same door :func:`~plyngent.boot.install` has, and it is how a story asks a scripted
    model while everything else is configured by a file: ``None`` is the routes' own model, which is what a
    program gets. ``transport`` is not in that list on purpose — a file says what this program *is*, and how
    a frontend reaches it is the frontend's business — but it is here so that a story about a file still
    runs over every transport the kernel can open. ``components`` is the same kind of extra: not something
    a file may say, and how a launcher adds a component of its own.

    ``[plugins] enable`` is added to ``components`` here, in :func:`load`, because a name is only a
    name until something is brought up: the list is a fact about this machine, and a frontend that reads a
    file to connect somewhere else has nothing to build.
    """
    return await install_kernel(
        root,
        transport=transport,
        model=model,
        program=_from_the_file(root=root, settings=settings),
        components=(*components, *_mcp_declarations(settings), *_plugin_declarations(settings)),
    )


async def serve(
    settings: Settings, *, endpoint: Path | str, model: Model | None = None, components: Iterable[Declaration] = ()
) -> Daemon:
    """Serve a kernel configured by *settings* at one address (``--serve``).

    The same translation as :func:`install` and the same host, with an address, and no client in front: a
    daemon has nobody in front of it, so the only thing this program still decides is where it listens.
    It is handed no tree either — the trees it serves are the ones a client names — and the one
    place that shows is the project's skills directory, which a program with no tree cannot have: the
    roots are the file's own plus the person's, and nothing is guessed in its place. ``components`` means
    what it means there: a launcher's own, declared beside this process's, and the file's plugins after
    them.
    """
    return await serve_kernel(
        endpoint=endpoint,
        model=model,
        program=_from_the_file(root=None, settings=settings),
        components=(*components, *_mcp_declarations(settings), *_plugin_declarations(settings)),
    )


def _plugin_declarations(settings: Settings) -> tuple[Declaration, ...]:
    """What ``[plugins] enable`` names, or the sentence that says why the file cannot be run with.

    Both failures are the file's: a name that is not installed and a distribution that will not load are
    things a person wrote down and this machine cannot honour, which is exit code 1
    line's 2 — there is no flag here to have mistyped.
    """
    try:
        return plugins.installed(settings.plugins)
    except (plugins.UnknownPluginError, plugins.BrokenPluginError) as exc:
        raise ConfigError(str(exc), exc.causes) from exc


def _mcp_declarations(settings: Settings) -> tuple[Declaration, ...]:
    """The servers the file names, as one tool set each — the same door a plugin comes through.

    One set per server, because "/plugins" prints a row per set and that row is how a person learns where
    a group came from: one set holding six servers would print one line for six of them, and ``origin``
    is the file, since that is what named them. ``cwd`` empty is the directory this program was started
    in, resolved here because the kernel is handed a place and never a "wherever I am".
    """
    origin = "" if settings.source is None else str(settings.source)
    return tuple(
        Declaration(
            ToolSet,
            instance=f"mcp-{one.name}",
            kwargs={
                "providers": (
                    McpServer(
                        name=one.name,
                        argv=one.argv,
                        description=one.description,
                        cwd=Path.cwd() if one.cwd is None else one.cwd,
                        env=one.env,
                        severity=one.severity,
                    ),
                ),
                "origin": origin,
            },
        )
        for one in settings.mcp.servers
    )


def _from_the_file(*, root: Path | str | None, settings: Settings) -> Configured:
    """Everything a settings value says, as the one value a kernel is brought up with.

    It is one function so that the two ways a program starts — one frontend, or an address — cannot
    disagree about what the file means, and it answers the very type the kernel takes, so the fields of
    :class:`~plyngent.boot.Configured` are the list of what a file may say.
    ``root`` is the tree the program was pointed at, and ``None`` is the daemon that was pointed at none.
    """
    skills = settings.skills(root)
    engines = engines_for(settings.routes.routes, settings.web)
    plan = PromptPlan.of(skills, engines=tuple(one.name for one in engines.asking()))
    if settings.persona is not None:
        plan = replace(plan, persona=settings.persona)
    if settings.directives is not None:
        plan = replace(plan, directives=settings.directives)
    return Configured(
        routes=settings.routes.routes,
        engines=engines,
        skills=skills,
        prompt=plan,
        journal=settings.journal,
        checkpoint_rows=settings.checkpoint_rows,
        wait=settings.mcp.wait_seconds,
        pty=settings.pty,
        turn=settings.turn,
        subagents=settings.subagents,
        history=settings.history,
        sandbox=settings.sandbox,
        trash=settings.trash,
        # The one door back into the file this value was read from, and ``None`` for a program nobody
        # configured — which is what a write-back answers with when it is asked for one.
        writing=None if settings.source is None else Writer(settings.source, settings.text),
        assume_public=settings.assume_public,
        keep_chars=settings.max_tool_result_chars,
    )
