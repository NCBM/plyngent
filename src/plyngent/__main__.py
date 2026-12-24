"""The program: decide what to open, hand the CLI a connection, and take both down again.

This is the only module that imports both halves — ``plyngent.config`` reads the file and brings a kernel
up out of it, and ``plyngent.cli`` talks to that kernel — and it is kept to the three things that need
both: the arguments, the composition, and the shutdown. It draws nothing and decides nothing about how a
line looks: a client is handed the link face, never the object that could admit a session behind the
kernel's back. It also decides nothing about *what* the kernel is: that is the file, and a
sentence with an exit code when the file cannot be one.

The one thing it does decide about the frontend is *which* cursor reads a line — a terminal's prompt, or
the plain lane over a pipe, a redirected file, or a `PLYNGENT_PLAIN` run — and whether the
lines it writes are painted, and whether an answer is laid out as the markdown it is
, and where the prompt keeps the session's lines between runs, and whether a
change is shown as the difference itself. All five are facts about the streams in front of
it and about this person's own data directory, and together they are the
whole difference between a program somebody types at and one a script drives.

`main` is the command line and `run` is what it does, and the two are separate so that a program that
brings components of its own can start this one without copying 300 lines of it: a launcher is a
`run(components=…)` inside `asyncio.run`. Everything click owns — the arguments, the usage errors, the
exit codes — is in `main`, and what `run` is handed is values.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

import click
from prompt_toolkit.input import create_input

from plyngent import boot, config, mcpcheck, places, plugins
from plyngent.cli.announce import Announcements, Desktop, available
from plyngent.cli.app import App
from plyngent.cli.grammar import build
from plyngent.cli.line import PlainEditor, PromptEditor, history_path, mark_path
from plyngent.cli.policy import AfkMode, Policy
from plyngent.cli.profile import NAME as PROFILE_FILE
from plyngent.cli.profile import Notify, Profile, ProfileError
from plyngent.cli.profile import load as load_profile
from plyngent.cli.render import Thoughts, workspace_label
from plyngent.cli.terminal import Terminal
from plyngent.kernel import space
from plyngent.kernel.lm import directory
from plyngent.kernel.lm.route import Posted
from plyngent.wire.bind import Bind

if TYPE_CHECKING:
    from typing import TextIO

    from composat import Declaration

    from plyngent.cli.grammar import Catalog
    from plyngent.cli.line import LineEditor
    from plyngent.kernel.diagnostics import TransportEvent
    from plyngent.kernel.net import web
    from plyngent.wire.link import KernelLink
    from plyngent.wire.manifest import WorkspaceRow

DEFAULT_SESSION = "main"
"""The session a run starts in: one frontend, one conversation, unless it is told otherwise."""

PLAIN = "PLYNGENT_PLAIN"
"""The variable that asks for the plain lane on a terminal — what a daemon's supervisor sets."""

NO_COLOR = "NO_COLOR"
"""The convention a terminal program honours when somebody wants no color, whoever asks."""

INTERRUPTED = 130
"""What a program returns when an interrupting signal had nowhere to go: the shell's own answer for one
(128 + SIGINT). A frontend whose loop can be told does not come here — it stops a turn instead.
"""

_NOTHING = "nothing"
"""What a question about trees offers when the answer is "none of them": the run then stops, and no
connection is made to something it has no tree to say about.
"""


@click.command()
@click.option("--session", default="", help="start here (default: last interactive session in this workspace, or main)")
@click.option(
    "--workspace",
    "workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=(
        "Use this directory (default: current directory). With --connect, use the nearest served workspace "
        "or follow the member pointer. If neither applies, interactive runs prompt and piped runs require "
        "--workspace. Use --workspace . to open the current directory."
    ),
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=f"the file to read settings from; {config.CONFIG_FILE} in the user's configuration directory by default",
)
@click.option("--no-color", "no_color", is_flag=True, help="write plain text, with no color")
@click.option("--no-diff", "no_diff", is_flag=True, help="say what a call changed, without the difference itself")
@click.option(
    "--serve",
    "serve_at",
    type=click.Path(dir_okay=False),
    is_flag=False,
    flag_value="",
    metavar="[ADDRESS]",
    default=None,
    help="serve a kernel at this address, or at this user's own address when no path is given",
)
@click.option(
    "--connect",
    "connect_at",
    type=click.Path(dir_okay=False),
    is_flag=False,
    flag_value="",
    metavar="[ADDRESS]",
    default=None,
    help="talk to the kernel serving at this address, or at this user's own address",
)
@click.option("--yolo", "yolo", is_flag=True, help="answer the light and ordinary questions with a yes")
@click.option(
    "--afk",
    "afk",
    type=click.Choice([one.value for one in AfkMode]),
    is_flag=False,
    flag_value=AfkMode.ON.value,
    default=None,
    help="answer each question as its own silence would have; danger allows the heaviest too",
)
@click.option(
    "-p",
    "--print",
    "once",
    metavar="TEXT",
    default=None,
    help="send one message, wait for its turn, and exit",
)
@click.option(
    "--plugin",
    "plugins_named",
    multiple=True,
    metavar="NAME",
    help="start with this installed plugin; repeatable, and it is not remembered between runs",
)
@click.option(
    "--plugin-file",
    "plugin_files",
    multiple=True,
    metavar="PATH[:NAME]",
    help="start with the declarations this file's `enable` answers; repeatable, and not remembered",
)
@click.option(
    "--debug",
    "debug",
    is_flag=True,
    help=(
        "say more about this run: the traceback behind a failure, what a frontend noticed instead of"
        " drawing, search engines and model requests sent by this process"
    ),
)
# The number is the installed distribution's own, read when the option is given: a constant here would be a
# second copy of it, and the one a person is told has to be the one that was built. Being eager, the answer
# arrives before a file is read or an address is opened, so a build that cannot start still says what it is.
@click.option("--check-mcp", is_flag=True, help="Start each configured MCP server, report its tools and exit.")
@click.version_option(package_name="plyngent")
def main(
    session: str,
    workspace: Path | None,
    config_path: Path | None,
    serve_at: Path | str | None,
    connect_at: Path | str | None,
    plugins_named: tuple[str, ...],
    plugin_files: tuple[str, ...],
    *,
    check_mcp: bool,
    no_color: bool,
    no_diff: bool,
    yolo: bool,
    afk: str | None,
    once: str | None,
    debug: bool,
) -> None:
    """Talk to a kernel over one connection."""
    if check_mcp:
        if serve_at is not None or connect_at is not None or once is not None:
            msg = "Run --check-mcp separately from --serve, --connect and -p"
            raise click.UsageError(msg)
        mcpcheck.check(config_path)
        return
    if serve_at is not None and connect_at is not None:
        msg = "--serve and --connect are two different programs: one listens, the other talks"
        raise click.UsageError(msg)
    if serve_at is not None and once is not None:
        # A daemon has no line to send and nobody to read one: asking for both is a usage error rather
        # than a run that silently does one of them.
        msg = "-p sends one message, and --serve has no conversation to send it in"
        raise click.UsageError(msg)
    if serve_at is not None and workspace is not None:
        # A daemon opens no tree: the ones it serves are the ones a client names, so "work in this
        # directory" is not something it can be told at this end of the connection.
        msg = "--serve opens no tree: the trees it serves are the ones a client names with --workspace"
        raise click.UsageError(msg)
    if connect_at is not None and (plugins_named or plugin_files):
        # A plugin is a component of the kernel, and this shape has no kernel: the one at the far end was
        # started with whatever it was started with, and nothing here can add to it.
        msg = "--connect brings no kernel of its own: a plugin goes in where the kernel is started"
        raise click.UsageError(msg)
    components = _brought(plugins_named, plugin_files, debug=debug)
    # A signal is the stop a keyboard's Ctrl+C is, and ``App.run`` turns it into one — so reaching this
    # is a host or a loop that would not be told, where the signal is the process's own business and what
    # is left to do is an exit code and no traceback.
    try:
        code = asyncio.run(
            run(
                session=session,
                workspace=workspace,
                config_path=config_path,
                no_color=no_color,
                no_diff=no_diff,
                yolo=yolo,
                afk=AfkMode(afk) if afk is not None else None,
                once=once,
                serve_at=serve_at,
                connect_at=connect_at,
                debug=debug,
                components=components,
            )
        )
    except plugins.UnknownPluginError as exc:
        raise click.UsageError(str(exc)) from exc
    except (config.ConfigError, ProfileError, plugins.BrokenPluginError, boot.StartupError) as exc:
        # A file this program will not run with, or a component it needs and cannot bring up, is a sentence
        # and exit code 1: saying it is the command line's job, and how
        # much of it to say is this flag's.
        raise click.ClickException(_explained(exc, debug=debug)) from exc
    except KeyboardInterrupt:
        sys.exit(INTERRUPTED)
    sys.exit(code)


def _brought(named: tuple[str, ...], files: tuple[str, ...], *, debug: bool) -> tuple[Declaration, ...]:
    """The declarations this run's flags name, in the order they were written.

    A name that is not installed and a path that is not a file are answered as usage errors: they are
    mistakes in what somebody typed at this prompt, which is what exit code 2 is for. Nothing installed is
    a plugin at all until a *person* names it here or in the file's ``[plugins]``.
    """
    brought: list[Declaration] = []
    try:
        brought.extend(plugins.installed(named))
        for one in files:
            brought.extend(plugins.from_file(one))
    except plugins.UnknownPluginError as exc:
        raise click.UsageError(str(exc)) from exc
    except plugins.BrokenPluginError as exc:
        raise click.ClickException(_explained(exc, debug=debug)) from exc
    return tuple(brought)


def _explained(exc: Exception, *, debug: bool) -> str:
    """Why this program will not start: the sentence, then what is behind it.

    Two answers in one function because they are one message: without ``--debug`` a cause is named by where
    it happened and what kind of trouble it was — which is enough to go and look — and with it the
    traceback is printed first, because a plugin that raised is somebody's code and the line it raised on
    is the only useful thing about it.

    This is one of the things ``--debug`` does; the others are the client saying what it noticed instead
    of drawing it (:class:`plyngent.cli.app.App`) and the run saying which engines a search would use, and
    all three are the same answer to the same question. The flag is the command line's own and there is no
    variable behind it: a second place to read an environment is a second answer to "why did this run
    differently".
    """
    lines = [str(exc)]
    for where, cause in getattr(exc, "causes", ()):
        if debug:
            traceback.print_exception(cause)
        said = f"{type(cause).__name__}: {cause}"
        lines.append(f"  {where}: {said}" if where else f"  {said}")
    return "\n".join(lines)


async def run(
    *,
    session: str = "",
    workspace: Path | None = None,
    config_path: Path | None = None,
    no_color: bool = False,
    no_diff: bool = False,
    yolo: bool = False,
    afk: AfkMode | None = None,
    once: str | None = None,
    serve_at: Path | str | None = None,
    connect_at: Path | str | None = None,
    debug: bool = False,
    components: tuple[Declaration, ...] = (),
) -> int:
    """Be this program in whichever of its three shapes it was asked for, and answer its exit code.

    It is the body of the command without the command line: the same shapes, the same file read before
    anything starts, and the same policy for this run. Nothing here asks a person anything and nothing
    here exits — a run that will not start travels out as the exception it is, and `main` is what words
    it and picks the code — so a program that brings something of its own starts this one, and copies
    nothing. That program is a launcher, and it is a few lines: what a component may do is what its
    declaration was constructed with, and it is declared where every other one is.

    ``components`` is the one argument the command line has no flag for, because it is code
    setting. ``()`` is the program this tree ships with.
    """
    # A configuration this program wrote in its data directory before the two directories were told apart
    # is moved first: what a person wrote is read by this run, at the path this run would have written to.
    _adopted()
    # Read before anything is started, and before a terminal is taken: a file this program will not run
    # with is a sentence and an exit code.
    settings = await asyncio.to_thread(config.load, config_path, startup=connect_at is None)
    # The client's own file, read in the same breath and for the same reason: its two tables decide how
    # this screen behaves for the whole session, and a word it does not know is a sentence at the start.
    frontend = load_profile(places.config() / PROFILE_FILE)
    # What this client answers by itself is a flag: a policy is about *this* run,
    # while the file says how the program starts.
    policy = Policy(yolo=yolo).with_afk(afk if afk is not None else AfkMode.OFF)
    return await _serve(
        session=session,
        root=workspace,
        settings=settings,
        frontend=frontend,
        no_color=no_color,
        no_diff=no_diff,
        policy=policy,
        serve_at=serve_at,
        connect_at=connect_at,
        once=once,
        debug=debug,
        components=components,
    )


async def _serve(
    *,
    session: str,
    root: Path | None,
    settings: config.Settings,
    frontend: Profile,
    no_color: bool,
    no_diff: bool,
    policy: Policy,
    serve_at: Path | str | None,
    connect_at: Path | str | None,
    once: str | None,
    debug: bool,
    components: tuple[Declaration, ...] = (),
) -> int:
    """Be one of this program's three shapes, and take down whatever it started.

    A run is a kernel with this terminal in front of it, a kernel at an address with nobody in front of
    it, or this terminal in front of a kernel that is already somewhere else — and the three differ in
    nothing but where the connection comes from. Only two of them have a tree before they
    start, and the daemon is not one: it opens no tree and serves the ones its clients name.

    ``-p`` and the three shapes are read before this, so what is left here is the one decision the three
    do not share: where this run's workspace is, which is the directory it was started in unless it was
    told. ``components`` goes to the two shapes that bring a kernel up and stops there: the
    third one is in front of a kernel somebody else started, and what that one declared is its own.
    """
    if connect_at is None:
        _say_engines(settings.web, debug=debug)
    if serve_at is not None:
        return await _serving(settings=settings, endpoint=_address(serve_at), components=components, debug=debug)
    if connect_at is not None:
        return await _connected(
            session=session,
            asked=root,
            at=_address(connect_at),
            no_color=no_color,
            no_diff=no_diff,
            policy=policy,
            notify=frontend.notify,
            thoughts=frontend.thoughts,
            once=once,
            debug=debug,
        )
    # The single run is the one shape whose tree is decided before there is a connection: "I am working
    # here" is what it is, so the directory this process was started in is the answer unless it was told.
    workspace = Path.cwd() if root is None else root
    # What this kernel is was decided by the file, and it is handed over as one value: which routes exist,
    # which of them answers, where skills are looked for, and where the conversation is kept.
    installed = await config.install(workspace, settings, components=components, model=_observed(settings, debug=debug))
    try:
        return await _talk(
            installed.client,
            session=session,
            workspace=workspace,
            no_color=no_color,
            no_diff=no_diff,
            policy=policy,
            notify=frontend.notify,
            thoughts=frontend.thoughts,
            once=once,
            debug=debug,
        )
    finally:
        await installed.close()


async def _connected(
    *,
    session: str,
    asked: Path | None,
    at: Path,
    no_color: bool,
    no_diff: bool,
    policy: Policy,
    notify: Notify,
    thoughts: Thoughts,
    once: str | None,
    debug: bool,
) -> int:
    """Talk to a kernel somebody else is serving, over the one address they named (``--connect``).

    Which tree this connection means is asked *after* the greeting, because the greeting is the only
    list of the trees that kernel has open. The declaration is therefore this function's, and the
    version is still compared before it: a connection that turns out to be another program is a sentence.
    """
    try:
        client = await boot.connect(at, declare=False)
    except boot.NoKernelError as exc:
        raise click.ClickException(str(exc)) from exc
    try:
        tree = _tree_of(asked, said=client.manifest.workspaces, at=at)
        _ = client.bind(Bind(workspace=tree, pings=True, presence=True))
        return await _talk(
            client,
            session=session,
            workspace=Path(tree),
            address=str(at),
            no_color=no_color,
            no_diff=no_diff,
            policy=policy,
            notify=notify,
            thoughts=thoughts,
            once=once,
            debug=debug,
        )
    finally:
        client.close()
        await client.finished()


def _tree_of(asked: Path | None, *, said: tuple[WorkspaceRow, ...], at: Path) -> str:
    """Which tree this connection means when a command names none, or a sentence saying there is none.

    Four answers, in the order they can be *known*. A directory was named, so that is the answer — and
    it is a choice: a tree the kernel has not opened is opened by the ``Open`` this
    run sends first, which is why ``--workspace .`` and no ``--workspace`` are not the same thing.
    Otherwise, if this run is standing in a tree the kernel serves, it is that one, because
    a person already in a tree a kernel is working in has said which tree they mean. Otherwise, if this run
    is standing in a member, the pointer that member carries names the space to open instead, and
    that is the one case where a tree nothing has opened yet is named: a person standing in a member is
    asking for the space that gathered it. Otherwise somebody is asked, and a run with nobody at the
    keyboard refuses instead.
    """
    if asked is not None:
        return str(_resolved(asked))
    standing = _standing(Path.cwd(), said)
    if standing is not None:
        return standing
    gathered = _pointed(Path.cwd())
    if gathered is not None:
        return gathered
    return _picked(said, at=at)


def _pointed(here: Path) -> str | None:
    """The space this run's directory was gathered into, when a pointer says which tree that is.

    A pointer is where a member says which tree gathered it, and it is read here because the greeting
    cannot answer: it is a snapshot of what is already open, and a run started inside a member is the case
    where the space itself has not been opened yet. What the greeting still decides is whether this
    directory is a tree of its own — one it lists is one it answers for, and the pointer is not consulted.

    The path comes back unresolved on purpose: opening it is the ``Open`` this run sends first, the same
    way ``--workspace .`` opens a tree nothing has opened yet. A pointer left behind by a space that
    no longer exists costs one refusal by name, and never a wider reach.
    """
    root = space.root_of(here)
    return None if root is None else str(root.resolve())


def _standing(here: Path, said: tuple[WorkspaceRow, ...]) -> str | None:
    """The tree this run is standing in, when it is standing in one of the kernel's — the nearest one.

    Only the trees this kernel serves count, which is what ``root`` empty says: a member is reached through
    its root and is not an address a client may name, so standing in one is answered by the pointer a
    member carries, one step later.
    """
    nearest: tuple[int, str] | None = None
    found = here.resolve()
    for one in said:
        if one.root:
            continue
        tree = Path(one.path)
        if found != tree and tree not in found.parents:
            continue
        if nearest is None or len(tree.parts) > nearest[0]:
            nearest = (len(tree.parts), one.path)
    return None if nearest is None else nearest[1]


def _picked(said: tuple[WorkspaceRow, ...], *, at: Path) -> str:
    """Ask which tree this run means, or refuse with the list when there is nobody to ask.

    A pipe has no keyboard, and a program that waits for an answer nobody is typing is worse than one
    that says which trees it could have meant: a script that reaches a kernel with several trees must
    name the one it wants, and find out that it has to.
    """
    here = str(_resolved(Path.cwd()))
    roots = [one.path for one in said if not one.root]
    if _plain(sys.stdin):
        listed = ", ".join(roots) if roots else "no tree at all"
        msg = f"{at} serves {listed}, and this run named no tree: say --workspace to pick one"
        raise click.ClickException(msg)
    chosen = click.prompt(
        f"which tree does this run mean at {at}",
        type=click.Choice([here, *roots, _NOTHING]),
        default=_NOTHING,
        show_default=True,
    )
    if chosen == _NOTHING:
        msg = "no tree was chosen, and this run has nothing to work in"
        raise click.ClickException(msg)
    return chosen


def _resolved(asked: Path) -> Path:
    """A directory as a kernel spells it: expanded, and resolved against wherever that lands."""
    return asked.expanduser().resolve()


async def _talk(
    client: KernelLink,
    *,
    session: str,
    workspace: Path,
    address: str = "",
    no_color: bool,
    no_diff: bool,
    policy: Policy,
    notify: Notify,
    thoughts: Thoughts,
    once: str | None = None,
    debug: bool = False,
) -> int:
    """Be this program in front of one connection: the loop, the editor, and the screen.

    ``once`` is the one message a script asked for, and the loop it goes through is the one a person's
    lines go through: ``-p`` differs in when the run says goodbye.

    ``address`` and ``workspace`` are what the reading mark is filed under, and they are the caller's
    because only the caller knows them: a run that reached a kernel at an address files its mark by that
    address and the tree it chose, and a run that *is* the kernel has neither.

    ``notify`` and ``thoughts`` are the two tables of this client's own file, and they are read here because
    this is where a frontend is built: a question nobody answers at the prompt is put where the person may
    be, when this run has a terminal in front of it to have lost them from, and how much of what a model
    thought a screen draws is a fact about the screen in front of the person. ``debug`` is this run's whole
    answer to "say more about yourself", and it goes to the client for the same reason: what there is to
    say is a fact about this frontend.
    """
    catalog = build(client.manifest)
    # A pipe has nobody to ask, and ``-p`` asked for one message and no questions: both are a run that
    # must not wait for an answer, so the model it asks for is the one it remembers or none at all
    # . The same fact decides whether a question can be put anywhere else either: a run with no
    # prompt has no second place to lose the person from.
    interactive = not _plain(sys.stdin) and once is None
    # Nobody is in front of a run that reads a pipe or takes one message: the answers nobody gives have
    # to come from somewhere, and a program that waited for them would wait for ever. So this is where
    # the away policy is installed, and it is this frontend's own decision — the kernel asks and is
    # answered either way, and what it records is that a policy answered.
    markdown = _markdown(reading=sys.stdin, written=sys.stdout)
    screen = _screen(color=_color(asked=no_color, stream=sys.stdout), markdown=markdown)

    tree = places.workspace(workspace)
    last = tree / "last-session"
    if interactive and not session:
        with contextlib.suppress(OSError, UnicodeError):
            session = last.read_text(encoding="utf-8").strip()
    session = session or DEFAULT_SESSION

    def focus(session: str) -> tuple[LineEditor, Path]:
        return _editor(
            session=session,
            catalog=catalog,
            screen=screen,
            history=history_path(session, tree=tree),
            root=workspace,
        ), mark_path(session, address=address, tree=tree)

    editor, mark = focus(session)
    app = App(
        client,
        session=session,
        catalog=catalog,
        editor=editor,
        focus=focus,
        last_session=last if interactive else None,
        directory=lambda update: directory.report(places.cache() / "models.dev", update=update),
        screen=screen,
        workspace=workspace_label(str(workspace)),
        policy=policy if interactive else policy.away(),
        announce=_announcements(notify) if interactive else None,
        color=_color(asked=no_color, stream=sys.stdout),
        markdown=markdown,
        thoughts=thoughts,
        diff=not no_diff,
        mark=mark,
        profile=(places.config() / PROFILE_FILE),
        choosing=True,
        interactive=interactive,
        once=once,
        debug=debug,
    )
    return await app.run()


def _announcements(notify: Notify) -> Announcements | None:
    """Where this client puts a question nobody answered, or ``None`` when it has nowhere to put one.

    The table's third answer is resolved here, where the surface is: a key left out is "whatever this
    build can do", which is a desktop when the extra is installed and nothing at all otherwise. A person
    who wrote ``false`` gets nothing even where the extra is there, and one who wrote ``true`` was already
    told at the file that this install cannot announce.
    """
    if notify.enabled is False or not available():
        return None
    return Announcements(
        surface=Desktop(),
        grace_seconds=notify.grace_seconds,
        min_interval_seconds=notify.min_interval_seconds,
    )


def _address(asked: Path | str) -> Path:
    """The address a run named, or this person's own when it named none.

    ``--serve`` and ``--connect`` take an optional path, and the empty string is click's way of saying
    "the flag was given and no value was": one command per shape, and no run that has to spell out a
    name it does not care about. The default is one address, because a
    kernel is one address however many trees it serves.
    """
    return boot.endpoint_for() if not asked else Path(asked)


def _adopted() -> None:
    """Move a configuration this program wrote in its data directory into the configuration one, and say so.

    Two files and one rule: :func:`plyngent.places.adopted` answers whether there is anything to move, and
    the sentence says where the file went. It goes to the error stream whatever ``--debug`` says, because a
    person who upgrades is the one who has to know that the file they used to edit lives somewhere else now.
    """
    for name in (config.CONFIG_FILE, PROFILE_FILE):
        try:
            then = places.adopted(name)
        except OSError as exc:
            msg = f"{places.data() / name}: {exc}"
            raise click.ClickException(msg) from exc
        if then is not None:
            _ = sys.stderr.write(f"Moved {then} to {places.config() / name}\n")
    _ = sys.stderr.flush()


def _say_engines(web: web.Web, *, debug: bool) -> None:
    """Say which web engines this program has, and whose key each may spend — under ``--debug``.

    A model is told the names of the engines (they are an argument's value domain); this is the other
    reader, and what it needs is what a search will actually do: ``Searching with <engine>: <account> →
    <account>; <engine>`` says the first account that answers pays, and the second engine is asked only if
    no account does.

    It is a remark about how this run is configured and not news about the conversation, so a person who
    asked to be told more is the one it is for: it goes to the error stream, where a program's own remarks
    go, and a run that did not ask says nothing here at all.
    """
    if not debug:
        return
    said = web.notice()
    if not said:
        return
    _ = sys.stderr.write(f"Searching with {said}\n")
    _ = sys.stderr.flush()


def _observed(settings: config.Settings, *, debug: bool) -> Posted | None:
    if debug and settings.routes.routes:
        return Posted(settings.routes, debug=_transport)
    return None


def _transport(event: TransportEvent) -> None:
    status = f" HTTP {event.status}" if event.status else ""
    elapsed = f" {event.elapsed_ns / 1_000_000:.1f} ms" if event.elapsed_ns else ""
    click.echo(
        f"[debug] {event.session!a}:{event.turn} request {event.key[:8]} {event.outcome}{status}{elapsed}", err=True
    )


async def _serving(
    *, debug: bool = False, settings: config.Settings, endpoint: Path, components: tuple[Declaration, ...] = ()
) -> int:
    """Be the kernel at one address, until this program is interrupted (``--serve``).

    Nothing is drawn and nothing is read: a daemon has no terminal in front of it, and the only thing it
    still says is where it is listening — on the error stream, because that is where a program's own
    remarks go. It is listening for clients that will each name the trees they mean, so the
    one thing it cannot say is which tree it is working in. ``components`` is a launcher's, and a
    daemon declares them like any other program does.
    """
    try:
        daemon = await config.serve(
            settings, endpoint=endpoint, components=components, model=_observed(settings, debug=debug)
        )
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    _ = sys.stderr.write(f"Serving at {endpoint}, for as long as this program runs\n")
    _ = sys.stderr.flush()
    try:
        _ = await asyncio.wait(
            [asyncio.create_task(daemon.running()), _interrupted()], return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        await daemon.stop()
    return 0


def _interrupted() -> asyncio.Future[None]:
    """Wait for Ctrl+C, which is how a server is asked to stop.

    A daemon differs from a frontend here, and the difference is not a preference: it has no keyboard in
    front of it, no prompt to interrupt and no line to stop, so signalling it *is* how its supervisor asks
    it to come down. What the signal becomes is one event the daemon can be shut down around, so a
    program ends in the order things depend on, and no loop is torn down under live connections.
    """
    stopping: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
        asyncio.get_running_loop().add_signal_handler(signal.SIGINT, stopping.set_result, None)
    return stopping


def _editor(
    *,
    session: str,
    catalog: Catalog,
    screen: Terminal | None = None,
    stream: TextIO | None = None,
    history: Path | None = None,
    root: Path | None = None,
) -> LineEditor:
    """Who owns the cursor: the terminal's prompt, or the plain lane over whatever is really there.

    A pipe is not a terminal, and a program that tries to draw a prompt on one is either guessing or
    hanging — so the stream itself decides, and ``PLYNGENT_PLAIN`` overrides that for the case the
    stream cannot answer (a daemon whose standard input happens to be a terminal). ``stream`` is a
    parameter so the choice can be tested without a terminal, and
    ``history`` is where the prompt remembers the session's lines between runs — a terminal's own
    convenience, so the plain lane is handed nothing.

    ``screen`` is the one application this run draws on, and the terminal lane hands it over,
    growing no second one: the prompt is a row of the same screen the answer is drawn on, and asking a
    terminal where its cursor is can only be heard by the application that reads it.
    """
    reading = sys.stdin if stream is None else stream
    if _plain(reading):
        return PlainEditor(session=session, stream=reading, err=sys.stderr)
    return PromptEditor(session=session, screen=screen, catalog=catalog, history=history, root=root)


def _screen(*, color: bool, markdown: bool) -> Terminal:
    """The one application this run draws on, or one that has no cursor to draw with.

    A run with a keyboard in front of it owns its terminal: one application holds it for the whole run,
    draws the answer as it grows, the line being typed, and the list a question is put as. A run reading a
    pipe has none of the three, and :class:`~plyngent.cli.terminal.Terminal` is then a value with two
    streams in it and nothing to draw on.
    """
    keys = None if _plain(sys.stdin) else create_input(sys.stdin)
    return Terminal(sys.stdout, sys.stderr, color=color, markdown=markdown, keys=keys)


def _plain(stream: TextIO) -> bool:
    """Whether lines are read without a prompt: a pipe, a redirected file, or ``PLYNGENT_PLAIN``."""
    return _plainly_asked() or not stream.isatty()


def _markdown(*, reading: TextIO, written: TextIO) -> bool:
    """Whether an answer is laid out as the markdown it is, and grown in place while it arrives.

    Two facts, and both are about the streams: the lane must be a terminal
    on both sides — an answer wrapped for a width nobody asked for is a different answer, and the rows a
    window takes back are cursor movements, which in a file are mojibake. So the plain lane's text stays
    exactly what the model wrote, byte for byte.
    """
    return not _plain(reading) and written.isatty()


def _plainly_asked() -> bool:
    """Whether this run was told to read its lines plainly, whatever the stream is."""
    return os.environ.get(PLAIN) not in {None, "", "0"}


def _color(*, asked: bool, stream: TextIO) -> bool:
    """Whether lines are painted: a terminal we may write to, and nobody saying no.

    Three ways to say no, and they are one answer: the flag for this run, ``NO_COLOR`` for this person,
    and a stream that is not a terminal — a fact about this run, since an escape code
    written into a file is mojibake. ``NO_COLOR`` is the terminal's own convention, and no
    setting of this program's, which is why it is read here beside the stream it is about
    file's loader.
    """
    if asked or not stream.isatty():
        return False
    return not os.environ.get(NO_COLOR)


if __name__ == "__main__":
    main()
