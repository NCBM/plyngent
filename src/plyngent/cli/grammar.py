"""What a typed line means: plain text is a message, and a slash word is a command.

The words are written here the way every other click command in this program is: a function with its
options declared above it, and a body that returns the message to send. No parser is derived from a
schema. The wire's messages are finer than a line — ``set-model`` sets, a read lists, an endpoint's own
table is a third message — so a word chooses between them, and the choice is the body of a function
and no row in a table is what it becomes.

Two lists stay, and neither of them converts anything:

* :data:`WITHHELD` — the manifest's tags this client has no word of its own for, each with the sentence to
  give instead;
* :data:`ALIASES` — a second spelling for a word, never a second word for a command.

A word *is* the function that turns a line into a message: `open` is one flat command, and `model` is one
function with a `list` and a `use` in it. Which words exist is therefore read off the functions, and the
only thing that has to agree with the manifest is the tag each one sends — which is what
``tests/test_structure.py`` holds, and what a test comparing every command's fields to that word's options
keeps from drifting when a message grows a field.

A tag is what a frontend sends and a word is what a person types: a Web UI's button is a third spelling of
the same message, and no client's word is the protocol's own name for it.

A line is split the way a shell splits one (``shlex``), because an argument is a value and a value may
contain a space: ``/ungrant path "my notes.md"`` is one path. An argument the person wrote as
``""`` is the empty string and stays one — dropping it would turn "say nothing here" into "say nothing
at all", which click reads as a missing option.

``/submit`` is the exception that proves the rule: it exists so a message can be composed in the
human's editor, which is the one thing a single line cannot do. It takes no arguments; the text comes
from the editor and the session is the one in focus.

Four words send nothing at all, because what they change is *here*: ``/travel`` moves where this frontend
stands in the forest, and ``/afk``, ``/yolo`` and ``/plan`` say what this run does about questions. None
is a fact the kernel keeps, so none is a request. Everything else on a line is either a command from the
manifest or a read.
"""

from __future__ import annotations

import os
import shlex
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast, final, override

import click
import msgspec
from prompt_toolkit.completion import CompleteEvent, Completer, Completion

from plyngent.cli.policy import AfkMode, YoloMode
from plyngent.wire.command import (
    AnyCommand,
    Cancel,
    Close,
    CloseWorkspace,
    Command,
    Compact,
    Delete,
    Export,
    Goal,
    Inherit,
    ListSessions,
    Open,
    PersistModels,
    Plan,
    Rename,
    Resume,
    Retry,
    Rollback,
    SetModel,
    SetRoute,
    Space,
    Submit,
    Ungrant,
)
from plyngent.wire.event import GoalMode, PlanMode, SpaceVerb, TurnKind
from plyngent.wire.query import (
    AnyQuery,
    Grants,
    Listed,
    Models,
    Plugins,
    Routes,
    Servers,
    Skills,
    Trajectory,
    Turns,
    Versions,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    from prompt_toolkit.document import Document

    from plyngent.cli.known import Live
    from plyngent.wire.manifest import KernelManifest

ALIASES: dict[str, str] = {}

WITHHELD: dict[str, str] = {
    "offer": "its one argument is a list of objects, which no line can carry",
}
"""The manifest's tags this client has no word of its own for, and the sentence a person reads instead.

Two things are true of a tag here: another frontend may still send it, and this line reaches some of them
as one shape of a word — ``set-model`` is ``/model use`` and ``persist-models`` is ``/model list
--persist``. ``/help`` prints the tag without a slash in front, because a tag is not a word.
"""

MODELS = "model"
"""The word that says which model answers, in three shapes: what this conversation asks for, every id its
route offers, and a new choice. One word because they are one question, and no alias for it, since
:data:`ROUTED` is the *route's* own word.
"""

ROUTED = "route"
"""The word for the endpoint a conversation asks, in the two shapes a setting's word has: no argument
reads it, one argument changes it. A noun, because a command is a thing a
person names and not a phrase they utter.
"""

COMPOSED = "submit"
"""The one word whose text is written in an editor, and never on the line."""

TRAVELLED = "travel"
"""The word that moves where this client stands in the forest. Which branch a frontend is reading is the
frontend's own state, so there is nothing to ask the kernel — the entry becomes the next message's
``begin_after``, and the kernel validates it when that message arrives.
"""

AFK = "afk"
"""The word that says who answers this run's questions while nobody is at the terminal. It sends
nothing: what it changes is a fact about this frontend, and the kernel asks and is answered either way.
"""

YOLO = "yolo"
"""The word that says this run answers the light and ordinary questions with a yes. It sends nothing,
like its neighbour: what it changes is a fact about this frontend, and the kernel asks and is answered
either way.
"""

HELP = "help"
"""The word that asks what the words are. It is the adapter's, like the two above: the manifest lists the
commands, and the sentence about them is this client's. It is the one word that is not a command, because
its argument is the catalog itself.
"""

SLASH = "/"
"""How a slash line is spelled."""

MENTION = "@"
"""The character a line may put before a file name to point the model at it. It stays in the text as
typed: the model reads ``@src/x.py`` and decides what to do with it, so this client resolves nothing
and checks nothing — completion offers the names the tree holds, and a name that is not there is left
as the word somebody wrote.
"""

ASIDE = "btw"
"""The word that asks something beside the conversation. Its text goes as a ``Submit`` of the aside
kind: the kernel runs that turn with the tools that write nothing, and leaves its rows out of the
model's history until somebody keeps them.
"""

PAIR_LENGTH = 2
"""How many entries an option that stands for a tuple takes, when the schema fixes its length."""

type Speaks = Callable[[str, Catalog, str], Intent]
"""What a word does with the rest of a line: the shapes it knows, and the message each one sends.

A function, because the two ends are not in step: a line says one thing a person wants, and the wire has a
message per act — ``set-model`` sets, a read lists, the endpoint's own list is another read, and writing the
table back is a third. A plan reads the rest of the line and chooses; a word that sent nothing, or sent two
messages, would still be a plan.
"""


@dataclass(frozen=True)
class Word:
    """One thing this client spells: the click command behind it, and the tag it sends.

    A word *is* a click command, and nothing about one is declared twice: its ``--help``, its usage line, the
    completion of its arguments and its refusal of a line it cannot parse all come from the command that
    parses it. ``tag`` is the one thing click cannot hold — the wire's own name for what the word sends,
    which the listing prints — and it is empty for a word that sends nothing at all.
    """

    command: click.Command
    tag: str = ""
    plan: Speaks = field(init=False, repr=False, compare=False)
    """What this word does with the rest of the line, read off the command (:func:`_run`)."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "plan", _run(self.command))

    @property
    def usage(self) -> str:
        """What may follow the word, as the listing spells it, read off the command's own parameters."""
        return _usage(self.command)

    @property
    def summary(self) -> str:
        """The one line the listing shows: the first line of what the command says about itself.

        The docstring is the command's own account and may be several paragraphs — ``/x --help`` is where a
        person reads all of it — while the listing is one line per word and cannot hold more.
        """
        said = (self.command.help or "").strip()
        return said.splitlines()[0] if said else ""


@dataclass(frozen=True)
class Catalog:
    """The words this client can spell, and the tags it honestly cannot.

    ``words`` is the vocabulary, and each word carries its own plan: "what does this send" is a call and not
    a lookup, so one word may compose several messages and two words may send the same one. ``withheld`` is
    not a list of bugs — a message may be reached as a shape of a word, or carry an argument a line cannot
    hold — and saying which beats a parser that silently drops a field.
    """

    words: dict[str, Word] = field(default_factory=dict)
    withheld: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=lambda: dict(ALIASES))

    def word(self, said: str) -> Word | None:
        """The word as it was typed, or ``None`` when this client has no word like that.

        An alias is the same word under another spelling. A tag is not a word: nothing here falls back to
        the protocol's own name for a command.
        """
        return self.words.get(said) or self.words.get(self.aliases.get(said, ""))


@dataclass(frozen=True)
class Runs:
    """A command ready to send, spelled out in full."""

    command: AnyCommand


@dataclass(frozen=True)
class Composes:
    """A message to write in an editor and then send as a ``Submit`` to this session."""

    session: str


@dataclass(frozen=True)
class Directory:
    update: bool


@dataclass(frozen=True)
class Help:
    """What to show when nothing is done."""

    text: str


@dataclass(frozen=True)
class Wrong:
    """A line this client cannot make sense of, and what to say about it."""

    text: str


@dataclass(frozen=True)
class Reads:
    """A question to put to the kernel, whose answer this client prints and does not forward.

    It is not a ``Runs``: a command changes the world and its outcome arrives as an event, while a read
    asks for a value and gets it back on the lane that promised one.

    ``brief`` is how much of the answer to print, and it is this client's business: ``/model`` asks for
    the same table ``/model list`` does and says one line of it.
    """

    query: AnyQuery
    brief: bool = False


@dataclass(frozen=True)
class Travels:
    """A place in the forest to stand at from now on: what the next message will continue.

    It is not a ``Runs`` either, and for the opposite reason to a read: nothing is sent at all. The
    kernel keeps no "current branch", so where this frontend is looking is this frontend's business.
    """

    entry: str


@dataclass(frozen=True)
class Answers:
    """Who answers this run's questions from now on, or a question about which one it is.

    The third thing a line can do that sends nothing, and for a reason of its own: the policy lives in
    this frontend, and only a frontend answers a question. ``mode`` empty is the question, like every
    switch, so the same word says where it stands and moves it.
    """

    mode: AfkMode | None = None


@dataclass(frozen=True)
class Yolos:
    """Whether the light and ordinary questions are answered with a yes from now on, or as it stands.

    The fourth thing a line can do that sends nothing, for the reason ``Answers`` is the third: the yolo
    switch is this frontend's, and the kernel never hears which way it is set. ``mode`` empty is the
    question, so ``/yolo`` says where it stands and ``/yolo on`` moves it.
    """

    mode: YoloMode | None = None


type Intent = Runs | Composes | Reads | Travels | Answers | Yolos | Directory | Help | Wrong
"""What one line came to. Eight outcomes, eight different things for the loop to do."""


def build(manifest: KernelManifest) -> Catalog:
    """The vocabulary: the words written in this module, and the manifest's tags this client has no word for.

    Nothing is derived from the manifest — a word is a click command written here — so all this answers is
    the other question: which tags a client of its own may send that this line cannot spell. ``set-model``
    and ``persist-models`` are shapes of ``/model``, and a tag nothing here names says so.
    """
    tagged = {spec.name for spec in manifest.commands}
    withheld = {tag: why for tag, why in WITHHELD.items() if tag in tagged}
    for tag in tagged - {word.tag for word in WORDS.values() if word.tag} - set(withheld):
        withheld[tag] = "this client has no word for it"
    return Catalog(words=dict(WORDS), withheld=withheld)


def decode(line: str, catalog: Catalog, *, session: str) -> Intent:
    """What this line came to: a command to send, an editor to open, or something to say."""
    if not line.startswith(SLASH):
        return Runs(command=Submit(session=session, text=line))
    return _slash(line[len(SLASH) :], catalog, session=session)


def word_help(catalog: Catalog, word: str) -> str:
    """One word's own help, as the word itself answers it (``/open --help``).

    Click's own rendering of the command the word is, so the text and the parser cannot disagree: the usage
    line, the options, the values a ``Choice`` takes and the sentence the command says about itself are all
    read off the one declaration.

    A word that is not this client's is a sentence, and never an exception: a person typed it on the other
    end. A tag is not a word, so ``/set-model --help`` says there is no such word here.
    """
    found = catalog.word(word)
    if found is None:
        return f"no command {SLASH}{word} here"
    return _help_of(found.command, word)


def help_text(catalog: Catalog) -> str:
    """The listing: every word this client can spell, and the sentence that says what it is for."""
    spelled = [
        (f"{SLASH}{word}{f' {found.usage}' if found.usage else ''}", found.summary)
        for word, found in catalog.words.items()
    ]
    width = max((len(usage) for usage, _ in spelled), default=0) + 2
    lines = ["Commands you can type:", *(f" {usage:<{width}}{summary}" for usage, summary in spelled)]
    if catalog.aliases:
        lines.append(
            "The same commands, shorter: "
            + ", ".join(f"{SLASH}{word} = {SLASH}{tag}" for word, tag in catalog.aliases.items())
        )
    if catalog.withheld:
        # No slash in front of these: they are the manifest's names, and this client has no word for them.
        refused = "; ".join(f"{tag} ({why})" for tag, why in catalog.withheld.items())
        lines.append(f"No word here for {refused}")
    lines.append("Anything else you type is a message")
    lines.append(
        "A message said while a turn is running waits for that turn to end; Ctrl+T says the line to the "
        "turn that is running instead, and Ctrl+C stops it"
    )
    return "\n".join(lines)


def _slash(text: str, catalog: Catalog, *, session: str) -> Intent:
    """A line that begins with the slash: a word, then the arguments it was given.

    One lookup and one call. The word decides what its arguments mean, because that is what a word is here:
    a function that reads the rest of the line and returns the message, or the question, or the sentence
    saying what went wrong.
    """
    said, _, rest = text.partition(" ")
    if not said or said == HELP:
        return _asking_help(said, rest, catalog)
    found = catalog.word(said)
    if found is None:
        return Wrong(text=f"no command {SLASH}{said} here; {SLASH}help lists the ones there are")
    return found.plan(rest, catalog, session)


def _asking_help(said: str, rest: str, catalog: Catalog) -> Intent:
    """The listing — or a sentence saying that a word describes itself, and how to ask that word.

    A bare slash asks what the word for asking does, so both are the same answer. A word after it used to
    be answered here too, and that was two answers to one question: the word's own text is the one that
    cannot go stale, because it is rendered from the options that word parses its line with.
    """
    asked = rest.strip().split(" ")[0].lstrip(SLASH) if rest.strip() else ""
    if said and asked:
        # The example is the word they asked about when this client has it, so the sentence points at the
        # line that would actually answer them.
        example = asked if catalog.word(asked) is not None else "open"
        return Wrong(text=f"{SLASH}{HELP} takes no argument; a word describes itself, as {SLASH}{example} --help")
    return Help(text=help_text(catalog))


@dataclass(frozen=True, slots=True)
class _Typed:
    """What a callback may need to know about the line it answers and no parameter of it carries.

    ``session`` is the conversation the line was typed in and ``catalog`` is the vocabulary it was typed
    at: the two facts click cannot have, handed over as its context object so a callback asks for them the
    way click asks for anything else (:func:`click.pass_obj`).
    """

    session: str
    catalog: Catalog


def _words(rest: str) -> list[str]:
    """One line's arguments, split the way a shell splits one.

    A backslash is a path character on Windows rather than an escape, so a typed path keeps its
    separators instead of losing them to shlex's own quoting rules.
    """
    return shlex.split(rest.replace("\\", "\\\\") if os.name == "nt" else rest)


def _parsed(command: click.Command, rest: str, typed: _Typed) -> click.Context | Intent:
    """One command's context, or the answer to a line that asked for help or could not be read at all.

    The one place a line reaches click, so every word refuses a line the same way and describes itself the
    same way. A word with shapes is a :class:`click.Group`, and what comes back is the context of the shape
    the line names — the group's own when it names none, because ``/model`` on its own is a shape too.

    ``--help`` is read here and never by click, which would print it: what a person sees is a row of the
    screen the answer is drawn on, and a text produced for a stream would be a second place to read. It asks
    about the shape the line names, so ``/model list --help`` describes that shape.
    """
    name = command.name or ""
    try:
        args = _words(rest)
    except ValueError as exc:
        return Wrong(text=f"{SLASH}{name}: {exc}")
    shape = _named_shape(command, args)
    if "--help" in args or "-h" in args:
        spelled = f"{name} {shape.name}" if shape is not None else name
        return Help(text=_help_of(shape or command, spelled))
    try:
        return _context_for(command, shape, args, name, typed)
    except click.UsageError as exc:
        return Wrong(text=exc.format_message())
    except click.exceptions.Exit:
        return Wrong(text=f"{SLASH}{name} did not understand that line; try {SLASH}help")


def _named_shape(command: click.Command, args: Sequence[str]) -> click.Command | None:
    """The shape of a group that a line names before it says anything else, when it names one."""
    if not isinstance(command, click.Group) or not args or args[0].startswith("-"):
        return None
    return command.get_command(click.Context(command), args[0])


def _context_for(
    command: click.Command,
    shape: click.Command | None,
    args: Sequence[str],
    name: str,
    typed: _Typed,
) -> click.Context:
    """The context of what this line reaches: the shape a group names, or the word itself.

    A line that names no shape is the group's own, because ``/model`` on its own is a shape too. When one
    shape is split off the group's own ``make_context`` never sees it, which is why nothing here reads the
    tokens click left unparsed.
    """
    if shape is None:
        return command.make_context(name, list(args), parent=None, obj=typed)
    return shape.make_context(f"{name} {shape.name}", list(args[1:]), parent=None, obj=typed)


_INTENTS = (Runs, Composes, Reads, Travels, Answers, Yolos, Directory, Help, Wrong)
"""Every shape a line can come to, as classes: :data:`Intent` is a type alias, and a check needs the values.

``tests/cli/test_grammar.py`` holds this tuple to the alias, so a shape added to one and not the other is a
test that fails. A message a word returns is one nobody can carry.
"""


def _made(made: object, session: str) -> Intent:
    """What one callback returned, with this conversation filled in where the line did not name one.

    A message and a compose both carry a session and may leave it empty — "the one I am typing in" — and
    nothing else a word answers with does: a read names the conversation in its query, a switch is this
    frontend's, and where this client stands is its own business.
    """
    if isinstance(made, Command):
        sent = made if made.session else msgspec.structs.replace(made, session=session)
        return Runs(command=cast("AnyCommand", sent))
    if isinstance(made, Composes):
        return made if made.session else Composes(session=session)
    if isinstance(made, _INTENTS):
        return made
    msg = f"a word returned {type(made).__name__}, which is not something a line can come to"
    raise TypeError(msg)


def _run(command: click.Command) -> Speaks:
    """One command's plan, and the only one there is: click parses the line, whatever the word answers with.

    A message, a read, a place to stand, a switch of this frontend or a draft for an editor — the shape of
    the answer is the callback's business, and the callback is the only place that knows which fields it
    has. What is here is the one thing every word does the same: read the line through click, and fill in
    the conversation it was typed in (:func:`_made`).
    """

    def plan(rest: str, catalog: Catalog, session: str) -> Intent:
        context = _parsed(command, rest, _Typed(session=session, catalog=catalog))
        if not isinstance(context, click.Context):
            return context
        call = context.command.callback
        if call is None:  # pragma: no cover — every word here has one
            return Wrong(text=f"{SLASH}{command.name or ''} has nothing to send")
        try:
            return _made(context.invoke(call, **context.params), session)
        except click.UsageError as exc:
            return Wrong(text=exc.format_message())

    return plan


def _help_of(command: click.Command, word: str) -> str:
    """One command's own help, rendered by click from the options it was declared with."""
    return command.get_help(click.Context(command, info_name=word))


def _taken(command: click.Command, tail: str, live: Live | None = None) -> Iterator[Completion]:
    """What one command's half-typed argument may still become.

    Three shapes, read off the same click command the parser uses: the value of an option that takes one
    (``/new --inherit ``), the name of an option (``/new --ses``), and the value of the positional being
    typed (``/goal o``). A value comes from the parameter itself — a ``click.Choice`` lists its own, and a
    parameter declared with :func:`_named` answers out of *live* — so a command that gains a value gains a
    completion, and no list is kept in two places.

    A word with shapes is a :class:`click.Group`, so the first word typed after it is a shape and everything
    after that is that shape's own argument: the same three questions, asked one command further down.
    """
    typing = "" if tail.endswith(" ") else tail.rsplit(maxsplit=1)[-1] if tail else ""
    settled = tail[: len(tail) - len(typing)].split()
    yield from _after(command, settled, typing, live)


def _after(
    command: click.Command,
    settled: Sequence[str],
    typing: str,
    live: Live | None = None,
) -> Iterator[Completion]:
    """What may come next, given the words already settled and the one being typed."""
    ctx = click.Context(command)
    if isinstance(command, click.Group):
        yield from _under(command, ctx, settled, typing, live)
        return
    params = list(command.get_params(ctx))
    inline, _, part = typing.partition("=")
    if part and inline.startswith("-"):
        wanted = _option_named(params, inline)
        if wanted is not None:
            yield from _values(wanted, ctx, part, live=live, width=len(part))
        return
    taking = _option_named(params, settled[-1]) if settled else None
    if taking is not None:
        yield from _values(taking, ctx, typing, live=live)
        return
    if typing.startswith("-") or not typing:
        yield from _options(params, typing)
        if typing.startswith("-"):
            return
    flat = 0
    for param in params:
        if isinstance(param, click.Argument):
            if flat == _given(params, settled):
                yield from _values(param, ctx, typing, live=live)
                return
            flat += 1


def _options(params: Sequence[click.Parameter], typing: str) -> Iterator[Completion]:
    """The options of one command that start with what was typed, with what each one does."""
    for param in params:
        if isinstance(param, click.Option):
            for opt in (*param.opts, *param.secondary_opts):
                if opt.startswith(typing):
                    yield Completion(opt, start_position=-len(typing), display_meta=param.help or "")


def _under(
    group: click.Group,
    ctx: click.Context,
    settled: Sequence[str],
    typing: str,
    live: Live | None,
) -> Iterator[Completion]:
    """What a group's line may take next: one of its shapes, and then everything that shape takes.

    The shapes are the group's own subcommands, so the list is click's and each one carries the sentence it
    says about itself.
    """
    if not settled:
        for name in group.list_commands(ctx):
            if name.startswith(typing):
                shape = group.get_command(ctx, name)
                yield Completion(
                    name,
                    start_position=-len(typing),
                    display_meta=shape.get_short_help_str() if shape is not None else "",
                )
        return
    shape = group.get_command(ctx, settled[0])
    if shape is not None:
        yield from _after(shape, settled[1:], typing, live)


def _values(
    param: click.Parameter,
    ctx: click.Context,
    typing: str,
    *,
    live: Live | None = None,
    width: int = 0,
) -> Iterator[Completion]:
    """The values *param* itself says it accepts, filtered by what was typed.

    ``width`` is how much of the line an accepted value replaces, which is the whole of what was typed
    except after an ``=``: there the option's name stays and only the part behind it is swapped.

    A parameter declared with :func:`_named` is answered out of *live* — the names this client last heard
    from the kernel — and one whose list is empty offers nothing at all, because a menu of no options is a
    question with no answer. Everything else is asked of the parameter itself.

    A ``click.Choice`` is offered in name order: its members are an enum's,
    whose order says nothing a person reading a list of them is after.
    """
    found = (
        _from_live(param, typing, live)
        if _live_key(param)
        else [(one.value, one.help) for one in param.shell_complete(ctx, typing)]
    )
    if isinstance(param.type, click.Choice):
        found.sort(key=lambda one: one[0])
    for value, help_text in found:
        yield Completion(value, start_position=-(width or len(typing)), display_meta=help_text or "")


def _from_live(param: click.Parameter, typing: str, live: Live | None) -> list[tuple[str, str]]:
    """The names the kernel last said, for a parameter whose list only the kernel can give."""
    if live is None:
        return []
    return [(name, "") for name in live.get(_live_key(param), ()) if name.startswith(typing)]


def _live_key(param: click.Parameter) -> str:
    """Which list of names *param* wants, or ``""`` when it is not one of those."""
    return str(getattr(param.type, "live", "") or "")


@final
class _Live(click.ParamType[Any]):
    """One kind of live name, as a click parameter type.

    Declared at module level so it is one class with one name, and taking
    the kind in its constructor so two kinds cannot share one.
    """

    name: str = "<name>"

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.live: str = kind

    @override
    def get_metavar(self, param: click.Parameter, ctx: click.Context) -> str:
        """How the value is spelled in help and in the listing: the kind of name it is."""
        del param, ctx
        return f"<{self.live}>"

    @override
    def convert(self, value: object, param: click.Parameter | None, ctx: click.Context | None) -> object:
        """The word as typed: whether it names anything is the kernel's answer, not this line's."""
        del param, ctx
        return value


def _named(kind: str) -> click.ParamType[Any]:
    """A type whose values are names the kernel minted, so nothing but the kernel can list them.

    The same shape as ``click.Choice`` and for the same reason — the value is one of a closed set — with the
    set kept where only it can be current: a list of conversations, models or entries is the kernel's answer
    at the moment it was asked, and a literal in this file would be a copy that goes wrong quietly.
    :class:`plyngent.cli.known.Known` is the copy, refreshed by what the kernel says.
    """
    return _Live(kind)


def _option_named(params: Sequence[click.Parameter], token: str) -> click.Option | None:
    """The option *token* spells, or ``None`` when it is not one of this command's."""
    for param in params:
        if isinstance(param, click.Option) and token in (*param.opts, *param.secondary_opts):
            return param
    return None


def _given(params: Sequence[click.Parameter], settled: Sequence[str]) -> int:
    """How many of the positional arguments the tokens already typed have filled."""
    filled = 0
    eating = False
    for token in settled:
        if eating:
            eating = False
            continue
        option = _option_named(params, token)
        if option is not None:
            eating = not option.is_flag
        elif not token.startswith("-"):
            filled += 1
    return filled


# -- the words, declared -------------------------------------------------------------
#
# One function per word, its options above it, and the message returned from the body. The order here is the
# order ``/help`` lists them in: the commands a person reaches for first, then the rest, then the words that
# read, and the words that send nothing at all.


def _usage(command: click.Command) -> str:
    """What may follow a word, as the listing spells it: its arguments with their own values, then its options.

    Read off the command, so a ``Choice`` argument shows the words it takes and not the name of the
    variable behind it. An argument whose value click already brackets — a ``Choice``, whose metavar is
    ``[off|on]`` because none of them has to be said — is not bracketed twice.
    """
    ctx = click.Context(command)
    if isinstance(command, click.Group):
        shapes = " | ".join(
            f"{name}{f' {_usage(shape)}' if _usage(shape) else ''}"
            for name in command.list_commands(ctx)
            if (shape := command.get_command(ctx, name)) is not None
        )
        return f"[{shapes}]"
    parts: list[str] = []
    for param in command.get_params(ctx):
        if isinstance(param, click.Argument):
            said = param.make_metavar(ctx)
            parts.append(said if said.startswith("[") else f"[{said}]")
        else:
            parts.append(f"[{param.opts[0]}]")
    return " ".join(parts)


def _spoke(given: tuple[str, ...], usage: str) -> tuple[str, str] | None:
    """A pair, from the option a person gave twice, and a complaint when they gave it any other number."""
    if not given:
        return None
    if len(given) != PAIR_LENGTH:
        raise click.UsageError(usage)
    return (given[0], given[1])


@click.command(name="catalog", add_help_option=False)
@click.argument("action", type=click.Choice(["update"]), required=False)
def _directory(*, action: str | None) -> Intent:
    """Inspect the local models.dev cache or update it for the next kernel start."""
    return Directory(update=action == "update")


@click.command(name="switch", add_help_option=False)
@click.argument("session", type=_named("session"))
def _switch(*, session: str) -> Command:
    """Continue a listed session in this terminal."""
    return Open(session=session, existing=True)


_SEED_USAGE = "Use --seed-from SESSION [--seed-from ENTRY] (default: latest)"
_REPLACES_USAGE = "Use --replaces FIRST --replaces LAST"


@click.command(name="new", add_help_option=False)
@click.argument("name", required=False)
@click.option("--inherit", type=click.Choice([one.value for one in Inherit]), default=None)
@click.option("--seed-from", type=_named("session"), multiple=True, help=_SEED_USAGE)
@click.option("--session", type=_named("session"), default="", help="open in the background")
def _new(*, name: str | None, inherit: str | None, seed_from: tuple[str, ...], session: str) -> Command:
    """Start an empty session here with an optional name."""
    if session or seed_from or inherit:
        if name is not None:
            msg = "Use a name alone for a fresh conversation"
            raise click.UsageError(msg)
        return _background(inherit, seed_from, session)
    return Open(session=name or f"chat-{uuid.uuid4().hex}", existing=False)


@click.command(name="open", add_help_option=False)
@click.option("--inherit", type=click.Choice([one.value for one in Inherit]), default=None)
@click.option("--seed-from", "seed_from", type=_named("session"), multiple=True, help=_SEED_USAGE)
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _open(*, inherit: str | None, seed_from: tuple[str, ...], session: str) -> Command:
    """Start a conversation, or copy another one's text into it."""
    return _background(inherit, seed_from, session)


def _background(inherit: str | None, seed_from: tuple[str, ...], session: str) -> Command:
    if len(seed_from) == 1:
        seed_from = (*seed_from, "latest")
    return Open(
        session=session, seed_from=_spoke(seed_from, _SEED_USAGE), inherit=Inherit(inherit) if inherit else Inherit.NONE
    )


@click.command(name="close", add_help_option=False)
@click.argument("session", type=_named("session"), required=False, default="")
def _close(*, session: str) -> Command:
    """Stop serving a conversation. Its entries stay on disk."""
    return Close(session=session)


@click.command(name="retry", add_help_option=False)
@click.option("--begin-after", "begin_after", type=_named("entry"), default="")
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _retry(*, begin_after: str, session: str) -> Command:
    """Ask the model again from the end of the chain, without repeating anything already done."""
    return Retry(session=session, begin_after=begin_after or None)


@click.command(name="cancel", add_help_option=False)
@click.argument("session", type=_named("session"), required=False, default="")
def _cancel(*, session: str) -> Command:
    """Stop one piece of work, or everything this conversation is doing."""
    return Cancel(session=session)


@click.command(name="goal", add_help_option=False)
@click.argument("mode", type=click.Choice([one.value for one in GoalMode]), required=False)
@click.option("--depth", type=click.IntRange(min=0), default=None)
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _goal(*, mode: str | None, depth: int | None, session: str) -> Command:
    """Keep a conversation going while its plan is unfinished — or ask where it stands."""
    return Goal(session=session, mode=GoalMode(mode) if mode else None, depth=depth)


@click.command(name="plan", add_help_option=False)
@click.argument("mode", type=click.Choice([one.value for one in PlanMode]), required=False)
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _plan(*, mode: str | None, session: str) -> Command:
    """Ask whether a write waits for a person here, or say that it does — or that it does not."""
    return Plan(session=session, mode=PlanMode(mode) if mode else None)


@click.command(name="compact", add_help_option=False)
@click.option("--begin-after", "begin_after", type=_named("entry"), default="")
@click.option("--replaces", type=str, multiple=True, help=_REPLACES_USAGE)
@click.option("--text", type=str, default="")
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _compact(*, begin_after: str, replaces: tuple[str, ...], text: str, session: str) -> Command:
    """Write a summary into the conversation. Later turns continue from it."""
    return Compact(
        session=session, begin_after=begin_after or None, replaces=_spoke(replaces, _REPLACES_USAGE), text=text
    )


@click.command(name="resume", add_help_option=False)
@click.option("--store", type=str, default="")
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _resume(*, store: str, session: str) -> Command:
    """Reattach this conversation to one kept in a store."""
    return Resume(session=session, store=store)


@click.command(name="sessions", add_help_option=False)
def _sessions() -> Command:
    """List the conversations this journal holds."""
    return ListSessions()


@click.command(name="export", add_help_option=False)
@click.option("--begin-after", "begin_after", type=_named("entry"), default="")
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _export(*, begin_after: str, session: str) -> Command:
    """Keep a conversation as a document you can read back."""
    return Export(session=session, begin_after=begin_after or None)


@click.command(name="rollback", add_help_option=False)
@click.option("--version", type=str, default="")
@click.option("--paths", type=str, multiple=True, help="this option may be given more than once")
@click.option("--force", is_flag=True, help="put it back even though somebody has written over it since")
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _rollback(*, version: str, paths: tuple[str, ...], force: bool, session: str) -> Command:
    """Put the workspace back to an earlier version. The putting-back is a version of its own."""
    return Rollback(session=session, version=version, paths=paths, force=force)


@click.group(name="ungrant", add_help_option=False)
def _ungrant() -> None:
    """Revoke a path grant or a file or program decision from /grants."""


@_ungrant.command(name="path", add_help_option=False)
@click.argument("path")
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _ungrant_path(*, path: str, session: str) -> Command:
    """Revoke access to a path."""
    return Ungrant(session=session, path=path)


@_ungrant.command(name="decision", add_help_option=False)
@click.argument("decision")
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _ungrant_decision(*, decision: str, session: str) -> Command:
    """Revoke a file or program decision by its identifier."""
    return Ungrant(session=session, path="", decision=decision)


@click.command(name="rename", add_help_option=False)
@click.option("--name", type=str, default="")
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _rename(*, name: str, session: str) -> Command:
    """Give this conversation a name a person can read, or take its name away with an empty one."""
    return Rename(session=session, name=name)


@click.command(name="delete", add_help_option=False)
@click.argument("session", type=_named("session"), required=False, default="")
def _delete(*, session: str) -> Command:
    """Take this conversation out of the list, keeping everything it said."""
    return Delete(session=session)


@click.command(name="space", add_help_option=False)
@click.argument("verb", type=click.Choice([one.value for one in SpaceVerb]), required=False)
@click.option("--path", type=str, default="")
@click.option("--label", type=str, default="")
@click.option("--session", type=_named("session"), default="", help="the conversation to act on")
def _space(*, verb: str, path: str, label: str, session: str) -> Command:
    """Gather another tree into this one's space, take one out, or ask which trees it reaches."""
    return Space(session=session, verb=SpaceVerb(verb or SpaceVerb.LIST), path=path, label=label)


@click.command(name="unserve", add_help_option=False)
@click.argument("session", type=_named("session"), required=False, default="")
def _unserve(*, session: str) -> Command:
    """Close one workspace, and every conversation open in it. Its history stays on disk."""
    return CloseWorkspace(session=session)


# The words that answer with something other than a message of their own: a read, a place to stand, a
# switch of this frontend, or a draft for an editor. They are click commands like the rest, so a line reaches
# them the same way, and what one of them needs beyond its own parameters — the conversation the line was
# typed in, the vocabulary it was typed at — arrives as click's context object (:class:`_Typed`).


@click.command(name="grants", add_help_option=False)
@click.argument("session", type=_named("session"), required=False, default="")
@click.pass_obj
def _grants(at: _Typed, *, session: str) -> Intent:
    """List external path grants and active file and program decisions."""
    return Reads(query=Grants(session=session or at.session))


@click.command(name="versions", add_help_option=False)
@click.argument("action", type=click.Choice(["log", "show", "read", "diff", "preview", "status"]), default="log")
@click.argument("version", required=False, default="")
@click.option("--older", default="")
@click.option("--path", default="")
@click.option("--limit", type=click.IntRange(1, 100), default=20)
@click.pass_obj
def _versions(at: _Typed, **fields: Any) -> Intent:
    """Browse workspace history. Preview checks a rollback without writing."""
    return Reads(query=Versions(session=at.session, **fields))


@click.command(name="history", add_help_option=False)
@click.argument("session", type=_named("session"), required=False, default="")
@click.pass_obj
def _history(at: _Typed, *, session: str) -> Intent:
    """Every row of one conversation, in the order it was written."""
    return Reads(query=Trajectory(session=session or at.session))


@click.command(name="mcp", add_help_option=False)
@click.pass_obj
def _mcp(at: _Typed) -> Intent:
    """List the servers this program can ask, and what each one is doing."""
    return Reads(query=Servers(session=at.session))


@click.command(name="plugins", add_help_option=False)
def _plugins() -> Intent:
    """What this program was started with, as the plugins it was told about."""
    return Reads(query=Plugins())


@click.command(name="running", add_help_option=False)
@click.argument("session", type=_named("session"), required=False, default="")
@click.pass_obj
def _running(at: _Typed, *, session: str) -> Intent:
    """Which turns of one conversation are still running, right now."""
    return Reads(query=Turns(session=session or at.session))


@click.command(name="skills", add_help_option=False)
def _skills() -> Intent:
    """Which skills this host can see, and which of them it had to skip."""
    return Reads(query=Skills())


@click.command(name=ROUTED, add_help_option=False)
@click.argument("route", type=_named("route"), required=False)
@click.pass_obj
def _routed(at: _Typed, *, route: str | None) -> Intent:
    """Say which endpoint answers this conversation, or point it at another one.

    No argument asks which endpoints this program has and which one this conversation is asking — a question
    about the process, so it is a read of its own: a route that describes no model still has a name, and
    "where am I" is answered before any id exists. One argument points the conversation somewhere else;
    whether the name exists is the kernel's to answer, since it holds the table.
    """
    if route is None:
        return Reads(query=Routes(session=at.session))
    return Runs(command=SetRoute(session=at.session, route=route))


@click.command(name="context", add_help_option=False)
@click.pass_obj
def _context(at: _Typed) -> Intent:
    """Show the current model's limits, their sources and both input budgets."""
    return Reads(query=Models(session=at.session, context=True))


@click.group(name=MODELS, add_help_option=False, invoke_without_command=True)
@click.pass_obj
def _model(at: _Typed) -> Intent:
    """Say which model answers this conversation, list the ones the route offers, or choose another.

    The shapes are click's own subcommands, so each describes itself (``/model list --help``) and takes only
    the options it has. With no shape at all the word asks the question, briefly: what this conversation
    asks for, and nothing else.
    """
    return Reads(query=Models(session=at.session), brief=True)


@_model.command(name="list", add_help_option=False)
@click.option("--persist", is_flag=True, help="write the route's table into the file")
@click.option("--endpoint", is_flag=True, help="ask the route itself which ids it has")
@click.pass_obj
def _model_list(at: _Typed, *, persist: bool, endpoint: bool) -> Intent:
    """List the models the route offers, or the ids the endpoint itself says it has.

    ``--persist`` is the one shape of this word that writes: a read that changed a file would be a question
    with a side effect, so the write-back is the command the wire has for it. ``--endpoint`` is the one that
    leaves the machine, and what it lists is what a write-back would put in the file.
    """
    if persist and endpoint:
        return Wrong(text=f"{SLASH}{MODELS} list takes one of --persist and --endpoint")
    if persist:
        return Runs(command=PersistModels(session=at.session))
    if endpoint:
        return Reads(query=Listed(session=at.session))
    return Reads(query=Models(session=at.session))


@_model.command(name="use", add_help_option=False)
@click.argument("model", type=_named("model"))
@click.pass_obj
def _model_use(at: _Typed, *, model: str) -> Intent:
    """Choose which model answers this conversation.

    Nothing is decided here that the kernel could decide: whether the id exists is the route's answer, and
    a line that named one the route is without is refused by the one that holds the table.
    """
    return Runs(command=SetModel(session=at.session, model=model))


@click.command(name=TRAVELLED, add_help_option=False)
@click.argument("entry", type=_named("entry"))
def _travelling(*, entry: str) -> Intent:
    """Continue this conversation from an earlier entry.

    Which branch a frontend is reading is the frontend's own state, so nothing is asked of the kernel: the
    entry becomes the next message's ``begin_after``, and the kernel validates it when that message arrives.
    """
    return Travels(entry=entry)


@click.command(name=AFK, add_help_option=False)
@click.argument("mode", type=click.Choice([one.value for one in AfkMode]), required=False)
def _afk(*, mode: str | None) -> Intent:
    """Say who answers these questions while you are away: you, afk, or afk with the heaviest allowed."""
    return Answers(mode=AfkMode(mode) if mode else None)


@click.command(name=YOLO, add_help_option=False)
@click.argument("mode", type=click.Choice([one.value for one in YoloMode]), required=False)
def _yolo(*, mode: str | None) -> Intent:
    """Say whether the light and ordinary questions are answered with a yes: off, or on."""
    return Yolos(mode=YoloMode(mode) if mode else None)


@click.command(name=ASIDE, add_help_option=False)
@click.argument("text", nargs=-1, type=click.UNPROCESSED, required=True)
@click.pass_obj
def _betwixt(at: _Typed, *, text: tuple[str, ...]) -> Intent:
    """Ask something beside the conversation; the answer joins it only if you say to keep it."""
    # The text is the rest of the line as words, because a question is a sentence: what the model reads is
    # what was said, and there is no second argument here to take it apart for.
    return Runs(command=Submit(session=at.session, text=" ".join(text), kind=TurnKind.ASIDE))


@click.command(name=COMPOSED, add_help_option=False)
@click.pass_obj
def _composed(at: _Typed) -> Intent:
    """Write the message in your editor, then send it."""
    # The wire's own ``submit`` carries its text as an argument, and this client withholds that argument in
    # favour of an editor: it is the one word whose text a single line cannot hold.
    return Composes(session=at.session)


# The vocabulary, in the order ``/help`` lists it. Every word names the click command behind it, so its
# usage line, its summary, its help and its argument completion all come from that command, and the listing
# cannot say one thing while the parser says another.
WORDS: dict[str, Word] = {
    "catalog": Word(_directory),
    "new": Word(_new),
    "switch": Word(_switch),
    "open": Word(_open, "open"),
    "close": Word(_close, "close"),
    COMPOSED: Word(_composed, "submit"),
    "retry": Word(_retry, "retry"),
    "cancel": Word(_cancel, "cancel"),
    "goal": Word(_goal, "goal"),
    "plan": Word(_plan, "plan"),
    "compact": Word(_compact, "compact"),
    "resume": Word(_resume, "resume"),
    "sessions": Word(_sessions, "list-sessions"),
    "export": Word(_export, "export"),
    "rollback": Word(_rollback, "rollback"),
    "ungrant": Word(_ungrant, "ungrant"),
    "rename": Word(_rename, "rename"),
    "delete": Word(_delete, "delete"),
    "space": Word(_space, "space"),
    "unserve": Word(_unserve, "close-workspace"),
    ROUTED: Word(_routed, "route"),
    MODELS: Word(_model),
    "context": Word(_context),
    TRAVELLED: Word(_travelling),
    AFK: Word(_afk),
    YOLO: Word(_yolo),
    ASIDE: Word(_betwixt),
    "grants": Word(_grants),
    "versions": Word(_versions),
    "history": Word(_history),
    "plugins": Word(_plugins),
    "mcp": Word(_mcp),
    "running": Word(_running),
    "skills": Word(_skills),
}


class SlashCompleter(Completer):
    """Completion of slash words and their options, from the same table that parses them.

    Derived, never maintained by hand: a command that gains an option gains a completion, because both
    read the catalog. A word this client cannot spell is not offered, which is the answer the parser
    gives too.

    Every candidate carries the line that explains it — the command's summary for a word, the option's
    own help for an option — because a list of bare names makes the person guess, and the guess is what
    completion exists to save.

    A word that starts with :data:`MENTION` is a path, and what this offers for it is the names under
    ``root``. Nothing else happens to such a word: the line reaches the model as it was typed, so
    completion here is a way to spell a path and never a claim that the path exists.
    """

    _catalog: Catalog
    _root: Path | None

    def __init__(self, catalog: Catalog, root: Path | None = None, live: Live | None = None) -> None:
        super().__init__()
        self._catalog = catalog
        self._root = root
        self._live: Live = live or {}

    def retold(self, live: Live) -> None:
        """Take a new snapshot of the names the kernel last said.

        Replaced whole, and given, not asked for: the completer is read from inside a
        keypress, so the one thing it may never do is wait for an answer. Whoever folds the kernel's words
        in (:class:`~plyngent.cli.known.Known`) hands the whole thing over when it changed.
        """
        self._live = live

    @override
    def get_completions(self, document: Document, complete_event: CompleteEvent) -> Iterator[Completion]:
        """Complete the word being typed, or the argument of the command it names."""
        del complete_event
        text = document.text_before_cursor
        if not text.startswith(SLASH):
            yield from self._mentions(text)
            return
        head, _, tail = text.partition(" ")
        if not tail and not text.endswith(" "):
            yield from self._words(head, text)
            return
        found = self._catalog.word(head[len(SLASH) :])
        if found is not None:
            yield from _taken(found.command, tail, self._live)

    def _mentions(self, text: str) -> Iterator[Completion]:
        """The names under the workspace, for a word being typed after an ``@``.

        The last word on the line is the one being typed. Its directory part is read as written —
        relative to the workspace root — and what is offered is the names in it that start with the part
        already typed, a directory with its slash so the next level can be typed straight on.
        """
        words = text.split()
        if not words or not words[-1].startswith(MENTION) or self._root is None:
            return
        word = words[-1]
        parent, _, stem = word[len(MENTION) :].rpartition("/")
        here = self._root / parent if parent else self._root
        try:
            children = sorted(here.iterdir())
        except OSError:
            return
        for child in children:
            if not child.name.startswith(stem) or (child.name.startswith(".") and not stem.startswith(".")):
                continue
            suffix = "/" if child.is_dir() else ""
            yield Completion(
                f"{MENTION}{parent + '/' if parent else ''}{child.name}{suffix}",
                start_position=-len(word),
                display_meta="directory" if suffix else "",
            )

    def _words(self, head: str, text: str) -> Iterator[Completion]:
        """Every word this client has that starts with what has been typed so far."""
        word = head[len(SLASH) :]
        for candidate in sorted({*self._catalog.aliases, *self._catalog.words}):
            if candidate.startswith(word):
                yield Completion(
                    f"{SLASH}{candidate}", start_position=-len(text), display_meta=self._summary(candidate)
                )

    def _summary(self, candidate: str) -> str:
        """What a word does, looked up through the alias that spells it."""
        found = self._catalog.word(candidate)
        return "" if found is None else found.summary
