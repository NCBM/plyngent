"""What a typed line means: plain text is a message, and a slash word is a command.

The words are written here the way every other click command in this program is: a function with its
options declared above it, and a body that returns the message to send. No parser is derived from a
schema. The wire's messages are finer than a line — ``set-model`` sets, a read lists, an endpoint's own
table is a third message — so a word chooses between them, and the choice is the body of a function
rather than a row in a table.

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
contain a space: ``/export --path "my notes.md"`` is one path. An argument the person wrote as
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

import shlex
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, cast, override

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
    Prune,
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
from plyngent.wire.query import AnyQuery, Grants, Listed, Models, Plugins, Query, Routes, Skills, Trajectory, Turns

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    from prompt_toolkit.document import Document

    from plyngent.wire.manifest import KernelManifest

ALIASES: dict[str, str] = {"new": "open"}
"""A second spelling for a word, and only for the word a person reaches for first.

An alias is the short way to the same word: ``/new`` does what ``/open`` does, and there is no second
command behind it.
"""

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
reads it, one argument changes it. A noun rather than ``set-route``, because a command is a thing a
person names and not a phrase they utter.
"""

ROUTED_NOTE = "Say which endpoint answers this conversation, or point it at another one."
"""What that word is for, in the words a person reads."""

MODEL_USAGE = "[list [--persist|--endpoint] | use <id>]"
"""The three shapes, as the listing spells them."""

MODEL_NOTE = (
    "Say which model answers this conversation, list the ones the route offers, or choose another; "
    "list --endpoint asks the route itself which ids it has."
)
"""What that word is for, in the words a person reads."""

READS: dict[str, tuple[type[AnyQuery], str]] = {
    "grants": (Grants, "Which paths outside its workspace this conversation may reach, and how far on each."),
    "history": (Trajectory, "Every row of one conversation, in the order it was written."),
    "plugins": (Plugins, "What this program was started with, as the plugins it was told about."),
    "running": (Turns, "Which turns of one conversation are still running, right now."),
    "skills": (Skills, "Which skills this host can see, and which of them it had to skip."),
}
"""The words that *read*, each with the sentence the listing shows, and none of them in the manifest.

A manifest lists what a client may ask the kernel to **do**; these ask it to say something and travel on a
lane of their own. The sentence is written for a person and not taken from the query's own docstring, which
describes the message to a developer — the two are different readers and different text. Every read so far
is about one session or about the program, and :func:`_scoped` is where that is decided.
"""

COMPOSED = "submit"
"""The one word whose text is written in an editor, and never on the line."""

COMPOSE_NOTE = "Write the message in your editor, then send it."
"""What that word does, said in its own terms: the wire's summary describes a ``submit`` whose text is
an argument, and this client withholds that argument in favour of an editor.
"""

TRAVELLED = "travel"
"""The word that moves where this client stands in the forest. It is the adapter's and has no command
behind it at all: which branch a frontend is reading is the frontend's own state, so there is nothing
to ask the kernel — the entry becomes the next message's ``begin_after``, and the kernel validates it
when that message arrives.
"""

TRAVEL_NOTE = "Continue this conversation from an earlier entry."
"""What standing somewhere means, in the words a person reads: nothing about this program, and nothing
about what it avoids.
"""

TRAVEL_USAGE = "--entry ENTRY"
"""The only argument that word takes: which entry to stand at."""

AFK = "afk"
"""The word that says who answers this run's questions while nobody is at the terminal. It sends
nothing: what it changes is a fact about this frontend, and the kernel asks and is answered either way.
"""

AFK_NOTE = "Say who answers these questions while you are away: you, afk, or afk with the heaviest allowed."
"""What that word is for, in the words a person reads."""

AFK_USAGE = "[off|on|danger]"
"""The three states that word takes, spelled as it takes them."""

YOLO = "yolo"
"""The word that says this run answers the light and ordinary questions with a yes. It sends nothing,
like its neighbour: what it changes is a fact about this frontend, and the kernel asks and is answered
either way.
"""

YOLO_NOTE = "Say whether the light and ordinary questions are answered with a yes: off, or on."
"""What that word is for, in the words a person reads."""

YOLO_USAGE = "[off|on]"
"""The two states that word takes, spelled as it takes them."""

HELP = "help"
"""The word that asks what the words are. It is the adapter's, like the two above: the manifest lists the
commands, and the sentence about them is this client's.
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

ASIDE_NOTE = "Ask something beside the conversation; the answer joins it only if you say to keep it."
"""What that word is for, in the words a person reads."""

ASIDE_USAGE = "<question>"
"""The only argument that word takes: the question itself, spelled as it was typed."""

READ_USAGE = "[--session TEXT]"
"""The only argument a read word takes: which conversation to ask about."""


def _scoped(kind: type[Query]) -> bool:
    """Whether this read word asks about one conversation.

    One word asks the other question: the skills are found when the program starts and every conversation
    sees the same table, so ``/skills`` has no name to take and no session to resolve.
    """
    return kind not in (Skills, Plugins)


def _asks_about(kind: type[AnyQuery], session: str) -> AnyQuery:
    """The question one read word puts: the conversation it names, or none at all.

    A builder per word, since one keyword argument cannot carry both shapes: a
    ``Grants`` about a conversation takes its name and a ``Skills`` has no field to put one in.
    """
    return _ASKS[kind](session)


_ASKS: dict[type[AnyQuery], Callable[[str], AnyQuery]] = {
    Grants: lambda session: Grants(session=session),
    Trajectory: lambda session: Trajectory(session=session),
    Turns: lambda session: Turns(session=session),
    Skills: lambda _session: Skills(),
    Plugins: lambda _session: Plugins(),
}
"""How each read word becomes its query, keyed by the query it names."""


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
    """One thing this client spells: how the listing shows it, what it does, and the command behind it."""

    usage: str
    """What may follow the word, as the listing spells it: ``""``, ``"[--session]"``, ``"--entry ENTRY"``."""
    summary: str
    """The one line the listing shows, in the words a person reads."""
    plan: Speaks
    """The shapes this word knows, and the message each one sends."""
    command: click.Command | None = None
    """The click command behind a word that is one message: its own help, and its argument completion."""
    tag: str = ""
    """The tag that word sends, and empty for a word that sends nothing at all."""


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


type Intent = Runs | Composes | Reads | Travels | Answers | Yolos | Help | Wrong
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

    A word that is one command shows click's own rendering of the options it was declared with, so the text
    and the parser cannot disagree. Two things are this client's and say their two lines here: a read word
    has no command behind it, and a word with several shapes has one usage line that spells all of them.

    A word that is not this client's is a sentence, and never an exception: a person typed it on the other
    end. A tag is not a word, so ``/set-model --help`` says there is no such word here.
    """
    found = catalog.word(word)
    if found is None:
        return f"no command {SLASH}{word} here"
    if found.command is not None:
        return _help_of(found.command, word)
    return f"{SLASH}{word}{f' {found.usage}' if found.usage else ''}\n\n {found.summary}"


def help_text(catalog: Catalog) -> str:
    """The listing: every word this client can spell, and the sentence that says what it is for."""
    spelled = [
        (f"{SLASH}{word}{f' {found.usage}' if found.usage else ''}", found.summary)
        for word, found in catalog.words.items()
        if word not in (ROUTED, MODELS)
    ]
    spelled.append((f"{SLASH}{MODELS} {MODEL_USAGE}", MODEL_NOTE))
    spelled.append((f"{SLASH}{ROUTED} [<name>]", ROUTED_NOTE))
    width = max((len(usage) for usage, _ in spelled), default=0) + 2
    lines = ["Commands you can type:", *(f" {usage:<{width}}{summary}" for usage, summary in spelled)]
    lines.append(
        "The same commands, shorter: "
        + ", ".join(f"{SLASH}{word} = {SLASH}{tag}" for word, tag in catalog.aliases.items())
    )
    if catalog.withheld:
        # No slash in front of these: they are the manifest's names, and this client has no word for them.
        refused = "; ".join(f"{tag} ({why})" for tag, why in catalog.withheld.items())
        lines.append(f"No word here for {refused}")
    lines.append("Anything else you type is a message")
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


def _asked(rest: str, catalog: Catalog, name: str) -> str | None:
    """The sentence for a line that asks one of these words about itself, and ``None`` when it does not."""
    return word_help(catalog, name) if rest.strip() in ("--help", "-h") else None


def _words(rest: str, name: str) -> list[str] | Wrong:
    """A word's arguments, split like a shell's, or the sentence for a quote that was never closed."""
    try:
        return shlex.split(rest)
    except ValueError as exc:
        return Wrong(text=f"{SLASH}{name}: {exc}")


def _switch(rest: str, name: str, modes: dict[str, object], intent: Callable[..., Intent], usage: str) -> Intent:
    """A word whose whole vocabulary is a few words: none of them is the question, one of them the answer."""
    parts = _words(rest, name)
    if isinstance(parts, Wrong):
        return parts
    match parts:
        case []:
            return intent()
        case [one] if one in modes:
            return intent(mode=modes[one])
        case _:
            return Wrong(text=f"{SLASH}{name} takes {usage} and nothing else")


def _routing(rest: str, catalog: Catalog, session: str) -> Intent:
    """The route word, in the two shapes a setting has: the question, and the answer.

    No argument asks which endpoints this program has and which one this conversation is asking — a
    question about the process, so it is a read of its own rather than the model table it used to be: a
    route that describes no model still has a name, and "where am I" is answered before any id exists.
    One argument points the conversation somewhere else; whether the name exists is the kernel’s to
    answer, since it holds the table and a client holding a copy would be a second answer to the same
    question.
    """
    ask = _asked(rest, catalog, ROUTED)
    if ask is not None:
        return Help(text=ask)
    parts = _words(rest, ROUTED)
    if isinstance(parts, Wrong):
        return parts
    match parts:
        case []:
            return Reads(query=Routes(session=session))
        case [name]:
            return Runs(command=SetRoute(session=session, route=name))
        case _:
            return Wrong(text=f"{SLASH}{ROUTED} takes one route name and nothing else")


def _modelling(rest: str, catalog: Catalog, session: str) -> Intent:  # noqa: PLR0911 — one shape per line
    """The model word, in its four shapes: the choice, the route’s table, the endpoint’s own list, and
    a choice made.

    Nothing is decided here that the kernel could decide: ``use`` sends the command the wire already has,
    and the reads ask the questions the wire already has — what this client prints of an answer is its own
    business. No interactive picker: ``use`` with no id is a line that forgot its value, and a frontend that
    opened a menu would be a second way to answer a question the kernel asks on its own lane.

    ``--endpoint`` is the one shape that leaves the machine: the ids it lists are the endpoint’s, and they
    are what a write-back would put in the file.
    """
    ask = _asked(rest, catalog, MODELS)
    if ask is not None:
        return Help(text=ask)
    parts = _words(rest, MODELS)
    if isinstance(parts, Wrong):
        return parts
    match parts:
        case []:
            return Reads(query=Models(session=session), brief=True)
        case ["list"]:
            return Reads(query=Models(session=session))
        case ["list", "--persist"]:
            # The one shape of this word that writes: a read that changed a file would be a question with a
            # side effect, so the write-back is the command the wire has for it.
            return Runs(command=PersistModels(session=session))
        case ["list", "--endpoint"]:
            return Reads(query=Listed(session=session))
        case ["use", model] if model:
            return Runs(command=SetModel(session=session, model=model))
        case _:
            return Wrong(text=f"{SLASH}{MODELS} takes {MODEL_USAGE} and nothing else")


def _reading(name: str, kind: type[AnyQuery], rest: str, catalog: Catalog, session: str) -> Intent:
    """A read word: the query it names, and the conversation it is about when it is about one.

    Click is not used here, and that is not a shortcut: there is no command behind a read, and a read that
    grew a second argument would be a read that should have been a command. ``/skills`` and ``/plugins``
    take nothing at all — one table is found when the program starts and both are the same everywhere.
    """
    ask = _asked(rest, catalog, name)
    if ask is not None:
        return Help(text=ask)
    parts = _words(rest, name)
    if isinstance(parts, Wrong):
        return parts
    if not _scoped(kind):
        return Reads(query=_asks_about(kind, session)) if not parts else Wrong(text=f"{SLASH}{name} takes no argument")
    match parts:
        case []:
            return Reads(query=_asks_about(kind, session))
        case ["--session", asked]:
            return Reads(query=_asks_about(kind, asked))
        case _:
            return Wrong(text=f"{SLASH}{name} takes {READ_USAGE} and nothing else")


def _read_usage(kind: type[Query]) -> str:
    """How one read word is spelled: the conversation it asks about, or nothing when it is about the program."""
    return READ_USAGE if _scoped(kind) else ""


def _betwixt(rest: str, catalog: Catalog, session: str) -> Intent:
    """A question beside the conversation, sent as the aside kind of turn.

    The text is taken as it was typed, because a question is a sentence: the quotes in it are the person’s
    and there is no second argument here to take them apart for.
    """
    ask = _asked(rest, catalog, ASIDE)
    if ask is not None:
        return Help(text=ask)
    text = rest.strip()
    if not text:
        return Wrong(text=f"{SLASH}{ASIDE} takes {ASIDE_USAGE}")
    return Runs(command=Submit(session=session, text=text, kind=TurnKind.ASIDE))


def _travelling(rest: str, catalog: Catalog, _session: str) -> Intent:
    """Where to stand: one entry id, spelled as the option a person can see in the listing.

    One argument and no second: an entry is a name the kernel minted, so there is nothing here to
    interpret — and an empty one is a line that forgot its value, and no place to stand.
    """
    ask = _asked(rest, catalog, TRAVELLED)
    if ask is not None:
        return Help(text=ask)
    parts = _words(rest, TRAVELLED)
    if isinstance(parts, Wrong):
        return parts
    match parts:
        case ["--entry", entry] if entry:
            return Travels(entry=entry)
        case _:
            return Wrong(text=f"{SLASH}{TRAVELLED} takes {TRAVEL_USAGE} and nothing else")


def _answering(rest: str, catalog: Catalog, _session: str) -> Intent:
    """Who answers from now on, in the two shapes a switch has: the question, and the answer."""
    ask = _asked(rest, catalog, AFK)
    if ask is not None:
        return Help(text=ask)
    return _switch(rest, AFK, {one.value: one for one in AfkMode}, Answers, AFK_USAGE)


def _yolod(rest: str, catalog: Catalog, _session: str) -> Intent:
    """Whether the lighter questions are answered with a yes, in the two shapes a switch has."""
    ask = _asked(rest, catalog, YOLO)
    if ask is not None:
        return Help(text=ask)
    return _switch(rest, YOLO, {one.value: one for one in YoloMode}, Yolos, YOLO_USAGE)


def _composes(rest: str, catalog: Catalog, session: str) -> Intent:
    """``/submit``: nothing on the line, and the message comes from the editor.

    The one word whose text a single line cannot hold. It takes no argument at all, so anything after it is
    a line that wanted a different word.
    """
    del catalog
    if rest.strip():
        return Wrong(text=f"{SLASH}{COMPOSED} takes no argument: it opens an editor for the text")
    return Composes(session=session)


def _run(command: click.Command) -> Speaks:
    """One command's plan: click parses the line, and what the callback returned is what gets sent.

    This is the whole of the conversion for a word that is one message. The callback is the only place that
    knows which fields the message has, so a field added to the struct is a field added to the function that
    sends it and nowhere else.
    """

    def plan(rest: str, catalog: Catalog, session: str) -> Intent:  # noqa: PLR0911 — one refusal per shape
        del catalog
        name = command.name or ""
        try:
            args = shlex.split(rest)
        except ValueError as exc:
            return Wrong(text=f"{SLASH}{name}: {exc}")
        if "--help" in args or "-h" in args:
            return Help(text=_help_of(command, name))
        try:
            context = command.make_context(name, list(args), parent=None)
        except click.UsageError as exc:
            return Wrong(text=exc.format_message())
        except click.exceptions.Exit:
            return Wrong(text=f"{SLASH}{name} did not understand that line; try {SLASH}help")
        call = command.callback
        if call is None:  # pragma: no cover — every word here has one
            return Wrong(text=f"{SLASH}{name} has nothing to send")
        made: object = call(**context.params)
        if isinstance(made, Composes):
            return made
        if not isinstance(made, Command):
            msg = f"{name} returned no command"
            raise TypeError(msg)
        sent = made if made.session else msgspec.structs.replace(made, session=session)
        return Runs(command=cast("AnyCommand", sent))

    return plan


def _help_of(command: click.Command, word: str) -> str:
    """One command's own help, rendered by click from the options it was declared with."""
    return command.get_help(click.Context(command, info_name=word))


def _taken(command: click.Command, tail: str) -> Iterator[Completion]:
    """What one command's half-typed argument may still become.

    Three shapes, read off the same click command the parser uses: the value of an option that takes one
    (``/new --inherit ``), the name of an option (``/new --ses``), and the value of the positional being
    typed (``/goal o``). A value comes from the parameter itself — a ``click.Choice`` lists its own, and a
    parameter with a ``shell_complete`` callback answers for itself — so a command that gains a value
    gains a completion, and no list is kept in two places.
    """
    ctx = click.Context(command)
    params = list(command.get_params(ctx))
    typing = "" if tail.endswith(" ") else tail.rsplit(maxsplit=1)[-1] if tail else ""
    settled = tail[: len(tail) - len(typing)].split()
    inline, _, part = typing.partition("=")
    if part and inline.startswith("-"):
        wanted = _option_named(params, inline)
        if wanted is not None:
            yield from _values(wanted, ctx, part, width=len(part))
        return
    taking = _option_named(params, settled[-1]) if settled else None
    if taking is not None:
        yield from _values(taking, ctx, typing)
        return
    if typing.startswith("-") or not typing:
        yield from _options(params, typing)
        if typing.startswith("-"):
            return
    flat = 0
    for param in params:
        if isinstance(param, click.Argument):
            if flat == _given(params, settled):
                yield from _values(param, ctx, typing)
                return
            flat += 1


def _options(params: Sequence[click.Parameter], typing: str) -> Iterator[Completion]:
    """The options of one command that start with what was typed, with what each one does."""
    for param in params:
        if isinstance(param, click.Option):
            for opt in (*param.opts, *param.secondary_opts):
                if opt.startswith(typing):
                    yield Completion(opt, start_position=-len(typing), display_meta=param.help or "")


def _values(param: click.Parameter, ctx: click.Context, typing: str, *, width: int = 0) -> Iterator[Completion]:
    """The values *param* itself says it accepts, filtered by what was typed.

    ``width`` is how much of the line an accepted value replaces, which is the whole of what was typed
    except after an ``=``: there the option's name stays and only the part behind it is swapped.

    A ``click.Choice`` is offered in name order rather than declaration order: its members are an enum's,
    whose order says nothing a person reading a list of them is after.
    """
    found = list(param.shell_complete(ctx, typing))
    if isinstance(param.type, click.Choice):
        found.sort(key=lambda one: one.value)
    for one in found:
        yield Completion(one.value, start_position=-(width or len(typing)), display_meta=one.help or "")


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
    """What may follow a word, as the listing spells it: its bare argument, then its options, names only."""
    parts = [
        f"<{param.name}>" if isinstance(param, click.Argument) else param.opts[0]
        for param in command.get_params(click.Context(command))
    ]
    return " ".join(f"[{one}]" for one in parts)


def _spoke(given: tuple[str, ...]) -> tuple[str, str] | None:
    """A pair, from the option a person gave twice, and a complaint when they gave it any other number."""
    if not given:
        return None
    if len(given) != PAIR_LENGTH:
        why = f"takes exactly {PAIR_LENGTH} entries, and got {len(given)}"
        raise click.BadParameter(why)
    return (given[0], given[1])


@click.command(name="open", add_help_option=False)
@click.option("--inherit", type=click.Choice([one.value for one in Inherit]), default=None)
@click.option("--seed-from", "seed_from", type=str, multiple=True, help="give this option twice")
@click.option("--session", type=str, default="", help="the conversation to act on")
def _open(*, inherit: str | None, seed_from: tuple[str, ...], session: str) -> Command:
    """Start a conversation, or copy another one's text into it."""
    return Open(session=session, seed_from=_spoke(seed_from), inherit=Inherit(inherit) if inherit else Inherit.NONE)


@click.command(name="close", add_help_option=False)
@click.option("--session", type=str, default="", help="the conversation to act on")
def _close(*, session: str) -> Command:
    """Stop serving a conversation. Its entries stay on disk."""
    return Close(session=session)


@click.command(name="retry", add_help_option=False)
@click.option("--begin-after", "begin_after", type=str, default="")
@click.option("--session", type=str, default="", help="the conversation to act on")
def _retry(*, begin_after: str, session: str) -> Command:
    """Ask the model again from the end of the chain, without repeating anything already done."""
    return Retry(session=session, begin_after=begin_after or None)


@click.command(name="cancel", add_help_option=False)
@click.option("--session", type=str, default="", help="the conversation to act on")
def _cancel(*, session: str) -> Command:
    """Stop one piece of work, or everything this conversation is doing."""
    return Cancel(session=session)


@click.command(name="goal", add_help_option=False)
@click.argument("mode", type=click.Choice([one.value for one in GoalMode]), required=False)
@click.option("--depth", type=click.IntRange(min=0), default=None)
@click.option("--session", type=str, default="", help="the conversation to act on")
def _goal(*, mode: str | None, depth: int | None, session: str) -> Command:
    """Keep a conversation going while its plan is unfinished — or ask where it stands."""
    return Goal(session=session, mode=GoalMode(mode) if mode else None, depth=depth)


@click.command(name="plan", add_help_option=False)
@click.argument("mode", type=click.Choice([one.value for one in PlanMode]), required=False)
@click.option("--session", type=str, default="", help="the conversation to act on")
def _plan(*, mode: str | None, session: str) -> Command:
    """Ask whether a write waits for a person here, or say that it does — or that it does not."""
    return Plan(session=session, mode=PlanMode(mode) if mode else None)


@click.command(name="compact", add_help_option=False)
@click.option("--begin-after", "begin_after", type=str, default="")
@click.option("--replaces", type=str, multiple=True, help="give this option twice")
@click.option("--text", type=str, default="")
@click.option("--session", type=str, default="", help="the conversation to act on")
def _compact(*, begin_after: str, replaces: tuple[str, ...], text: str, session: str) -> Command:
    """Write a summary into the conversation. Later turns continue from it."""
    return Compact(session=session, begin_after=begin_after or None, replaces=_spoke(replaces), text=text)


@click.command(name="prune", add_help_option=False)
@click.option("--targets", type=str, multiple=True, help="this option may be given more than once")
@click.option("--reason", type=str, default="")
@click.option("--session", type=str, default="", help="the conversation to act on")
def _prune(*, targets: tuple[str, ...], reason: str, session: str) -> Command:
    """Stop showing these entries to the model. The content stays where it is."""
    return Prune(session=session, targets=targets, reason=reason)


@click.command(name="resume", add_help_option=False)
@click.option("--store", type=str, default="")
@click.option("--session", type=str, default="", help="the conversation to act on")
def _resume(*, store: str, session: str) -> Command:
    """Reattach this conversation to one kept in a store."""
    return Resume(session=session, store=store)


@click.command(name="sessions", add_help_option=False)
def _sessions() -> Command:
    """List the conversations this journal holds."""
    return ListSessions()


@click.command(name="export", add_help_option=False)
@click.option("--begin-after", "begin_after", type=str, default="")
@click.option("--session", type=str, default="", help="the conversation to act on")
def _export(*, begin_after: str, session: str) -> Command:
    """Keep a conversation as a document you can read back."""
    return Export(session=session, begin_after=begin_after or None)


@click.command(name="rollback", add_help_option=False)
@click.option("--version", type=str, default="")
@click.option("--paths", type=str, multiple=True, help="this option may be given more than once")
@click.option("--force", is_flag=True, help="put it back even though somebody has written over it since")
@click.option("--session", type=str, default="", help="the conversation to act on")
def _rollback(*, version: str, paths: tuple[str, ...], force: bool, session: str) -> Command:
    """Put the workspace back to an earlier version. The putting-back is a version of its own."""
    return Rollback(session=session, version=version, paths=paths, force=force)


@click.command(name="ungrant", add_help_option=False)
@click.option("--path", type=str, default="")
@click.option("--session", type=str, default="", help="the conversation to act on")
def _ungrant(*, path: str, session: str) -> Command:
    """Take back this conversation's permission to reach one path outside its workspace."""
    return Ungrant(session=session, path=path)


@click.command(name="rename", add_help_option=False)
@click.option("--name", type=str, default="")
@click.option("--session", type=str, default="", help="the conversation to act on")
def _rename(*, name: str, session: str) -> Command:
    """Give this conversation a name a person can read, or take its name away with an empty one."""
    return Rename(session=session, name=name)


@click.command(name="delete", add_help_option=False)
@click.option("--session", type=str, default="", help="the conversation to act on")
def _delete(*, session: str) -> Command:
    """Take this conversation out of the list, keeping everything it said."""
    return Delete(session=session)


@click.command(name="space", add_help_option=False)
@click.argument("verb", type=click.Choice([one.value for one in SpaceVerb]), required=False)
@click.option("--path", type=str, default="")
@click.option("--label", type=str, default="")
@click.option("--session", type=str, default="", help="the conversation to act on")
def _space(*, verb: str, path: str, label: str, session: str) -> Command:
    """Gather another tree into this one's space, take one out, or ask which trees it reaches."""
    return Space(session=session, verb=SpaceVerb(verb or SpaceVerb.LIST), path=path, label=label)


@click.command(name="unserve", add_help_option=False)
@click.option("--session", type=str, default="", help="the conversation to act on")
def _unserve(*, session: str) -> Command:
    """Close one workspace, and every conversation open in it. Its history stays on disk."""
    return CloseWorkspace(session=session)


# The vocabulary, in the order ``/help`` lists it. A word that is one message names the command above it, so
# its usage line and its summary come from that command and the listing cannot say one thing while the parser
# says another. What follows the dict is what no single message can be: a read, a setting with two shapes, and
# the words that send nothing at all.
WORDS: dict[str, Word] = {
    "open": Word(_usage(_open), _open.help or "", _run(_open), _open, "open"),
    "close": Word(_usage(_close), _close.help or "", _run(_close), _close, "close"),
    "submit": Word("<editor>", COMPOSE_NOTE, _composes, None, "submit"),
    "retry": Word(_usage(_retry), _retry.help or "", _run(_retry), _retry, "retry"),
    "cancel": Word(_usage(_cancel), _cancel.help or "", _run(_cancel), _cancel, "cancel"),
    "goal": Word(_usage(_goal), _goal.help or "", _run(_goal), _goal, "goal"),
    "plan": Word(_usage(_plan), _plan.help or "", _run(_plan), _plan, "plan"),
    "compact": Word(_usage(_compact), _compact.help or "", _run(_compact), _compact, "compact"),
    "prune": Word(_usage(_prune), _prune.help or "", _run(_prune), _prune, "prune"),
    "resume": Word(_usage(_resume), _resume.help or "", _run(_resume), _resume, "resume"),
    "sessions": Word("", _sessions.help or "", _run(_sessions), _sessions, "list-sessions"),
    "export": Word(_usage(_export), _export.help or "", _run(_export), _export, "export"),
    "rollback": Word(_usage(_rollback), _rollback.help or "", _run(_rollback), _rollback, "rollback"),
    "ungrant": Word(_usage(_ungrant), _ungrant.help or "", _run(_ungrant), _ungrant, "ungrant"),
    "rename": Word(_usage(_rename), _rename.help or "", _run(_rename), _rename, "rename"),
    "delete": Word(_usage(_delete), _delete.help or "", _run(_delete), _delete, "delete"),
    "space": Word(_usage(_space), _space.help or "", _run(_space), _space, "space"),
    "unserve": Word(_usage(_unserve), _unserve.help or "", _run(_unserve), _unserve, "close-workspace"),
}

for _name, (_kind, _said) in READS.items():
    WORDS[_name] = Word(_read_usage(_kind), _said, partial(_reading, _name, _kind), None, "")

WORDS[ROUTED] = Word("[<name>]", ROUTED_NOTE, _routing, None, "route")
WORDS[MODELS] = Word(MODEL_USAGE, MODEL_NOTE, _modelling, None, "")
WORDS[TRAVELLED] = Word(TRAVEL_USAGE, TRAVEL_NOTE, _travelling, None, "")
WORDS[AFK] = Word(AFK_USAGE, AFK_NOTE, _answering, None, "")
WORDS[YOLO] = Word(YOLO_USAGE, YOLO_NOTE, _yolod, None, "")
WORDS[ASIDE] = Word(ASIDE_USAGE, ASIDE_NOTE, _betwixt, None, "")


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

    def __init__(self, catalog: Catalog, root: Path | None = None) -> None:
        super().__init__()
        self._catalog = catalog
        self._root = root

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
        if found is not None and found.command is not None:
            yield from _taken(found.command, tail)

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
