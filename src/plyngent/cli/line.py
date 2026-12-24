# As in `render`: the `case _ as never: assert_never(never)` in `_from_text` is the assertion that a new
# kind of question cannot be left unanswered, and pyright calls it redundant exactly because it holds.
# pyright: reportUnnecessaryComparison=false

"""The cursor: one line at a time, and the four things reading one can come back with.

A terminal has one cursor, so this file has one owner of it and three verbs: read a line, ask a
question, compose a message. They are the same resource on purpose — a question arriving while
somebody is typing must take the cursor *now*, and a line that may never be finished has no claim on
it. Queuing would turn "the human is typing" into "the approval timed out and was refused",
which is the rule just established in the other direction.

Two owners, because there are two kinds of cursor. :class:`PromptEditor` owns a terminal's; a pipe, a
redirected file or a script's standard input has none, and :class:`PlainEditor` reads it without ever
drawing. The loop is handed one or the other and cannot tell them apart — that is the whole point of
the interface, and it is also the shape a daemon would take.

The four cells of :data:`Line` are four different situations, and they are kept apart because the
caller does something different with each:

===================  ==========================================================================
:class:`Typed`       a line was entered; it is text to act on
:class:`EndOfInput`  Ctrl+D: the human is done, and the program ends normally
:class:`Cancelled`   Ctrl+C: stop what is running; the session goes on
:class:`Preempted`   a question took the cursor; what had been typed comes back in ``buffer``
===================  ==========================================================================

:func:`answer_to` is the other half of a question: what a line *means* once it belongs to a
:class:`~plyngent.wire.ask.Ask`. It answers ``None`` when the line did not answer the question — a
blank line for a yes/no with no default, or a word that is not one of the options — and the caller
asks again, and invents nothing.

Two more things belong to a terminal, and a pipe has neither, and both are about what the line *remembers*.
A terminal has arrow keys, so what was typed last run can be called back — kept in a file of its own in
the user's data directory, one per session, since a conversation is what a person comes back to
(:func:`history_path`). And it has more than one row, so a message may be several lines long without
opening an editor: ``Enter`` still sends the line, and **Alt+Enter** starts another one.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shlex
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, assert_never, override

from platformdirs import user_data_path
from prompt_toolkit.history import FileHistory, History
from prompt_toolkit.input import create_input

from plyngent.cli.grammar import SlashCompleter
from plyngent.cli.render import (
    DEFAULT_FOCUS,
    NO,
    READ_OPTIONS,
    VIEW,
    YES,
    Shown,
    code_block,
    code_spans,
    question_line,
    read_on_its_own,
)
from plyngent.cli.render import question as question_text
from plyngent.cli.terminal import Terminal, Took
from plyngent.wire.ask import Agreed, By, Confirmation, FreeText, Picked, Secret, Selection, Written, unanswered

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable
    from typing import TextIO

    from plyngent.cli.grammar import Catalog
    from plyngent.cli.known import Live
    from plyngent.wire.ask import AnyAnswer, AnyAsk


@dataclass(frozen=True, slots=True)
class Typed:
    """The human pressed Enter on a line."""

    text: str


@dataclass(frozen=True, slots=True)
class EndOfInput:
    """Ctrl+D: the human is done talking, and the program ends without asking anything else."""


@dataclass(frozen=True, slots=True)
class Cancelled:
    """Ctrl+C: interrupt what is running, and keep the session."""


@dataclass(frozen=True, slots=True)
class Preempted:
    """A question took the cursor away from a line being typed; what was typed comes back here."""

    buffer: str


@dataclass(frozen=True, slots=True)
class Steered:
    """The key that says a line to the turn in flight: the same line, meant to go now.

    A message typed while a turn is running waits for it to end, because a second turn is refused as busy.
    This one says the words belong to the turn that is running, and the kernel writes them into that turn
    at the seam between two of its rounds.
    """

    text: str


type Line = Typed | EndOfInput | Cancelled | Preempted | Steered
"""What one read of the cursor came back with. Five cells, five different things to do."""


class Stopped(Exception):  # noqa: N818 — the design's value is ``Stopped()``: a decision, not a fault
    """The person asked for the whole turn to stop, with a key that answers no question.

    Ctrl+C at a prompt is an *answer* — a no — and it is written into the record as one. The key this
    stands for is not an answer to anything: somebody looking at a question decides the work in front of
    them is not worth answering, and wants it stopped. So it cannot travel as a line, because every cell
    of :data:`Line` is read as something the person said; it travels as this, out of whoever owns the
    cursor, and the loop that asked turns it into the same ``Cancel`` an interrupt sends.
    """


class LineEditor(Protocol):
    """Whoever owns the cursor: a line, a question, or a composed message — one at a time."""

    async def read_line(self) -> Line:
        """Read one line, or come back having been interrupted, ended, or preempted."""
        ...

    async def ask(self, question: AnyAsk) -> AnyAnswer:
        """Take the cursor and get one answer, asking again if a line did not answer the question."""
        ...

    async def compose(self) -> Line:
        """Let the human write something longer than a line, and come back with what they wrote."""
        ...

    def let_go(self) -> None:
        """Take back whatever this editor is asking, because the question has been answered elsewhere.

        Only a question is ever taken back: a line being typed is not one, and a client that has a second
        place to ask is one whose question can be settled after it was put at the prompt.
        """
        ...

    def stopped(self) -> bool:
        """Whether the press that answered a question also asked for the turn to stop — and forget it.

        The key that means this is not an answer to a question, so it cannot travel as one: what the
        editor does when it sees it is answer the question the way an interruption would, and remember
        that the person meant more than that. Which is why this is a question asked after the answer
        and no fifth cell of :data:`Line`: the answer is still owed to the kernel, and the stop
        is owed to the turn. Only a press that answered a question is remembered — one pressed with
        nothing standing has nothing to be carried by, and the kernel was told at the time.
        """
        ...

    def retold(self, live: Live) -> None:
        """Take a snapshot of the names the kernel last said, for completing an id.

        Here, because the editor owns the completer and the app owns the
        editor: a client whose names changed hands the new ones over, and a client with no completion at
        all (a pipe) is handed a method that does nothing. A snapshot is given, never asked for — the one
        thing completion may not do is wait for a round trip inside a keypress.
        """
        ...


def answer_to(question: AnyAsk, line: Line | Picked) -> AnyAnswer | None:
    """What this line answers, or ``None`` when it did not answer the question at all.

    A question the human ended is answered as *unanswered by nobody*: the input closed, so there is
    no one left to ask. One they interrupted is answered as a person's no — a ``Ctrl+C`` during a
    question is a decision. A preempted line answers nothing here: a question never
    reads the line it took the cursor from.

    A menu's answer is already the answer (:class:`~plyngent.wire.ask.Picked`): what a person wrote on a
    row says what they meant in a way no typed line could be parsed back into, so it comes back whole.
    """
    match line:
        case Picked():
            return line
        case Typed(text=text):
            return _from_text(question, text)
        case Steered():
            return None
        case EndOfInput():
            return unanswered(question, by=By.NOBODY)
        case Cancelled():
            return unanswered(question, by=By.HUMAN)
        case Preempted():
            return None


def _from_text(question: AnyAsk, text: str) -> AnyAnswer | None:
    """The answer a line of text gives to this kind of question — always by the person typing it."""
    match question:
        case Confirmation(default=default):
            return _agreed(question.id, text, default=default)
        case Selection(options=options, default=default, multiple=multiple):
            return _picked(question.id, text, options=options, default=default, multiple=multiple)
        case FreeText(default=default):
            return Written(id=question.id, text=text or (default or ""), by=By.HUMAN)
        case Secret():
            return Written(id=question.id, text=text, by=By.HUMAN)
        case _ as never:
            assert_never(never)


def _agreed(question: int, text: str, *, default: bool | None) -> Agreed | None:
    """A yes, a no, the suggested answer, or nothing at all when the line said none of them."""
    said = text.strip().lower()
    if not said:
        return None if default is None else Agreed(id=question, accepted=default, by=By.HUMAN)
    if said in {"y", "yes"}:
        return Agreed(id=question, accepted=True, by=By.HUMAN)
    if said in {"n", "no"}:
        return Agreed(id=question, accepted=False, by=By.HUMAN)
    return None


def _picked(
    question: int,
    text: str,
    *,
    options: tuple[str, ...],
    default: str | None,
    multiple: bool = False,
) -> Picked | None:
    """One of the options, several of them, the suggested one, or nothing when the line named no option.

    A question answered once is the option the line says. A question answered several
    times is what the line lists, one per comma, in the order they were written and each only once —
    a comma is the one syntax a line has for a list. A word that is not an option and a line that lists
    nothing are both "this did not answer it", so the client asks again, and neither drops the part it
    did not recognise nor takes the rest.
    """
    said = text.strip() or default
    if said is None:
        return None
    if not multiple:
        return None if said not in options else Picked(id=question, value=said, by=By.HUMAN)
    listed = list(dict.fromkeys(part.strip() for part in said.split(",") if part.strip()))
    if not listed or any(one not in options for one in listed):
        return None
    return Picked(id=question, values=tuple(listed), by=By.HUMAN)


HISTORY = "history"
"""The directory one session's history lives in, under the same root as the journal."""

MARKS = "marks"
"""The directory of reading marks, inside one tree's own directory: how far a client had read.

A ``marks`` directory under the *data* directory belongs to a version that kept them all in one folder.
Nothing reads it: a reading mark is worth so little that a lost one costs a re-read, and a version that
went looking for the old place would be moving files a person may have deleted on purpose.
"""

_NOT_A_SLUG = re.compile(r"[^a-z0-9]+")
"""What a directory or a file name may keep of a session's own: lowercase words, one dash between them."""


def history_path(session: str) -> Path:
    """Where one session's typed lines are kept between runs.

    Not in the workspace: what a person typed is the person's, and a tree that grows a dotfile because
    somebody talked to a model in it would be a tree with a surprise in it. It goes beside the journal
    instead, in the same per-user data directory, and it is named twice over the way a journal's own
    directory is — a slug so the file can be recognized, a digest so two sessions spelled almost alike
    are still two files, and so that no session name can name a path outside this directory.

    A pure answer: it creates nothing, and the directory appears when a run first has a line to keep.
    """
    return user_data_path("plyngent") / HISTORY / f"{_slug(session)}-{_digest(session)}.txt"


def mark_path(session: str, *, address: str, tree: Path) -> Path:
    """Where one session's reading mark is kept between runs: how far this client had read.

    *tree* is that tree's own directory (:func:`plyngent.places.workspace`), which says which tree the mark
    is about, so the file's own name carries the other two: two kernels may each serve a conversation
    called ``main``, and one kernel may serve several trees that do.

    Not in the workspace itself: it is a frontend's memory of a conversation about one tree, and it goes
    where that tree's own files are, so a ledger a person deletes or moves takes its marks with it. What it
    holds is a number the *kernel* gave out, so it is only meaningful beside the run that gave it — the
    greeting says which run that was, and a mark from another one is dropped, with nothing guessed about
    it.

    A pure answer: it creates nothing, and the directory appears when a run first has a mark to keep.
    """
    return tree / MARKS / f"{_slug(session)}-{_digest(_about(address, session))}.json"


def _about(address: str, session: str) -> str:
    """One name for what a mark is about: where the kernel is, and which conversation.

    Joined with a byte no address and no session name can hold, so that no two of them can be rearranged
    into the same string — they are different kinds of name and only their order tells them apart.
    """
    return f"{address}\x00{session}"


def _slug(name: str) -> str:
    """A name a file may carry, from a session's own — and a fallback for a name with nothing in it."""
    return _NOT_A_SLUG.sub("-", name.lower()).strip("-")[:40].rstrip("-") or "session"


def _digest(name: str) -> str:
    """The half of the name that makes it one file: a session's own spelling, hashed."""
    return hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]


class _Spoken(History):
    """What this person *said* at the line: kept for this run, and in a file when there is one.

    An answer is not something somebody said — it answers a question the kernel asked, and ``y`` or a
    path coming back out of the arrow keys is noise. The case that turns this into a rule
    is :class:`~plyngent.wire.ask.Secret`: a password that scrolls back is a
    password on the screen, and a history file is a file that outlives the screen.

    So whether to keep something is a switch that is off while an answer is being read, and no filter over
    the text: a filter would have to *recognize* a secret, and nothing here can.

    What it holds is a *path*: the format is prompt_toolkit's ``FileHistory``, asked
    for by the line that needs it, and nothing— exists until the first line
    is kept.
    """

    _path: Path | None

    quiet: bool = False
    """Whether what is being read now is something to keep. One cursor, so one answer."""

    def __init__(self, path: Path | None = None) -> None:
        super().__init__()
        self._path = path

    @override
    def load_history_strings(self) -> Iterable[str]:
        """What was said in earlier runs, most recent first — none of it when there is no file."""
        return () if self._path is None else FileHistory(self._path).load_history_strings()

    @override
    def store_string(self, string: str) -> None:
        """Append one entry to the file — prompt_toolkit's own format, one block per message."""
        if self._path is None or self.quiet:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        FileHistory(self._path).store_string(string)

    @override
    def append_string(self, string: str) -> None:
        """Add a line to this run's recall, and to the file — unless it was an answer."""
        if not self.quiet:
            super().append_string(string)


def _turned(took: Took, text: str) -> Line:
    """What one turn at the cursor was, in the four cells this file's callers read.

    The console answers in one vocabulary because one screen has one set of ways to end a turn; this is
    where that vocabulary becomes the line's own, so nothing above has to know which widget drew it.
    """
    match took:
        case Took.SAID:
            return Typed(text)
        case Took.STEERED:
            return Steered(text)
        case Took.TAKEN:
            return Preempted(text)
        case Took.CANCELLED:
            return Cancelled()
        case Took.ENDED:
            return EndOfInput()


def _own_terminal() -> Terminal:
    """The console a prompt draws on when nobody handed it one: this process's own terminal.

    A script holding a program up to a pty has no client around to run a screen, so the prompt is the
    thing that says which terminal it is on — and asking for a line is what starts it drawing.
    """
    return Terminal(sys.stdout, sys.stderr, markdown=False, keys=create_input(sys.stdin))


class PromptEditor:
    """The cursor on a real terminal, drawn by the one application that owns it.

    Four rules are deliberate:
    Four rules are deliberate:

    * **A prompt is a row of the terminal, like the region is.** Events may own a file — a run with
      ``1>answer`` is a run whose transcript is that file — but there is one cursor, and it belongs to the
      console (:class:`plyngent.cli.terminal.Terminal`), which is where an answer grows too.
    * **A question goes first.** It preempts a line by taking the line down and keeping what was typed,
      and the line loop gets :class:`Preempted` — so nothing typed is lost, and a line read that starts
      afterwards waits for the question to finish, and never races it for the cursor.
    * **A composed message comes back through the same four cells.** ``/submit`` opens the human's own
      editor; an empty or aborted draft is the same thing as an interrupted line.
    * **Only what was said is remembered.** The line loop's own lines go into this session's history
      file; a question's answer does not, and a secret never does (:class:`_Spoken`).

    What is *here* is the policy and none of the drawing: which line answers which question, what to
    suggest, what a menu's answer is worth as a line, and when the cursor may be taken. The rows, the
    keys and the one application are the console's, because a terminal has exactly one of each.
    """

    _focus: str
    _history: _Spoken
    _screen: Terminal
    _completer: SlashCompleter | None
    _cursor: asyncio.Lock
    _wanted: int
    _free: asyncio.Event
    _resume: str

    def __init__(
        self,
        *,
        session: str,
        screen: Terminal | None = None,
        catalog: Catalog | None = None,
        history: Path | None = None,
        root: Path | None = None,
    ) -> None:
        self._focus = session
        self._history = _Spoken(history)
        # A prompt with no screen handed in draws on this process's own terminal, which is what a script
        # holding a program up to a pty gets for free. A client that owns the terminal hands its console
        # over instead: one application per terminal, and the editor must not be a second one.
        self._screen = screen if screen is not None else _own_terminal()
        self._cursor = asyncio.Lock()
        self._wanted = 0
        self._free = asyncio.Event()
        self._free.set()
        self._resume = ""
        # What the line recalls and what it completes is this editor's answer; the row it is drawn on is
        # the console's. A history of what was said, and the words a slash command may become. The
        # completer is kept because its names are refreshed from outside (:meth:`retold`), and one the
        # console held alone would be a copy nothing could tell.
        self._completer = SlashCompleter(catalog, root) if catalog is not None else None
        self._screen.edit_with(history=self._history, completer=self._completer)

    async def read_line(self) -> Line:
        """Read what was typed — one line, or several — or say what took the cursor away from it."""
        await self._free_cursor()
        async with self._cursor:
            resume, self._resume = self._resume, ""
            took, text = await self._screen.read(message=self._message(), default=resume)
            return _turned(took, text)

    async def ask(self, question: AnyAsk) -> AnyAnswer:
        """Take the cursor, ask, and ask again while the line does not answer the question."""
        self._wanted += 1
        self._free.clear()
        taken = ""
        try:
            taken = self._screen.take_back()
            async with self._cursor:
                while True:
                    line = await self._read_answer(question, taken)
                    answer = answer_to(question, line)
                    if answer is not None:
                        return answer
        finally:
            self._resume = taken
            self._wanted -= 1
            if not self._wanted:
                _ = self._free.set()

    async def compose(self) -> Line:
        """Let the human write the message in their own editor, and come back with what they wrote.

        A message that wants paragraphs wants an editor, and a one-line prompt would be a worse editor,
        never a simpler command. An empty draft and a failed editor are both *nothing to send*.
        Nothing composed here is remembered either: it was not typed at the line, and a recalled
        message should be one that can be edited where it is recalled from.
        """
        self._wanted += 1
        self._free.clear()
        try:
            async with self._cursor:
                return await self._composed()
        finally:
            self._wanted -= 1
            if not self._wanted:
                _ = self._free.set()

    def let_go(self) -> None:
        """Take the question down, because it has been answered somewhere else.

        What comes back is the answer a question gets when nobody was there to read it, and a caller that
        asked somewhere else throws that answer away. Only a question is ever taken back: a line being
        typed is not one — a person typing is a person who is here — and the console keeps that rule.
        """
        self._screen.withdraw()

    async def close(self) -> None:
        """Give the terminal back, for a caller that made a screen of its own to draw on."""
        self._screen.close()
        await self._screen.settled()

    def stopped(self) -> bool:
        """Whether the press that answered this question also asked for the turn to stop, and forget it."""
        return self._screen.stopped()

    def retold(self, live: Live) -> None:
        """Hand the completer the names the kernel last said, when this editor has one."""
        if self._completer is not None:
            self._completer.retold(live)

    # -- taking the cursor ---------------------------------------------------------

    async def _free_cursor(self) -> None:
        """Wait while a question wants the cursor: one cursor, and a question goes first."""
        while self._wanted:
            _ = await self._free.wait()

    async def _read_answer(self, question: AnyAsk, taken: str) -> Line | Picked:
        """One line read *for* a question: a menu by arrow keys, no echo for a secret, a suggestion for the rest.

        Nothing read here is remembered: an answer is not something this person said, and the one kind
        of answer that must never be written down is the one nobody can see being typed.

        A menu is a several-row widget (:class:`~plyngent.cli.menu.Menu`) — the pointer moves with the
        arrows, Enter takes the highlighted one and, when several are wanted, Space checks them — because a
        row of choices drawn inside a one-line prompt runs off the edge of a narrow terminal and is then
        written as nothing at all. Every other question is a line, and a question that is about code has it
        written above the prompt first: the block goes straight to the same stream, because code that
        happens to look like markup is not markup and must not be read as any.
        """
        width, height = self._screen.width, max(1, self._screen.cap - 1)
        if isinstance(question, Selection):
            if read_on_its_own(question, width=width, height=height):
                return await self._review_menu(question)
            if question.executable_code:
                await self._said(question.executable_code, language=question.language)
            return await self._menu(question)
        if isinstance(question, Confirmation) and read_on_its_own(question, width=width, height=height):
            return await self._viewable(question)
        default, secret = _offer(question, taken)
        await self._said(code_block(question), language=question.language if isinstance(question, Confirmation) else "")
        with self._not_remembered():
            took, text = await self._screen.read(
                message=question_line(question, focus=self._focus, width=width, height=height),
                default=default,
                secret=secret,
                answering=True,
            )
        return _turned(took, text)

    async def _viewable(self, question: Confirmation) -> Line:
        """Ask about a block that is read on a screen of its own: two answers, and View between them.

        The block is not written above the prompt, which is the whole of what this shape is for: it is longer
        than the screen, and printing it would push the question off the top and leave the text in the
        scrollback after the answer. ``View`` is not one of the answers — it opens the text, gives the screen
        back, and asks the same question again. Keeping View selected makes a repeated Enter safe.
        """
        pointer = YES if question.default else NO
        while True:
            line = question_line(
                question, focus=self._focus, width=self._screen.width, height=max(1, self._screen.cap - 1)
            )
            took, picked = await self._screen.choose(
                question=line,
                options=READ_OPTIONS,
                multiple=False,
                default=pointer,
            )
            match took:
                case Took.SAID | Took.STEERED if picked.value == VIEW:
                    pointer = VIEW
                    reading = await self._screen.view(text=question.executable_code, language=question.language)
                    if reading is not Took.SAID:
                        return EndOfInput()
                case Took.SAID | Took.STEERED:
                    # Nothing binds the steer key at a question, so that cell never arrives here: a line
                    # given at a question is that question's answer, whichever key sent it.
                    return Typed("y" if picked.value == YES else "n")
                case Took.TAKEN | Took.ENDED:
                    return EndOfInput()
                case Took.CANCELLED:
                    return Cancelled()

    async def _review_menu(self, question: Selection) -> Line | Picked:
        pointer = VIEW
        while True:
            took, choice = await self._screen.choose(
                question=question.prompt,
                options=(VIEW, "Choose scope"),
                multiple=False,
                default=pointer,
            )
            if took is Took.CANCELLED:
                return Cancelled()
            if took is not Took.SAID:
                return EndOfInput()
            if choice.value == "Choose scope":
                return await self._menu(question)
            if await self._screen.view(text=question.executable_code, language=question.language) is not Took.SAID:
                return EndOfInput()

    async def _menu(self, question: Selection) -> Line | Picked:
        """One choice from a menu, by moving a pointer — several of them, by checking them — and what was
        written on a row.

        The answer comes back as the answer it is, and not as a line to be parsed back: what a person
        typed on after an option has no line-shaped spelling, and a list of picked rows has none either.
        A menu left without a pick is a cancelled question, which is what closing any other prompt is.
        """
        took, choice = await self._screen.choose(
            question=question_line(question, focus=self._focus),
            options=question.options,
            multiple=question.multiple,
            default=question.default,
        )
        match took:
            case Took.SAID | Took.STEERED:
                return Picked(
                    id=question.id,
                    value=choice.value,
                    values=choice.values,
                    wrote=choice.wrote,
                    by=By.HUMAN,
                )
            case Took.TAKEN | Took.ENDED:
                return EndOfInput()
            case Took.CANCELLED:
                return Cancelled()

    @contextmanager
    def _not_remembered(self) -> Generator[None]:
        """Read the next line without keeping it, in this run or in the file."""
        self._history.quiet = True
        try:
            yield
        finally:
            self._history.quiet = False

    async def _said(self, text: str, *, language: str = "") -> None:
        """Lines put above the prompt, on the stream the prompt itself draws on.

        Written: the prompt is not up when this is called, so there is no row to take over, and what
        arrives is exactly those characters — the same bytes the person is agreeing to. A block of code is
        not one of this frontend's kinds of line, so it is written as the plainest one it has, painted in
        the language the kernel said it was written in and with the same words either way.
        """
        if not text:
            return
        rows = code_spans(text, language)
        await self._screen.tell(*(Shown("".join(part for _, part in row), "assistant", spans=row) for row in rows))

    async def _composed(self) -> Line:
        """Run the human's editor on a scratch draft and read it back."""
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR")
        if not editor:
            _ = sys.stderr.write("No $VISUAL or $EDITOR is set, so there is no editor to compose in\n")
            return Cancelled()
        with tempfile.NamedTemporaryFile("w+", suffix=".md", delete=False, encoding="utf-8") as draft:
            path = Path(draft.name)
        async with self._screen.giving_way():
            text = await asyncio.to_thread(_edited, editor, path)
        return Typed(text) if text else Cancelled()

    def _message(self) -> str:
        """The prompt of an ordinary line: the session's name, so several of them are tellable apart."""
        return "" if self._focus == DEFAULT_FOCUS else f"[{self._focus}] "


class PlainEditor:
    """The cursor on something that is not a terminal: a pipe, a file, a script's standard input.

    The same three verbs and the same four cells, with the drawing taken out — and taking the drawing
    out is the whole of it: nothing here moves a cursor, so nothing here can be taken back, and two of
    the four cells become unreachable, and none is left unimplemented.

    * **A question is printed.** A file has no prompt to put it in, so the question goes to
      the notices stream and the next line answers it. A line that does not answer it gets the question
      again, which is the one thing this lane and a terminal do alike.
    * **A composed message is everything left in the file.** There is no editor to open, so the input
      itself is the draft, and an empty one is nothing to send.
    * **:class:`Preempted` cannot happen**: a question cannot take a cursor that does not exist, so a
      line read here is never cut short by one.
    * **:class:`Cancelled` cannot happen**, but nothing is lost by that: an interruption in this lane
      arrives as a *signal*,, and the loop answers a signal with the same stop the
      key makes (:func:`plyngent.cli.app._a_signal_is_a_stop`). A line read here is therefore never cut
      short — the read is still waiting when the turn it belonged to has stopped.
    * **Nothing is remembered**: history is what the arrow keys reach back for, and a file has no arrow
      keys. A pipe is a thing being read.

    The streams are handed in, and nothing is found: a file is a value, and the terminal's own two are the
    process's only because there is exactly one of them.
    """

    _focus: str
    _stream: TextIO
    _err: TextIO

    def __init__(self, *, session: str, stream: TextIO, err: TextIO) -> None:
        self._focus = session
        self._stream = stream
        self._err = err

    async def read_line(self) -> Line:
        """One line off the stream, or the end of it — the same goodbye a Ctrl+D is."""
        return _as_line(await asyncio.to_thread(self._stream.readline))

    async def ask(self, question: AnyAsk) -> AnyAnswer:
        """Print the question, and read lines until one of them answers it."""
        while True:
            _ = self._err.write(f"{question_text(question, focus=self._focus)}\n")
            _ = self._err.flush()
            answer = answer_to(question, await self.read_line())
            if answer is not None:
                return answer

    async def compose(self) -> Line:
        """Everything left on the stream, since there is no editor here to open."""
        draft = (await asyncio.to_thread(self._stream.read)).strip()
        return Typed(draft) if draft else Cancelled()

    def let_go(self) -> None:
        """Nothing to take back: this lane draws no prompt, and a run with no prompt has no second place to ask."""

    def stopped(self) -> bool:
        """Never: this lane has no key to press, and an interruption here arrives as a signal."""
        return False

    def retold(self, live: Live) -> None:
        """Nothing to tell: this lane completes nothing, because nothing here draws a list."""
        del live


def _as_line(text: str) -> Line:
    """What one ``readline`` came back with: a line without its newline, or the end of the input."""
    return EndOfInput() if not text else Typed(text.removesuffix("\n").removesuffix("\r"))


def _offer(question: AnyAsk, taken: str) -> tuple[str, bool]:
    """What to suggest for this question, and whether it is read without echo.

    A secret is never suggested, which is ordinary text the human was
    typing about something else. A text question offers back the line it interrupted, and loses nothing.
    A menu is answered by its own widget and never reaches here, but its case stays so the match is over
    every kind a question can be.
    """
    match question:
        case Confirmation(default=default):
            return _suggested_agreement(default=default), False
        case Selection(default=default):
            return default or taken, False
        case FreeText(default=default):
            return default if default is not None else taken, False
        case Secret():
            return "", True


def _suggested_agreement(*, default: bool | None) -> str:
    """The word that confirms the suggested answer to a yes/no, if one is suggested."""
    if default is None:
        return ""
    return "y" if default else "n"


def _edited(editor: str, path: Path) -> str:
    """Run the human's editor on the draft and read it back — off the loop, since a person may take a while.

    A draft that is empty, or an editor that failed, is nothing to send; the caller turns both into one
    answer, and no empty message is sent.
    """
    try:
        finished = subprocess.run([*shlex.split(editor), str(path)], check=False)
        return path.read_text(encoding="utf-8").strip() if finished.returncode == 0 else ""
    finally:
        path.unlink(missing_ok=True)
