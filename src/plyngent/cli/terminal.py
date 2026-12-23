"""The terminal this client holds: one application, two streams, and the rows that may still change.

A terminal has one cursor and this program writes on it from three sides: what the kernel said (events),
what this client has to say for itself (notices — a listing, a refusal, a line it could not parse), and
what the person is typing. They are three because a run whose events are going into a file still needs
somewhere to put a complaint and somewhere to put a prompt, but they are one *device* — and writing on a
device while a prompt is standing there is what turns a screen into half a picture. So the two streams,
the cursor they take turns on, the region an answer grows in, the line being typed and the menu a question
is put as are all here, in one object whose lane is one fact.

The cursor is held by the thing that already knows how: prompt_toolkit's own
:class:`~prompt_toolkit.application.Application`, and there is exactly **one** of them for the whole run.
That is not a detail of style. prompt_toolkit asks the terminal where its cursor is, and the answer comes
back on the input that application reads — so two applications sharing a terminal means one of them asks a
question it can never hear the answer to, and a region that cannot measure the room below the cursor is a
region that clips the end of the answer it is drawing. The shape is narrow on purpose, and every part of it
was measured on a real pty before it was written here — ``tests/cli/test_terminal.py`` is where that
measurement lives:

* **one application owns the terminal for the whole run**, and one input feeds it;
* **its layout holds only what may still change** — the block an answer is being written into, the line
  being typed, and a menu — and never more rows than the screen has actually left below the cursor;
* **every final row leaves through the application's own hand-over**, into the terminal's history, where
  nothing is taken back: a row said is a row said, and the count of them is not this program's to keep;
* **a reading hands the terminal to a program**, through that same hand-over: a configured pager or the
  client's own child pager knows how to read, and it can only be it that owns the keys of a screen it fills;
* **a prompt and a menu are rows of that same layout**, so the region goes when one of them stands and comes
  back afterwards, and the two never interleave. A write of this client's own goes through the same
  hand-over, which is how a row said while somebody is typing lands above the prompt.

Why a region at all, and not just rows: an answer arrives in pieces, and a piece is not a row. A row written
the moment its first fragment arrived would be a poem whose breaks are wherever the network split it. So the
block being written *stands* on the screen and is drawn again on each fragment — which is what a region is.

A line that arrives from somewhere else — a banner, a plugin, a library with a ``print`` in it — does not
know about the region, and is taken in by :meth:`Terminal.strays`, which is the library's own answer for
exactly that.

With no application running — a pipe, a redirected file, a test holding a buffer up to this — there is no
region, a write is a write, and the library's two hand-overs fall straight through, so the same code writes
plainly and the plain lane's bytes are what they always were.
"""

from __future__ import annotations

import asyncio
import io
import os
import shlex
import sys
import time
from contextlib import asynccontextmanager, contextmanager, suppress
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, cast

from prompt_toolkit import print_formatted_text
from prompt_toolkit.application import Application
from prompt_toolkit.application.run_in_terminal import in_terminal, run_in_terminal
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import DummyCompleter
from prompt_toolkit.data_structures import Point, Size
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import CompletionsMenu, Float, FloatContainer, HSplit, Layout
from prompt_toolkit.layout.containers import ConditionalContainer, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.processors import PasswordProcessor
from prompt_toolkit.output import ColorDepth, create_output
from prompt_toolkit.output.plain_text import PlainTextOutput
from prompt_toolkit.output.vt100 import Vt100_Output
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.utils import get_cwidth

from plyngent.cli.menu import Choice, Menu
from plyngent.cli.render import DEFAULT_WIDTH, STYLING, Painted, Shown, code_spans, styled

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Generator, Sequence
    from typing import TextIO

    from prompt_toolkit.completion import Completer
    from prompt_toolkit.formatted_text import StyleAndTextTuples
    from prompt_toolkit.history import History
    from prompt_toolkit.input import Input
    from prompt_toolkit.key_binding import KeyPressEvent
    from prompt_toolkit.key_binding.key_bindings import KeyBindingsBase
    from prompt_toolkit.key_binding.key_processor import KeyPress
    from prompt_toolkit.layout.processors import Processor
    from prompt_toolkit.output import Output


FLOOR = 2
"""How few rows the region will hold even on a screen that has said nothing: a block must be readable while
it is being written, and one row is not a block.
"""

PROMPT_ROWS = 1
"""How many rows under the region are not the region's: the line a person types on.

The prompt is drawn below the block, and a block that took this row would push the line it is being written
for off the screen.
"""

COMPLETION_ROWS = 8
"""How many rows a completion menu may open in, and the room the layout keeps for it while one is showing.

A float is drawn *inside* the layout, so a menu's rows are rows the layout was given and never rows it can
ask for. Nothing else in this layout is as tall as a menu, so one opened in what the block and the prompt
left — and while nothing stands in the region, that is one row. The room is therefore claimed by a window
of the layout itself, for as long as there is a completion to show (:meth:`_room_for_completions`).
"""

FRAME = 0.05
"""How long this screen leaves between two frames it lays out: twenty a second, which is more than a person
reads, and the same answer whatever a fragment's own rate is.
"""

COST = 4
"""How many times over a frame must be paid for before the next is asked for: a screen whose frame costs a
quarter of a second waits a second, so that drawing at all never becomes the work this client is doing.
"""

PRICED = 8
"""How many frames a frame's price is averaged over: one frame is a measurement, and a rate is a mean.

A frame costs what the block is long, so the price rises as an answer grows — and the one fragment that
closes a block writes it out as rows, which is a second kind of work in the same count. A pace taken from
either alone is a pace taken from an outlier.
"""

PLAIN: list[Processor] = []
"""What a line is drawn through when it is read as it is typed."""
SECRET: list[Processor] = [PasswordProcessor()]
"""The one processor a secret gets: what is typed is drawn as marks, and the text never reaches the screen."""


class Took(StrEnum):
    """What one turn at the cursor came back with: a value, or one of the three ways a turn can end early.

    ``TAKEN`` is the one that is not an end: a question arrived while a line was being typed, and what had
    been typed comes back with it, so nothing a person wrote is lost to a question that went first.
    """

    SAID = "said"
    TAKEN = "taken"
    CANCELLED = "cancelled"
    ENDED = "ended"
    STEERED = "steered"
    """Enter was pressed with the key that says a line to the turn in flight — the line is a message, and
    it was handed over to go now.
    """


def _believe_the_device(output: Output) -> None:
    """Stop asking the terminal where its cursor is, on a device that cannot answer.

    Every hand-over asks for a cursor position report and waits for the reply, because the library wants to
    know how much room it has below the cursor before it erases. A real terminal answers in a millisecond. A
    buffer that only *says* it is a terminal — a test's, a story's — answers nothing, so every write would
    cost the whole timeout and a captured screen would run much slower than the same screen on a device.

    ``responds_to_cpr`` is the output's own question and what it reads is ``isatty``, so the one thing that
    can be settled is settled where the lie would otherwise repeat: on a stream that said it is a terminal and
    has no descriptor behind it, ask nobody. A pty always has one, so a real terminal is never reached.
    """
    if not getattr(output, "responds_to_cpr", False):
        return
    try:
        _ = output.fileno()
    except AttributeError, OSError, ValueError:
        # No descriptor: this is a buffer with a terminal's answer to ``isatty``, and it will never reply.
        output.enable_cpr = False  # pyright: ignore[reportAttributeAccessIssue] — the flag is the library's own


def _output_for(stream: TextIO) -> Output:
    """The output a stream is written through: plain text when no terminal stands behind it.

    :func:`~prompt_toolkit.output.create_output` answers the same on POSIX, and on Windows it reaches
    for the console before asking whether the stream is one. A buffer or a redirected file is not, so
    the question is settled here for both.
    """
    if not stream.isatty():
        return PlainTextOutput(stream)
    return create_output(stream)


def _one_device(left: TextIO, right: TextIO) -> bool:
    """Whether these two streams are one terminal, which is what makes one proxy for them honest.

    :func:`~prompt_toolkit.patch_stdout.patch_stdout` sends *both* of the process's streams into one proxy,
    because above a prompt there is one column and one place for a line to land. That reasoning holds only
    while the two are one device: a run whose complaints are going into a file (``2>errors``) has said, by
    redirecting, that its two streams are two, and a line of this client's own may not be moved to the
    terminal because somebody else's would have been. So the question is asked of the device itself — same
    ``st_dev``, same ``st_ino`` — and a stream with nothing behind it answers no.
    """
    try:
        here = os.fstat(left.fileno())
        there = os.fstat(right.fileno())
    except AttributeError, OSError, ValueError:
        return False
    return (here.st_dev, here.st_ino) == (there.st_dev, there.st_ino)


def _pager(language: str) -> tuple[tuple[str, ...], bool]:
    """The program this machine reads a long block with, and whether the parent must color its input.

    A configured ``$PAGER`` keeps priority and receives the highlighted text because it may not know how to
    color anything. Without one, the client's own pager runs in its own process and colors the block from
    ``--language``; the parent therefore passes the text unchanged.
    """
    chosen = shlex.split(os.environ.get("PAGER", ""))
    colors = not os.environ.get("NO_COLOR")
    if chosen:
        return tuple(chosen), colors
    tint = language if colors else ""
    return (sys.executable, "-m", "plyngent.cli.builtin_pager", "--language", tint), False


def _colored_block(text: str, language: str) -> str:
    """Keep the approval bytes intact even when a lexer normalises line endings."""
    rows = code_spans(text, language)
    if "\n".join("".join(part for _, part in row) for row in rows) != text:
        return text
    stream = io.StringIO()
    output = Vt100_Output(stream, lambda: Size(rows=0, columns=0))
    for index, row in enumerate(rows):
        if index:
            output.write_raw("\n")
        for style, part in row:
            if style:
                output.set_attributes(STYLING.get_attrs_for_style_str(style), ColorDepth.DEPTH_8_BIT)
            output.write_raw(part)
            if style:
                output.reset_attributes()
    output.flush()
    return stream.getvalue()


def _onto(app: Application[None] | None) -> int | None:
    """The descriptor a child of this client writes on: the one behind the application's own output.

    A row of a child's goes where *this client's* rows go. ``None`` is a child that inherits, which is the
    plain lane: there the process's own descriptors are what is being written to.
    """
    output = getattr(app, "output", None)
    device = getattr(output, "stdout", None)
    fileno = getattr(device, "fileno", None)
    if fileno is None:
        return None
    try:
        return cast("int", fileno())
    except OSError, ValueError:
        return None


def _pieces(row: Shown, *, end: str) -> list[tuple[str, str]]:
    """One row as the fragments a painted stream takes, with ``end`` written after its last piece.

    A row is one fragment when nothing of it is styled further than its role, and one per run when an
    answer was laid out as the markdown it is. Either way the words are the row's own: what a person
    reads does not depend on how much of it is painted.
    """
    pieces = [list(piece) for piece in styled(row)]
    pieces[-1][1] += end
    return [(style, text) for style, text in pieces]


class Terminal:
    """One terminal this client holds: two streams on it, the region that may still change, and the cursor.

    ``events`` and ``notices`` are the two streams and they stay two — a run whose events are going into a
    file still has somewhere to put a complaint — but the *device* is one, so the region is drawn once and
    both streams are written through the same hand-over.

    One object for every side of that device, because "which lane" is one fact: with no terminal to own — a
    pipe, a redirected file, a test holding a buffer up to this — there is no region, a write is a write,
    every hand-over falls straight through, and nothing can be asked at a cursor. That is what keeps the
    plain lane's bytes the bytes they always were, and it is why nothing above this has to ask which lane it
    is on.

    ``keys`` is the terminal's own input, and handing it in is what makes this a terminal: an application
    with no input can draw, but it cannot hear the terminal answer, and the first thing it needs to know is
    how much room is left below the cursor. ``output`` is the same seam one step further out, and ``history``
    is what the arrow keys reach back for.
    """

    _events: TextIO
    _notices: TextIO
    _display: TextIO
    _markdown: bool
    _color: bool
    _outs: dict[TextIO, Output]
    _device: Output | None
    _app: Application[None] | None
    _rows: tuple[Shown, ...]
    _line: Buffer
    _editing: BufferControl
    _asking: bool
    _message: str
    _menu: Menu | None
    _answer: asyncio.Future[tuple[Took, object]] | None
    _kept: list[KeyPress]
    _stopped: bool
    _answerable: bool
    _drawing: asyncio.Task[None] | None
    _clock: Callable[[], float]
    _framed_at: float
    _pause: float
    _costs: tuple[float, ...]
    on_question_key: Callable[[], None] | None = None
    on_prompt: Callable[[], None] | None
    """What to tell whoever is keeping a picture of the rows when a prompt takes the screen: the rows it was
    holding have been read, and it may not draw them again afterwards."""
    on_stop: Callable[[], None] | None
    """What a key that asks for the whole turn to stop means. A key is this application's, so the key that
    stops the work arrives here whether a prompt is up or not — and with one application holding the terminal
    in raw mode, it is a key everywhere and no longer a signal."""

    def __init__(
        self,
        events: TextIO,
        notices: TextIO,
        *,
        color: bool = False,
        markdown: bool = False,
        history: History | None = None,
        completer: Completer | None = None,
        keys: Input | None = None,
        output: Output | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._events = events
        self._notices = notices
        # The stream this application's screen is: what a prompt leaves behind is written here, so a run
        # with its events going into a file does not grow the file a prompt at a time.
        self._display = events if markdown else notices
        self._markdown = markdown
        self._color = color
        # How often a frame may be laid out, and what the last one cost: a screen whose frames are read as
        # they are drawn is asked for one by the loop, so when it may be drawn belongs to the screen.
        self._clock = clock
        self._framed_at = 0.0
        self._pause = 0.0
        self._costs = ()
        self._outs = {}
        self._device = None
        self._app = None
        self._rows = ()
        self._asking = False
        self._message = ""
        self._menu = None
        self._reading: bool = False
        """Whether a pager has the terminal: a question that is being read has no answers to take back."""
        self._answer = None
        self._kept = []
        self._stopped = False
        self._answerable = False
        self._drawing = None
        self.on_prompt = None
        self.on_stop = None
        if keys is None:
            # No cursor to own: the plain lane writes to its two streams and nothing is taken back.
            self._line = Buffer()
            self._editing = BufferControl(self._line)
            return
        device = (_output_for(events) if markdown else _output_for(notices)) if output is None else output
        _believe_the_device(device)
        self._device = device
        # The line a person types is part of the same screen, so its buffer is this terminal's: the history
        # behind it, the completer in front of it, and the text an answer is suggested from all arrive from
        # the editor, which is the only object that knows what a question is.
        self._line = Buffer(
            multiline=True,
            complete_while_typing=True,
            history=history,
            completer=completer,
        )
        self._editing = BufferControl(self._line)
        self._app = Application(
            layout=Layout(
                FloatContainer(
                    HSplit(
                        [
                            Window(
                                FormattedTextControl(self._drawn),
                                # A row wider than the screen is several rows once the terminal has wrapped
                                # it, and the region has to count them: without this the text runs past the
                                # edge and the row that follows is drawn over its leftovers.
                                wrap_lines=True,
                                dont_extend_height=True,
                                height=lambda: Dimension(min=0, max=self.cap),
                            ),
                            ConditionalContainer(
                                Window(
                                    self._editing,
                                    dont_extend_height=True,
                                    height=Dimension(min=1),
                                    get_line_prefix=self._lead,
                                ),
                                filter=Condition(lambda: self._asking),
                            ),
                            ConditionalContainer(
                                Window(
                                    FormattedTextControl(
                                        self._choices,
                                        show_cursor=True,
                                        get_cursor_position=self._at_choice,
                                    ),
                                    dont_extend_height=True,
                                ),
                                filter=Condition(lambda: self._menu is not None),
                            ),
                            # The room a completion menu opens in. A float is drawn *inside* the layout, so
                            # this is not decoration: the rows a menu has are rows the layout was given,
                            # and without this one it has none of its own to draw in
                            # (:data:`COMPLETION_ROWS`).
                            Window(height=self._room_for_completions),
                        ]
                    ),
                    floats=[
                        Float(
                            xcursor=True,
                            ycursor=True,
                            transparent=True,
                            content=CompletionsMenu(
                                max_height=COMPLETION_ROWS,
                                scroll_offset=1,
                                extra_filter=has_focus(self._line),
                            ),
                        )
                    ],
                )
            ),
            full_screen=False,
            output=device,
            input=keys,
            key_bindings=self._keys(),
            style=STYLING,
            color_depth=None if color else ColorDepth.DEPTH_1_BIT,
        )

        self._app.key_processor.after_key_press += self._question_key

    def _question_key(self, _sender: object) -> None:
        if self._asking and self.on_question_key is not None:
            self.on_question_key()

    # -- what the rest of the program asks -------------------------------------------

    @property
    def width(self) -> int:
        """How wide the screen is this frame: a terminal says, and a stream that is not one is classic."""
        return DEFAULT_WIDTH if self._device is None else self._device.get_size().columns

    @property
    def cap(self) -> int:
        """How many rows the region may take: the screen's own height, less the row the prompt stands on.

        Ask the terminal how tall it is. What must not be asked is the renderer: it reports the rows
        *above* the layout, and the layout's height is what this number is deciding — read it back and the
        answer is simply the frame before this one, so the first frame drawn with a short block in it pins
        the region at :data:`FLOOR` for the rest of the run. That one number was three faults at once: an
        answer grew in two rows and was written out in full the moment a blank line closed it, a thought
        showed two rows of the five its region opens, and the completion menu had two rows to open in.

        A region taller than this is clipped at its *end* — the wrong end for an answer being written — so
        it is capped before it is ever handed over.
        """
        assert self._device is not None and self._app is not None, "the region is a terminal's, and there is none"
        return max(FLOOR, self._device.get_size().rows - PROMPT_ROWS - self._room_for_completions())

    def _room_for_completions(self) -> int:
        """The rows a completion menu is given, and none of them unless one is showing.

        A float is drawn inside the layout, so the rows a menu has are rows the layout asked for; a menu
        that asked for none of its own opened in whatever the block and the prompt left, which is one row
        while nothing stands in the region. Nothing is asked for when nothing is being completed, because
        a screen would otherwise keep that room out of the region for the whole run.
        """
        if not self._asking or not self._line.complete_state:
            return 0
        completions = self._line.complete_state.completions
        return min(COMPLETION_ROWS, max(0, len(completions)))

    def due(self) -> bool:
        """Whether this screen is ready to lay out another frame.

        A block being written is laid out again on every fragment that reaches it, and laying one out costs
        what the block is long — a stream that arrives in hundreds of fragments an answer a few rows at a
        time is thousands of layouts of the whole of it, and the loop that reads the kernel is the one
        paying for them. What a person sees, though, is one screen of it, and a person does not read twenty
        screens a second. So a frame is asked for at a rate and not per fragment (:data:`FRAME`), and a
        screen whose frame turns out to cost more than that is asked for one less often than that — as
        often as it can afford and not as often as fragments arrive (:data:`COST`). What arrives in between
        is not dropped: the text is gathered and laid out, whole, by the next frame that is drawn.

        A lane with no screen to own has nothing to lay out, so everything is due.
        """
        return self._app is None or self._clock() - self._framed_at >= self._pause

    def spent(self, seconds: float) -> None:
        """Say how long laying out the frame just asked for took, so the next one waits its own price.

        The price is averaged over the last few frames (:data:`PRICED`), because one frame is not a rate: a
        frame that happened to land on a garbage collection, or on the one fragment that closed a block and
        wrote it out, says nothing about the next one — and a screen that decided its whole pace from that
        single number would go quiet for a second after every such fragment and never come back.
        """
        if self._app is None:
            return
        self._framed_at = self._clock()
        self._costs = (*self._costs[-PRICED:], seconds)
        self._pause = max(FRAME, sum(self._costs) / len(self._costs) * COST)

    # -- living and dying ------------------------------------------------------------

    async def run(self) -> None:
        """Own the terminal until :meth:`close` is called; on the plain lane there is nothing to own.

        Run as a task beside the loop, for the reason the loop exists: the application is what draws, and the
        loop is what decides what there is to draw. A run that entered here would have to do its work inside
        the renderer's own callback.
        """
        app = self._app
        if app is None:
            return
        try:
            # Ctrl+C is this program's stop key, turned into a command before the loop starts, so this
            # application must not take the signal for itself: it would answer it with a keystroke nothing
            # reads, and the turn would go on.
            await app.run_async(handle_sigint=False)
        except EOFError:
            # The terminal went away under us: noticing that is the loop's business, not this one's.
            return

    async def started(self) -> None:
        """Wait until this application has the terminal, so the first row is drawn by it and not beside it."""
        app = self._app
        while app is not None and not app.is_running:
            if app.is_done:
                return
            await asyncio.sleep(0)

    def close(self) -> None:
        """Give the terminal back, and draw nothing more on it."""
        if self._app is not None and self._app.is_running:
            self._app.exit()

    async def settled(self) -> None:
        """Wait until this screen has stopped drawing: the last frame is written and the task is done."""
        drawing, self._drawing = self._drawing, None
        if drawing is None:
            return
        _ = drawing.cancel()
        _ = await asyncio.gather(drawing, return_exceptions=True)

    @contextmanager
    def strays(self) -> Generator[None]:
        """Take in whatever writes to this process's streams without going through the two here.

        A banner, a plugin, a library with a ``print`` in it: none of them knows about the region, and a line
        written straight to the terminal while it stands there is half a picture — the row lands in the
        middle of the region and the next frame draws over half of it. The library's own answer is
        :func:`~prompt_toolkit.patch_stdout.patch_stdout`, which keeps what was written until the line is
        whole and then hands it over the region, exactly as a write of this client's own is handed over.

        It is installed only where it is true, and there are two such conditions. The proxy replaces *the
        process's* two streams, so it can only take in a line that was written to them: a run whose events
        are going somewhere else — a story's buffer, a test's — is not asking about ``sys.stdout`` at all.
        And the proxy sends both streams into one place, so where they are *not* one device — a complaint
        somebody redirected into a file — installing it would move that complaint onto the terminal
        (:func:`_one_device`).
        """
        if self._app is None or self._events is not sys.stdout or not _one_device(sys.stdout, sys.stderr):
            yield
            return
        with patch_stdout():
            yield

    @asynccontextmanager
    async def giving_way(self) -> AsyncGenerator[None]:
        """Step out of the way of a program that wants the terminal to itself: an editor a person writes in.

        The library's own hand-over, and the one place that uses it: nothing of this client's may be drawn
        while somebody else has the terminal, and what was standing comes back afterwards.
        """
        async with in_terminal():
            yield

    # -- writing ---------------------------------------------------------------------

    async def hand_over(self, write: Callable[[], None]) -> None:
        """Run one write with the region out of the way, then put the region back where it was.

        This is the library's hand-over and not a hand-written erase: it knows what the region took, erases
        exactly that, and draws it again afterwards. With nothing running it runs the write and nothing else,
        which is the whole of the plain lane.
        """
        await run_in_terminal(write)

    async def paint(self, painted: Painted) -> None:
        """What the kernel said: the rows that are final, and the block still being said.

        A final row is written once and never touched again; a block is written again on every frame, in the
        region the application owns, so an answer grows where it stands. Both go out under the same hand, so
        a person never sees a half-drawn frame.

        The region goes *before* the rows are written: a frame is one statement about the screen, and what
        the block held has been decided by it — either committed, or replaced by what follows.

        A frame that changes nothing on the screen is not drawn at all. That is the difference between a
        fragment and a *drawn* fragment: a fragment the screen was not ready for arrives with the block
        exactly as the last frame left it (:meth:`plyngent.cli.render.Fold.push`), and taking the region
        down and putting the same rows back would be a frame of work for a screen that says the same thing.
        """
        if self._app is None:
            self._write(self._events, (*painted.lines, *painted.window))
            return
        if not painted.lines and painted.window[-self.cap :] == self._rows:
            return
        await self.show(())
        if painted.lines:
            await self.hand_over(lambda: self._write(self._events, painted.lines))
        await self.show(painted.window)

    async def say(self, *lines: Shown) -> None:
        """Whole rows on the events stream: a message nothing is being kept back from."""
        await self.paint(Painted(lines=lines))

    async def tell(self, *lines: Shown) -> None:
        """What this client has to say for itself: whole rows, on the notices stream.

        A region standing on the other stream comes down first: it is one screen, and a block this client may
        still draw again cannot be left standing under a row it did not draw.
        """
        if not lines:
            return
        if self._app is None:
            self._write(self._notices, lines)
            return
        await self.hand_over(lambda: self._write(self._notices, lines))
        await self.show(())

    async def show(self, rows: tuple[Shown, ...]) -> None:
        """Put the block that is still being written into the region, and draw it.

        Rows past what the screen has left are dropped from the *front*: what a reader of an answer needs is
        its end, and the front of a block that has outgrown the screen has already been read.
        """
        app = self._app
        if app is None or rows == self._rows:
            return
        self._rows = rows[-self.cap :]
        app.invalidate()

    def forget(self) -> None:
        """Stop claiming the region holds a block.

        A prompt draws its own row where the block stood, and what was above that row has been read. Those
        rows were never history, so there is nothing to take back once something has drawn below them; what
        is left is to let the region be empty.
        """
        self._rows = ()
        if self._app is not None:
            self._app.invalidate()

    # -- the cursor: one line, or one list -------------------------------------------

    async def _ensure_going(self) -> None:
        """Make the screen run, if it is not running already: asking for a line is asking for the screen.

        A client that owns a terminal runs it for the whole run (:meth:`run`), and a test or a script that
        hands this a pipe for its keys has nothing that would — so the first thing that needs a row is what
        starts drawing.
        """
        app = self._app
        if app is None or app.is_running:
            return
        if self._drawing is None or self._drawing.done():
            self._drawing = asyncio.create_task(self.run())
        await self.started()

    async def read(
        self,
        *,
        message: str,
        default: str = "",
        secret: bool = False,
        answering: bool = False,
    ) -> tuple[Took, str]:
        """Put one line up and come back with what was typed, or with why there is none.

        A line is a row of this application like the region is, so it is drawn where the region stood and
        the region comes back when it is done. What a question needs is one thing more than a line: the text
        an answer may be suggested from, which is the caller's, and the caller is handed the truth about how
        the read ended.

        A line that was sent becomes a row of the terminal's own history in the same breath, so what a
        person said is not a row that disappears once it has been read.

        ``answering`` says this line belongs to a question, which is a difference only for
        :meth:`withdraw`: a question may be taken down from outside, and a line a person is typing may not.
        """
        app = self._app
        assert app is not None, "a line is a terminal's, and there is none"
        await self._ensure_going()
        self._line.reset(document=Document(default, len(default)))
        await self._recalled()
        self._editing.input_processors = SECRET if secret else PLAIN
        self._message = message
        self._answerable = answering
        self._open()
        taken: tuple[Took, object] = (Took.ENDED, "")
        try:
            taken = await self._taken()
        finally:
            spoken = self._spoken(message, str(taken[1])) if taken[0] == Took.SAID and not secret else ()
            await self._close(accepted=spoken)
        return cast("Took", taken[0]), cast("str", taken[1])

    async def view(self, *, text: str, language: str = "") -> Took:
        """Let a person read one block of text, and say how the reading ended.

        A block is read by a pager — a program that knows how to read is better at it than this client is.
        A configured ``$PAGER`` is that program; without one the client runs its own pager in a child
        process (:func:`_pager`), which paints the block from the language itself. The terminal is handed over
        for the reading (:meth:`giving_way`) and taken back afterwards, so the conversation comes out of it
        exactly as it went in and nothing of the block reaches the scrollback. What a person answers *with* is
        never read from here: the pager's keys are the pager's.

        A pager that cannot start or that ends unsuccessfully leaves the block written out as rows, painted
        in the language it was said to be written in. That is not a reading — those rows are history the
        moment they are written — and it is what is left when no program held a screen.

        :attr:`Took.SAID` is a person who has finished reading; anything else is the reading being taken
        away, which the caller may not answer a question with.
        """
        app = self._app
        assert app is not None, "a pager is a terminal's, and there is none"
        await self._ensure_going()
        tint = language if self._color else ""
        program, colors = _pager(tint)
        self._open()
        self._reading = True
        try:
            color = self._color and colors and language
            if color and Path(program[0]).name == "less" and len(program) == 1:
                program = (*program, "-R")
            told = await self._read_by(program, _colored_block(text, language) if color else text)
        finally:
            self._reading = False
            await self._close()
        if told is None:
            await self._written(text, language)
            return Took.SAID
        return told

    async def _written(self, text: str, language: str) -> None:
        """The block as rows, which is what a person gets when no pager could read it."""
        rows = code_spans(text, language)
        await self.tell(*(Shown("".join(one for _, one in row), "assistant", spans=row) for row in rows))

    async def _read_by(self, program: Sequence[str], text: str) -> Took | None:
        """Borrow the terminal for one program, then take it back.

        The reading and being taken away are two things that can happen first, and both have to leave the
        terminal in this client's hands: a program still reading when the question is withdrawn is stopped
        with the rest of it, or the next frame would be drawn under it.
        """
        reading = asyncio.create_task(self._running(program, text))
        ending = asyncio.ensure_future(self._taken())
        try:
            done, _ = await asyncio.wait({reading, ending}, return_when=asyncio.FIRST_COMPLETED)
            if ending in done:
                return ending.result()[0]
            return Took.SAID if reading.result() else None
        finally:
            _ = ending.cancel()
            _ = reading.cancel()
            _ = await asyncio.gather(reading, return_exceptions=True)

    async def _running(self, program: Sequence[str], text: str) -> bool:
        """Run the pager on the block with the terminal given over to it.

        The hand-over is the library's and does the whole job: it erases the frame this client is drawing,
        detaches the keys, puts the terminal back in cooked mode for the child, and afterwards resets the
        renderer, asks the terminal where the cursor is, and draws the frame again. Doing any of that by hand
        is what leaves a question standing twice — the library re-anchors itself, and nothing else does.

        The child writes where *this client* writes and not where the process's first descriptor points: a run
        whose rows are painted on a device that was handed to it (a story's pty, a test's) has a ``print`` of
        the child's landing somewhere else entirely otherwise.

        Only a child that exited zero is a reading that finished; a failure returns ``False`` so the caller
        writes the block out instead. Withdrawal is the other task, and it ends the reading without an exit
        code meaning anything.
        """
        async with self.giving_way():
            where = _onto(self._app)
            try:
                child = await asyncio.create_subprocess_exec(
                    *program,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=where,
                    stderr=where,
                )
            except OSError:
                return False
            try:
                _ = await child.communicate(text.encode())
            except OSError:
                return False
            finally:
                if child.returncode is None:
                    with suppress(ProcessLookupError):
                        child.terminate()
                    try:
                        async with asyncio.timeout(0.5):
                            _ = await child.wait()
                    except TimeoutError:
                        with suppress(ProcessLookupError):
                            child.kill()
                        _ = await child.wait()
            return child.returncode == 0

    async def choose(
        self,
        *,
        question: str,
        options: tuple[str, ...],
        multiple: bool,
        default: str | None = None,
    ) -> tuple[Took, Choice]:
        """Put one list of choices up and come back with the choice, or with none and a reason.

        The list is left standing once it is answered, the way it always has been: the question a person
        answered and what they said to it are part of what the terminal says about the run.
        """
        app = self._app
        assert app is not None, "a menu is a terminal's, and there is none"
        await self._ensure_going()
        menu = Menu(question=question, options=options, multiple=multiple, default=default)
        self._menu = menu
        self._open()
        taken: tuple[Took, object] = (Took.ENDED, Choice())
        try:
            taken = await self._taken()
        finally:
            self._menu = None
            await self._close(accepted=self._listed(menu) if taken[0] == Took.SAID else ())
        return cast("Took", taken[0]), cast("Choice", taken[1])

    def take_back(self) -> str:
        """Take the line down, and give back what had been typed into it.

        A question goes first: a person typing is a person who is here, but a question is a call waiting on
        the kernel, and the row it needs is the row the line is using. What was typed is not lost — it comes
        back to the caller, which puts it back in front of the next line.
        """
        if not self._asking:
            return ""
        typed = self._line.text
        self._finish((Took.TAKEN, typed))
        return typed

    def withdraw(self) -> None:
        """Take a question down, because it was answered somewhere else.

        A line being typed at the prompt is not taken back: a person at the keyboard is not somebody to
        interrupt, and :meth:`take_back` is the verb for the case where a question really does go first.
        """
        if not self._asking:
            return
        if self._menu is not None or self._reading or self._answerable:
            self._finish((Took.ENDED, ""))

    def reading(self) -> bool:
        """Whether a pager has the terminal right now: the screen belongs to a program, and this client waits."""
        return self._reading

    def stopped(self) -> bool:
        """Whether a stop key answered a question since this was last asked, and forget it.

        Only a press that was *itself* the answer to a question is remembered (:meth:`_stop_asked`),
        so a caller reads this on the way out of the question it answered and nowhere later than that.
        """
        asked, self._stopped = self._stopped, False
        return asked

    def edit_with(self, *, history: History | None, completer: Completer | None) -> None:
        """Say what the line recalls and what it completes.

        The history is the editor's — what a person *said* is its own rule, and an answer is not one — and
        the completer is the grammar's. Neither is a fact about a terminal, so neither is settled here.
        """
        self._line.history = history if history is not None else InMemoryHistory()
        self._line.completer = completer if completer is not None else DummyCompleter()

    # -- the inside ------------------------------------------------------------------

    def _keys(self) -> KeyBindingsBase:
        """Every key this terminal answers to: the line's, the menu's, and the one that stops the work.

        One table for one application, drawn from three that never work at the same time: what a key means
        depends on what is standing and on nothing else, so each table says which rows it belongs to.
        """
        keys = KeyBindings()
        self._menu_keys(keys, choosing=Condition(lambda: self._menu is not None))
        self._stop_keys(keys)
        self._line_keys(keys, asking=Condition(lambda: self._asking))
        self._choice_keys(keys, choosing=Condition(lambda: self._menu is not None))
        self._idle_keys(keys, idle=Condition(lambda: not self._asking and self._menu is None))
        return keys

    def _menu_keys(self, keys: KeyBindings, *, choosing: Condition) -> None:
        """The one key a menu answers to that is not a key of its own: anything a person types.

        It stands in front of every other table, because a binding that comes later is the one that wins:
        a menu that took ``enter`` here would be a menu nothing could answer. What this one takes is what
        none of the others names — the letters a row is written with.
        """

        @keys.add(Keys.Any, filter=choosing)
        def _typed(event: KeyPressEvent) -> None:
            press = event.key_sequence[0]
            if not self._ask_stopped(press.key):
                assert self._menu is not None
                self._menu.typed(press.data)

    def _stop_keys(self, keys: KeyBindings) -> None:
        """The two keys that ask for the work to stop, which mean the same thing whatever is standing."""

        @keys.add("c-g")
        def _stop(event: KeyPressEvent) -> None:
            del event
            if self._stop_asked():
                # A question, so this press is what answers it: the stop travels with that answer.
                self._finish((Took.CANCELLED, ""))
                return
            if self.on_stop is not None:
                self.on_stop()
            if self._asking:
                # A line, a draft or a block being read: the press takes it down and the kernel has
                # already been told, because nothing here is a question to answer first.
                self._finish((Took.CANCELLED, ""))

        @keys.add("c-c")
        def _interrupt(event: KeyPressEvent) -> None:
            del event
            if self._asking:
                # At a question this is an *answer* — a no — and at a line it is a line not sent. Both are
                # the same cell, and the loop that asked reads it as the person's decision.
                self._finish((Took.CANCELLED, ""))
                return
            if self.on_stop is not None:
                self.on_stop()

    def _stop_asked(self) -> bool:
        """Take a stop key as it is pressed, and say whether a question is what it answers.

        A question is the only standing thing that has to be answered before the turn may stop: the
        press is remembered there and the answer carries it out (:meth:`stopped`), so the question is
        answered as an interruption and the stop follows it. Nothing else has a wait to be remembered
        for — a line is finished by the press itself and the loop that read it tells the kernel, and
        with nothing standing the kernel is told now. What outlived the question it was pressed at
        would be spent on whatever question is answered next, which is a turn stopped by a key nobody
        pressed.
        """
        if self._menu is not None or self._answerable:
            self._stopped = True
            return True
        return False

    def _line_keys(self, keys: KeyBindings, *, asking: Condition) -> None:
        """The keys of a line being typed: enter sends it, and alt-enter starts another row.

        Ctrl+T sends it as well, and says something else with it: the line belongs to the turn that is
        running, which is what a message said now cannot be — a second turn is refused while one runs.
        """

        @keys.add("c-d", filter=asking)
        def _given_up(event: KeyPressEvent) -> None:
            del event
            if self._line.text:
                _ = self._line.delete()
                return
            self._finish((Took.ENDED, ""))

        @keys.add("enter", filter=asking)
        def _send(event: KeyPressEvent) -> None:
            del event
            self._finish((Took.SAID, self._line.text))

        @keys.add("c-t", filter=asking)
        def _steer(event: KeyPressEvent) -> None:
            del event
            self._finish((Took.STEERED, self._line.text))

        @keys.add("escape", "enter", filter=asking)
        def _more(event: KeyPressEvent) -> None:
            del event
            self._line.insert_text("\n")

    def _choice_keys(self, keys: KeyBindings, *, choosing: Condition) -> None:
        """The keys of a menu: the arrows move the pointer, Tab checks it, and enter takes it.

        The letters a row is written with arrive through a catch-all that stands in front of this table
        (:meth:`_menu_keys`): the keys that do something here are named, and each is later than it.
        """

        @keys.add("enter", filter=choosing)
        def _choose(event: KeyPressEvent) -> None:
            del event
            assert self._menu is not None
            self._finish((Took.SAID, self._menu.picked()))

        @keys.add("up", filter=choosing)
        @keys.add("k", filter=choosing)
        def _up(event: KeyPressEvent) -> None:
            del event
            assert self._menu is not None
            self._menu.up()

        @keys.add("down", filter=choosing)
        @keys.add("j", filter=choosing)
        def _down(event: KeyPressEvent) -> None:
            del event
            assert self._menu is not None
            self._menu.down()

        @keys.add("tab", filter=choosing)
        def _check(event: KeyPressEvent) -> None:
            del event
            assert self._menu is not None
            self._menu.check()

        @keys.add("backspace", filter=choosing)
        @keys.add("c-h", filter=choosing)
        def _erase(event: KeyPressEvent) -> None:
            del event
            assert self._menu is not None
            self._menu.erase()

    def _ask_stopped(self, key: Keys | str) -> bool:
        """Whether this key asks for the work to stop, and what that means while a menu is up.

        A menu's catch-all is the last table in the application and takes every key, so the two keys that
        mean the same thing whatever is standing have to say what they mean here as well.
        """
        if key not in (Keys.ControlC, Keys.ControlG):
            return False
        if self._asking and self._stop_asked():
            self._finish((Took.CANCELLED, Choice()))
            return True
        if self.on_stop is not None:
            self.on_stop()
        return True

    def _idle_keys(self, keys: KeyBindings, *, idle: Condition) -> None:
        """What a key means when nothing is standing: it is kept for the next prompt, and that is all.

        The terminal is this application's for the whole run, and it is in raw mode for the whole run, so
        a key pressed between two lines has nowhere else to go: the line discipline is not holding it, and
        the library's own bindings for ``enter`` and the like have no buffer to act on. So every key is
        taken here and put back into the key processor when the next prompt opens — which is what the
        terminal itself would have done.

        Two things are not kept. The terminal's answer about where its cursor is is what this application
        asks for and must read, and the two keys that ask for the work to stop mean the same thing whether
        a prompt is up or not: a stop kept for later is a stop nobody asked for.
        """

        @keys.add(Keys.CPRResponse, eager=True)
        def _reported(event: KeyPressEvent) -> None:
            row, _ = map(int, event.data[2:-1].split(";"))
            event.app.renderer.report_absolute_cursor_row(row)

        @keys.add(Keys.Any, filter=idle, eager=True)
        def _kept(event: KeyPressEvent) -> None:
            press = event.key_sequence[0]
            if press.key in (Keys.ControlC, Keys.ControlG):
                # Nothing stands here, so nothing is answered and nothing is remembered for later: the
                # kernel is told now, and the next question a person answers is not a turn they stopped.
                if self.on_stop is not None:
                    self.on_stop()
                return
            self._kept.append(press)

    def _open(self) -> None:
        """Put whatever is about to be drawn up, and make the screen say so."""
        app = self._app
        assert app is not None
        self._asking = True
        # The rows a block was showing have been read: a prompt draws where they stood, and this client may
        # not draw them again once something has been written below them.
        self.forget()
        if self.on_prompt is not None:
            self.on_prompt()
        self._answer = asyncio.get_running_loop().create_future()
        if self._kept:
            kept, self._kept = self._kept, []
            app.key_processor.feed_multiple(kept, first=True)
            app.key_processor.process_keys()
        app.invalidate()

    async def _close(self, *, accepted: tuple[Shown, ...] = ()) -> None:
        """Take it all down, and make what was answered a row of the terminal's history on the way out.

        The row is written with the prompt already gone from the layout, so the screen goes straight from
        "a line being typed" to "a line that was said" without a frame showing both.
        """
        self._asking = False
        self._answerable = False
        self._answer = None
        self._editing.input_processors = PLAIN
        self._line.reset(document=Document())
        app = self._app
        if app is None:
            return
        if accepted:
            await self.hand_over(lambda: self._write(self._display, accepted))
        app.invalidate()

    def _spoken(self, message: str, text: str) -> tuple[Shown, ...]:
        """One line as the terminal's history reads it: the message, then what was typed under it."""
        under = " " * get_cwidth(message)
        return tuple(
            Shown(f"{message if at == 0 else under}{row}", "assistant") for at, row in enumerate(text.split("\n"))
        )

    def _listed(self, menu: Menu) -> tuple[Shown, ...]:
        """One list of choices as the terminal reads it afterwards: the question and the choices under it."""
        return tuple(Shown(piece[1].removesuffix("\n"), "assistant") for piece in menu.draw())

    async def _taken(self) -> tuple[Took, object]:
        """Wait for one of the keys above to say how this turn at the cursor ended."""
        assert self._answer is not None
        return await self._answer

    async def _recalled(self) -> None:
        """Put what was said before into the line, and let it land: an arrow key may arrive the next tick.

        The library fills this in from its own render callback, which is one turn of the loop too late
        here — the keys of a read are already queued when the prompt opens, so a person's first ``up``
        would find an empty working set and recall nothing. The task it starts is the library's own; this
        waits for it to have run.
        """
        self._line.load_history_if_not_yet_loaded()
        for _ in range(3):
            await asyncio.sleep(0)

    def _finish(self, answer: tuple[Took, object]) -> None:
        """Say how this turn ended — once: a second key on the same turn has nothing left to answer."""
        if self._answer is not None and not self._answer.done():
            if answer[0] == Took.SAID and self._menu is None:
                self._line.append_to_history()
            self._answer.set_result(answer)
            if self._app is not None:
                self._app.invalidate()

    def _write(self, stream: TextIO, lines: tuple[Shown, ...]) -> None:
        """Write whole rows to one stream and flush: a row is worth showing before the next one arrives.

        The text is all that is written when this lane is not painted, and the *same* text when it is: a role
        decides how a row looks and never what it says, so a story that reads bytes reads the same ones
        either way.
        """
        output = self._paint_for(stream) if self._color else None
        for line in lines:
            if output is None:
                _ = stream.write(f"{line.text}\n")
            else:
                written = FormattedText(_pieces(line, end="\n"))
                print_formatted_text(written, output=output, end="")
        if output is None:
            _ = stream.flush()
        else:
            output.flush()

    def _paint_for(self, stream: TextIO) -> Output:
        """The output one of these streams is painted through, made the first time a row is painted.

        One per stream and not one for both: an output is a buffer of its own, and two streams that happen to
        be the same device still end in different places when one of them was redirected.
        """
        found = self._outs.get(stream)
        if found is None:
            found = _output_for(stream)
            self._outs[stream] = found
        return found

    def _drawn(self) -> FormattedText:
        """The region as the rows it is: their pieces, and a newline that is the screen's own line."""
        rows = self._rows
        if not rows:
            return FormattedText([])
        pieces: list[tuple[str, str]] = []
        for at, row in enumerate(rows):
            pieces.extend(_pieces(row, end="" if at == len(rows) - 1 else "\n"))
        return FormattedText(pieces)

    def _lead(self, line_number: int, wrap_count: int) -> StyleAndTextTuples:
        """What stands before each row of the line: the message on the first, and its width's worth of room
        under it — a message of several rows is read as one message when the rows are indented alike."""
        if line_number == 0 and wrap_count == 0:
            return [("class:prompt", self._message)]
        return [("class:prompt-continuation", " " * get_cwidth(self._message))]

    def _invalidate(self) -> None:
        """Ask for one frame, now that what it draws has changed."""
        if self._app is not None:
            self._app.invalidate()

    def _choices(self) -> StyleAndTextTuples:
        """The menu, when one is up, and nothing at all otherwise."""
        menu = self._menu
        return [] if menu is None else menu.draw()

    def _at_choice(self) -> Point | None:
        """Where the cursor stands in the menu: the end of what was written on the highlighted row.

        A menu whose rows cannot be written on would still put the cursor on one of them, so the question
        itself is the row it falls back to — a cursor the reader cannot place is worse than one at the top.
        """
        menu = self._menu
        if menu is None:
            return None
        column, row = menu.at()
        return Point(x=column, y=row)
