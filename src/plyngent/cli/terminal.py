"""The terminal this client holds: two streams on it, one region that may still change, and one owner.

A terminal has one cursor and this program writes on it from two sides: what the kernel said (events) and
what this client has to say for itself (notices — a listing, a refusal, a line it could not parse). They are
two streams, because a run whose events are going into a file still needs somewhere to put a complaint, but
they are one *device* — and writing on a device while a prompt is standing there is what turns a screen into
half a picture. So the two streams, the cursor they take turns on, and the region an answer grows in are all
here, in one object whose lane is one fact.

The cursor is held by the thing that already knows how: prompt_toolkit's own
:class:`~prompt_toolkit.application.Application`. The shape is narrow on purpose, and every part of it was
measured on a real pty before it was written here (the plan's §2.1):

* **one application owns the terminal for the whole run**;
* **its layout holds only what may still change** — the block an answer is being written into — and never
  more rows than are left on the screen;
* **every final row leaves through the application's own hand-over**, into the terminal's history, where
  nothing is taken back: a row said is a row said, and the count of them is not this program's to keep;
* **a prompt takes the terminal with the library's own hand-over**
  (:func:`~prompt_toolkit.application.run_in_terminal.in_terminal`), so the region is erased and drawn again
  around it and the two never interleave. A write of this client's own goes through the same hand-over, which
  is how a row said while somebody is typing lands above the prompt instead of inside it.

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
import os
import sys
from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING, cast

from prompt_toolkit import print_formatted_text
from prompt_toolkit.application import Application
from prompt_toolkit.application.run_in_terminal import run_in_terminal
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.output import ColorDepth, create_output
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.renderer import HeightIsUnknownError

from plyngent.cli.render import DEFAULT_WIDTH, STYLES, STYLING, Painted

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Generator
    from contextlib import AbstractContextManager
    from typing import TextIO

    from prompt_toolkit.input import Input, PipeInput
    from prompt_toolkit.output import Output

    from plyngent.cli.render import Shown


FLOOR = 2
"""How few rows the region will hold even on a screen that has said nothing: a block must be readable while
it is being written, and one row is not a block.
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


class Terminal:
    """One terminal this client holds: two streams on it, and the region that may still change.

    ``events`` and ``notices`` are the two streams and they stay two — a run whose events are going into a
    file still has somewhere to put a complaint — but the *device* is one, so the region is drawn once and
    both streams are written through the same hand-over.

    One object for both lanes, because "which lane" is one fact: with no terminal to own — a pipe, a
    redirected file, a test holding a buffer up to this — there is no region, a write is a write, and every
    hand-over falls straight through. That is what keeps the plain lane's bytes the bytes they always were,
    and it is why nothing above this has to ask which lane it is on.

    ``keys`` and ``output`` are the seam a test uses, the same one the line editor and the menu have: a
    terminal is the process's own, and there is exactly one, except when a test holds a pty up to this.
    """

    _events: TextIO
    _notices: TextIO
    _color: bool
    _outs: dict[TextIO, Output]
    _device: Output | None
    _quiet: AbstractContextManager[PipeInput] | None
    _app: Application[None] | None
    _rows: tuple[Shown, ...]

    def __init__(
        self,
        events: TextIO,
        notices: TextIO,
        *,
        color: bool = False,
        markdown: bool = False,
        keys: Input | None = None,
        output: Output | None = None,
    ) -> None:
        self._events = events
        self._notices = notices
        self._color = color
        self._outs = {}
        self._device = None
        self._quiet = None
        self._app = None
        self._rows = ()
        if not markdown:
            # No cursor to own: the plain lane writes to its two streams and nothing is taken back.
            return
        device = create_output(events) if output is None else output
        _believe_the_device(device)
        # The region takes no keys: every keystroke this program reads is the editor's, and an application
        # that also read the terminal would be a second reader of one stream. So its input is a pipe nobody
        # writes — it exists because an application must have one, and it stays quiet for the whole run.
        self._quiet = create_pipe_input() if keys is None else None
        held = self._quiet.__enter__() if self._quiet is not None else cast("Input", keys)
        self._device = device
        self._app = Application(
            layout=Layout(
                Window(
                    FormattedTextControl(self._drawn),
                    # A row wider than the screen is several rows once the terminal has wrapped it, and the
                    # region has to count them: without this the text runs past the edge and the row that
                    # follows is drawn over its leftovers.
                    wrap_lines=True,
                    dont_extend_height=True,
                    height=lambda: Dimension(min=0, max=self.cap),
                )
            ),
            full_screen=False,
            output=device,
            input=held,
            style=STYLING,
            color_depth=None if color else ColorDepth.DEPTH_1_BIT,
        )

    # -- what the rest of the program asks -------------------------------------------

    @property
    def width(self) -> int:
        """How wide the screen is this frame: a terminal says, and a stream that is not one is classic."""
        return DEFAULT_WIDTH if self._device is None else self._device.get_size().columns

    @property
    def cap(self) -> int:
        """How many rows the region may take: what is left of the screen below what has been said.

        The number is the renderer's and not an estimate: it knows how many rows stand above the region, and
        the difference from the screen's height is what is left. A region taller than that is clipped at its
        *end* — the wrong end for an answer being written — so it is capped before it is ever handed over.
        """
        assert self._device is not None and self._app is not None, "the region is a terminal's, and there is none"
        height = self._device.get_size().rows
        above = 0
        if self._app.renderer.height_is_known:
            try:
                above = self._app.renderer.rows_above_layout
            except HeightIsUnknownError:
                above = 0
        return max(FLOOR, height - above - 1)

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
        """
        if self._app is None:
            self._write(self._events, (*painted.lines, *painted.window))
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
        self._rows = rows[-self.cap :] if app.renderer.height_is_known else rows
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

    @asynccontextmanager
    async def aside(self) -> AsyncGenerator[None]:
        """Step out of the way: the region goes, and comes back when the prompt is done.

        A prompt draws the whole terminal itself, so nothing of this client's may be standing while it does —
        and the region's rows are a thing being shown and not a thing being said, which is why they go rather
        than being redrawn under the question.

        What this does **not** do is take the terminal with
        :func:`~prompt_toolkit.application.run_in_terminal.in_terminal`. That hand-over is one call at a
        time and chained: a prompt holds it for as long as somebody is typing, so a row arriving then would
        wait behind it for a keystroke that may never come. Writing through
        :meth:`hand_over` is what puts a row above a standing prompt — the same thing the library does for
        anything printed while a prompt is up.
        """
        self.forget()
        yield

    # -- the inside ------------------------------------------------------------------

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
                print_formatted_text(FormattedText([(STYLES[line.role], f"{line.text}\n")]), output=output, end="")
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
            found = create_output(stream)
            self._outs[stream] = found
        return found

    def _drawn(self) -> FormattedText:
        """The region as the rows it is: one styled fragment per line, and no newline after the last."""
        rows = self._rows
        if not rows:
            return FormattedText([])
        pieces: list[tuple[str, str]] = []
        for at, row in enumerate(rows):
            last = at == len(rows) - 1
            pieces.append((STYLES[row.role], row.text if last else f"{row.text}\n"))
        return FormattedText(pieces)
