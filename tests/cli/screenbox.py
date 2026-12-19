"""A terminal behind the bytes, so a claim about the screen can be made about the screen.

What this display sends is text and instructions mixed into one stream: ``\\x1b[A`` moves up a row,
``\\x1b[J`` clears from the cursor down, and neither is visible in the stream itself. Reading those bytes
as if they were a picture is how an answer comes to look like it was written twice — a plain-text copy of
a trajectory kept every escape sequence it contained, and the redrawn fragments all stayed in it. So this
module is the other half: it takes the bytes and answers what a person would have been looking at.

There are two boxes, because there are two lanes. **A pty** is the terminal lane: the size the display
reads off the device is the size the grid has, so the two cannot disagree about how wide a row is, and a
row wider than the screen is wrapped by the same rule the terminal wraps it with. **A file** is the plain
lane: no cursor, nothing ever taken back, and the rows are the lines that arrived.

A pty is a terminal, and a terminal answers: the box replies to a cursor-position request, from a reader of
its own. That matters because the application asks for one whenever it wants to know how much room it has,
and a harness that stayed silent would be measuring a prompt_toolkit that had given up on the answer.

Everything is POSIX here: a pty is a POSIX device. The file box works anywhere, which is what the plain
lane's tests use.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import io
import os
from typing import TYPE_CHECKING

from prompt_toolkit.data_structures import Size
from prompt_toolkit.utils import get_cwidth

if TYPE_CHECKING:
    from typing import Self

    from prompt_toolkit.input.vt100 import Vt100Input
    from prompt_toolkit.output.vt100 import Vt100_Output

if os.name != "nt":
    import fcntl
    import pty as _pty
    import struct
    import termios

    def _resize(master: int, *, width: int, height: int) -> None:
        """Tell the device how big it is, so that what is asked of it and what is drawn agree."""
        _ = fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))

else:  # pragma: no cover - a pty is a POSIX device, and this is the whole of Windows' difference
    _pty = None

SUPPORTED = _pty is not None
"""Whether this machine has a pty, which is whether the terminal box can be opened at all."""

WIDTH = 80
"""How wide the boxes are by default: what :data:`plyngent.cli.render.DEFAULT_WIDTH` calls the classic."""

HEIGHT = 24
"""How tall they are: a screen, and the depth at which history starts scrolling off the top."""

DEFAULT_COLUMNS = WIDTH
DEFAULT_ROWS = HEIGHT
"""The same two under the names a screen has, for the reader that is not a test but a story's buffer."""

_CPR = "\x1b[6n"
"""What a terminal is asked, and what it answers: where the cursor is (``CSI 6n`` / ``CSI r ; c R``)."""


class Grid:
    """What a terminal would be showing, from the bytes it was sent.

    Only what this display actually writes is understood: a carriage return, a line feed, a backspace, the
    four cursor moves, the two erases, and the alternate screen. Anything else — a color, a mode, a title —
    is read far enough to know it is not one of those, and then dropped, because it changes nothing about
    which character stands in which cell.

    A full row leaves the cursor *on* its last cell with a wrap pending, which is the terminal's own rule
    and the reason a row exactly as wide as the screen is not two rows: the next character, not this one,
    is what moves down.

    The alternate screen is a second buffer and nothing more: what stood on the first is kept as it was, with
    its own cursor, and coming back puts both back. Whichever of the two is showing is ``self._rows``, so
    every write below goes to the screen and none of it has to ask which screen that is.
    """

    width: int
    height: int
    row: int
    col: int
    _rows: list[list[str]]
    _other: list[list[str]] | None
    _other_caret: tuple[int, int, bool]
    _wrap: bool

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.row = 0
        self.col = 0
        self._rows = [[" "] * width for _ in range(height)]
        self._other = None
        self._other_caret = (0, 0, False)
        self._wrap = False

    def caret_at_the_bottom(self) -> None:
        """Put the cursor where a shell leaves it: on the last row, which is where a run begins.

        This is the position a terminal answers "one row below the cursor" from, and it is not a fact
        about this program at all — it is the screen the program was started on. What stands above is
        everything the person was doing before, and none of it is this client's to draw over.
        """
        self.row, self.col, self._wrap = self.height - 1, 0, False

    @property
    def alternate(self) -> bool:
        """Whether what stands on this grid is the alternate screen."""
        return self._other is not None

    def feed(self, text: str) -> None:
        """Put one stretch of what a terminal was sent onto the screen."""
        at = 0
        while at < len(text):
            char = text[at]
            if char == "\x1b":
                at = self._escape(text, at)
                continue
            if char == "\r":
                self.col, self._wrap = 0, False
            elif char == "\n":
                self._down()
            elif char == "\b":
                self.col, self._wrap = max(0, self.col - 1), False
            elif char >= " ":
                self._put(char)
            at += 1

    def standing(self) -> list[str]:
        """The rows on the screen, in order, with trailing blank rows dropped.

        A blank row *between* two others is kept: markdown sets a paragraph apart with one, and the screen
        that a person reads has it there.
        """
        rows = ["".join(row).rstrip() for row in self._rows]
        while rows and not rows[-1]:
            _ = rows.pop()
        return rows

    def _escape(self, text: str, at: int) -> int:
        """Read one escape sequence, apply it if it moves the cursor or erases, and say where to go on."""
        if at + 1 < len(text) and text[at + 1] == "[":
            end = at + 2
            while end < len(text) and not ("\x40" <= text[end] <= "\x7e"):
                end += 1
            if end >= len(text):
                return len(text)
            self._control(text[at + 2 : end], text[end])
            return end + 1
        return at + 2

    def _control(self, params: str, final: str) -> None:
        """One ``CSI`` sequence: a number, sometimes two, and a letter saying what to do with them."""
        if params.startswith("?"):
            self._private(params[1:], final)
            return
        if final in "hlmnq":
            return
        numbers = [int(one) if one.isdigit() else 0 for one in params.split(";")] if params else []
        first = numbers[0] if numbers and numbers[0] else 1
        second = numbers[1] if len(numbers) > 1 else 1
        self._wrap = False
        if final == "A":
            self.row = max(0, self.row - first)
        elif final == "B":
            for _ in range(first):
                self._down()
        elif final == "C":
            self.col = min(self.width - 1, self.col + first)
        elif final == "D":
            self.col = max(0, self.col - first)
        elif final in "Hf":
            self.row = max(0, first - 1)
            self.col = max(0, second - 1)
        elif final == "J":
            self._erase_display(numbers[0] if numbers else 0)
        elif final == "K":
            self._erase_line(numbers[0] if numbers else 0)

    def _private(self, modes: str, final: str) -> None:
        """A ``CSI ? … h``/``l``: which private mode is set, and whether it is being set or cleared.

        One of them changes a cell. ``1049`` is the screen a program takes over, and asking for it is what
        keeps the history above from being drawn over; the rest — mouse tracking, bracketed paste, the
        cursor's shape — are read and dropped, like every other sequence that moves nothing.
        """
        if final not in "hl" or "1049" not in modes.split(";"):
            return
        self._alternate(final == "h")

    def _alternate(self, on: bool) -> None:
        """Show the other buffer, putting this one away with the cursor it was left at.

        What is put away comes back as it stood; what was left behind does not — taking the screen again is
        a blank screen, so the buffer let go of on the way out is dropped. A terminal does
        not nest these either: asking for the screen already showing changes nothing, which is what keeps a
        stray sequence from trading the two buffers for ever.
        """
        if on == (self._other is not None):
            return
        here = (self.row, self.col, self._wrap)
        if on:
            self._rows, self._other = [[" "] * self.width for _ in range(self.height)], self._rows
            self.row, self.col, self._wrap = 0, 0, False
        else:
            back, self._other = self._other, None
            self._rows = self._rows if back is None else back
            self.row, self.col, self._wrap = self._other_caret
        self._other_caret = here

    def _erase_display(self, mode: int) -> None:
        if mode == 2:
            self._rows = [[" "] * self.width for _ in range(self.height)]
        elif mode == 0:
            self._erase_line(0)
            for row in range(self.row + 1, self.height):
                self._rows[row] = [" "] * self.width

    def _erase_line(self, mode: int) -> None:
        if mode == 2:
            self._rows[self.row] = [" "] * self.width
        elif mode == 0:
            row = self._rows[self.row]
            for col in range(self.col, self.width):
                row[col] = " "

    def _put(self, char: str) -> None:
        """Write one character where the cursor is, in as many cells as it takes."""
        wide = get_cwidth(char)
        if wide <= 0:
            return
        if self._wrap or self.col + wide > self.width:
            self.col, self._wrap = 0, False
            self._down()
        row = self._rows[self.row]
        row[self.col] = char
        for extra in range(1, wide):
            if self.col + extra < self.width:
                row[self.col + extra] = ""
        self.col += wide
        if self.col >= self.width:
            self.col, self._wrap = self.width - 1, True

    def _down(self) -> None:
        """One row down, at the same column, scrolling the top off when the bottom is reached."""
        if self.row == self.height - 1:
            del self._rows[0]
            self._rows.append([" "] * self.width)
        else:
            self.row += 1


class Screenbox:
    """One screen this display may write on: a pty the application draws through, and the rows standing.

    The size the display reads off the device is the size the grid has, so a claim about a wrapped row is a
    claim about the same number of columns on both sides. ``terminal=False`` is the plain lane: a buffer,
    nothing ever taken back, and the rows are the lines that arrived.

    The two streams are one device here when they are one terminal, because that is what they are: what this
    client has to say for itself and what the kernel said are one screen, which is the whole reason a notice
    and a standing block take turns.

    The box answers cursor-position requests from a reader of its own — a terminal does, and the display asks
    whenever it wants to know how much room it has. ``watch()`` starts that reader; it is a task, so it has to
    be started inside the running loop and stopped with :meth:`close`.
    """

    stream: io.StringIO | io.TextIOWrapper
    width: int
    height: int
    answers: int
    _grid: Grid | None
    _opened: list[io.TextIOWrapper]
    _master: int
    _slave: int
    _sent: list[str]
    _decoder: codecs.IncrementalDecoder
    _reading: asyncio.Task[None] | None

    def __init__(self, *, width: int = WIDTH, height: int = HEIGHT, terminal: bool = True) -> None:
        self.width = width
        self.height = height
        self.answers = 0
        self._master = -1
        self._slave = -1
        self._sent = []
        self._reading = None
        if terminal:
            if _pty is None:  # pragma: no cover - Windows
                msg = "a pty is a POSIX device, so there is no terminal to open here"
                raise RuntimeError(msg)
            self._master, self._slave = _pty.openpty()
            _resize(self._master, width=width, height=height)
            os.set_blocking(self._master, False)
            self.stream = _writer(os.dup(self._slave))
            self._opened = [self.stream]
            self._grid = Grid(width, height)
        else:
            self.stream = io.StringIO()
            self._opened = [self.stream]
            self._grid = None
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def watch(self) -> None:
        """Start answering cursor-position requests, from a reader of this terminal's own."""
        if self._grid is not None:
            self._reading = asyncio.create_task(self._answer())

    def started_where_a_shell_leaves_the_cursor(self) -> None:
        """Say that this screen already holds what was said before the run, and the cursor is at its end."""
        assert self._grid is not None
        self._grid.caret_at_the_bottom()

    def output(self) -> Vt100_Output:
        """The output the display draws through: the size it reads is the size the grid has."""
        from prompt_toolkit.output.vt100 import Vt100_Output

        written = _writer(os.dup(self._slave))
        self._opened.append(written)
        return Vt100_Output(written, lambda: Size(rows=self.height, columns=self.width), term="xterm")

    def keys(self) -> Vt100Input:
        """The input a prompt reads keys from: the same device, another descriptor."""
        from prompt_toolkit.input.vt100 import Vt100Input

        read = _reader(os.dup(self._slave))
        self._opened.append(read)
        return Vt100Input(read)

    def standing(self) -> list[str]:
        """The rows on the screen now, with trailing blank rows dropped."""
        if self._grid is None:
            assert isinstance(self.stream, io.StringIO)
            return self.stream.getvalue().splitlines()
        self._absorb()
        return self._grid.standing()

    def type(self, text: str) -> None:
        """Type on this terminal, the way a person does: down the same device, from the other end."""
        _ = os.write(self._master, text.encode())

    def raw(self) -> str:
        """Everything written to this device so far, escape sequences and all.

        For the one claim that is about bytes: that the plain lane was handed no escape code
        at all.
        """
        if self._grid is None:
            assert isinstance(self.stream, io.StringIO)
            return self.stream.getvalue()
        self._absorb()
        return "".join(self._sent)

    async def settle(self, quiet: float = 0.15) -> None:
        """Wait until the screen has stopped changing, a quiet stretch at a time."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + QUIET
        # Only the responder can drain the PTY while a cursor request is pending.
        await asyncio.sleep(0.02)
        seen = self._snapshot()
        while loop.time() < deadline:
            await asyncio.sleep(quiet)
            now = self._snapshot()
            if now == seen:
                return
            seen = now

    def _snapshot(self) -> tuple[list[str], int]:
        if self._reading is not None:
            assert self._grid is not None
            return self._grid.standing(), self.answers
        return self.standing(), self.answers

    async def _answer(self) -> None:
        """Read what the terminal has been sent, put it on the grid, and answer every cursor request."""
        assert self._grid is not None
        while True:
            await asyncio.sleep(0.01)
            try:
                chunk = os.read(self._master, 65536)
            except BlockingIOError:
                continue
            except OSError:  # the far end is gone, and there is nothing left to read
                return
            if not chunk:
                return
            text = self._decoder.decode(chunk)
            self._sent.append(text)
            self._grid.feed(text)
            for _ in range(text.count(_CPR)):
                self.answers += 1
                _ = os.write(self._master, f"\x1b[{self._grid.row + 1};{self._grid.col + 1}R".encode())

    def _absorb(self) -> None:
        """Read what the terminal has been sent since the last look, when nothing is answering for it."""
        assert self._grid is not None
        while True:
            try:
                chunk = os.read(self._master, 65536)
            except BlockingIOError:
                return
            except OSError:
                return
            if not chunk:
                return
            text = self._decoder.decode(chunk)
            self._sent.append(text)
            self._grid.feed(text)

    def close(self) -> None:
        if self._reading is not None:
            self._reading.cancel()
            self._reading = None
        if self._master >= 0:
            # A pager killed while it held the device leaves the master closed, and flushing into it raises.
            for opened in self._opened:
                with contextlib.suppress(OSError):
                    opened.close()
            os.close(self._master)
            os.close(self._slave)
            self._master = self._slave = -1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_gone: object) -> None:
        self.close()


QUIET = 5.0
"""How long :meth:`Screenbox.settle` will wait for a screen to stop changing before it gives up."""


def _writer(fd: int):
    return os.fdopen(fd, "w", buffering=1, encoding="utf-8", errors="replace")


def _reader(fd: int):
    return os.fdopen(fd, "r", buffering=1, encoding="utf-8", errors="replace")
