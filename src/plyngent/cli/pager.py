"""A block of text on a screen of its own: where a long question's code is read in full.

A question that is about code is answered by reading that code, and a script longer than the screen
cannot be read where the question stands: the block pushes the sentence off the top, and the terminal's
scrollback keeps it afterwards whether or not the person wanted it. So a long block leaves the transcript
altogether and is read here — one screen of rows, a status line, and the keys a reader already has in
their fingers from ``less``.

Only the reader is here: what the window shows, where it is, and what the status line says. A key belongs
to the application that reads it (:class:`plyngent.cli.terminal.Terminal`), as it does for the menu.

The text is kept whole and never re-flowed: what a person agrees to is the text they read, and a line the
pager rewrapped would be a line the kernel never sends.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent.cli.render import code_spans

if TYPE_CHECKING:
    from prompt_toolkit.formatted_text import StyleAndTextTuples


class Pager:
    """A window over a block of text, ``height`` rows tall, that a reader moves through.

    ``heading`` is the question this text is being read for, kept above the window so a person who scrolled
    to the bottom still knows what they are deciding.
    """

    def __init__(self, *, text: str, height: int, heading: str = "", language: str = "") -> None:
        self._lines: tuple[str, ...] = tuple(text.splitlines()) or ("",)
        self._height: int = max(1, height)
        self._heading: str = heading
        # Painted once, here: the window moves over rows and never over characters, so the pieces a row is
        # made of do not change while it is being read.
        self._painted: tuple[tuple[tuple[str, str], ...], ...] = code_spans(text, language)
        self._top: int = 0

    @property
    def lines(self) -> tuple[str, ...]:
        """The whole block, as the lines it is — what the window moves over."""
        return self._lines

    @property
    def top(self) -> int:
        """Which line stands at the top of the window."""
        return self._top

    @property
    def height(self) -> int:
        """How many rows of text the window has, not counting the heading or the status line."""
        return self._height

    def rows(self) -> tuple[str, ...]:
        """The lines the window shows, top to bottom."""
        return self._lines[self._top : self._top + self._height]

    def down(self, by: int = 1) -> None:
        """Move the window down, stopping where the last line is the last row — as ``less`` stops."""
        self._top = min(self._top + max(0, by), self._last())

    def up(self, by: int = 1) -> None:
        """Move the window up, stopping at the first line."""
        self._top = max(0, self._top - max(0, by))

    def page_down(self) -> None:
        """One screen further in: a person reads a page at a time, and a page is what there is room for."""
        self.down(self._height)

    def page_up(self) -> None:
        """One screen back."""
        self.up(self._height)

    def first(self) -> None:
        """Back to the top, where the block begins."""
        self._top = 0

    def last(self) -> None:
        """To the end, so the last line is the last row."""
        self._top = self._last()

    def status(self) -> str:
        """The one row that says where in the block this window is, and how to leave.

        A block that fits says so, and a block with one line still says which one: the number is the
        reader's place in the text, and "1-1 of 1" is that place.
        """
        shown = len(self.rows())
        first = self._top + 1 if shown else 0
        return f"lines {first}-{self._top + shown} of {len(self._lines)} — q goes back"

    def draw(self) -> StyleAndTextTuples:
        """The window as rows, with the heading above it and the status line below."""
        rows: StyleAndTextTuples = []
        if self._heading:
            rows.append(("class:question", f"{self._heading}\n"))
        for at in range(self._top, min(self._top + self._height, len(self._painted))):
            rows.extend(self._painted[at])
            rows.append(("", "\n"))
        rows.append(("class:status", f"{self.status()}\n"))
        return rows

    def _last(self) -> int:
        """The furthest the window may start: the last screenful, or the first line when a page holds all."""
        return max(0, len(self._lines) - self._height)
