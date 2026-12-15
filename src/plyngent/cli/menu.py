"""The list a question puts up: several rows, a pointer, and what a person wrote on them.

A prompt is one row and a menu is several, so the two cannot be the same widget: a list of choices written
into a one-line prompt runs off the edge of a narrow terminal and is drawn as nothing at all, which is
worse than a menu that did not draw. This is the several-row widget — the pointer moves with ``up`` and
``down``, ``enter`` takes the highlighted row, and typing writes on it.

**The highlighted row is its own editor.** An option is a word somebody offered, so it cannot be rewritten;
what a person may add is what comes after it, and the cursor at the end of that row is what says so. A
menu therefore ends with one row whose label is empty: that is the slot for an answer nobody offered, and
what is written in it is the whole of the answer. Tails are kept per row while the list is up, so moving
away and back finds what was written; the question ends and they are gone, and none of it is history.

When several may be taken, ``Tab`` checks the row the pointer is on: the space bar is a character a
person types, and what is typed into the last row comes back beside the checked ones.

Only the list is here: where the pointer is, what is checked, what has been written, and the rows that
draw them. A key belongs to the application that reads it, and this frontend has one for its whole
terminal (:class:`plyngent.cli.terminal.Terminal`), so the keys that move this pointer are the console's
and not a second application's.

The shape is the one a terminal list prompt has had for years (the ``inquirer`` family): a pointer, a
sign, and the choices under the question.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prompt_toolkit.formatted_text import StyleAndTextTuples


POINTER = "❯"  # noqa: RUF001 — the mark a terminal menu draws, not an angle bracket
"""The mark beside the choice the arrows are on, so a person knows what Enter would take."""
CHECKED = "●"
UNCHECKED = "○"
"""The two marks a menu that takes several draws, so a checked choice reads as checked."""
SIGN_WIDTH = 2
"""How many columns a check mark and its space take: what a row's text is pushed along by."""
PREFIX_WIDTH = 2
"""The pointer and the space after it, on every row."""


@dataclass(frozen=True, slots=True)
class Choice:
    """What a menu came back with: the rows taken, and what was written on them.

    ``value`` is the one row Enter took, ``values`` the rows that were checked, and ``wrote`` everything
    nobody offered — the tail of the highlighted row, or the last row's own text. One row taken and
    something written on it is both: the answer is that choice, and this is what a person added.
    """

    value: str | None = None
    values: tuple[str, ...] = ()
    wrote: str = ""


class Menu:
    """One list of choices, and what the person did to it.

    ``options`` is what is drawn and what is answered with: a menu's answer is the option's own text, so
    nothing above this has to know a list drew it. ``multiple`` is whether a row may be checked — the
    question's own fact, not this widget's opinion, which is why it is the caller's argument.

    Every verb here is a fact about the list and not about the screen: moving the pointer, checking one,
    writing on a row, and what Enter would answer. Drawing them is :meth:`draw`, where the cursor stands
    is :meth:`at`, and putting the rows on a terminal is the console's.
    """

    def __init__(
        self,
        *,
        question: str,
        options: tuple[str, ...],
        multiple: bool,
        default: str | None = None,
    ) -> None:
        self._question: str = question
        self._options: tuple[str, ...] = options
        self._multiple: bool = multiple
        self._labels: tuple[str, ...] = (*options, "")
        self._index: int = options.index(default) if default in options else 0
        self._checked: set[int] = {self._index} if multiple and default in options else set()
        self._tails: list[str] = [""] * len(self._labels)

    @property
    def _own(self) -> int:
        """The row with no label: the slot for an answer nobody offered."""
        return len(self._options)

    def up(self) -> None:
        """Move the pointer one row back, wrapping at the front: a menu is a ring, not a wall."""
        self._index = (self._index - 1) % len(self._labels)

    def down(self) -> None:
        """Move the pointer one row on, wrapping at the end."""
        self._index = (self._index + 1) % len(self._labels)

    def check(self) -> None:
        """Check or uncheck the row the pointer is on — only where several may be taken, and never the slot."""
        if self._multiple and self._index != self._own:
            self._checked.symmetric_difference_update({self._index})

    def typed(self, text: str) -> None:
        """Write *text* at the end of the highlighted row's tail; what cannot be typed writes nothing."""
        if text.isprintable():
            self._tails[self._index] += text

    def erase(self) -> None:
        """Take back the last character of the highlighted row's tail, and nothing of the label."""
        self._tails[self._index] = self._tails[self._index][:-1]

    def picked(self) -> Choice:
        """What Enter answers here: the row the pointer is on, or every checked one in the listed order.

        What was written goes back with it either way: the tail of the row the pointer is on for one
        choice, and the slot's own text for several — a list of picked rows has no tail of its own.
        """
        if self._multiple:
            return Choice(
                values=tuple(self._options[i] for i in sorted(self._checked)),
                wrote=self._tails[self._own],
            )
        if self._index == self._own:
            return Choice(wrote=self._tails[self._own])
        return Choice(value=self._options[self._index], wrote=self._tails[self._index])

    def at(self) -> tuple[int, int]:
        """Where the cursor stands, as (column, row): the end of what was written on the highlighted row."""
        sign = SIGN_WIDTH if self._multiple else 0
        label = self._labels[self._index]
        return PREFIX_WIDTH + sign + len(label) + len(self._tails[self._index]), 1 + self._index

    def draw(self) -> StyleAndTextTuples:
        """The menu as the lines it is: the question, then each row with its pointer, its sign and its tail."""
        rows: StyleAndTextTuples = [("class:question", f"{self._question}\n")]
        for index, label in enumerate(self._labels):
            pointer = POINTER if index == self._index else " "
            sign = (f"{CHECKED} " if index in self._checked else f"{UNCHECKED} ") if self._multiple else ""
            style = "class:pointer" if index == self._index else ""
            rows.append((style, f"{pointer} {sign}{label}{self._tails[index]}\n"))
        return rows
