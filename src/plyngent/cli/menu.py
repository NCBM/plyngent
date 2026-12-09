"""A menu on a terminal: what a person picks from, with the arrows and the space bar.

A prompt is one row and a menu is several, so the two cannot be the same widget: a list of choices written
into a one-line prompt runs off the edge of a narrow terminal and is drawn as nothing at all, which is
worse than a menu that did not draw. This is the several-row widget — the pointer moves with ``up`` and
``down``, ``enter`` takes the highlighted choice and, when several are wanted, ``space`` checks them.

Only the list is here: where the pointer is, what is checked, and the rows that draw it. A key belongs to
the application that reads it, and this frontend has one for its whole terminal
(:class:`plyngent.cli.terminal.Terminal`), so the keys that move this pointer are the console's and not a
second application's. What a person picks is still read in the same three words the rest of this front end
answers in — the chosen text, or a cancellation, or the end of input.

The shape is the one a terminal list prompt has had for years (the ``inquirer`` family): a pointer, a
sign, and the choices under the question.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prompt_toolkit.formatted_text import StyleAndTextTuples


POINTER = "❯"  # noqa: RUF001 — the mark a terminal menu draws, not an angle bracket
"""The mark beside the choice the arrows are on, so a person knows what Enter would take."""
CHECKED = "●"
UNCHECKED = "○"
"""The two marks a menu that takes several draws, so a checked choice reads as checked."""


class Menu:
    """One list of choices, and what the person did to it.

    ``options`` is what is drawn and what is answered with: a menu's answer is the option's own text, so
    nothing above this has to know a list drew it. ``multiple`` is whether the space bar means anything —
    the question's own fact, not this widget's opinion, which is why it is the caller's argument.

    Every verb here is a fact about the list and not about the screen: moving the pointer, checking one,
    and what Enter would answer. Drawing them is :meth:`draw`, and putting the rows on a terminal is the
    console's.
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
        self._index: int = options.index(default) if default in options else 0
        self._checked: set[int] = {self._index} if multiple and default in options else set()

    def up(self) -> None:
        """Move the pointer one choice back, wrapping at the front: a menu is a ring, not a wall."""
        self._index = (self._index - 1) % len(self._options)

    def down(self) -> None:
        """Move the pointer one choice on, wrapping at the end."""
        self._index = (self._index + 1) % len(self._options)

    def check(self) -> None:
        """Check or uncheck the choice the pointer is on — only where several may be taken."""
        if self._multiple:
            self._checked.symmetric_difference_update({self._index})

    def picked(self) -> str | tuple[str, ...]:
        """What Enter answers here: the highlighted choice, or every checked one in the listed order."""
        if self._multiple:
            return tuple(self._options[i] for i in sorted(self._checked))
        return self._options[self._index]

    def draw(self) -> StyleAndTextTuples:
        """The menu as the lines it is: the question, then each choice with its pointer and its sign."""
        rows: StyleAndTextTuples = [("class:question", f"{self._question}\n")]
        for index, option in enumerate(self._options):
            pointer = POINTER if index == self._index else " "
            sign = (f"{CHECKED} " if index in self._checked else f"{UNCHECKED} ") if self._multiple else ""
            style = "class:pointer" if index == self._index else ""
            rows.append((style, f"{pointer} {sign}{option}\n"))
        return rows
