"""A menu on a terminal: what a person picks from, with the arrows and the space bar.

A prompt is one row and a menu is several, so the two cannot be the same widget: a list of choices written
into a one-line prompt runs off the edge of a narrow terminal and is drawn as nothing at all, which is
worse than a menu that did not draw. This is the several-row widget — the pointer moves with ``up`` and
``down``, ``enter`` takes the highlighted choice and, when several are wanted, ``space`` checks them.

The shape is the one a terminal list prompt has had for years (the ``inquirer`` family): a pointer, a
sign, and the choices under the question. What is this build's own is that both streams are handed in, so
a test holds a pipe up to it the way the line editor's is held up, and that a menu answers in the same
three words the rest of this front end does — the chosen text, or a cancellation, or the end of input.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from prompt_toolkit.application import Application
from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import Window
from prompt_toolkit.layout.controls import FormattedTextControl

from plyngent.cli.render import STYLING

if TYPE_CHECKING:
    from prompt_toolkit.formatted_text import StyleAndTextTuples
    from prompt_toolkit.input import Input
    from prompt_toolkit.key_binding import KeyPressEvent
    from prompt_toolkit.key_binding.key_bindings import KeyBindingsBase
    from prompt_toolkit.output import Output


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

    Both streams are handed in rather than found, for the reason the line editor's are: a terminal is the
    process's own, and a test that holds a pipe up to this has no terminal at all.
    """

    def __init__(
        self,
        *,
        question: str,
        options: tuple[str, ...],
        multiple: bool,
        default: str | None = None,
        keys: Input | None = None,
        output: Output | None = None,
        stop: KeyBindings | None = None,
    ) -> None:
        self._question: str = question
        self._options: tuple[str, ...] = options
        self._multiple: bool = multiple
        self._index: int = options.index(default) if default in options else 0
        self._checked: set[int] = {self._index} if multiple and default in options else set()
        self._application: Application[str | tuple[str, ...] | None] = Application(
            layout=Layout(Window(FormattedTextControl(self._draw), always_hide_cursor=True)),
            key_bindings=self._bindings(stop),
            style=STYLING,
            input=keys,
            output=output,
            full_screen=False,
        )

    @property
    def application(self) -> Application[str | tuple[str, ...] | None]:
        """The application this menu draws with, so a caller can take it down from outside.

        An editor that asked somewhere else settles the menu the way prompt_toolkit settles any prompt:
        through its own exit, so the rows it drew are finished by the library that drew them.
        """
        return self._application

    async def run(self) -> str | tuple[str, ...] | None:
        """Put the menu up and come back with what was picked, or ``None`` when nothing was.

        A cancellation and the end of input both arrive as ``None`` here: every caller of this treats "no
        answer" the same way, and which key ended the menu is not a thing the answer carries.
        """
        return await self._application.run_async()

    def _bindings(self, stop: KeyBindings | None = None) -> KeyBindingsBase:
        """The keys a menu answers to: the arrows move, space checks, enter takes, and ctrl-c leaves.

        ``stop`` is the caller's own key table, merged in after this one's: the key that stops the whole
        turn is the editor's, and a menu that swallowed it would leave a person with the arrow keys and
        no way out of the question.
        """
        bindings = KeyBindings()

        @bindings.add("up")
        @bindings.add("k")
        def _up(event: KeyPressEvent) -> None:
            del event
            self._index = (self._index - 1) % len(self._options)

        @bindings.add("down")
        @bindings.add("j")
        def _down(event: KeyPressEvent) -> None:
            del event
            self._index = (self._index + 1) % len(self._options)

        @bindings.add("space")
        def _check(event: KeyPressEvent) -> None:
            del event
            if not self._multiple:
                return
            self._checked.symmetric_difference_update({self._index})

        @bindings.add("enter")
        def _take(event: KeyPressEvent) -> None:
            if self._multiple:
                event.app.exit(result=tuple(self._options[i] for i in sorted(self._checked)))
            else:
                event.app.exit(result=self._options[self._index])

        @bindings.add("c-c")
        @bindings.add("c-q")
        def _leave(event: KeyPressEvent) -> None:
            event.app.exit(result=None)

        return bindings if stop is None else merge_key_bindings([bindings, stop])

    def _draw(self) -> StyleAndTextTuples:
        """The menu as the lines it is: the question, then each choice with its pointer and its sign."""
        rows: StyleAndTextTuples = [("class:question", f"{self._question}\n")]
        for index, option in enumerate(self._options):
            pointer = POINTER if index == self._index else " "
            sign = (f"{CHECKED} " if index in self._checked else f"{UNCHECKED} ") if self._multiple else ""
            style = "class:pointer" if index == self._index else ""
            rows.append((style, f"{pointer} {sign}{option}\n"))
        return rows
