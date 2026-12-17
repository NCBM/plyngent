"""A pager shipped with the client: one process, one screen, and the block on stdin.

The client starts this module only when ``$PAGER`` is unset. It is an implementation detail rather than a
public command, so it has no help page and no promise about its arguments. Reading the block before the
screen starts keeps the content lane separate from the terminal that supplies the keys.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, final

from prompt_toolkit import Application
from prompt_toolkit.data_structures import Size
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.input import create_input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.output import ColorDepth, create_output
from prompt_toolkit.utils import get_cwidth

from plyngent.cli.render import STYLING, code_spans

if TYPE_CHECKING:
    from prompt_toolkit.key_binding import KeyPressEvent
    from prompt_toolkit.output import Output

_OPTION = 2
"""The option itself and its value, which is the whole hidden interface."""


def _language(argv: list[str]) -> str:
    """The syntax name the client passed; the hidden interface has one option and no help page."""
    if len(argv) >= _OPTION and argv[0] == "--language":
        return argv[1]
    return ""


def _wrapped(spans: tuple[tuple[str, str], ...], width: int) -> tuple[tuple[tuple[str, str], ...], ...]:
    """One logical row as the visual rows it takes, preserving each span's style at the wrap."""
    width = max(1, width)
    rows: list[list[tuple[str, str]]] = [[]]
    column = 0
    for style, text in spans:
        for char in text:
            if char == "\t":
                part = " " * (8 - column % 8)
                cells = len(part)
            else:
                part = char
                cells = get_cwidth(char)
            if column and cells and column + cells > width:
                rows.append([])
                column = 0
            if part:
                current = rows[-1]
                if current and current[-1][0] == style:
                    current[-1] = (style, current[-1][1] + part)
                else:
                    current.append((style, part))
                column += cells
    return tuple(tuple(row) or (("", ""),) for row in rows)


def _laid(text: str, language: str, width: int) -> tuple[tuple[tuple[str, str], ...], ...]:
    """The whole block as visual rows at this width."""
    rows: list[tuple[tuple[str, str], ...]] = []
    for spans in code_spans(text, language):
        rows.extend(_wrapped(spans, width))
    return tuple(rows)


@final
class _Pager:
    """The screen state: wrapped rows, the first visible one, and the keys that move it."""

    _text: str
    _language: str
    _output: Output
    _top: int
    _cache: dict[int, tuple[tuple[tuple[str, str], ...], ...]]
    _show: tuple[tuple[tuple[str, str], ...], ...]

    def __init__(self, text: str, language: str, output: Output) -> None:
        self._text = text
        self._language = language
        self._output = output
        self._top = 0
        self._cache = {}
        self._show = ()

    def _size(self) -> Size:
        size = self._output.get_size()
        return Size(rows=max(2, size.rows), columns=max(1, size.columns))

    def _rows(self, width: int) -> tuple[tuple[tuple[str, str], ...], ...]:
        if width not in self._cache:
            self._cache[width] = _laid(self._text, self._language, width)
        self._show = self._cache[width]
        return self._show

    @property
    def page(self) -> int:
        return max(1, self._size().rows - 1)

    def clamp(self, top: int) -> None:
        height = len(self._show) if self._show else self.page
        self._top = max(0, min(top, max(0, height - self.page)))

    def move(self, count: int) -> None:
        _ = self._rows(self._size().columns)
        self.clamp(self._top + count)

    def begin(self) -> None:
        _ = self._rows(self._size().columns)

    def body(self) -> FormattedText:
        rows = self._rows(self._size().columns)
        self.clamp(self._top)
        visible = rows[self._top : self._top + self.page]
        pieces: list[tuple[str, str]] = []
        for at, row in enumerate(visible):
            pieces.extend(row)
            if at < len(visible) - 1:
                pieces.append(("", "\n"))
        return FormattedText(pieces)

    def status(self) -> FormattedText:
        rows = self._rows(self._size().columns)
        self.clamp(self._top)
        total = len(rows)
        first = min(self._top + 1, total) if total else 0
        last = min(self._top + self.page, total)
        text = f" {first}-{last}/{total}  space/b page  g/G ends  q quit"
        return FormattedText([("ansibrightblack", text)])


def _quit(keys: KeyBindings) -> None:
    def stop(event: KeyPressEvent) -> None:
        event.app.exit(result=0)

    for key in ("q", "Q", "c-c", "escape"):
        _ = keys.add(key)(stop)


def _moving(keys: KeyBindings, pager: _Pager) -> None:
    def move(delta: int, *, pages: bool = False):
        def apply(_event: KeyPressEvent) -> None:
            pager.move(delta * pager.page if pages else delta)

        return apply

    for key in (" ", "pagedown", "c-f", "f"):
        _ = keys.add(key)(move(1, pages=True))
    for key in ("b", "pageup", "c-b"):
        _ = keys.add(key)(move(-1, pages=True))
    for key in ("down", "j"):
        _ = keys.add(key)(move(1))
    for key in ("up", "k"):
        _ = keys.add(key)(move(-1))


def _ends(keys: KeyBindings, pager: _Pager) -> None:
    def first(_event: KeyPressEvent) -> None:
        pager.clamp(0)

    def last(_event: KeyPressEvent) -> None:
        pager.clamp(1_000_000)

    for key in ("home", "g"):
        _ = keys.add(key)(first)
    for key in ("end", "G"):
        _ = keys.add(key)(last)


def _bindings(pager: _Pager) -> KeyBindings:
    keys = KeyBindings()
    _quit(keys)
    _moving(keys, pager)
    _ends(keys, pager)
    return keys


def main(argv: list[str]) -> int:
    """Read the block from stdin, then hold a screen until somebody leaves it."""
    text = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    language = _language(argv)
    colors = bool(language) and not os.environ.get("NO_COLOR")
    if not colors:
        language = ""
    output = create_output(always_prefer_tty=True)
    pager = _Pager(text, language, output)
    pager.begin()
    layout = Layout(
        HSplit(
            [
                Window(FormattedTextControl(pager.body, show_cursor=False), height=Dimension(min=1, weight=1)),
                Window(FormattedTextControl(pager.status, show_cursor=False), height=1, dont_extend_height=True),
            ]
        )
    )
    app: Application[int] = Application(
        layout=layout,
        full_screen=True,
        key_bindings=_bindings(pager),
        input=create_input(always_prefer_tty=True),
        output=output,
        style=STYLING,
        mouse_support=False,
        color_depth=None if colors else ColorDepth.DEPTH_1_BIT,
    )
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
