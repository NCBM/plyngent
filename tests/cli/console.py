"""A console over a pipe: one application, for the tests that are about a prompt and not about a terminal.

The prompt is drawn by the one application that owns the terminal
(:class:`plyngent.cli.terminal.Terminal`), so a test that holds a pipe up to a prompt holds it up to a
console: the keys come from the pipe, the rows go into a buffer, and there is no device at all. That is the
same substitution the plain lane gets from a ``StringIO``, one layer down.

A console draws until it is told to stop, which is right for a run and wrong for a test: one test's screen
left drawing is the next test's second application, and prompt_toolkit has exactly one current one at a
time. So every console this makes is remembered here, and :func:`given_back` is the fixture that gives them
all back at the end of the test that made them.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

from prompt_toolkit.output.plain_text import PlainTextOutput

from plyngent.cli.terminal import Terminal

if TYPE_CHECKING:
    from prompt_toolkit.input import Input


_LIVE: list[Terminal] = []
"""Every console a test has put up and not yet given back."""


def console(keys: Input, stream: io.StringIO) -> Terminal:
    """The one application a prompt draws on, over this pipe and into this buffer.

    ``markdown`` is on so that the buffer is the *events* stream as well as the screen: an accepted line is
    written into the terminal's own history, and a test reads it back out of the same buffer the prompt was
    drawn on.
    """
    terminal = Terminal(stream, stream, markdown=True, keys=keys, output=PlainTextOutput(stream))
    _LIVE.append(terminal)
    return terminal


async def close_consoles() -> None:
    """Give back every console a test has put up and not yet shut down."""
    while _LIVE:
        terminal = _LIVE.pop()
        terminal.close()
        await terminal.settled()
