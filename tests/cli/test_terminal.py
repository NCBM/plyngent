"""The terminal: two streams, one device, one owner, and one region that may still change.

A terminal has one cursor and this program writes on it from two sides — what the kernel said, and what this
client has to say for itself. This file is about the thing that makes those two one picture: an application
holds the terminal, final rows go into its history through the application's own hand-over, and the block
still being written stands in a region that is drawn again on every fragment. Everything that writes is here
— the two streams, the region, and the proxy that takes in a line written by something that is not this
client at all.

Nothing here asserts a byte. Every expectation is a list of rows that were standing, read back through
:mod:`tests.cli.screenbox` from the bytes a pty was sent — because a byte is not a row, and a plain-text copy
of a trajectory, where the escape sequences did nothing, is what once made one answer look written twice.

The first four tests are about *order*: what a write does on either side of the line that takes the screen.
The plain lane's tests are the guard on "a pipe's bytes do not change", and the last of them is the guard on
the guard: a redirected stream is still its own stream under the proxy. The rest are the region: a block that
grows, a block let go, a block replaced, and one text grown two ways.
"""

from __future__ import annotations

import asyncio
import io
import os
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, override

import pytest
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output.plain_text import PlainTextOutput

from plyngent.cli import markdown
from plyngent.cli.render import Painted, Shown
from plyngent.cli.terminal import COST, FRAME, PRICED, Terminal, Took
from tests.cli.screenbox import SUPPORTED, Grid, Screenbox

if TYPE_CHECKING:
    from prompt_toolkit.input import PipeInput

PATIENCE = 10.0
"""How long a prompt may take to draw or to come back before the test calls it a hang."""

TERMINAL = pytest.mark.skipif(not SUPPORTED, reason="a pty is a POSIX device; Windows would need a broker for it")
"""The terminal a person reads is a pty, so these are the tests that read one. The plain lane's test is not
one of them: a file has no cursor on any platform.
"""

PROMPT = "ask "
"""The prompt these tests draw."""
MARK = "ask"

WIDTH = 40
"""How wide these screens are: narrow enough that one line of an answer is more than one row."""

HEIGHT = 24
"""How tall they are: enough for a block and the history above it in one look."""


class _Runner(io.StringIO):
    """A stream that says it is a cursor, and is otherwise a buffer: for the tests that read it as it goes."""

    @override
    def isatty(self) -> bool:
        return True


async def _drawing(box: Screenbox) -> tuple[Terminal, asyncio.Task[None]]:
    """A terminal owning this box's, and the task that draws it.

    Both streams are this one device, which is what they are on a terminal: a notice and a block standing on
    the terminal take turns on one cursor, and that is the fact the tests below are about.
    """
    box.watch()
    terminal = Terminal(box.stream, box.stream, markdown=True, keys=box.keys(), output=box.output())
    drawing = asyncio.create_task(terminal.run())
    await terminal.started()
    await box.settle()
    return terminal, drawing


async def _done(terminal: Terminal, drawing: asyncio.Task[None]) -> None:
    terminal.close()
    _ = await asyncio.gather(drawing, return_exceptions=True)


async def test_with_no_prompt_up_a_line_just_goes_to_the_stream() -> None:
    """The plain lane's bytes do not change: with no application running, the hand-over is nothing."""
    events = io.StringIO()

    await Terminal(events, io.StringIO()).say(Shown("plain and unwrapped", "assistant"))

    assert events.getvalue() == "plain and unwrapped\n"


async def test_a_notice_on_the_plain_lane_goes_to_the_other_stream() -> None:
    """Two streams, one write each: the plain lane's separation is the whole reason there are two."""
    events, notices = io.StringIO(), io.StringIO()

    await Terminal(events, notices).tell(Shown("no command /nope here", "notice"))

    assert events.getvalue() == ""
    assert notices.getvalue() == "no command /nope here\n"


async def test_two_writes_at_once_are_two_lines_rather_than_one_cut_in_half() -> None:
    events = _Runner()
    terminal = Terminal(events, io.StringIO())

    await asyncio.gather(terminal.say(Shown("the first", "assistant")), terminal.say(Shown("the second", "tool")))

    assert events.getvalue() in {"the first\nthe second\n", "the second\nthe first\n"}, "whole lines, either order"


@TERMINAL
async def test_a_final_line_is_written_into_the_terminals_own_history() -> None:
    """A row that will never change goes above the region, where nothing takes it back."""
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.say(Shown("what the kernel said", "assistant"))
        await box.settle()

        assert box.standing() == ["what the kernel said"], "the row is on the terminal, exactly once"
        await _done(terminal, drawing)


@TERMINAL
async def test_a_block_still_being_written_grows_where_it_stands() -> None:
    """The region is drawn again on every fragment, so an answer grows and does not lengthen the terminal."""
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)

        await terminal.paint(Painted(window=(Shown("one", "assistant"), Shown("two", "assistant"))))
        await box.settle()
        assert box.standing() == ["one", "two"]

        await terminal.paint(Painted(window=(Shown("one two", "assistant"),)))
        await box.settle()
        assert box.standing() == ["one two"], "the rows of the last frame come back, and are written again"
        await _done(terminal, drawing)


@TERMINAL
async def test_a_final_line_takes_the_region_down_and_stays() -> None:
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.paint(Painted(window=(Shown("half a sentence", "assistant"),)))
        await box.settle()

        await terminal.say(Shown("Turn 1 finished", "notice"))
        await box.settle()

        assert box.standing() == ["Turn 1 finished"], "what is final is written once, where the block stood"
        await _done(terminal, drawing)


@TERMINAL
async def test_a_notice_on_the_other_stream_takes_the_region_down_too() -> None:
    """One terminal, so a block on one stream may not be left under a line written on the other."""
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.paint(Painted(window=(Shown("one", "assistant"),)))
        await box.settle()

        await terminal.tell(Shown("no command /nope here", "notice"))
        await box.settle()

        assert box.standing() == ["no command /nope here"], "the block comes down, and the notice stands in it"
        await _done(terminal, drawing)


@TERMINAL
async def test_a_viewport_is_let_go_and_leaves_nothing_behind() -> None:
    """``last5`` shows a thought and does not say it: what it showed is wiped rather than left standing."""
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.paint(Painted(window=(Shown("a thought", "thought"), Shown("and more", "thought"))))
        await box.settle()
        assert box.standing() == ["a thought", "and more"]

        terminal.forget()
        await box.settle()
        assert box.standing() == [], "nothing of the viewport stands"

        await terminal.paint(Painted(window=(Shown("later words", "assistant"),)))
        await box.settle()
        assert box.standing() == ["later words"], "and what follows is written where it began"
        await _done(terminal, drawing)


@TERMINAL
async def test_a_block_written_after_a_prompt_starts_below_it() -> None:
    """A prompt is a row of the same screen, so the region goes while it stands and comes back under it."""
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.paint(Painted(window=(Shown("half a sentence", "assistant"),)))
        await box.settle()

        async def answer() -> tuple[Took, str]:
            typing = asyncio.create_task(_later(box, "hello\r"))
            said = await asyncio.wait_for(terminal.read(message=PROMPT), timeout=PATIENCE)
            _ = await asyncio.gather(typing, return_exceptions=True)
            return said

        assert await answer() == (Took.SAID, "hello")
        await box.settle()
        assert box.standing() == [f"{PROMPT}hello"], "the block came down and the line took the terminal"

        await terminal.paint(Painted(window=(Shown("after the prompt", "assistant"),)))
        await box.settle()
        assert box.standing() == [f"{PROMPT}hello", "after the prompt"], "and the region came back below it"
        await _done(terminal, drawing)


@TERMINAL
async def test_a_row_exactly_as_wide_as_the_screen_is_taken_back_whole() -> None:
    """The row that fills the terminal to its last cell, where the cursor has nowhere to stand.

    A full row leaves the terminal's cursor on its last cell with a wrap pending, so the *next* character is
    what moves down and not this one. A count that reads the pending wrap as a row already taken comes up one
    short and leaves the block's front standing under everything written after it.
    """
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.paint(Painted(window=(Shown("x" * WIDTH, "assistant"),)))
        await box.settle()
        assert box.standing() == ["x" * WIDTH], "one row, filled to its last cell, and no row after it"

        await terminal.paint(Painted(window=(Shown("later", "assistant"),)))
        await box.settle()
        assert box.standing() == ["later"], "and it comes back whole, with nothing of it left behind"
        await _done(terminal, drawing)


@TERMINAL
async def test_a_row_wider_than_the_screen_is_taken_back_as_every_row_it_took() -> None:
    """One line is not one row: wider than the terminal, the terminal writes it as several."""
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        # Two cells a character, so this one line of forty characters is two rows of twenty.
        wide = "字" * WIDTH
        await terminal.paint(Painted(window=(Shown(wide, "thought"),)))
        await box.settle()
        assert box.standing() == ["字" * (WIDTH // 2), "字" * (WIDTH // 2)], "the terminal wrapped it onto two rows"

        await terminal.paint(Painted(window=(Shown("later", "assistant"),)))
        await box.settle()
        assert box.standing() == ["later"], "both rows came back, and neither is left standing"
        await _done(terminal, drawing)


@TERMINAL
async def test_a_block_gets_the_room_the_screen_has_and_not_the_rows_it_had_last_frame() -> None:
    """The region's height is the screen's answer, and never a read-back of the frame before it.

    A block shorter than the screen belongs on it whole. The height used to come from the renderer's
    "rows above the layout", and the layout's height is what this number is deciding — so the answer fed
    itself, and the first frame drawn with a short block in it pinned the region at
    :data:`plyngent.cli.terminal.FLOOR` for the rest of the run. That one number is three faults at once:
    an answer grows in two rows and is written out in full when its blank line closes it, the thinking
    shows two rows of the five its region opens, and the completion menu has two rows to open in.
    """
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        box.started_where_a_shell_leaves_the_cursor()
        terminal, drawing = await _drawing(box)
        rows = tuple(Shown(f"row {n}", "assistant") for n in range(HEIGHT - 4))

        await terminal.paint(Painted(window=rows))
        await box.settle()

        stood = [row for row in box.standing() if row.strip()]
        assert stood == [row.text for row in rows], (
            f"a block of {len(rows)} rows stands whole on a screen of {HEIGHT}, in the rows left over "
            f"from before: {stood}"
        )
        await _done(terminal, drawing)


@TERMINAL
async def test_the_completion_menu_opens_in_the_room_the_region_leaves_it() -> None:
    """A menu is drawn *inside* the layout, so the rows it opens in are the rows the region leaves.

    Nothing is standing in the region while a line is being typed, so the layout is as tall as the
    region's cap plus the prompt row — and a cap read back from the frame before it made that three rows,
    of which one row of prompt and one row of the menu's own offset left the menu a single row to open in.
    The menu was not at fault: it was drawing in the room it was given.
    """
    offered = WordCompleter([f"/word{number}" for number in range(6)])
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        box.started_where_a_shell_leaves_the_cursor()
        box.watch()
        terminal = Terminal(
            box.stream, box.stream, markdown=True, keys=box.keys(), output=box.output(), completer=offered
        )
        drawing = asyncio.create_task(terminal.run())
        await terminal.started()

        typing = asyncio.create_task(terminal.read(message=PROMPT))
        await box.settle()
        box.type("/")
        await box.settle()

        stood = [row for row in box.standing() if row.strip()]
        assert len(stood) >= 4, f"the menu opened in the rows the screen leaves it: {stood}"
        terminal.take_back()
        _ = await asyncio.gather(typing, return_exceptions=True)
        await _done(terminal, drawing)


@TERMINAL
async def test_a_block_read_on_its_own_screen_leaves_the_screen_as_it_was() -> None:
    """The pager fills the screen under the conversation and leaves nothing of itself behind.

    Nothing is written above the cursor while it stands, which is what keeps a long script out of the
    scrollback: the rows of the block are the renderer's own, and the renderer erases them when it goes.
    """
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.say(Shown("what the kernel said", "assistant"))
        await box.settle()

        reading = asyncio.create_task(terminal.view(text="first line\nsecond line", heading="run this script?"))
        await box.settle()
        stood = [row for row in box.standing() if row.strip()]

        assert stood[0] == "what the kernel said", "the conversation is still above it, and readable"
        assert "run this script?" in stood, "and the question it is being read for stands over the text"
        assert "first line" in stood, f"the block is on the screen of its own: {stood}"

        box.type("q")
        _ = await asyncio.wait_for(reading, timeout=PATIENCE)
        await box.settle()

        assert [row for row in box.standing() if row.strip()] == ["what the kernel said"], (
            "the screen came back as it stood, with nothing of the block on it"
        )
        await _done(terminal, drawing)


@TERMINAL
async def test_a_configured_pager_reads_the_block_and_the_conversation_comes_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``$PAGER`` set, the block is read by that program, on a terminal this client hands over.

    ``cat`` stands in for ``less``: what is being measured is the hand-over and the take-back, not how a
    pager draws. The block is the child's to write, so its rows land where it wrote them — a pager that keeps
    to the history leaves them there, and one that takes the whole screen leaves nothing — and what this
    client owes is the conversation neither lost nor said twice.
    """
    monkeypatch.setenv("PAGER", "cat")
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.say(Shown("what the kernel said", "assistant"))
        await box.settle()

        reading = asyncio.create_task(terminal.view(text="first line\nsecond line", heading="run this script?"))
        await _shows(box, "first line")
        stood = [row for row in box.standing() if row.strip()]
        assert "first line" in stood, f"the program was given the block: {stood}"
        assert "what the kernel said" in stood, "and the conversation is where the program left it"

        took = await asyncio.wait_for(reading, timeout=PATIENCE)
        await box.settle()

        assert took == Took.SAID, "a pager that ended on its own is a reading that finished"
        back = [row for row in box.standing() if row.strip()]
        assert back.count("what the kernel said") == 1, f"the conversation stands once: {back}"
        assert back[-2:] == ["first line", "second line"], f"and the block is where the pager wrote it: {back}"
        await _done(terminal, drawing)


@TERMINAL
@pytest.mark.skipif(shutil.which("less") is None, reason="the pager this machine would configure is not here")
async def test_a_full_screen_pager_gives_the_screen_back_with_nothing_of_the_block_on_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``less`` is the program most likely to be configured, and it takes the whole screen for the reading.

    That is what makes the block readable without ever being history: ``less`` enters the terminal's other
    screen, so the rows are the program's own and the screen comes back as this client left it.

    The reading ends with the pager's own quit key, which is the pager reading the keys — the point of
    handing the terminal over instead of drawing a pager of our own.
    """
    monkeypatch.setenv("TERM", os.environ.get("TERM") or "xterm")
    monkeypatch.delenv("LESS", raising=False)
    monkeypatch.setenv("PAGER", "less")
    text = "\n".join(f"line {one}" for one in range(1, 41))
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.say(Shown("what the kernel said", "assistant"))
        await box.settle()

        reading = asyncio.create_task(terminal.view(text=text))
        await _shows(box, "line 1")

        box.type("q")
        took = await asyncio.wait_for(reading, timeout=PATIENCE)
        await box.settle()

        assert took == Took.SAID, "the reading ended with the pager's own key"
        back = [row for row in box.standing() if row.strip()]
        assert back == ["what the kernel said"], f"the screen came back as it stood: {back}"
        await _done(terminal, drawing)


@TERMINAL
async def test_a_page_key_moves_the_window_and_the_status_line_says_where_it_is() -> None:
    """A block longer than the screen opens at its top, and the keys a reader of ``less`` has move it."""
    text = "\n".join(f"line {one}" for one in range(1, 61))
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)

        reading = asyncio.create_task(terminal.view(text=text))
        await box.settle()
        first = [row for row in box.standing() if row.strip()]
        assert first[0] == "line 1", f"a block opens where it begins: {first[:3]}"
        assert first[-1].startswith("lines 1-") and first[-1].endswith("of 60 — q goes back"), (
            f"and the last row says which lines these are: {first[-1]!r}"
        )

        box.type(" ")
        await box.settle()
        paged = [row for row in box.standing() if row.strip()]
        assert paged[0] != "line 1", "the window moved a page on"
        assert paged[-1].startswith("lines ") and paged[-1].endswith("of 60 — q goes back")

        box.type("q")
        _ = await asyncio.wait_for(reading, timeout=PATIENCE)
        await _done(terminal, drawing)


@TERMINAL
async def test_a_read_of_a_block_too_long_for_the_screen_keeps_its_end() -> None:
    """The region is capped at what is left, and the cap is applied at the *front*: an answer is read at its end."""
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        rows = tuple(Shown(f"row {n}", "assistant") for n in range(HEIGHT + 10))

        await terminal.paint(Painted(window=rows))
        await box.settle()

        stood = box.standing()
        assert f"row {len(rows) - 1}" in stood, "the end of the block is on the terminal"
        assert "row 0" not in stood, "and its front is what was dropped"
        assert len(stood) <= HEIGHT, "the region never takes more rows than the terminal has"
        await _done(terminal, drawing)


@TERMINAL
async def test_two_fragmentations_of_one_text_leave_the_same_screen() -> None:
    """However an answer was cut up on its way here, what stands when it is done is the answer."""
    text = "a paragraph of an answer\n\n • a bullet\n\nand the last line of it"
    whole = tuple(Shown(row, "assistant") for row in markdown.lines(text, width=WIDTH - 1))
    assert len(whole) > 4, "the text is long enough that a fragment lands inside a block"

    screens: dict[str, list[str]] = {}
    for name, cuts in {"all at once": (), "a character at a time": range(1, len(text))}.items():
        with Screenbox(width=WIDTH, height=HEIGHT) as box:
            terminal, drawing = await _drawing(box)
            for cut in cuts:
                window = tuple(Shown(row, "assistant") for row in markdown.lines(text[:cut], width=WIDTH - 1))
                await terminal.paint(Painted(window=window))
            await terminal.say(*whole)
            await box.settle()
            screens[name] = box.standing()
            await _done(terminal, drawing)

    assert screens["all at once"] == [row.text for row in whole], "the text as it is laid out, once"
    assert screens["a character at a time"] == screens["all at once"], (
        "where the fragments fell may not be readable on the terminal it leaves"
    )


async def test_a_stream_that_is_not_a_cursor_never_writes_an_escape_code() -> None:
    """The plain lane has no region: a block is just more rows, and the bytes stay text."""
    with Screenbox(terminal=False) as box:
        await Terminal(box.stream, io.StringIO()).paint(Painted(window=(Shown("half a sentence", "assistant"),)))

        assert box.standing() == ["half a sentence"], "an escape code in a file is mojibake, and a region is not for it"
        assert "\x1b" not in box.raw(), "and not one byte of one reached the file"


@TERMINAL
async def test_a_line_this_client_did_not_write_lands_above_the_region(monkeypatch: pytest.MonkeyPatch) -> None:
    """A banner, a plugin, a library's own ``print``: none of them knows the region is standing.

    Written straight to the terminal it lands in the middle of the block being drawn, and the next frame
    draws over half of it. The library has the answer — keep the line until it is whole, then hand it over
    the region — and this is the check that it is actually installed.
    """
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.paint(Painted(window=(Shown("half a sentence", "assistant"),)))
        await box.settle()

        monkeypatch.setattr(sys, "stdout", box.stream)
        monkeypatch.setattr(sys, "stderr", box.stream)
        with terminal.strays():
            _ = sys.stderr.write("a line from somewhere else\n")
            # The library's proxy has a writer thread of its own, so the line is handed over a moment
            # after it was written and not on the write itself.
            await _shows(box, "a line from somewhere else")

        assert box.standing() == ["a line from somewhere else", "half a sentence"], (
            "the stray line is whole and above the block, and the block is still the block"
        )
        await _done(terminal, drawing)


async def _shows(box: Screenbox, row: str) -> None:
    """Wait until this row is on the screen, and refuse to wait forever."""
    deadline = asyncio.get_running_loop().time() + PATIENCE
    while row not in box.standing():
        if asyncio.get_running_loop().time() > deadline:
            msg = f"{row!r} never reached the screen; it showed {box.standing()!r}"
            raise AssertionError(msg)
        await box.settle()


@TERMINAL
async def test_a_redirected_stream_is_not_moved_onto_the_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two streams into one column is right only while they are one device.

    A run whose complaints are going into a file (``2>errors``) has said, by redirecting, that its two
    streams are two, and the proxy would move the complaint onto the terminal — so it is not installed.
    """
    events, notices = tmp_path / "events", tmp_path / "notices"
    with events.open("w") as out, notices.open("w") as err, Screenbox(width=WIDTH, height=HEIGHT) as box:
        monkeypatch.setattr(sys, "stdout", out)
        monkeypatch.setattr(sys, "stderr", err)
        terminal = Terminal(out, err, markdown=True, keys=box.keys(), output=box.output())

        with terminal.strays():
            assert sys.stderr is err, "the complaint still goes to the stream it was sent to"
            _ = sys.stderr.write("a complaint\n")

    assert notices.read_text() == "a complaint\n", "and it is written there, for whoever redirected it"
    assert events.read_text() == ""


def test_the_replay_moves_and_erases_the_way_a_terminal_does() -> None:
    """The observer is observed, because a terminal read wrongly is a claim about nothing.

    Each of the rules below is one the tests above lean on, and each of them is a place where reading bytes as
    a picture goes wrong: a wrap that has not happened yet, an erase that starts at the cursor rather than at
    the row, and a row falling off the top of a full terminal.
    """
    grid = Grid(width=5, height=3)

    grid.feed("abcde")
    assert grid.standing() == ["abcde"], "a row filled to its last cell is still one row"
    grid.feed("f")
    assert grid.standing() == ["abcde", "f"], "and the next character is what moves down"
    grid.feed("\x1b[2A")
    assert grid.standing() == ["abcde", "f"], "moving up draws nothing and erases nothing"
    grid.feed("\x1b[J")
    assert grid.standing() == ["a"], "erasing starts at the cursor and goes to the bottom of the terminal"
    grid.feed("one\r\ntwo\r\nthree\r\nfour")
    assert grid.standing() == ["two", "three", "four"], "a full terminal scrolls its top row off"


async def _later(box: Screenbox, text: str) -> None:
    await asyncio.sleep(0.3)
    box.type(text)


class _Clock:
    """A clock a test moves itself: how often a screen draws is a question about time, and a test waiting
    for real seconds would be measuring the machine it runs on.
    """

    now: float

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _timed(keys: PipeInput, clock: _Clock) -> Terminal:
    """A terminal with a screen behind it and no task drawing it: what these tests read is the cadence."""
    stream = io.StringIO()
    return Terminal(stream, stream, markdown=True, keys=keys, output=PlainTextOutput(stream), clock=clock)


def test_a_frame_is_asked_for_at_a_rate_and_not_per_fragment() -> None:
    """A stream arrives in far more fragments than a person reads screens, and laying a frame out is what
    the loop pays for: a screen is asked for one at a time, and no oftener than it is read.
    """
    with create_pipe_input() as keys:
        clock = _Clock()
        terminal = _timed(keys, clock)

        assert terminal.due(), "the first frame is asked for at once"
        terminal.spent(0.002)
        assert not terminal.due(), "and the next waits, however many fragments arrive meanwhile"

        clock.advance(FRAME)
        assert terminal.due(), "and is asked for once the time a frame is worth has gone by"


def test_a_frame_that_costs_more_than_that_is_asked_for_less_often() -> None:
    """A screen drawing twenty frames a second at 400ms each would spend the whole loop drawing, and the
    loop is what reads the kernel: so a frame's price is what decides how soon the next one is asked for.
    """
    with create_pipe_input() as keys:
        clock = _Clock()
        terminal = _timed(keys, clock)

        terminal.spent(0.4)
        clock.advance(FRAME)
        assert not terminal.due(), "a frame that cost 400ms is not asked for again after 50"

        clock.advance(0.4 * COST)
        assert terminal.due(), "and is asked for again once it has been paid for that many times over"


def test_one_slow_frame_does_not_set_the_pace_of_the_ones_after_it() -> None:
    """A frame is a measurement and a rate is a mean: the price is averaged over the last few frames.

    One frame that landed on a garbage collection, or on the fragment that closed a block and wrote it
    out, says nothing about the next — and a screen that decided from that single number would go quiet
    for a second after every such fragment.
    """
    with create_pipe_input() as keys:
        clock = _Clock()
        terminal = _timed(keys, clock)
        for _ in range(PRICED):
            terminal.spent(0.001)
            clock.advance(FRAME)

        terminal.spent(0.4)
        clock.advance(FRAME)
        assert not terminal.due(), "the slow frame is part of the average, so the next one does wait a little"

        clock.advance(0.4 * COST / PRICED)
        assert terminal.due(), "and not the whole of its own price: among eight frames it counts an eighth"


def test_a_lane_with_no_screen_has_every_frame_due() -> None:
    """A stream has no block standing anywhere, so there is nothing to hold back from it: its bytes go out
    as they are said, whatever a screen would have decided about the frame they are in.
    """
    terminal = Terminal(io.StringIO(), io.StringIO())

    terminal.spent(0.4)

    assert terminal.due(), "nothing here is laid out, so nothing here waits to be"


@TERMINAL
async def test_a_frame_that_says_what_the_screen_already_says_draws_nothing() -> None:
    """A fragment the screen was not ready for arrives with the block exactly as the last frame left it.

    Taking the region down and putting the same rows back is a frame of work for a screen that would say
    the same thing afterwards — and there are hundreds of such fragments between two frames.
    """
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.paint(Painted(window=(Shown("thinking", "thought"),)))
        await box.settle()

        before = len(box.raw())
        await terminal.paint(Painted(window=(Shown("thinking", "thought"),)))
        await box.settle()

        assert box.raw()[before:] == "", "the same rows are not written again"
        assert box.standing() == ["thinking"], "and the region is exactly where it was"
        await _done(terminal, drawing)


@TERMINAL
async def test_a_frame_that_changes_one_row_draws_that_row() -> None:
    with Screenbox(width=WIDTH, height=HEIGHT) as box:
        terminal, drawing = await _drawing(box)
        await terminal.paint(Painted(window=(Shown("thinking", "thought"),)))
        await box.settle()

        await terminal.paint(Painted(window=(Shown("thinking harder", "thought"),)))
        await box.settle()

        assert box.standing() == ["thinking harder"], "a block that grew is a frame that is drawn"
        await _done(terminal, drawing)
