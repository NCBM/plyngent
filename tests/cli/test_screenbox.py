"""The box behind the bytes: the alternate screen, which is what a screen of this program's own is made of.

The harness is where every claim about a screen is measured, so a sequence it does not understand is a claim
nobody can make. The pager's design rests on taking the screen and giving it back as it was, and this is the
mechanism that has to hold for that to be a fact rather than a hope.

These run on the grid directly and without a pty: a device would add nothing to what is arithmetic about
cells, and the two lanes read the same grid anyway.
"""

from __future__ import annotations

from tests.cli.screenbox import Grid

WIDTH = 20
"""Wide enough for a word and a cursor beside it."""

HEIGHT = 4
"""Tall enough that a row of text is a row of text, and there is still a blank one under it."""


def test_the_alternate_screen_starts_blank_and_keeps_the_one_it_covers() -> None:
    grid = Grid(WIDTH, HEIGHT)
    grid.feed("main\r\ntext")

    grid.feed("\x1b[?1049h\x1b[H")

    assert grid.alternate
    assert grid.standing() == []


def test_what_is_written_away_does_not_reach_the_screen_that_was_covered() -> None:
    grid = Grid(WIDTH, HEIGHT)
    grid.feed("main")

    grid.feed("\x1b[?1049h\x1b[Hpager")
    assert grid.standing() == ["pager"]

    grid.feed("\x1b[?1049l")
    assert not grid.alternate
    assert grid.standing() == ["main"]


def test_coming_back_puts_the_cursor_where_it_was_left() -> None:
    grid = Grid(WIDTH, HEIGHT)
    grid.feed("ab")
    column = grid.col

    grid.feed("\x1b[?1049h\x1b[H")
    assert (grid.row, grid.col) == (0, 0), "taking the screen puts the cursor at its top left, as a terminal does"

    grid.feed("\x1b[?1049l")
    assert (grid.row, grid.col) == (0, column)


def test_asking_for_the_screen_already_showing_changes_nothing() -> None:
    grid = Grid(WIDTH, HEIGHT)
    grid.feed("main")

    grid.feed("\x1b[?1049h\x1b[Hpager")
    grid.feed("\x1b[?1049h")
    assert grid.standing() == ["pager"]

    grid.feed("\x1b[?1049l")
    assert grid.standing() == ["main"]


def test_a_private_mode_that_moves_nothing_is_read_and_dropped() -> None:
    grid = Grid(WIDTH, HEIGHT)

    grid.feed("keep\x1b[?25l\x1b[?2004h")

    assert grid.standing() == ["keep"]
    assert not grid.alternate
