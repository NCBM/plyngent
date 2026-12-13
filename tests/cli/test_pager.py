"""The pager: a window over one block of text, moved a line or a page at a time.

There is no terminal in these tests. A pager is a place in a text and the rows that show it — the keys
belong to the console (:class:`plyngent.cli.terminal.Terminal`), as they do for the menu — so what is
here is the window: where it may start, what it shows, and the one row that says where in the block the
reader is.
"""

from __future__ import annotations

from plyngent.cli.pager import Pager


def _pager(lines: int = 100, *, height: int = 10) -> Pager:
    return Pager(text="\n".join(f"line {one}" for one in range(1, lines + 1)), height=height)


def test_a_window_that_fits_says_so_and_does_not_move() -> None:
    """A block shorter than the screen is one screen, and nothing a reader presses changes it."""
    pager = Pager(text="one\ntwo", height=10)

    pager.down()
    pager.last()
    pager.page_down()

    assert pager.rows() == ("one", "two")
    assert pager.status() == "lines 1-2 of 2 — q goes back"


def test_the_window_starts_at_the_top_and_shows_a_screenful() -> None:
    pager = _pager()

    assert pager.rows() == tuple(f"line {one}" for one in range(1, 11))
    assert pager.status() == "lines 1-10 of 100 — q goes back"


def test_a_page_moves_by_the_room_the_window_has() -> None:
    pager = _pager()

    pager.page_down()

    assert pager.top == 10
    assert pager.status() == "lines 11-20 of 100 — q goes back"


def test_the_end_is_the_last_line_at_the_last_row() -> None:
    """A reader who asks for the end sees the end, and the window cannot be moved past it."""
    pager = _pager()

    pager.last()
    pager.down()

    assert pager.rows()[-1] == "line 100"
    assert pager.status() == "lines 91-100 of 100 — q goes back"


def test_the_top_is_the_first_line_and_no_further() -> None:
    pager = _pager()
    pager.page_down()

    pager.page_up()
    pager.up()
    pager.first()

    assert pager.top == 0


def test_every_line_of_the_block_reads_through_the_window_unchanged() -> None:
    """The whole text and nothing else: paging from the top to the end shows each line once, as written."""
    pager = Pager(text="first\n\nthird (with spaces)  \nlast", height=2)
    seen: list[str] = []
    while True:
        seen.extend(pager.rows())
        before = pager.top
        pager.page_down()
        if pager.top == before:
            break

    assert seen == ["first", "", "third (with spaces)  ", "last"], "no line was rewrapped, dropped or padded"


def test_a_block_of_no_lines_still_draws_one_row() -> None:
    """An empty block is a screen with an empty line on it, so it does not read as a broken screen."""
    pager = Pager(text="", height=5)

    assert pager.rows() == ("",)
    assert pager.status() == "lines 1-1 of 1 — q goes back"


def test_the_heading_stands_above_the_window_and_the_status_below() -> None:
    pager = Pager(text="one\ntwo", height=5, heading="run this script? it is 2 lines")

    drawn = "".join(str(fragment[1]) for fragment in pager.draw())

    assert drawn.splitlines() == ["run this script? it is 2 lines", "one", "two", "lines 1-2 of 2 — q goes back"]
