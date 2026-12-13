"""Color: which style each kind of line is written in, and the three ways to want none of it.

The claim this file is built from is narrow and it is the whole acceptance: a role decides how a line
looks and never what it says, so the same screen read as bytes is the same screen whether it was painted
or not. A painted stream is exercised through prompt_toolkit's own plain-text output, which is the
honest stand-in for a terminal that does not exist in a test.
"""

from __future__ import annotations

import io
from typing import get_args, override

import pytest

from plyngent.__main__ import _color
from plyngent.cli.pager import Pager
from plyngent.cli.render import STYLES, Role, Shown, code_spans
from plyngent.cli.terminal import Terminal


class _Cursor(io.StringIO):
    """A stream that says it is a terminal, and is otherwise a buffer — the flag's own question."""

    @override
    def isatty(self) -> bool:
        return True


def test_every_role_has_a_style_and_no_style_is_invented() -> None:
    roles = set(get_args(Role.__value__))

    assert set(STYLES) == roles, "the table is keyed by the whole closed set, so a ninth role is a decision"
    assert len(set(STYLES.values())) < len(roles), "two kinds of bookkeeping may look alike; more colors would be noise"


async def test_painting_changes_the_style_and_never_the_text() -> None:
    plain, painted, refused = io.StringIO(), io.StringIO(), io.StringIO()

    await Terminal(plain, io.StringIO()).say(Shown("same words", "assistant"))
    await Terminal(painted, io.StringIO(), color=True).say(Shown("same words", "assistant"))
    await Terminal(refused, io.StringIO(), color=True).say(Shown("same words", "refusal"))

    # Prompt_toolkit's own writer turns a newline into the terminal's line ending; that is the terminal's
    # convention, so the comparison is made on the text.
    assert plain.getvalue() == _text(painted) == _text(refused) == "same words\n", (
        "a role is how a line looks; what it says is the event's"
    )


async def test_the_runs_of_an_answer_change_nothing_a_reader_is_written() -> None:
    """An answer's own runs are how it looks, exactly as its role is: the words are written either way."""
    plain, painted = io.StringIO(), io.StringIO()
    runs = (("", "a "), ("bold", "bold"), ("", " word and "), ("bold ansicyan", "code"))

    await Terminal(plain, io.StringIO()).say(Shown("a bold word and code", "assistant", spans=runs))
    await Terminal(painted, io.StringIO(), color=True).say(Shown("a bold word and code", "assistant", spans=runs))

    assert plain.getvalue() == _text(painted), "a styled row is the same row, and a stream reads the same words"
    assert _text(painted) == "".join(text for _, text in runs) + "\n", "and the runs add up to the row's own text"


def test_a_block_is_painted_in_the_language_it_was_said_to_be_written_in() -> None:
    """The rows join back into the text, and what differs is where the styles fall.

    A picture of a program that rewrote it would be a picture of another program: the request a person is
    agreeing to is the characters, so every row is the row it came from and the only thing a lexer adds is
    where the colours change.
    """
    text = "echo hi\n# a note\n"
    rows = code_spans(text, "sh")

    assert ["".join(part for _, part in row) for row in rows] == text.split("\n")
    styles = {style for row in rows for style, _ in row}
    assert len(styles) > 1, f"a shell command and its comment are not painted alike: {rows}"


def test_a_block_no_language_was_named_for_is_written_as_it_stands() -> None:
    """An empty language and one nobody has a lexer for are the same answer: plain, and not guessed."""
    for language in ("", "no-such-lexer"):
        rows = code_spans("a = 1\nb", language)

        assert ["".join(part for _, part in row) for row in rows] == ["a = 1", "b"]
        assert {style for row in rows for style, _ in row} == {""}, "nothing is claimed about what this is"


def test_the_screen_of_its_own_paints_what_it_shows() -> None:
    """The pager reads its rows off the same function, so the two blocks look alike by construction."""
    drawn = Pager(text="echo hi", height=2, language="sh").draw()

    assert "".join(piece[1] for piece in drawn) == "echo hi\nlines 1-1 of 1 — q goes back\n"
    assert any(piece[0] for piece in drawn if not piece[0].startswith("class:")), "the row is painted in a style"


async def test_a_block_above_a_prompt_says_the_same_words_painted_or_not() -> None:
    """The short shape paints the block it prints, and the bytes it writes are the block's own."""
    plain, painted = io.StringIO(), io.StringIO()
    rows = code_spans("echo hi", "sh")
    shown = Shown("".join(part for _, part in rows[0]), "assistant", spans=rows[0])

    await Terminal(plain, io.StringIO()).say(shown)
    await Terminal(painted, io.StringIO(), color=True).say(shown)

    assert plain.getvalue() == _text(painted) == "echo hi\n"


def _text(sink: io.StringIO) -> str:
    """What a painted stream said, with the terminal's line ending read back as a newline."""
    return sink.getvalue().replace("\r\n", "\n")


def test_a_run_that_asked_for_no_color_gets_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)

    assert _color(asked=True, stream=_Cursor()) is False


def test_a_stream_that_is_not_a_terminal_is_never_painted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)

    assert _color(asked=False, stream=io.StringIO()) is False, "an escape code in a file is mojibake"


def test_the_environment_can_ask_for_no_color(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")

    assert _color(asked=False, stream=_Cursor()) is False


def test_an_empty_no_color_is_a_shell_accident_rather_than_a_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """The convention is about a value: an exported empty variable says nothing."""
    monkeypatch.setenv("NO_COLOR", "")

    assert _color(asked=False, stream=_Cursor()) is True


def test_a_terminal_that_said_nothing_gets_its_colors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)

    assert _color(asked=False, stream=_Cursor()) is True
