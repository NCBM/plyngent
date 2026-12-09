"""Markdown, as the two pure steps between what the model wrote and the rows a screen shows.

Nothing here knows about a terminal: :func:`chunks` cuts the text where it can no longer change, and
:func:`lines` lays one block out for a width it is handed. So what a test can pin is the layout
decided — a blank line is the boundary, a fence is not, an unclosed marker stays literal, and a width is
an argument.
"""

from __future__ import annotations

from prompt_toolkit.styles import Style

from plyngent.cli.markdown import chunks, lines, plain, runs


def test_a_blank_line_is_where_a_block_stops() -> None:
    closed, tail = chunks("one\n\ntwo\n")

    assert closed == ("one",), "everything above the blank line is settled"
    assert tail == "two\n", "and what is below it is the block still being written"


def test_nothing_closes_while_the_block_is_still_being_written() -> None:
    assert chunks("one\ntwo") == ((), "one\ntwo"), "no blank line yet, so there is no block to settle"


def test_a_blank_line_inside_a_fence_is_part_of_the_code() -> None:
    closed, tail = chunks("```python\nx = 1\n\ny = 2\n```\n\nafter\n")

    assert closed == ("```python\nx = 1\n\ny = 2\n```",), "a blank line in a code block is a blank line in code"
    assert tail == "after\n"


def test_an_unclosed_fence_keeps_everything_after_it() -> None:
    """The block a window draws may be a fence that is not finished, and nothing in it may be closed early."""
    closed, tail = chunks("```\ncode\n\nmore\n")

    assert closed == ()
    assert tail == "```\ncode\n\nmore\n"


def test_blank_lines_with_nothing_between_them_are_not_blocks() -> None:
    assert chunks("\n\n\ntext") == ((), "text"), "a screen does not print the blank lines of a blank line"


def test_a_line_that_is_still_arriving_is_never_a_boundary() -> None:
    """The space in front of a bullet is its own fragment, and it is not the end of the block.

    Markdown reads a line of spaces as an empty one, and a stream hands over the text it has and nothing
    more — so ``"\\n\\n"`` is followed by ``" "`` before it is followed by ``"• HEAD"``. Closing the block
    on that space put the bullet below the boundary, and every block after it was never closed again, so
    the answer that ended the stream laid the whole message out under the part already on the screen.
    """
    closing, tail = chunks("first\n\n ")
    assert closing == ("first",), "the blank line closed the first block"
    assert tail == " ", "and the space is the half-written line of the block being opened"

    settled, rest = chunks("first\n\n • HEAD\n\nsecond")
    assert settled == ("first", " • HEAD"), "the bullet closed at the blank line below it, indentation and all"
    assert rest == "second"


def test_a_blank_line_with_a_newline_on_it_still_closes_a_block() -> None:
    assert chunks("first\n\n  \nsecond") == (("first",), "second"), (
        "a line of spaces that has arrived whole is a blank line: markdown gives it no meaning"
    )


def test_a_blank_line_inside_an_unclosed_fence_is_still_the_code() -> None:
    assert chunks("```\ncode\n \n") == ((), "```\ncode\n \n"), "a fence ends at its own marker and nowhere else"


def test_a_list_is_laid_out_as_bullets_without_the_markers() -> None:
    assert lines("- one\n- two", width=40) == (" • one", " • two"), "the layout is rich's, and the marker is gone"


def test_a_paragraph_is_wrapped_to_the_width_it_was_given() -> None:
    rows = lines(" ".join(["word"] * 12), width=20)

    assert all(len(row) <= 20 for row in rows), "the width arrives as an argument, so nothing measures a screen"
    assert len(rows) > 1
    assert " ".join(rows).split() == ["word"] * 12, "and every word is still there, in order"


def test_a_screen_that_reports_nothing_still_gets_a_layout() -> None:
    assert lines(" ".join(["word"] * 40), width=0), "a terminal that answers zero columns is not a screen with no room"


def test_a_row_is_laid_out_in_cells_and_not_in_characters() -> None:
    """A wide character takes two columns, so a row of them that fits holds half as many: rich counts
    cells, which is the one measurement this layer is not allowed to make itself."""
    rows = lines("中文" * 40, width=20)

    assert max(len(row) for row in rows) <= 10, "twenty cells is ten of these characters, and not twenty"


def test_markdown_that_was_never_closed_is_read_as_the_text_it_is() -> None:
    assert lines("**open bold", width=40) == ("**open bold",), "half a marker is not a marker, and nothing is guessed"


def test_a_row_keeps_what_is_bold_and_what_is_a_code_word() -> None:
    """The runs are the same rows said in pieces, so the words are the words of :func:`lines` either way."""
    (row,) = runs("a **bold** word and `code`", width=60)

    assert plain(row) == lines("a **bold** word and `code`", width=60)[0], "a run is how it looks, not what it says"
    assert ("bold", "bold") in row, "what the model wrote as bold arrives as a bold run"
    assert ("bold ansicyan", "code") in row, "and an inline code word is bold in cyan, with no slab under it"


def test_a_code_block_is_written_in_the_terminals_own_colours() -> None:
    """A fence arrives with a background of rich's choosing, and a slab of it fights every terminal theme."""
    rows = runs("```python\nx = 1\n```", width=40)

    assert all("bg" not in style and "on " not in style for row in rows for style, _ in row), (
        "no run names a background, whichever way a style spells one"
    )
    assert any(style.startswith("#") for row in rows for style, _ in row), (
        "and a highlighter's own colour is the hex it is, since there is no palette name for it"
    )


def test_a_link_is_an_underline_and_not_its_url() -> None:
    (row,) = runs("see [the docs](https://example.test/page)", width=60)

    assert ("underline ansiblue", "the docs") in row, "the words a person reads are what a link looks like"
    assert "example.test" not in plain(row), "a URL nobody is going to click is not part of the row"


def test_every_style_a_row_carries_is_one_a_terminal_can_take() -> None:
    """rich spells a style its own way, and a word prompt_toolkit cannot read is an answer lost to an error.

    The two spellings differ in exactly the places that raise: rich writes a background as ``on #272822``
    and a refusal as ``not bold``, and prompt_toolkit's grammar has neither.
    """
    document = (
        "# Title\n\n## Sub\n\n> quoted\n\nA **bold**, *italic* and `code` word, a [link](https://x.test).\n\n"
        "```python\ndef f():\n    return 1\n```\n\n---\n\n- one\n- two\n"
    )
    parser = Style.from_dict({"probe": ""})

    styles = [style for row in runs(document, width=60) for style, _ in row]
    assert any(style for style in styles), "the document is one that carries styles, or this asserts nothing"
    for style in styles:
        _ = parser.get_attrs_for_style_str(style)
    assert any(parser.get_attrs_for_style_str(style).color for style in styles), (
        "and the colours survive: a style this frontend keeps and a parser throws away is a plain word"
    )
