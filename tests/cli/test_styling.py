"""The cursor's own rows have a look, and the palette is the one the conversation uses.

A prompt drawn with prompt_toolkit's default table is the one row on the screen with no style at all: the
library leaves ``prompt`` empty, so the row saying "the cursor is waiting" read exactly like text the
person had already sent. These are the entries that say otherwise, and they are checked by name because a
mistyped color is a table that will not even build.
"""

from __future__ import annotations

from prompt_toolkit.styles.base import ANSI_COLOR_NAMES

from plyngent.cli.render import STYLING

VALID = frozenset(ANSI_COLOR_NAMES)


def test_the_prompt_and_a_question_are_not_left_with_no_style() -> None:
    """The two rows this client draws for itself, and the two the library would otherwise leave blank."""
    rules = dict(STYLING.style_rules)

    assert rules["prompt"], "a prompt with no style is a prompt a person cannot find"
    assert rules["question"], "a question is the row that stops until it is answered"
    assert rules["pointer"], "a menu's pointer says what Enter would take"


def test_every_color_is_one_the_palette_knows() -> None:
    """A misspelt color is a table that will not build, so the names are checked rather than trusted.

    ``prompt_toolkit`` has no ``ansibrightwhite`` — the bright white is ``ansiwhite`` — and a table with
    one in it raises while the module is imported, which is a frontend that will not start.
    """
    for style in STYLING.style_rules:
        for word in style[1].split():
            name = word.split(":", 1)[-1]
            assert name in VALID | {"bold", "italic", "underline", "noreverse", "reverse"}, (
                f"{name!r} is not a name prompt_toolkit's palette has"
            )
