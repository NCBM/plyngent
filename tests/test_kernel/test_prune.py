"""An old prune, from the row it wrote to what the next request is given.

The act is retired: a conversation never forgets its own words, and room comes from sending a result
without its text. A file an earlier build wrote still has these rows in it, so what is asserted here is the
one thing that matters about them now — they are read, they are where a chain continues from, and they hide
nothing at all.
"""

from __future__ import annotations

import msgspec

from plyngent.kernel.journal import SqliteTrail
from plyngent.kernel.model import Assistant, User
from plyngent.kernel.trail import BY_PERSON, Withheld


async def _spoken() -> tuple[SqliteTrail, str, str]:
    """A journal with one exchange in it, and the two entry ids that exchange is made of."""
    trail = SqliteTrail(":memory:")
    await trail.open()
    asked = await trail.append("main", User(text="the first thing"))
    said = await trail.append("main", Assistant(text="the first answer"), begin_after=asked.id)
    return trail, asked.id, said.id


async def test_what_an_old_prune_names_is_handed_over_anyway() -> None:
    """The row is kept and read, and what it named is a message like any other in the request.

    Both readings of ``by`` behave the same way, because the rule this build holds is not a policy about
    who asked: it is that nothing anybody said leaves the conversation. A file with a budget's prune and a
    person's prune in it reads the same as one with neither.
    """
    trail, asked, said = await _spoken()
    try:
        pruned = await trail.append("main", Withheld(targets=(said, "e1"), reason="said too much"), begin_after=said)

        read = await trail.derive("main", pruned.id)

        assert read == (User(text="the first thing"), Assistant(text="the first answer")), (
            "every message the record named is still read"
        )
        assert await trail.entry("main", pruned.id) == pruned, "and the row itself is where it was written"
        assert await trail.entry("main", asked) is not None and await trail.entry("main", said) is not None
    finally:
        await trail.close()


async def test_an_old_prune_is_still_where_the_conversation_continues_from() -> None:
    """A chain that grew through one keeps growing through it: the row is bookkeeping, and it is in the chain."""
    trail, _asked, said = await _spoken()
    try:
        pruned = await trail.append("main", Withheld(targets=(said,), reason=""), begin_after=said)

        head = await trail.head("main")

        assert head is not None and head.id == pruned.id, "the next turn grows from the row, not from beside it"
    finally:
        await trail.close()


def test_a_prune_written_before_there_was_reason_to_say_who_asked_still_decodes() -> None:
    """``by`` is text with a default, so a payload from a build that had no field still opens as a record."""
    stored = msgspec.json.encode({"targets": ["e1"], "reason": "said too much"})

    found = msgspec.json.decode(stored, type=Withheld)

    assert found.by == BY_PERSON, "a row written before the distinction existed reads as the person's"
