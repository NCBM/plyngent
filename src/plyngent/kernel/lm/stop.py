"""Each dialect's word for how an answer ended, read as the one closed set the kernel speaks.

Every provider says why it stopped in its own vocabulary: ``finish_reason`` here, ``stop_reason``
there, a ``status`` beside an ``incomplete_details.reason`` somewhere else. :class:`Stop` is the set
those are read into, and it lives beside the canonical values it is a part of
(:mod:`plyngent.kernel.model`); what belongs here is the reading, because a table of one wire's
words is the dialect's business and nothing above this package may know one.

**``CALLS`` is not a way of stopping.** An endpoint that answered with a call is finished, so a table
does not have to name ``tool_calls``: whatever the endpoint said, an answer that asked for a call is
``CALLS`` when the word does not say it was cut off. ``has_calls`` is that rule and it lives in
:func:`canonical`, so no dialect can forget it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent.kernel.model import Stop

if TYPE_CHECKING:
    from collections.abc import Mapping


CHAT_WORDS: Mapping[str, Stop] = {
    "stop": Stop.DONE,
    "length": Stop.LENGTH,
    "tool_calls": Stop.CALLS,
    "content_filter": Stop.REFUSED,
    "error": Stop.FAILED,
    "insufficient_system_resource": Stop.FAILED,
}
"""``finish_reason`` in the chat-completions dialect.

``tool_calls`` is here even though :func:`canonical` would answer ``CALLS`` anyway: a table that
reads as the vocabulary it is beats one that is short by a rule the reader has to know. ``error``
and ``insufficient_system_resource`` are DeepSeek's two ways of saying the request did not finish,
and both are the world's answer rather than the model's.
"""

MESSAGES_WORDS: Mapping[str, Stop] = {
    "end_turn": Stop.DONE,
    "stop_sequence": Stop.DONE,
    "max_tokens": Stop.LENGTH,
    "model_context_window_exceeded": Stop.LENGTH,
    "tool_use": Stop.CALLS,
    "refusal": Stop.REFUSED,
    "pause_turn": Stop.PAUSED,
}
"""``stop_reason`` in the messages dialect.

``stop_sequence`` is ``DONE`` because the answer met a string the caller asked for: the model said
what it had to say, and where it ended is where somebody asked it to.
``model_context_window_exceeded`` is ``LENGTH`` for the same reason ``max_tokens`` is — the answer
stopped for want of room, and the difference is which room ran out.
"""

RESPONSES_WORDS: Mapping[str, Stop] = {
    "completed": Stop.DONE,
    "incomplete": Stop.UNKNOWN,
    "failed": Stop.FAILED,
    "cancelled": Stop.FAILED,
}
"""The ``status`` of a ``responses`` answer.

``incomplete`` is deliberately ``UNKNOWN``: it is never a reason by itself, and :func:`incomplete`
reads the reason that refines it. A status this table has never seen is ``UNKNOWN`` like any other
word.
"""

INCOMPLETE_WORDS: Mapping[str, Stop] = {
    "max_output_tokens": Stop.LENGTH,
    "content_filter": Stop.REFUSED,
}
"""``incomplete_details.reason`` in the ``responses`` dialect: the words that refine a status."""


def canonical(words: Mapping[str, Stop], raw: str, *, has_calls: bool = False) -> Stop:
    """One dialect's word, read as the one set every answer is answered in.

    An empty word is ``DONE``: a body that names no reason is a body that finished, which is what
    every one of these three wires means by saying nothing. A word the table does not hold is
    ``UNKNOWN``, never a shrug that reads as "it finished".

    ``has_calls`` overrides the two readings that would otherwise lose a call: an answer that asked
    for a tool is ``CALLS`` when the word says it finished or says nothing this build knows. It does
    *not* override a cut — an answer that hit its limit with half a call in it is ``LENGTH``, and
    what to do with that half-written call is the turn's decision, not this function's.
    """
    if not raw:
        return Stop.CALLS if has_calls else Stop.DONE
    stop = words.get(raw, Stop.UNKNOWN)
    if has_calls and stop in (Stop.DONE, Stop.UNKNOWN):
        return Stop.CALLS
    return stop


def incomplete(reason: str) -> Stop:
    """What a ``responses`` answer that ended ``incomplete`` actually ran out of.

    No ``has_calls`` here, and that is the point: an answer the endpoint called incomplete stopped
    before it was finished, so half a call inside it must never read as a round. A reason this build
    has no word for is ``UNKNOWN``, which is the truth about a cut whose room nobody named.
    """
    return INCOMPLETE_WORDS.get(reason, Stop.UNKNOWN)
