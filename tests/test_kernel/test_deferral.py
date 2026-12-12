"""When a round may write a tool block that does not move.

The two paths are tested apart from the request they end up in, because each of them is somebody else's
answer. ``messages`` and ``responses`` mark a declaration as not offered yet, so their block needs the
dialect's word (`Codec.deferral`) and the model's (`Caps.tool_update`). ``chat-completions`` writes the
whole catalog as callable, which is a block that never moves and needs neither gate. Saying so here is what
keeps a request from being written for an endpoint that would refuse it.
"""

from __future__ import annotations

from plyngent.kernel.deferral import decide
from plyngent.kernel.lm import Chat, Messages, Responses
from plyngent.kernel.lm.caps import Caps, ToolUpdate


def _caps(**given: object) -> Caps:
    """A conservative model: no pictures, one call per answer, a stated ceiling."""
    return Caps(max_output=1024, **given)  # type: ignore[arg-type]


def test_both_gates_open_is_the_only_way_a_marked_round_defers() -> None:
    """The dialect has to have the words, and the model has to accept a block that moves.

    ``messages`` has both words, and a model whose listing said ``in-history`` accepts them — that pair is
    the one case. Every other combination is a request an endpoint may refuse, or a declaration a model
    would be told it can call before it can.
    """
    open_caps = _caps(tool_update=ToolUpdate.IN_HISTORY)

    assert decide(codec=Messages(), caps=open_caps, defer=True, defer_chat=False).on, "the one pair that defers"
    assert not decide(codec=Messages(), caps=open_caps, defer=False, defer_chat=False).on, "a person turned it off"
    assert not decide(codec=Messages(), caps=_caps(), defer=True, defer_chat=False).on, (
        "nobody said this model takes it"
    )
    fixed = _caps(tool_update=ToolUpdate.LEADING_ONLY)
    assert not decide(codec=Messages(), caps=fixed, defer=True, defer_chat=False).on, (
        "a model whose tools are fixed by the first request cannot be shown a group later"
    )
    assert decide(codec=Responses(), caps=open_caps, defer=True, defer_chat=False).on, "responses asks with tool_search"


def test_defer_chat_says_chat_may_join_on_the_terms_it_has() -> None:
    """``defer_chat`` is ``defer`` plus a word for the dialect that cannot hold a declaration back.

    That dialect has no mark, so it falls back to what this program always did: a group arriving rewrites the
    tool list, and the prefix with it. The fallback is the answer, so no round over it ever defers — what the
    switch settles is that chat may take part on those terms at all.
    """
    open_caps = _caps(tool_update=ToolUpdate.IN_HISTORY)

    assert decide(codec=Messages(), caps=open_caps, defer=False, defer_chat=True).on, "chat's switch carries the rest"
    assert not decide(codec=Chat(), caps=open_caps, defer=True, defer_chat=True).on, (
        "the fallback assembles its list as the session discloses, so nothing is deferred"
    )
    assert not decide(codec=Chat(), caps=open_caps, defer=True, defer_chat=False).on, "and that is the only answer"


def test_a_name_kept_out_by_hand_is_not_deferred_even_when_the_gates_are_open() -> None:
    """``[tools] always`` is the same exclusion the residents get, and it is per name.

    A resident is out because the call that asks for a group is one of them; a name here is out because a
    person says so. Both are answered the same way, so a tool that has to be callable from the first
    request has one place to say it.
    """
    held = decide(
        codec=Messages(),
        caps=_caps(tool_update=ToolUpdate.IN_HISTORY),
        defer=True,
        defer_chat=False,
        always=["vcs_log"],
    )

    assert held.on
    assert held.may("vcs_status", resident=False), "a name nobody kept out travels deferred"
    assert not held.may("vcs_log", resident=False), "and the one a person named does not"
    assert not held.may("execute", resident=True), "a resident is never deferred, whatever the file says"
    shut = decide(codec=Messages(), caps=_caps(), defer=True, defer_chat=False, always=["vcs_log"])

    assert not shut.may("vcs_status", resident=False), "a round that is not deferring defers nothing at all"
    compat = decide(codec=Chat(), caps=_caps(), defer=False, defer_chat=True, always=["vcs_log"])

    assert not compat.may("vcs_log", resident=False), "the fallback writes nothing as unoffered"
