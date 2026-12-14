"""When a round may write a tool block that does not move.

The three shapes a block can have are tested apart from the request they end up in, because each of them
is somebody else's answer. ``deferred`` is the full deferral: the wire has a word for "declared, not yet
offered", so the catalog travels once and a reveal moves permission. ``whole`` sends everything callable,
which needs neither gate and moves nothing either. ``grows`` is the list this program wrote before any of
this, and it is the only one whose prefix a reveal rewrites.

What ``[tools] defer`` decides is which of the three a round may write; what the route and the model
decide is whether the deferred one is available at all. Saying so here is what keeps a request from being
written for an endpoint that would refuse it.
"""

from __future__ import annotations

from plyngent.kernel.deferral import Block, DeferralSwitch, decide
from plyngent.kernel.lm import Chat, Messages, Responses
from plyngent.kernel.lm.caps import Caps, ToolUpdate


def _caps(**given: object) -> Caps:
    """A conservative model: no pictures, one call per answer, a stated ceiling."""
    return Caps(max_output=1024, **given)  # type: ignore[arg-type]


def test_both_gates_open_is_the_only_way_a_round_marks_what_is_held_back() -> None:
    """The dialect has to have the words, and the model has to accept a block that moves.

    ``messages`` has both words, and a model whose listing said ``in-history`` accepts them — that pair is
    the one case. Every other combination is a request an endpoint may refuse, or a declaration a model
    would be told it can call before it can.
    """
    open_caps = _caps(tool_update=ToolUpdate.IN_HISTORY)

    assert decide(codec=Messages(), caps=open_caps, switch=DeferralSwitch.YES).block is Block.DEFERRED
    assert decide(codec=Messages(), caps=open_caps, switch=DeferralSwitch.NO).block is Block.WHOLE, (
        "a person who said no writes everything callable even where deferral is possible"
    )
    assert decide(codec=Messages(), caps=_caps(), switch=DeferralSwitch.YES).block is Block.WHOLE, (
        "nobody said this model takes a block that moves, so everything is callable instead"
    )
    fixed = _caps(tool_update=ToolUpdate.LEADING_ONLY)
    assert decide(codec=Messages(), caps=fixed, switch=DeferralSwitch.YES).block is Block.WHOLE, (
        "a model whose tools are fixed by the first request is sent everything callable"
    )
    assert decide(codec=Responses(), caps=open_caps, switch=DeferralSwitch.YES).block is Block.DEFERRED, (
        "responses asks with tool_search"
    )


def test_force_is_the_switch_that_spends_the_prefix_on_a_wire_that_cannot_defer() -> None:
    """``force`` asks for deferral where it is possible and takes the growing list where it is not.

    It is the one value that produces ``grows``: a person saying the cache may be spent rather than the
    block grown, which is how chat took part before the switch had three values.
    """
    open_caps = _caps(tool_update=ToolUpdate.IN_HISTORY)

    assert decide(codec=Messages(), caps=open_caps, switch=DeferralSwitch.FORCE).block is Block.DEFERRED
    assert decide(codec=Chat(), caps=open_caps, switch=DeferralSwitch.FORCE).block is Block.GROWS, (
        "the dialect without the word grows its list, and the prefix with it"
    )
    assert decide(codec=Chat(), caps=open_caps, switch=DeferralSwitch.YES).block is Block.WHOLE, (
        "yes is everything callable where deferral is impossible"
    )
    assert decide(codec=Chat(), caps=open_caps, switch=DeferralSwitch.NO).block is Block.WHOLE


def test_a_name_kept_out_by_hand_is_not_deferred_even_when_the_gates_are_open() -> None:
    """``[tools] always`` is the same exclusion the residents get, and it is per name.

    A resident is out because the call that asks for a group is one of them; a name here is out because a
    person says so. Both are answered the same way, so a tool that has to be callable from the first
    request has one place to say it.
    """
    held = decide(
        codec=Messages(),
        caps=_caps(tool_update=ToolUpdate.IN_HISTORY),
        switch=DeferralSwitch.YES,
        always=["vcs_log"],
    )

    assert held.block is Block.DEFERRED
    assert held.may("vcs_status", resident=False), "a name nobody kept out travels deferred"
    assert not held.may("vcs_log", resident=False), "and the one a person named does not"
    assert not held.may("execute", resident=True), "a resident is never deferred, whatever the file says"
    shut = decide(codec=Messages(), caps=_caps(), switch=DeferralSwitch.YES, always=["vcs_log"])

    assert not shut.may("vcs_status", resident=False), "a block of whole declarations defers nothing"
    grown = decide(codec=Chat(), caps=_caps(), switch=DeferralSwitch.FORCE, always=["vcs_log"])

    assert not grown.may("vcs_log", resident=False), "neither does one that grows"
