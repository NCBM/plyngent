"""How a model is asked to think, as the shapes the wires have for it.

There is no one field for "think harder". The three dialects in this package spell it three ways, and two
vendors on one wire spell it two more, so what a route can say is a *shape*: a token
budget, the model's own choice, an effort level, a vendor's own switch, or the chat template's switch. Each
shape is one small value here, and which of them a dialect can write is that dialect's own declaration
(:attr:`plyngent.kernel.lm.codec.Codec.spells`) — so a shape a route *states* for an endpoint that cannot
be told it is refused where the file is read, while a program-wide default that one wire cannot spell
leaves that route asking nothing.

**Off is a shape and the default.** It says the request carries nothing at all, which is not the same as
asking for no thinking: a model that thinks by default keeps doing so, and a route that wants that
stopped has no word here to stop it with.

**A level above high is the route's claim about its endpoint.** ``xhigh`` and ``max`` are written verbatim,
and an endpoint that only knows three levels answers ``400``: writing it is saying "mine knows this word",
which is a fact the file's author has and this build does not.
"""

from __future__ import annotations

from enum import StrEnum

from msgspec import Struct


class Level(StrEnum):
    """The effort levels this build can write, as a closed set rather than a free string.

    Closed because a level is a word an endpoint either knows or refuses, and a set this build spells is
    the only one it can promise to spell the same way twice.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    """Above ``high``, and only an endpoint that says so takes it; see this module's docstring."""
    MAX = "max"
    """The top of the three levels a vendor documents for its own endpoints, written as that vendor
    spells it: the word belongs to the endpoint being asked, and this build passes it on whole.
    """


OFF = "off"
"""The word each shape goes by, in a configuration file and in a sentence about a dialect. One constant
per shape, because the tag a file is read by is also what a refusal says, and two spellings drift.
"""
BUDGET = "budget"
ADAPTIVE = "adaptive"
EFFORT = "effort"
TEMPLATE = "template"
TOGGLE = "toggle"


class Off(Struct, tag=OFF, tag_field="shape", frozen=True, kw_only=True):
    """Nothing is written: the endpoint is left to whatever it does on its own."""


class Budget(Struct, tag=BUDGET, tag_field="shape", frozen=True, kw_only=True):
    """A number of tokens the model may spend thinking before it answers."""

    tokens: int


class Adaptive(Struct, tag=ADAPTIVE, tag_field="shape", frozen=True, kw_only=True):
    """The model decides how much to think; the request says only that it may."""


class Effort(Struct, tag=EFFORT, tag_field="shape", frozen=True, kw_only=True):
    """One word from :class:`Level`, which is how the endpoints of that family ask for thinking."""

    level: Level


class Template(Struct, tag=TEMPLATE, tag_field="shape", frozen=True, kw_only=True):
    """The chat template's own switch (``enable_thinking``), as a self-hosted server reads it.

    A switch: what the template does with it is the template's, and this build has no
    business guessing a budget for somebody else's chat template.
    """

    enabled: bool = True


class Toggle(Struct, tag=TOGGLE, tag_field="shape", frozen=True, kw_only=True):
    """The endpoint's own switch for thinking — a field on the request, not on its chat template.

    ``Template`` is rendered by the server before it builds a prompt; this is a key the vendor's API reads
    itself, and an endpoint that never heard of it refuses the request. The two are separate shapes for
    that reason: a vendor whose models think by default needs a way to say "not this once", and a
    self-hosted server needs a way to say it to a template budget nobody here can see.
    """

    enabled: bool = True


type ThinkingSpec = Off | Budget | Adaptive | Effort | Template | Toggle
"""Every shape a route may name, in one closed set — the union is what a configuration file is read into."""

WORDS: dict[type, str] = {
    Off: OFF,
    Budget: BUDGET,
    Adaptive: ADAPTIVE,
    Effort: EFFORT,
    Template: TEMPLATE,
    Toggle: TOGGLE,
}
"""Each shape and its word, in the order a sentence lists them: what a dialect declares it can spell is a
set, and a set has no order of its own to put in a message.
"""


def said(shapes: frozenset[type]) -> str:
    """What *shapes* are called, for the one sentence that has to refuse a shape a dialect lacks."""
    return ", ".join(word for shape, word in WORDS.items() if shape in shapes)
