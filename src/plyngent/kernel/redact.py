"""What must not travel: the credentials this kernel was handed, taken back out of what leaves it.

A credential reaches a conversation by accident, never on purpose. A program prints the environment it
was started with, a file is read whose whole content is one key, a person's own command line carries a
token — and none of that is a tool doing anything wrong. The kernel is the only place that can undo it,
because the kernel is the only place that already holds the strings: every route's credential is in its
route table from boot.

Two properties, and they are the whole design:

* **It is not detection.** Nothing here decides that something *looks* like a credential. A word is
  removed when it is byte-for-byte one this kernel was handed, which is why a git short hash, a session
  digest and a journal id come through untouched, and why there is no threshold to tune and no prefix
  table to keep pace with the next provider's spelling.
* **It is a mark.** ``[redacted]`` is left where the credential was, because a result that quietly lost
  thirty characters reads like a tool that printed something else.

A program that *transforms* a credential on its way out — base64, a hex dump, a shell that splits a token
across two words — still prints one, and this module does not chase that. A matcher with a notion of
transforms would take ordinary output with it, and a credential the tools can read is the thing to fix.

A body too long to send was written to the document store by the tool that produced it, before any result
existed, so its own text is out of this module's reach: what travels from a document is its handle and its
summary, and both are covered here.

There are exactly two places a result and a question leave the kernel —
:meth:`~plyngent.kernel.executor.ToolExecutor._answer` and
:meth:`~plyngent.kernel.session.TurnCtx.ask` — and this is the value both of them reach for.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from msgspec.structs import replace as replaced

from plyngent.kernel.render import render_body
from plyngent.kernel.toolresult import Document, Hint, ProcessControl, Text
from plyngent.wire.ask import Confirmation

if TYPE_CHECKING:
    from plyngent.kernel.lm.route import Routes
    from plyngent.kernel.toolresult import Part, ToolResult
    from plyngent.wire.ask import AnyAsk

SHORTEST = 8
"""The fewest characters a credential can have and still be treated as one. A word shorter than this is an
ordinary one: a route mis-set to ``abc`` would otherwise shred every page a model reads, and a word that
short could not be kept out of a conversation by matching it anyway.
"""

MARK = "[redacted]"
"""What takes a credential's place, so that a reader knows something was here and removed."""


@dataclass(frozen=True, slots=True)
class Redaction:
    """The credentials this kernel holds, and the words that take them out of what it says.

    Built from the route table at the moment it is used, because that table is the fact: a route in the
    configuration is a credential this kernel knows, and a route whose ``secret_from_env`` named a variable
    nobody set has no credential at all. Every route is covered, not the one a turn is pointed at — a
    program prints what it was started with, and which conversation reads it is not a property of that.
    """

    words: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Longest first, so a credential containing another is taken as the whole word it is; shortest
        # dropped, because a word that short is not one. Sorted by both, so two runs of one configuration
        # cannot answer with two spellings.
        kept = {word for word in self.words if len(word) >= SHORTEST}
        object.__setattr__(self, "words", tuple(sorted(kept, key=lambda word: (-len(word), word))))

    @classmethod
    def over(cls, routes: Routes) -> Redaction:
        """The redaction that covers every credential these routes were handed."""
        return cls(tuple(route.secret for route in routes.routes))

    def text(self, text: str) -> str:
        """*text* with every credential in it replaced, and the mark where each one was."""
        for word in self.words:
            if word in text:
                text = text.replace(word, MARK)
        return text

    def result(self, result: ToolResult) -> ToolResult:
        """*result* as it may travel: the summary, every part's words, and the length it now reads as.

        The same value comes back when there was nothing to take out, which is the ordinary case: a result
        is rebuilt only when a credential was actually in it.
        """
        if not self.words:
            return result
        summary = self.text(result.summary)
        body = tuple(self.part(one) for one in result.body)
        if summary == result.summary and body == result.body:
            return result
        # ``chars`` is the length of what the model will read, so it is measured again: the mark is not as
        # long as what it replaced, and a count left standing would be a claim about a text nobody is sent.
        return replace(result, summary=summary, body=body, meta=replace(result.meta, chars=len(render_body(body))))

    def part(self, part: Part) -> Part:
        """One part with every string a reader can reach replaced.

        The kinds are named here, for the reason :func:`~plyngent.kernel.render.render_part` gives: a new
        kind of part that is not taught in this method would be a new place a credential could travel.
        """
        if not self.words:
            return part
        if isinstance(part, Text):
            return replaced(part, value=self.text(part.value))
        if isinstance(part, ProcessControl):
            return replaced(
                part,
                argv=tuple(self.text(one) for one in part.argv),
                cwd=self.text(part.cwd),
                stdout=self.text(part.stdout),
                stderr=self.text(part.stderr),
                errout=self.text(part.errout),
            )
        if isinstance(part, Hint):
            return replaced(
                part,
                given=tuple((name, self.text(value)) for name, value in part.given),
                why=self.text(part.why),
            )
        if isinstance(part, Document):
            # The handle and the summary are what a conversation carries about a kept body; the body itself
            # is in the store, written before this part existed.
            return replaced(part, summary=self.text(part.summary))
        msg = f"no redaction for {type(part).__name__}: a new kind of part needs a branch in Redaction.part"
        raise ValueError(msg)

    def ask(self, question: AnyAsk) -> AnyAsk:
        """*question* as it may travel: a prompt, and the program a confirmation shows, both covered.

        ``executable_code`` is the half that matters most here — it is the command itself, it is shown to a
        person before it runs and written into the journal after — and a credential somebody typed into one
        is exactly the case this exists for. ``language`` is copied as it stands: a redacted question is the
        same question, and the name of a language is not something a rule of words covers.
        """
        if not self.words:
            return question
        if isinstance(question, Confirmation):
            return replaced(
                question,
                prompt=self.text(question.prompt),
                executable_code=self.text(question.executable_code),
                language=question.language,
            )
        return replaced(question, prompt=self.text(question.prompt))
