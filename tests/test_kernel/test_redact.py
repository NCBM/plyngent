"""What a credential does and does not do on its way out of the kernel.

The two halves are one decision. A word this kernel was handed as a route's credential is gone from
everything a result carries — a program's argv and its two streams, a hint, a summary, a kept body's
handle — and from both halves of a question. Everything that merely *looks* like one is left exactly as it
was, which is why the rule is an exact match and not a search for a shape: this tree is full of short
hashes, session digests and journal ids, and a matcher with a notion of "looks like a key" would eat them.
"""

from __future__ import annotations

from plyngent.kernel.failure import Failure
from plyngent.kernel.lm.route import Route, Routes
from plyngent.kernel.redact import MARK, SHORTEST, Redaction
from plyngent.kernel.render import render, render_body
from plyngent.kernel.toolresult import Document, Hint, ProcessControl, Text, ToolResult
from plyngent.wire.ask import Confirmation, FreeText, Severity

SECRET = "sk-fake-0123456789abcdef0123456789"
"""Credentials of the shape providers issue, invented so that no test ever carries a live one."""
OTHER = "tok_OTHER000011112222333344445555"

SHA = "5ceffacb563dad37c151999ee9fb0cabd0d494"
"""What a credential is *not*: the short hash a commit is named by, and the digest a session file is."""
DIGEST = "0d6e4079e367"


def _redaction(*secrets: str) -> Redaction:
    """The redaction over routes carrying *secrets*, in the order given."""
    return Redaction.over(Routes(tuple(Route(name=f"r{index}", secret=one) for index, one in enumerate(secrets))))


def test_a_programs_record_loses_the_credential_it_printed() -> None:
    """Argv, stdout and stderr are the three a program leaks one through, and all three are covered."""
    result = ToolResult.ok(
        "1 of 1 commands ran",
        body=ProcessControl(
            argv=("sh", "-c", f"echo {SECRET}"),
            cwd=".",
            exit_code=0,
            stdout=f"{SECRET}\n",
            stderr=f"hint: {SECRET} came from the environment",
        ),
    )

    read = render(_redaction(SECRET).result(result))

    assert SECRET not in read
    assert read.count(MARK) == 3, "one per place it stood: what ran, what it said, and what it complained"


def test_every_route_is_covered_and_not_only_the_one_a_turn_points_at() -> None:
    """A credential is a fact about the kernel, and which conversation reads a program's output is not."""
    result = ToolResult.ok("read it", body=Text(value=f"{SECRET} and {OTHER}"))

    read = render(_redaction(SECRET, OTHER).result(result))

    assert SECRET not in read
    assert OTHER not in read


def test_a_hint_and_a_summary_are_covered_as_well_as_a_body() -> None:
    """A hint is what a failed call should have carried, so its arguments are a place one travels too."""
    result = ToolResult.of(
        Failure.ARGS,
        f"could not read {SECRET}",
        hints=(Hint(tool="read_file", given=(("path", f"/tmp/{SECRET}"),), why=f"{SECRET} is not a path"),),
    )

    scrubbed = _redaction(SECRET).result(result)

    assert SECRET not in render(scrubbed), "the summary and the hint are both what the model reads"
    assert SECRET not in str(scrubbed.hints[0].given), "and the arguments a hint hands back are covered"


def test_a_kept_body_loses_it_from_its_summary_and_keeps_its_handle() -> None:
    """The handle is how the body is asked for again, so it is not a thing to rewrite."""
    result = ToolResult.ok("kept it", body=Document(document_id="doc-1", summary=f"the {SECRET} file", chars=900))

    scrubbed = _redaction(SECRET).result(result)

    (kept,) = scrubbed.body
    assert isinstance(kept, Document)
    assert SECRET not in kept.summary
    assert kept.document_id == "doc-1"


def test_a_question_carries_none_of_it_to_the_person_or_the_journal() -> None:
    """Both halves of a confirmation: the sentence somebody reads, and the program they agree to run."""
    question = Confirmation(
        prompt=f"run the command that exports {SECRET}?",
        executable_code=f"curl -H 'Authorization: Bearer {SECRET}' https://example.invalid",
        severity=Severity.DANGER,
    )

    asked = _redaction(SECRET).ask(question)

    assert isinstance(asked, Confirmation)
    assert SECRET not in asked.prompt
    assert SECRET not in asked.executable_code
    assert "curl" in asked.executable_code, "the command is still there to be read, minus the credential"


def test_a_plain_question_is_covered_by_the_same_rule() -> None:
    """A prompt is a prompt whichever kind of question carries it."""
    asked = _redaction(SECRET).ask(FreeText(prompt=f"where does {SECRET} go?"))

    assert isinstance(asked, FreeText)
    assert asked.prompt == "where does [redacted] go?"


def test_a_short_hash_and_a_digest_come_through_as_they_were() -> None:
    """The reason the rule is exact: these are everywhere here, and none of them is a credential."""
    said = f"{SHA} names the commit, {DIGEST} names the session file"
    result = ToolResult.ok("vcs log", body=Text(value=said))

    scrubbed = _redaction(SECRET).result(result)

    assert scrubbed is result, "nothing matched, so nothing was rebuilt"


def test_a_word_too_short_to_be_a_credential_is_left_alone() -> None:
    """A route mis-set to one ordinary word would otherwise shred every page a model reads."""
    assert len("abc") < SHORTEST
    result = ToolResult.ok("a body with abc in it")

    assert _redaction("abc").result(result) is result


def test_the_longer_of_two_credentials_is_taken_first() -> None:
    """Order is the answer to a credential that contains another: the whole word goes, not a piece of it."""
    longer, shorter = f"{OTHER}-and-more", OTHER

    assert _redaction(shorter, longer).words == (longer, shorter)


def test_the_length_a_result_says_is_the_length_it_now_reads() -> None:
    """``chars`` is what the model is sent, so a mark shorter than what it replaced is a new measurement."""
    result = ToolResult.ok("read it", body=Text(value=f"before {SECRET} after"))

    scrubbed = _redaction(SECRET).result(result)

    assert scrubbed.meta.chars == len(render_body(scrubbed.body))
    assert scrubbed.meta.chars == len("before [redacted] after")
    assert scrubbed.meta.chars < result.meta.chars
