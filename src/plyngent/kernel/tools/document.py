"""Tools whose operand is the content of one file — the document half of the tool surface.

A document tool reads, searches or changes **one** operand, and that operand is named in one of two
ways: a ``path`` (a file or a directory in the workspace) or a ``document_id`` (a handle a previous
result carried when its body was too long to send). The two are the same question asked of two stores,
so one tool holds
them as two fields — and a call gives exactly one of them, which is the rule :func:`locator` enforces
before any handler runs.

A body too long for the conversation is not cut in place: the tool that produced it hands it to the
document store and puts a handle in the result instead (:func:`kept`). That is why the reading tools
here also *return* handles: which of the two a call gets back is the size of the answer
of call it was.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import file_digest, sha256
from typing import TYPE_CHECKING, Annotated, Any

import msgspec

from plyngent.kernel.access import AccessMode
from plyngent.kernel.documents import MAX_KEPT_BYTES, MAX_TEXT_CHARS, TEXT_MEDIA, picture_media
from plyngent.kernel.failure import Failure
from plyngent.kernel.listing import walk
from plyngent.kernel.paths import display
from plyngent.kernel.toolresult import Effects, Hint, Part, Skips, Text, ToolResult
from plyngent.kernel.tools import lifted
from plyngent.kernel.tools.bodies import kept, kept_bytes
from plyngent.kernel.tools.fs import LISTDIR
from plyngent.kernel.toolspec import ArgsError, Group, Mutation, Res, Role, ToolArgs, ToolSpec, argument
from plyngent.kernel.words import counted
from plyngent.kernel.workspace import PathRefused
from plyngent.wire.ask import Severity

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from plyngent.kernel.cancel import Scope
    from plyngent.kernel.documents import Kept
    from plyngent.kernel.env import Env
    from plyngent.kernel.reads import Reads

_LINENO_WIDTH = 6
"""How wide a line number is written: ``    12|text``. The width is fixed so that a file read twice
lines up, and so that the number sits in a column of its own at the head of the line.
"""

_UNREAD_PREVIEW = 8
"""How many unread line numbers a refusal quotes before it says how many there are in all."""

_ANCHOR_CHARS = 50
"""How much of the line at either edge of an edited range the call has to repeat, when that line is
longer than this: the end of the line above the range, the start of the line below it.
"""

_LINE_PREVIEW = 200
"""How much of a matching line a search shows: enough to recognise it."""


class ReadArgs(ToolArgs, kw_only=True):
    """Read a file under the workspace, or a document that was kept outside the conversation.

    Give exactly one of ``path`` (a file in the workspace) and ``document_id`` (a handle a previous
    result handed back for a body too long to send). ``offset`` is a 0-based line start (0 = the first
    line) and ``limit`` is how many lines to read (None = to the end).

    ``with_lineno=true`` puts each line's 1-based number in front of it (``    12|text``) and is what
    makes those lines editable with ``edit_lineno``: only lines a read showed with numbers may be
    edited, so read a margin around any range you plan to change. Reading the same file again is
    always allowed, and only lines actually shown become editable.
    """

    path: str = ""
    document_id: str = ""
    offset: Annotated[int, msgspec.Meta(ge=0)] = 0
    limit: int | None = None
    with_lineno: bool = False


async def read(env: Env, args: ReadArgs) -> ToolResult:
    """One file's text, or one document's, as the window the call asked for."""
    if args.document_id:
        return await _kept_window(env, args)
    try:
        target = env.resolve(args.path, AccessMode.READ)
    except PathRefused as exc:
        return lifted(exc)
    if not target.is_file():
        return _nothing_there(args.path, target)
    try:
        found = await env.scope().blocking(_read_file, target)
    except OSError as exc:
        return ToolResult.of(Failure.of(exc), f"read failed: {exc}")
    if isinstance(found, _Picture):
        return await _kept_picture(env, args.path, found)
    return await window(
        env,
        args.path,
        found,
        offset=args.offset,
        limit=args.limit,
        with_lineno=args.with_lineno,
        target=target,
    )


async def _kept_window(env: Env, args: ReadArgs) -> ToolResult:
    """A window over a document a previous result handed back."""
    found = await env.documents.get(env.session, args.document_id)
    if found is None:
        return _no_document(args.document_id)
    if found.kept.media != TEXT_MEDIA:
        return ToolResult.ok(_unlookable(found.kept))
    source = Source(text=found.data.decode("utf-8", errors="replace"), seen=(0, b""), replaced=False)
    return await window(
        env,
        found.kept.id,
        source,
        offset=args.offset,
        limit=args.limit,
        with_lineno=args.with_lineno,
    )


def _no_document(document_id: str) -> ToolResult:
    """The answer to a handle this session does not have: what it might be is a list away."""
    return ToolResult.of(
        Failure.MISSING,
        f"no document {document_id} in this session",
        hints=(Hint(tool=DOCUMENTS.name, why="see what was kept"),),
    )


def _unlookable(kept: Kept) -> str:
    """What a document whose media is not text can be read as, in this build: a description."""
    return (
        f"{kept.id} is {kept.media}, {kept.chars} bytes; the content is kept whole, but a picture cannot "
        "be shown yet, so say what you need in words"
    )


def _nothing_there(name: str, target: Path, *, make_with: ToolSpec | None = None) -> ToolResult:
    """The answer to a call that named something a content tool cannot read or edit.

    A directory is its own answer — a content tool never lists one, so the listing tool is offered
    instead. A missing file offers the tool that would create it, when the caller is one that could:
    reading a file that is not there is not a reason to write it.
    """
    if target.is_dir():
        return ToolResult.of(
            Failure.MISSING,
            f"not a file: {name}",
            hints=(Hint(tool=LISTDIR.name, given=(("path", name),), why="see what is in it"),),
        )
    hints = () if make_with is None else (Hint(tool=make_with.name, given=(("path", name),), why="make it first"),)
    return ToolResult.of(Failure.MISSING, f"file not found: {name}", hints=hints)


@dataclass(frozen=True, slots=True)
class Source:
    """A file as this build can read it: its text, when it was last written, and what reading cost.

    ``replaced`` says some bytes were not UTF-8 and became ``\ufffd``. It is carried out to the summary,
    never swallowed: a model told nothing would take a replacement character for the file's own content
    and start guessing at what it used to be.
    """

    text: str
    seen: tuple[int, bytes]
    replaced: bool


def _read_file(target: Path) -> Source | _Picture:
    """A file as a window of text, or as a picture; off the loop, read once either way.

    Which of the two it is, is decided by the bytes and never by the name: a file called ``.png`` may
    be a text file, and a picture saved without an extension is still a picture. The bytes of a picture
    are never decoded — a PNG read as text is a page of mojibake that a model would try to make sense
    of, and no summary would undo that.
    """
    data = target.read_bytes()
    media = picture_media(data)
    if media is not None:
        return _Picture(media=media, data=data)
    seen = target.stat().st_mtime_ns, sha256(data).digest()
    try:
        return Source(text=data.decode("utf-8"), seen=seen, replaced=False)
    except UnicodeDecodeError:
        return Source(text=data.decode("utf-8", errors="replace"), seen=seen, replaced=True)


@dataclass(frozen=True, slots=True)
class _Picture:
    """A file whose bytes are a picture: what format they are, and the bytes themselves."""

    media: str
    data: bytes


async def _kept_picture(env: Env, name: str, picture: _Picture) -> ToolResult:
    """A picture as this build can give one: the whole file kept, and said what it is.

    Whether the pixels reach a model is decided above this layer — by the route's capability and by
    whether its dialect has a channel for an image at all (:mod:`plyngent.kernel.lm`) — so this says the
    three things that are true either way: which format the bytes are, how big they are, and the handle
    they were kept under. A tool that promised "you cannot see this" would be wrong on the next request,
    because the same result reasons differently down each route.
    """
    handle = await kept_bytes(
        env,
        picture.data,
        summary=f"{picture.media}, {len(picture.data)} bytes",
        media=picture.media,
    )
    if isinstance(handle, ToolResult):
        return handle
    return ToolResult.ok(
        f"read {name} ({picture.media}, {len(picture.data)} bytes) — kept as {handle.document_id}",
        body=handle,
    )


async def window(
    env: Env,
    name: str,
    source: Source,
    *,
    offset: int = 0,
    limit: int | None = None,
    with_lineno: bool = False,
    target: Path | None = None,
) -> ToolResult:
    """One window over the text, numbered when the call asked for numbers.

    It takes the values themselves, with no argument package, because this is the one reading of a text's
    window that the kernel has: ``read`` asks it about a file or a kept document, and a tool that reads
    text which is not the workspace's — a skill's — asks it too, so that a window cuts in the same place
    and hands back the same handle wherever it was asked for.

    ``target`` is the file the text came from and is what line numbers are recorded against; a
    document is not a file, so a window over one is never made editable by reading it. And nothing is
    recorded when the window was too long to send: the handle is not the lines, and an edit built on
    numbers nobody saw is the case this record exists to refuse.
    """
    lines = source.text.splitlines(keepends=True)
    if not lines:
        return ToolResult.ok(f"read {name} (nothing in it)")
    start = offset
    end = len(lines) if limit is None else min(len(lines), start + max(0, limit))
    if start >= len(lines):
        return ToolResult.ok(f"read {name}: no lines at offset {start} (it has {len(lines)}, offset is 0-based)")
    shown = lines[start:end]
    body = _numbered(shown, start + 1) if with_lineno else "".join(shown)
    summary = f"read {name} (lines {start + 1}-{end} of {len(lines)})"
    if source.replaced:
        summary += " — not utf-8, so some bytes were replaced"
    part = await kept(env, body, summary=f"{name}, lines {start + 1}-{end} of {len(lines)}")
    if isinstance(part, ToolResult):
        return part
    if with_lineno and target is not None and isinstance(part, Text):
        env.reads.mark(target, range(start + 1, end + 1), seen=source.seen)
    return ToolResult.ok(summary, body=part)


def _numbered(lines: list[str], first: int) -> str:
    """The lines with their numbers in front, in the shape ``edit_lineno`` counts lines by."""
    return "".join(
        f"{first + index:>{_LINENO_WIDTH}}|{line.rstrip(chr(10) + chr(13))}\n" for index, line in enumerate(lines)
    )


def locator(args: Any) -> None:
    """Exactly one of two locators: both is a guess about which was meant, neither is not a request."""
    named = str(argument(args, "path") or "").strip()
    handle = str(argument(args, "document_id") or "").strip()
    if named and handle:
        msg = "give either 'path' or 'document_id', not both: they name two different things"
        raise ArgsError("", msg)
    if not named and not handle:
        msg = "give 'path' (a path in the workspace) or 'document_id' (a handle a result carried)"
        raise ArgsError("", msg)


class SearchArgs(ToolArgs, kw_only=True):
    """Find the lines of one file, of one kept document, or of every file under a directory.

    ``pattern`` is a **Python** ``re`` regex matched per line, with multiline on — a filename glob is
    not a regex, so ``**/*.py`` draws a refusal that says what went wrong. Give exactly one of ``path``
    (a file or a directory in the workspace) and ``document_id`` (a handle a result carried).

    ``max_matches`` bounds how many hits come back, and a list that was cut says so.
    ``context_lines`` shows that many lines around each hit: a hit reads ``12: text`` and a line shown
    for its company reads ``13- text``, the way a person reading a diff expects. A hit under a
    directory names its file first (``src/x.py:12 text``), because a tree has more than one of them.
    """

    path: str = ""
    document_id: str = ""
    pattern: Annotated[str, msgspec.Meta(min_length=1)]
    max_matches: Annotated[int, msgspec.Meta(ge=1)] = 100
    context_lines: Annotated[int, msgspec.Meta(ge=0)] = 0


async def search(env: Env, args: SearchArgs) -> ToolResult:
    """The matching lines of one operand, with as much company as the call asked for."""
    try:
        regex = compile_lines(args.pattern)
    except re.error as exc:
        return ToolResult.of(Failure.ARGS, f"invalid regex: {exc}")
    if args.document_id:
        found = await _document_text(env, args.document_id)
        return found if isinstance(found, ToolResult) else _matched(found[0], found[1], regex, args)
    return await _at_path(env, args, regex)


async def _at_path(env: Env, args: SearchArgs, regex: re.Pattern[str]) -> ToolResult:
    """The path half of a search: one file, or every file under a directory."""
    try:
        target = env.resolve(args.path, AccessMode.READ)
    except PathRefused as exc:
        return lifted(exc)
    if target.is_dir():
        return await _in_tree(env, args, regex, target)
    if not target.is_file():
        return _nothing_there(args.path, target)
    text = await _scan_text(args.path, target, scope=env.scope())
    if isinstance(text, str):
        return _matched(args.path, text, regex, args)
    assert text is not None, "one file is never 'left out': that is a tree search's tally"
    return text


def _matched(name: str, text: str, regex: re.Pattern[str], args: SearchArgs) -> ToolResult:
    """One operand's hits, each line with its number."""
    lines = text.splitlines()
    hits = [index for index, line in enumerate(lines) if regex.search(line)]
    if not hits:
        return ToolResult.ok(f"no line of {name} matches {args.pattern!r}")
    shown = hits[: args.max_matches]
    body = around(lines, shown, args.context_lines)
    summary = f"{matches(len(shown))} in {name}"
    if len(shown) < len(hits):
        summary = f"{len(shown)} of {len(hits)} matches in {name}"
        body.append(f"...[truncated at {args.max_matches} matches]")
    return ToolResult.ok(summary, body=Text(value="\n".join(body)))


async def _in_tree(env: Env, args: SearchArgs, regex: re.Pattern[str], base: Path) -> ToolResult:
    """Every line under a directory that matches, one file at a time, and what went unlooked at.

    A tree search is the one search where "no match" can mean "did not look", so everything left out
    is counted and said: a file the rules keep back, one bigger than this build holds, one that is a
    picture, one that cannot be read. The walk is a listing's own, so what a search sees in a tree is
    what ``tree`` shows in it.
    """
    scope = env.scope()
    listing = await scope.blocking(walk, env.workspace, base)
    left_out: dict[tuple[str, str], int] = {}
    body: list[str] = []
    touched: set[str] = set()
    hits_so_far = 0
    cut = False
    for entry in listing.entries:
        if entry.is_dir or hits_so_far >= args.max_matches:
            continue
        where = base / entry.relative
        text = await _scan_text(where.name, where, scope=scope, left_out=left_out)
        if not isinstance(text, str):
            continue
        lines = text.splitlines()
        hits = [index for index, line in enumerate(lines) if regex.search(line)]
        if not hits:
            continue
        room = args.max_matches - hits_so_far
        hits_so_far += len(hits)
        cut = cut or len(hits) > room
        touched.add(entry.relative.as_posix())
        body.extend(around_in(entry.relative.as_posix(), lines, hits[:room], args.context_lines))
    if cut:
        body.append(f"...[truncated at {args.max_matches} matches]")
    summary = f"{matches(min(hits_so_far, args.max_matches))} in {counted(len(touched), 'file')} under {args.path}"
    if not touched:
        summary = f"no line under {args.path} matches {args.pattern!r}"
    said = _leftovers(left_out, listing.skipped)
    if said:
        body.append(said)
    return ToolResult.ok(summary, body=Text(value="\n".join(body)))


def _leftovers(counted_out: Mapping[tuple[str, str], int], skipped: Skips) -> str:
    """What a tree search did not look at, in one sentence, or nothing when it looked at everything."""
    parts = [f"{counted(how_many, noun)}{f' {why}' if why else ''}" for (noun, why), how_many in counted_out.items()]
    kept = skipped.files + skipped.dirs
    if kept:
        parts.append(f"{counted(kept, 'path')} the rules keep back")
    if not parts:
        return ""
    return f"not searched: {', '.join(parts)}"


def around_in(name: str, lines: list[str], hits: list[int], context: int) -> list[str]:
    """``around``, with every line named by the file it is in — a tree has more than one of them."""
    said: list[str] = []
    last = -1
    for hit in hits:
        first = max(0, hit - context)
        if said and first > last + 1:
            said.append("--")
        for index in range(max(first, last + 1), min(len(lines), hit + context + 1)):
            said.append(f"{name}{':' if index == hit else '-'}{index + 1} {clipped(lines[index])}")
            last = index
    return said


def compile_lines(pattern: str, *, case_insensitive: bool = False) -> re.Pattern[str]:
    """A pattern as the one kind of search this kernel does: a Python ``re``, matched per line.

    Compiled here once, so that "per line" and "multiline on" are one decision —
    a search that forgot ``MULTILINE`` would answer differently about ``^`` and nobody would notice
    until a file had anchors in it.

    Raises:
        re.error: The pattern is not a regular expression.
    """
    return re.compile(pattern, re.MULTILINE | (re.IGNORECASE if case_insensitive else 0))


async def _document_text(env: Env, document_id: str) -> tuple[str, str] | ToolResult:
    """A kept document's text, or what to answer when there is no such document."""
    found = await env.documents.get(env.session, document_id)
    if found is None:
        return _no_document(document_id)
    if found.kept.media != TEXT_MEDIA:
        return ToolResult.ok(_unlookable(found.kept))
    return found.kept.id, found.data.decode("utf-8", errors="replace")


async def _scan_text(
    name: str, target: Path, *, scope: Scope, left_out: dict[tuple[str, str], int] | None = None
) -> str | ToolResult | None:
    """This file's text, or why a line-by-line scan of it is not a thing this call will do.

    A search holds one file's text in memory a line at a time, so a file past what this build keeps is
    refused before it is read: the size on disk is the first answer (it counts bytes, so it refuses a
    little early on multi-byte text, which is the safe direction), and the text's own length is the
    exact one after decoding.

    ``left_out`` is how a tree search collects the files it could not look at: given one, such a file is
    counted under its reason and answered with ``None``, because one unreadable file in a tree belongs in
    a sentence at the end.
    """
    try:
        size = (await scope.blocking(target.stat)).st_size
        if size > MAX_KEPT_BYTES:
            return _left(_too_big(name, size, "bytes"), left_out, "file", "past the size a search holds")
        source = await scope.blocking(_read_file, target)
    except OSError as exc:
        return _left(ToolResult.of(Failure.of(exc), f"search failed: {exc}"), left_out, "file", "unreadable")
    if isinstance(source, _Picture):
        return _left(
            ToolResult.ok(f"search {name}: it is {source.media}, and a picture has no lines to match"),
            left_out,
            "picture",
        )
    if len(source.text) > MAX_TEXT_CHARS:
        return _left(_too_big(name, len(source.text), "characters"), left_out, "file", "past the size a search holds")
    return source.text


def _left(result: ToolResult, tally: dict[tuple[str, str], int] | None, noun: str, why: str = "") -> ToolResult | None:
    """Count one file a tree search could not look at, or answer the call that named it alone."""
    if tally is None:
        return result
    tally[noun, why] = tally.get((noun, why), 0) + 1
    return None


def _too_big(name: str, size: int, unit: str) -> ToolResult:
    """A search over text this build will not hold: the number, and what to do about it."""
    return ToolResult.of(
        Failure.LIMIT,
        f"{name} is {size} {unit}, more than this build holds at once ({MAX_TEXT_CHARS}): "
        "read it in windows, or run a program that searches it",
    )


def around(lines: list[str], hits: list[int], context: int) -> list[str]:
    """The hit lines with their neighbours, hits marked and neighbours not, each line written once.

    Windows that overlap are merged into one, and a group that starts after a gap is
    separated by ``--``: two hits forty lines apart read as two places.
    """
    said: list[str] = []
    last = -1
    for hit in hits:
        first = max(0, hit - context)
        if said and first > last + 1:
            said.append("--")
        for index in range(max(first, last + 1), min(len(lines), hit + context + 1)):
            said.append(f"{index + 1}{':' if index == hit else '-'} {clipped(lines[index])}")
            last = index
    return said


def clipped(line: str) -> str:
    """One line, cut where it stops being worth reading — a minified file has lines of megabytes."""
    return line if len(line) <= _LINE_PREVIEW else line[:_LINE_PREVIEW] + "…"


def matches(count: int) -> str:
    """A count of matches, singular where one is one."""
    return f"{count} match" if count == 1 else f"{count} matches"


class DocumentsArgs(ToolArgs, kw_only=True):
    """List the documents this conversation has kept outside itself.

    One line per document: the handle, the media type, how big it is, and which part of the file or
    which call it came from. A handle names content a result could not carry whole:
    ``read(document_id=…)`` reads a window of it and ``search(document_id=…)`` looks for a pattern in
    it. Nothing in another conversation is ever listed here.
    """


async def documents(env: Env, _args: DocumentsArgs) -> ToolResult:
    listed = await env.documents.listing(env.session)
    if not listed:
        return ToolResult.ok("nothing was kept in this conversation")
    lines = [f"{item.id}\t{item.media}\t{item.chars} chars\t{item.summary}" for item in listed]
    return ToolResult.ok(f"{len(listed)} kept", body=Text(value="\n".join(lines)))


READ = ToolSpec(
    name="read",
    group=Group.DOCUMENT,
    args=ReadArgs,
    run=read,
    uses=Res.PATHS | Res.DOCUMENT,
    roles={"path": Role.READ},
    guard=locator,
)


class WriteFileArgs(ToolArgs, kw_only=True):
    """Write text content to a file under the workspace (creates parent directories).

    Refuses to replace an existing file: pass ``overwrite=true`` to replace it.
    """

    path: str
    content: str
    overwrite: bool = False


async def write_file(env: Env, args: WriteFileArgs) -> ToolResult:
    workspace = env.workspace
    try:
        target = env.resolve(args.path, AccessMode.WRITE)
    except PathRefused as exc:
        return lifted(exc)
    if target.is_file() and not args.overwrite:
        return ToolResult.of(
            Failure.BLOCKED,
            f"file exists: {args.path}",
            hints=(Hint(tool=WRITE_FILE.name, given=(("overwrite", "true"),), why="replace it on purpose"),),
        )

    try:
        effects = await env.scope().blocking(_write, target, args)
    except OSError as exc:
        return ToolResult.of(Failure.of(exc), f"write failed: {exc}", effects=Effects(changed=(target,)))
    return ToolResult.ok(
        f"wrote {len(args.content)} chars to {display(target, root=workspace.root)}",
        effects=effects,
    )


def _write(target: Path, args: WriteFileArgs) -> Effects:
    target.parent.mkdir(parents=True, exist_ok=True)
    data = args.content.encode("utf-8")
    after = sha256(data).digest()
    try:
        handle = target.open("xb")
    except FileExistsError:
        if not args.overwrite or not target.is_file():
            raise
        with target.open("r+b") as stream:
            size = target.stat().st_size
            before = file_digest(stream, "sha256").digest()
            _ = stream.seek(0)
            _ = stream.write(data)
            _ = stream.truncate()
        return Effects(changed=(target,), before_digest=before, before_size=size, after_digest=after)
    with handle:
        _ = handle.write(data)
    return Effects(changed=(target,), created=True, after_digest=after)


WRITE_FILE = ToolSpec(
    name="write_file",
    group=Group.DOCUMENT,
    args=WriteFileArgs,
    run=write_file,
    uses=Res.PATHS,
    mutates=Mutation.WORKSPACE,
    roles={"path": Role.WRITE},
    # Created or replaced are two different asks: without ``overwrite`` this call can only make a
    # path that was not there, so it is the lightest thing a write can be. With it, it is a replace,
    # and it is asked every time — an approval to create a file says nothing about overwriting one.
    severity=Severity.ROUTINE,
    escalates={"overwrite": Severity.CONFIRM},
)


class EditReplaceArgs(ToolArgs, kw_only=True):
    """Replace occurrences of ``old_string`` with ``new_string`` in a file.

    Replacements go left to right and never overlap, and ``max_replaces`` bounds how many are made
    (default one: the first match only). Raise it to change several identical hits at once, and give a
    more specific ``old_string`` when one particular hit is meant. The answer says how many of how many
    were replaced, so a partial replacement shows up, and nobody has to take it on trust.
    """

    path: str
    old_string: Annotated[str, msgspec.Meta(min_length=1)]
    new_string: str
    max_replaces: Annotated[int, msgspec.Meta(ge=1)] = 1


async def edit_replace(env: Env, args: EditReplaceArgs) -> ToolResult:
    try:
        target = env.resolve(args.path, AccessMode.WRITE)
    except PathRefused as exc:
        return lifted(exc)
    if not target.is_file():
        return _nothing_there(args.path, target, make_with=WRITE_FILE)
    try:
        applied = await env.scope().blocking(_replaced, target, args)
    except OSError as exc:
        return ToolResult.of(Failure.of(exc), f"edit failed: {exc}", effects=Effects(changed=(target,)))
    if applied.found == 0:
        return _no_match(args)
    change = f" ('{_excerpt(args.old_string)}' → '{_excerpt(args.new_string)}')"
    unit = "occurrence" if applied.replaced == 1 else "occurrences"
    summary = f"replaced {applied.replaced} {unit} in {args.path}{change}"
    body: tuple[Part, ...] = ()
    if applied.replaced < applied.found:
        left = applied.found - applied.replaced
        summary += f" ({applied.replaced} of {applied.found} matches)"
        body = (
            Hint(
                tool=EDIT_REPLACE.name,
                given=(("max_replaces", str(applied.found)),),
                why=f"{left} more of them are still there",
            ),
        )
    return ToolResult.ok(
        summary,
        body=body,
        effects=Effects(
            changed=(target,), before_digest=applied.digest, after_digest=applied.after, before_size=applied.size
        ),
    )


@dataclass(frozen=True, slots=True)
class _Applied:
    """What one replacement did: how often the text was there, and how often it was changed."""

    found: int
    replaced: int
    after: bytes = b""
    digest: bytes = b""
    size: int = 0


def _replaced(target: Path, args: EditReplaceArgs) -> _Applied:
    """Count the matches, replace as many as the call allowed, and write; off the loop."""
    raw = target.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    found = _count(text, args.old_string)
    if found == 0:
        return _Applied(found=0, replaced=0)
    replaced = min(args.max_replaces, found)
    after = _write_exactly(target, text.replace(args.old_string, args.new_string, replaced))
    return _Applied(found=found, replaced=replaced, after=after, digest=sha256(raw).digest(), size=len(raw))


def _count(text: str, needle: str) -> int:
    """How often *needle* is in *text*, left to right and without overlaps — the count ``str.replace`` makes."""
    seen = 0
    at = text.find(needle)
    while at >= 0:
        seen += 1
        at = text.find(needle, at + len(needle))
    return seen


def _excerpt(text: str, limit: int = 40) -> str:
    """One line of a change, so the answer says what it touched, along with how often."""
    one = " ".join(text.split())
    return one if len(one) <= limit else one[:limit] + "…"


def _written(held: tuple[tuple[Role, Path], ...]) -> Path | None:
    """The one path this call writes, or ``None`` when it named a number of them."""
    written = [path for role, path in held if role is Role.WRITE]
    return written[0] if len(written) == 1 else None


def _no_match(args: EditReplaceArgs) -> ToolResult:
    """What a replacement answers when the text it names is not in the file at all."""
    return ToolResult.of(
        Failure.MISSING,
        f"old_string not found in {args.path}",
        hints=(Hint(tool=READ.name, given=(("path", args.path),), why="see what is there now"),),
    )


def _rehearse_replace(args: EditReplaceArgs, held: tuple[tuple[Role, Path], ...]) -> ToolResult | None:
    """Whether this replacement has anything to replace, decided before anybody is asked.

    The anchor is text the model wrote out of what it read earlier, so "the file does not have it" is
    the ordinary mistake and not the accident. Asked first, that mistake costs a person a question and
    a yes; answered here, it costs a read the call would have made anyway. Only zero matches answers:
    one match is a file to change, and whether the change is the one meant is not this call's question.
    """
    target = _written(held)
    if target is None:
        return None
    try:
        with target.open(encoding="utf-8", errors="replace", newline="") as handle:
            text = handle.read()
    except OSError:
        return None
    return None if _count(text, args.old_string) else _no_match(args)


def _rehearse_lineno(args: EditLinenoArgs, held: tuple[tuple[Role, Path], ...]) -> ToolResult | None:
    """Whether this numbered edit can be made at all, decided before anybody is asked.

    Both refusals are already decided without writing: the range against the file's length, and the two
    anchors against the lines they repeat. The same two functions are what the run calls, so an answer
    here and an answer there are one sentence, and the file having moved in between is the run's
    business.
    """
    target = _written(held)
    if target is None:
        return None
    try:
        lines = _lines_of(target)
    except OSError:
        return None
    unappliable = _unappliable(args, len(lines))
    if unappliable is not None:
        return ToolResult.of(Failure.ARGS, unappliable)
    return _unanchored(args, lines)


EDIT_REPLACE = ToolSpec(
    name="edit_replace",
    group=Group.DOCUMENT,
    args=EditReplaceArgs,
    run=edit_replace,
    uses=Res.PATHS,
    mutates=Mutation.WORKSPACE,
    roles={"path": Role.WRITE},
    rehearse=_rehearse_replace,
)


class EditLinenoArgs(ToolArgs, kw_only=True):
    """Replace lines ``start_line``..``end_line`` (1-based, inclusive) in a file.

    ``new_content`` may be multi-line, and an empty string deletes the range. The numbers are the ones
    ``read(with_lineno=true)`` writes, and only lines such a read showed may be changed — reading the
    file again is how a range becomes valid, and a file that changed since it was read has to be read
    again before its numbers mean anything.

    To append, use ``start_line = end_line = one past the last line``, with the last line already read.

    **A replace is taken back to nothing else.** A call that says "lines 40-42 hold this" and puts the
    same words back below 42 grows a file by a paragraph, and nothing in the edit itself can tell that
    from what was asked for. So ``before`` and ``after`` are what says the range is the one meant:
    ``before`` repeats line ``start_line - 1`` and ``after`` repeats line ``end_line + 1``, the two lines
    the edit leaves alone. Neither is written anywhere.

    Each is that line's own text as the numbered read showed it, with the ``12|`` in front taken off —
    an anchor carrying a line number is not the line, and does not match. Copying the whole line is
    always enough, however long it is, and is the form to use: a line longer than fifty characters may
    also be given by its tail above the range or its head below, and never by fewer than fifty.

    ``null`` is that there is no such line, which is the top of the file for ``before`` and the bottom
    for ``after``; ``""`` is that the line is blank. So an empty ``new_content`` is an instruction to
    delete while an empty ``before`` is a fact about the file. Both edges are required, so a read whose
    window stops at the range does not carry them: read one line either side before naming it.
    """

    path: str
    start_line: Annotated[int, msgspec.Meta(ge=1)]
    end_line: Annotated[int, msgspec.Meta(ge=1)]
    new_content: str
    before: str | None
    after: str | None


async def edit_lineno(env: Env, args: EditLinenoArgs) -> ToolResult:
    try:
        target = env.resolve(args.path, AccessMode.WRITE)
    except PathRefused as exc:
        return lifted(exc)
    if not target.is_file():
        return _nothing_there(args.path, target, make_with=WRITE_FILE)
    try:
        raw = await env.scope().blocking(target.read_bytes)
        lines = raw.decode("utf-8", errors="replace").splitlines(keepends=True)
    except OSError as exc:
        return ToolResult.of(Failure.of(exc), f"edit failed: {exc}")
    unappliable = _unappliable(args, len(lines))
    if unappliable is not None:
        return ToolResult.of(Failure.ARGS, unappliable)
    return await _numbered_edit(env, target, args, lines, raw)


def _lines_of(target: Path) -> list[str]:
    """A file as the lines an edit addresses, with their own line endings, read off the loop.

    Read with newline translation off, so that a file written with carriage returns keeps them: the
    lines an edit is given are the lines the file has, and rewriting them with a different ending would
    touch every line of a file the model asked to change one of.
    """
    with target.open(encoding="utf-8", errors="replace", newline="") as handle:
        return handle.read().splitlines(keepends=True)


def _write_exactly(target: Path, text: str) -> bytes:
    """Write text without touching its line endings; off the loop with the rest of the syscalls."""
    data = text.encode("utf-8")
    _ = target.write_bytes(data)
    return sha256(data).digest()


def _unappliable(args: EditLinenoArgs, count: int) -> str | None:
    """Why this range cannot be an edit of a file of *count* lines, or ``None`` when it can.

    Appending is the one case where a line number may be one past the end: the place after the last
    line is a place an edit can write.
    """
    if args.end_line < args.start_line:
        return f"end_line {args.end_line} is before start_line {args.start_line}"
    if args.start_line > count + 1:
        return f"start_line {args.start_line} is past the end of the file ({count} lines)"
    if args.start_line == count + 1 and args.end_line != args.start_line:
        return "a line past the end is where an append goes, so end_line must equal start_line"
    return None


def _unanchored(args: EditLinenoArgs, lines: list[str]) -> ToolResult | None:
    """Why the call's account of the lines at its range's edges does not hold, or ``None`` when it does.

    A numbered edit is the one edit that carries none of the text it replaces, so the call repeats
    what sits just outside the range: ``before`` is the line above it and ``after`` the line below,
    with ``None`` saying there is no such line. Both are compared the same way — the trailing whitespace
    the numbered read added is gone from either side — and then by the end above the range and by the
    start below, because those are the ends a reader copies: the one nearest the edit, and the one whose
    indentation is the evidence.

    A range that reaches both ends of a file that has lines is a whole-file replacement: it has no
    edge to anchor on, and ``write_file`` is the tool that replaces a file.
    """
    count = len(lines)
    above = lines[args.start_line - 2].rstrip() if args.start_line > 1 else None
    below = lines[args.end_line].rstrip() if args.end_line < count else None
    if above is None and below is None and count > 0:
        return ToolResult.of(
            Failure.ARGS,
            f"{args.path}: this range is the whole file, which has no edge to anchor on; "
            f"{WRITE_FILE.name} replaces a file",
        )
    for side, said, line, number, at_end in (
        ("before", args.before, above, args.start_line - 1, True),
        ("after", args.after, below, args.end_line + 1, False),
    ):
        unmet = _edge_problem(side, said, line, number=number, at_end=at_end)
        if unmet is None:
            continue
        failure, said_so = unmet
        if failure is Failure.ARGS:
            return ToolResult.of(failure, f"{args.path}: {said_so}")
        return ToolResult.of(
            failure,
            f"{args.path}: {said_so}",
            hints=(_read_hint(args.path, args.start_line, args.end_line, count),),
        )
    return None


def _edge_problem(
    side: str, said: str | None, line: str | None, *, number: int, at_end: bool
) -> tuple[Failure, str] | None:
    """What is wrong with one edge's restatement: the shape of it, the line it names, or nothing.

    Three states are told apart, and each is a fact about the *call*: which
    side has nothing there, an anchor longer than the line it names, and an anchor that is not that
    line's tail or its head. The wording is the difference the model needs, and it costs no round trip
    for a call that did read the line and copied it wrong; a sentence that said only "this is not the
    line" left it unable to tell what to change.

    What is never said is the line itself, or how much of its beginning happens to agree: an answer
    that either of them carried would let a caller learn the file from a refusal and stop reading.
    """
    if line is None and said is None:
        return None
    where = "above" if at_end else "below"
    if line is None or said is None:
        unmet = (
            f"there is no line {where} the range, so {side} has to be null"
            if line is None
            else f"there is a line {where} the range, so {side} has to repeat it"
        )
        return Failure.BLOCKED, unmet
    anchor = said.rstrip()
    needed = min(_ANCHOR_CHARS, len(line))
    if len(anchor) < needed:
        edge = "last" if at_end else "first"
        return (
            Failure.ARGS,
            f"{side} is {len(anchor)} characters, and an anchor is the whole line or its {edge} {_ANCHOR_CHARS}",
        )
    if len(anchor) > len(line):
        return Failure.BLOCKED, f"{side} is longer than the line {where} the range"
    agrees = line.endswith(anchor) if at_end else line.startswith(anchor)
    if not agrees:
        edge = "end" if at_end else "start"
        return Failure.BLOCKED, f"line {number} does not {edge} with what {side} gave"
    return None


async def _numbered_edit(env: Env, target: Path, args: EditLinenoArgs, lines: list[str], raw: bytes) -> ToolResult:
    """The edit itself, once the range is one the model was allowed to name."""
    count = len(lines)
    unread = _unread(env.reads, target, args, count)
    if unread:
        which = f"line {_spoken(unread)}" if len(unread) == 1 else f"lines {_spoken(unread)}"
        return ToolResult.of(
            Failure.BLOCKED,
            f"{args.path}: {which} not read with numbers" + _window(env, target),
            hints=(_read_hint(args.path, args.start_line, args.end_line, count),),
        )
    before = await env.scope().blocking(_changed_before, target, env.reads)
    if before:
        return ToolResult.of(
            Failure.BLOCKED,
            f"{args.path} changed since it was read: its line numbers may be stale",
            hints=(_read_hint(args.path, args.start_line, args.end_line, count),),
        )
    unanchored = _unanchored(args, lines)
    if unanchored is not None:
        return unanchored
    try:
        summary, after = await env.scope().blocking(_applied_edit, target, args, lines)
    except OSError as exc:
        return ToolResult.of(Failure.of(exc), f"edit failed: {exc}", effects=Effects(changed=(target,)))
    return ToolResult.ok(
        summary,
        effects=Effects(
            changed=(target,), before_digest=sha256(raw).digest(), after_digest=after, before_size=len(raw)
        ),
    )


def _unread(read: Reads, target: Path, args: EditLinenoArgs, count: int) -> tuple[int, ...]:
    """The lines of the range that no numbered read has shown.

    An append needs the last line read, since the range of new lines is empty: otherwise the model
    is appending to a file it has never seen the end of. A file with nothing in it has nothing to
    clobber, so an append into one needs no read at all.
    """
    shown = read.lines(target)
    if args.start_line == count + 1:
        return () if count == 0 or count in shown else (count,)
    return tuple(sorted(set(range(args.start_line, args.end_line + 1)) - shown))


def _spoken(lines: tuple[int, ...]) -> str:
    """A few numbers, and how many there are when a few is not all of them."""
    shown = ", ".join(str(line) for line in lines[:_UNREAD_PREVIEW])
    return shown if len(lines) <= _UNREAD_PREVIEW else f"{shown}, … ({len(lines)} in all)"


def _window(env: Env, target: Path) -> str:
    """Which lines of this file the turn has read at all, when it has read some."""
    shown = env.reads.lines(target)
    return f" (this turn read lines {min(shown)}-{max(shown)})" if shown else ""


def _read_hint(name: str, start_line: int, end_line: int, count: int) -> Hint:
    """The numbered read covering the range, with a margin so the lines next to it are editable too.

    ``offset`` counts from zero and a line number from one, so the call is given as the arguments it
    needs, sparing the model the subtraction.
    """
    first = max(1, start_line - 3)
    last = max(first, min(count, end_line + 3))
    return Hint(
        tool=READ.name,
        given=(("path", name), ("offset", str(first - 1)), ("limit", str(last - first + 1)), ("with_lineno", "true")),
        why="read it before changing it",
    )


def _changed_before(target: Path, read: Reads) -> bool:
    """Whether the file was written since the read whose line numbers this edit is built on."""
    seen = read.seen(target)
    if seen is None:
        return False
    try:
        current = target.stat().st_mtime_ns, sha256(target.read_bytes()).digest()
    except OSError:
        return True
    return current != seen


def _applied_edit(target: Path, args: EditLinenoArgs, lines: list[str]) -> tuple[str, bytes]:
    """Write the edit and say what it came to; off the loop with the rest of the syscalls."""
    if args.start_line == len(lines) + 1:
        return _appended(target, args, lines)
    return _replaced_lines(target, args, lines)


def _appended(target: Path, args: EditLinenoArgs, lines: list[str]) -> tuple[str, bytes]:
    """``new_content`` after the last line, with the file's own line ending."""
    newline = _newline_of(lines[-1:])
    block = _keepends(args.new_content, newline, trailing=False)
    if block and not block[-1].endswith("\n"):
        block[-1] += newline
    after = _write_exactly(target, "".join(lines) + "".join(block))
    if not lines:
        return f"appended {_lines_said(len(block))} to {args.path}", after
    return f"appended {_lines_said(len(block))} after line {len(lines)} in {args.path}", after


def _replaced_lines(target: Path, args: EditLinenoArgs, lines: list[str]) -> tuple[str, bytes]:
    """The range replaced by ``new_content``, keeping the endings the file already uses."""
    count = len(lines)
    end = min(args.end_line, count)
    newline = _newline_of(lines[args.start_line - 1 : end] or lines)
    block = _keepends(args.new_content, newline, trailing=end < count)
    after = _write_exactly(target, "".join([*lines[: args.start_line - 1], *block, *lines[end:]]))
    first = _excerpt(lines[args.start_line - 1].rstrip("\r\n"))
    where = f"line {args.start_line}" if args.start_line == end else f"lines {args.start_line}-{end}"
    return (
        f"replaced {where} ({_lines_said(end - args.start_line + 1)}; first: '{first}') "
        f"with {_lines_said(len(block))} in {args.path}",
        after,
    )


def _lines_said(count: int) -> str:
    """A count of lines, singular where one is one."""
    return f"{count} line" if count == 1 else f"{count} lines"


def _newline_of(lines: list[str]) -> str:
    """Which line ending to write with: the one the lines it replaces already used."""
    for line in lines:
        if line.endswith("\r\n"):
            return "\r\n"
        if line.endswith("\n"):
            return "\n"
    return "\n"


def _keepends(content: str, newline: str, *, trailing: bool) -> list[str]:
    """``content`` split into lines that carry *newline*.

    ``trailing`` says whether the last line must end with one: it must when something follows it, and
    it may not otherwise, because adding an ending the model did not write would change the last line
    of the file.
    """
    if not content:
        return []
    body = content.replace("\r\n", "\n").replace("\r", "\n")
    ends_with_newline = body.endswith("\n")
    parts = body.split("\n")
    if ends_with_newline:
        _ = parts.pop()
    kept: list[str] = []
    for index, part in enumerate(parts):
        last = index == len(parts) - 1
        kept.append(part if last and not (trailing or ends_with_newline) else part + newline)
    return kept


EDIT_LINENO = ToolSpec(
    name="edit_lineno",
    group=Group.DOCUMENT,
    args=EditLinenoArgs,
    run=edit_lineno,
    uses=Res.PATHS,
    mutates=Mutation.WORKSPACE,
    roles={"path": Role.WRITE},
    rehearse=_rehearse_lineno,
)

DOCUMENTS = ToolSpec(
    name="documents",
    group=Group.DOCUMENT,
    args=DocumentsArgs,
    run=documents,
    uses=Res.DOCUMENT,
)

SEARCH = ToolSpec(
    name="search",
    group=Group.DOCUMENT,
    args=SearchArgs,
    run=search,
    uses=Res.PATHS | Res.DOCUMENT,
    roles={"path": Role.READ},
    guard=locator,
)

SPECS: tuple[ToolSpec, ...] = (READ, WRITE_FILE, EDIT_REPLACE, EDIT_LINENO, SEARCH, DOCUMENTS)
