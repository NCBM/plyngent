"""The store of versions: what a call left, kept so a difference and a way back both exist.

These are mechanism assertions: a story reaches the store only through a turn, and what is
being held here — that a version is a patch on the one before it, that a removal is an absence and not
a missing line, that the tree the versions are about is never written to — has no second way in.
The store is a real repository because a fake would have to answer every question git answers, and the
question these tests ask is whether this build asks git the right one.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import threading
from typing import TYPE_CHECKING

import pytest

from plyngent.kernel.cancel import CancelToken
from plyngent.kernel.history import (
    BRANCH,
    History,
    HistoryLimitError,
    HistoryLimits,
    SweepBudget,
    Unwilling,
    history_path,
)
from plyngent.wire.event import Refusal
from tests import repositories

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(repositories.MISSING, reason="the store is built on git, and this machine has none")

_SCOPE = CancelToken().at("turn", "call")
"""The scope a version is recorded on. A turn's, in a real run; here, one nothing ever stops, because what
these tests ask is what git was asked.
"""


def _store(root: Path) -> History:
    """The store a workspace at ``root`` would have: beside the journal, which is outside the tree.

    ``root.parent`` stands in for the data directory: the journal of a workspace never lives inside it
    (opening the program leaves the tree as it found it), and neither does this.
    """
    return History(root, history_path(root.parent / "data" / "journal.db"))


async def test_preview_checks_the_same_conflict_and_leaves_disk_and_head_alone(tmp_path: Path) -> None:
    store = _store(tmp_path)
    note = tmp_path / "note"
    _ = note.write_bytes(b"first")
    first = await store.record([note], scope=_SCOPE)
    _ = note.write_bytes(b"second")
    second = await store.record([note], scope=_SCOPE)
    assert store.preview(second[:12], ()).target == first
    assert note.read_bytes() == b"second"
    assert await store.head(scope=_SCOPE) == second
    _ = note.write_bytes(b"external")
    with pytest.raises(Unwilling):
        _ = store.preview(second, ())
    assert note.read_bytes() == b"external"


async def test_a_version_holds_what_the_call_left_behind(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_bytes(b"one\n")
    (root / "b.txt").write_bytes(b"two\n")
    store = _store(root)

    revision = await store.record([root / "a.txt", root / "b.txt"], says="write_file", scope=_SCOPE)

    assert revision, "a call that changed something is a version"
    assert await store.head(scope=_SCOPE) == revision, "and it is where the next one continues from"
    assert await store.changed(revision) == ("a.txt", "b.txt")
    assert await store.blob(revision, "a.txt") == b"one\n"


async def test_the_version_before_is_where_the_previous_bytes_are(tmp_path) -> None:
    """The whole reason a version is a patch on the one before it: nothing has to be kept by hand."""
    root = tmp_path / "ws"
    root.mkdir()
    leaf = root / "a.txt"
    leaf.write_bytes(b"one\n")
    store = _store(root)

    first = await store.record([leaf], says="write_file", scope=_SCOPE)
    leaf.write_bytes(b"two\n")
    second = await store.record([leaf], says="edit_replace", scope=_SCOPE)

    assert await store.parent(second) == first
    assert await store.blob(first, "a.txt") == b"one\n"
    assert await store.blob(second, "a.txt") == b"two\n"
    difference = await store.diff(first, second)
    assert "-one" in difference and "+two" in difference, "the difference is read out of the store"


async def test_a_removed_path_is_an_absence_and_not_a_missing_line(tmp_path) -> None:
    """A file nobody can read back is not the same as a file that was taken away, and a version says which."""
    root = tmp_path / "ws"
    root.mkdir()
    leaf = root / "gone.txt"
    leaf.write_bytes(b"here\n")
    store = _store(root)

    first = await store.record([leaf], says="write_file", scope=_SCOPE)
    leaf.unlink()
    second = await store.record([leaf], says="delete_path", scope=_SCOPE)

    assert second != first
    assert await store.blob(second, "gone.txt") is None, "the newer version does not hold it"
    assert await store.blob(first, "gone.txt") == b"here\n", "and the older one still does"
    assert await store.changed(second) == ("gone.txt",), "a removal is a change like any other"
    assert "-here" in await store.diff(first, second)


async def test_nothing_to_keep_writes_no_version(tmp_path) -> None:
    """A read is not a version: a store that grew a commit per call would be a log of nothing happening."""
    root = tmp_path / "ws"
    root.mkdir()
    store = _store(root)

    assert await store.record([], scope=_SCOPE) == ""
    assert await store.head(scope=_SCOPE) == ""
    assert not store.path.exists(), "and nothing is made until there is something to keep"


async def test_only_what_is_inside_the_tree_is_this_stores_to_keep(tmp_path) -> None:
    """The other side of ``Effects.changed``: a path outside the workspace is not a change to record."""
    root = tmp_path / "ws"
    root.mkdir()
    outside = tmp_path / "elsewhere.txt"
    outside.write_bytes(b"not ours\n")
    store = _store(root)

    assert await store.record([outside], says="skill_edit", scope=_SCOPE) == ""
    assert not store.path.exists()


async def test_a_version_never_writes_into_the_tree_it_is_about(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_bytes(b"one\n")
    store = _store(root)

    revision = await store.record([root / "a.txt"], says="write_file", scope=_SCOPE)

    assert revision
    assert sorted(item.name for item in root.iterdir()) == ["a.txt"], "the tree holds what it held"
    assert (store.path / "index").exists(), "the index is the store's own file"


async def test_the_branch_a_version_lands_on_is_the_one_this_build_names(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_bytes(b"one\n")
    store = _store(root)

    revision = await store.record([root / "a.txt"], says="write_file", scope=_SCOPE)

    assert BRANCH == "workspace"
    assert (store.path / "refs" / "heads" / BRANCH).read_text(encoding="utf-8").strip() == revision


async def test_a_version_patch_matches_its_tree_difference(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    store = _store(root)
    old, new = root / "first note", root / "second note"
    old.write_bytes(b"one\ntwo\n")
    binary = root / "data"
    binary.write_bytes(b"\x00binary")
    first = await store.record([old, binary], says="create", scope=_SCOPE)
    _ = old.rename(new)
    binary.unlink()
    second = await store.record([old, new, binary], says="move", scope=_SCOPE)
    third = await store.record([new], says="unchanged", scope=_SCOPE)
    assert await store.patch(first) == await store.diff("", first)
    assert await store.patch(second) == await store.diff(first, second)
    assert await store.patch(third) == ""


async def test_a_first_version_keeps_stale_index_entries_out(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    store = _store(root)
    stale, fresh = root / "stale", root / "fresh"
    stale.write_bytes(b"old")
    fresh.write_bytes(b"new")
    _ = await store.record([stale], says="prepare", scope=_SCOPE)
    # Recreate the state after writing the index and before publishing the first ref.
    (store.path / "refs" / "heads" / BRANCH).unlink()
    revision = await store.record([fresh], says="write_file", scope=_SCOPE)
    assert await store.blob(revision, "fresh") == b"new"
    assert await store.blob(revision, "stale") is None


async def test_a_first_sweep_reports_each_present_workspace_path_once(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    store = _store(root)
    a, b, outside = root / "a", root / "b", tmp_path / "outside"
    for path in (a, b, outside):
        path.write_bytes(b"same")
    paths = [b, outside, root / "gone", a, b]
    assert await store.head(scope=_SCOPE) == ""
    assert await store.differing("", paths, scope=_SCOPE) == (a, b)
    assert not store.path.exists()


async def test_a_sweep_finds_what_a_version_does_not_hold(tmp_path) -> None:
    """The one caller that cannot say what it changed: the tree is compared with the version in force."""
    root = tmp_path / "ws"
    root.mkdir()
    leaf = root / "a.txt"
    leaf.write_bytes(b"one\n")
    store = _store(root)

    first = await store.record([leaf], says="write_file", scope=_SCOPE)
    assert await store.differing(first, [leaf], scope=_SCOPE) == (), "an unchanged file is not a change"

    leaf.write_bytes(b"two\n")
    fresh = root / "b.txt"
    fresh.write_bytes(b"new\n")

    changed = await store.differing(first, [leaf, fresh], scope=_SCOPE)

    assert set(changed) == {leaf, fresh}, "one file written back to other bytes, and one that never existed"


async def test_a_sweep_finds_a_path_that_is_gone(tmp_path) -> None:
    """A version holds what a path was; a sweep has to notice that the path is not there any more."""
    root = tmp_path / "ws"
    root.mkdir()
    leaf = root / "a.txt"
    leaf.write_bytes(b"one\n")
    store = _store(root)

    first = await store.record([leaf], says="write_file", scope=_SCOPE)
    leaf.unlink()

    assert await store.differing(first, [], scope=_SCOPE) == (leaf,), (
        "a removal is a change even though nothing was walked"
    )


async def test_two_conversations_committing_at_once_are_still_one_line(tmp_path, monkeypatch) -> None:
    """The head, the private index and the branch are one tree's: a store takes one commit at a time.

    Both commits are made to reach the middle of a commit together — a barrier of two, with a short
    timeout that *is* the answer when the other one never arrives. Two roots landing on one branch is
    what that would do without the lock: one commit's ref update finds the branch already moved.
    """
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_bytes(b"a\n")
    (root / "b.txt").write_bytes(b"b\n")
    store = _store(root)

    together = threading.Barrier(2, timeout=0.05)
    wrote_tree = store._treed

    def meeting(parent: str, changed: list[Path]) -> str:
        with contextlib.suppress(threading.BrokenBarrierError):
            _ = together.wait()
        return wrote_tree(parent, changed)

    monkeypatch.setattr(store, "_treed", meeting)

    first, second = await asyncio.gather(
        store.record([root / "a.txt"], says="first", scope=_SCOPE),
        store.record([root / "b.txt"], says="second", scope=_SCOPE),
    )

    head = await store.head(scope=_SCOPE)
    behind = await store.parent(head)

    assert {head, behind} == {first, second}, "two versions, and the second continues from the first"
    assert await store.blob(head, "a.txt") == b"a\n"
    assert await store.blob(head, "b.txt") == b"b\n", "and the later one holds what the earlier one kept"


async def test_a_version_may_hold_files_that_exactly_reach_every_bound(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    limits = HistoryLimits(max_files=2, max_file_bytes=5, max_sweep_bytes=10)
    store = History(root, tmp_path / "history.git", limits=limits)
    a, b = root / "a", root / "b"
    a.write_bytes(b"12345")
    b.write_bytes(b"12345")
    budget = SweepBudget(limits)
    assert [p for p in (a, b) if budget.visit(p)] == [a, b], "a bound is a ceiling and not a limit before it"

    revision = await store.record([a, b], scope=_SCOPE)

    assert await store.changed(revision) == ("a", "b")


async def test_a_symbolic_link_is_judged_by_its_target_text_and_not_what_it_points_at(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "big").write_bytes(b"x" * 100)
    link = root / "link"
    link.symlink_to("big")
    broken = root / "broken"
    broken.symlink_to("missing")
    limits = HistoryLimits(max_file_bytes=7)
    store = History(root, tmp_path / "history.git", limits=limits)
    budget = SweepBudget(limits)

    assert budget.visit(link), "what git keeps of a link is the target's text, never the bytes behind it"
    assert budget.visit(broken)

    revision = await store.record([link, broken], scope=_SCOPE)

    assert await store.changed(revision) == ("broken", "link")


async def test_a_tracked_file_past_the_bound_stays_tracked_until_it_is_deleted(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    limits = HistoryLimits(max_file_bytes=3)
    store = History(root, tmp_path / "history.git", limits=limits)
    a = root / "a"
    a.write_bytes(b"one")
    first = await store.record([a], scope=_SCOPE)
    a.write_bytes(b"longer")
    budget = SweepBudget(limits)
    assert budget.visit(a) is False, "the sweep goes past it rather than recording it again"
    assert await store.differing(first, (), scope=_SCOPE) == (), "and the version it had stays where it was"

    a.unlink()
    gone = await store.differing(first, (), scope=_SCOPE)

    assert gone == (a,), "a deletion is still the sweep's to keep, whichever way the file was sized"
    second = await store.record(gone, scope=_SCOPE)
    assert await store.changed(second) == ("a",)
    assert await store.blob(second, "a") is None, "and the version without it holds no file there"


def test_a_path_gone_before_it_is_measured_is_not_charged(tmp_path) -> None:
    budget = SweepBudget(HistoryLimits(max_file_bytes=1, max_sweep_bytes=1))

    assert budget.visit(tmp_path / "gone"), "a path that disappeared is left for the version to report"
    assert budget.total == 0


async def test_one_oversized_path_leaves_the_whole_version_at_its_previous_head(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    store = History(root, tmp_path / "history.git", limits=HistoryLimits(max_file_bytes=3))
    a, b = root / "a", root / "b"
    a.write_bytes(b"one")
    before = await store.record([a], scope=_SCOPE)
    a.write_bytes(b"two")
    b.write_bytes(b"long")
    with pytest.raises(HistoryLimitError, match="max_file_bytes"):
        _ = await store.record([a, b], scope=_SCOPE)
    assert await store.head(scope=_SCOPE) == before
    assert await store.blob(before, "a") == b"one"


async def test_a_rollback_refuses_a_path_behind_a_link_that_leads_outside(tmp_path) -> None:
    root = tmp_path / "ws"
    nest = root / "d"
    nest.mkdir(parents=True)
    leaf = nest / "x.txt"
    leaf.write_bytes(b"one\n")
    store = _store(root)
    _ = await store.record([leaf], scope=_SCOPE)
    leaf.write_bytes(b"two\n")
    second = await store.record([leaf], scope=_SCOPE)

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.txt").write_bytes(b"two\n")
    leaf.unlink()
    nest.rmdir()
    nest.symlink_to(outside, target_is_directory=True)

    with pytest.raises(Unwilling) as raised:
        _ = await store.undo(version=second)
    assert raised.value.reason is Refusal.OUTSIDE
    assert (outside / "x.txt").read_text(encoding="utf-8") == "two\n", "nothing outside the tree was touched"


async def test_a_rollback_refuses_a_path_behind_a_dangling_link(tmp_path) -> None:
    root = tmp_path / "ws"
    nest = root / "d"
    nest.mkdir(parents=True)
    leaf = nest / "x.txt"
    leaf.write_bytes(b"one\n")
    store = _store(root)
    _ = await store.record([leaf], scope=_SCOPE)
    leaf.write_bytes(b"two\n")
    second = await store.record([leaf], scope=_SCOPE)

    leaf.unlink()
    nest.rmdir()
    nest.symlink_to(tmp_path / "missing", target_is_directory=True)

    with pytest.raises(Unwilling) as raised:
        _ = await store.undo(version=second)
    assert raised.value.reason is Refusal.OUTSIDE
    assert nest.is_symlink(), "the dangling link is still where it was"


async def test_a_file_turned_into_a_directory_is_put_back_as_a_file(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    leaf, child = root / "a", root / "a" / "b"
    leaf.write_bytes(b"file\n")
    store = _store(root)
    _ = await store.record([leaf], scope=_SCOPE)
    leaf.unlink()
    child.parent.mkdir()
    child.write_bytes(b"nested\n")
    second = await store.record([leaf, child], scope=_SCOPE)

    undone = await store.undo(version=second)

    assert set(undone.restored) == {"a", "a/b"}
    assert leaf.read_text(encoding="utf-8") == "file\n" and not leaf.is_dir()
    assert not child.exists()


async def test_a_directory_turned_into_a_file_is_put_back_as_a_directory(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    leaf, child = root / "a", root / "a" / "b"
    child.parent.mkdir()
    child.write_bytes(b"nested\n")
    store = _store(root)
    _ = await store.record([child], scope=_SCOPE)
    child.unlink()
    child.parent.rmdir()
    leaf.write_bytes(b"file\n")
    second = await store.record([leaf, child], scope=_SCOPE)

    _ = await store.undo(version=second)

    assert child.read_text(encoding="utf-8") == "nested\n"
    assert leaf.is_dir() and not leaf.is_file()


async def test_a_rollback_leaves_the_disk_alone_when_a_conflict_holds_an_unknown_file(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    leaf, child = root / "a", root / "a" / "b"
    leaf.write_bytes(b"file\n")
    store = _store(root)
    _ = await store.record([leaf], scope=_SCOPE)
    leaf.unlink()
    child.parent.mkdir()
    child.write_bytes(b"nested\n")
    second = await store.record([leaf, child], scope=_SCOPE)
    stray = child.parent / "extra"
    stray.write_bytes(b"mine\n")

    with pytest.raises(Unwilling) as raised:
        _ = await store.undo(version=second)
    assert raised.value.reason is Refusal.DISK_MOVED
    assert child.read_text(encoding="utf-8") == "nested\n", "the path the rollback named was not taken first"
    assert stray.read_text(encoding="utf-8") == "mine\n", "a file the version never held is not the rollback's"


@pytest.mark.skipif(sys.platform == "win32", reason="link targets of arbitrary bytes are a POSIX file system fact")
async def test_a_link_whose_target_is_not_utf8_is_recorded_and_restored(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    link = root / "link"
    target = b"caf\xe9"
    link.symlink_to(target)
    store = _store(root)
    _ = await store.record([link], scope=_SCOPE)
    link.unlink()
    link.symlink_to("other")
    second = await store.record([link], scope=_SCOPE)

    _ = await store.undo(version=second)

    assert os.fsencode(link.readlink()) == target


async def test_a_link_pointing_outside_is_kept_as_a_link_and_its_target_is_not_touched(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside\n")
    link = root / "link"
    link.symlink_to(outside)
    store = _store(root)
    _ = await store.record([link], scope=_SCOPE)
    link.unlink()
    link.symlink_to("elsewhere")
    second = await store.record([link], scope=_SCOPE)

    _ = await store.undo(version=second)

    assert link.is_symlink() and link.resolve() == outside.resolve()
    assert outside.read_text(encoding="utf-8") == "outside\n"


async def test_two_rollbacks_of_one_version_do_not_interleave(tmp_path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    leaf = root / "a.txt"
    leaf.write_bytes(b"one\n")
    store = _store(root)
    _ = await store.record([leaf], scope=_SCOPE)
    leaf.write_bytes(b"two\n")
    second = await store.record([leaf], scope=_SCOPE)

    results = await asyncio.gather(store.undo(version=second), store.undo(version=second), return_exceptions=True)

    won = [result for result in results if not isinstance(result, BaseException)]
    lost = [result for result in results if isinstance(result, BaseException)]
    assert len(won) == 1 and len(lost) == 1, "one rollback puts the bytes back, the next sees what it left"
    assert isinstance(lost[0], Unwilling) and lost[0].reason is Refusal.DISK_MOVED
    assert leaf.read_text(encoding="utf-8") == "one\n"
