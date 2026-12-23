"""Where this program keeps its own files: the two directories, and the rule that moves a file between them.

**Two directories, two kinds of file.** What the program *is* — the configuration a person edits by hand, and
the two tables this client answers for its own screen — lives in the platform's configuration directory:
that is the one a backup of somebody's home keeps, and the one they open to change how a program behaves.
What the program *made* — the journal, the versions, the documents, the marks, the line history, the space
pointers, the plugin sources — lives in the platform's data directory, which is expected to grow and to be
deleted whole.

**A configuration this program wrote in the data directory is moved once.** Both files were data-directory
files up to the version that introduced this module, and a person who upgrades keeps what they wrote: the
file is moved into the configuration directory the first time a run finds it absent there, and that run
says where it went, because a file that quietly changes where it lives is a file somebody goes looking for.

**One directory per tree, inside the data directory.** A conversation is kept per workspace, so everything
about one tree is filed under it (:func:`workspace`): its journal, its history, its label, and the reading
marks this client keeps. The name is a slug of the tree's own directory and a digest of its resolved path
(:func:`named`), which is also the name a space pointer carries — one spelling for "which tree is this".

Nothing here names a place inside a workspace: what a tree may hold is the workspace's own business, and
this module keeps to the directories this program owns.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path

from platformdirs import user_cache_path, user_config_path, user_data_path

APP = "plyngent"
"""The name both directories are filed under, which is the name this program is installed as."""

WORKSPACES = "workspaces"
"""Where one tree's own directory is kept, under the data directory: a directory of its own per tree."""

_NOT_A_SLUG = re.compile(r"[^a-z0-9]+")
"""What a directory name may keep of a tree's own: lowercase words, one dash between them."""


def config() -> Path:
    """This program's configuration directory: ``$XDG_CONFIG_HOME/plyngent`` where the platform has one."""
    return user_config_path(APP)


def cache() -> Path:
    return user_cache_path(APP)


def data() -> Path:
    """This program's data directory: where the journal, the marks and the versions are kept."""
    return user_data_path(APP)


def workspace(root: Path | str, *, data: Path | str | None = None) -> Path:
    """The directory one tree's stores live in, and the one rule that names it.

    One rule: a journal is derived from it, the offline program moves a whole ledger by it, and the client
    keeps its reading marks inside it — a second spelling of "which directory is this tree's" would let the
    two disagree about what a move did. ``data`` is the directory to look in, and ``None`` is this
    person's own. Pure: it answers a path and creates nothing, which is why ``--help`` leaves the file
    system exactly as it found it.
    """
    inside = user_data_path(APP) if data is None else Path(data)
    return Path(inside) / WORKSPACES / named(root)


def named(root: Path | str) -> str:
    """The name one tree is filed under: a slug of its directory's name and a digest of its resolved path.

    Named twice over for two readers: the slug so a person looking at the directory can tell which tree is
    which, the digest so two trees that share a name do not share their history. The digest is of the
    *resolved* path, which is what makes one tree one name however the run spelled it.

    Two directories are named by it — a ledger's and a space pointer's — so the rule has to be one: a
    person reads the two the same way, and a second rule could disagree about which name a tree has.
    """
    resolved = Path(root).expanduser().resolve()
    digest = hashlib.sha256(os.fsencode(resolved)).hexdigest()[:12]
    slug = _NOT_A_SLUG.sub("-", resolved.name.lower()).strip("-")[:40].rstrip("-")
    return f"{slug or 'workspace'}-{digest}"


def adopted(name: str) -> Path | None:
    """Move *name* from the data directory into the configuration one, and answer where it came from.

    ``None`` is nothing to do: the file is already where it belongs, or it was never written. An ``OSError``
    travels out, because a configuration left behind is one this run would then read nothing of, with the
    defaults quietly answering in its place.
    """
    now = config() / name
    then = data() / name
    if now.exists() or not then.exists():
        return None
    now.parent.mkdir(parents=True, exist_ok=True)
    _ = shutil.move(then, now)
    return then
