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

Nothing here names a place inside a workspace: what a tree may hold is the workspace's own business, and
this module keeps to the directories this program owns.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

from platformdirs import user_config_path, user_data_path

if TYPE_CHECKING:
    from pathlib import Path

APP = "plyngent"
"""The name both directories are filed under, which is the name this program is installed as."""


def config() -> Path:
    """This program's configuration directory: ``$XDG_CONFIG_HOME/plyngent`` where the platform has one."""
    return user_config_path(APP)


def data() -> Path:
    """This program's data directory: where the journal, the marks and the versions are kept."""
    return user_data_path(APP)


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
