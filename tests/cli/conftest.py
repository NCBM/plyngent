"""What every test of this package is given back: the screens it put up.

A console draws until it is told to stop, and prompt_toolkit has one current application at a time — so a
test that leaves a screen drawing is a second application on the next test's terminal. What is given back
here is what a test asked for through :func:`tests.cli.console.console`.
"""

from __future__ import annotations

import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.cli.console import close_consoles

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@pytest.fixture(autouse=True)
async def _screens_given_back() -> AsyncIterator[None]:
    yield
    await close_consoles()


@pytest.fixture(autouse=True)
def _a_pager_the_test_drives(monkeypatch: pytest.MonkeyPatch) -> None:
    """Aim ``$PAGER`` at this repository's own pager-for-tests, whichever machine runs the suite.

    A reading is a program holding the screen, and a test has to say when it starts and when it is over — so
    the program is one this repository keeps (:mod:`tests.cli.pager_child`) and not whatever pager the machine
    happens to have, nor the ``less`` a machine without ``$PAGER`` falls back to.
    """
    child = Path(__file__).with_name("pager_child.py")
    monkeypatch.setenv("PAGER", f"{shlex.quote(sys.executable)} {shlex.quote(str(child))}")
