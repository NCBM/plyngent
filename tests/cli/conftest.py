"""What every test of this package is given back: the screens it put up.

A console draws until it is told to stop, and prompt_toolkit has one current application at a time — so a
test that leaves a screen drawing is a second application on the next test's terminal. What is given back
here is what a test asked for through :func:`tests.cli.console.console`.
"""

from __future__ import annotations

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
def _no_configured_pager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leave ``$PAGER`` out of it: a block is read in the region unless a test asks for a program.

    What a test asserts is the rows this client draws and the keys this client reads, and a pager somebody
    else configured draws its own — so the machine's answer is dropped, and the one test that is about a
    configured pager sets its own.
    """
    monkeypatch.delenv("PAGER", raising=False)
