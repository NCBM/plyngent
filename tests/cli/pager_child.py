"""A pager for the tests: shows what it is given, then stops.

The program ``less`` belongs to the machine a test runs on; this one belongs to the tests. It is one of the
two things a reading can be — a program that holds the screen and shows the block — with nothing to depend
on: no terminfo database, no version, no configuration, and no key to wait for.

The block arrives on stdin, because that is how a pager is given one.
"""

from __future__ import annotations

import os


def main() -> int:
    chunks: list[bytes] = []
    while chunk := os.read(0, 1 << 16):
        chunks.append(chunk)
    _ = os.write(1, b"".join(chunks))
    return 0


raise SystemExit(main())
