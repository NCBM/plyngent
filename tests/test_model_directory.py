"""A catalog check across the same HTTP boundary as a download."""

from collections.abc import Callable
from pathlib import Path

import pytest

from plyngent import config, places
from plyngent.kernel.lm import directory
from tests.loopback import Answer, Site


def test_startup_revalidates_the_last_good_directory(
    tmp_path: Path, serve: Callable[[], Site], monkeypatch: pytest.MonkeyPatch
) -> None:
    site = serve()
    snapshot = b'{"p":{"id":"p","models":{"m":{"id":"m"}}}}'
    modified = "Wed, 21 Oct 2015 07:28:00 GMT"
    url = site.says(
        Answer(body=snapshot, headers={"ETag": '"first"', "Last-Modified": modified}),
        Answer(status=304),
        Answer(body=b"{}"),
        Answer(body=snapshot),
    )
    monkeypatch.setattr(directory, "URL", url)
    monkeypatch.setattr(places, "cache", lambda: tmp_path)
    now = 1000
    monkeypatch.setattr(directory, "time", lambda: now)
    path = tmp_path / "config.toml"
    _ = path.write_text("[catalog]\nauto_update = true\nupdate_interval = 60\n", encoding="utf-8")
    _ = config.load(path)
    assert not site.asked
    _ = config.load(path, startup=True)
    cached = tmp_path / "models.dev" / "api.json"
    stamp = cached.stat().st_mtime_ns
    now += 60
    _ = config.load(path, startup=True)
    assert site.headers[-1]["if-none-match"] == '"first"'
    assert site.headers[-1]["if-modified-since"] == modified
    assert cached.stat().st_mtime_ns == stamp
    _ = config.load(path, startup=True)
    assert len(site.asked) == 2
    now += 60
    _ = config.load(path, startup=True)
    assert cached.read_bytes() == snapshot
    _ = cached.write_bytes(b"broken")
    _ = config.load(path, startup=True)
    assert "if-none-match" not in site.headers[-1]
    assert cached.read_bytes() == snapshot
