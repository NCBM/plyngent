"""The public model directory. A refresh is the only operation that goes online."""

from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from tempfile import NamedTemporaryFile

import msgspec
import niquests

URL = "https://models.dev/api.json"
MAX_BYTES = 32 << 20


class Lookup(msgspec.Struct, frozen=True, kw_only=True):
    provider: str = ""
    model: str = ""
    enabled: bool | None = None

    def overlay(self, other: Lookup) -> Lookup:
        return Lookup(
            provider=other.provider or self.provider,
            model=other.model or self.model,
            enabled=self.enabled if other.enabled is None else other.enabled,
        )


class Limits(msgspec.Struct, frozen=True):
    context: int = 0
    input: int = 0
    output: int = 0


class Model(msgspec.Struct, frozen=True):
    id: str
    limit: Limits = Limits()


class Provider(msgspec.Struct, frozen=True):
    id: str
    models: dict[str, Model]
    npm: str = ""
    api: str = ""

    @property
    def dialect(self) -> str:
        return {
            "@ai-sdk/openai-compatible": "chat-completions",
            "@ai-sdk/anthropic": "messages",
            "@ai-sdk/openai": "responses",
            "@openrouter/ai-sdk-provider": "chat-completions",
        }.get(self.npm, "")


type Directory = dict[str, Provider]


def decode(data: bytes) -> Directory:
    if len(data) > MAX_BYTES:
        msg = "Model directory exceeds the download limit"
        raise ValueError(msg)
    providers = msgspec.json.decode(data, type=Directory)
    if not any(p.models for p in providers.values()):
        msg = "The directory contains no models"
        raise ValueError(msg)
    for key, provider in providers.items():
        if not key or key != provider.id or any(k != m.id for k, m in provider.models.items()):
            msg = f"Inconsistent model directory identifiers under {key!r}"
            raise ValueError(msg)
    return providers


def load(root: Path) -> Directory:
    try:
        with (root / "api.json").open("rb") as source:
            return decode(source.read(MAX_BYTES + 1))
    except OSError, ValueError:
        return {}


def _publish(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
        _ = stream.write(data)
        stream.close()
        _ = Path(stream.name).replace(path)


def refresh(root: Path) -> None:
    with (
        niquests.Session() as session,
        session.get(URL, stream=True, timeout=30, allow_redirects=False) as response,
    ):
        if response.status_code != HTTPStatus.OK:
            msg = f"Model directory returned HTTP {response.status_code}"
            raise ValueError(msg)
        data = bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                msg = "Model directory exceeds the download limit"
                raise ValueError(msg)
        raw = bytes(data)
        _ = decode(raw)
        _publish(root / "api.json", raw)


def report(root: Path, *, update: bool) -> str:
    path = root / "api.json"
    try:
        if update:
            refresh(root)
        directory = load(root)
        if not directory:
            return f"No usable model directory at {path}. Run /catalog update"
        stamp = datetime.fromtimestamp(path.stat().st_mtime, UTC)
        count = sum(len(p.models) for p in directory.values())
        suffix = ". Restart the kernel to use this snapshot" if update else ""
        return f"{path} ({stamp:%Y-%m-%d %H:%M UTC}): {len(directory)} providers, {count} models{suffix}"
    except (OSError, ValueError, niquests.RequestException) as exc:
        return f"Model directory unavailable: {exc}"
