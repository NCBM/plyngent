"""Run the host suite with two workers: pdm run test-parallel.

Each worker collects the suite so pytest owns discovery. File groups preserve module fixtures.
The first run balances item counts; subsequent runs use the last successful timings.
"""

from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pytest


class Shard:
    def __init__(self, worker: int, previous: dict[str, float]) -> None:
        self.worker: int = worker
        self.previous: dict[str, float] = previous
        self.elapsed: defaultdict[str, float] = defaultdict(float)
        self.nodes: list[str] = []
        self.selected: list[str] = []

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]) -> None:
        self.nodes = [item.nodeid for item in items]
        counts = Counter(node.partition("::")[0] for node in self.nodes)
        weights = {name: self.previous.get(name, count * 0.1) for name, count in counts.items()}
        loads = [0.0, 0.0]
        owners: dict[str, int] = {}
        for name in sorted(weights, key=lambda key: (-weights[key], key)):
            owner = 0 if loads[0] <= loads[1] else 1
            owners[name] = owner
            loads[owner] += weights[name]
        groups: list[list[pytest.Item]] = [[], []]
        for item in items:
            groups[owners[item.nodeid.partition("::")[0]]].append(item)
        config.hook.pytest_deselected(items=groups[1 - self.worker])
        items[:] = groups[self.worker]
        self.selected = [item.nodeid for item in items]

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        self.elapsed[report.nodeid.partition("::")[0]] += report.duration


def run(worker: int, previous: dict[str, float]) -> tuple[int, Shard]:
    shard = Shard(worker, previous)
    status = pytest.main(["-q", "-p", "no:cacheprovider"], plugins=[shard])
    return int(status), shard


def timings(path: Path) -> dict[str, float]:
    previous: dict[str, float] = {}
    try:
        for row in path.read_text(encoding="utf-8").splitlines():
            name, _, seconds = row.partition("\t")
            value = float(seconds)
            if name and math.isfinite(value) and value > 0:
                previous[name] = value
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        previous.clear()
        _ = sys.stderr.write(f"Ignoring timing cache: {exc}\n")
    return previous


def main() -> int:
    start = monotonic()
    path = Path(".pytest_cache/parallel-times.tsv")
    previous = timings(path)
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        try:
            results = list(pool.map(run, (0, 1), (previous, previous)))
        except KeyboardInterrupt:
            pool.kill_workers()
            _ = sys.stderr.write("Parallel test run interrupted.\n")
            return 130
        except BrokenProcessPool as exc:
            _ = sys.stderr.write(f"Test worker exited unexpectedly: {exc}\n")
            return int(pytest.ExitCode.INTERNAL_ERROR)
    for status, _ in results:
        if status:
            return status
    (_, left), (_, right) = results
    if Counter(left.nodes) != Counter(right.nodes) or Counter(left.selected + right.selected) != Counter(left.nodes):
        _ = sys.stderr.write("Worker selections must cover the collected suite exactly once\n")
        return 1
    try:
        path.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            staged = Path(directory) / path.name
            _ = staged.write_text(
                "".join(f"{key}\t{value}\n" for shard in (left, right) for key, value in shard.elapsed.items()),
                encoding="utf-8",
            )
            _ = staged.replace(path)
    except OSError as exc:
        _ = sys.stderr.write(f"Could not save timings: {exc}\n")
    _ = sys.stdout.write(f"{len(left.nodes)} items across two workers in {monotonic() - start:.2f}s\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
