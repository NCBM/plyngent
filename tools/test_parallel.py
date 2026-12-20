"""Run the host suite with two workers: pdm run test-parallel.

Each worker collects the suite so pytest owns discovery. File groups preserve module fixtures.
The first run balances item counts; subsequent runs use the last successful timings.
"""

from __future__ import annotations

import ctypes
import math
import os
import signal
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import pytest


class Shard:
    def __init__(self, worker: int, previous: dict[str, float]) -> None:
        self.worker: int = worker
        self.previous: dict[str, float] = previous
        self.elapsed: defaultdict[str, float] = defaultdict(float)
        self.nodes: list[str] = []
        self.selected: list[str] = []
        self.skipped_modules: list[str] = []
        self.outcomes: dict[str, str] = {}

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            self.skipped_modules.append(report.nodeid)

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
        if report.when == "call" or report.skipped:
            self.outcomes[report.nodeid] = report.outcome
        self.elapsed[report.nodeid.partition("::")[0]] += report.duration


def run(worker: int, previous: dict[str, float]) -> tuple[int, Shard]:
    shard = Shard(worker, previous)
    status = pytest.main(["-q", "-p", "no:cacheprovider"], plugins=[shard])
    # The parent can kill the pool as soon as it receives a failing status.
    _ = sys.stdout.flush()
    _ = sys.stderr.flush()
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
            jobs = [pool.submit(run, i, previous) for i in range(2)]
            results: list[tuple[int, Shard]] = []
            for job in as_completed(jobs, timeout=900):
                status, shard = job.result()
                if status:
                    pool.kill_workers()
                    return status
                results.append((status, shard))
        except TimeoutError:
            pool.kill_workers()
            _ = sys.stderr.write("Parallel test run exceeded fifteen minutes.\n")
            return 124
        except KeyboardInterrupt:
            pool.kill_workers()
            _ = sys.stderr.write("Parallel test run interrupted.\n")
            return 130
        except BrokenProcessPool as exc:
            _ = sys.stderr.write(f"Test worker exited unexpectedly: {exc}\n")
            return int(pytest.ExitCode.INTERNAL_ERROR)
    return finish(results, path, start)


def finish(results: list[tuple[int, Shard]], path: Path, start: float) -> int:
    for status, _ in results:
        if status:
            return status
    (_, left), (_, right) = results
    if Counter(left.nodes) != Counter(right.nodes) or Counter(left.selected + right.selected) != Counter(left.nodes):
        _ = sys.stderr.write("Worker selections must cover the collected suite exactly once\n")
        return 1
    if len(set(left.nodes)) != len(left.nodes):
        _ = sys.stderr.write("Parallel test reports require unique node IDs.\n")
        return 1
    if Counter(left.skipped_modules) != Counter(right.skipped_modules):
        _ = sys.stderr.write("Workers disagree on collection skips.\n")
        return 1
    if any(set(shard.outcomes) != set(shard.selected) for shard in (left, right)):
        _ = sys.stderr.write("Missing outcomes for selected tests.\n")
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
    counts = Counter(left.outcomes.values()) + Counter(right.outcomes.values())
    modules = len(left.skipped_modules)
    _ = sys.stdout.write(
        f"{counts['passed']} passed, {counts['skipped'] + modules} skipped ({modules} at collection) "
        f"across two workers in {monotonic() - start:.2f}s\n"
    )
    return 0


def supervised() -> int:
    # Linux reparents even detached test processes to the nearest subreaper.
    if sys.platform != "linux" or not Path("/proc/thread-self/children").exists():
        return main()
    set_child_subreaper = 36
    if ctypes.CDLL(None).prctl(set_child_subreaper, 1, 0, 0, 0) != 0:
        return main()
    with subprocess.Popen([sys.executable, __file__, "--worker-pool"], start_new_session=True) as pool:
        try:
            while pool.poll() is None:
                for child in Path("/proc/thread-self/children").read_text().split():
                    if int(child) != pool.pid:
                        _ = os.waitpid(int(child), os.WNOHANG)
                sleep(0.05)
            return pool.wait()
        except KeyboardInterrupt:
            pool.send_signal(signal.SIGINT)
            try:
                _ = pool.wait(timeout=2)
            except subprocess.TimeoutExpired, KeyboardInterrupt:
                pool.kill()
                _ = pool.wait()
            return 130
        finally:
            reap()


def reap() -> None:
    # The supervisor has no other children. Each exit can expose another generation.
    start = monotonic()
    deadline = start + 3
    while monotonic() < deadline:
        children = Path("/proc/thread-self/children").read_text().split()
        if not children:
            return
        for child in children:
            pid = int(child)
            try:
                if os.waitpid(pid, os.WNOHANG)[0] == 0:
                    os.kill(pid, signal.SIGTERM if monotonic() - start < 1 else signal.SIGKILL)
            except ChildProcessError, ProcessLookupError:
                continue
        sleep(0.05)
    _ = sys.stderr.write("Timed out reaping test descendants.\n")


if __name__ == "__main__":
    sys.exit(main() if sys.argv[1:] == ["--worker-pool"] else supervised())
