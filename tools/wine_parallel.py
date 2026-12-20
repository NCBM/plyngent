"""Run `pdm run wine-parallel setup` once, then `pdm run wine-parallel`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic, sleep

import pytest

from tools.test_parallel import Shard, finish, timings
from tools.wine_env import wine_base


def worker(number: int) -> int:
    view = Path.cwd()
    shard = Shard(number, timings(view / "weights.tsv"))
    status = pytest.main(["-v", "-p", "no:cacheprovider", "-o", "faulthandler_timeout=90"], plugins=[shard])
    if not status:
        _ = (view / "report.json").write_text(
            json.dumps([shard.nodes, shard.selected, shard.elapsed, shard.skipped_modules, shard.outcomes]),
            encoding="utf-8",
        )
    return int(status)


def monitor(jobs: list[subprocess.Popen[bytes]], start: float) -> int:
    pending = dict(enumerate(jobs))
    while pending:
        for number, job in list(pending.items()):
            status = job.poll()
            if status is None:
                continue
            if status:
                _ = sys.stderr.write(f"Wine worker {number} exited with status {status}.\n")
                return status
            del pending[number]
        if pending:
            if monotonic() >= start + 1800:
                _ = sys.stderr.write(f"Wine workers still running: {list(pending)}\n")
                return 124
            sleep(0.2)
    return 0


def launch(root: Path, *, setup: bool) -> int:
    start = monotonic()
    cache = root / "timings.tsv"
    previous = timings(cache)
    command = [sys.executable, str(Path(__file__).with_name("wine_pdm.py"))]
    logs = Path(mkdtemp(prefix="run-", dir=root)) if not setup else None
    jobs: list[subprocess.Popen[bytes]] = []
    results: list[tuple[int, Shard]] = []
    try:
        for i in range(2):
            base = root / str(i)
            env = dict(os.environ, PLYNGENT_WINE_BASE=str(base), PLYNGENT_WINEPREFIX=str(base / "wineprefix"))
            if setup:
                code = subprocess.call([*command, "setup"], env=env)
                if code:
                    return code
                continue
            view = base / "project-view"
            (view / "report.json").unlink(missing_ok=True)
            _ = (view / "weights.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in previous.items()), encoding="utf-8")
            assert logs is not None
            path = logs / f"worker-{i}.log"
            _ = sys.stderr.write(f"Wine worker {i}: {path}\n")
            with path.open("wb") as log:
                jobs.append(
                    subprocess.Popen(
                        [*command, "python", "-m", "tools.wine_parallel", str(i)],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        if setup:
            return 0
        status = monitor(jobs, start)
        if status:
            return status
        for i in range(len(jobs)):
            report = root / str(i) / "project-view" / "report.json"
            shard = Shard(i, previous)
            shard.nodes, shard.selected, shard.elapsed, shard.skipped_modules, shard.outcomes = json.loads(
                report.read_text(encoding="utf-8")
            )
            results.append((status, shard))
        return finish(results, cache, start)
    finally:
        for i, job in enumerate(jobs):
            if job.poll() == 0:
                continue
            # Windows children can outlive the host launcher that started them.
            job.kill()
            _ = job.wait()
            env = dict(os.environ, WINEPREFIX=str(root / str(i) / "wineprefix"))
            try:
                _ = subprocess.call(["wineserver", "-k"], env=env, timeout=10)
                _ = subprocess.run(["wineserver", "-w"], env=env, timeout=10, check=True)
            except (OSError, subprocess.SubprocessError) as exc:
                _ = sys.stderr.write(f"Wine worker {i} cleanup: {exc}\n")


def main() -> int:
    if sys.platform == "win32":
        return worker(int(sys.argv[1]))
    import fcntl

    if sys.argv[1:] not in ([], ["setup"]):
        _ = sys.stderr.write("Usage: pdm run wine-parallel [setup]\n")
        return 2
    root = wine_base() / "parallel"
    root.mkdir(parents=True, exist_ok=True)
    try:
        with (root / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return launch(root, setup=bool(sys.argv[1:]))
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        _ = sys.stderr.write(f"Wine parallel run: {exc}. Prepare both views with pdm run wine-parallel setup.\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
