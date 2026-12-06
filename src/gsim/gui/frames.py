"""Compute the frames of a B_x sweep in parallel, with a shared cache.

Each frame is independent, so frames go to a pool of worker processes.
Processes rather than threads: most of a frame's time is matplotlib drawing
the PNG, which holds the GIL, so threads would take turns instead of
running together. The pool is created once and reused, since starting
workers (importing numpy, scipy and matplotlib) costs about as much as a
short sweep.

Nothing here imports Streamlit, so it can be tested on its own.
"""

import contextlib
import io
import os
import sys
import threading
import time
import types
from typing import Any
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

from gsim import runner
from gsim.config import Config, dumps, parse_config
from gsim.parallel import default_workers
from gsim.gui.model import Frame, calculate, frame_config, frame_fields, make_frame

# progress(done, total, text): text is a ready-made status line.
Progress = Callable[[int, int, str], None]


def calculate_job(toml: str, name: str) -> Any:
    """One frame's result, in a worker. Takes TOML so the job pickles cheaply."""
    with contextlib.redirect_stdout(io.StringIO()):  # silence progress bars
        return calculate(parse_config(toml), name)


def _warm_up() -> None:
    """Hold a worker briefly, so the pool starts the next one."""
    time.sleep(0.2)


class Workers:
    """
    A process pool that remembers whether it broke. A worker killed
    mid-job (e.g. out of memory) breaks the whole pool; the caller then
    finishes in this process and should replace the pool.
    """

    def __init__(self, workers: int | None = None):
        self.workers = workers or default_workers()
        self.pool = ProcessPoolExecutor(self.workers)
        self.broken = False
        self._start_all()

    def _start_all(self) -> None:
        """
        Start every worker now, while __main__ is a blank module.

        A new worker process imports the parent's __main__ before taking
        jobs. Under Streamlit, __main__ is the page script, so each worker
        would run the whole GUI page on startup. The pool starts workers
        only as jobs arrive, so this submits one short job per worker, each
        long enough that no worker is free to take the next, which makes
        the pool start them all. With every worker running the pool never
        starts another, so later jobs never import __main__. It also moves
        the cost of importing numpy and matplotlib off the first sweep.
        """
        main = sys.modules["__main__"]
        sys.modules["__main__"] = types.ModuleType("__main__")
        try:
            jobs = [self.pool.submit(_warm_up) for _ in range(self.workers)]
        finally:
            sys.modules["__main__"] = main
        for job in jobs:
            job.result()

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


class FrameCache:
    """
    Least-recently-used map from (single-field config, calculation) to its
    result. Thread-safe, so one instance can serve every browser
    session of the GUI.
    """

    def __init__(self, max_entries: int = 512):
        self.max_entries = max_entries
        self._items: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[str, str]) -> Any | None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
            return None

    def put(self, key: tuple[str, str], value: Any) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)


def frame_text(done: int, total: int, label: str) -> str:
    text = f"{done} of {total} frames"
    return text + (f", last $B_x$ = {label}" if done and label else "")


def compute_frames(
    cfg: Config,
    name: str,
    workers: Workers | None = None,
    cache: FrameCache | None = None,
    progress: Progress | None = None,
) -> list[Frame]:
    """
    Compute one calculation at every frame field of cfg.

    Args:
        workers: Pool to spread frames over. None, or a single frame left
            to do, runs in this process.
        cache: Frames already computed are taken from here and new ones
            stored. None for runs that must not be reused, e.g. random
            disorder without a fixed seed.
        progress: Called as progress(done, total, text) as work finishes,
            first with done=0. Counts frames, or for a single frame of a
            calculation made of columns (runner.PARALLEL), its columns.
    Returns:
        Frames in increasing B_x, whatever order they finished in.

    Calculations with their own B_x axis (runner.OWN_FIELD_AXIS) make one
    frame, whatever the sweep. A single frame of a calculation in
    runner.PARALLEL runs here with its columns spread over the workers.
    """
    if name in runner.OWN_FIELD_AXIS:
        cfg = frame_config(cfg, cfg.hamiltonian.mag[0])
    fields_ = frame_fields(cfg)
    tomls = [dumps(frame_config(cfg, bx)) for bx, _ in fields_]
    results: dict[int, Any] = {}
    for i, toml in enumerate(tomls):
        if cache is not None and (hit := cache.get((toml, name))) is not None:
            results[i] = hit

    total = len(fields_)
    todo = [i for i in range(total) if i not in results]

    def done(i: int, result_: Any) -> None:
        results[i] = result_
        if cache is not None:
            cache.put((tomls[i], name), result_)
        if progress is not None:
            progress(len(results), total, frame_text(len(results), total, fields_[i][1]))

    if progress is not None:
        progress(len(results), total, frame_text(len(results), total, ""))

    if name in runner.PARALLEL and len(todo) == 1:
        i = todo[0]

        def columns(done_: int, total_: int) -> None:
            if progress is not None:
                progress(done_, total_, f"{done_} of {total_} columns")

        pool = workers.pool if workers is not None and not workers.broken else None
        try:
            done(i, calculate(parse_config(tomls[i]), name, executor=pool, progress=columns))
        except BrokenProcessPool:
            workers.broken = True

    if workers is not None and not workers.broken and len(todo) > 1:
        try:
            futures = {workers.pool.submit(calculate_job, tomls[i], name): i for i in todo}
            for future in as_completed(futures):
                done(futures[future], future.result())
        except BrokenProcessPool:
            workers.broken = True
    for i in todo:  # anything left: no pool, one frame, or a broken pool
        if i not in results:
            done(i, calculate(parse_config(tomls[i]), name))

    return [
        make_frame(bx, label, results[i], tomls[i], name)
        for i, (bx, label) in enumerate(fields_)
    ]
