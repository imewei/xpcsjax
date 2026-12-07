"""A timed-out multistart worker is killed before the sequential fallback reruns it."""

from __future__ import annotations

import functools
import multiprocessing
import os
import signal
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

from xpcsjax.optimization.nlsq import multistart
from xpcsjax.optimization.nlsq.progress import MultiStartProgressTracker


def _stall_in_worker(pid_dir: str, idx: int, start: np.ndarray) -> multistart.SingleStartResult:
    """Hang inside a pool worker; return at once in the parent's sequential fallback."""
    if multiprocessing.parent_process() is not None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # only a hard kill may count
        Path(pid_dir, str(os.getpid())).touch()
        time.sleep(600)
    return multistart.SingleStartResult(
        start_idx=idx,
        initial_params=start,
        final_params=start,
        chi_squared=1.0,
        success=True,
        message="sequential",
    )


def _alive(pid: int) -> bool:
    # psutil, not os.kill(pid, 0): on Windows that call terminates the process.
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


_HAS_KILL_API = hasattr(multistart.ProcessPoolExecutor, "kill_workers")


@pytest.mark.parametrize(
    "public_kill_api",
    [
        pytest.param(
            True,
            id="py314",
            # without the API this case would only repeat the pre314 one
            marks=pytest.mark.skipif(not _HAS_KILL_API, reason="needs Python 3.14"),
        ),
        pytest.param(False, id="pre314"),
    ],
)
def test_stalled_workers_are_terminated_on_timeout(tmp_path, monkeypatch, public_kill_api):
    monkeypatch.setattr(multistart, "_WORKER_TIMEOUT", 30)
    if not public_kill_api:  # Python 3.12/3.13 have no kill_workers()
        monkeypatch.delattr(multistart.ProcessPoolExecutor, "kill_workers", raising=False)
    starts = np.ones((2, 3))

    with MultiStartProgressTracker(n_starts=2) as progress:
        results = multistart._run_parallel_with_progress(
            functools.partial(_stall_in_worker, str(tmp_path)), starts, 2, progress
        )

    assert [r.message for r in results] == ["sequential", "sequential"]
    pids = [int(p.name) for p in tmp_path.iterdir()]
    assert pids, "no worker started within the deadline"
    deadline = time.monotonic() + 15
    while any(_alive(p) for p in pids) and time.monotonic() < deadline:
        time.sleep(0.2)
    survivors = [p for p in pids if _alive(p)]
    for pid in survivors:  # never leave a 10-minute sleeper behind a failed run
        psutil.Process(pid).kill()
    assert not survivors
