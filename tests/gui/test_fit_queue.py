"""pytest-qt tests for the bounded-concurrency fit queue (fake handles)."""

import pytest

pytest.importorskip("PySide6")

from xpcsjax.service.events import (
    Banner,
    BannerKind,
    Iteration,
    LayerStatus,
    LogLine,
    Started,
)


def _queue(max_concurrent=1):
    from tests.gui.ipc_fakes import FakeHandle
    from xpcsjax.gui.controllers.fit_queue import FitQueueController

    return FitQueueController(max_concurrent=max_concurrent, handle_factory=FakeHandle)


def test_bounded_concurrency_runs_one_at_a_time(qtbot, tmp_path):
    q = _queue(max_concurrent=1)
    q.enqueue("r1", "a.yaml", str(tmp_path))
    q.enqueue("r2", "b.yaml", str(tmp_path))
    assert q.active_count() == 1 and q.pending_count() == 1
    # finish r1 -> r2 starts
    q._handles["r1"].finish(str(tmp_path))
    assert q.active_count() == 1 and q.pending_count() == 0


def test_status_and_finished_signals(qtbot, tmp_path):
    q = _queue(max_concurrent=2)
    statuses, finished = [], []
    q.run_status_changed.connect(lambda rid, st: statuses.append((rid, st)))
    q.run_finished.connect(lambda rid, path, summ: finished.append((rid, path)))
    q.enqueue("r1", "a.yaml", str(tmp_path))
    # Cold-spawn UX (spec §4 F10): "starting" precedes "running" (running arrives on Started).
    assert ("r1", "starting") in statuses
    assert ("r1", "running") not in statuses  # not yet — no Started seen
    q._handles["r1"].event.emit(Started(run_id="r1", seq=1, mode="m", settings_summary="s"))
    q._handles["r1"].finish(str(tmp_path))
    assert ("r1", "running") in statuses and ("r1", "done") in statuses
    assert finished == [("r1", str(tmp_path))]  # result_path is carried through
    assert statuses.index(("r1", "starting")) < statuses.index(("r1", "running"))


def test_cancel_active_removes_partial_output_dir(qtbot, tmp_path):
    # Spec §4 cancellation: a cancelled run's partial per-run output dir
    # (``<base>/runs/<run_id>``) is removed so half-written artifacts don't linger.
    run_dir = tmp_path / "runs" / "r1"  # final component == run_id (per-run contract)
    run_dir.mkdir(parents=True)
    (run_dir / "nlsq_result.partial").write_text("half-written")
    q = _queue(max_concurrent=1)
    q.enqueue("r1", "a.yaml", str(run_dir))
    q.cancel("r1")
    assert not run_dir.exists()  # partial output swept on cancel


def test_cancel_pending_removes_partial_output_dir(qtbot, tmp_path):
    # Same cleanup contract for a queued-but-not-started run.
    active_dir = tmp_path / "runs" / "r1"
    active_dir.mkdir(parents=True)
    pending_dir = tmp_path / "runs" / "r2"
    pending_dir.mkdir(parents=True)
    (pending_dir / "x").write_text("y")
    q = _queue(max_concurrent=1)
    q.enqueue("r1", "a.yaml", str(active_dir))  # active
    q.enqueue("r2", "b.yaml", str(pending_dir))  # pending
    q.cancel("r2")
    assert not pending_dir.exists()


def test_cancel_does_not_delete_non_per_run_dir(qtbot, tmp_path):
    # Safety: if the output dir is NOT named after the run (a misconfigured shared
    # dir), cancel must never delete it.
    shared = tmp_path / "shared_out"  # final component != run_id
    shared.mkdir()
    (shared / "keepme").write_text("important")
    q = _queue(max_concurrent=1)
    q.enqueue("r1", "a.yaml", str(shared))
    q.cancel("r1")
    assert shared.exists() and (shared / "keepme").exists()


def test_queue_forwards_per_run_diagnostics(qtbot, tmp_path):
    q = _queue(max_concurrent=1)
    iters, layers, banners, logs = [], [], [], []
    q.iteration_received.connect(lambda rid, n, ssr: iters.append((rid, n, ssr)))
    q.layer_status_received.connect(lambda rid, lyr: layers.append((rid, lyr)))
    q.banner_received.connect(lambda rid, txt, kind: banners.append((rid, kind)))
    q.log_received.connect(lambda rid, lvl, msg: logs.append((rid, lvl, msg)))
    q.enqueue("r1", "a.yaml", str(tmp_path))
    h = q._handles["r1"]
    h.event.emit(Iteration(run_id="r1", seq=1, n=2, ssr=9.0, chi2=9.0))
    h.event.emit(LayerStatus(run_id="r1", seq=2, layers={"L1": True}, mode="laminar_flow"))
    h.event.emit(Banner(run_id="r1", seq=3, text="ANTI-DEGENERACY: Layer 2", kind=BannerKind.INFO))
    h.event.emit(LogLine(run_id="r1", seq=4, level="INFO", msg="hello"))
    assert iters == [("r1", 2, 9.0)]
    assert layers == [("r1", {"L1": True})]
    assert banners == [("r1", "info")]
    assert logs == [("r1", "INFO", "hello")]


def test_cancel_active_frees_slot_and_starts_next(qtbot, tmp_path):
    # Cancelling an active run frees its slot SYNCHRONOUSLY (Plan C suppresses the
    # synthetic Died on interruption, so no terminal event arrives) and promotes the
    # next queued job — without ever reporting the cancel as a "killed"/OOM failure.
    #
    # A10: handle.cancel() itself is now non-blocking (terminate/join/kill runs
    # off a QTimer, signalled via `reaped`) — the queue no longer calls
    # handle.shutdown() synchronously from cancel(), so `h1.joined` stays False
    # here; only `h1.cancel_calls` (the signal was sent) is a synchronous fact.
    q = _queue(max_concurrent=1)
    statuses, failures = [], []
    q.run_status_changed.connect(lambda rid, st: statuses.append((rid, st)))
    q.run_failed.connect(lambda rid, txt: failures.append((rid, txt)))
    q.enqueue("r1", "a.yaml", str(tmp_path))
    q.enqueue("r2", "b.yaml", str(tmp_path))  # queued behind r1
    h1 = q._handles["r1"]
    q.cancel("r1")  # frees the slot synchronously (no Died arrives to do it)
    assert h1.cancel_calls >= 1
    assert ("r1", "cancelled") in statuses
    assert ("r1", "killed") not in statuses
    assert failures == []  # cancellation is not an error -> no OOM dialog
    assert "r2" in q._handles  # the freed slot promoted the queued job
    assert q.active_count() == 1 and q.pending_count() == 0


def test_cancel_and_shutdown(qtbot, tmp_path):
    q = _queue(max_concurrent=1)
    q.enqueue("r1", "a.yaml", str(tmp_path))
    q.enqueue("r2", "b.yaml", str(tmp_path))
    h1 = q._handles["r1"]
    q.shutdown()
    # shutdown() is the atexit/closeEvent path -- it uses the fully-blocking
    # _cancel_blocking(), not the non-blocking cancel() (A10).
    assert h1.cancel_blocking_calls >= 1
    assert h1.joined is True  # reader QThread joined on shutdown (app close / atexit)
    assert q.pending_count() == 0  # queue cleared on shutdown
    assert q._handles == {}  # dead handles dropped (no stale references after shutdown)


def test_cancel_pending_removes_before_start(qtbot, tmp_path):
    q = _queue(max_concurrent=1)
    q.enqueue("r1", "a.yaml", str(tmp_path))  # active
    q.enqueue("r2", "b.yaml", str(tmp_path))  # pending
    q.cancel("r2")
    assert q.pending_count() == 0
    # finishing r1 must NOT start the cancelled r2
    q._handles["r1"].finish(str(tmp_path))
    assert q.active_count() == 0


def test_duplicate_enqueue_is_ignored(qtbot, tmp_path):
    q = _queue(max_concurrent=1)
    q.enqueue("r1", "a.yaml", str(tmp_path))
    q.enqueue("r1", "a.yaml", str(tmp_path))  # duplicate run_id -> ignored
    assert q.active_count() == 1 and q.pending_count() == 0


class _SlowStop:
    """FakeHandle whose cancel() leaves the worker running until the test calls reap()."""

    @staticmethod
    def factory():
        from tests.gui.ipc_fakes import FakeHandle

        class SlowStop(FakeHandle):
            def cancel(self):
                self.cancel_calls += 1

            def reap(self):
                self._alive = False
                self.reaped.emit()

        return SlowStop


def test_cancel_sweeps_artifacts_written_before_the_worker_is_reaped(qtbot, tmp_path):
    from xpcsjax.gui.controllers.fit_queue import FitQueueController

    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    q = FitQueueController(handle_factory=_SlowStop.factory())
    q.enqueue("r1", "a.yaml", str(run_dir))
    worker = q._handles["r1"]
    q.cancel("r1")
    assert not run_dir.exists()  # immediate, non-blocking cleanup is unchanged
    assert q.active_count() == 0  # slot released before the worker is gone
    run_dir.mkdir()
    (run_dir / "late-result.json").write_text("partial")
    worker.reap()
    assert not run_dir.exists()


def test_run_id_cannot_restart_until_its_cancelled_worker_is_reaped(qtbot, tmp_path):
    from xpcsjax.gui.controllers.fit_queue import FitQueueController

    run_dir = tmp_path / "r1"
    q = FitQueueController(handle_factory=_SlowStop.factory())
    q.enqueue("r1", "a.yaml", str(run_dir))
    old_worker = q._handles["r1"]
    q.cancel("r1")
    q.enqueue("r1", "a.yaml", str(run_dir))  # same id while the old worker may still write
    assert q.active_count() == 0 and q.pending_count() == 0
    # other ids are not blocked: the slot was released immediately
    q.enqueue("r2", "b.yaml", str(tmp_path / "r2"))
    assert q.active_count() == 1
    run_dir.mkdir()
    (run_dir / "late.json").write_text("x")
    old_worker.reap()
    assert not run_dir.exists()
    q.enqueue("r1", "a.yaml", str(run_dir))  # allowed again once reaped
    assert q.pending_count() == 1  # accepted (queued behind r2 on the single slot)


def test_late_cleanup_still_refuses_a_shared_non_per_run_directory(qtbot, tmp_path):
    from xpcsjax.gui.controllers.fit_queue import FitQueueController

    shared = tmp_path / "shared"
    shared.mkdir()
    q = FitQueueController(handle_factory=_SlowStop.factory())
    q.enqueue("r1", "a.yaml", str(shared))  # name != run id
    worker = q._handles["r1"]
    q.cancel("r1")
    (shared / "keep.txt").write_text("x")
    worker.reap()
    assert (shared / "keep.txt").exists()


def test_shutdown_sweeps_a_cancelling_run_that_will_never_be_reaped(qtbot, tmp_path):
    from xpcsjax.gui.controllers.fit_queue import FitQueueController

    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    q = FitQueueController(handle_factory=_SlowStop.factory())
    q.enqueue("r1", "a.yaml", str(run_dir))
    q.cancel("r1")
    run_dir.mkdir()  # the still-winding-down worker recreates its output
    (run_dir / "late.json").write_text("partial")
    q.shutdown()  # app quits before the reap timer; neither blocking path emits `reaped`
    assert not run_dir.exists()
