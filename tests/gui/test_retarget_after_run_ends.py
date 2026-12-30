"""Regression tests for #159: GUI retargets a newly loaded config after a run ends."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from xpcsjax.gui.result_loader import ResultSummary


def _window(qtbot):
    from xpcsjax.gui.views.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    return win


def _cfg(tmp_path, name: str) -> str:
    path = tmp_path / name
    path.write_text("analysis_mode: static_isotropic\n", encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("terminal_status", ["finished", "done", "failed", "cancelled", "killed"])
def test_add_dataset_retargets_after_run_ends(qtbot, tmp_path, terminal_status):
    """Exact #159 reproducer: loading b.yaml after r1 ends must target b."""
    win = _window(qtbot)
    win.add_dataset(_cfg(tmp_path, "a.yaml"))
    win._queue.run_status_changed.emit("r1", "running")
    win._queue.run_status_changed.emit("r1", terminal_status)

    win.add_dataset(_cfg(tmp_path, "b.yaml"))

    assert win._active_dataset_id == win._project.datasets[1].dataset_id
    assert win.status_text() == "config: b.yaml"
    assert win._target_label.text() == "target: b"


@pytest.mark.parametrize("active_status", ["queued", "starting", "running"])
def test_add_dataset_does_not_retarget_while_run_in_flight(qtbot, tmp_path, active_status):
    win = _window(qtbot)
    win.add_dataset(_cfg(tmp_path, "a.yaml"))
    first_id = win._active_dataset_id
    win._queue.run_status_changed.emit("r1", active_status)

    win.add_dataset(_cfg(tmp_path, "b.yaml"))

    assert win._active_dataset_id == first_id
    assert win._target_label.text() == "target: a"


def test_add_dataset_does_not_retarget_when_queued_run_exists_in_project(
    qtbot, tmp_path, monkeypatch
):
    win = _window(qtbot)
    win.add_dataset(_cfg(tmp_path, "a.yaml"))
    first_id = win._active_dataset_id
    monkeypatch.setattr(win._queue, "enqueue", lambda *a, **k: None)
    win._on_run()  # adds a QUEUED FitRun to the project

    win.add_dataset(_cfg(tmp_path, "b.yaml"))

    assert win._active_dataset_id == first_id
    assert win._target_label.text() == "target: a"


def test_add_dataset_does_not_retarget_while_viewing_result(qtbot, tmp_path):
    """When the user has pinned a result via _viewing_run_id, loading must not retarget."""
    win = _window(qtbot)
    win.add_dataset(_cfg(tmp_path, "a.yaml"))
    first_id = win._active_dataset_id
    win._queue.run_status_changed.emit("r1", "running")
    win._queue.run_status_changed.emit("r1", "done")
    win._viewing_run_id = "r1"

    win.add_dataset(_cfg(tmp_path, "b.yaml"))

    assert win._active_dataset_id == first_id
    assert win._target_label.text() == "target: a"


def test_late_logs_and_status_updates_still_shown_after_run_ends_and_retarget(qtbot, tmp_path):
    """#159 requirement: late log lines and status updates of the ended run must still show."""
    win = _window(qtbot)
    win.add_dataset(_cfg(tmp_path, "a.yaml"))
    win._queue.run_status_changed.emit("r1", "running")
    win._queue.run_status_changed.emit("r1", "done")

    win.add_dataset(_cfg(tmp_path, "b.yaml"))
    assert win._target_label.text() == "target: b"

    win._queue.log_received.emit("r1", "INFO", "trailing summary line")
    assert "trailing summary line" in win.log_text()

    win._queue.run_status_changed.emit("r1", "done")
    assert "r1: done" in win.status_text()

    summary = ResultSummary(
        result_dir=tmp_path,
        success=True,
        convergence_status="converged",
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        quality_flag="good",
        parameters={"D0": 100.0},
    )
    win._queue.run_finished.emit("r1", str(tmp_path), summary)
    qtbot.waitUntil(lambda: "converged" in win.result_text(), timeout=5000)


def test_add_dataset_retargets_after_direct_run_finished_or_failed(qtbot, tmp_path, monkeypatch):
    import xpcsjax.gui.views.main_window as mw

    monkeypatch.setattr(mw, "show_failure", lambda parent, *, title, friendly, details: None)

    win = _window(qtbot)
    win.add_dataset(_cfg(tmp_path, "a.yaml"))
    win._queue.run_status_changed.emit("r1", "running")
    win._queue.run_failed.emit("r1", "boom")

    win.add_dataset(_cfg(tmp_path, "b.yaml"))
    assert win._active_dataset_id == win._project.datasets[1].dataset_id
    assert win._target_label.text() == "target: b"
