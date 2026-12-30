"""pytest-qt tests for app wiring + worker cleanup."""

import subprocess
import sys

import pytest

pytest.importorskip("PySide6")

from xpcsjax.gui.app import build_workbench
from xpcsjax.gui.controllers.fit_queue import FitQueueController
from xpcsjax.gui.views.main_window import MainWindow


def test_build_workbench_returns_wired_window(qtbot):
    window, queue = build_workbench()
    qtbot.addWidget(window)
    assert isinstance(window, MainWindow)
    assert isinstance(queue, FitQueueController)
    # The queue drives the window: a run_status_changed signal updates the status line.
    run_id = "aabbccdd1234567890abcdef12345678"
    queue.run_status_changed.emit(run_id, "running")
    assert "running" in window.status_text()


def test_close_triggers_shutdown(qtbot, monkeypatch):
    from PySide6.QtGui import QCloseEvent

    window, queue = build_workbench()
    qtbot.addWidget(window)
    called = {"n": 0}
    monkeypatch.setattr(queue, "shutdown", lambda: called.__setitem__("n", called["n"] + 1))
    window.closeEvent(QCloseEvent())
    assert called["n"] == 1


def test_main_collects_garbage_on_the_gui_thread_only():
    """Cycles are freed while the app runs, and never by a worker thread (Qt would crash)."""
    code = """
import os, threading
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from xpcsjax.gui import app

gui, freed, real_exec = threading.get_ident(), [], QApplication.exec

class Cycle:
    def __init__(self):
        self.me = self
    def __del__(self):
        freed.append(threading.get_ident())

def fake_exec(*_):
    def work():
        for _ in range(20000):
            Cycle()
    worker = threading.Thread(target=work)
    worker.start()
    worker.join()
    QTimer.singleShot(3000, QApplication.quit)
    return real_exec()

QApplication.exec = fake_exec
app.main([])
print(len(freed) > 0, set(freed) <= {gui}, flush=True)
os._exit(0)
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert out.stdout.split() == ["True", "True"], out.stdout + out.stderr
