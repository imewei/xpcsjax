"""GUI test configuration: force the offscreen Qt platform before any QApplication."""

import gc
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _no_gc_on_worker_threads():
    """Match ``app.main``: a worker thread must never collect (and so destroy) old Qt plot items."""
    gc.disable()
    yield
    gc.enable()
