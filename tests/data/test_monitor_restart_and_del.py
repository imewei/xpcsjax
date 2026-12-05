"""A29: no second monitor thread while the old one is still stopping; destructors never raise."""

import subprocess
import sys
from threading import Event, current_thread

from xpcsjax.data.memory_manager import MemoryPressureMonitor


def test_restart_is_refused_while_old_worker_is_alive_then_allowed():
    monitor = MemoryPressureMonitor(monitoring_interval=0.01)
    old_started, release_old, new_started = Event(), Event(), Event()
    state = {"old": None}

    def update():
        if state["old"] is None:
            state["old"] = current_thread()
            old_started.set()
            release_old.wait(timeout=5)
        elif current_thread() is not state["old"]:
            new_started.set()

    monitor._update_stats = update
    monitor._check_pressure_levels = lambda: None
    try:
        monitor.start_monitoring()
        assert old_started.wait(2)
        monitor.stop_monitoring()  # join times out: the worker is parked in update()
        monitor.start_monitoring()  # must be refused
        assert not new_started.wait(0.3)
        release_old.set()
        state["old"].join(2)
        monitor.start_monitoring()  # normal restart works
        assert new_started.wait(2)
    finally:
        release_old.set()
        monitor.stop_monitoring()


def test_destructor_swallows_failures(monkeypatch):
    monitor = MemoryPressureMonitor(monitoring_interval=0.01)
    monkeypatch.setattr(monitor, "stop_monitoring", lambda: (_ for _ in ()).throw(TypeError("x")))
    monitor.__del__()  # must not raise


def test_unstarted_module_level_monitor_exits_cleanly():
    code = (
        "from xpcsjax.data.memory_manager import MemoryPressureMonitor\n"
        "m = MemoryPressureMonitor()\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and "Exception ignored" not in done.stderr
