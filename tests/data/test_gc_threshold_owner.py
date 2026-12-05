"""A30: several managers share one owner of the process GC thresholds."""

import gc

import pytest

from xpcsjax.data.memory_manager import AdvancedMemoryManager, MemoryStats

CONFIG = {"memory": {"enable_monitoring": False}}


@pytest.fixture
def restore_gc():
    original = gc.get_threshold()
    yield original
    gc.set_threshold(*original)


def test_two_managers_restore_the_original_thresholds(restore_gc):
    first, second = AdvancedMemoryManager(CONFIG), AdvancedMemoryManager(CONFIG)
    try:
        first._handle_memory_warning(MemoryStats())
        second._handle_memory_warning(MemoryStats())
        first.shutdown()
        assert gc.get_threshold() != restore_gc  # second is still under pressure
        second.shutdown()
        assert gc.get_threshold() == restore_gc
    finally:
        second.shutdown()
        first.shutdown()


def test_recovery_of_one_manager_keeps_the_other_tightening(restore_gc):
    first, second = AdvancedMemoryManager(CONFIG), AdvancedMemoryManager(CONFIG)
    try:
        first._handle_memory_warning(MemoryStats())
        second._handle_memory_critical(MemoryStats())
        tight = gc.get_threshold()
        second._handle_memory_recovery(MemoryStats())
        assert gc.get_threshold() != restore_gc and gc.get_threshold() != tight
        first._handle_memory_recovery(MemoryStats())
        assert gc.get_threshold() == restore_gc
    finally:
        second.shutdown()
        first.shutdown()


def test_late_warning_callback_after_shutdown_does_not_retighten(restore_gc):
    """A monitor callback parked past shutdown must not leave thresholds altered."""
    import threading

    manager = AdvancedMemoryManager(CONFIG)
    inside, release = threading.Event(), threading.Event()
    real_record = manager._record_gc_result

    def parked(collected):
        inside.set()
        assert release.wait(5)
        real_record(collected)

    manager._record_gc_result = parked
    manager._consecutive_zero_gc = 0  # force the GC-collect branch that records the result
    worker = threading.Thread(target=manager._handle_memory_warning, args=(MemoryStats(),))
    worker.start()
    try:
        assert inside.wait(5)
        manager.shutdown()
        release.set()
        worker.join(5)
        assert not worker.is_alive()
        assert gc.get_threshold() == restore_gc
    finally:
        release.set()
        worker.join(5)
        manager.shutdown()
