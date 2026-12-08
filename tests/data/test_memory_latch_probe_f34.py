"""F34: the live-array GC latch must be able to reset from warning-level events."""

from __future__ import annotations

import gc

import pytest

from xpcsjax.data.memory_manager import AdvancedMemoryManager, MemoryStats


@pytest.fixture
def manager():
    m = AdvancedMemoryManager({"memory": {"enable_monitoring": False}})
    original = gc.get_threshold()
    yield m
    m.shutdown()
    gc.set_threshold(*original)


def test_warning_after_recovery_probes_and_resets_latch(manager, monkeypatch) -> None:
    manager._consecutive_zero_gc = 3  # latched: memory believed to be live arrays
    calls: list[int] = []
    monkeypatch.setattr(gc, "collect", lambda *a: calls.append(1) or 7)

    manager._handle_memory_warning(MemoryStats())
    assert calls == [], "latched warning without a prior recovery must still skip GC"

    manager._handle_memory_recovery(MemoryStats())
    manager._handle_memory_warning(MemoryStats())
    assert calls == [1], "first warning after recovery must probe with one collection"
    assert manager._consecutive_zero_gc == 0, "productive probe resets the latch"


def test_unproductive_probe_keeps_latch_and_rearms_only_on_recovery(manager, monkeypatch) -> None:
    manager._consecutive_zero_gc = 3
    calls: list[int] = []
    monkeypatch.setattr(gc, "collect", lambda *a: calls.append(1) or 0)

    manager._handle_memory_recovery(MemoryStats())
    manager._handle_memory_warning(MemoryStats())
    manager._handle_memory_warning(MemoryStats())
    assert calls == [1]
    assert manager._consecutive_zero_gc == 4
