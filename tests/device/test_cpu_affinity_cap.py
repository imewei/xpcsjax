"""A40: automatic thread selection respects the process CPU affinity; explicit counts do not."""

import os

import pytest

from xpcsjax.device import cpu

pytestmark = pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity"), reason="needs Linux CPU affinity"
)


@pytest.fixture
def one_cpu(monkeypatch):
    monkeypatch.delenv("XPCSJAX_FIT_CONCURRENCY", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER_COUNT", raising=False)
    previous = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(previous)})
    try:
        yield
    finally:
        os.sched_setaffinity(0, previous)


def test_auto_selection_is_capped_by_affinity(one_cpu, monkeypatch):
    monkeypatch.setattr(cpu, "JAX_AVAILABLE", False)
    assert cpu.detect_cpu_info()["available_cores"] == 1
    assert cpu.configure_cpu_threading()["threads_configured"] == 1


def test_explicit_count_is_preserved(one_cpu, monkeypatch):
    monkeypatch.setattr(cpu, "JAX_AVAILABLE", False)
    assert cpu.configure_cpu_threading(2)["threads_configured"] == 2


def test_portable_fallback_without_affinity_api(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity")
    assert cpu._allowed_cpu_count(7) == 7
