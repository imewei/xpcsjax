"""Regressions: OOC reproducible reduction, worker JAX cache, setup leaks, bound diagnostic."""

from __future__ import annotations

import atexit
import concurrent.futures
from concurrent.futures import Future

import numpy as np
import pytest

from xpcsjax.optimization.nlsq import parallel_accumulator as pa
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs

# Summing these in submission order gives 1.0; in reverse (completion) order, 0.0.
_ORDER_SENSITIVE = [1e16, 1.0, -1e16, 1.0]


def _reversed_as_completed(fs, timeout=None):
    return iter(list(fs)[::-1])


def _done(value):
    f: Future = Future()
    f.set_result(value)
    return f


class _FakeExecutor:
    def __init__(self, values):
        self._values = list(values)

    def submit(self, fn, arg):
        return _done(self._values[arg[1]])


def _pool(values):
    pool = object.__new__(pa.OOCComputePool)
    pool._executor = _FakeExecutor(values)
    pool._n_chunks = len(values)
    return pool


def test_compute_chi2_reduces_in_chunk_order(monkeypatch):
    monkeypatch.setattr(concurrent.futures, "as_completed", _reversed_as_completed)
    assert _pool(_ORDER_SENSITIVE).compute_chi2(np.zeros(1)) == 1.0


def test_compute_accumulators_returns_chunk_order(monkeypatch):
    monkeypatch.setattr(concurrent.futures, "as_completed", _reversed_as_completed)
    out = _pool(list(range(5))).compute_accumulators(np.zeros(1))
    assert out == list(range(5))


def test_accumulate_parallel_reduces_in_partition_order(monkeypatch):
    # 4 partitions, one chunk each: chi2 partials reduce in partition order 0..3.
    chunks = [(np.eye(1), np.ones(1), v) for v in _ORDER_SENSITIVE]
    monkeypatch.setattr(pa, "_MIN_CHUNKS_FOR_PARALLEL", 1)
    _, _, chi2, _ = pa.accumulate_chunks_parallel(chunks, n_workers=4)
    assert chi2 == 1.0


def test_worker_jax_cache_is_xpcsjax_scoped_and_bounded(monkeypatch):
    import jax

    calls: dict[str, object] = {}
    monkeypatch.setattr(jax.config, "update", lambda k, v: calls.__setitem__(k, v))
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    monkeypatch.delenv("JAX_COMPILATION_CACHE_MAX_SIZE", raising=False)
    # Stop right after the cache block: no shared memory refs to attach.
    monkeypatch.setattr(atexit, "register", lambda *a, **k: None)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(var, "1")
    try:
        pa._ooc_worker_init({}, {}, [], 1)
    except Exception:
        pass
    assert "homodyne" not in str(calls["jax_compilation_cache_dir"])
    assert "xpcsjax" in str(calls["jax_compilation_cache_dir"])
    assert "jax_persistent_cache_min_compile_time_secs" not in calls
    assert calls["jax_compilation_cache_max_size"] == pa._WORKER_JAX_CACHE_MAX_BYTES


def test_ooc_setup_failure_does_not_allocate_shared_memory(monkeypatch):
    from tests.optimization import test_out_of_core_scaling as scaling
    from xpcsjax.optimization.nlsq.strategies import out_of_core

    created: list[object] = []
    real = pa.OOCSharedArrays

    class _Spy(real):  # type: ignore[valid-type, misc]
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            created.append(self)

    reached: list[bool] = []

    def _boom(*a, **k):
        reached.append(True)
        raise ValueError("setup failure")

    monkeypatch.setattr(pa, "OOCSharedArrays", _Spy)
    monkeypatch.setattr(pa, "should_use_parallel_compute", lambda n: True)
    monkeypatch.setattr(out_of_core, "count_residual_rows", _boom)
    try:
        # core turns the ValueError into a failed result, which _fit's route check rejects
        with pytest.raises(AssertionError, match="out_of_core_delegation"):
            scaling._fit(monkeypatch, "static_isotropic", {})
    finally:
        for shared in created:
            shared.cleanup()
    assert reached, "the fit never reached the injected setup failure"
    assert created == []


class _Abort(BaseException):
    """Not an Exception, so no solver fallback can absorb it."""


@pytest.mark.parametrize("failing_step", ["__init__", "shutdown"])
def test_ooc_shared_memory_is_released_when_the_pool_fails(monkeypatch, failing_step):
    from tests.optimization import test_out_of_core_scaling as scaling

    released: list[bool] = []

    class _Spy(pa.OOCSharedArrays):
        def cleanup(self):
            released.append(True)
            super().cleanup()

    real = getattr(pa.OOCComputePool, failing_step)

    def fail(self, *a, **k):
        if failing_step == "shutdown":
            real(self, *a, **k)
        raise _Abort

    monkeypatch.setattr(pa, "OOCSharedArrays", _Spy)
    monkeypatch.setattr(pa, "should_use_parallel_compute", lambda n: True)
    monkeypatch.setattr(pa.OOCComputePool, failing_step, fail)

    with pytest.raises(_Abort):
        scaling._fit(monkeypatch, "static_isotropic", {})
    assert released


def test_bound_stuck_ignores_nan_placeholder_covariance():
    n_phi = 1
    popt = np.array([1.0, 0.0, 10.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    lower = np.full_like(popt, -100.0)
    upper = np.full_like(popt, 100.0)
    lower[2], upper[2] = 0.0, 10.0  # D0 sits on its upper bound
    nan_pcov = np.full((9, 9), np.nan)
    assert hs._find_bound_stuck_params(popt, nan_pcov, lower, upper, n_phi) == []
    zero_pcov = np.zeros((9, 9))
    found = hs._find_bound_stuck_params(popt, zero_pcov, lower, upper, n_phi)
    assert [f[0] for f in found] == ["D0"]
