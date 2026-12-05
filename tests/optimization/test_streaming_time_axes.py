"""Streaming refuses input whose t1 and t2 columns hold different times (#98)."""

import logging
import pickle
import types
from concurrent.futures import Future

import numpy as np
import pytest

from tests.optimization import _hybrid_streaming_fixtures as small
from tests.optimization import test_observed_row_count as rows
from tests.optimization.test_fixed_parameters_integration import (
    DT,
    L,
    Q,
    _config,
    _synthetic_data,
)
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.exceptions import NLSQTimeAxisError
from xpcsjax.optimization.nlsq import multistart
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.adapter import NLSQAdapter
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax, fit_nlsq_multistart
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.progress import MultiStartProgressTracker
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs

# D0, alpha, D_offset, gamma_dot_t0, beta, gamma_dot_t_offset, phi0
_PHYSICS = np.array([1000.0, 0.9, 5.0, 0.5, 0.0, 0.0, 45.0])
_LOWER = np.array([1.0, 0.1, 0.0, 0.0, -1.0, -1.0, 0.0])
_UPPER = np.array([1e5, 2.0, 100.0, 100.0, 1.0, 1.0, 360.0])
# individual scaling with layer 2 off: the plain optimizer call
_PLAIN = (
    {
        "per_angle_mode": "individual",
        "hierarchical": {"enable": False},
        "regularization": {"enable": False},
    },
    True,
    "hybrid_streaming_optimizer_method",
)


def _layer2_fit(data, n_phi, resolved=None, regularization=None):
    return hs.fit_with_stratified_hybrid_streaming(
        stratified_data=data,
        per_angle_scaling=True,
        physical_param_names=small._PHYSICAL_NAMES,
        initial_params=np.concatenate([np.full(n_phi, 0.3), np.full(n_phi, 1.0), _PHYSICS]),
        bounds=(
            np.concatenate([np.zeros(n_phi), np.full(n_phi, 0.5), _LOWER]),
            np.concatenate([np.ones(n_phi), np.full(n_phi, 1.5), _UPPER]),
        ),
        logger=logging.getLogger(__name__),
        resolved_physical=resolved,
        hybrid_config={
            "warmup_iterations": 2,
            "max_warmup_iterations": 3,
            "gauss_newton_max_iterations": 2,
            "verbose": 0,
        },
        anti_degeneracy_config={
            "per_angle_mode": "individual",
            "hierarchical": {"enable": True, "max_outer_iterations": 1},
            "regularization": regularization or {"enable": False},
            "gradient_monitoring": {"enable": False},
        },
    )


def _forbid_fallback(monkeypatch):
    def fallback(*args, **kwargs):
        raise AssertionError("stratified least squares must not run")

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "_fit_with_stratified_least_squares", fallback)


# a chunk size the optimizer configuration refuses: the time check must still come first
@pytest.mark.parametrize("override", [{}, {"chunk_size": 0}], ids=["valid", "bad_config"])
@pytest.mark.parametrize("branch", ["whitened", "layer2", "plain"])
def test_every_streaming_branch_refuses_differing_time_columns(monkeypatch, branch, override):
    monkeypatch.setitem(rows._ROUTES, "plain", _PLAIN)
    real = wrapper_module.fit_with_stratified_hybrid_streaming

    def shifted(**kwargs):
        data = kwargs["stratified_data"]
        data.t2_flat = data.t2_flat + 0.5 * DT
        kwargs["hybrid_config"] = {**(kwargs.get("hybrid_config") or {}), **override}
        return real(**kwargs)

    monkeypatch.setattr(wrapper_module, "fit_with_stratified_hybrid_streaming", shifted)
    _forbid_fallback(monkeypatch)
    with pytest.raises(NLSQTimeAxisError, match="one time axis"):
        rows._fit(monkeypatch, branch, rows._masked_sigma(), n_tile=1)


@pytest.mark.parametrize("branch", ["whitened", "layer2"])
def test_equal_time_columns_fit_with_only_the_upper_triangle(monkeypatch, branch):
    sigma = rows._masked_sigma()
    row, col = np.tril_indices(sigma.shape[-1], -1)
    sigma[:, row, col] = np.inf
    rows._fit(monkeypatch, branch, sigma, n_tile=1)  # asserts the streaming route ran


def _flat_rows(shift=0.5 * DT):
    """A public data dict of 1,000,200 hand-built rows, enough for the streaming route."""
    raw = _synthetic_data("laminar_flow", n_t=10, n_phi=3)
    t = np.arange(1, 11) * DT
    phi, t1, t2 = (np.tile(a.ravel(), 3334) for a in np.meshgrid(raw["phi"], t, t, indexing="ij"))
    return {
        **raw,
        "phi_flat": phi,
        "t1_flat": t1,
        "t2_flat": t2 + shift,
        "g2_flat": np.tile(np.asarray(raw["g2"]).ravel(), 3334),
        "q": Q,
        "L": L,
        "dt": DT,
    }


def _streaming_config(**nlsq):
    block = {
        "anti_degeneracy": {"per_angle_mode": "auto"},
        "use_streaming": True,
        "hybrid_streaming": {"enable": True, "enable_checkpoints": False},
        **nlsq,
    }
    optimization = {"nlsq": block, "stratification": {"enabled": False}}
    return ConfigManager(
        config_override=_config("laminar_flow", extra_top={"optimization": optimization})
    )


@pytest.mark.parametrize("entry", ["no_adapter", "adapter_failure", "multistart"])
def test_public_fit_raises_instead_of_falling_back(monkeypatch, entry):
    standard = StrategyDecision(
        strategy=NLSQStrategy.STANDARD,
        threshold_gb=1000.0,
        index_memory_gb=0.001,
        peak_memory_gb=0.001,
        reason="forced",
    )
    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: standard)
    _forbid_fallback(monkeypatch)
    adapter_calls = []
    if entry == "adapter_failure":

        def broken(*args, **kwargs):
            adapter_calls.append(1)
            raise RuntimeError("adapter down")

        monkeypatch.setattr(NLSQAdapter, "fit", broken)

    with pytest.raises(NLSQTimeAxisError, match="one time axis"):
        if entry == "multistart":
            multi_start = {
                "enable": True,
                "n_starts": 2,
                "n_workers": 1,
                "use_screening": False,
            }
            fit_nlsq_multistart(_flat_rows(), _streaming_config(multi_start=multi_start))
        else:
            fit_nlsq_jax(_flat_rows(), _streaming_config(), use_adapter=entry == "adapter_failure")
    assert adapter_calls == ([1] if entry == "adapter_failure" else [])


class _InProcessExecutor:
    """Stands in for the process pool: runs each task at submit time."""

    def __init__(self, **kwargs):
        pass

    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except NLSQTimeAxisError as error:
            future.set_exception(error)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def test_pool_runner_raises_without_a_sequential_retry(monkeypatch):
    calls = []

    def refuse(idx, start):
        calls.append(idx)
        raise NLSQTimeAxisError("one time axis")

    monkeypatch.setattr(multistart, "ProcessPoolExecutor", _InProcessExecutor)
    with (
        MultiStartProgressTracker(n_starts=3, enable_progress_bar=False, verbose=0) as progress,
        pytest.raises(NLSQTimeAxisError),
    ):
        multistart._run_parallel_with_progress(refuse, np.zeros((3, 2)), 2, progress)
    assert calls == [0, 1, 2]  # one submit per start, no sequential retry

    copy = pickle.loads(pickle.dumps(NLSQTimeAxisError("one time axis")))
    assert type(copy) is NLSQTimeAxisError and "one time axis" in str(copy)


def _chunk_only(shift):
    """Two chunks whose own t1 and t2 sets differ; ``shift=0`` keeps the overall sets equal."""
    data, n_phi = small._laminar_dataset()
    upper = data.t1_flat < data.t2_flat
    meta = {"q": data.q, "L": data.L, "dt": data.dt}
    chunks = [
        types.SimpleNamespace(
            phi=data.phi_flat[m],
            t1=data.t1_flat[m],
            t2=data.t2_flat[m] + shift,
            g2=data.g2_flat[m],
            **meta,
        )
        for m in (upper, ~upper)
    ]
    return types.SimpleNamespace(chunks=chunks, **meta), n_phi


def test_chunk_only_input_is_checked_over_all_its_rows():
    popt, _, _ = _layer2_fit(*_chunk_only(0.0))
    assert np.all(np.isfinite(popt))
    with pytest.raises(NLSQTimeAxisError, match="one time axis"):
        _layer2_fit(*_chunk_only(0.05))


@pytest.mark.parametrize("bad", [10**400, float("inf"), float("nan")])
@pytest.mark.parametrize("enable", [False, True])
def test_unrepresentable_regularization_numbers_do_not_abort_streaming(bad, enable):
    """A disabled or enabled L3 block with unusable numbers falls back to local defaults (A51)."""
    out = _layer2_fit(
        *small._laminar_dataset(),
        regularization={"enable": enable, "lambda": bad, "target_cv": bad, "max_cv": bad},
    )
    assert out is not None


def test_unique_streaming_axes_sorted_float64_for_chunks_and_flat():
    from types import SimpleNamespace

    from xpcsjax.optimization.nlsq.strategies.hybrid_streaming import _unique_streaming_axes

    def chunk(phi, t1, t2):
        return SimpleNamespace(
            phi=np.asarray(phi, np.float32), t1=np.asarray(t1, np.float32), t2=np.asarray(t2)
        )

    chunks = SimpleNamespace(
        chunks=[chunk([2, 1, 2], [0.5, 0, 0.5], [0, 0.5, 0]), chunk([3], [1], [1])]
    )
    flat = SimpleNamespace(
        phi_flat=np.array([2, 1, 3], np.float32),
        t1_flat=np.array([0.5, 0, 1], np.float32),
        t2_flat=np.array([0, 0.5, 1]),
    )
    for data in (chunks, flat):
        phi, t1, t2 = _unique_streaming_axes(data)
        assert [a.dtype for a in (phi, t1, t2)] == [np.float64] * 3
        np.testing.assert_array_equal(phi, [1, 2, 3])
        np.testing.assert_array_equal(t1, [0, 0.5, 1])
        np.testing.assert_array_equal(t2, [0, 0.5, 1])
