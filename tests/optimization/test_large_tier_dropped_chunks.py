"""The LARGE tier of the fallback chain with recovery off (#106).

``curve_fit_large`` has no ``full_output``; the chain must take its ``(popt, pcov)`` and
report chunks NLSQ left out instead of dropping to the in-memory tier.
"""

import logging
import time

import jax.numpy as jnp
import numpy as np
import pytest
from nlsq import CurveFit, curve_fit, curve_fit_large
from nlsq.streaming.large_dataset import LargeDatasetFitter

from xpcsjax.optimization.nlsq.fallback_chain import (
    OptimizationStrategy,
    execute_optimization_with_fallback,
)

_CHUNK = 100


def _model(x, a, b):
    return a * jnp.exp(-b * x)


def _run(large_fn, strategy=OptimizationStrategy.LARGE, n=400):
    x = np.arange(n) / 100.0
    # Noise keeps the covariance away from zero, which the chain reads as a stalled fit.
    y = 2.0 * np.exp(-1.3 * x) + 1e-3 * np.random.default_rng(0).normal(size=n)
    return execute_optimization_with_fallback(
        strategy=strategy,
        wrapped_residual_fn=_model,
        xdata=x,
        ydata=y,
        validated_params=np.array([1.0, 1.0]),
        nlsq_bounds=(np.array([0.1, 0.1]), np.array([10.0, 10.0])),
        loss_name="linear",
        x_scale_value="jac",
        config=None,
        start_time=time.time(),
        log=logging.getLogger("test_fallback_chain_large_no_recovery"),
        enable_recovery=False,
        execute_with_recovery_fn=None,
        fit_with_hybrid_streaming_fn=None,
        streaming_available=False,
        curve_fit_fn=curve_fit,
        curve_fit_large_fn=large_fn,
    )


def _chunked(*args, **kwargs):
    return curve_fit_large(*args, **kwargs, size_threshold=10, chunk_size=_CHUNK)


@pytest.mark.parametrize("large_fn", [curve_fit_large, _chunked], ids=["in_memory", "chunked"])
def test_large_tier_without_recovery_is_solved_by_the_large_tier(large_fn):
    popt, _, _, actions, status = _run(large_fn)

    np.testing.assert_allclose(popt, [2.0, 1.3], rtol=2e-3)
    assert status == "converged"
    assert not [a for a in actions if a.startswith("strategy_fallback")]


@pytest.mark.parametrize("fault", ["failed", "unusable"])
def test_large_tier_without_recovery_reports_a_dropped_chunk(monkeypatch, fault):
    original = CurveFit.curve_fit

    def chunk_fit(self, f, x, y, *args, **kwargs):
        hit = np.asarray(x).size <= _CHUNK and 0 in np.asarray(x)
        if hit and fault == "failed":
            raise RuntimeError("injected chunk failure")
        out = original(self, f, x, y, *args, **kwargs)
        if hit:
            out.pcov = np.full_like(np.asarray(out.pcov), np.inf)
        return out

    monkeypatch.setattr(CurveFit, "curve_fit", chunk_fit)

    _, _, info, actions, _ = _run(_chunked)

    assert not [a for a in actions if a.startswith("strategy_fallback")]
    assert len(info["dropped_chunks"]) == 1


# --- #102: the two_component NLSQWrapper large tier --------------------------------


def _break_first_chunk(monkeypatch):
    original = CurveFit.curve_fit

    def chunk_fit(self, f, x, y, *args, **kwargs):
        if np.asarray(x).size <= _CHUNK and 0 in np.asarray(x):
            raise RuntimeError("injected chunk failure")
        return original(self, f, x, y, *args, **kwargs)

    monkeypatch.setattr(CurveFit, "curve_fit", chunk_fit)


def test_two_component_large_tier_cannot_leave_chunks_out(monkeypatch):
    """Its residual is not pointwise over ``xdata``, so NLSQ refuses to chunk it.

    The chunked solve therefore never starts, and no chunk can be dropped: the tier
    raises and the wrapper escalates to the in-memory tier (#102).
    """
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad
    from xpcsjax.optimization.nlsq import heterodyne_memory as hm
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    x = np.arange(400) / 100.0
    y = 2.0 * np.exp(-1.3 * x) + 1e-3 * np.random.default_rng(0).normal(size=400)
    finalised = []
    original = LargeDatasetFitter._finalize_chunked_results

    def spy(self, *args, **kwargs):
        finalised.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LargeDatasetFitter, "_finalize_chunked_results", spy)
    monkeypatch.setattr(ad, "curve_fit_large", _chunked)
    monkeypatch.setattr(
        ad,
        "select_nlsq_strategy",
        lambda **_: hm.StrategyDecision(
            strategy=hm.NLSQStrategy.LARGE, threshold_gb=0.0, peak_memory_gb=0.0, reason="forced"
        ),
    )
    _break_first_chunk(monkeypatch)

    result = ad.NLSQWrapper(["a", "b"], max_retries=1).fit(
        lambda p: p[0] * jnp.exp(-p[1] * x) - y,
        np.array([1.0, 1.0]),
        (np.array([0.1, 0.1]), np.array([10.0, 10.0])),
        NLSQConfig(),
    )

    assert not finalised
    assert result.metadata["strategy"] == "standard"
    np.testing.assert_allclose(result.parameters, [2.0, 1.3], rtol=2e-3)


# --- #102: LargeDatasetExecutor ------------------------------------------------------


@pytest.mark.parametrize("fault", [None, "failed"])
def test_large_dataset_executor_reports_a_dropped_chunk(monkeypatch, fault):
    from xpcsjax.optimization.nlsq.strategies import executors

    if fault:
        _break_first_chunk(monkeypatch)
    monkeypatch.setattr(executors, "curve_fit_large", _chunked)
    x = np.arange(400) / 100.0
    y = 2.0 * np.exp(-1.3 * x) + 1e-3 * np.random.default_rng(0).normal(size=400)

    res = executors.LargeDatasetExecutor().execute(
        lambda x, a, b: a * jnp.exp(-b * x),
        x,
        y,
        np.array([1.0, 1.0]),
        (np.array([0.1, 0.1]), np.array([10.0, 10.0])),
        "linear",
        "jac",
        logging.getLogger("test_large_tier_dropped_chunks"),
    )

    if fault:
        assert res.convergence_status == "partial"
        assert len(res.info["dropped_chunks"]) == 1
    else:
        assert res.convergence_status == "converged"
        assert "dropped_chunks" not in res.info
