"""Chunked GLS is not a silent default: full-batch routing, explicit strategy, flagged result.

``nlsq.curve_fit_large`` falls back to chunked GLS at 1M points or more when a call carries
options its exact solver does not support (``loss``, ``x_scale``, ...). Chunked GLS combines
per-chunk optima and is not full-batch equivalent for nonlinear, robust-loss or bounded fits.
"""

from __future__ import annotations

import logging
import time
import warnings

import jax.numpy as jnp
import numpy as np
import pytest
from nlsq import curve_fit, curve_fit_large

from xpcsjax.optimization.nlsq import fallback_chain
from xpcsjax.optimization.nlsq.chunked_gls import (
    CHUNKED_GLS_NOTE,
    chunked_gls_strategy,
    used_chunked_gls,
)
from xpcsjax.optimization.nlsq.fallback_chain import (
    OptimizationStrategy,
    execute_optimization_with_fallback,
)
from xpcsjax.optimization.nlsq.memory import NLSQStrategy
from xpcsjax.optimization.nlsq.wrapper import memory_decision_to_strategy


def _model(x, a, b):
    return a * jnp.exp(-b * x)


def _data(n=400):
    x = np.arange(n) / 100.0
    y = 2.0 * np.exp(-1.3 * x) + 1e-3 * np.random.default_rng(0).normal(size=n)
    return x, y


@pytest.mark.parametrize(
    ("decision", "expected"),
    [
        (NLSQStrategy.STANDARD, OptimizationStrategy.STANDARD),
        (NLSQStrategy.OUT_OF_CORE, OptimizationStrategy.CHUNKED),
        (NLSQStrategy.HYBRID_STREAMING, OptimizationStrategy.STREAMING),
    ],
)
def test_memory_decision_maps_without_a_size_split(decision, expected):
    """A dense solve that fits in memory stays full-batch (no LARGE/CHUNKED by count)."""
    assert memory_decision_to_strategy(decision) is expected


def test_explicit_strategy_takes_the_chunked_path_without_the_fallback_warning():
    x, y = _data()
    strategy = chunked_gls_strategy(
        stability="auto", rescale_data=False, loss="soft_l1", x_scale="jac", verbose=0
    )
    assert not used_chunked_gls(strategy, len(y))  # below the 1M threshold: full-batch trf

    small = type(strategy)(
        size_threshold=10,
        in_memory=strategy.in_memory,
        chunked=strategy.chunked,
        exact=None,
    )
    assert used_chunked_gls(small, len(y))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="curve_fit_large: exact streaming not used")
        popt, _ = curve_fit_large(_model, x, y, p0=[1.0, 1.0], strategy=small)[:2]
    np.testing.assert_allclose(popt, [2.0, 1.3], rtol=2e-3)


def test_default_curve_fit_large_still_warns_so_the_explicit_strategy_is_the_difference():
    x, y = _data()
    with pytest.warns(UserWarning, match="exact streaming not used"):
        curve_fit_large(_model, x, y, p0=[1.0, 1.0], loss="soft_l1", size_threshold=10)


def _run_large(monkeypatch, *, threshold):
    if threshold is not None:
        real = chunked_gls_strategy

        def forced(**kwargs):
            strategy = real(**kwargs)
            return type(strategy)(
                size_threshold=threshold,
                in_memory=strategy.in_memory,
                chunked=strategy.chunked,
                exact=None,
            )

        monkeypatch.setattr(fallback_chain, "chunked_gls_strategy", forced)
    x, y = _data()
    return execute_optimization_with_fallback(
        strategy=OptimizationStrategy.LARGE,
        wrapped_residual_fn=_model,
        xdata=x,
        ydata=y,
        validated_params=np.array([1.0, 1.0]),
        nlsq_bounds=(np.array([0.1, 0.1]), np.array([10.0, 10.0])),
        loss_name="soft_l1",
        x_scale_value="jac",
        config=None,
        start_time=time.time(),
        log=logging.getLogger("test_chunked_gls_routing"),
        enable_recovery=False,
        execute_with_recovery_fn=None,
        fit_with_hybrid_streaming_fn=None,
        streaming_available=False,
        curve_fit_fn=curve_fit,
        curve_fit_large_fn=curve_fit_large,
    )


def test_large_tier_below_the_threshold_is_not_flagged(monkeypatch):
    _, _, info, _, _ = _run_large(monkeypatch, threshold=None)
    assert "chunked_gls_approximation" not in info


def test_large_tier_that_fits_in_chunks_is_flagged(monkeypatch):
    popt, _, info, _, status = _run_large(monkeypatch, threshold=10)
    assert info["chunked_gls_approximation"] is True
    assert status == "converged"
    np.testing.assert_allclose(popt, [2.0, 1.3], rtol=2e-3)


def test_note_names_the_approximation():
    assert CHUNKED_GLS_NOTE.startswith("chunked_gls_approximation:")
