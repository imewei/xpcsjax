"""The LARGE tier of the fallback chain with recovery off (#106).

``curve_fit_large`` has no ``full_output``; the chain must take its ``(popt, pcov)`` and
report chunks NLSQ left out instead of dropping to the in-memory tier.
"""

import dataclasses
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


def _chunked(*args, strategy, **kwargs):
    """Force the chunked path on tiny data by lowering the strategy's size threshold."""
    small = dataclasses.replace(
        strategy,
        size_threshold=10,
        chunked=dataclasses.replace(strategy.chunked, chunk_size=_CHUNK),
    )
    return curve_fit_large(*args, strategy=small, **kwargs)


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


def _wrapper_large_tier(monkeypatch, broken_capture=None, max_retries=1, **wrapper_kwargs):
    """Run the two_component wrapper with a forced LARGE tier whose first chunk fails."""
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad
    from xpcsjax.optimization.nlsq import heterodyne_memory as hm
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.recovery import capture_dropped_chunks

    x = np.arange(400) / 100.0
    y = 2.0 * np.exp(-1.3 * x) + 1e-3 * np.random.default_rng(0).normal(size=400)
    finalised = []
    with capture_dropped_chunks():  # install the chunk report once, before the spy wraps it
        pass
    original = LargeDatasetFitter._finalize_chunked_results

    def spy(self, *args, **kwargs):
        finalised.append(1)
        return original(self, *args, **kwargs)

    spy._xpcsjax_reports_chunks = True  # the report is already in `original`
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
    if broken_capture is not None:  # installed after the setup above, so it fires inside fit()
        from xpcsjax.optimization.nlsq import recovery

        monkeypatch.setattr(recovery, "capture_dropped_chunks", broken_capture)

    result = ad.NLSQWrapper(["a", "b"], max_retries=max_retries, **wrapper_kwargs).fit(
        lambda p: p[0] * jnp.exp(-p[1] * x) - y,
        np.array([1.0, 1.0]),
        (np.array([0.1, 0.1]), np.array([10.0, 10.0])),
        NLSQConfig(),
    )
    return result, finalised


def test_two_component_large_tier_that_drops_a_chunk_falls_back_to_the_full_fit(monkeypatch):
    """The LARGE solve finalises over the remaining chunks; that is never the answer (#102)."""
    result, finalised = _wrapper_large_tier(monkeypatch)

    assert finalised, "the real LARGE backend must have finalised a partial result"
    assert result.success and result.metadata["strategy"] == "standard"
    np.testing.assert_allclose(result.parameters, [2.0, 1.3], rtol=2e-3)


def test_two_component_large_tier_without_recovery_reports_the_omitted_chunk(monkeypatch):
    result, finalised = _wrapper_large_tier(monkeypatch, enable_recovery=False)

    assert finalised
    assert not result.success and result.convergence_reason == "dropped_chunks"
    assert result.metadata["strategy"] == "large"
    assert len(result.metadata["dropped_chunks"]) == 1
    assert "indices [0]" in result.metadata["dropped_chunks"][0]
    assert "left out 1 chunk" in result.message
    # The partial fit's statistics describe partial data: none are reported.
    assert result.covariance is None and result.uncertainties is None
    assert result.reduced_chi_squared is None and result.final_cost is None
    assert result.metadata["covariance_is_placeholder"] is True


def test_incompatible_nlsq_internals_stay_loud_and_are_not_retried(monkeypatch):
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad
    from xpcsjax.optimization.nlsq import recovery

    calls = []

    def broken_capture():
        calls.append(1)
        raise recovery.NLSQInternalsError("_n_unusable_cov_chunks is missing")

    tiers = []
    original_call_tier = ad.NLSQWrapper._call_tier

    def spy_call_tier(self, *, tier, **kwargs):
        tiers.append(tier)
        return original_call_tier(self, tier=tier, **kwargs)

    monkeypatch.setattr(ad.NLSQWrapper, "_call_tier", spy_call_tier)
    with pytest.raises(recovery.NLSQInternalsError):
        _wrapper_large_tier(
            monkeypatch, broken_capture=broken_capture, max_retries=3, enable_recovery=True
        )
    assert len(calls) == 1, "the wrapper must neither retry nor escalate past it"
    assert ad.NLSQStrategy.STANDARD not in tiers, "no denser tier may run after the error"


def test_a_dropped_chunk_is_not_retried_on_the_same_tier(monkeypatch):
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad

    tiers = []
    original_call_tier = ad.NLSQWrapper._call_tier

    def spy_call_tier(self, *, tier, **kwargs):
        tiers.append(tier)
        return original_call_tier(self, tier=tier, **kwargs)

    monkeypatch.setattr(ad.NLSQWrapper, "_call_tier", spy_call_tier)
    result, _ = _wrapper_large_tier(monkeypatch, max_retries=3)

    assert tiers.count(ad.NLSQStrategy.LARGE) == 1, "the same failing chunks must not be re-run"
    assert result.success and result.metadata["strategy"] == "standard"


def test_two_component_large_tier_without_a_fault_still_finishes_chunked(monkeypatch):
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad

    # An injected fault is what _wrapper_large_tier adds; here the chunks are healthy.
    monkeypatch.setattr(ad, "curve_fit_large", _chunked)
    x = np.arange(400) / 100.0
    y = 2.0 * np.exp(-1.3 * x) + 1e-3 * np.random.default_rng(0).normal(size=400)
    raw = ad.NLSQWrapper(["a", "b"], max_retries=1)._call_tier(
        tier=ad.NLSQStrategy.LARGE,
        wrapped_fn=lambda x, a, b: a * jnp.exp(-b * x),
        xdata=x,
        ydata=y,
        p0=np.array([1.0, 1.0]),
        lower_bounds=np.array([0.1, 0.1]),
        upper_bounds=np.array([10.0, 10.0]),
        n_data=400,
        n_params=2,
        method="trf",
        loss="linear",
    )
    np.testing.assert_allclose(raw[0], [2.0, 1.3], rtol=2e-3)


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
