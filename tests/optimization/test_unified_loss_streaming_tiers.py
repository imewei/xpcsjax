"""The generic STREAMING tier of the fallback chain honours the configured loss.

* The wrapper hands the fallback chain a MODEL ``f(x, *p) -> y``; the hybrid streaming fit reads a
  callable without ``jax_residual`` as a residual. Under a robust loss the tier is told it is a
  prediction and is given sigma, so the solver minimizes ``sum(rho(((y - f) / sigma) ** 2))``.
"""

from __future__ import annotations

import logging
import time
from typing import Any, ClassVar

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares

from xpcsjax.optimization.nlsq.config import NLSQConfig
from xpcsjax.optimization.nlsq.fallback_chain import OptimizationStrategy
from xpcsjax.optimization.nlsq.robust_loss import robust_cost, robust_residual
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

LOG = logging.getLogger("streaming_tiers")
N = 40
X = np.linspace(0.1, 2.0, N)
SIGMA = 0.01 * (1.0 + 4.0 * (np.arange(N) % 4))  # unequal
Y = 3.0 * np.exp(-1.0 * X) + 0.01 * np.sin(7.0 * np.arange(N))
Y[::9] += 0.4  # outliers: the loss is not a no-op
P0 = np.array([2.0, 1.3])


def _model(x: Any, a: Any, b: Any) -> Any:
    """The wrapper's callable: a prediction, not a residual."""
    return a * jnp.exp(-b * jnp.asarray(x))


def _g(r: np.ndarray, loss: str) -> np.ndarray:
    return np.asarray(robust_residual(jnp.asarray(r), loss))


class _Recorder:
    calls: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, config: Any = None) -> None:
        self.config = config

    def fit(self, **kwargs: Any) -> dict[str, Any]:
        type(self).calls.append(kwargs)
        return {"x": np.asarray(kwargs["p0"], dtype=float), "success": True}


def _tier(loss: str) -> Any:
    wrapper = NLSQWrapper(enable_recovery=False)
    return wrapper._execute_optimization_with_fallback(
        strategy=OptimizationStrategy.STREAMING,
        wrapped_residual_fn=_model,
        xdata=X,
        ydata=Y,
        validated_params=P0.copy(),
        nlsq_bounds=None,
        loss_name=loss,
        x_scale_value=1.0,
        config=NLSQConfig(),
        start_time=time.time(),
        logger=LOG,
        sigma=SIGMA,
    )


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy", "arctan"])
def test_generic_streaming_tier_hands_nlsq_the_sigma_weighted_robust_model(
    monkeypatch: pytest.MonkeyPatch, loss: str
) -> None:
    _Recorder.calls = []
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _Recorder)
    _tier(loss)
    (call,) = _Recorder.calls
    ids, target = call["data_source"]
    np.testing.assert_array_equal(target, Y)
    r = (Y - np.asarray(_model(X, *P0))) / SIGMA  # the weighted residual of the wrapper's model
    np.testing.assert_allclose(call["func"](ids, *P0), Y - _g(r, loss), rtol=1e-12)


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy", "arctan"])
def test_generic_streaming_tier_reaches_the_weighted_robust_cost(loss: str) -> None:
    """Real solve vs SciPy on the sigma-weighted residual, two-sided, as in the route matrix."""
    tolerance = 1e-3  # test_unified_loss_matrix.TOLERANCE

    def weighted(p: np.ndarray) -> np.ndarray:
        return (Y - np.asarray(_model(X, *p))) / SIGMA

    def cost(p: np.ndarray) -> float:
        return float(robust_cost(jnp.asarray(weighted(p)), loss))

    tight = {"xtol": 1e-14, "ftol": 1e-14, "gtol": 1e-14}
    ref = least_squares(weighted, P0, loss=loss, x_scale="jac", **tight)
    popt, _, _, _, status = _tier(loss)
    assert status == "converged"
    relative = (cost(popt) - cost(ref.x)) / cost(ref.x)
    print(f"STREAMING-TIER loss={loss} relative={relative:+.3e}")
    assert abs(relative) <= tolerance, f"{loss}: relative {relative:+.3e} vs SciPy"
    # the fixture separates the loss: the plain weighted least-squares optimum costs more
    plain = least_squares(weighted, P0, **tight).x
    assert (cost(plain) - cost(ref.x)) / cost(ref.x) > tolerance


def _masked_problem() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two finite-sigma rows and eight +inf-sigma rows (a masked target of 1e155 among them)."""
    x = np.arange(1.0, 11.0)
    y = 2.0 * x + np.where(np.arange(10) < 2, 0.3, 0.0)
    y[5] = 1e155
    return x, y, np.where(np.arange(10) < 2, 1.0, np.inf)


def _line(xs: Any, a: Any) -> Any:
    return a * jnp.asarray(xs)


def test_generic_streaming_covariance_counts_only_the_observed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The solve zeroes the eight +inf-sigma rows, so the covariance divides by ``2 - 1``, not
    ``10 - 1``: it equals the full-row covariance computed with ``n_observations=2``."""
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _Recorder)
    seen: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    real = hs.whitened.data_covariance

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(hs.whitened, "data_covariance", spy)
    x, y, sigma = _masked_problem()
    y[5] = 2.0 * x[5]  # finite here: the full-row reference below evaluates every row
    popt = np.array([1.5])
    _, pcov, info = hs.fit_with_hybrid_streaming_optimizer(
        _line, x, y, popt, None, LOG, loss="soft_l1", sigma=sigma, residual_is_prediction=True
    )
    ((args, kwargs),) = seen
    assert len(args[2]) == 2  # the covariance sees the observed rows only
    model_fn = args[0]
    full_ids = np.arange(10.0)

    jx, jy, jsigma = jnp.asarray(x), jnp.asarray(y), jnp.asarray(sigma)

    def full_model(ids: Any, *p: Any) -> Any:
        rows = jnp.asarray(ids).astype(jnp.result_type(int))
        return jy[rows] - (jy[rows] - _line(jx[rows], *p)) / jsigma[rows]

    reference, _ = real(
        full_model,
        full_ids,
        y,
        popt,
        n_params_effective=1,
        chunk_size=kwargs["chunk_size"],
        loss="soft_l1",
        n_observations=2,
    )
    np.testing.assert_allclose(pcov, np.asarray(reference), rtol=1e-10)
    assert model_fn is not None and not info["covariance_is_placeholder"]


def test_generic_streaming_optimizer_never_sees_the_masked_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows with +inf sigma are compacted out of the target before row ids are assigned, so a
    masked target (even 1e155) cannot reach the backend's ``var(y)`` start normalization."""
    _Recorder.calls = []
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _Recorder)
    x, y, sigma = _masked_problem()
    hs.fit_with_hybrid_streaming_optimizer(
        _line,
        x,
        y,
        np.array([1.5]),
        None,
        LOG,
        loss="soft_l1",
        sigma=sigma,
        residual_is_prediction=True,
    )
    ids, target = _Recorder.calls[0]["data_source"]
    np.testing.assert_array_equal(ids, [0.0, 1.0])
    np.testing.assert_array_equal(target, y[:2])
    assert np.isfinite(np.var(target))


@pytest.mark.parametrize("loss", ["soft_l1", "arctan"])
def test_generic_streaming_with_no_observed_row_fails_without_calling_the_backend(
    monkeypatch: pytest.MonkeyPatch, loss: str
) -> None:
    """Every sigma +inf: every residual is zero for every parameter vector, so a zero SSR and
    cost would read as a perfect fit. The route reports a failure instead of solving."""
    _Recorder.calls = []
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _Recorder)
    x = np.arange(1.0, 11.0)
    popt, pcov, info = hs.fit_with_hybrid_streaming_optimizer(
        _line,
        x,
        2.0 * x,
        np.array([1.5]),
        None,
        LOG,
        loss=loss,
        sigma=np.full(10, np.inf),
        residual_is_prediction=True,
    )
    assert _Recorder.calls == []
    assert info["success"] is False
    assert "no observations" in info["failure_reason"]
    assert info["covariance_is_placeholder"] is True
    assert np.isnan(pcov).all()
    np.testing.assert_array_equal(popt, [1.5])
