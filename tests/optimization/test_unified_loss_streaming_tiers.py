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


def test_generic_streaming_covariance_counts_only_the_observed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two finite-sigma rows and eight +inf-sigma rows: the solve zeroes the eight, so the
    covariance divides by ``2 - 1``, not ``10 - 1``."""
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _Recorder)
    seen: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    real = hs.whitened.data_covariance

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(hs.whitened, "data_covariance", spy)
    x = np.arange(1.0, 11.0)
    y = 2.0 * x + np.where(np.arange(10) < 2, 0.3, 0.0)
    sigma = np.where(np.arange(10) < 2, 1.0, np.inf)

    def line(xs: Any, a: Any) -> Any:
        return a * jnp.asarray(xs)

    _, pcov, info = hs.fit_with_hybrid_streaming_optimizer(
        line,
        x,
        y,
        np.array([1.5]),
        None,
        LOG,
        loss="soft_l1",
        sigma=sigma,
        residual_is_prediction=True,
    )
    ((args, kwargs),) = seen
    assert kwargs["n_observations"] == 2
    unscaled, _ = real(*args, **{**kwargs, "n_observations": None})  # the 10-row divisor
    np.testing.assert_allclose(pcov, 9.0 * np.asarray(unscaled), rtol=1e-10)
    assert not info["covariance_is_placeholder"]
