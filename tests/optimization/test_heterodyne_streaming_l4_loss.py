"""The L4 gradient-collapse monitor of heterodyne hybrid streaming sees the solve's gradient.

The monitor is observational, but a gradient of the plain sum of squares says nothing about a
fit that minimizes a robust loss: residuals ``[100, -1]`` with equal unit derivatives cancel
under Huber and read 99 under least squares.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.optimization.test_unified_loss_matrix import _two_component_problem
from xpcsjax.optimization.nlsq.heterodyne_stratified_data import build_heterodyne_stratified_data
from xpcsjax.optimization.nlsq.robust_loss import robust_cost
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as streaming


def _fit(
    monkeypatch: pytest.MonkeyPatch, loss: str, *, monitor: bool = True
) -> tuple[Any, Any, Any, Any, np.ndarray, np.ndarray]:
    """Run the driver; return (grad_fn the monitor was given, model_fn, x, y, popt, p0)."""
    model, c2, phi = _two_component_problem(n_phi=3, n_t=8)
    c2 = np.array(c2) * (1 + 0.01 * np.random.default_rng(1).normal(size=np.shape(c2)))
    c2[0, 2, 5] += 5.0  # an outlier the loss must discount
    strat = build_heterodyne_stratified_data(model, c2, phi, weights=None)
    names = list(model.param_manager.varying_names)
    seen: dict[str, Any] = {}
    real = streaming.build_gradient_collapse_callback

    def spy(monitor_obj: Any, grad_fn: Any, **kwargs: Any) -> Any:
        seen["grad_fn"] = grad_fn
        return real(monitor_obj, grad_fn, **kwargs)

    monkeypatch.setattr(streaming, "build_gradient_collapse_callback", spy)
    lower, upper = model.param_manager.get_bounds()
    popt, _, _ = streaming.fit_with_stratified_hybrid_streaming_heterodyne(
        stratified_data=strat,
        model=model,
        physical_param_names=names,
        initial_params=np.asarray(model.param_manager.get_initial_values()),
        bounds=(np.asarray(lower), np.asarray(upper)),
        hybrid_config={"enable": True, "warmup_iterations": 30, "chunk_size": 4000},
        anti_degeneracy_config={
            "per_angle_mode": "averaged",
            "gradient_monitoring": {"enable": monitor},
        },
        loss=loss,
    )
    model_fn, x, y, p0, _ = streaming.build_heterodyne_pointwise_model(
        stratified_data=strat, model=model, physical_param_names=names, per_angle_mode="averaged"
    )
    return seen.get("grad_fn"), model_fn, x, y, popt, np.asarray(p0, dtype=np.float64)


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "linear"])
def test_monitor_gradient_is_the_gradient_of_the_configured_loss(
    monkeypatch: pytest.MonkeyPatch, loss: str
) -> None:
    grad_fn, model_fn, x, y, _, p0 = _fit(monkeypatch, loss)

    def half_cost(q: Any) -> Any:
        residual = jnp.asarray(y) - jnp.ravel(model_fn(x, *q))
        return 0.5 * (jnp.sum(residual**2) if loss == "linear" else robust_cost(residual, loss))

    expect = np.asarray(jax.grad(half_cost)(jnp.asarray(p0)))
    np.testing.assert_allclose(np.asarray(grad_fn(p0)), expect, rtol=1e-8, atol=1e-12)


def test_monitor_does_not_change_a_robust_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    on = _fit(monkeypatch, "soft_l1", monitor=True)[4]
    off = _fit(monkeypatch, "soft_l1", monitor=False)[4]
    np.testing.assert_array_equal(on, off)
