"""A61 sibling: heterodyne adapters must not relabel a backend budget stop as converged."""

import jax.numpy as jnp
import numpy as np

from xpcsjax.optimization.nlsq.heterodyne_adapter import NLSQAdapter
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

_X = np.linspace(0.0, 1.0, 16)
_Y = 3.0 * _X**2 + 0.7 * _X + 0.2  # nonlinear in the parameters below: needs several steps


def _residual(x, a, b, c):
    xs = jnp.asarray(_X)[jnp.asarray(x).astype(int)]
    return jnp.exp(a * xs) * b + c - jnp.asarray(_Y)[jnp.asarray(x).astype(int)]


def _fit(max_nfev):
    adapter = NLSQAdapter(parameter_names=["a", "b", "c"])
    config = NLSQConfig(method="trf", max_nfev=max_nfev, n_params=3)
    return adapter.fit_jax(
        _residual,
        np.array([0.1, 0.1, 0.1]),
        (np.array([-5.0, -5.0, -5.0]), np.array([5.0, 5.0, 5.0])),
        config,
        n_data=len(_X),
    )


def test_fit_jax_budget_stop_is_not_reported_as_converged():
    result = _fit(max_nfev=2)
    assert result.success is False
    assert result.convergence_reason == "max_iter"
    assert np.all(np.isfinite(result.parameters))
    assert result.n_function_evals >= 1
    assert "maximum" in result.message.lower() or "evaluations" in result.message.lower()


def test_fit_jax_with_ample_budget_still_converges():
    result = _fit(max_nfev=None)
    assert result.success is True and result.convergence_reason == "tolerance"
