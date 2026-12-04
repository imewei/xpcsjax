"""Smoke tests for ``parameter_utils.compute_jacobian_stats``.

The function returns J^T J (Hessian approximation) and column norms for a
residual, and degrades gracefully (returns ``(None, None)``) when the inputs
make the math undefined. Tested here on a well-conditioned polynomial fit.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.optimization.nlsq.parameter_utils import compute_jacobian_stats


# Toy residual: r_i = y_i - (a + b*x_i + c*x_i^2). Three parameters, 20
# residuals — well-conditioned, easy to differentiate, small enough that
# every test runs in under a second.
def _polynomial_residual(xdata: np.ndarray, a: float, b: float, c: float) -> jnp.ndarray:
    x = jnp.asarray(xdata)
    pred = a + b * x + c * x**2
    # Synthetic data: true model with (a,b,c) = (1.0, 2.0, 3.0). Test residual
    # is evaluated at perturbed params, giving non-trivial Jacobian.
    truth = 1.0 + 2.0 * x + 3.0 * x**2
    return pred - truth


@pytest.fixture
def fixture_data() -> tuple[np.ndarray, np.ndarray]:
    """20-point polynomial fixture: xdata + initial params at the truth."""
    xdata = np.linspace(0.0, 1.0, 20, dtype=np.float64)
    params = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    return xdata, params


def test_compute_jacobian_stats_returns_jtj_and_norms(
    fixture_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Happy path: well-conditioned polynomial returns a (3,3) J^T J and
    a length-3 column-norm vector. Both are finite."""
    xdata, params = fixture_data
    jtj, col_norms = compute_jacobian_stats(_polynomial_residual, xdata, params, scaling_factor=1.0)

    assert jtj is not None and col_norms is not None
    assert jtj.shape == (3, 3)
    assert col_norms.shape == (3,)
    assert np.all(np.isfinite(jtj))
    assert np.all(np.isfinite(col_norms))
    # J^T J is symmetric positive semi-definite.
    np.testing.assert_allclose(jtj, jtj.T, atol=1e-12)


def test_compute_jacobian_stats_handles_broken_residual() -> None:
    """A residual function that raises must yield (None, None) rather than
    propagating the exception. The diagnostics path is best-effort, not
    fatal — a None return lets the caller fall through to a default."""

    def broken(xdata, *params):
        raise RuntimeError("intentional")

    xdata = np.linspace(0.0, 1.0, 5)
    params = np.array([1.0, 2.0, 3.0])

    jtj, col_norms = compute_jacobian_stats(broken, xdata, params, 1.0)
    assert jtj is None
    assert col_norms is None
