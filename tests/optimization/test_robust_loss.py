"""JAX robust loss ``rho`` / ``robust_cost`` (f_scale fixed at 1.0)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import xpcsjax  # noqa: F401  (enables x64 before JAX use)
from xpcsjax.optimization.nlsq.covariance import (
    _rho,
    gauss_newton_covariance,
    robust_scale_residual_jacobian,
)
from xpcsjax.optimization.nlsq.robust_loss import rho, robust_cost

LOSSES = ["soft_l1", "huber", "cauchy", "arctan"]


@pytest.mark.parametrize("loss", LOSSES)
def test_rho_matches_host_where_host_is_accurate(loss):
    r = np.concatenate([np.linspace(-50, 50, 2001), [-1.0, 1.0, 0.5, -3e-2]])
    r = r[r**2 >= 1e-3]
    got = np.asarray(rho(loss, jnp.asarray(r)))
    ref = _rho(loss, r**2)[0]
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("loss", LOSSES)
def test_rho_small_residual_is_r_squared(loss):
    r = np.array([1e-10, -1e-10, 1e-8, 1e-5])
    got = np.asarray(rho(loss, jnp.asarray(r)))
    # every loss starts as r**2 (relative corrections are O(r**2) <= 1e-10 here)
    np.testing.assert_allclose(got, r**2, rtol=1e-9)


def test_soft_l1_host_rho_survives_tiny_z():
    z = np.array([1e-20, 1e-30, 1e300])
    rho0 = _rho("soft_l1", z)[0]
    assert np.all(np.isfinite(rho0))
    np.testing.assert_allclose(rho0[:2], z[:2], rtol=1e-12)


def test_gauss_newton_covariance_soft_l1_tiny_residuals():
    n, p = 40, 2
    x = np.linspace(-1.0, 1.0, n)
    J = np.column_stack([np.ones(n), x])
    f = 1e-10 * np.where(np.arange(n) % 2 == 0, 1.0, -1.0) * (1.0 + 0.1 * x)
    pcov = gauss_newton_covariance(f, J, n_valid=n, n_params=p, loss="soft_l1")
    # rho ~ z, rho' ~ 1, rho'' ~ -1/2 => j_scale ~ 1 => pcov = sum(f^2)/(n-p) (J^T J)^-1
    expected = np.sum(f**2) / (n - p) * np.linalg.inv(J.T @ J)
    np.testing.assert_allclose(pcov, expected, rtol=1e-8)


@pytest.mark.parametrize("loss", LOSSES)
def test_robust_cost_matches_host(loss):
    rng = np.random.default_rng(0)
    f = rng.normal(scale=3.0, size=200)
    J = rng.normal(size=(200, 3))
    expected = robust_scale_residual_jacobian(f, J, loss=loss)[2]
    got = robust_cost(jnp.asarray(f), loss)
    assert got.dtype == jnp.float64
    np.testing.assert_allclose(float(got), expected, rtol=1e-12)


def test_robust_cost_linear_is_sum_of_squares():
    f = np.array([0.5, -2.0, 3.0])
    assert float(robust_cost(jnp.asarray(f), "linear")) == float(np.sum(f**2))


@pytest.mark.parametrize("loss", [*LOSSES, "linear"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_robust_cost_nonfinite_input_is_nonfinite(loss, bad):
    r = jnp.asarray([0.1, bad, -0.3])
    assert not np.isfinite(float(robust_cost(r, loss)))


@pytest.mark.parametrize(
    ("loss", "expected"),
    [
        ("soft_l1", 2e155),
        ("huber", 2e155),
        ("cauchy", 310 * np.log(10.0)),
        ("arctan", np.pi / 2),
    ],
)
def test_large_finite_residual_keeps_meaning(loss, expected):
    got = float(robust_cost(jnp.asarray([1e155]), loss))
    np.testing.assert_allclose(got, expected, rtol=1e-9)
    if loss == "cauchy":
        np.testing.assert_allclose(got, 713.8013788, rtol=1e-9)


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("scale", [1e150, 1e300])
def test_value_and_grad_finite_at_large_residuals(loss, scale):
    fn = jax.jit(jax.value_and_grad(lambda r: robust_cost(r, loss)))
    v, g = fn(jnp.asarray([0.0, scale, -scale, 0.3]))
    assert np.isfinite(float(v))
    assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.parametrize("loss", ["cauchy", "arctan"])
def test_value_and_grad_finite_at_1e308(loss):
    fn = jax.jit(jax.value_and_grad(lambda r: robust_cost(r, loss)))
    v, g = fn(jnp.asarray([0.0, 1e308, -1e308]))
    assert np.isfinite(float(v))
    assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.parametrize("loss", ["soft_l1", "huber"])
def test_cost_beyond_float64_is_nonfinite(loss):
    assert not np.isfinite(float(robust_cost(jnp.asarray([1e308, -1e308]), loss)))


@pytest.mark.parametrize("loss", LOSSES)
def test_value_and_grad_finite_with_exact_zeros(loss):
    fn = jax.jit(jax.value_and_grad(lambda r: robust_cost(r, loss)))
    v, g = fn(jnp.zeros(5))
    assert float(v) == 0.0
    assert np.all(np.isfinite(np.asarray(g)))


def test_unknown_loss_raises():
    with pytest.raises(ValueError, match="unknown robust loss"):
        robust_cost(jnp.ones(3), "bogus")
