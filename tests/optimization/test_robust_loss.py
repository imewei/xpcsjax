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
from xpcsjax.optimization.nlsq.robust_loss import (
    rho,
    robust_cost,
    robust_residual,
    robust_scale,
)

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


# --- the transform g and the row scaling (Stage 2) ---------------------------------------


@pytest.mark.parametrize("loss", LOSSES)
def test_robust_residual_squares_to_rho(loss):
    r = np.concatenate([np.linspace(-50, 50, 2001), [-1.0, 1.0, 1e-8, -3e-5]])
    g = np.asarray(robust_residual(jnp.asarray(r), loss))
    np.testing.assert_allclose(g**2, np.asarray(rho(loss, jnp.asarray(r))), rtol=1e-12, atol=0.0)
    assert np.all(np.sign(g) == np.sign(r))


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("x", [0.0, 1e-300, 1e-9, -1e-9])
def test_robust_residual_has_unit_slope_and_finite_gradient_at_zero(loss, x):
    slope = jax.grad(lambda r: robust_residual(r, loss))(jnp.asarray(x))
    assert np.isfinite(float(slope))
    np.testing.assert_allclose(float(slope), 1.0, rtol=1e-12)


@pytest.mark.parametrize("loss", LOSSES)
def test_robust_residual_gradient_matches_central_difference(loss):
    r = np.array([-7.3, -1.4, -0.6, 0.3, 0.9, 1.2, 4.0, 25.0])
    got = np.asarray(jax.vmap(jax.grad(lambda x: robust_residual(x, loss)))(jnp.asarray(r)))
    h = 1e-6
    fn = lambda x: np.asarray(robust_residual(jnp.asarray(x), loss))  # noqa: E731
    ref = (fn(r + h) - fn(r - h)) / (2 * h)
    np.testing.assert_allclose(got, ref, rtol=1e-6)


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_robust_residual_nonfinite_stays_nonfinite(loss, bad):
    g = np.asarray(robust_residual(jnp.asarray([0.5, bad, 2.0]), loss))
    assert np.isfinite(g[0]) and np.isfinite(g[2])
    assert not np.isfinite(g[1])


def test_robust_residual_linear_is_identity():
    r = jnp.asarray([-3.0, 0.0, 1e-300, 7.0])
    assert robust_residual(r, "linear") is r or np.array_equal(
        np.asarray(robust_residual(r, "linear")), np.asarray(r)
    )


@pytest.mark.parametrize("loss", LOSSES)
def test_robust_scale_equals_the_host_rule(loss):
    rng = np.random.default_rng(3)
    f = rng.normal(scale=3.0, size=300)
    f[7] = 0.0  # an exactly-zero row (a masked pixel)
    f[11] = 1e-12
    J = rng.normal(size=(300, 4))
    f_s, J_s, cost = robust_scale(jnp.asarray(f), jnp.asarray(J), loss)
    f_h, J_h, cost_h = robust_scale_residual_jacobian(f, J, loss=loss)
    np.testing.assert_allclose(np.asarray(f_s), f_h, rtol=1e-12, atol=1e-300)
    np.testing.assert_allclose(np.asarray(J_s), J_h, rtol=1e-12, atol=1e-300)
    np.testing.assert_allclose(float(cost), cost_h, rtol=1e-12)
    assert float(np.abs(np.asarray(J_s)[7]).sum()) > 0.0  # the zero row keeps scale 1


@pytest.mark.parametrize("loss", LOSSES)
def test_robust_scale_works_under_jit(loss):
    rng = np.random.default_rng(4)
    f, J = rng.normal(size=50), rng.normal(size=(50, 3))
    jitted = jax.jit(lambda a, b: robust_scale(a, b, loss))
    eager = robust_scale(jnp.asarray(f), jnp.asarray(J), loss)
    for got, ref in zip(jitted(jnp.asarray(f), jnp.asarray(J)), eager, strict=True):
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-14)


def test_robust_scale_linear_returns_the_inputs_and_plain_ssr():
    f = jnp.asarray([1.0, -2.0, 3.0])
    J = jnp.ones((3, 2))
    f_s, J_s, cost = robust_scale(f, J, "linear")
    assert f_s is f and J_s is J
    assert float(cost) == 14.0


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")  # overflow is the input
@pytest.mark.parametrize("extreme", [1e100, 1e154, 1.3e154, -1e154])
@pytest.mark.parametrize("loss", LOSSES)
def test_one_extreme_row_leaves_the_ordinary_rows_normal_equations(loss, extreme):
    """A finite row of magnitude ~1e154 (``z`` near the float64 maximum) must not poison the sums.

    Its curvature is floored, so ``J^T J`` equals the ordinary rows' to round-off; for ``cauchy``
    and ``arctan`` ``rho' * r`` vanishes too, so the gradient does as well.
    """
    from xpcsjax.optimization.nlsq.parallel_accumulator import chunk_normal_equations
    from xpcsjax.optimization.nlsq.robust_loss import damping_weights

    rng = np.random.default_rng(11)
    r, J = 0.5 * rng.normal(size=20), rng.normal(size=(20, 2))
    r_all, J_all = np.concatenate([[extreme], r]), np.vstack([[1.0, 1.0], J])
    base = chunk_normal_equations(jnp.asarray(r), jnp.asarray(J), loss)
    full = chunk_normal_equations(jnp.asarray(r_all), jnp.asarray(J_all), loss)
    for part in full[:2]:
        assert np.isfinite(np.asarray(part)).all()
    assert np.isfinite(np.asarray(full[2])).all()
    assert np.isfinite(np.asarray(damping_weights(jnp.asarray(r_all), loss))).all()
    np.testing.assert_allclose(np.asarray(full[0]), np.asarray(base[0]), rtol=1e-9)
    if loss in ("cauchy", "arctan"):
        np.testing.assert_allclose(np.asarray(full[1]), np.asarray(base[1]), rtol=1e-9, atol=1e-12)
    # the host mirror agrees and is finite too
    f_h, J_h, _ = robust_scale_residual_jacobian(r_all, J_all, loss=loss)
    assert np.isfinite(f_h).all() and np.isfinite(J_h).all()
    f_s, J_s, _ = robust_scale(jnp.asarray(r_all), jnp.asarray(J_all), loss)
    # XLA flushes the subnormal ``rho'`` of the extreme row to zero where numpy keeps ~1e-146.
    np.testing.assert_allclose(np.asarray(J_s), J_h, rtol=1e-12, atol=1e-120)
    np.testing.assert_allclose(np.asarray(f_s), f_h, rtol=1e-12, atol=1e-120)


@pytest.mark.parametrize("loss", LOSSES)
def test_streaming_covariance_is_finite_with_one_extreme_row(loss):
    from xpcsjax.optimization.nlsq.strategies.hybrid_streaming_whitened import data_covariance

    rng = np.random.default_rng(5)
    y = np.concatenate([[1e154], 1.0 + 0.3 * rng.normal(size=30)])
    x = np.arange(y.size, dtype=np.float64)
    cov, why = data_covariance(
        lambda rows, p: p * jnp.ones(rows.shape[0]),
        x,
        y,
        np.array([1.0]),
        n_params_effective=1,
        chunk_size=8,
        loss=loss,
    )
    assert why is None and np.isfinite(cov).all()
