"""Unit tests for the whitened laminar streaming passes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.optimization.exceptions import NLSQNoObservationsError
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as hw


def _model(x_batch, contrast, offset, rate):
    x = jnp.atleast_2d(x_batch)
    return jnp.squeeze(offset + contrast * jnp.exp(-rate * x[:, 1]))


def _rows(n, n_t=10, n_phi=1):
    i = np.arange(n)
    return np.column_stack([i % n_phi, i % n_t, (i + 1) % n_t]).astype(np.int32)


def _data(n=20, truth=(0.3, 0.8, 0.2)):
    x = _rows(n)
    return x, np.asarray(_model(x, *truth))


def test_rows_at_or_below_the_floor_are_dropped():
    x, y = _rows(6), np.arange(1.0, 7.0)
    sigma = np.ones((1, 10, 10))
    for row, value in ((1, 1e-10), (2, 0.0), (3, 0.5)):
        sigma[0, x[row, 1], x[row, 2]] = value
    x_kept, y_kept, _ = hw.whiten_observations(x, y, sigma, chunk_size=4)
    np.testing.assert_array_equal(x_kept, x[[0, 3, 4, 5]])
    np.testing.assert_allclose(y_kept, [1.0, 8.0, 5.0, 6.0])
    np.testing.assert_array_equal(y, np.arange(1.0, 7.0))


def test_rows_with_infinite_sigma_are_dropped():
    x, y = _rows(10), np.arange(1.0, 11.0)
    sigma = np.ones((1, 10, 10))
    for row, value in ((1, np.inf), (6, np.inf), (7, 0.5)):  # across two chunks
        sigma[0, x[row, 1], x[row, 2]] = value
    x_kept, y_kept, _ = hw.whiten_observations(x, y, sigma, chunk_size=4)
    np.testing.assert_array_equal(x_kept, x[[0, 2, 3, 4, 5, 7, 8, 9]])
    np.testing.assert_allclose(y_kept, [1.0, 3.0, 4.0, 5.0, 6.0, 16.0, 9.0, 10.0])
    assert (x_kept.dtype, y_kept.dtype) == (x.dtype, y.dtype)


def test_all_infinite_sigma_raises():
    with pytest.raises(NLSQNoObservationsError):
        hw.whiten_observations(_rows(6), np.ones(6), np.full((1, 10, 10), np.inf), chunk_size=4)


def test_shared_sigma_slab_serves_every_angle():
    slab = np.arange(1.0, 101.0).reshape(1, 10, 10)
    for given in (slab, slab[0]):
        grid = hw.full_sigma_grid(given, None, n_phi=3, n_t=10)
        np.testing.assert_array_equal(grid, np.broadcast_to(slab, (3, 10, 10)))


def test_sigma_grid_follows_sorted_angles():
    sigma = np.stack([np.full((10, 10), v) for v in (3.0, 1.0, 2.0)])
    phi_raw = np.array([90.0, 0.0, 45.0])
    grid = hw.full_sigma_grid(sigma, phi_raw, n_phi=3, n_t=10)
    np.testing.assert_array_equal(grid[:, 0, 0], [1.0, 2.0, 3.0])
    assert hw.full_sigma_grid(None, phi_raw, n_phi=3, n_t=10) is None
    with pytest.raises(ValueError):
        hw.full_sigma_grid(sigma, phi_raw, n_phi=3, n_t=9)


def test_no_sigma_is_unit_weight():
    x, y = _data()
    x_kept, y_kept, inv = hw.whiten_observations(x, y, None, chunk_size=7)
    assert inv is None
    np.testing.assert_array_equal(x_kept, x)
    np.testing.assert_array_equal(y_kept, y)
    assert hw.whiten_model(_model, None) is _model


@pytest.mark.parametrize("n_rows", [6, 0])
def test_nothing_observed_raises_past_the_fallback_handler(n_rows):
    with pytest.raises(NLSQNoObservationsError):
        hw.whiten_observations(
            _rows(n_rows), np.ones(n_rows), np.full((1, 10, 10), 1e-12), chunk_size=4
        )
    caught = (ValueError, RuntimeError, MemoryError, OSError)
    assert not issubclass(NLSQNoObservationsError, caught)


@pytest.mark.parametrize("dtype", [np.int32, np.float64])  # NLSQ passes float64
def test_whiten_model_scales_by_the_grid(dtype):
    idx = _rows(5)
    x = idx.astype(dtype)
    inv = np.arange(100.0).reshape(1, 10, 10)
    weighted = hw.whiten_model(_model, inv)
    expected = np.asarray(_model(x, 0.3, 0.8, 0.2)) * inv[idx[:, 0], idx[:, 1], idx[:, 2]]
    np.testing.assert_allclose(weighted(x, 0.3, 0.8, 0.2), expected, rtol=1e-12)
    assert np.ndim(weighted(x[0], 0.3, 0.8, 0.2)) == 0
    assert np.ndim(weighted(x[:1], 0.3, 0.8, 0.2)) == 0  # the model squeezes one row


@pytest.mark.parametrize("chunk_size", [1, 2, 100])
def test_weighted_cost_does_not_depend_on_chunking(chunk_size):
    x, y = _data(5)
    p = np.array([0.1, 1.0, 0.2])
    expected = float(np.sum((y - np.asarray(_model(x, *p))) ** 2))
    got = hw.weighted_cost(_model, x, y, p, chunk_size=chunk_size)
    assert got == pytest.approx(expected, rel=1e-12)


def _start(p0, bounds=None):
    x, y = _data()
    return hw.averaged_scaling_start(_model, x, y, np.array(p0), bounds, chunk_size=7)


def test_start_solves_noise_free_scaling():
    start, used = _start([0.1, 1.0, 0.2])
    assert used
    np.testing.assert_allclose(start, [0.3, 0.8, 0.2], atol=1e-10)


def test_start_is_clipped_to_bounds():
    bounds = (np.array([0.0, 0.5, 0.0]), np.array([0.2, 1.5, 1.0]))
    start, used = _start([0.1, 1.2, 0.2], bounds)
    assert used
    np.testing.assert_allclose(start[:2], [0.2, 0.8], atol=1e-10)


def test_costlier_clipped_start_is_not_used():
    # The start sits on the contrast cap with its offset refit, so the clipped
    # pair (0.2, 0.8), which keeps the unconstrained offset, costs more.
    x, _ = _data()
    p0 = [0.2, 0.8 + 0.1 * np.exp(-0.2 * x[:, 1]).mean(), 0.2]
    bounds = (np.array([0.0, 0.5, 0.0]), np.array([0.2, 1.5, 1.0]))
    start, used = _start(p0, bounds)
    assert not used
    np.testing.assert_array_equal(start, p0)


@pytest.mark.parametrize("n_rows, rate", [(20, 0.0), (1, 0.2)])
def test_dependent_columns_keep_the_start(n_rows, rate):
    x, y = _data(n_rows)  # rate 0, or a single row: the columns are dependent
    p0 = np.array([0.1, 1.0, rate])
    y = np.atleast_1d(y)  # the model squeezes a single row to a scalar
    start, used = hw.averaged_scaling_start(_model, x, y, p0, None, chunk_size=7)
    assert not used
    np.testing.assert_array_equal(start, p0)


def test_non_finite_data_keeps_the_start():
    x, y = _data()
    y = y.copy()
    y[3] = np.nan
    p0 = np.array([0.1, 1.0, 0.2])
    start, used = hw.averaged_scaling_start(_model, x, y, p0, None, chunk_size=7)
    assert not used
    np.testing.assert_array_equal(start, p0)


@pytest.mark.parametrize(
    "popt, start, end, reason",
    [
        ([np.nan], 100.0, 1.0, "non-finite"),
        ([1.0], 100.0, np.inf, "non-finite"),
        ([1.0], np.nan, 1.0, "non-finite"),
        ([1.0], 100.0, 100.0 * (1 + 2e-9), "exceeds"),
    ],
)
def test_bad_results_are_rejected(popt, start, end, reason):
    with pytest.raises(RuntimeError, match=f"streaming result rejected: .*{reason}"):
        hw.check_streaming_result(np.array(popt), start, end)


@pytest.mark.parametrize("end", [50.0, 100.0, 100.0 * (1 + 0.5e-9)])
def test_cost_within_tolerance_is_accepted(end):
    hw.check_streaming_result(np.array([1.0]), 100.0, end)


@pytest.mark.parametrize(
    "result, status",
    [
        ({"success": True, "convergence_reason": "Gradient norm below tolerance"}, "converged"),
        ({"success": False, "convergence_reason": "Maximum iterations reached"}, "max_iter"),
        ({"success": False, "convergence_reason": "Phase failed", "status": 0}, "failed"),
        ({"success": False}, "failed"),
    ],
)
def test_status_comes_from_the_top_level_reason(result, status):
    assert hw.streaming_convergence_status(result) == status


def _noisy(n=40):
    x, y = _data(n)
    return x, y + np.random.default_rng(0).normal(0.0, 1e-3, n)


def _weighted():
    """40 noisy rows with a different weight on each, through the whitened model."""
    x, y = _noisy()
    inv = np.linspace(1.0, 3.0, 100).reshape(1, 10, 10)
    return hw.whiten_model(_model, inv), x, y * inv[x[:, 0], x[:, 1], x[:, 2]]


def _full_residual(model, x, y):
    return lambda p: jnp.asarray(y) - model(x, *p)


def test_covariance_matches_the_normal_equations():
    model, x, y = _weighted()
    p = jnp.array([0.3, 0.8, 0.2])
    J = np.asarray(jax.jacfwd(_full_residual(model, x, y))(p))
    r = np.asarray(_full_residual(model, x, y)(p))
    expected = np.linalg.inv(J.T @ J) * (r @ r) / (len(y) - 5)
    # 40 = 3 * 13 + 1: the last chunk is a single row.
    got, why = hw.data_covariance(model, x, y, np.asarray(p), n_params_effective=5, chunk_size=13)
    assert why is None
    np.testing.assert_allclose(got, expected, rtol=1e-8)


def _summed(x_batch, a, b, offset):
    x = jnp.atleast_2d(x_batch)
    return jnp.squeeze(offset + (a + b) * x[:, 1])


def _root_rate(x_batch, contrast, offset, rate):
    x = jnp.atleast_2d(x_batch)
    return jnp.squeeze(offset + contrast * jnp.sqrt(rate) * x[:, 1])


@pytest.mark.parametrize(
    "case, reason",
    [
        ("dependent", "rank-deficient Jacobian"),
        ("non_finite", "non-finite Jacobian or cost"),
        ("infinite_jacobian", "non-finite Jacobian or cost"),
        ("too_few_rows", "too few rows"),
    ],
)
def test_covariance_is_unknown_when_it_cannot_be_certified(case, reason):
    x, y = _noisy(5 if case == "too_few_rows" else 40)
    model = {"dependent": _summed, "infinite_jacobian": _root_rate}.get(case, _model)
    # At rate 0 _root_rate has finite values and a non-finite derivative.
    p = np.array([0.3, 0.8, 0.0 if case == "infinite_jacobian" else 0.2])
    if case == "non_finite":
        y = y.copy()
        y[0] = np.nan
    got, why = hw.data_covariance(model, x, y, p, n_params_effective=5, chunk_size=13)
    assert got.shape == (3, 3) and np.all(np.isnan(got))
    assert why == reason


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy", "arctan"])
def test_covariance_is_unknown_when_a_finite_residual_overflows_the_robust_scaling(loss):
    # r = 1e155 is finite and has a finite robust cost, but r**2 overflows inside robust_scale
    # (0 * inf = nan in the curvature): the matrix must be reported unknown, not "computed".
    x, y = _noisy(40)
    y = y.copy()
    y[3] = 1e155
    p = np.array([0.3, 0.8, 0.2])
    got, why = hw.data_covariance(_model, x, y, p, n_params_effective=5, chunk_size=13, loss=loss)
    assert got.shape == (3, 3) and np.all(np.isnan(got))
    assert why == "non-finite Jacobian or cost"


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_covariance_is_unknown_when_the_inverse_squares_to_overflow(loss):
    # One parameter, two unit residuals, Jacobian entries 1e-160: the factor is full rank and
    # its inverse (7e159) is finite, but the inverse squared is not.
    x, y = np.zeros((2, 3)), np.ones(2)

    def tiny_slope(rows, a):
        return a * 1e-160 * jnp.ones(rows.shape[0])

    got, why = hw.data_covariance(
        tiny_slope, x, y, np.array([0.0]), n_params_effective=0, chunk_size=2, loss=loss
    )
    assert got.shape == (1, 1) and np.all(np.isnan(got))
    assert why == "non-finite covariance"


def test_chunked_gradient_matches_half_the_cost():
    model, x, y = _weighted()
    p = np.array([0.1, 1.0, 0.3])
    half_cost = lambda q: 0.5 * jnp.sum(_full_residual(model, x, y)(q) ** 2)  # noqa: E731
    got = hw.half_cost_gradient(model, x, y, chunk_size=13)(p)
    np.testing.assert_allclose(got, np.asarray(jax.grad(half_cost)(jnp.asarray(p))), rtol=1e-12)


def _offset_model(x_batch, contrast, offset):
    """Whitened ``offset + contrast * x`` at sigma = 0.1."""
    return 10.0 * (offset + contrast * jnp.atleast_2d(x_batch)[:, 0])


def _outlier_rows():
    x = np.column_stack([[0, 0, 0, 1, 1, 1], np.zeros(6), np.zeros(6)]).astype(np.int32)
    y = 10.0 * np.array([1.0, 1.0, 2.0, 1.2, 1.2, 2.2])
    return x, y


def test_robust_start_keeps_the_pair_that_costs_less_in_the_loss():
    """One outlier per group: the least-squares offset (4/3) costs more under Huber than the
    start's (1.0), so the start is kept; the plain sum of squares still takes the refit."""
    x, y = _outlier_rows()
    p0 = np.array([0.2, 1.0])
    cost = lambda p: hw.weighted_cost(_offset_model, x, y, p, chunk_size=4, loss="huber")  # noqa: E731
    start, used = hw.averaged_scaling_start(
        _offset_model, x, y, p0, None, chunk_size=4, loss="huber"
    )
    refit, _ = hw.averaged_scaling_start(_offset_model, x, y, p0, None, chunk_size=4)
    assert cost(refit) > cost(p0)  # the premise: the least-squares pair is the costlier one
    assert not used
    np.testing.assert_array_equal(start, p0)
    linear_start, linear_used = hw.averaged_scaling_start(
        _offset_model, x, y, p0, None, chunk_size=4, loss="linear"
    )
    assert linear_used
    np.testing.assert_array_equal(linear_start, refit)


def test_robust_start_takes_the_refit_when_it_costs_less():
    x, y = _data()
    p0 = np.array([0.1, 1.0, 0.2])
    start, used = hw.averaged_scaling_start(_model, x, y, p0, None, chunk_size=7, loss="huber")
    assert used
    np.testing.assert_allclose(start, [0.3, 0.8, 0.2], atol=1e-10)
