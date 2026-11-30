"""Unit tests for the whitened laminar streaming passes."""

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
