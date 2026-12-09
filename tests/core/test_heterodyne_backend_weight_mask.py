"""A non-positive or non-finite weight is a mask in the backend residual kernels too.

``_sqrt_mask_weights`` must keep a masked pixel's residual at exactly 0 instead of NaN, in both
the single-angle and the batched (multi-angle) kernels.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.core.heterodyne_jax_backend import (
    _offdiag_indices,
    compute_multi_angle_residuals,
    compute_residuals,
)

BAD = [0.0, -1.0, np.nan, np.inf, -np.inf]


@pytest.fixture(scope="module")
def case():
    model, c2, phi = make_synthetic_two_component(n_phi=2, n_t=8)
    full = np.asarray(model.param_manager.get_full_values(), dtype=np.float64)
    return model, np.asarray(c2), np.asarray(phi), full


def _position(n_t, i, j):
    rows, cols = _offdiag_indices(n_t)
    return int(np.flatnonzero((rows == i) & (cols == j))[0])


@pytest.mark.parametrize("bad", BAD)
def test_single_angle_masks_a_bad_weight(case, bad):
    model, c2, phi, full = case
    w = np.ones_like(c2[0])
    w[2, 4] = bad
    r = np.asarray(
        compute_residuals(full, model.t, model.q, model.dt, float(phi[0]), c2[0], w, 1.0, 1.0)
    )
    assert np.all(np.isfinite(r))
    assert r[_position(c2.shape[-1], 2, 4)] == 0.0


@pytest.mark.parametrize("bad", BAD)
def test_multi_angle_masks_a_bad_weight(case, bad):
    model, c2, phi, full = case
    w = np.ones_like(c2)
    w[1, 2, 4] = bad
    r = np.asarray(
        compute_multi_angle_residuals(
            jnp.asarray(full),
            model.t,
            model.q,
            model.dt,
            jnp.asarray(phi),
            jnp.asarray(c2),
            jnp.asarray(w),
            jnp.ones(len(phi)),
            jnp.ones(len(phi)),
        )
    )
    n_pairs = _offdiag_indices(c2.shape[-1])[0].size
    assert np.all(np.isfinite(r))
    assert r[n_pairs + _position(c2.shape[-1], 2, 4)] == 0.0


@pytest.mark.parametrize("bad_data", [np.nan, np.inf, -np.inf])
def test_single_angle_masked_pixel_with_nonfinite_data_is_zero(case, bad_data):
    model, c2, phi, full = case
    data = c2[0].copy()
    data[2, 4] = bad_data
    w = np.ones_like(data)
    w[2, 4] = 0.0
    r = np.asarray(
        compute_residuals(full, model.t, model.q, model.dt, float(phi[0]), data, w, 1.0, 1.0)
    )
    assert np.all(np.isfinite(r))
    assert r[_position(c2.shape[-1], 2, 4)] == 0.0


@pytest.mark.parametrize("bad_data", [np.nan, np.inf, -np.inf])
def test_multi_angle_masked_pixel_with_nonfinite_data_is_zero(case, bad_data):
    model, c2, phi, full = case
    data = c2.copy()
    data[1, 2, 4] = bad_data
    w = np.ones_like(c2)
    w[1, 2, 4] = 0.0
    r = np.asarray(
        compute_multi_angle_residuals(
            jnp.asarray(full),
            model.t,
            model.q,
            model.dt,
            jnp.asarray(phi),
            jnp.asarray(data),
            jnp.asarray(w),
            jnp.ones(len(phi)),
            jnp.ones(len(phi)),
        )
    )
    n_pairs = _offdiag_indices(c2.shape[-1])[0].size
    assert np.all(np.isfinite(r))
    assert r[n_pairs + _position(c2.shape[-1], 2, 4)] == 0.0
