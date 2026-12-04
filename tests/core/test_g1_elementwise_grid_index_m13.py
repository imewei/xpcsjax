"""M13: element-wise g1 must agree with matrix-mode g1 for loader-built time grids.

``np.linspace(0, dt*(n-1), n)`` values land one ulp above ``k*dt`` for some k;
a plain ``searchsorted(side="left")`` then picks grid index k+1.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import xpcsjax  # noqa: F401  (sets JAX x64 before JAX import)
from xpcsjax.core.jax_backend import (
    _compute_g1_diffusion_core,
    _compute_g1_shear_core,
    _nearest_grid_index,
)

DT = 0.00134
N = 3000
IA = np.array([0, 0, 0, 100])
JA = np.array([1000, 2000, 2999, 2500])


@pytest.fixture(scope="module")
def grid() -> np.ndarray:
    return np.linspace(0, DT * (N - 1), N)


def test_nearest_grid_index_is_exact_on_grid_points(grid):
    idx = np.asarray(_nearest_grid_index(jnp.asarray(grid), jnp.asarray(grid)))
    assert np.array_equal(idx, np.arange(N))


def test_nearest_grid_index_clamps_and_rounds():
    g = jnp.asarray([0.0, 1.0, 3.0])
    idx = np.asarray(_nearest_grid_index(g, jnp.asarray([-5.0, 1.9, 2.1, 9.0])))
    assert idx.tolist() == [0, 1, 2, 2]


def test_diffusion_elementwise_matches_matrix(grid):
    params = jnp.array([1e4, 0.0, 0.0])
    f = 0.5 * 0.01**2 * DT
    tg = jnp.asarray(grid)
    ew = _compute_g1_diffusion_core(params, tg[IA], tg[JA], f, DT, tg)
    t1, t2 = jnp.meshgrid(tg, tg, indexing="ij")
    mat = _compute_g1_diffusion_core(params, t1, t2, f, DT)
    np.testing.assert_allclose(np.asarray(ew), np.asarray(mat)[IA, JA], rtol=1e-10)


def test_diffusion_elementwise_no_grid_matches_matrix(grid):
    params = jnp.array([1e4, 0.0, 0.0])
    f = 0.5 * 0.01**2 * DT
    tg = jnp.asarray(grid)
    ew = _compute_g1_diffusion_core(params, tg[IA], tg[JA], f, DT)
    t1, t2 = jnp.meshgrid(tg, tg, indexing="ij")
    mat = _compute_g1_diffusion_core(params, t1, t2, f, DT)
    np.testing.assert_allclose(np.asarray(ew), np.asarray(mat)[IA, JA], rtol=1e-10)


def test_shear_elementwise_matches_matrix(grid):
    params = jnp.array([1e4, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0])
    tg = jnp.asarray(grid)
    phi = jnp.asarray([0.3])
    sinc_pref = 0.5 / jnp.pi * 0.01 * 1e-2 * DT
    t1, t2 = jnp.meshgrid(tg, tg, indexing="ij")
    mat = np.asarray(_compute_g1_shear_core(params, t1, t2, phi, sinc_pref, DT))[0]
    ew = _compute_g1_shear_core(params, tg[IA], tg[JA], phi, sinc_pref, DT, tg)
    np.testing.assert_allclose(np.asarray(ew).ravel(), mat[IA, JA], rtol=1e-10)


def test_shear_elementwise_no_grid_one_ulp_above_grid_point():
    """No-time-grid shear: t one ulp above k*dt must map to k, not k+1.

    A large sinc prefactor makes neighbouring grid indices distinguishable (with the
    config-scale prefactor ~1e-8, g1 ~ 1 and the old ``searchsorted`` mapping passes).
    """
    from xpcsjax.core.jax_backend import FALLBACK_TIME_GRID_SIZE

    params = jnp.array([1e4, 0.0, 0.0, 0.005, 0.0, 0.0, 0.0])
    phi = jnp.asarray([0.3])
    sinc_pref = 50.0
    ks = np.array([10, 100, 500, 1000, 2000, 3000])
    ks = ks[ks < FALLBACK_TIME_GRID_SIZE - 1]
    exact = np.arange(FALLBACK_TIME_GRID_SIZE, dtype=np.float64) * DT
    t1 = jnp.asarray(exact[np.zeros_like(ks)])
    t2_exact = jnp.asarray(exact[ks])
    t2_up = jnp.asarray(np.nextafter(exact[ks], np.inf))
    assert np.all(np.asarray(t2_up) > np.asarray(t2_exact))
    ref = np.asarray(_compute_g1_shear_core(params, t1, t2_exact, phi, sinc_pref, DT)).ravel()
    got = np.asarray(_compute_g1_shear_core(params, t1, t2_up, phi, sinc_pref, DT)).ravel()
    np.testing.assert_allclose(got, ref, rtol=1e-10)
    # Non-vacuous: the neighbouring grid index would give a visibly different value.
    t2_next = jnp.asarray(exact[ks + 1])
    nxt = np.asarray(_compute_g1_shear_core(params, t1, t2_next, phi, sinc_pref, DT)).ravel()
    assert np.max(np.abs(nxt - ref) / np.abs(ref)) > 1e-2
