"""A59: OOC chunk kernels evaluate theory only at the chunk's rows on one checked time axis."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.core.physics_nlsq import compute_g2_scaled
from xpcsjax.optimization.exceptions import NLSQTimeAxisError
from xpcsjax.optimization.nlsq.parallel_accumulator import create_ooc_kernels

_T = jnp.arange(8) * 0.1
_PHI = jnp.array([0.0, 40.0, 90.0])
_IP = jnp.array([2, 0, 1, 2, 0, 1])
_IX = jnp.array([0, 2, 5, 6, 1, 3])
_IY = jnp.array([5, 4, 1, 2, 1, 7])
_OBS = jnp.array([1.2, 0.98, 1.4, 1.0, 1.0, 0.9])
_SIGMA = jnp.array([0.1, 0.15, 0.1, jnp.inf, 0.1, 0.2])  # +inf: zero-weight mask sentinel


@pytest.mark.parametrize("per_angle", [False, True])
@pytest.mark.parametrize("laminar", [False, True])
def test_kernels_match_the_meshgrid_reference_on_one_axis(per_angle, laminar):
    head = [0.41, 0.36, 0.24, 0.98, 1.1, 1.04] if per_angle else [0.34, 1.1]
    p = jnp.array(head + [1020.0, 0.65, 7.0] + ([0.22, 0.35, 0.012, 25.0] if laminar else []))

    def reference(p):
        c = p[:3] if per_angle else jnp.repeat(p[0], 3)
        o = p[3:6] if per_angle else jnp.repeat(p[1], 3)
        g2 = jax.vmap(
            lambda a, b, d: compute_g2_scaled(
                p[len(head) :], _T, _T, a, 0.012, 1e6, b, d, 0.1
            ).reshape(8, 8)
        )(_PHI, c, o)
        return jnp.where(_IX != _IY, (_OBS - g2[_IP, _IX, _IY]) / _SIGMA, 0.0)

    jac, res = np.asarray(jax.jacfwd(reference)(p)), np.asarray(reference(p))
    accum, chi2_fn = create_ooc_kernels(per_angle, 3, _PHI, _T, _T, 8, 8, 0.012, 1e6, 0.1)
    args = (p, _PHI[_IP], _T[_IX], _T[_IY], _OBS, _SIGMA)
    jtj, jtr, chi2 = accum(*args)
    np.testing.assert_allclose(jtj, jac.T @ jac, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(jtr, jac.T @ res, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose([chi2, chi2_fn(*args)], res @ res, rtol=1e-12)


def test_unequal_time_axes_are_rejected_with_the_existing_error():
    with pytest.raises(NLSQTimeAxisError, match="one time axis"):
        create_ooc_kernels(False, 1, jnp.array([0.0]), _T, _T[:5] * 1.5, 8, 5, 0.01, 1e6, 0.1)


def test_compiled_temporaries_grow_about_linearly_with_the_time_grid():
    sizes = []
    for n_t in (128, 256, 512):
        t = jnp.arange(float(n_t))
        rows = t[:32]
        kernel, _ = create_ooc_kernels(False, 1, jnp.array([0.0]), t, t, n_t, n_t, 0.01, 1e6, 1.0)
        p = jnp.array([0.3, 1.0, 1000.0, 0.9, 5.0])
        stats = (
            kernel.lower(p, jnp.zeros_like(rows), rows, rows + 1, 0.5 + jnp.zeros_like(rows), 1.0)
            .compile()
            .memory_analysis()
        )
        sizes.append(stats.temp_size_in_bytes)
    # The full-grid version quadrupled on every doubling (401136 -> 1587056 -> 6317872 bytes).
    assert sizes[1] / sizes[0] < 3.0 and sizes[2] / sizes[1] < 3.0
    assert sizes[2] < 400_000
