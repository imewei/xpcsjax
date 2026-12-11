"""``phi0`` is not identifiable from one angle: the root cause of the C045 rank deficit.

The heterodyne phase is ``q * cos(phi + phi0) * (v0 * I(t1, t2) + v_offset * dt)``. With one
``phi`` the cosine is a constant, so ``phi0`` only rescales ``v0`` and ``v_offset``: its
Jacobian column is a linear combination of theirs. A second angle breaks that.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import xpcsjax  # noqa: F401  (sets JAX_ENABLE_X64 before jax computes anything)
from xpcsjax.core.heterodyne_jax_backend import compute_c2_heterodyne
from xpcsjax.optimization.nlsq.covariance import rank_deficient_covariance, unidentified_names

_NAMES = [
    "D0_ref", "alpha_ref", "D_offset_ref", "D0_sample", "alpha_sample", "D_offset_sample",
    "v0", "beta", "v_offset", "f0", "f1", "f2", "f3", "phi0",
]  # fmt: skip
# f1 != 0 keeps f2 alive; D0_sample is moderate so the cross term is not underflowed
_X = np.array([100.0, 0.8, 10.0, 80.0, 0.7, 5.0, 3.0, 0.5, 2.0, 0.6, -0.05, 1.0, 0.2, 7.0])


def _jacobian(phis: list[float]) -> np.ndarray:
    t = jnp.arange(12) * 0.5
    keep = ~np.eye(12, dtype=bool)
    rows = []
    for phi in phis:
        f = lambda x, phi=phi: compute_c2_heterodyne(x, t, 0.01, 0.5, phi)[keep]  # noqa: E731
        rows.append(np.asarray(jax.jacfwd(f)(jnp.asarray(_X))))
    return np.vstack(rows)


def _rank(J: np.ndarray) -> int:
    norm = np.linalg.norm(J, axis=0)
    s = np.linalg.svd(J / norm, compute_uv=False)
    return int(np.sum(s > np.finfo(float).eps * max(J.shape) * s[0]))


def _unidentified(J: np.ndarray) -> list[str]:
    pcov = rank_deficient_covariance(J, cost=1.0, n_data=len(J), pair=None)
    assert pcov is not None
    return unidentified_names(pcov, _NAMES)


def test_one_angle_leaves_phi0_with_the_velocity_parameters_in_the_null_space() -> None:
    J = _jacobian([5.0])
    assert _rank(J) == len(_NAMES) - 2  # f0/f2 and phi0/v0/v_offset
    assert set(_unidentified(J)) == {"f0", "f2", "phi0", "v0", "v_offset"}


def test_a_second_angle_makes_phi0_identifiable() -> None:
    J = _jacobian([5.0, 40.0])
    assert _rank(J) == len(_NAMES) - 1  # only f0/f2 is left
    assert _unidentified(J) == ["f0", "f2"]


def test_phi0_column_is_a_combination_of_the_velocity_columns_for_one_angle() -> None:
    J = _jacobian([5.0])
    i = _NAMES.index
    phi0, v0, v_offset = _X[i("phi0")], _X[i("v0")], _X[i("v_offset")]
    predicted = (
        -np.tan(np.deg2rad(5.0 + phi0))
        * np.deg2rad(1.0)
        * (v0 * J[:, i("v0")] + v_offset * J[:, i("v_offset")])
    )
    np.testing.assert_allclose(J[:, i("phi0")], predicted, rtol=1e-8, atol=1e-12 * np.abs(J).max())
