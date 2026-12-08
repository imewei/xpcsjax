"""The laminar_flow shear factor is ``[sin x / x]**2`` in c2, on every route.

``x = q * h * cos(phi0 - phi) * Gamma / 2`` with ``Gamma`` the accumulated strain
(He et al. 2024, Eq. 13; He et al. 2025, Eq. 1). Expected values come from this
NumPy closed form only, never from another xpcsjax function: comparing one kernel
with another is how a wrong shear factor went unnoticed.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import xpcsjax  # noqa: F401  (sets JAX x64 before JAX import)
from tests.optimization import _hybrid_streaming_fixtures as small
from xpcsjax.core import jax_backend, physics_nlsq
from xpcsjax.core.homodyne_model import HomodyneModel
from xpcsjax.optimization.nlsq.parameter_utils import compute_consistent_per_angle_init
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs

Q, GAP, DT = 0.0237, 2_000_000.0, 0.1
D0, RATE, PHI0 = 100.0, 2.0e-4, 10.0
CONTRAST, OFFSET = 0.3, 1.0
# Constant diffusion and shear rate, so both time integrals are exact.
PARAMS = np.array([D0, 0.0, 0.0, RATE, 0.0, 0.0, PHI0])
T = np.arange(20) * DT
# Along the flow, oblique, and perpendicular to it (no shear dephasing).
PHI = np.array([10.0, 55.0, 100.0])
# The kernels smooth |Gamma| near zero, so agreement is not exact to 1e-10.
ATOL = 1e-5


def _expected_c2(phi, t1, t2):
    lag = np.abs(np.asarray(t2) - np.asarray(t1))
    x = 0.5 * Q * GAP * np.cos(np.deg2rad(PHI0 - np.asarray(phi))) * RATE * lag
    shear = np.sinc(x / np.pi) ** 2  # np.sinc(u) = sin(pi u)/(pi u)
    return OFFSET + CONTRAST * np.exp(-(Q**2) * D0 * lag) * shear


def _grid():
    phi, t1, t2 = np.meshgrid(PHI, T, T, indexing="ij")
    return phi, t1, t2, t1 != t2


def test_grid_reaches_the_second_lobe():
    """The grid must cross the first null, or a clipped lobe would go unseen."""
    x_max = 0.5 * Q * GAP * RATE * T[-1]
    assert np.pi < 2 * np.pi < x_max


@pytest.mark.parametrize("kernel", [jax_backend, physics_nlsq], ids=["jax_backend", "nlsq"])
def test_meshgrid_kernels(kernel):
    got = kernel.compute_g2_scaled(
        jnp.asarray(PARAMS),
        jnp.asarray(T),
        jnp.asarray(T),
        jnp.asarray(PHI),
        Q,
        GAP,
        CONTRAST,
        OFFSET,
        DT,
    )
    phi, t1, t2, off = _grid()
    np.testing.assert_allclose(np.asarray(got)[off], _expected_c2(phi, t1, t2)[off], atol=ATOL)


def test_elementwise_core():
    phi, t1, t2, off = _grid()
    g1 = jax_backend._compute_g1_total_core(
        jnp.asarray(PARAMS),
        jnp.asarray(t1[off]),
        jnp.asarray(t2[off]),
        jnp.asarray(phi[off]),
        0.5 * Q**2 * DT,
        0.5 / np.pi * Q * GAP * DT,
        DT,
        time_grid=jnp.asarray(T),
    )
    got = OFFSET + CONTRAST * np.asarray(g1) ** 2
    np.testing.assert_allclose(got, _expected_c2(phi[off], t1[off], t2[off]), atol=ATOL)


def test_homodyne_model():
    model = HomodyneModel(
        {
            "analyzer_parameters": {
                "dt": DT,
                "start_frame": 1,
                "end_frame": len(T),
                "frame_step": 1,
                "time_unit": "seconds",
                "scattering": {"wavevector_q": Q},
                "geometry": {"stator_rotor_gap": GAP},
            },
            "analysis_mode": "laminar_flow",
        }
    )
    got = np.asarray(model.compute_c2(PARAMS, PHI, contrast=CONTRAST, offset=OFFSET))
    phi, t1, t2, off = _grid()
    np.testing.assert_allclose(got[off], _expected_c2(phi, t1, t2)[off], atol=ATOL)


def _closed_form_dataset():
    phi, t1, t2, off = _grid()
    data = small._FakeStratifiedData(
        phi[off], t1[off], t2[off], _expected_c2(phi[off], t1[off], t2[off])
    )
    data.q, data.L, data.dt = Q, GAP, DT
    return data


def test_per_angle_scaling_estimate():
    """Closed-form data at the true physics must return the true contrast and offset."""
    contrast, offset = compute_consistent_per_angle_init(
        _closed_form_dataset(),
        PARAMS,
        small._PHYSICAL_NAMES,
        default_contrast=0.7,
        default_offset=1.2,
    )
    np.testing.assert_allclose(contrast, CONTRAST, atol=ATOL)
    np.testing.assert_allclose(offset, OFFSET, atol=ATOL)


def test_hybrid_streaming_model(monkeypatch):
    """The streaming path builds its own model function; evaluate the one it hands over."""
    seen = {}

    class Capture(small._CapturingOptimizer):
        def fit(self, **kwargs):
            seen.update(kwargs)
            return super().fit(**kwargs)

    monkeypatch.setattr(hs, "HYBRID_STREAMING_AVAILABLE", True)
    monkeypatch.setattr(hs, "HybridStreamingConfig", lambda **kw: kw)
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", Capture)
    n_phi = len(PHI)
    truth = np.concatenate([np.full(n_phi, CONTRAST), np.full(n_phi, OFFSET), PARAMS])
    lower, upper = small._constant_mode_initial_and_bounds(n_phi)[1]
    upper = upper.copy()
    upper[2 * n_phi] = 1e6
    hs.fit_with_stratified_hybrid_streaming(
        stratified_data=_closed_form_dataset(),
        per_angle_scaling=True,
        physical_param_names=small._PHYSICAL_NAMES,
        initial_params=truth,
        bounds=(np.minimum(lower, truth), np.maximum(upper, truth)),
        logger=small._NullLogger(),
        hybrid_config={},
        anti_degeneracy_config={
            "per_angle_mode": "individual",
            "hierarchical": {"enable": False},
            "regularization": {"enable": False},
        },
    )
    x, y = seen["data_source"]
    got = np.asarray(seen["func"](jnp.asarray(x), *jnp.asarray(truth)))
    off = np.asarray(x)[:, 1] != np.asarray(x)[:, 2]
    np.testing.assert_allclose(got[off], np.asarray(y)[off], atol=ATOL)
