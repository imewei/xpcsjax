"""Regression tests for #156: HomodyneModel.compute_c2 must reject non-scalar contrast/offset."""

from __future__ import annotations

import numpy as np
import pytest

from tests._instrument import fill_instrument_settings
from xpcsjax.core.homodyne_model import HomodyneModel
from xpcsjax.core.jax_backend import jnp


def _model(end_frame: int = 6) -> HomodyneModel:
    cfg = fill_instrument_settings(
        {"analysis_mode": "static_isotropic"}, q=0.01, end_frame=end_frame
    )
    return HomodyneModel(cfg)


PARAMS = np.array([1e3, 0.0, 10.0])


def test_compute_c2_rejects_per_angle_contrast_when_n_phi_equals_n_time():
    """Exact #156 reproducer: 6 angles x 6 time points with per-angle contrast array."""
    model = _model(end_frame=6)
    phi_angles = np.linspace(0.0, 150.0, 6)
    contrasts = np.linspace(0.1, 0.6, 6)

    with pytest.raises(ValueError, match=r"contrast.*compute_c2_single_angle"):
        model.compute_c2(PARAMS, phi_angles, contrast=contrasts, offset=1.0)


def test_compute_c2_rejects_per_angle_offset_when_n_phi_equals_n_time():
    model = _model(end_frame=6)
    phi_angles = np.linspace(0.0, 150.0, 6)
    offsets = np.linspace(0.8, 1.3, 6)

    with pytest.raises(ValueError, match=r"offset.*compute_c2_single_angle"):
        model.compute_c2(PARAMS, phi_angles, contrast=0.5, offset=offsets)


@pytest.mark.parametrize(
    "bad_value",
    [
        [0.1, 0.2],
        np.array([0.5]),
        jnp.array([0.1, 0.2]),
        np.ones((2, 2)),
    ],
)
def test_compute_c2_rejects_non_scalar_sequences_and_arrays(bad_value):
    model = _model(end_frame=6)
    phi_angles = np.array([0.0, 45.0])

    with pytest.raises(ValueError, match="compute_c2_single_angle"):
        model.compute_c2(PARAMS, phi_angles, contrast=bad_value, offset=1.0)
    with pytest.raises(ValueError, match="compute_c2_single_angle"):
        model.compute_c2(PARAMS, phi_angles, contrast=0.5, offset=bad_value)


def test_compute_c2_single_angle_rejects_non_scalar_contrast_and_offset():
    model = _model(end_frame=6)

    with pytest.raises(ValueError, match=r"contrast.*compute_c2_single_angle"):
        model.compute_c2_single_angle(PARAMS, 0.0, contrast=np.array([0.5]), offset=1.0)
    with pytest.raises(ValueError, match=r"offset.*compute_c2_single_angle"):
        model.compute_c2_single_angle(PARAMS, 0.0, contrast=0.5, offset=np.array([1.0]))


@pytest.mark.parametrize(
    ("contrast", "offset"),
    [
        (0.5, 1),
        (np.float64(0.5), np.float32(1.0)),
        (np.array(0.5), np.array(1.0)),
        (jnp.array(0.5), jnp.float64(1.0)),
    ],
)
def test_compute_c2_accepts_zero_d_arrays_and_numpy_jax_scalars(contrast, offset):
    model = _model(end_frame=6)
    phi_angles = np.array([0.0, 45.0])
    expected = model.compute_c2(PARAMS, phi_angles, contrast=0.5, offset=1.0)

    got = model.compute_c2(PARAMS, phi_angles, contrast=contrast, offset=offset)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
