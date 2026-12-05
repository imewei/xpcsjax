"""+/-180 deg seam handling and integer-dtype normalization (audit A01, A02)."""

from __future__ import annotations

import numpy as np
import pytest

from xpcsjax.data.angle_filtering import (
    angle_in_range,
    angle_mask_in_range,
    apply_angle_filtering_for_optimization,
    normalize_angle_to_symmetric_range,
)
from xpcsjax.data.phi_filtering import PhiAngleFilter, filter_phi_angles_jax


def _filter(phi, lo, hi):
    # Every case keeps a proper subset (the 0-degree row is always dropped) and at least one
    # row that matches without the seam rule, so the "no match -> keep all" fallback cannot
    # mask a miss.
    data = {"phi_angles_list": np.array(phi, dtype=float), "c2_exp": np.zeros((len(phi), 2, 2))}
    cfg = {"phi_filtering": {"enabled": True, "target_ranges": [{"min_angle": lo, "max_angle": hi}]}}
    return apply_angle_filtering_for_optimization(data, cfg)["phi_angles_list"].tolist()


@pytest.mark.parametrize(
    ("phi", "lo", "hi", "expected"),
    [
        ([175.0, -180.0, 0.0], 170.0, 180.0, [175.0, -180.0]),  # closed top endpoint
        ([-175.0, 180.0, 0.0], -180.0, -170.0, [-175.0, 180.0]),  # mirrored
        ([175.0, -180.0, 0.0], 170.0, -170.0, [175.0, -180.0]),  # wrapped range, already worked
        ([-180.0, 180.0, 0.0], 170.0, 180.0, [-180.0, 180.0]),  # both representations
    ],
)
def test_range_endpoint_at_seam_keeps_both_180_representations(phi, lo, hi, expected):
    assert _filter(phi, lo, hi) == expected


def test_seam_angle_outside_range_is_still_dropped():
    # +/-180 must not leak into a range that excludes the seam.
    assert _filter([90.0, -180.0, 88.0], 85.0, 95.0) == [90.0, 88.0]
    assert angle_in_range(-180.0, 85.0, 95.0) is False


def test_legacy_phi_filter_vectorized_path_honours_the_seam():
    flt = PhiAngleFilter()
    phi = np.array([175.0, -180.0, 0.0])
    indices, angles = flt.filter_angles_for_optimization(phi, target_ranges=[(170.0, 180.0)])
    assert list(indices) == [0, 1]
    assert angles.tolist() == [175.0, -180.0]


def test_integer_dtypes_normalize_like_floats():
    for dtype in (np.uint16, np.uint32, np.uint64, np.int16, np.int64):
        raw = np.array([0, 180, 210, 359, 360], dtype=dtype)
        out = normalize_angle_to_symmetric_range(raw)
        assert out.tolist() == [0, 180, -150, -1, 0], dtype


def test_large_unsigned_input_keeps_exact_modulo():
    big = np.array([2**63 + 359, 2**64 - 1], dtype=np.uint64)
    out = normalize_angle_to_symmetric_range(big)
    expected = [((int(v) % 360) - 360) if (int(v) % 360) > 180 else int(v) % 360 for v in big]
    assert out.tolist() == expected


def test_narrow_integer_dtypes_normalize_without_overflow():
    assert normalize_angle_to_symmetric_range(np.array([0, 180, 210, 255], dtype=np.uint8)).tolist() == [0, 180, -150, -105]
    assert normalize_angle_to_symmetric_range(np.array([-128, -1, 127], dtype=np.int8)).tolist() == [-128, -1, 127]


def test_jax_helper_and_numpy_mask_honour_the_seam():
    idx, angles = filter_phi_angles_jax([175.0, -180.0, 0.0], [(170.0, 180.0)])
    assert np.asarray(idx).tolist() == [0, 1]
    assert np.asarray(angles).tolist() == [175.0, -180.0]
    idx, _ = filter_phi_angles_jax([-175.0, 180.0, 0.0], [(-180.0, -170.0)])
    assert np.asarray(idx).tolist() == [0, 1]
    mask = angle_mask_in_range(np.array([-180.0, 180.0, 0.0, 179.0]), 170.0, 180.0)
    assert mask.tolist() == [True, True, False, True]
    # wrapped windows hold both endpoints already
    assert angle_mask_in_range(np.array([-180.0, 180.0, 0.0]), 170.0, -170.0).tolist() == [True, True, False]


def test_xpcs_data_filter_phi_range_honours_the_seam():
    from xpcsjax.data.filtering_utils import XPCSDataFilter

    dq = np.full(3, 0.005)
    dphi = np.array([175.0, -180.0, 0.0])
    cfg = {"data_filtering": {"enabled": True, "phi_range": {"min": 170.0, "max": 180.0}}}
    res = XPCSDataFilter(cfg).apply_filtering(dq, dphi)
    assert np.asarray(res.selected_indices).tolist() == [0, 1]
