"""phi_range normalization (F31) and null frame_filtering.stride (F32)."""

from __future__ import annotations

import numpy as np

from xpcsjax.data.filtering_utils import XPCSDataFilter


def _select(filtering: dict, phi: list[float]) -> np.ndarray:
    cfg = {"data_filtering": {"enabled": True, **filtering}}
    q = np.full(len(phi), 0.01)
    return XPCSDataFilter(cfg).apply_filtering(q, np.asarray(phi)).selected_indices


def test_raw_angle_350_matches_symmetric_window() -> None:
    idx = _select({"phi_range": {"min": -10, "max": 10}}, [350.0, 0.0, 90.0, 190.0])
    assert sorted(idx.tolist()) == [0, 1]


def test_unnormalized_bound_is_wrapped() -> None:
    # 190 wraps to -170, so [170, 190] is the wrapped window around +-180.
    idx = _select({"phi_range": {"min": 170, "max": 190}}, [175.0, -175.0, 0.0, 90.0])
    assert sorted(idx.tolist()) == [0, 1]


def test_normalized_inputs_unchanged() -> None:
    idx = _select({"phi_range": {"min": 85, "max": 95}}, [90.0, 0.0, -90.0])
    assert idx.tolist() == [0]


def test_null_stride_keeps_other_filters() -> None:
    idx = _select(
        {"frame_filtering": {"stride": None}, "phi_range": {"min": 85, "max": 95}},
        [90.0, 0.0, -90.0],
    )
    assert idx.tolist() == [0]


def test_one_sided_min_bound_compares_raw_angles() -> None:
    # A one-sided bound has no wrap direction: min=350 keeps raw angles >= 350 only.
    idx = _select({"phi_range": {"min": 350}}, [0.0, 270.0, 350.0])
    assert sorted(idx.tolist()) == [2]


def test_one_sided_max_bound_compares_raw_angles() -> None:
    idx = _select({"phi_range": {"max": 270}}, [0.0, 270.0, 350.0])
    assert sorted(idx.tolist()) == [0, 1]
