"""Interpolation diagonal correction reads the upper triangle only (audit round 3)."""

from __future__ import annotations

import numpy as np

from xpcsjax.core.diagonal_correction import apply_diagonal_correction


def test_interpolation_uses_upper_triangle_only() -> None:
    c2 = np.zeros((4, 4))
    c2[0, 1], c2[1, 2], c2[2, 3] = 1.0, 3.0, 5.0  # upper off-diagonal
    c2[1, 0], c2[2, 1], c2[3, 2] = 100.0, 100.0, 100.0  # lower: must be ignored
    out = apply_diagonal_correction(c2, method="interpolation", backend="numpy")
    assert out[1, 1] == np.mean([c2[0, 1], c2[1, 2]])
    assert out[2, 2] == np.mean([c2[1, 2], c2[2, 3]])


def test_interpolation_symmetric_unchanged() -> None:
    c2 = np.array([[5.0, 1.2, 1.0], [1.2, 5.0, 1.4], [1.0, 1.4, 5.0]])
    out = apply_diagonal_correction(c2, method="interpolation", backend="numpy")
    assert out[1, 1] == np.mean([1.2, 1.4])
