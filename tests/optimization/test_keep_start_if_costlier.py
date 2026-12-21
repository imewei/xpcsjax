"""``keep_start_if_costlier`` stores the vector it scored: the one clipped onto the bounds."""

from __future__ import annotations

import numpy as np
import pytest

from xpcsjax.optimization.nlsq.robust_loss import host_cost
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened


def _cost(q: np.ndarray) -> float:
    return host_cost(np.asarray(q, dtype=np.float64) - 1.0, "huber")  # residual q - 1


def test_an_accepted_out_of_bounds_result_is_stored_clipped() -> None:
    """The backend's 3 costs more than the start 0, its clipped 1 costs nothing: accepted as 1."""
    result = {"x": np.array([3.0]), "success": True, "message": "ok"}
    bounds = (np.array([0.0]), np.array([1.0]))
    kept = whitened.keep_start_if_costlier(result, np.array([0.0]), bounds, lambda q: _cost(q))
    assert kept is False
    np.testing.assert_array_equal(result["x"], [1.0])
    assert result["success"] is True
    assert _cost(result["x"]) <= _cost(np.array([0.0]))


def test_an_in_bounds_accepted_result_is_unchanged() -> None:
    x = np.array([0.7])
    result = {"x": x, "success": True, "message": "ok"}
    bounds = (np.array([0.0]), np.array([1.0]))
    assert not whitened.keep_start_if_costlier(result, np.array([0.0]), bounds, _cost)
    np.testing.assert_array_equal(result["x"], [0.7])


@pytest.mark.parametrize("x", [np.array([np.nan]), np.array([-5.0])])
def test_a_rejected_result_is_the_start(x: np.ndarray) -> None:
    result = {"x": x, "success": True, "message": "ok"}
    bounds = (np.array([0.0]), np.array([1.0]))
    start = np.array([0.99])
    kept = whitened.keep_start_if_costlier(result, start, bounds, _cost)
    assert kept is (not np.isfinite(x).all() or _cost(np.clip(x, *bounds)) > _cost(start))
