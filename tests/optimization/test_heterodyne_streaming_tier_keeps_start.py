"""The STREAMING tier of the heterodyne ``NLSQWrapper`` keeps its start when the cost rises.

A backend result with ``success=True`` can cost more on the configured loss than the start. Huber
residuals ``[4, 0]`` cost 7 (SSR 16); a backend result at ``[2.5, 2.5]`` costs 8 (SSR 12.5): the
sum of squares fell, the configured cost rose, and the tier must return the start. ``linear`` is
returned as the backend gave it.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.optimization.nlsq import heterodyne_adapter as ad
from xpcsjax.optimization.nlsq.heterodyne_memory import NLSQStrategy


def _stream(
    monkeypatch: pytest.MonkeyPatch,
    loss: str,
    end: tuple[float, float],
    start: tuple[float, float] = (4.0, 0.0),
    rank: Any = None,
    bound: float = 10.0,
) -> Any:
    class _Stub:
        def fit(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "x": np.array(end),
                "pcov": np.eye(2),
                "success": True,
                "message": "ok",
                "convergence_reason": "max_iter",
                "status": 0,
            }

    monkeypatch.setattr(ad, "AdaptiveHybridStreamingOptimizer", _Stub)
    monkeypatch.setattr(ad, "STREAMING_AVAILABLE", True)
    return ad.NLSQWrapper(parameter_names=["a", "b"])._call_tier(
        tier=NLSQStrategy.STREAMING,
        wrapped_fn=lambda x, a, b: jnp.stack([a, b]),  # the residual, a zero target
        xdata=np.arange(2.0),
        ydata=np.zeros(2),
        p0=np.array(start),
        lower_bounds=np.full(2, -bound),
        upper_bounds=np.full(2, bound),
        n_data=2,
        n_params=2,
        method="trf",
        loss=loss,
        rank_residual_fn=rank,
    )


def test_a_costlier_streaming_result_is_replaced_by_the_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _stream(monkeypatch, "huber", (2.5, 2.5))
    np.testing.assert_allclose(out["x"], [4.0, 0.0])
    assert out["success"] is False
    assert out["convergence_reason"] == out["failure_reason"] == "cost_raised_kept_start"
    np.testing.assert_allclose(out["fun"], [4.0, 0.0])  # the raw residual at the start


def test_a_cheaper_streaming_result_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    out = _stream(monkeypatch, "huber", (1.0, 1.0))  # cost 2 < 7
    np.testing.assert_allclose(out["x"], [1.0, 1.0])
    assert out["success"] is True


def test_linear_streaming_is_returned_as_the_backend_gave_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _stream(monkeypatch, "linear", (2.5, 2.5))
    np.testing.assert_allclose(out["x"], [2.5, 2.5])
    assert out["success"] is True


def test_the_wrapper_reports_the_restored_start_as_failed_not_budget_limited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    class _Stub:
        def fit(self, **kwargs: Any) -> dict[str, Any]:
            return {"x": np.array([2.5, 2.5]), "pcov": np.eye(2), "success": True, "status": 0}

    monkeypatch.setattr(ad, "AdaptiveHybridStreamingOptimizer", _Stub)
    monkeypatch.setattr(ad, "STREAMING_AVAILABLE", True)
    wrapper = ad.NLSQWrapper(["a", "b"], enable_recovery=False, max_retries=1)
    monkeypatch.setattr(wrapper, "_build_tier_list", lambda _s: [NLSQStrategy.STREAMING])
    result = wrapper.fit(
        lambda p: p,
        np.array([4.0, 0.0]),
        (np.full(2, -10.0), np.full(2, 10.0)),
        NLSQConfig(max_nfev=10, loss="huber"),
    )
    np.testing.assert_allclose(result.parameters, [4.0, 0.0])
    assert result.success is False
    assert result.convergence_reason == "cost_raised_kept_start"
    assert result.metadata["failure_reason"] == "cost_raised_kept_start"


def test_the_streaming_guard_ranks_by_the_data_rows_not_the_penalty_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Huber residuals ``[data, penalty]``: the start ``[0, 4]`` costs 7 in total, the backend's
    ``[2, 0]`` costs 3, but the data row alone goes from 0 to 3: the start is kept."""
    out = _stream(monkeypatch, "huber", (2.0, 0.0), start=(0.0, 4.0), rank=lambda p: p[:1])
    np.testing.assert_allclose(out["x"], [0.0, 4.0])
    assert out["success"] is False
    # without a data-only scorer the total cost decides (the premise: 7 -> 3 passes)
    kept = _stream(monkeypatch, "huber", (2.0, 0.0), start=(0.0, 4.0))
    np.testing.assert_allclose(kept["x"], [2.0, 0.0])


def test_an_attempt_whose_published_sum_of_squares_overflows_never_displaces_a_finite_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cauchy, rows ``[data, penalty]``: ``[0, 1e155]`` ranks at data cost 0 yet its published sum
    of squares overflows; ``[1, 0]`` costs 0.69. Both attempts fail; the finite one is kept."""
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    ends = iter([[1.0, 0.0], [0.0, 1e155]])

    class _Stub:
        def fit(self, **kwargs: Any) -> dict[str, Any]:
            return {"x": np.array(next(ends)), "pcov": np.eye(2), "success": False}

    monkeypatch.setattr(ad, "AdaptiveHybridStreamingOptimizer", _Stub)
    monkeypatch.setattr(ad, "STREAMING_AVAILABLE", True)
    wrapper = ad.NLSQWrapper(["a", "b"], enable_recovery=False, max_retries=2)
    monkeypatch.setattr(wrapper, "_build_tier_list", lambda _s: [NLSQStrategy.STREAMING])
    result = wrapper.fit(
        lambda p: p,
        np.array([5.0, 0.0]),
        (np.full(2, -1e200), np.full(2, 1e200)),
        NLSQConfig(max_nfev=10, loss="cauchy"),
        base_residual_fn=lambda p: p[:1],
    )
    np.testing.assert_allclose(result.parameters, [1.0, 0.0])


def test_the_streaming_guard_rejects_a_candidate_whose_full_residual_overflows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cauchy rows ``[data, penalty]``: the start ``[1, 0]`` costs 0.69 on its data row, the
    backend's ``[0, 1e155]`` costs 0 but its published sum of squares overflows: keep the start."""
    out = _stream(
        monkeypatch, "cauchy", (0.0, 1e155), start=(1.0, 0.0), rank=lambda p: p[:1], bound=1e200
    )
    np.testing.assert_allclose(out["x"], [1.0, 0.0])
    assert out["success"] is False
    assert out["failure_reason"] == "cost_raised_kept_start"
    # a finite full residual is not in the way of a cheaper data row
    kept = _stream(monkeypatch, "cauchy", (0.0, 3.0), start=(1.0, 0.0), rank=lambda p: p[:1])
    np.testing.assert_allclose(kept["x"], [0.0, 3.0])


def test_the_streaming_guard_leaves_an_ineligible_start_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A start whose full residual overflows has no cost to compare with: the result is kept."""
    out = _stream(
        monkeypatch, "cauchy", (0.0, 3.0), start=(1.0, 1e155), rank=lambda p: p[:1], bound=1e200
    )
    np.testing.assert_allclose(out["x"], [0.0, 3.0])


def test_a_restored_start_does_not_keep_the_discarded_iterates_native_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The backend's costlier result carries ``cost=inf``; the guard restores the finite start,
    and the published fit is ranked on the start (finite data cost), not marked ineligible."""
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    class _Stub:
        def fit(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "x": np.array([2.5, 2.5]),
                "pcov": np.eye(2),
                "success": True,
                "status": 0,
                "cost": float("inf"),
            }

    monkeypatch.setattr(ad, "AdaptiveHybridStreamingOptimizer", _Stub)
    monkeypatch.setattr(ad, "STREAMING_AVAILABLE", True)
    wrapper = ad.NLSQWrapper(["a", "b"], enable_recovery=False, max_retries=1)
    monkeypatch.setattr(wrapper, "_build_tier_list", lambda _s: [NLSQStrategy.STREAMING])
    result = wrapper.fit(
        lambda p: p,
        np.array([4.0, 0.0]),
        (np.full(2, -10.0), np.full(2, 10.0)),
        NLSQConfig(max_nfev=10, loss="huber"),
    )
    np.testing.assert_allclose(result.parameters, [4.0, 0.0])
    assert result.metadata.get(ad.INELIGIBLE_KEY) is not True


def test_an_accepted_projected_vector_does_not_keep_the_raw_points_native_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bounds [0, 1]: the backend returns [3, 0] with ``cost=inf``; the accepted point is the
    projection [1, 0], which costs what the start costs. Its fields are not the raw point's."""
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    class _Stub:
        def fit(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "x": np.array([3.0, 0.0]),
                "pcov": np.eye(2),
                "success": True,
                "status": 0,
                "cost": float("inf"),
            }

    monkeypatch.setattr(ad, "AdaptiveHybridStreamingOptimizer", _Stub)
    monkeypatch.setattr(ad, "STREAMING_AVAILABLE", True)
    wrapper = ad.NLSQWrapper(["a", "b"], enable_recovery=False, max_retries=1)
    monkeypatch.setattr(wrapper, "_build_tier_list", lambda _s: [NLSQStrategy.STREAMING])
    result = wrapper.fit(
        lambda p: p,
        np.array([1.0, 0.0]),
        (np.zeros(2), np.ones(2)),
        NLSQConfig(max_nfev=10, loss="huber"),
    )
    np.testing.assert_allclose(result.parameters, [1.0, 0.0])
    assert result.metadata.get(ad.INELIGIBLE_KEY) is not True
