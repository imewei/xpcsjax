"""``StreamingExecutor`` keeps its start when a robust solve raises the configured cost.

Huber residuals ``[4, 0]`` cost 7 (SSR 16); a backend result at ``[2.5, 2.5]`` costs 8 (SSR 12.5):
the sum of squares fell, the configured cost rose, so the start is returned, not converged.
``linear`` returns the backend's result as before.
"""

from __future__ import annotations

import logging
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.optimization.nlsq.strategies import executors as executors_module
from xpcsjax.optimization.nlsq.strategies.executors import StreamingExecutor

LOG = logging.getLogger("streaming_executor_keeps_start")


class _Residual:
    def jax_residual(self, p: Any) -> Any:
        return jnp.asarray(p)  # two rows, the parameters themselves


def _run(monkeypatch: pytest.MonkeyPatch, loss: str, end: tuple[float, float], bounds: Any = None):
    class _Stub:
        def __init__(self, config: Any = None) -> None:
            pass

        def fit(self, **kwargs: Any) -> dict[str, Any]:
            return {"x": np.array(end), "pcov": np.eye(2), "success": True}

    monkeypatch.setattr(executors_module, "AdaptiveHybridStreamingOptimizer", _Stub)
    return StreamingExecutor().execute(
        _Residual(), np.arange(2.0), np.zeros(2), np.array([4.0, 0.0]), bounds, loss, 1.0, LOG
    )


def test_a_costlier_robust_result_is_replaced_by_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _run(monkeypatch, "huber", (2.5, 2.5))
    np.testing.assert_allclose(res.popt, [4.0, 0.0])
    assert res.convergence_status == "failed"
    assert res.info["success"] is False
    assert res.info["failure_reason"] == "cost_raised_kept_start"


def test_a_cheaper_robust_result_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _run(monkeypatch, "huber", (1.0, 1.0))
    np.testing.assert_allclose(res.popt, [1.0, 1.0])
    assert res.convergence_status == "converged"


def test_the_start_is_scored_inside_the_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    bounds = (np.full(2, -3.0), np.full(2, 3.0))  # the start (4, 0) is projected to (3, 0)
    res = _run(monkeypatch, "huber", (2.5, 2.5), bounds)
    np.testing.assert_allclose(res.popt, [3.0, 0.0])
    assert res.convergence_status == "failed"


def test_linear_is_returned_as_the_backend_gave_it(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _run(monkeypatch, "linear", (2.5, 2.5))
    np.testing.assert_allclose(res.popt, [2.5, 2.5])
    assert res.convergence_status == "converged"


def _generic(monkeypatch: pytest.MonkeyPatch, loss: str, end: tuple[float, float]):
    """The generic fallback-chain streaming fit, with the same stub backend."""
    from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs

    class _Stub:
        def __init__(self, config: Any = None) -> None:
            pass

        def fit(self, **kwargs: Any) -> dict[str, Any]:
            diag = {"gauss_newton_diagnostics": {"final_cost": 3.0}}
            return {
                "x": np.array(end),
                "pcov": np.eye(2),
                "success": True,
                "streaming_diagnostics": diag,
            }

    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _Stub)
    return hs.fit_with_hybrid_streaming_optimizer(
        _Residual(), np.arange(2.0), np.zeros(2), np.array([4.0, 0.0]), None, LOG, loss=loss
    )


def test_the_generic_streaming_fit_keeps_its_start_when_the_cost_rises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    popt, _, info = _generic(monkeypatch, "huber", (2.5, 2.5))
    np.testing.assert_allclose(popt, [4.0, 0.0])
    assert info["success"] is False
    assert info["failure_reason"] == "cost_raised_kept_start"
    assert info["sigma_sq"] is None  # the discarded iterate's final cost is not the start's
    popt, _, info = _generic(monkeypatch, "huber", (1.0, 1.0))
    np.testing.assert_allclose(popt, [1.0, 1.0])
    assert info["success"] is True
    assert info["sigma_sq"] == 3.0


def test_the_generic_streaming_fit_is_unchanged_under_linear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    popt, _, info = _generic(monkeypatch, "linear", (2.5, 2.5))
    np.testing.assert_allclose(popt, [2.5, 2.5])
    assert info["success"] is True
