"""A robust streaming fit with a non-finite sum of squares is not reported converged.

Two finite 1e154 residuals keep a bounded loss (arctan) finite while the sum of squares
overflows; the solver's own success flag says nothing about that. Covers ``StreamingExecutor``
and the generic hybrid streaming fit (and the fallback chain's tier that calls it).
"""

from __future__ import annotations

import logging
import time
from typing import Any, ClassVar

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.optimization.nlsq.config import NLSQConfig
from xpcsjax.optimization.nlsq.fallback_chain import (
    OptimizationStrategy,
    execute_optimization_with_fallback,
)
from xpcsjax.optimization.nlsq.strategies import executors as executors_module
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs
from xpcsjax.optimization.nlsq.strategies.executors import StreamingExecutor
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

LOG = logging.getLogger("streaming_tiers_nonfinite")


class _Recorder:
    calls: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, config: Any = None) -> None:
        self.config = config

    def fit(self, **kwargs: Any) -> dict[str, Any]:
        type(self).calls.append(kwargs)
        return {"x": np.asarray(kwargs["p0"], dtype=float), "success": True}


class _Huge:
    """A stratified-style residual: two 1e154 rows, the rest small."""

    def jax_residual(self, p: Any) -> Any:
        return jnp.asarray([1e154, -1e154] + [0.1] * 8) * p[0]


def _huge_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.arange(10.0), np.zeros(10), np.array([1.0])


def test_streaming_executor_nonfinite_ssr_is_not_converged(monkeypatch: pytest.MonkeyPatch) -> None:
    _Recorder.calls = []
    monkeypatch.setattr(executors_module, "AdaptiveHybridStreamingOptimizer", _Recorder)
    x, y, p0 = _huge_inputs()
    result = StreamingExecutor().execute(_Huge(), x, y, p0, None, "arctan", 1.0, LOG)
    assert result.convergence_status == "failed"
    assert not result.info["success"]
    assert "non-finite" in result.info["failure_reason"]


def test_generic_hybrid_fit_nonfinite_ssr_is_not_success(monkeypatch: pytest.MonkeyPatch) -> None:
    _Recorder.calls = []
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _Recorder)
    x, y, p0 = _huge_inputs()
    _, _, info = hs.fit_with_hybrid_streaming_optimizer(_Huge(), x, y, p0, None, LOG, loss="arctan")
    assert info["success"] is False
    assert "non-finite" in info["failure_reason"]


def test_generic_streaming_tier_escalates_on_nonfinite_ssr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Recorder.calls = []
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _Recorder)
    x, y, p0 = _huge_inputs()
    escalated: list[str] = []

    def recovery(**kwargs: Any) -> Any:
        escalated.append(kwargs["strategy"].value)
        return p0 + 0.5, np.eye(1), {}, [], "converged"

    wrapper = NLSQWrapper(enable_recovery=True)
    _, _, info, _, status = execute_optimization_with_fallback(
        strategy=OptimizationStrategy.STREAMING,
        wrapped_residual_fn=_Huge(),
        xdata=x,
        ydata=y,
        validated_params=p0,
        nlsq_bounds=None,
        loss_name="arctan",
        x_scale_value=1.0,
        config=NLSQConfig(),
        start_time=time.time(),
        log=LOG,
        enable_recovery=True,
        execute_with_recovery_fn=recovery,
        fit_with_hybrid_streaming_fn=wrapper._fit_with_hybrid_streaming_optimizer,
        streaming_available=True,
        curve_fit_fn=None,
        curve_fit_large_fn=None,
    )
    assert escalated  # the streaming result was not accepted
    assert status == "converged"


class _UnusedInf:
    """Residual of the first parameter only: the second one never reaches it."""

    def jax_residual(self, p: Any) -> Any:
        return jnp.full(10, 0.1) * p[0]


class _InfParamRecorder(_Recorder):
    """A backend that reports success with an infinite, unused parameter."""

    def fit(self, **kwargs: Any) -> dict[str, Any]:
        type(self).calls.append(kwargs)
        return {"x": np.array([1.0, np.inf]), "success": True}


def _unused_inf_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.arange(10.0), np.zeros(10), np.array([1.0, 1.0])


def test_streaming_executor_rejects_a_nonfinite_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(executors_module, "AdaptiveHybridStreamingOptimizer", _InfParamRecorder)
    x, y, p0 = _unused_inf_inputs()
    result = StreamingExecutor().execute(_UnusedInf(), x, y, p0, None, "huber", 1.0, LOG)
    assert result.convergence_status == "failed"
    assert not result.info["success"]
    assert "non-finite" in result.info["failure_reason"]


def test_generic_hybrid_fit_rejects_a_nonfinite_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _InfParamRecorder)
    x, y, p0 = _unused_inf_inputs()
    _, _, info = hs.fit_with_hybrid_streaming_optimizer(
        _UnusedInf(), x, y, p0, None, LOG, loss="huber"
    )
    assert info["success"] is False
    assert "non-finite" in info["failure_reason"]


def test_linear_is_not_checked_for_a_nonfinite_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    """As on main: ``linear`` runs no such check on either route."""
    monkeypatch.setattr(executors_module, "AdaptiveHybridStreamingOptimizer", _InfParamRecorder)
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _InfParamRecorder)
    x, y, p0 = _unused_inf_inputs()
    result = StreamingExecutor().execute(_UnusedInf(), x, y, p0, None, "linear", 1.0, LOG)
    assert "failure_reason" not in result.info
    _, _, info = hs.fit_with_hybrid_streaming_optimizer(_UnusedInf(), x, y, p0, None, LOG)
    assert "failure_reason" not in info
