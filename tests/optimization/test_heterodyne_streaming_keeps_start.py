"""A plain (non-layer-2) robust heterodyne streaming solve keeps its start when it costs more.

The backend's ``success`` flag says nothing about the configured loss: a finite, in-bounds vector
that costs more than the start is replaced by the start and reported failed, in every per-angle
mode, with and without a (uniform) sigma. ``linear`` is not guarded.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.optimization.test_heterodyne_hybrid_streaming import _make_synthetic_heterodyne
from xpcsjax.optimization.nlsq.heterodyne_stratified_data import build_heterodyne_stratified_data
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as hs


def _run(
    loss: str,
    mode: str,
    sigma: float | None,
    monkeypatch: pytest.MonkeyPatch,
    reason: str | None = None,
    built: list[Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    model, c2, phi = _make_synthetic_heterodyne(n_phi=3, n_t=6)
    c2 = c2 + np.random.default_rng(20261220).normal(
        0.0, 1e-3 if sigma is None else sigma, c2.shape
    )
    weights = np.ones_like(c2) if sigma is None else np.full_like(c2, 1.0 / sigma**2)
    strat = build_heterodyne_stratified_data(model, c2, phi, weights=weights)
    lo, hi = model.param_manager.get_bounds()
    names = list(model.param_manager.varying_names)
    start = np.asarray(model.param_manager.get_initial_values(), dtype=np.float64)
    seen: dict[str, np.ndarray] = {}

    def worse(self: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        p0 = np.asarray(kwargs["p0"], dtype=np.float64)
        seen["p0"] = p0
        # The data were generated at the start, so a step away from it costs more.
        x = np.clip(p0 + 0.3 * np.abs(p0) + 0.3, *kwargs["bounds"])
        out = {"x": x, "pcov": np.eye(p0.size), "success": True, "message": "ok"}
        if reason is not None:
            out.update(success=False, convergence_reason=reason)
        return out

    monkeypatch.setattr(hs.AdaptiveHybridStreamingOptimizer, "fit", worse)
    popt, pcov, info = hs.fit_with_stratified_hybrid_streaming_heterodyne(
        stratified_data=strat,
        model=model,
        physical_param_names=names,
        initial_params=start,
        bounds=(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)),
        hybrid_config={"warmup_iterations": 1, "gauss_newton_max_iterations": 1, "verbose": 0},
        anti_degeneracy_config={
            "per_angle_mode": mode,
            "hierarchical": {"enable": False},
            "regularization": {"enable": False},
        },
        loss=loss,
    )
    if built is not None:
        from xpcsjax.optimization.nlsq.heterodyne_result_builder import (
            build_hybrid_streaming_result,
        )

        built.append(
            build_hybrid_streaming_result(
                model=model, popt=popt, pcov=pcov, info=info, phi_angles=phi
            )
        )
    return np.asarray(popt), info, seen["p0"]


@pytest.mark.parametrize("sigma", [None, 0.05], ids=["no_sigma", "sigma"])
@pytest.mark.parametrize("mode", ["constant", "averaged", "individual"])
def test_plain_robust_streaming_keeps_the_start_when_the_solver_raises_the_cost(
    monkeypatch: pytest.MonkeyPatch, mode: str, sigma: float | None
) -> None:
    popt, info, p0 = _run("huber", mode, sigma, monkeypatch)
    assert info["solve_applied_loss"] is True
    assert info["success"] is False
    assert "kept the start" in info["message"]
    np.testing.assert_allclose(popt, p0)


def test_plain_linear_streaming_is_not_guarded(monkeypatch: pytest.MonkeyPatch) -> None:
    popt, info, p0 = _run("linear", "averaged", None, monkeypatch)
    assert info["success"] is True
    assert not np.allclose(popt, p0)


@pytest.mark.parametrize("reason", ["max_iter", "Maximum function evaluations reached"])
def test_a_rejected_result_does_not_keep_the_backends_budget_stop_label(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """The backend stopped on its budget at a costlier point; the start that replaces it was not
    graded as a budget-limited fit: the guard's own reason wins."""
    built: list[Any] = []
    _run("huber", "averaged", None, monkeypatch, reason=reason, built=built)
    (result,) = built
    assert result.convergence_status == "failed"
    assert result.quality_flag == "poor"
    assert result.nlsq_diagnostics.get("failure_reason") == "cost_raised_kept_start"
