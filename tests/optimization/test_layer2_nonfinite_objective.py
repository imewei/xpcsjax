"""A robust layer-2 result whose full objective is not finite is not a fit.

The descent guard compares the result with the start and acts only when the start's objective is
finite. A non-finite penalty (the adaptive-regularization term) at the start and at the result
slips past it, and the solver's own success flag says nothing about that. The retained point's
objective is validated on its own: non-finite means ``success=False`` with a failure reason.
``linear`` keeps its behaviour.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest

from tests.optimization import _hybrid_streaming_fixtures as _small
from tests.optimization import test_layer2_chunked_heterodyne as _het
from tests.optimization.test_streaming_time_axes import _LOWER, _PHYSICS, _UPPER
from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer, HierarchicalResult
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as het
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hom


def _nan_objective(real: type) -> type:
    class Objective(real):  # type: ignore[valid-type, misc]
        def value_and_grad(self, params: Any, aux: Any = None) -> Any:
            _, grad = super().value_and_grad(params, aux)
            return float("nan"), grad  # the penalty is not finite at every point

    return Objective


def _solver_at_start(self: Any, **kwargs: Any) -> HierarchicalResult:
    p0 = np.asarray(kwargs["p0"], dtype=np.float64)
    return HierarchicalResult(x=p0, fun=float("nan"), success=True, n_outer_iterations=1)


def _heterodyne(monkeypatch: pytest.MonkeyPatch, loss: str) -> dict[str, Any]:
    model, strat = _het._dataset()
    lo, hi = model.param_manager.get_bounds()
    monkeypatch.setattr(HierarchicalOptimizer, "fit", _solver_at_start)
    monkeypatch.setattr(het, "ChunkedObjective", _nan_objective(het.ChunkedObjective))
    _, _, info = het.fit_with_stratified_hybrid_streaming_heterodyne(
        stratified_data=strat,
        model=model,
        physical_param_names=list(model.param_manager.varying_names),
        initial_params=np.asarray(model.param_manager.get_initial_values(), dtype=np.float64),
        bounds=(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)),
        hybrid_config={"warmup_iterations": 5, "max_warmup_iterations": 10, "verbose": 0},
        anti_degeneracy_config={
            "per_angle_mode": "individual",
            "hierarchical": _het._HIERARCHICAL,
            "regularization": {"enable": False},
        },
        loss=loss,
    )
    return info


def _homodyne(monkeypatch: pytest.MonkeyPatch, loss: str) -> dict[str, Any]:
    data, n_phi = _small._laminar_dataset()
    monkeypatch.setattr(HierarchicalOptimizer, "fit", _solver_at_start)
    monkeypatch.setattr(hom, "ChunkedObjective", _nan_objective(hom.ChunkedObjective))
    _, _, info = hom.fit_with_stratified_hybrid_streaming(
        stratified_data=data,
        per_angle_scaling=True,
        physical_param_names=_small._PHYSICAL_NAMES,
        initial_params=np.concatenate([np.full(n_phi, 0.3), np.full(n_phi, 1.0), _PHYSICS]),
        bounds=(
            np.concatenate([np.zeros(n_phi), np.full(n_phi, 0.5), _LOWER]),
            np.concatenate([np.ones(n_phi), np.full(n_phi, 1.5), _UPPER]),
        ),
        logger=logging.getLogger(__name__),
        hybrid_config={"verbose": 0},
        anti_degeneracy_config={
            "per_angle_mode": "individual",
            "hierarchical": {"enable": True, "max_outer_iterations": 1},
            "regularization": {"enable": False},
            "gradient_monitoring": {"enable": False},
        },
        loss=loss,
    )
    return info


@pytest.mark.parametrize("run", [_heterodyne, _homodyne], ids=["heterodyne", "homodyne"])
def test_a_non_finite_objective_at_start_and_result_is_not_a_success(
    monkeypatch: pytest.MonkeyPatch, run: Any
) -> None:
    info = run(monkeypatch, "huber")
    assert info["success"] is False
    assert "non-finite" in info["failure_reason"]


@pytest.mark.parametrize("run", [_heterodyne, _homodyne], ids=["heterodyne", "homodyne"])
def test_linear_is_not_checked_this_way(monkeypatch: pytest.MonkeyPatch, run: Any) -> None:
    info = run(monkeypatch, "linear")
    assert info["success"] is True
    assert "failure_reason" not in info


def test_homodyne_publishes_the_retained_objective(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not np.isfinite(_homodyne(monkeypatch, "huber")["retained_objective"])


def test_a_non_finite_layer2_objective_loses_to_a_finite_failed_fit_in_multistart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All starts fail; the one with no valid objective must rank last, whatever its data rows."""
    from tests.optimization.test_unified_loss_comparisons import _stratified_cm
    from xpcsjax.optimization.nlsq import core

    base, cm, wrapper_module = _stratified_cm("soft_l1", multi_start=True)
    monkeypatch.setattr(wrapper_module, "STRATIFIED_LS_MIN_POINTS", 1)
    raw = cm.config
    raw["optimization"]["nlsq"].update(
        {"use_streaming": True, "hybrid_streaming": {"enable": True}}
    )
    from xpcsjax.config import ConfigManager

    cm = ConfigManager(config_override=raw)
    calls: list[int] = []
    reason = "non-finite layer-2 objective (nan) at the returned point"

    def hybrid(self: Any, **kwargs: Any) -> Any:
        calls.append(1)
        x = np.asarray(kwargs["initial_params"], dtype=np.float64)
        # the first start's layer 2 has no valid objective; the others ran out of budget
        broken = len(calls) == 1
        info = {"success": False, "nit": 1, "solve_applied_loss": True}
        info["retained_objective"] = float("nan") if broken else 5.0
        if broken:
            info["failure_reason"] = reason
        return x, np.eye(x.size), info

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "_fit_with_stratified_hybrid_streaming", hybrid)
    seen: list = []
    real = core.run_multistart_nlsq

    def spy(*a: Any, **k: Any) -> Any:
        out = real(*a, **k)
        seen.append(out)
        return out

    monkeypatch.setattr(core, "run_multistart_nlsq", spy)
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    core.fit_nlsq_jax(data, cm, use_adapter=False)
    results = seen[-1].all_results
    assert len(results) == len(calls) >= 3 and not any(r.success for r in results)
    broken, *finite = sorted(results, key=lambda r: r.start_idx)
    assert not np.isfinite(broken.data_cost)
    assert all(np.isfinite(r.data_cost) for r in finite)
    assert seen[-1].best.start_idx != broken.start_idx
