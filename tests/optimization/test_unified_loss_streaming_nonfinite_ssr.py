"""Robust hybrid streaming does not report convergence for a non-finite sum of squares.

Two finite rows of magnitude 1e154 keep a bounded loss (arctan) finite while the sum of squares
overflows. The solver's own success flag says nothing about that, so the drivers check the
published sum of squares (and cost) themselves. Mirrors the out-of-core check in
``test_unified_loss_ooc_nonfinite_ssr.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization import test_laminar_streaming_route as laminar_route
from tests.optimization.test_unified_loss_matrix import _two_component_problem
from xpcsjax.optimization.nlsq.heterodyne_result_builder import build_hybrid_streaming_result
from xpcsjax.optimization.nlsq.heterodyne_stratified_data import build_heterodyne_stratified_data
from xpcsjax.optimization.nlsq.robust_loss import nonfinite_fit_reason
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as streaming

pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")  # 1e154 rows


def test_nonfinite_fit_reason() -> None:
    assert nonfinite_fit_reason(1.0, 2.0) is None
    assert nonfinite_fit_reason(1.0, None) is None
    for ssr, cost in ((np.inf, 1.0), (np.nan, 1.0), (1.0, np.inf), (1.0, np.nan)):
        assert "non-finite" in str(nonfinite_fit_reason(ssr, cost))


def _heterodyne_fit(loss: str, mode: str):
    model, c2, phi = _two_component_problem(n_phi=3, n_t=8)
    c2 = np.array(c2)
    c2[0, 2, 5], c2[1, 3, 6] = 1e154, -1e154
    strat = build_heterodyne_stratified_data(model, c2, phi, weights=None)
    lower, upper = model.param_manager.get_bounds()
    popt, pcov, info = streaming.fit_with_stratified_hybrid_streaming_heterodyne(
        stratified_data=strat,
        model=model,
        physical_param_names=list(model.param_manager.varying_names),
        initial_params=np.asarray(model.param_manager.get_initial_values()),
        bounds=(np.asarray(lower), np.asarray(upper)),
        hybrid_config={"enable": True, "warmup_iterations": 30, "chunk_size": 4000},
        anti_degeneracy_config={"per_angle_mode": mode},
        loss=loss,
    )
    result = build_hybrid_streaming_result(
        model=model, popt=popt, pcov=pcov, info=info, phi_angles=phi
    )
    return info, result


@pytest.mark.parametrize(
    ("loss", "mode"),
    [("arctan", "averaged"), ("arctan", "individual")],
)
def test_heterodyne_streaming_nonfinite_ssr_is_not_converged(loss: str, mode: str) -> None:
    info, result = _heterodyne_fit(loss, mode)
    assert info["ssr"] == np.inf
    assert info["success"] is False
    assert "non-finite" in info["failure_reason"]
    assert result.convergence_status == "failed"
    assert result.quality_flag == "poor"
    assert "non-finite" in result.nlsq_diagnostics["failure_reason"]


def test_heterodyne_streaming_linear_is_not_checked_as_on_main() -> None:
    """The non-finite check is robust-only: ``linear`` publishes no failure reason."""
    info, result = _heterodyne_fit("linear", "individual")
    assert info["ssr"] == np.inf
    assert "failure_reason" not in info
    assert "failure_reason" not in (result.nlsq_diagnostics or {})


def _outliers(out) -> None:
    g = np.array(out.g2_flat, copy=True)
    rows = np.flatnonzero(np.asarray(out.t1_flat) != np.asarray(out.t2_flat))[[10, 20]]
    g[rows[0]], g[rows[1]] = 1e154, -1e154
    out.g2_flat = g


def test_laminar_streaming_nonfinite_ssr_is_not_converged(monkeypatch: pytest.MonkeyPatch) -> None:
    result = laminar_route._fit(
        monkeypatch,
        laminar_route._uniform(3),
        loss="arctan",
        anti_degeneracy={"per_angle_mode": "averaged"},
        mutate=_outliers,
    )
    assert result.recovery_actions == laminar_route._STREAMED  # the streaming solve, not a fallback
    assert result.chi_squared == np.inf
    assert result.convergence_status == "failed"
    assert "non-finite" in result.nlsq_diagnostics["failure_reason"]


def test_laminar_streaming_linear_is_not_checked_as_on_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The non-finite check is robust-only: ``linear`` publishes no failure reason."""
    result = laminar_route._fit(
        monkeypatch,
        laminar_route._uniform(3),
        loss="linear",
        anti_degeneracy={"per_angle_mode": "averaged"},
        mutate=_outliers,
    )
    assert result.chi_squared == np.inf
    assert "failure_reason" not in (result.nlsq_diagnostics or {})
    # main's own guard (``check_streaming_result``) already rejects the non-finite streaming
    # solve for linear and the fit falls back to another route, so none of it is streamed
    assert result.recovery_actions != laminar_route._STREAMED


def test_laminar_streaming_publishes_the_keep_the_start_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain ``individual`` streaming: a backend vector that costs more than the start is replaced
    by it, and the wrapper publishes the guard's reason beside the failed status."""
    from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs

    def worse(self, *args, **kwargs):
        p0 = np.asarray(kwargs["p0"], dtype=float)
        x = p0 + np.where(np.arange(p0.size) >= 8, 0.3 * np.abs(p0) + 0.3, 0.0)
        return {"x": x, "pcov": np.eye(p0.size), "success": True, "streaming_diagnostics": {}}

    monkeypatch.setattr(hs.AdaptiveHybridStreamingOptimizer, "fit", worse)
    result = laminar_route._fit(
        monkeypatch,
        laminar_route._uniform(3),
        loss="huber",
        anti_degeneracy={
            "per_angle_mode": "individual",
            "shear_weighting": {"enable": False},
            "hierarchical": {"enable": False},
        },
    )
    assert result.recovery_actions == laminar_route._STREAMED
    assert result.convergence_status == "failed"
    assert result.nlsq_diagnostics["failure_reason"] == "cost_raised_kept_start"
