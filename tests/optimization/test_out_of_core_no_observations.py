"""A robust out-of-core fit that observed no row is no fit and ranks last.

All rows masked (+inf sigma) leave a zero cost and sum of squares by construction; the route must
report that as a failure and stamp an ineligible ranking cost, not a finite score of 0.
``linear`` keeps its behaviour (reported failed by the strategy, no ranking stamp).
"""

from __future__ import annotations

import math

import numpy as np

from tests.optimization.test_out_of_core_route import _NullLogger
from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.nlsq.robust_loss import take_cost
from xpcsjax.optimization.nlsq.wrapper_out_of_core_route import run_out_of_core_route


def _masked(*, initial_params, **_kwargs):
    n = len(initial_params)
    info = {
        "chi_squared": 0.0,
        "cost": 0.0,
        "n_observed": 0,
        "convergence_status": "failed",
        "iterations": 1,
    }
    return np.asarray(initial_params, dtype=float), np.eye(n), info


def _route(loss: str, rank_loss: str | None):
    return run_out_of_core_route(
        stratified_data=None,
        data=object(),
        per_angle_scaling=True,
        physical_param_names=["p0"],
        initial_params=np.zeros(3),
        bounds=None,
        logger=_NullLogger(),
        config=None,
        analysis_mode=AnalysisMode.STATIC_ISOTROPIC,
        n_points=100,
        n_phi=1,
        resolved_physical=None,
        start_time=0.0,
        strategy_reason="forced",
        recovery_tag="out_of_core_delegation",
        fit_ooc=_masked,
        loss_name=loss,
        rank_loss=rank_loss,
    )


def test_a_robust_fit_with_no_observed_row_reports_a_reason_and_ranks_inf() -> None:
    result = _route("soft_l1", "soft_l1")
    assert result.convergence_status == "failed"
    assert "no observations" in result.nlsq_diagnostics["failure_reason"]
    assert math.isinf(take_cost(result))


def test_linear_is_unchanged() -> None:
    result = _route("linear", None)
    assert result.convergence_status == "failed"
    assert "failure_reason" not in result.nlsq_diagnostics
    assert take_cost(result) is None


def test_the_premise_the_real_strategy_reports_a_finite_zero_cost_with_every_row_masked() -> None:
    from tests.optimization.test_unified_loss_stage2 import _Problem

    problem = _Problem()
    problem.data.sigma = np.full(problem.g2.shape, np.inf)
    _, _, info = problem.fit("soft_l1")
    assert info["n_observed"] == 0 and info["cost"] == 0.0  # the premise: a finite zero cost
