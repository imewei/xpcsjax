"""Collapsed fits on the large-data routes (#169)."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from xpcsjax.optimization.nlsq import wrapper, wrapper_out_of_core_route, wrapper_stratified_route
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.memory import NLSQStrategy
from xpcsjax.optimization.nlsq.results import OptimizationResult
from xpcsjax.optimization.nlsq.robust_loss import COST_ATTR, host_cost

from .test_collapsed_minimum_rescue import _synthetic_static_problem


def _result(method, lost, loss="soft_l1"):
    fit = OptimizationResult(
        parameters=np.array([0.3] * 4 + [1.0] * 4 + [1000.0, 0.5, -2000.0 if lost else 10.0]),
        uncertainties=np.full(11, np.nan) if lost else np.ones(11),
        covariance=np.eye(11),
        chi_squared=200000.0 if lost else 10.0,
        reduced_chi_squared=50.0 if lost else 0.0025,
        convergence_status="converged",
        iterations=5,
        execution_time=1.0,
        device_info={"sigma_basis": "default_constant_0.01"},
        recovery_actions=[method],
        quality_flag="poor" if lost else "good",
        nlsq_diagnostics={"covariance_is_placeholder": lost},
    )
    if loss != "linear":
        setattr(fit, COST_ATTR, 10000.0 if lost else 5.0)
    return fit


def _force_route(monkeypatch, method, loss):
    data, config = _synthetic_static_problem(loss=loss)
    config.config["optimization"]["stratification"] = {"enabled": True, "target_chunk_size": 2000}
    if method == "out_of_core_delegation":
        select = wrapper.select_nlsq_strategy
        monkeypatch.setattr(
            wrapper,
            "select_nlsq_strategy",
            lambda *a: replace(select(*a), strategy=NLSQStrategy.OUT_OF_CORE),
        )
        module, name = wrapper_out_of_core_route, "run_out_of_core_route"
    else:
        monkeypatch.setattr(wrapper, "STRATIFIED_LS_MIN_POINTS", 100)
        module, name = wrapper_stratified_route, "run_stratified_ls_route"

    solve = Mock()
    monkeypatch.setattr(module, name, solve)
    return data, config, solve


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
@pytest.mark.parametrize(
    "method",
    [
        "out_of_core_delegation",
        "out_of_core_recheck_delegation",
        "stratified_least_squares_method",
    ],
)
def test_retry_large_route(monkeypatch, method, loss):
    data, config, solve = _force_route(monkeypatch, method, loss)
    first, second = _result(method, True, loss), _result(method, False, loss)
    solve.side_effect = [first, second]
    fit = fit_nlsq_jax(data, config)
    assert solve.call_count == 2
    assert fit is second
    assert not hasattr(fit, COST_ATTR)
    assert solve.call_args.kwargs["initial_params"][-4] == pytest.approx(1.0, abs=0.001)
    assert "lost_diffusion_rescue" in fit.recovery_actions

    if method != "out_of_core_delegation":
        assert solve.call_args.kwargs["retry_method"] == method


@pytest.mark.parametrize(
    "outcome",
    [
        "healthy",
        "disabled",
        "failed",
        "partial",
        "raised",
        "higher_cost",
        "nonfinite",
        "unscored",
        "flat",
    ],
)
def test_large_route_selection(monkeypatch, outcome, caplog):
    method = "out_of_core_delegation"
    data, config, solve = _force_route(monkeypatch, method, "soft_l1")
    first = _result(method, outcome != "healthy")
    second = _result(method, False)
    if outcome == "disabled":
        init = wrapper.NLSQWrapper.__init__

        def disable(self, **kwargs):
            kwargs["enable_recovery"] = False
            init(self, **kwargs)

        monkeypatch.setattr(wrapper.NLSQWrapper, "__init__", disable)
    elif outcome in ("failed", "partial"):
        second.convergence_status = outcome
    elif outcome == "higher_cost":
        # Lower SSR but a larger robust cost (less concentrated error).
        second.chi_squared = 50000.0
        setattr(second, COST_ATTR, 11000.0)
    elif outcome == "nonfinite":
        setattr(second, COST_ATTR, np.inf)
    elif outcome == "unscored":
        delattr(second, COST_ATTR)
    elif outcome == "flat":
        # The stalled out-of-core solve returns the original offset of 0.8.
        # At the true physics this leaves a 0.2 error off the diagonal.
        first.parameters[4:8] = 0.8
        first.parameters[-1] = 10.0
        residual = np.full(4 * 32 * 31, 0.2 / 0.01)
        first.chi_squared = float(residual @ residual)
        first.reduced_chi_squared = first.chi_squared / (residual.size - 11)
        setattr(first, COST_ATTR, host_cost(residual, "soft_l1"))
        first.convergence_status = "line_search_stalled"
    solve.side_effect = [first, RuntimeError("retry broke") if outcome == "raised" else second]
    fit = fit_nlsq_jax(data, config)
    assert solve.call_count == (1 if outcome in ("disabled", "healthy") else 2)
    if outcome == "flat":
        assert fit is second
        assert "collapsed_fit_scaling_rescue" in fit.recovery_actions
    else:
        assert fit is first
        if outcome != "healthy":
            assert fit.quality_flag == "poor"
    if outcome == "raised":
        assert caplog.text.count("retry broke") == 1


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
@pytest.mark.parametrize("raises", [False, True])
def test_hybrid_retry_cannot_fall_back(monkeypatch, loss, raises):
    """Exercise the real hybrid dispatch and final residual without running the optimizer."""
    data, config = _synthetic_static_problem(loss=loss)
    opt = config.config["optimization"]
    opt["stratification"] = {"enabled": True, "target_chunk_size": 2000}
    opt["nlsq"].update(use_streaming=True, hybrid_streaming={"enable": True})
    monkeypatch.setattr(wrapper, "STRATIFIED_LS_MIN_POINTS", 100)

    def solve_result(lost):
        fit = _result("hybrid_streaming_optimizer_method", lost, loss)
        return (
            fit.parameters,
            fit.covariance,
            {
                "success": True,
                "covariance_is_placeholder": lost,
                "solve_applied_loss": loss != "linear",
            },
        )

    solve = Mock(
        side_effect=[
            solve_result(True),
            RuntimeError("retry failed") if raises else solve_result(False),
        ]
    )
    monkeypatch.setattr(wrapper.NLSQWrapper, "_fit_with_stratified_hybrid_streaming", solve)
    monkeypatch.setattr(
        wrapper.NLSQWrapper,
        "_fit_with_stratified_least_squares",
        Mock(side_effect=AssertionError("extra solve")),
    )
    fit = fit_nlsq_jax(data, config)
    assert solve.call_count == 2
    assert fit.recovery_actions == [
        "hybrid_streaming_optimizer_method",
        "lost_diffusion_rescue_kept_original" if raises else "lost_diffusion_rescue",
    ]
    assert fit.quality_flag == ("poor" if raises else "good")


@pytest.mark.parametrize("status", ["max_iter", "failed"])
def test_unconverged_hybrid_fit_is_not_retried(monkeypatch, status):
    """It ran out of iterations; a second slow solve would too."""
    method = "stratified_least_squares_method"
    data, config, solve = _force_route(monkeypatch, method, "linear")
    first = _result("hybrid_streaming_optimizer_method", True, "linear")
    first.convergence_status = status
    solve.side_effect = [first]
    fit = fit_nlsq_jax(data, config)
    assert solve.call_count == 1
    assert fit is first
    assert fit.quality_flag == "poor"


@pytest.mark.parametrize(
    ("initial_offset", "retry_offset"), [(10.0, 10.0), (-200.0, -200.0), (-2000.0, 0.0)]
)
def test_retry_start_preserves_scaling_and_fixed_physics(monkeypatch, initial_offset, retry_offset):
    method = "out_of_core_delegation"
    _, _, solve = _force_route(monkeypatch, method, "soft_l1")
    offsets = [0.98, 0.99, 1.0, 1.01]
    data, config = _synthetic_static_problem(
        loss="soft_l1",
        fixed_parameters={"alpha": 0.5},
        per_angle_scaling_init={"contrast": [0.3] * 4, "offset": offsets},
    )
    config.config["initial_parameters"]["values"][-1] = initial_offset
    solve.side_effect = [_result(method, True), _result(method, False)]
    fit_nlsq_jax(data, config)
    assert solve.call_count == 2
    retry = solve.call_args.kwargs
    np.testing.assert_array_equal(retry["initial_params"][4:8], offsets)
    assert retry["initial_params"][-2] == 0.5
    first = solve.call_args_list[0].kwargs
    assert first["initial_params"][-1] == initial_offset
    assert retry["initial_params"][-1] == retry_offset
    assert first["bounds"][0][-1] < 0.0
    np.testing.assert_array_equal(retry["bounds"], first["bounds"])
