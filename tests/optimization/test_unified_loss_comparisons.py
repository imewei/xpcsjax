"""Candidate comparisons rank by the configured loss, not the sum of squares.

Two hand-made residual vectors drive every case: ``A`` (ten residuals of 1.5) has the lower sum
of squares, ``B`` (one residual of 6) the lower ``soft_l1`` cost. Under ``soft_l1`` the keeper
must be ``B``; under ``linear`` it stays ``A``.
"""

from __future__ import annotations

import copy
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from xpcsjax.optimization.nlsq.multistart import (
    MultiStartConfig,
    SingleStartResult,
    detect_degeneracy,
    run_multistart_nlsq,
)
from xpcsjax.optimization.nlsq.robust_loss import host_cost

R_A = np.full(10, 1.5)  # SSR 22.5
R_B = np.array([6.0] + [0.0] * 9)  # SSR 36.0


def _ssr(r: np.ndarray) -> float:
    return float(np.sum(r**2))


def test_fixture_orders_differ() -> None:
    assert _ssr(R_A) < _ssr(R_B)
    assert host_cost(R_B, "soft_l1") < host_cost(R_A, "soft_l1")
    assert host_cost(R_A, "linear") < host_cost(R_B, "linear")


def _result(tag: float, r: np.ndarray, loss: str = "soft_l1", **kw) -> SingleStartResult:
    cost = kw.pop("data_cost", host_cost(r, loss))
    return SingleStartResult(
        start_idx=0,
        initial_params=np.array([0.5]),
        final_params=np.array([tag]),
        chi_squared=_ssr(r),
        success=kw.pop("success", True),
        data_cost=cost,
        **kw,
    )


def _config(**kw) -> MultiStartConfig:
    base = dict(
        n_starts=1,
        sampling_strategy="random",
        custom_starts=[[0.25], [0.75]],
        n_workers=1,
        use_screening=False,
        refine_top_k=0,
        enable_progress_bar=False,
        verbose=0,
    )
    base.update(kw)
    return MultiStartConfig(**base)


_BOUNDS = np.array([[0.0, 1.0]])
_DATA = {"phi": np.zeros(1)}


def _run(fits, loss, refine_func=None, **cfg):
    """``fits`` maps ``start[0] < 0.5`` (True/False) to the result a start returns."""

    def single(_data, start):
        r = fits[bool(start[0] < 0.5)]
        return SingleStartResult(**{**r.__dict__})

    config = _config(ranking_loss=loss, **cfg)
    return run_multistart_nlsq(_DATA, _BOUNDS, config, single, refine_func=refine_func)


@pytest.mark.parametrize(
    ("loss", "winner"), [("soft_l1", 200.0), ("huber", 200.0), ("linear", 100.0)]
)
def test_winner_follows_the_configured_cost(loss: str, winner: float) -> None:
    fits = {True: _result(100.0, R_A, loss), False: _result(200.0, R_B, loss)}
    out = _run(fits, loss)
    assert out.best.final_params[0] == winner


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_nonfinite_cost_is_ineligible_not_a_chi2_fallback(bad) -> None:
    # A has the lower chi^2 but a non-finite cost: it must not win on chi^2.
    fits = {True: _result(100.0, R_A, data_cost=bad), False: _result(200.0, R_B)}
    out = _run(fits, "soft_l1")
    assert out.best.final_params[0] == 200.0
    assert out.n_successful == len([r for r in out.all_results if r.final_params[0] == 200.0])


def test_a_scored_start_beats_an_unscored_one_with_the_lower_chi2() -> None:
    # A has the lower chi^2 but its route attached no cost (not loss-aware yet): unscored
    # starts rank below every scored start, whatever their chi^2.
    fits = {True: _result(100.0, R_A, data_cost=None), False: _result(200.0, R_B)}
    out = _run(fits, "soft_l1")
    assert out.best.final_params[0] == 200.0
    assert out.best.success is True
    # linear is untouched: chi^2 order, the cost field is ignored
    assert _run(fits, "linear").best.final_params[0] == 100.0


def test_all_unscored_starts_keep_the_chi2_winner_and_warn(caplog) -> None:
    import logging

    fits = {True: _result(100.0, R_A, data_cost=None), False: _result(200.0, R_B, data_cost=None)}
    with caplog.at_level(logging.WARNING):
        out = _run(fits, "soft_l1")
    assert out.best.final_params[0] == 100.0  # the chi^2 winner, as before the unified loss
    assert out.best.success is True
    assert out.to_optimization_result().success is True
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum("not loss-aware" in w and "soft_l1" in w for w in warnings) == 1


@pytest.mark.parametrize("bad_params", [np.nan, np.inf])
def test_an_unscored_start_with_non_finite_params_is_ineligible(bad_params) -> None:
    only = {
        True: _result(bad_params, R_A, data_cost=None),
        False: _result(bad_params, R_A, data_cost=None),
    }
    out = _run(only, "soft_l1")
    assert out.best.success is False
    assert out.n_successful == 0
    assert out.to_optimization_result().success is False
    # an unscored start with a finite parameter vector wins over an unscored non-finite one even
    # when the non-finite one has the lower chi^2 (both are unscored, so the cost cannot decide)
    mixed = {
        True: _result(bad_params, R_A, data_cost=None),
        False: _result(200.0, R_B, data_cost=None),
    }
    out = _run(mixed, "soft_l1")
    assert out.best.final_params[0] == 200.0
    assert out.best.success is True
    # a non-finite chi^2 is ineligible too
    nan_chi2 = _result(100.0, R_A, data_cost=None)
    nan_chi2.chi_squared = math.nan
    out = _run({True: nan_chi2, False: _result(200.0, R_B, data_cost=None)}, "soft_l1")
    assert out.best.final_params[0] == 200.0


def test_unscored_ranks_between_scored_and_ineligible() -> None:
    # ineligible (nan cost, lowest chi^2) < unscored (finite, middle) < scored never wins by chi^2
    fits = {
        True: _result(100.0, R_A, data_cost=math.nan),
        False: _result(200.0, R_B, data_cost=None),
    }
    out = _run(fits, "soft_l1")
    assert out.best.final_params[0] == 200.0 and out.best.success is True


def test_an_unscored_start_never_beats_a_scored_refinement_or_vice_versa() -> None:
    fits = {True: _result(100.0, R_B), False: _result(100.0, R_B)}
    unscored = _result(300.0, R_A, data_cost=None)
    out = _run(fits, "soft_l1", refine_func=_refine_to(unscored), refine_top_k=1)
    assert out.best.final_params[0] == 100.0  # the unscored refinement is not adopted


@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize("raise_on_total_failure", [False, True])
def test_every_worker_claiming_success_with_an_invalid_cost_is_a_failed_run(
    bad, raise_on_total_failure: bool
) -> None:
    fits = {True: _result(100.0, R_A, data_cost=bad), False: _result(200.0, R_B, data_cost=bad)}
    assert all(f.success for f in fits.values())
    if raise_on_total_failure:
        with pytest.raises(RuntimeError, match="multi-start"):
            _run(fits, "soft_l1", raise_on_total_failure=True)
        return
    out = _run(fits, "soft_l1")
    assert out.n_successful == 0
    assert out.best.success is False
    assert out.to_optimization_result().success is False  # the public status
    # the workers' own results are not rewritten
    assert all(r.success for r in out.all_results)


def test_linear_ignores_the_cost_field_entirely() -> None:
    fits = {
        True: _result(100.0, R_A, data_cost=None),
        False: _result(200.0, R_B, data_cost=math.nan),
    }
    out = _run(fits, "linear")
    assert out.best.final_params[0] == 100.0
    assert out.best.success is True


def _refine_to(refined: SingleStartResult):
    return lambda _d, _p, _ftol: SingleStartResult(**{**refined.__dict__})


def test_refinement_is_adopted_by_cost_not_chi2() -> None:
    # Start result A (lower chi^2); the refinement has the lower soft_l1 cost.
    fits = {True: _result(100.0, R_A), False: _result(100.0, R_A)}
    out = _run(fits, "soft_l1", refine_func=_refine_to(_result(200.0, R_B)), refine_top_k=1)
    assert out.best.final_params[0] == 200.0
    out = _run(fits, "linear", refine_func=_refine_to(_result(200.0, R_B)), refine_top_k=1)
    assert out.best.final_params[0] == 100.0


@pytest.mark.parametrize("bad", [None, math.nan, math.inf])
def test_a_refinement_without_a_valid_cost_is_never_adopted(bad) -> None:
    fits = {True: _result(100.0, R_B), False: _result(100.0, R_B)}
    better_chi2_bad_cost = _result(300.0, R_A, data_cost=bad)
    out = _run(fits, "soft_l1", refine_func=_refine_to(better_chi2_bad_cost), refine_top_k=1)
    assert out.best.final_params[0] == 100.0


@pytest.mark.parametrize("raise_on_total_failure", [False, True])
def test_zero_volume_shortcut_applies_the_same_eligibility(raise_on_total_failure: bool) -> None:
    fits = {
        True: _result(100.0, R_A, data_cost=math.nan),
        False: _result(100.0, R_A, data_cost=math.nan),
    }

    def single(_d, _s):
        return SingleStartResult(**{**fits[True].__dict__})

    config = _config(ranking_loss="soft_l1", raise_on_total_failure=raise_on_total_failure)
    fixed = np.array([[0.5, 0.5]])
    if raise_on_total_failure:
        with pytest.raises(RuntimeError, match="multi-start"):
            run_multistart_nlsq(_DATA, fixed, config, single)
        return
    out = run_multistart_nlsq(_DATA, fixed, config, single)
    assert out.best.success is False
    assert out.n_successful == 0
    # a valid cost still publishes the single fit
    ok = run_multistart_nlsq(_DATA, fixed, config, lambda _d, _s: _result(100.0, R_A))
    assert ok.best.success is True


def test_degeneracy_basins_are_judged_on_the_cost() -> None:
    same_cost_a = _result(1.0, R_A)
    same_cost_b = _result(2.0, R_A)
    # identical cost, very different chi^2: not distinct basins under the cost
    same_cost_b.chi_squared = 1e6
    flag, n_basins, _ = detect_degeneracy([same_cost_a, same_cost_b], 0.1, ranking_loss="soft_l1")
    assert flag is True
    assert n_basins >= 1
    flag_lin, _, _ = detect_degeneracy([same_cost_a, same_cost_b], 0.1)
    assert flag_lin is False


def test_approximation_markers_reach_the_public_result() -> None:
    marked = _result(100.0, R_A, approximation_markers={"chunked_gls_approximation": True})
    out = run_multistart_nlsq(
        _DATA,
        _BOUNDS,
        _config(ranking_loss="soft_l1"),
        lambda _d, _s: SingleStartResult(**{**marked.__dict__}),
    )
    diag = out.to_optimization_result().nlsq_diagnostics
    assert diag["chunked_gls_approximation"] is True


# --- homodyne: fit boundary and the public multistart dispatcher ------------------------------


def _homodyne_cm(loss: str, multi_start: bool = False):
    from tests.optimization import test_fixed_parameters_integration as base
    from xpcsjax.config import ConfigManager

    nlsq: dict = {"loss": loss}
    if multi_start:
        nlsq["multi_start"] = {
            "enable": True,
            "n_starts": 3,
            "n_workers": 1,
            "use_screening": False,
            "refine_top_k": 0,
            "sampling_strategy": "random",
        }
    cfg = base._config("static_isotropic", extra_top={"optimization": {"nlsq": nlsq}})
    return base, ConfigManager(config_override=cfg)


@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
def test_homodyne_fit_carries_the_data_cost_only_on_request(loss: str) -> None:
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
    from xpcsjax.optimization.nlsq.robust_loss import COST_ATTR, take_cost

    base, cm = _homodyne_cm(loss)
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    plain = fit_nlsq_jax(data, cm, use_adapter=False)
    assert COST_ATTR not in plain.__dict__
    asked = fit_nlsq_jax(data, cm, use_adapter=False, _rank_cost=True)
    cost = take_cost(asked)
    assert cost is not None and math.isfinite(cost) and 0.0 < cost <= asked.chi_squared * 1.000001
    assert take_cost(asked) is None  # taken: nothing is left on the object


def test_homodyne_fit_supplies_no_cost_under_linear() -> None:
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
    from xpcsjax.optimization.nlsq.robust_loss import take_cost

    base, cm = _homodyne_cm("linear")
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    assert take_cost(fit_nlsq_jax(data, cm, use_adapter=False, _rank_cost=True)) is None


def _stub_wrapper_fit(monkeypatch, residuals_in_order, supply_cost=True):
    """Replace ``NLSQWrapper.fit``: call i returns the start of ``residuals_in_order[i % n]``."""
    from xpcsjax.optimization.nlsq import wrapper as wrapper_module
    from xpcsjax.optimization.nlsq.chunked_gls import CHUNKED_GLS_NOTE
    from xpcsjax.optimization.nlsq.results import OptimizationResult
    from xpcsjax.optimization.nlsq.robust_loss import stamp_cost

    calls = {"n": 0}

    def fake_fit(self, *args, rank_cost=False, **kwargs):
        tag, residual = residuals_in_order[calls["n"] % len(residuals_in_order)]
        calls["n"] += 1
        params = np.full(9, 1.0)
        params[0] = tag
        res = OptimizationResult(
            parameters=params,
            uncertainties=np.full(9, 0.1),
            covariance=np.eye(9),
            chi_squared=_ssr(residual),
            reduced_chi_squared=1.0,
            convergence_status="converged",
            iterations=1,
            execution_time=0.0,
            device_info={},
            # where the real wrapper puts the chunked-GLS notice (wrapper.py surface_chunked_gls)
            recovery_actions=[CHUNKED_GLS_NOTE],
        )
        if rank_cost and supply_cost:
            stamp_cost(res, residual, "soft_l1", loss_aware=True)
        return res

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "fit", fake_fit)


@pytest.mark.parametrize(("loss", "winner"), [("soft_l1", 200.0), ("linear", 100.0)])
def test_public_homodyne_multistart_winner_follows_the_configured_cost(
    monkeypatch, loss: str, winner: float
) -> None:
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
    from xpcsjax.optimization.nlsq.robust_loss import COST_ATTR

    base, cm = _homodyne_cm(loss, multi_start=True)
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    _stub_wrapper_fit(monkeypatch, [(100.0, R_A), (200.0, R_B)])
    result = fit_nlsq_jax(data, cm, use_adapter=False)
    assert result.parameters[0] == winner
    assert result.success
    # the winner's combined-fit marker reaches the public result
    assert result.nlsq_diagnostics["chunked_gls_approximation"] is True
    assert COST_ATTR not in result.__dict__


@pytest.mark.parametrize("loss", ["soft_l1", "linear"])
def test_public_homodyne_multistart_winner_keeps_the_chunked_gls_note(monkeypatch, loss) -> None:
    from xpcsjax.optimization.nlsq.chunked_gls import CHUNKED_GLS_NOTE
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax

    base, cm = _homodyne_cm(loss, multi_start=True)
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    _stub_wrapper_fit(monkeypatch, [(100.0, R_A), (200.0, R_B)])
    result = fit_nlsq_jax(data, cm, use_adapter=False)
    # metadata only: the winner's chunked-GLS note survives the multistart converter
    assert CHUNKED_GLS_NOTE in result.recovery_actions


def _all_failed_overflow_run(monkeypatch):
    """Homodyne multistart, cauchy: every start failed; one residual overflows its chi^2."""
    from xpcsjax.optimization.nlsq import wrapper as wrapper_module
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
    from xpcsjax.optimization.nlsq.results import OptimizationResult
    from xpcsjax.optimization.nlsq.robust_loss import stamp_cost

    overflowed = np.r_[np.full(99, 0.1), 1e155]
    usable = np.full(100, 100.0)
    # the robust score alone prefers the overflowed start
    assert host_cost(overflowed, "cauchy") < host_cost(usable, "cauchy")
    calls = {"n": 0}

    def fake_fit(self, *args, rank_cost=False, **kwargs):
        tag, residual = [(100.0, overflowed), (200.0, usable)][calls["n"] % 2]
        calls["n"] += 1
        params = np.full(9, 1.0)
        params[0] = tag
        with np.errstate(over="ignore"):
            chi2 = float(np.sum(residual**2))
        res = OptimizationResult(
            parameters=params,
            uncertainties=np.full(9, 0.1),
            covariance=np.eye(9),
            chi_squared=chi2,
            reduced_chi_squared=chi2 / 91,
            convergence_status="failed",
            iterations=1,
            execution_time=0.0,
            device_info={},
            quality_flag="poor",
        )
        if rank_cost:
            stamp_cost(res, residual, "cauchy", loss_aware=True)
        return res

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "fit", fake_fit)
    base, cm = _homodyne_cm("cauchy", multi_start=True)
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    return fit_nlsq_jax(data, cm, use_adapter=False)


def test_all_failed_multistart_never_publishes_an_overflowed_chi2_winner(monkeypatch) -> None:
    result = _all_failed_overflow_run(monkeypatch)
    assert result.success is False
    assert result.parameters[0] == 200.0  # the usable failed start
    assert math.isfinite(result.chi_squared)


def test_stamp_cost_applies_the_data_cost_eligibility_rules() -> None:
    from xpcsjax.optimization.nlsq.robust_loss import data_cost, stamp_cost, take_cost

    def stamped(residual, loss, **kw):
        res = SimpleNamespace()
        stamp_cost(res, residual, loss, loss_aware=True, **kw)
        return take_cost(res)

    overflowed = np.r_[np.full(99, 0.1), 1e155]
    assert math.isinf(stamped(overflowed, "cauchy"))  # chi^2 overflows: ineligible
    assert math.isinf(stamped(R_B, "soft_l1", native_cost=math.inf))  # the backend rejected it
    assert math.isinf(stamped(R_BAD, "soft_l1"))
    assert stamped(R_B, "soft_l1") == data_cost(np.zeros(1), None, lambda _p: R_B, "soft_l1")


def test_stratified_route_stamps_an_ineligible_cost_on_a_rejected_native_solve(
    monkeypatch,
) -> None:
    from tests.optimization.test_unified_loss_routes import (
        _alter_native_results,
        _overflowed_cost,
    )
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
    from xpcsjax.optimization.nlsq.robust_loss import take_cost

    base, cm, wrapper = _stratified_cm("cauchy")
    monkeypatch.setattr(wrapper, "STRATIFIED_LS_MIN_POINTS", 1)
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    with _alter_native_results(_overflowed_cost):
        result = fit_nlsq_jax(data, cm, use_adapter=False, _rank_cost=True)
    assert result.device_info["sigma_basis"] == "data"  # the stratified-LS route ran
    assert math.isinf(take_cost(result))


@pytest.mark.parametrize("available", [False, True])
def test_fallback_chain_streaming_label_follows_the_backend_that_ran(available: bool) -> None:
    import logging
    import time

    from xpcsjax.optimization.nlsq.fallback_chain import (
        OptimizationStrategy,
        execute_optimization_with_fallback,
    )

    p0 = np.array([1.0, 2.0])

    def recovery(**_k):  # the chunked/large backend: it minimizes the loss
        return p0 + 0.5, np.eye(2), {}, [], "converged"

    hybrid_kwargs: dict = {}

    def hybrid(**k):  # the hybrid streaming backend: minimizes the loss through the wrapped model
        hybrid_kwargs.update(k)
        return p0 + 0.5, np.eye(2), {"success": True}

    _, _, info, _, _ = execute_optimization_with_fallback(
        strategy=OptimizationStrategy.STREAMING,
        wrapped_residual_fn=lambda p, x: np.zeros_like(x),
        xdata=np.arange(5.0),
        ydata=np.zeros(5),
        validated_params=p0,
        nlsq_bounds=None,
        loss_name="soft_l1",
        x_scale_value=1.0,
        config=SimpleNamespace(hybrid_normalize=True),
        start_time=time.time(),
        log=logging.getLogger("test_fallback"),
        enable_recovery=True,
        execute_with_recovery_fn=recovery,
        fit_with_hybrid_streaming_fn=hybrid,
        streaming_available=available,
        curve_fit_fn=None,
        curve_fit_large_fn=None,
    )
    # Every backend minimizes the configured loss now (the hybrid streaming one through the
    # wrapped model), so the label no longer depends on which backend ran; the hybrid backend
    # is handed the loss.
    assert info["loss_aware"] is True
    if available:
        assert hybrid_kwargs["loss"] == "soft_l1"


def test_public_homodyne_multistart_on_an_unscored_route_keeps_the_chi2_winner(
    monkeypatch, caplog
) -> None:
    import logging

    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax

    base, cm = _homodyne_cm("soft_l1", multi_start=True)
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    # a route that is not loss-aware yet (out-of-core, hybrid streaming): no cost attached
    _stub_wrapper_fit(monkeypatch, [(100.0, R_A), (200.0, R_B)], supply_cost=False)
    with caplog.at_level(logging.WARNING):
        result = fit_nlsq_jax(data, cm, use_adapter=False)
    assert result.success is True
    assert result.parameters[0] == 100.0  # the chi^2 winner, exactly as before the unified loss
    assert any("not loss-aware" in r.getMessage() for r in caplog.records)


def test_public_homodyne_multistart_is_failed_only_when_every_start_is_ineligible(
    monkeypatch,
) -> None:
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
    from xpcsjax.optimization.nlsq.robust_loss import COST_ATTR

    base, cm = _homodyne_cm("soft_l1", multi_start=True)
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    # every start claims success with a non-finite data residual: ineligible, not unscored
    _stub_wrapper_fit(monkeypatch, [(100.0, np.full(10, np.nan)), (200.0, np.full(10, np.nan))])
    result = fit_nlsq_jax(data, cm, use_adapter=False)
    assert result.success is False
    assert COST_ATTR not in result.__dict__


# --- the >= 1M-point stratified least-squares route (threshold lowered, as in the review probe)
def _stratified_cm(loss: str, multi_start: bool = False):
    from tests.optimization import test_fixed_parameters_integration as base
    from xpcsjax.config import ConfigManager
    from xpcsjax.optimization.nlsq import wrapper

    nlsq: dict = {"loss": loss}
    if multi_start:
        nlsq["multi_start"] = {
            "enable": True,
            "n_starts": 3,
            "n_workers": 1,
            "use_screening": False,
            "refine_top_k": 0,
            "sampling_strategy": "random",
        }
    cfg = base._config(
        "static_isotropic",
        extra_top={"optimization": {"nlsq": nlsq, "stratification": {"enabled": True}}},
    )
    return base, ConfigManager(config_override=cfg), wrapper


def test_stratified_ls_route_attaches_the_data_only_cost(monkeypatch) -> None:
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
    from xpcsjax.optimization.nlsq.robust_loss import take_cost

    base, cm, wrapper = _stratified_cm("soft_l1")
    monkeypatch.setattr(wrapper, "STRATIFIED_LS_MIN_POINTS", 1)
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    result = fit_nlsq_jax(data, cm, use_adapter=False, _rank_cost=True)
    assert result.device_info["sigma_basis"] == "data"  # the stratified-LS route ran
    cost = take_cost(result)
    assert cost is not None and math.isfinite(cost) and 0.0 < cost <= result.chi_squared * 1.000001
    plain = fit_nlsq_jax(data, cm, use_adapter=False)
    assert take_cost(plain) is None  # nothing is attached unless a ranking caller asks


@pytest.mark.filterwarnings("ignore:Optimization may be oscillating:RuntimeWarning")  # nlsq diagnostic on a deliberately flat start
def test_stratified_ls_multistart_winner_is_chosen_by_the_route_cost(monkeypatch) -> None:
    from xpcsjax.optimization.nlsq import core, wrapper_stratified_route
    from xpcsjax.optimization.nlsq.robust_loss import stamp_cost

    base, cm, wrapper = _stratified_cm("soft_l1", multi_start=True)
    monkeypatch.setattr(wrapper, "STRATIFIED_LS_MIN_POINTS", 1)

    # The route's cost is what ranks: stamp a cost that orders the starts opposite to chi^2.
    def reversed_cost(result, residual, loss, *, loss_aware, **kwargs):
        stamp_cost(result, residual, loss, loss_aware=loss_aware, **kwargs)
        result.__dict__["_candidate_cost"] = 1.0 / (1.0 + float(np.sum(np.square(residual))))

    monkeypatch.setattr(wrapper_stratified_route, "stamp_cost", reversed_cost)
    seen: list = []
    real = core.run_multistart_nlsq

    def spy(*a, **k):
        out = real(*a, **k)
        seen.append(out)
        return out

    monkeypatch.setattr(core, "run_multistart_nlsq", spy)
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    result = core.fit_nlsq_jax(data, cm, use_adapter=False)
    out = seen[-1]
    assert result.success is True  # not published failed: every start was scored
    assert all(r.data_cost is not None for r in out.all_results if r.success)
    scored = [r for r in out.all_results if r.success]
    assert len(scored) >= 2
    assert out.best.data_cost == min(r.data_cost for r in scored)
    assert out.best.chi_squared == max(r.chi_squared for r in scored)  # not the chi^2 winner


# ---------------------------------------------------------------------------------------------
# two_component joint floor and global escape
# ---------------------------------------------------------------------------------------------
R_BAD = np.full(10, np.nan)


def _table_fn(table: dict[float, np.ndarray]):
    """Return a residual callable that maps the first parameter to a hand-made vector."""
    return lambda x: table[float(np.asarray(x)[0])]


@pytest.mark.parametrize(
    ("loss", "kept"),
    [("soft_l1", 1.0), ("linear", 0.0)],
)
def test_joint_floor_keeps_the_solve_with_the_lower_configured_cost(loss: str, kept: float) -> None:
    from xpcsjax.optimization.nlsq import heterodyne_core as hc

    fn = _table_fn({0.0: R_A, 1.0: R_B})
    final, reverted = hc._apply_joint_keep_better_floor(
        fn, np.array([0.0]), np.array([1.0]), loss=loss
    )
    assert final[0] == kept
    assert reverted is (kept == 0.0)


@pytest.mark.parametrize(
    ("loss", "kept"),
    [("soft_l1", 0.0), ("linear", 2.0)],
)
def test_joint_floor_fallback_is_judged_by_cost_against_the_seed(loss: str, kept: float) -> None:
    from xpcsjax.optimization.nlsq import heterodyne_core as hc

    # solved is non-finite, so the floor reverts; the seed (R_B) beats the fallback (R_A)
    # under soft_l1 and loses to it under linear.
    fn = _table_fn({0.0: R_B, 1.0: R_BAD, 2.0: R_A})
    final, reverted = hc._apply_joint_keep_better_floor(
        fn, np.array([0.0]), np.array([1.0]), floor_fallback_x0=np.array([2.0]), loss=loss
    )
    assert reverted is True
    assert final[0] == kept


def test_joint_floor_finite_solve_beats_a_non_finite_seed_and_fallback_never_wins_when_bad() -> (
    None
):
    from xpcsjax.optimization.nlsq import heterodyne_core as hc

    fn = _table_fn({0.0: R_BAD, 1.0: R_B, 2.0: R_BAD})
    final, reverted = hc._apply_joint_keep_better_floor(
        fn, np.array([0.0]), np.array([1.0]), floor_fallback_x0=np.array([2.0]), loss="soft_l1"
    )
    assert (final[0], reverted) == (1.0, False)
    fn = _table_fn({0.0: R_B, 1.0: R_BAD, 2.0: R_BAD})
    final, reverted = hc._apply_joint_keep_better_floor(
        fn, np.array([0.0]), np.array([1.0]), floor_fallback_x0=np.array([2.0]), loss="soft_l1"
    )
    assert (final[0], reverted) == (0.0, True)


def _head(first: float) -> np.ndarray:
    """Ten residuals: ``first`` followed by zeros."""
    return np.array([first] + [0.0] * 9)


@pytest.mark.parametrize(
    ("loss", "seed", "solve", "kept", "reverted"),
    [
        # soft_l1 costs: seed 16.06, solve 10.17, fallback 0.83 -> the fallback is kept
        ("soft_l1", np.full(10, 1.5), _head(6.0), 2.0, True),
        # the solve beats both the seed and the fallback
        ("soft_l1", np.full(10, 1.5), _head(0.5), 1.0, False),
        # the seed is the cheapest of the three
        ("soft_l1", np.zeros(10), _head(6.0), 0.0, True),
        # linear compares with the seed only: SSR 22.5 / 16 / 1 keeps the solve, as before
        ("linear", np.full(10, 1.5), _head(4.0), 1.0, False),
    ],
)
def test_joint_floor_weighs_the_stage1_fallback_under_a_robust_loss_only(
    loss: str, seed: np.ndarray, solve: np.ndarray, kept: float, reverted: bool
) -> None:
    from xpcsjax.optimization.nlsq import heterodyne_core as hc

    fn = _table_fn({0.0: seed, 1.0: solve, 2.0: _head(1.0)})
    final, was_reverted = hc._apply_joint_keep_better_floor(
        fn, np.array([0.0]), np.array([1.0]), floor_fallback_x0=np.array([2.0]), loss=loss
    )
    assert (final[0], was_reverted) == (kept, reverted)


def _escape_cfg(loss: str):
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component"})
    cfg.loss = loss
    return cfg


@pytest.mark.parametrize(
    ("loss", "tag"),
    [("soft_l1", "multistart"), ("linear", "multistart_warmstart_kept")],
)
def test_multistart_escape_keep_better_uses_the_configured_cost(
    monkeypatch, loss: str, tag: str
) -> None:
    from xpcsjax.optimization.nlsq import heterodyne_core as hc

    monkeypatch.setattr(hc, "_warmstart_auto_skip_decision", lambda *a, **k: (False, 0.0))
    monkeypatch.setattr(
        hc, "_multistart_joint_candidate", lambda *a, **k: (np.array([1.0]), True, True)
    )
    cfg = _escape_cfg(loss)
    fn = _table_fn({0.0: R_A, 1.0: R_B})
    _, got, _ = hc._apply_global_escape(
        "multistart", fn, np.array([0.0]), np.array([-1.0]), np.array([2.0]), cfg, ["p"], cfg, {}
    )
    assert got == tag


@pytest.mark.parametrize(
    ("loss", "tag"),
    [("soft_l1", "cmaes"), ("linear", "cmaes_warmstart_kept")],
)
def test_cmaes_escape_keep_better_uses_the_configured_cost(
    monkeypatch, loss: str, tag: str
) -> None:
    """Stage 2 (Task 14): the CMA-ES search and polish minimize the loss, so the escape ranks by it.

    Stage 1 left this comparison on the sum of squares ("both move together later"); the
    candidate with the lower cost but the higher sum of squares now wins under ``soft_l1``,
    and ``linear`` keeps the warm start exactly as before.
    """
    from xpcsjax.optimization.nlsq import heterodyne_core as hc

    monkeypatch.setattr(hc, "_warmstart_auto_skip_decision", lambda *a, **k: (False, 0.0))
    monkeypatch.setattr(hc, "_cmaes_joint_candidate", lambda *a, **k: (np.array([1.0]), True))
    cfg = _escape_cfg(loss)
    fn = _table_fn({0.0: R_A, 1.0: R_B})
    _, got, _ = hc._apply_global_escape(
        "cmaes", fn, np.array([0.0]), np.array([-1.0]), np.array([2.0]), cfg, ["p"], cfg, {}
    )
    assert got == tag


def test_joint_floor_never_keeps_a_solve_the_backend_flagged_ineligible() -> None:
    from xpcsjax.optimization.nlsq import heterodyne_core as hc

    # the flagged solve has the lower recomputed cost (R_B) than the seed (R_A)
    fn = _table_fn({0.0: R_A, 1.0: R_B})
    args = (fn, np.array([0.0]), np.array([1.0]))
    assert hc._apply_joint_keep_better_floor(*args, loss="soft_l1")[0][0] == 1.0
    final, reverted = hc._apply_joint_keep_better_floor(
        *args, loss="soft_l1", solved_eligible=False
    )
    assert (final[0], reverted) == (0.0, True)


@pytest.mark.parametrize("mode", ["individual", "averaged", "constant"])
def test_floor_keeps_x0_for_a_real_backend_result_with_a_non_finite_native_objective(
    monkeypatch, mode
) -> None:
    """Real wiring: adapter and wrapper really solve; only their native objective is poisoned.

    The solved vector is finite, its recomputed configured cost is LOWER than ``x0``'s, so the
    cost rule alone would keep it. The backend marked it ineligible (non-finite native objective),
    so the floor must revert to ``x0``.
    """
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_adapter as adapter
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    def poison(raw):
        if isinstance(raw, dict):
            raw["cost"] = math.inf
        elif hasattr(raw, "__dict__"):
            raw.cost = math.inf
        return raw

    real_run, real_tier = adapter._run_curve_fit, adapter.NLSQWrapper._call_tier
    monkeypatch.setattr(adapter, "_run_curve_fit", lambda **k: poison(real_run(**k)))
    monkeypatch.setattr(
        adapter.NLSQWrapper,
        "_call_tier",
        lambda self, *a, **k: poison(real_tier(self, *a, **k)),
    )
    seen: list = []
    real_floor = hc._apply_joint_keep_better_floor

    def spy(base_fn, x0, solved, **kw):
        out = real_floor(base_fn, x0, solved, **kw)
        seen.append((base_fn, x0, solved, kw.get("solved_eligible", True), out[1]))
        return out

    monkeypatch.setattr(hc, "_apply_joint_keep_better_floor", spy)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": mode})
    cfg.loss = "soft_l1"
    hc.fit_nlsq_multi_phi(model, c2, phi, cfg, weights=None)
    assert seen, "the floor was never reached"
    base_fn, x0, solved, eligible, reverted = seen[0]
    assert np.all(np.isfinite(solved))
    cost = lambda x: hc._loss_data_cost(np.asarray(x), None, base_fn, "soft_l1")  # noqa: E731
    assert cost(solved) < cost(x0)  # the cost rule alone would keep the solve
    assert eligible is False
    assert reverted is True


def test_floor_keeps_x0_for_a_wrapper_result_that_also_failed_the_heuristic(monkeypatch) -> None:
    """The wrapper flags a non-finite native objective whatever the convergence check said."""
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_adapter as adapter
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    def poison(raw):
        if isinstance(raw, dict):
            raw["cost"] = math.inf
        elif hasattr(raw, "__dict__"):
            raw.cost = math.inf
        return raw

    real_run, real_tier = adapter._run_curve_fit, adapter.NLSQWrapper._call_tier
    monkeypatch.setattr(adapter, "_run_curve_fit", lambda **k: poison(real_run(**k)))
    monkeypatch.setattr(
        adapter.NLSQWrapper,
        "_call_tier",
        lambda self, *a, **k: poison(real_tier(self, *a, **k)),
    )
    monkeypatch.setattr(
        adapter, "_assess_convergence", lambda **k: (False, "forced heuristic failure", "failed")
    )
    seen: list = []
    real_floor = hc._apply_joint_keep_better_floor

    def spy(base_fn, x0, solved, **kw):
        out = real_floor(base_fn, x0, solved, **kw)
        seen.append((base_fn, x0, solved, kw.get("solved_eligible", True), out[1]))
        return out

    monkeypatch.setattr(hc, "_apply_joint_keep_better_floor", spy)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": "individual"})
    cfg.loss = "soft_l1"
    result = hc.fit_nlsq_multi_phi(model, c2, phi, cfg, weights=None)
    assert seen, "the floor was never reached"
    base_fn, x0, solved, eligible, reverted = seen[0]
    cost = lambda x: hc._loss_data_cost(np.asarray(x), None, base_fn, "soft_l1")  # noqa: E731
    assert cost(solved) < cost(x0)  # the cost rule alone would keep the solve
    assert (eligible, reverted) == (False, True)
    assert result.convergence_status == "failed"


@pytest.mark.parametrize("loss", ["soft_l1", "linear"])
def test_a_dropped_chunk_wrapper_result_is_flagged_only_under_a_robust_loss(
    monkeypatch, loss
) -> None:
    from tests.optimization import test_large_tier_dropped_chunks as dropped
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad

    real_fit = ad.NLSQWrapper.fit

    def fit(self, residual_fn, initial_params, bounds, config, *a, **k):
        config.loss = loss
        return real_fit(self, residual_fn, initial_params, bounds, config, *a, **k)

    monkeypatch.setattr(ad.NLSQWrapper, "fit", fit)
    result, _ = dropped._wrapper_large_tier(monkeypatch, enable_recovery=False)
    assert result.convergence_reason == "dropped_chunks"
    assert ad.flagged_ineligible(result) is (loss != "linear")


def _stratified_l3_fit(monkeypatch, poison_call, perturb_candidate=False):
    """Stratified-LS fit whose only layer is the L3 row-append re-solve (solver call 2).

    ``poison_call`` gets a non-finite native cost; ``perturb_candidate`` moves the L3 vector off
    its optimum so its data cost is measurably worse than the baseline's.
    """
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_adapter as adapter
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.heterodyne_stratified_ls import (
        fit_heterodyne_stratified_least_squares,
    )

    real_run = adapter._run_curve_fit
    calls: list[int] = []

    def run(**k):
        raw = real_run(**k)
        calls.append(1)
        if len(calls) == poison_call:
            raw["cost"] = math.inf
        if perturb_candidate and len(calls) == 2:
            raw["x"] = np.asarray(raw["x"]) * 1.05
        return raw

    monkeypatch.setattr(adapter, "_run_curve_fit", run)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "loss": "soft_l1",
            "execute_layers": True,
            "enable_hierarchical": False,
            "regularization_mode": "adaptive",
            "group_variance_lambda": 0.01,
        }
    )
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    result = fit_heterodyne_stratified_least_squares(
        model=model, c2=c2, phi=phi, config=cfg, weights=None, shuffle=False
    )
    assert len(calls) == 2
    return result, result.nlsq_diagnostics


@pytest.mark.parametrize("poisoned", [False, True])
def test_stratified_l3_gate_never_keeps_a_flagged_candidate(monkeypatch, poisoned) -> None:
    result, diag = _stratified_l3_fit(monkeypatch, poison_call=2 if poisoned else None)
    assert (diag.get("execute_layers_kind") == "L3_row_append") is (not poisoned)
    assert result.convergence_status == "converged"


@pytest.mark.parametrize("poisoned", [False, True])
def test_stratified_l3_gate_lets_an_eligible_candidate_replace_a_flagged_baseline(
    monkeypatch, poisoned
) -> None:
    # the candidate is worse than the baseline on data cost: only an ineligible baseline loses
    _, diag = _stratified_l3_fit(
        monkeypatch, poison_call=1 if poisoned else None, perturb_candidate=True
    )
    assert (diag.get("execute_layers_kind") == "L3_row_append") is poisoned


@pytest.mark.parametrize("flagged", [False, True])
def test_averaged_multistart_escape_never_adopts_a_flagged_winner(monkeypatch, flagged) -> None:
    """Every start returns the optimum, unconverged; ``flagged`` adds the backend's rejection.

    The warm fit is eligible but did not converge either, so a merely unconverged winner may
    still win on cost (R8); a flagged one never may.
    """
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq.heterodyne_adapter import INELIGIBLE_KEY
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    target = np.array([1.0, 2.0])

    class Backend:
        def __init__(self, **_kwargs):
            pass

        def fit(self, **_kwargs):
            return SimpleNamespace(
                parameters=target.copy(),
                success=False,
                message="not converged",
                convergence_reason="failed",
                metadata={INELIGIBLE_KEY: True} if flagged else {},
            )

    monkeypatch.setattr(hc, "NLSQAdapter", Backend)
    monkeypatch.setattr(hc, "NLSQWrapper", Backend)
    cfg = NLSQConfig.from_dict({"loss": "soft_l1", "multistart_n": 4, "verbose": 0})
    lb, ub = np.array([-10.0, -10.0]), np.array([10.0, 10.0])
    x, tag, _ = hc._apply_global_escape(
        "multistart",
        lambda x: np.asarray(x, dtype=np.float64) - target,
        np.array([4.0, 5.0]),
        lb,
        ub,
        cfg,
        ["a", "b"],
        cfg,
        {"c2_exp": np.zeros((1, 2)), "n_contributing_rows": 2},
        warm_success=False,
    )
    assert tag == ("multistart_warmstart_kept" if flagged else "multistart")
    np.testing.assert_array_equal(x, [4.0, 5.0] if flagged else target)


@pytest.mark.parametrize("poisoned", [False, True])
def test_stratified_l2_gate_never_keeps_a_layer_with_a_non_finite_objective(
    monkeypatch, poisoned
) -> None:
    import dataclasses

    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import hierarchical
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.heterodyne_stratified_ls import (
        fit_heterodyne_stratified_least_squares,
    )

    real_fit = hierarchical.HierarchicalOptimizer.fit

    def fit(self, *a, **k):
        result = real_fit(self, *a, **k)
        return dataclasses.replace(result, fun=math.inf) if poisoned else result

    monkeypatch.setattr(hierarchical.HierarchicalOptimizer, "fit", fit)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "loss": "soft_l1",
            "execute_layers": True,
            "enable_hierarchical": True,
            "regularization_mode": "none",
        }
    )
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    result = fit_heterodyne_stratified_least_squares(
        model=model, c2=c2, phi=phi, config=cfg, weights=None, shuffle=False
    )
    diag = result.nlsq_diagnostics
    assert (diag.get("execute_layers_kind") == "L2_hierarchical") is (not poisoned)


def test_ranker_puts_non_finite_params_and_dropped_chunks_last() -> None:
    from xpcsjax.optimization.nlsq.multistart import DROPPED_CHUNKS_NOTE

    for case in ("nan_params", "dropped_note"):
        calls: list[int] = []

        def fit(_d, x, case=case, calls=calls):
            # start 0 is poisoned but carries the lowest finite score
            bad = not calls
            calls.append(1)
            params = np.array([np.nan, np.nan]) if bad and case == "nan_params" else np.asarray(x)
            notes = [f"{DROPPED_CHUNKS_NOTE}: chunk 3"] if bad and case == "dropped_note" else []
            return SingleStartResult(
                start_idx=0,
                initial_params=np.asarray(x),
                final_params=params,
                chi_squared=1.0,
                success=True,
                recovery_actions=notes,
                data_cost=1.0 if bad else 2.0,
            )

        cfg = MultiStartConfig(
            enable=True,
            n_starts=3,
            seed=0,
            n_workers=1,
            use_screening=False,
            enable_progress_bar=False,
            verbose=0,
            ranking_loss="soft_l1",
            sampling_strategy="random",
        )
        best = run_multistart_nlsq(
            data={"c2_exp": np.zeros((1, 4))},
            bounds=np.array([[0.0, 1.0], [0.0, 1.0]]),
            config=cfg,
            single_fit_func=fit,
        ).best
        assert best.data_cost == 2.0, case
        assert np.all(np.isfinite(best.final_params)) and not best.recovery_actions, case


def _ms_cfg(loss: str, n_starts: int = 2, raise_on_total_failure: bool = False) -> MultiStartConfig:
    return MultiStartConfig(
        enable=True,
        n_starts=n_starts,
        seed=0,
        n_workers=1,
        use_screening=False,
        enable_progress_bar=False,
        verbose=0,
        ranking_loss=loss,
        sampling_strategy="random",
        raise_on_total_failure=raise_on_total_failure,
    )


@pytest.mark.parametrize(("loss", "dropped_wins"), [("soft_l1", False), ("linear", True)])
def test_all_failed_ranking_never_lets_a_dropped_chunk_start_displace_a_complete_one(
    loss: str, dropped_wins: bool
) -> None:
    from xpcsjax.optimization.nlsq.multistart import DROPPED_CHUNKS_NOTE

    calls: list[int] = []

    def fit(_d, x):
        partial = bool(calls)  # start 1 is complete, start 2 dropped chunks
        calls.append(1)
        return SingleStartResult(
            start_idx=0,
            initial_params=np.asarray(x),
            final_params=np.asarray(x),
            chi_squared=5.0 if partial else 1.0,
            success=False,
            recovery_actions=[f"{DROPPED_CHUNKS_NOTE}: chunk 3"] if partial else [],
            data_cost=2.0 if partial else 0.5,
        )

    best = run_multistart_nlsq(
        data={"c2_exp": np.zeros((1, 4))},
        bounds=np.array([[0.0, 1.0], [0.0, 1.0]]),
        config=_ms_cfg(loss),
        single_fit_func=fit,
    ).best
    # linear keeps the legacy order: the dropped start is returned so the flag is carried
    assert bool(best.recovery_actions) is dropped_wins
    assert not best.success


def test_all_failed_ranking_lets_a_dropped_chunk_start_beat_a_complete_start_of_infinite_cost() -> (
    None
):
    from xpcsjax.optimization.nlsq.multistart import DROPPED_CHUNKS_NOTE

    calls: list[int] = []

    def fit(_d, x):
        partial = bool(calls)  # start 1 is complete with an infinite cost, start 2 dropped chunks
        calls.append(1)
        return SingleStartResult(
            start_idx=0,
            initial_params=np.asarray(x),
            final_params=np.asarray(x),
            chi_squared=5.0 if partial else 1.0,
            success=False,
            recovery_actions=[f"{DROPPED_CHUNKS_NOTE}: chunk 3"] if partial else [],
            data_cost=2.0 if partial else float("inf"),
        )

    best = run_multistart_nlsq(
        data={"c2_exp": np.zeros((1, 4))},
        bounds=np.array([[0.0, 1.0], [0.0, 1.0]]),
        config=_ms_cfg("soft_l1"),
        single_fit_func=fit,
    ).best
    assert best.recovery_actions
    assert best.data_cost == 2.0


@pytest.mark.parametrize(
    ("loss", "dropped", "raise_on_total_failure", "raises"),
    [
        ("soft_l1", False, True, True),
        ("linear", False, True, False),
        ("soft_l1", True, True, False),
        ("soft_l1", False, False, False),
    ],
)
def test_zero_volume_shortcut_raises_on_a_failed_start_when_asked(
    loss: str, dropped: bool, raise_on_total_failure: bool, raises: bool
) -> None:
    from xpcsjax.optimization.nlsq.multistart import DROPPED_CHUNKS_NOTE

    def fit(_d, x):
        return SingleStartResult(
            start_idx=0,
            initial_params=np.asarray(x),
            final_params=np.asarray(x),
            chi_squared=1.0,
            success=False,
            recovery_actions=[f"{DROPPED_CHUNKS_NOTE}: chunk 3"] if dropped else [],
            data_cost=1.0,
        )

    run = lambda: run_multistart_nlsq(  # noqa: E731
        data={"c2_exp": np.zeros((1, 4))},
        bounds=np.array([[0.5, 0.5], [0.5, 0.5]]),
        config=_ms_cfg(loss, raise_on_total_failure=raise_on_total_failure),
        single_fit_func=fit,
    )
    if raises:
        with pytest.raises(RuntimeError, match="raise_on_total_failure"):
            run()
    else:
        out = run()
        assert out.strategy_used == "single_start_fallback" and not out.best.success


def test_hybrid_streaming_multistart_starts_stay_unscored(monkeypatch, caplog) -> None:
    """Hybrid streaming does not solve the configured loss yet (stage 2): its starts are unscored."""
    import logging

    from xpcsjax.config import ConfigManager
    from xpcsjax.optimization.nlsq import core

    base, plain_cm, wrapper = _stratified_cm("soft_l1", multi_start=True)
    raw = plain_cm.config
    raw["optimization"]["nlsq"].update(
        {"use_streaming": True, "hybrid_streaming": {"enable": True}}
    )
    cm = ConfigManager(config_override=raw)
    monkeypatch.setattr(wrapper, "STRATIFIED_LS_MIN_POINTS", 1)
    hybrid_calls: list[int] = []

    def hybrid(self, **kwargs):
        hybrid_calls.append(1)
        x = np.asarray(kwargs["initial_params"], dtype=np.float64)
        return x, np.eye(x.size), {"success": True, "nit": 1}

    monkeypatch.setattr(wrapper.NLSQWrapper, "_fit_with_stratified_hybrid_streaming", hybrid)
    seen: list = []
    real = core.run_multistart_nlsq

    def spy(*a, **k):
        out = real(*a, **k)
        seen.append(out)
        return out

    monkeypatch.setattr(core, "run_multistart_nlsq", spy)
    data = base._synthetic_data("static_isotropic", n_t=10, n_phi=3)
    with caplog.at_level(logging.WARNING):
        core.fit_nlsq_jax(data, cm, use_adapter=False)
    assert hybrid_calls, "the hybrid-streaming branch did not run"
    assert seen and all(r.data_cost is None for r in seen[-1].all_results)
    assert any(
        "not loss-aware" in r.getMessage() and "soft_l1" in r.getMessage() for r in caplog.records
    )


def _tag_backend_results(monkeypatch, tag):
    """Let ``tag(metadata)`` edit the metadata of every real joint solve (adapter backend)."""
    from xpcsjax.optimization.nlsq import heterodyne_constant_mode as hcm
    from xpcsjax.optimization.nlsq import heterodyne_core as hc

    for name in ("NLSQAdapter", "NLSQWrapper"):

        class Tagged(getattr(hc, name)):  # type: ignore[misc]
            def fit(self, *a, **k):
                res = super().fit(*a, **k)
                tag(res.metadata)
                return res

        monkeypatch.setattr(hc, name, Tagged)
        monkeypatch.setattr(hcm, name, Tagged)


def _nested_streaming_run(monkeypatch, streaming_starts: set[int]):
    """Nested two_component multistart on real fits; the joint solves of the starts numbered in
    ``streaming_starts`` (1-based) are labelled as the STREAMING tier's, which minimizes the loss.
    """
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_multistart as hm
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    start = {"k": 0}
    real_fit = hm.fit_nlsq_multi_phi

    def counting(*a, **k):
        start["k"] += 1
        return real_fit(*a, **k)

    def tag(metadata):
        if start["k"] in streaming_starts:
            metadata["strategy"] = "streaming"

    _tag_backend_results(monkeypatch, tag)
    monkeypatch.setattr(hm, "fit_nlsq_multi_phi", counting)
    seen: list = []
    real_run = hm.run_multistart_nlsq

    def spy(*a, **k):
        seen.append(real_run(*a, **k))
        return seen[-1]

    monkeypatch.setattr(hm, "run_multistart_nlsq", spy)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": "averaged"})
    cfg.loss = "soft_l1"
    ms_cfg = hm.build_multistart_config(
        {"enable": True, "n_starts": 2, "use_screening": False, "refine_top_k": 0}
    )
    hm.fit_nlsq_multistart_heterodyne(model, c2, phi, cfg, None, ms_cfg)
    return seen[-1]


def test_a_streaming_tier_start_is_scored_like_any_other(monkeypatch) -> None:
    # The STREAMING tier minimizes the configured loss (Task 10): its start carries a data cost.
    out = _nested_streaming_run(monkeypatch, {1})
    costs = [r.data_cost for r in out.all_results]
    assert all(c is not None and math.isfinite(c) for c in costs), costs
    assert out.best.data_cost is not None


def test_all_streaming_tier_starts_are_scored_and_do_not_warn(monkeypatch, caplog) -> None:
    with caplog.at_level("WARNING"):
        out = _nested_streaming_run(monkeypatch, set(range(1, 20)))
    assert all(r.data_cost is not None for r in out.all_results)
    assert not any("not loss-aware" in m for m in caplog.messages)


_SENTINEL_COST = 12345.0


def _flat_streaming_run(
    monkeypatch,
    mode: str,
    streaming_starts: set[int] | None,
    *,
    label: tuple[str, object] = ("strategy", "streaming"),
    adopt: bool = False,
    public: list | None = None,
):
    """Flat two_component multistart on real fits; ``streaming_starts`` (1-based) are labelled as
    the STREAMING tier's, which minimizes the loss. ``None`` labels every solve, the plain solve and
    the default fit included. Every start counts as converged, so the ranking is what is seen.

    ``_loss_data_cost`` returns a constant, so a keep-better that compares on the configured cost
    is visible in the recorded ``_escape_keeps_candidate`` arguments. ``label`` is the metadata
    entry set on a labelled solve; ``adopt`` makes the escape keep the multistart winner;
    ``public`` receives the public result.
    """
    from dataclasses import replace

    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    start = {"k": 0}

    def tag(metadata):
        if streaming_starts is None or start["k"] in streaming_starts:
            metadata[label[0]] = label[1]

    _tag_backend_results(monkeypatch, tag)
    seen: list = []
    real_run = hc.run_multistart_nlsq

    def spy(*a, **k):
        fit = k["single_fit_func"]

        def counting(data, x):
            start["k"] += 1
            return replace(fit(data, x), success=True)

        k["single_fit_func"] = counting
        seen.append(real_run(*a, **k))
        start["k"] = -1  # the default fit after the run is not a start
        return seen[-1]

    monkeypatch.setattr(hc, "run_multistart_nlsq", spy)
    compared: list[tuple[float, float]] = []
    real_keep = hc._escape_keeps_candidate

    def keep(*a, **k):
        # the escapes' keep-better only; the floor inside each solve compares solve vs its x0
        if sys._getframe(1).f_code.co_name in ("_fit_joint_multistart", "_apply_global_escape"):
            compared.append((*a, *k.values()))
            if adopt:
                return True
        return real_keep(*a, **k)

    monkeypatch.setattr(hc, "_escape_keeps_candidate", keep)
    monkeypatch.setattr(hc, "_loss_data_cost", lambda *a, **k: _SENTINEL_COST)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": mode,
            "multistart": True,
            "multistart_n": 2,
        }
    )
    cfg.loss = "soft_l1"
    result = hc.fit_nlsq_multi_phi(model, c2, phi, cfg, weights=None)
    if public is not None:
        public.append(result)
    return seen[-1], compared


@pytest.mark.parametrize("mode", ["individual", "averaged", "constant"])
def test_an_adopted_flat_multistart_winner_keeps_its_chunked_gls_marker(monkeypatch, mode) -> None:
    from xpcsjax.optimization.nlsq.chunked_gls import CHUNKED_GLS_KEY, CHUNKED_GLS_NOTE

    public: list = []
    # every start's solve was chunked; the plain solve and the default fit were not
    out, _ = _flat_streaming_run(
        monkeypatch, mode, {1, 2}, label=(CHUNKED_GLS_KEY, True), adopt=True, public=public
    )
    (result,) = public
    assert result.nlsq_diagnostics["global_escape"] == "multistart"
    assert out.best.approximation_markers.get(CHUNKED_GLS_KEY) is True
    assert result.nlsq_diagnostics.get(CHUNKED_GLS_KEY) is True
    assert CHUNKED_GLS_NOTE in result.recovery_actions


@pytest.mark.parametrize("mode", ["individual", "averaged", "constant"])
def test_flat_multistart_streaming_tier_start_is_scored_like_any_other(monkeypatch, mode) -> None:
    out, _ = _flat_streaming_run(monkeypatch, mode, {1})
    assert all(r.data_cost is not None for r in out.all_results), out.all_results
    assert out.best.data_cost is not None


@pytest.mark.parametrize("mode", ["individual", "averaged", "constant"])
def test_flat_multistart_all_streaming_is_scored_and_keeps_better_on_the_loss(
    monkeypatch, caplog, mode
) -> None:
    with caplog.at_level("WARNING"):
        out, compared = _flat_streaming_run(monkeypatch, mode, None)
    assert all(r.data_cost is not None for r in out.all_results)
    assert not any("not loss-aware" in m for m in caplog.messages)
    # every side is scored, so the escape's keep-better compares on the configured loss cost
    assert compared and all(_SENTINEL_COST in pair for pair in compared), compared


def test_flat_individual_multistart_compares_on_the_loss_against_a_streaming_default(
    monkeypatch,
) -> None:
    out, compared = _flat_streaming_run(monkeypatch, "individual", {-1})  # the default fit only
    assert all(r.data_cost is not None for r in out.all_results)
    assert compared and all(_SENTINEL_COST in pair for pair in compared), compared


@pytest.mark.parametrize("side", ["warm", "candidate"])
def test_multistart_escape_compares_on_chi2_when_either_side_is_unscored(
    monkeypatch, side: str
) -> None:
    from xpcsjax.optimization.nlsq import heterodyne_core as hc

    monkeypatch.setattr(hc, "_warmstart_auto_skip_decision", lambda *a, **k: (False, 0.0))
    scored_candidate = side != "candidate"
    monkeypatch.setattr(
        hc,
        "_multistart_joint_candidate",
        lambda *a, **k: (np.array([1.0]), True, scored_candidate),
    )
    cfg = _escape_cfg("soft_l1")
    fn = _table_fn({0.0: R_A, 1.0: R_B})
    _, got, _ = hc._apply_global_escape(
        "multistart",
        fn,
        np.array([0.0]),
        np.array([-1.0]),
        np.array([2.0]),
        cfg,
        ["p"],
        cfg,
        {},
        warm_loss_aware=side != "warm",
    )
    # R_B wins on soft_l1 (see the scored case above); on chi^2 the warm start R_A is kept
    assert got == "multistart_warmstart_kept"


@pytest.mark.parametrize("mode", ["individual", "averaged", "constant"])
def test_a_rejected_multistart_challenger_keeps_the_chunked_marker_of_the_retained_fit(
    monkeypatch, mode
) -> None:
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq.chunked_gls import CHUNKED_GLS_KEY, CHUNKED_GLS_NOTE
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    _tag_backend_results(monkeypatch, lambda metadata: metadata.update({CHUNKED_GLS_KEY: True}))
    # The challenger always loses: no candidate (averaged/constant), a non-finite best start
    # (individual), so the warm or default fit supplies the returned parameters.
    monkeypatch.setattr(hc, "_multistart_joint_candidate", lambda *a, **k: (None, False, True))
    real_run = hc.run_multistart_nlsq

    def losing(*a, **k):
        from dataclasses import replace

        out = real_run(*a, **k)
        nan = np.full_like(np.asarray(out.best.final_params, dtype=np.float64), np.nan)
        return replace(out, best=replace(out.best, final_params=nan))

    monkeypatch.setattr(hc, "run_multistart_nlsq", losing)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": mode,
            "multistart": True,
            "multistart_n": 2,
        }
    )
    result = hc.fit_nlsq_multi_phi(model, c2, phi, cfg, weights=None)
    assert result.nlsq_diagnostics["global_escape"].endswith(("_warmstart_kept", "_default_kept"))
    assert result.nlsq_diagnostics.get(CHUNKED_GLS_KEY) is True
    assert CHUNKED_GLS_NOTE in result.recovery_actions


def _dispatch_one_angle(monkeypatch, *, engine_native_inf=False, engine_cost=None, other_cost):
    """Run ``_fit_nlsq_heterodyne`` with one angle; both fits are real fits of one fixture.

    ``engine_native_inf`` poisons the engine solve's native cost; ``engine_cost`` (a callable)
    and ``other_cost`` rewrite the carried configured cost of each fit.
    """
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization import nlsq
    from xpcsjax.optimization.nlsq import heterodyne_adapter as adapter
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq import heterodyne_engine_route as route
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.robust_loss import COST_ATTR

    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": "individual"})
    cfg.loss = "soft_l1"
    real_engine, real_run, real_multi = (
        route.fit_two_component_via_engine,
        adapter._run_curve_fit,
        hc.fit_nlsq_multi_phi,
    )

    def poisoned(**k):
        raw = real_run(**k)
        raw["cost"] = math.inf
        return raw

    def engine(*_a, **_k):
        m, c2, phi = make_synthetic_two_component(n_phi=1, n_t=12)
        if engine_native_inf:
            monkeypatch.setattr(adapter, "_run_curve_fit", poisoned)
        try:
            r = real_engine(m, c2, phi, cfg, None)
        finally:
            monkeypatch.setattr(adapter, "_run_curve_fit", real_run)
        if engine_cost is not None:
            r.__dict__[COST_ATTR] = engine_cost(r.__dict__[COST_ATTR])
        return r

    def other(*_a, **_k):
        m, c2, phi = make_synthetic_two_component(n_phi=1, n_t=12)
        r = real_multi(m, c2, phi, cfg, None)
        r.__dict__[COST_ATTR] = other_cost(r.__dict__[COST_ATTR])
        return r

    monkeypatch.setattr(route, "fit_two_component_via_engine", engine)
    monkeypatch.setattr(hc, "fit_nlsq_multi_phi", other)
    config = SimpleNamespace(
        config={
            "analysis_mode": "two_component",
            "analyzer_parameters": {
                "dt": 0.1,
                "time_unit": "seconds",
                "frame_step": 1,
                "start_frame": 1,
                "end_frame": 16,
                "scattering": {"wavevector_q": 0.0054},
                "geometry": {"stator_rotor_gap": 2.0e6},
            },
            "optimization": {"nlsq": {"loss": "soft_l1"}},
        }
    )
    out = nlsq._fit_nlsq_heterodyne({"c2": np.ones((16, 16)), "phi": np.array([0.0])}, config)
    return out, (out.device_info or {}).get("adapter", "")


def test_single_angle_dispatch_never_keeps_an_engine_fit_the_backend_flagged(monkeypatch):
    # the converged other fit carries the higher cost; the engine fit is ineligible
    out, kept = _dispatch_one_angle(
        monkeypatch, engine_native_inf=True, other_cost=lambda c: c * 1.5
    )
    assert "engine_route" not in kept
    assert out.convergence_status == "converged"


def test_single_angle_dispatch_with_both_fits_eligible_keeps_the_lower_cost(monkeypatch):
    out, kept = _dispatch_one_angle(monkeypatch, other_cost=lambda c: c * 1.5)
    assert "engine_route" in kept
    assert out.convergence_status == "converged"


def test_single_angle_dispatch_with_neither_fit_eligible_is_failed(monkeypatch):
    out, _ = _dispatch_one_angle(
        monkeypatch, engine_cost=lambda _c: math.inf, other_cost=lambda _c: math.inf
    )
    assert out.convergence_status == "failed"


def test_both_backends_mark_an_ineligible_result_with_the_one_shared_flag(monkeypatch) -> None:
    from xpcsjax.optimization.nlsq.heterodyne_adapter import flagged_ineligible

    assert flagged_ineligible(_adapter_fit(monkeypatch, "soft_l1", math.inf))
    assert not flagged_ineligible(_adapter_fit(monkeypatch, "soft_l1", 0.01))
    assert not flagged_ineligible(SimpleNamespace(metadata=None))


def test_multistart_escape_never_adopts_a_failed_winner_over_the_warm_start(monkeypatch) -> None:
    from xpcsjax.optimization.nlsq import heterodyne_core as hc

    monkeypatch.setattr(hc, "_warmstart_auto_skip_decision", lambda *a, **k: (False, 0.0))
    cfg = _escape_cfg("soft_l1")
    fn = _table_fn({0.0: R_A, 1.0: R_B})  # the winner (1.0) has the lower finite cost
    # (winner converged, warm start converged) -> what is kept. A failed winner is gated out only
    # against a converged warm start; when the warm start also failed they compare by cost.
    cases = [
        (True, True, "multistart"),
        (False, True, "multistart_warmstart_kept"),
        (False, False, "multistart"),
    ]
    for converged, warm_ok, tag in cases:
        monkeypatch.setattr(
            hc,
            "_multistart_joint_candidate",
            lambda *a, _c=converged, **k: (np.array([1.0]), _c, True),
        )
        _, got, _ = hc._apply_global_escape(
            "multistart",
            fn,
            np.array([0.0]),
            np.array([-1.0]),
            np.array([2.0]),
            cfg,
            ["p"],
            cfg,
            {},
            warm_success=warm_ok,
        )
        assert got == tag


@pytest.mark.parametrize(
    ("default_ok", "kept"), [(True, "multistart_default_kept"), (False, "multistart")]
)
def test_flat_multistart_failed_best_never_displaces_the_converged_default(
    monkeypatch, default_ok: bool, kept: str
) -> None:
    from dataclasses import replace

    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    real = hc.run_multistart_nlsq
    best_x: list = []

    def failed_best(*a, **k):
        out = real(*a, **k)
        best_x.append(np.asarray(out.best.final_params, dtype=float))
        return replace(out, best=replace(out.best, success=False))  # as the adapter flags it

    # the failed best has a finite recomputed cost far below everything else
    monkeypatch.setattr(hc, "run_multistart_nlsq", failed_best)
    monkeypatch.setattr(
        hc,
        "_loss_data_cost",
        lambda x, native, fn, loss, objective_fn=None: (
            0.0 if best_x and np.array_equal(x, best_x[-1]) else 5.0
        ),
    )
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=14)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "multistart": True,
            "multistart_n": 3,
        }
    )
    cfg.loss = "soft_l1"
    real_default = hc._fit_joint_multi_phi

    def default_fit(*a, **k):
        status = "converged" if default_ok else "failed"
        out = copy.copy(real_default(*a, **k))  # a copy keeps the stamped cost (R6 provenance)
        out.convergence_status = status
        return out

    monkeypatch.setattr(hc, "_fit_joint_multi_phi", default_fit)
    result = hc.fit_nlsq_multi_phi(model, c2, phi, cfg, weights=None)
    # a converged default survives a failed best; a failed default is beaten by a lower cost
    assert result.nlsq_diagnostics["global_escape"] == kept


def test_data_cost_counts_data_rows_only_and_rejects_ineligible_candidates() -> None:
    from xpcsjax.optimization.nlsq.robust_loss import data_cost

    penalty_row = np.array([50.0])
    with_penalty = lambda x: np.concatenate([R_B, penalty_row])  # noqa: E731
    data_only = lambda x: R_B  # noqa: E731
    p = np.array([0.0])
    # the solver's own (penalised) residual is not what is ranked: the data rows are
    assert data_cost(p, None, data_only, "soft_l1") == host_cost(R_B, "soft_l1")
    assert data_cost(p, None, with_penalty, "soft_l1") > data_cost(p, None, data_only, "soft_l1")
    assert math.isinf(data_cost(np.array([np.nan]), None, data_only, "soft_l1"))
    assert math.isinf(data_cost(p, math.inf, data_only, "soft_l1"))
    assert math.isinf(data_cost(p, None, lambda x: R_BAD, "soft_l1"))
    assert math.isinf(data_cost(p, None, lambda x: np.full(4, 1e200), "soft_l1"))


# ---------------------------------------------------------------------------------------------
# two_component public dispatcher: the multistart ranker sees the configured loss and cost
# ---------------------------------------------------------------------------------------------
def _spy_multistart(monkeypatch, converge: bool = False):
    """Record the starts of the joint multistart; ``converge`` marks scored starts converged.

    The synthetic fixture's degenerate starts often stop on their evaluation budget; with
    ``converge`` every start that carries a finite cost counts as converged, so the ranking
    itself (not the fixture's convergence luck) is what the test observes.
    """
    from dataclasses import replace

    from xpcsjax.optimization.nlsq import heterodyne_core as hc

    seen: list = []
    real = hc.run_multistart_nlsq

    def spy(*a, **k):
        starts: list[SingleStartResult] = []
        fit = k["single_fit_func"]

        def recording(data, start):
            res = fit(data, start)
            if converge and res.data_cost is not None and math.isfinite(res.data_cost):
                res = replace(res, success=True)
            starts.append(res)
            return res

        k["single_fit_func"] = recording
        out = real(*a, **k)
        seen.append((k["config"], starts, out))
        return out

    monkeypatch.setattr(hc, "run_multistart_nlsq", spy)
    return seen


@pytest.mark.parametrize("mode", ["individual", "averaged", "constant"])
def test_two_component_flat_multistart_ranks_on_the_configured_cost(monkeypatch, mode) -> None:
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_multi_phi

    seen = _spy_multistart(monkeypatch, converge=True)

    # A configured cost whose order is OPPOSITE to the sum of squares: the winner can then only
    # follow the cost the producers carry, never chi^2.
    def reversed_cost(x, native, residual_fn, loss, objective_fn=None):
        ssr = float(np.sum(np.asarray(residual_fn(x), dtype=np.float64) ** 2))
        return 1.0 / (1.0 + ssr) if math.isfinite(ssr) else math.inf

    monkeypatch.setattr(hc, "_loss_data_cost", reversed_cost)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=14)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": mode,
            "multistart": True,
            "multistart_n": 3,
        }
    )
    cfg.loss = "soft_l1"
    result = fit_nlsq_multi_phi(model, c2, phi, cfg, weights=None)
    ms_config, starts, out = seen[-1]
    assert ms_config.ranking_loss == "soft_l1"
    scored = [s for s in starts if s.success and s.data_cost is not None]
    assert len(scored) >= 2 and len({round(s.data_cost, 12) for s in scored}) >= 2
    assert out.best.data_cost == min(s.data_cost for s in scored)
    assert out.best.chi_squared == max(s.chi_squared for s in scored)  # the highest SSR wins
    # the public status follows the winner when it is the kept vector
    assert result.nlsq_diagnostics["global_escape"].startswith("multistart")
    if result.nlsq_diagnostics["global_escape"] == "multistart":
        assert result.success is out.best.success


@pytest.mark.parametrize("mode", ["individual", "averaged"])
def test_two_component_multistart_with_no_valid_score_is_failed_and_never_kept(
    monkeypatch, mode
) -> None:
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    seen = _spy_multistart(monkeypatch)
    monkeypatch.setattr(hc, "_loss_data_cost", lambda *a, **k: math.inf)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=14)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": mode,
            "multistart": True,
            "multistart_n": 3,
        }
    )
    cfg.loss = "soft_l1"
    result = hc.fit_nlsq_multi_phi(model, c2, phi, cfg, weights=None)
    _, _, out = seen[-1]
    assert out.best.success is False  # even under raise_on_total_failure=False
    assert out.n_successful == 0
    # the winner is not adopted (individual keeps the default fit, averaged the warm start)
    assert result.nlsq_diagnostics["global_escape"] in {
        "multistart_default_kept",
        "multistart_warmstart_kept",
    }


# ---------------------------------------------------------------------------------------------
# two_component single-angle comparison and the nested ``multi_start.enable`` route
# ---------------------------------------------------------------------------------------------
def _fit_result(tag: float, r: np.ndarray, loss: str | None = "soft_l1"):
    """Return a real result for ``tag`` carrying the cost of ``r`` (none when ``loss`` is None)."""
    from xpcsjax.optimization.nlsq.results import OptimizationResult
    from xpcsjax.optimization.nlsq.robust_loss import stamp_cost

    res = OptimizationResult(
        parameters=np.array([tag]),
        uncertainties=np.zeros(1),
        covariance=np.eye(1),
        chi_squared=_ssr(r),
        reduced_chi_squared=1.0,
        convergence_status="converged",
        iterations=1,
        execution_time=0.0,
        device_info={},
        nlsq_diagnostics={},
    )
    if loss is not None:
        stamp_cost(res, r, loss, loss_aware=True)
    return res


def _single_angle_dispatch(monkeypatch, loss: str, engine, other):
    from xpcsjax.optimization import nlsq
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq import heterodyne_engine_route as route

    monkeypatch.setattr(route, "fit_two_component_via_engine", lambda *a, **k: engine)
    monkeypatch.setattr(hc, "fit_nlsq_multi_phi", lambda *a, **k: other)
    config = SimpleNamespace(
        config={
            "analysis_mode": "two_component",
            "analyzer_parameters": {
                "dt": 0.1,
                "time_unit": "seconds",
                "frame_step": 1,
                "start_frame": 1,
                "end_frame": 16,
                "scattering": {"wavevector_q": 0.0054},
                "geometry": {"stator_rotor_gap": 2.0e6},
            },
            "optimization": {"nlsq": {"loss": loss}},
        }
    )
    c2 = np.ones((16, 16))
    return nlsq._fit_nlsq_heterodyne({"c2": c2, "phi": np.array([0.0])}, config)


@pytest.mark.parametrize(("loss", "winner"), [("soft_l1", 2.0), ("linear", 1.0)])
def test_single_angle_comparison_keeps_the_lower_configured_cost(
    monkeypatch, loss: str, winner: float
) -> None:
    from xpcsjax.optimization.nlsq.robust_loss import COST_ATTR

    engine = _fit_result(1.0, R_A, loss)
    other = _fit_result(2.0, R_B, loss)
    result = _single_angle_dispatch(monkeypatch, loss, engine, other)
    assert result.parameters[0] == winner
    assert COST_ATTR not in result.__dict__


@pytest.mark.parametrize(
    ("engine_args", "other_args", "winner"),
    [
        # the cost-less fit has the LOWER chi^2 (R_A) yet the scored fit (R_B) wins
        ((1.0, R_A, None), (2.0, R_B, "soft_l1"), 2.0),
        ((1.0, R_B, "soft_l1"), (2.0, R_A, None), 1.0),
        # neither fit has a cost: the chi^2 comparison as before
        ((1.0, R_B, None), (2.0, R_A, None), 2.0),
        ((1.0, R_A, None), (2.0, R_B, None), 1.0),
    ],
    ids=[
        "engine-unscored",
        "other-unscored",
        "none-scored-other-lower",
        "none-scored-engine-lower",
    ],
)
def test_single_angle_unscored_fit_ranks_below_a_scored_one(
    monkeypatch, engine_args, other_args, winner: float
) -> None:
    result = _single_angle_dispatch(
        monkeypatch, "soft_l1", _fit_result(*engine_args), _fit_result(*other_args)
    )
    assert result.parameters[0] == winner


def test_single_angle_non_finite_cost_is_ineligible(monkeypatch) -> None:
    # a non-finite cost is ineligible (not unscored): the finite-cost fit wins even with a
    # higher chi^2
    engine = _fit_result(1.0, np.array([np.nan] + [0.0] * 9), "soft_l1")
    other = _fit_result(2.0, R_B, "soft_l1")
    assert _single_angle_dispatch(monkeypatch, "soft_l1", engine, other).parameters[0] == 2.0


_NAN_R = np.array([np.nan] + [0.0] * 9)  # stamps an ineligible (inf) cost


@pytest.mark.parametrize(
    ("engine_args", "other_args", "winner"),
    [
        # a valid unscored fit beats an ineligible scored one, in both orders
        ((1.0, _NAN_R, "soft_l1"), (2.0, R_B, None), 2.0),
        ((1.0, R_B, None), (2.0, _NAN_R, "soft_l1"), 1.0),
    ],
    ids=["engine-ineligible", "other-ineligible"],
)
def test_single_angle_unscored_fit_beats_an_ineligible_one(
    monkeypatch, engine_args, other_args, winner: float
) -> None:
    result = _single_angle_dispatch(
        monkeypatch, "soft_l1", _fit_result(*engine_args), _fit_result(*other_args)
    )
    assert result.parameters[0] == winner
    assert result.convergence_status == "converged"  # one fit is valid: not failed
    assert np.isfinite(result.chi_squared)


def test_flat_individual_multistart_unscored_best_beats_an_ineligible_default(monkeypatch) -> None:
    from dataclasses import replace

    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.robust_loss import COST_ATTR

    start = {"k": 0}

    def tag(metadata):
        if start["k"] >= 1:  # every start is the STREAMING tier's: the best is unscored
            metadata["strategy"] = "streaming"

    _tag_backend_results(monkeypatch, tag)
    real_run = hc.run_multistart_nlsq

    def spy(*a, **k):
        fit = k["single_fit_func"]

        def counting(data, x):
            start["k"] += 1
            return replace(fit(data, x), success=True)

        k["single_fit_func"] = counting
        out = real_run(*a, **k)
        start["k"] = -1  # the default fit after the run is not a start
        # the valid best sits at its start point: a higher chi^2 than the default fit
        return replace(out, best=replace(out.best, final_params=out.best.initial_params))

    real_default = hc._fit_joint_multi_phi

    def default_fit(*a, **k):
        out = real_default(*a, **k)
        if start["k"] == -1:  # the default fit: scored, but its backend rejected it
            out = copy.copy(out)
            out.__dict__[COST_ATTR] = math.inf
            out.convergence_status = "failed"
        return out

    monkeypatch.setattr(hc, "run_multistart_nlsq", spy)
    monkeypatch.setattr(hc, "_fit_joint_multi_phi", default_fit)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "multistart": True,
            "multistart_n": 2,
        }
    )
    cfg.loss = "soft_l1"
    result = hc.fit_nlsq_multi_phi(model, c2, phi, cfg, weights=None)
    assert result.nlsq_diagnostics["global_escape"] == "multistart"


@pytest.mark.parametrize("route", ["joint", "engine"])
@pytest.mark.parametrize("mode", ["individual", "averaged", "constant"])
def test_real_result_builders_stamp_the_cost_of_their_own_residual(mode, route) -> None:
    """Real fits (no stubs): the stamped vector is in the coordinates its residual expects.

    The fixture's residuals are small, so the soft_l1 cost of a correctly stamped fit is close to
    its chi-squared (rho(z) ~ z); a vector in the wrong layout would give an unrelated cost.
    """
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_multi_phi
    from xpcsjax.optimization.nlsq.heterodyne_engine_route import fit_two_component_via_engine
    from xpcsjax.optimization.nlsq.robust_loss import COST_ATTR, ranking_costs, take_cost

    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": mode})
    cfg.loss = "soft_l1"
    fit = fit_nlsq_multi_phi if route == "joint" else fit_two_component_via_engine
    with ranking_costs():
        result = fit(model, c2, phi, cfg, None)
    cost = take_cost(result)
    assert cost is not None and math.isfinite(cost) and cost > 0.0
    assert cost == pytest.approx(result.chi_squared, rel=0.05)
    assert COST_ATTR not in result.__dict__
    # outside ranking_costs() nothing is attached
    plain = fit(*(make_synthetic_two_component(n_phi=3, n_t=12)[:1]), c2, phi, cfg, None)
    assert take_cost(plain) is None


def _nested_run(monkeypatch, loss: str, costs: list[np.ndarray | None]):
    """Run the nested multistart with a fit stub; return ``(result, model, calls)``."""
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_multistart as hm
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.robust_loss import stamp_cost

    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=10)
    pm = model.param_manager
    calls: list[np.ndarray] = []

    def stub(model_, c2_, phi_, cfg_, weights_):
        k = len(calls) + 1
        calls.append(np.array(pm.get_initial_values(), dtype=float))
        model_.scaling.contrast[:] = 0.1 * k
        model_.scaling.offset[:] = 1.0 + 0.01 * k
        residual = costs[min(k, len(costs)) - 1]
        res = _fit_result(float(k), R_A if residual is None else residual, None)
        if residual is not None:
            stamp_cost(res, residual, loss, loss_aware=True)
        return res

    monkeypatch.setattr(hm, "fit_nlsq_multi_phi", stub)
    cfg = NLSQConfig(loss=loss)
    ms_cfg = hm.build_multistart_config(
        {"enable": True, "n_starts": 2, "use_screening": False, "refine_top_k": 0}
    )
    result = hm.fit_nlsq_multistart_heterodyne(model, c2, phi, cfg, None, ms_cfg)
    return result, model, calls


def test_nested_multistart_returns_the_cached_winner_and_restores_the_model(monkeypatch) -> None:
    # three starts: call 2 (R_B) has the lower soft_l1 cost; a repeat call would be worse
    result, model, calls = _nested_run(monkeypatch, "soft_l1", [R_A, R_B, R_A * 1.1])
    assert result.parameters[0] == 2.0  # the winner as fitted, not a rerun
    assert len(calls) == 3  # one fit per start, no rerun
    np.testing.assert_allclose(model.scaling.contrast, 0.2)
    np.testing.assert_allclose(model.scaling.offset, 1.02)
    np.testing.assert_array_equal(model.param_manager.get_initial_values(), calls[1])
    assert result.success


def test_nested_multistart_keeps_the_rerun_under_linear(monkeypatch) -> None:
    result, _, calls = _nested_run(monkeypatch, "linear", [R_A, R_B, R_A * 1.1])
    # the linear winner is call 1 (R_A), refit once more from its seed
    assert len(calls) == 4
    np.testing.assert_array_equal(calls[3], calls[0])
    assert result.parameters[0] == 4.0


def test_nested_multistart_is_failed_when_no_start_has_a_valid_cost(monkeypatch) -> None:
    bad = np.array([np.nan, 1.0])
    result, _, _ = _nested_run(monkeypatch, "soft_l1", [bad, bad, bad])
    assert result.success is False


# ---------------------------------------------------------------------------------------------
# NLSQAdapter: the native objective is validated before the builder drops it
# ---------------------------------------------------------------------------------------------
def _adapter_fit(monkeypatch, loss: str, native_cost: float):
    import jax.numpy as jnp

    from xpcsjax.optimization.nlsq import heterodyne_adapter as adapter
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    actual = adapter._run_curve_fit

    def claim_success(**kwargs):
        raw = actual(**kwargs)
        raw.cost = native_cost  # finite parameters and residuals, a different native objective
        return raw

    monkeypatch.setattr(adapter, "_run_curve_fit", claim_success)
    target = jnp.array([1.0, 2.0, 3.05])
    return adapter.NLSQAdapter(parameter_names=["a", "b"]).fit(
        residual_fn=lambda p: jnp.array([p[0], p[1], p[0] + p[1]]) - target,
        initial_params=np.array([0.5, 0.5]),
        bounds=(np.zeros(2), np.full(2, 5.0)),
        config=NLSQConfig(loss=loss),
    )


def test_adapter_rejects_a_success_claim_with_a_non_finite_native_cost(monkeypatch) -> None:
    res = _adapter_fit(monkeypatch, "soft_l1", math.inf)
    assert not res.success
    assert np.all(np.isfinite(res.parameters))  # finite parameters; the objective is the problem


def test_adapter_accepts_the_same_fit_with_a_finite_native_cost(monkeypatch) -> None:
    assert _adapter_fit(monkeypatch, "soft_l1", 0.01).success


# ---------------------------------------------------------------------------------------------
# recovery.py and the no-recovery route: one candidate validation
# ---------------------------------------------------------------------------------------------
_X = np.arange(4.0)
_Y = 2.0 + 3.0 * _X


def _model_fn(x, a, b):
    """Return the line, non-finite for ``a > 2.5`` and overflowing for ``a`` in (2.2, 2.5]."""
    y = a + b * x
    y = np.where(a > 2.5, np.nan, y)
    return np.where((a > 2.2) & (a <= 2.5), 1e200, y)


def _recover(popts, loss, pcov, strategy=None, infos=None):
    import logging

    from xpcsjax.optimization.nlsq.fallback_chain import OptimizationStrategy
    from xpcsjax.optimization.nlsq.recovery import execute_with_recovery

    queue = list(popts)
    info_queue = list(infos or [{}] * len(popts))

    def solver(*_a, **_k):
        return np.asarray(queue.pop(0), dtype=float), pcov

    return execute_with_recovery(
        _model_fn,
        _X,
        _Y,
        np.array([1.0, 1.0]),
        None,
        strategy or OptimizationStrategy.STANDARD,
        logging.getLogger("test_unified_loss_comparisons"),
        loss,
        "jac",
        lambda result, _strategy: (*result, dict(info_queue.pop(0))),
        solver,
        solver,
    )


_USABLE = np.diag([0.1, 0.2])
_UNUSABLE = np.full((2, 2), np.inf)


@pytest.mark.parametrize("pcov", [_USABLE, _UNUSABLE], ids=["usable-cov", "unusable-cov"])
@pytest.mark.parametrize("popt", [[3.0, 3.0], [2.4, 3.0]], ids=["non-finite", "huge-finite"])
@pytest.mark.parametrize("loss", ["soft_l1", "arctan"])
def test_recovery_refuses_a_candidate_without_a_finite_data_residual(pcov, popt, loss) -> None:
    # arctan bounds every residual's cost, so a 1e200 residual would otherwise look finite
    _, _, info, actions, status = _recover([popt] * 3, loss, pcov)
    assert status == "failed"
    assert actions[-1] == "non_finite_residual_after_all_retries"
    assert not info.get("covariance_is_placeholder")


@pytest.mark.parametrize(
    ("pcov", "status", "last_action"),
    [
        (_USABLE, "converged", None),
        # legacy: an unusable covariance needs a finite cost, which the nan residual denies
        (_UNUSABLE, "failed", "unusable_covariance_after_all_retries"),
    ],
    ids=["usable-cov", "unusable-cov"],
)
def test_recovery_linear_keeps_its_legacy_outcome(pcov, status, last_action) -> None:
    _, _, _, actions, got = _recover([[3.0, 3.0]] * 3, "linear", pcov)
    assert got == status
    assert "non_finite_residual_after_all_retries" not in actions
    if last_action:
        assert actions[-1] == last_action


def test_recovery_prefers_an_earlier_eligible_attempt_over_an_ineligible_last_one() -> None:
    popt, _, info, _, status = _recover([[2.0, 3.1], [3.0, 3.0], [3.0, 3.0]], "soft_l1", _UNUSABLE)
    assert status == "converged"
    np.testing.assert_array_equal(popt, [2.0, 3.1])
    assert info["covariance_is_placeholder"] is True


@pytest.mark.parametrize(
    ("order", "winner"),
    [
        # complete attempt first, cheaper dropped-chunk attempt after
        ([([2.0, 3.1], {}), ([2.0, 3.0], {"dropped_chunks": ["c1"]})], [2.0, 3.1]),
        # reversed: the dropped-chunk attempt first
        ([([2.0, 3.0], {"dropped_chunks": ["c1"]}), ([2.0, 3.1], {})], [2.0, 3.1]),
    ],
    ids=["complete-first", "dropped-first"],
)
def test_recovery_gives_complete_attempts_priority_over_dropped_ones(order, winner) -> None:
    from xpcsjax.optimization.nlsq.fallback_chain import OptimizationStrategy

    attempts = [*order, order[-1]]
    popt, _, _, _, status = _recover(
        [a for a, _ in attempts],
        "soft_l1",
        _UNUSABLE,
        strategy=OptimizationStrategy.LARGE,
        infos=[i for _, i in attempts],
    )
    assert status == "converged"
    np.testing.assert_array_equal(popt, winner)


def test_recovery_linear_still_takes_the_lowest_cost_even_with_dropped_chunks() -> None:
    from xpcsjax.optimization.nlsq.fallback_chain import OptimizationStrategy

    attempts = [([2.0, 3.1], {}), ([2.0, 3.0], {"dropped_chunks": ["c1"]}), ([2.0, 3.0], {})]
    popt, _, _, _, _ = _recover(
        [a for a, _ in attempts],
        "linear",
        _UNUSABLE,
        strategy=OptimizationStrategy.LARGE,
        infos=[i for _, i in attempts],
    )
    np.testing.assert_array_equal(popt, [2.0, 3.0])


class _BudgetStop(tuple):
    """A ``(popt, pcov)`` result whose backend stopped on its evaluation budget."""

    success = False
    status = 0


def _recover_each(loss, attempts):
    """Run LARGE recovery over ``(popt, pcov, info, budget_stop)`` attempts, one per solver call."""
    import logging

    from xpcsjax.optimization.nlsq.fallback_chain import OptimizationStrategy
    from xpcsjax.optimization.nlsq.recovery import execute_with_recovery

    queue = list(attempts)

    def solver(*_a, **_k):
        popt, pcov, _, budget = queue[0]
        result = (np.asarray(popt, dtype=float), pcov)
        return _BudgetStop(result) if budget else result

    def handle(result, _strategy):
        info = queue.pop(0)[2]
        return (*result, dict(info))

    return execute_with_recovery(
        _model_fn,
        _X,
        _Y,
        np.array([1.0, 1.0]),
        None,
        OptimizationStrategy.LARGE,
        logging.getLogger("test_unified_loss_comparisons"),
        loss,
        "jac",
        handle,
        solver,
        solver,
    )


_DROPPED = {"dropped_chunks": ["c1"]}


@pytest.mark.parametrize("budget_stop", [False, True], ids=["usable-cov", "budget-stop"])
def test_recovery_never_returns_a_later_dropped_attempt_over_an_earlier_complete_one(
    budget_stop,
) -> None:
    # attempt 1 is complete (covariance unknown); attempt 2 drops a chunk but would return
    complete = ([2.0, 3.1], _UNUSABLE, {}, False)
    partial = ([2.0, 3.0], _USABLE, _DROPPED, budget_stop)
    popt, pcov, info, _, status = _recover_each("soft_l1", [complete, partial, partial])
    assert status == "converged"
    np.testing.assert_array_equal(popt, [2.0, 3.1])
    assert "dropped_chunks" not in info
    assert info["covariance_is_placeholder"] is True and np.isnan(pcov).all()


@pytest.mark.parametrize(
    ("budget_stop", "status"), [(False, "converged"), (True, "max_iter")], ids=["cov", "budget"]
)
def test_recovery_linear_still_returns_the_later_dropped_attempt(budget_stop, status) -> None:
    # pin: the linear loss keeps the legacy order on the same scenario
    complete = ([2.0, 3.1], _UNUSABLE, {}, False)
    partial = ([2.0, 3.0], _USABLE, _DROPPED, budget_stop)
    popt, _, info, _, got = _recover_each("linear", [complete, partial, partial])
    assert got == status
    np.testing.assert_array_equal(popt, [2.0, 3.0])
    assert info["dropped_chunks"] == ["c1"]


def test_recovery_with_every_attempt_partial_returns_as_before() -> None:
    partial = ([2.0, 3.0], _USABLE, _DROPPED, False)
    popt, _, info, _, status = _recover_each("soft_l1", [partial, partial, partial])
    assert status == "converged"
    np.testing.assert_array_equal(popt, [2.0, 3.0])
    assert info["dropped_chunks"] == ["c1"]


def test_recovery_cost_without_a_backend_cost_is_the_half_robust_sum() -> None:
    """Two usable-covariance-free attempts are ranked by 0.5 * the configured cost."""
    # The cheaper soft_l1 attempt is [2.0, 3.0] (zero residual); [2.0, 3.1] has some cost.
    popt, _, _, _, _ = _recover([[2.0, 3.1], [2.0, 3.0], [9.0, 9.0]], "soft_l1", _UNUSABLE)
    np.testing.assert_array_equal(popt, [2.0, 3.0])


@pytest.mark.parametrize("loss", ["soft_l1", "linear"])
def test_no_recovery_route_shares_the_candidate_validation(loss: str) -> None:
    import logging
    import time

    from xpcsjax.optimization.nlsq.fallback_chain import (
        OptimizationStrategy,
        execute_optimization_with_fallback,
    )

    def solver(*_a, **_k):
        return np.array([3.0, 3.0]), np.diag([0.1, 0.2])  # finite, non-degenerate covariance

    def run():
        return execute_optimization_with_fallback(
            strategy=OptimizationStrategy.STANDARD,
            wrapped_residual_fn=_model_fn,
            xdata=_X,
            ydata=_Y,
            validated_params=np.array([1.0, 1.0]),
            nlsq_bounds=None,
            loss_name=loss,
            x_scale_value="jac",
            config=None,
            start_time=time.time(),
            log=logging.getLogger("test_unified_loss_comparisons"),
            enable_recovery=False,
            execute_with_recovery_fn=None,
            fit_with_hybrid_streaming_fn=None,
            streaming_available=False,
            curve_fit_fn=solver,
            curve_fit_large_fn=solver,
        )

    if loss == "linear":
        assert run()[4] == "converged"  # legacy behaviour, nothing extra evaluated
    else:
        with pytest.raises(RuntimeError, match="all strategies"):
            run()
