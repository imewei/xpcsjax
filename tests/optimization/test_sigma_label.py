"""#110: ``sigma_source`` names what each route divided by; the sequential rating says its basis.

The standard route drops a ``sigma`` that is the same everywhere before it solves, so its
chi-squared is the raw sum of squares; the sequential route divides by it, including the
0.01 placeholder filled in when none is supplied. Both used to be labelled by whether the
caller supplied a ``sigma``, not by what the route did.
"""

import logging
import time
import types

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from xpcsjax.config import ConfigManager
from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.core import (
    _get_param_names,
    _load_initial_params_from_config,
    _normalize_data_to_object,
    fit_nlsq_cmaes,
    fit_nlsq_jax,
)
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper
from xpcsjax.optimization.nlsq.wrapper_stratified_route import run_stratified_ls_route
from xpcsjax.service.fit_quality import sigma_source

_MODE = "laminar_flow"
_UNIT = "unit"
_ONES = "ones"  # the same weights as an explicit array
_SEQUENTIAL = {"optimization": {"stratification": {"force_sequential_fallback": True}}}


def _data(sigma):
    data = base._synthetic_data(_MODE, n_t=10, n_phi=3)
    if sigma is None:
        del data["sigma"]
    elif sigma == "heteroscedastic":
        data["sigma"] = 1e-4 * (1.0 + np.arange(data["g2"].size).reshape(data["g2"].shape) % 3)
    elif sigma == "near_uniform":  # varies by 5e-8, inside the wrapper's uniformity test
        data["sigma"] = 0.01 * np.ones_like(data["g2"])
        data["sigma"].flat[0] = 0.01000005
    else:
        data["sigma"] = sigma * np.ones_like(data["g2"])
    return data


def _fit(sigma, extra=None):
    config = ConfigManager(config_override=base._config(_MODE, extra_top=extra))
    return fit_nlsq_jax(_data(sigma), config, use_adapter=False)


@pytest.mark.parametrize(
    ("sigma", "expected"),
    [
        (None, "none_unweighted"),
        (1e-4, "data_uniform_dropped"),
        ("heteroscedastic", "data"),
    ],
    ids=["no_sigma", "uniform_sigma", "heteroscedastic_sigma"],
)
def test_standard_route_labels_what_it_divided_by(sigma, expected):
    result = _fit(sigma)
    assert result.device_info.get("strategy") != "sequential_per_angle"
    assert sigma_source(result, _MODE) == expected


@pytest.mark.parametrize(
    ("sigma", "expected"),
    [(None, "default_constant_0.01"), (1e-4, "data")],
    ids=["no_sigma", "uniform_sigma"],
)
def test_sequential_route_labels_what_it_divided_by(sigma, expected):
    result = _fit(sigma, _SEQUENTIAL)
    assert result.device_info["strategy"] == "sequential_per_angle"
    assert sigma_source(result, _MODE) == expected


def test_sequential_rating_says_it_comes_from_the_angle_success_rate():
    sequential = _fit(None, _SEQUENTIAL)
    standard = _fit(None)
    assert sequential.device_info["quality_flag_basis"] == "angle_success_rate"
    assert "quality_flag_basis" not in standard.device_info


# --- out-of-core and stratified least squares ----------------------------------


def _wrapper_inputs(sigma, extra=None):
    config = ConfigManager(config_override=base._config(_MODE, extra_top=extra))
    data = _data(None if sigma == _UNIT else sigma)
    obj = _normalize_data_to_object(data, config, logging.getLogger(__name__))
    if sigma == _UNIT:  # a direct caller's object that carries no sigma at all
        obj.sigma, obj.sigma_is_default = None, False
    initial, scaling = _load_initial_params_from_config(config, _MODE, data)
    x0 = np.array([initial[name] for name in _get_param_names(_MODE)])
    width = 0.5 * np.abs(x0) + 1e-3
    return obj, config, x0, (x0 - width, x0 + width), scaling


@pytest.mark.parametrize(
    ("sigma", "expected"),
    [(None, "default_constant_0.01"), (1e-4, "data"), (_UNIT, "none_unweighted")],
    ids=["no_sigma", "uniform_sigma", "unit_sigma"],
)
def test_out_of_core_divides_by_the_sigma_it_was_given(monkeypatch, sigma, expected):
    decision = StrategyDecision(NLSQStrategy.OUT_OF_CORE, 0.001, 0.0, 1.0, "forced")
    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: decision)
    obj, config, x0, bounds, scaling = _wrapper_inputs(sigma)
    result = NLSQWrapper(enable_recovery=False).fit(
        obj, config, x0, bounds, analysis_mode=_MODE, per_angle_scaling_initial=scaling
    )
    assert result.device_info["strategy"] == "out_of_core"
    assert sigma_source(result, _MODE) == expected


def _stratified_result(sigma, sigma_rows=None, grid_sigma=True, dtype=np.float64):
    """A direct stratified-LS solve on the 3-angle fixture, with noisy data for unit sigma."""
    config = ConfigManager(config_override=base._config(_MODE))
    raw = _data(None if sigma in (_UNIT, _ONES) else sigma)
    if sigma in (_UNIT, _ONES):
        raw["g2"] = raw["g2"] + 1e-3 * np.random.default_rng(0).standard_normal(raw["g2"].shape)
    obj = _normalize_data_to_object(raw, config, logging.getLogger(__name__))
    if sigma == _UNIT:
        obj.sigma, obj.sigma_is_default = None, False
    elif sigma == _ONES:
        obj.sigma, obj.sigma_is_default = np.ones_like(obj.g2), False
    obj.g2 = obj.g2.astype(dtype)
    t = raw["t1"][:, 0]
    phi, i, j = (
        a.ravel()
        for a in np.meshgrid(np.arange(3), np.arange(t.size), np.arange(t.size), indexing="ij")
    )
    stratified = types.SimpleNamespace(
        phi_flat=obj.phi[phi],
        t1_flat=t[i],
        t2_flat=t[j],
        g2_flat=obj.g2[phi, i, j],
        sigma=obj.sigma if grid_sigma else None,
        phi_raw=obj.phi,
        q=base.Q,
        L=base.L,
        dt=base.DT,
    )
    if sigma_rows is not None:
        stratified.sigma_rows = sigma_rows * np.ones(phi.size)
    compact = np.array([0.3, 1.0, *base._PHYSICAL_BY_MODE[_MODE].values()])
    width = 0.5 * np.abs(compact) + 1e-3
    result = run_stratified_ls_route(
        NLSQWrapper(),
        stratified_data=stratified,
        data=obj,
        per_angle_scaling=True,
        analysis_mode=AnalysisMode(_MODE),
        config=config,
        initial_params=compact * 1.02,
        bounds=(compact - width, compact + width),
        resolved_physical=None,
        logger=logging.getLogger(__name__),
        start_time=time.time(),
        stratification_diagnostics=None,
    )
    assert result is not None
    return result


@pytest.mark.parametrize(
    ("sigma", "expected"),
    [(None, "default_constant_0.01"), (1e-4, "data"), (_UNIT, "none_unweighted")],
    ids=["no_sigma", "uniform_sigma", "unit_sigma"],
)
def test_stratified_least_squares_divides_by_the_sigma_it_was_given(sigma, expected):
    assert sigma_source(_stratified_result(sigma), _MODE) == expected


def test_stratified_least_squares_reports_the_chi_squared_of_unit_weights():
    # With no sigma at all the final residuals must be the plain residuals: the result
    # evaluator used to turn a missing sigma into NaN and mask every row (chi-squared 0).
    unit, ones = _stratified_result(_UNIT), _stratified_result(_ONES)
    assert unit.chi_squared > 0.0
    assert unit.chi_squared == pytest.approx(ones.chi_squared, rel=1e-6)


def test_stratified_least_squares_labels_a_sigma_rows_override():
    # sigma_rows takes precedence over the grid in both evaluators; the grid is absent.
    result = _stratified_result(_UNIT, sigma_rows=0.5)
    assert sigma_source(result, _MODE) == "data"
    assert result.chi_squared > 0.0


def test_a_sigma_rows_override_beats_the_placeholder_flag():
    # No sigma was supplied (the normalised object carries the 0.01 placeholder flag), but
    # the rows override the grid: the solve divides by 0.5, not by the placeholder.
    result = _stratified_result(None, sigma_rows=0.5, grid_sigma=False)
    assert sigma_source(result, _MODE) == "data"


def test_placeholder_rows_are_still_the_placeholder():
    # Repeated angles make the route build one sigma per row from the 0.01 placeholder.
    result = _stratified_result(None, sigma_rows=0.01, grid_sigma=False)
    assert sigma_source(result, _MODE) == "default_constant_0.01"


def test_placeholder_rows_in_float32_are_still_the_placeholder():
    # The placeholder is created in the observation dtype: for float32 data it is
    # 0.00999999977648, which an exact `== 0.01` would call an override.
    result = _stratified_result(
        None, sigma_rows=np.float32(0.01), grid_sigma=False, dtype=np.float32
    )
    assert sigma_source(result, _MODE) == "default_constant_0.01"


def test_rows_close_to_but_not_the_placeholder_are_an_override():
    result = _stratified_result(None, sigma_rows=0.010000005, grid_sigma=False)
    assert sigma_source(result, _MODE) == "data"


def test_sequential_divides_by_one_when_the_object_has_no_sigma():
    obj, config, x0, bounds, scaling = _wrapper_inputs(_UNIT, _SEQUENTIAL)
    result = NLSQWrapper(enable_recovery=False).fit(
        obj, config, x0, bounds, analysis_mode=_MODE, per_angle_scaling_initial=scaling
    )
    assert result.device_info["strategy"] == "sequential_per_angle"
    assert sigma_source(result, _MODE) == "none_unweighted"


# --- CMA-ES ----------------------------------------------------------------------

_CMAES = {"cmaes": {"enable": True, "auto_select": False}}
_SHEAR = {"anti_degeneracy": {"shear_weighting": {"enable": True}}}


@pytest.mark.parametrize(
    ("sigma", "nlsq", "expected"),
    [
        (None, _CMAES, "default_constant_0.01"),
        (1e-4, _CMAES, "data"),
        (None, {**_CMAES, **_SHEAR}, "default_constant_0.01+shear_weights"),
    ],
    ids=["no_sigma", "supplied_sigma", "no_sigma_shear_weighted"],
)
def test_cmaes_labels_the_sigma_both_of_its_solves_divide_by(sigma, nlsq, expected):
    config = ConfigManager(
        config_override=base._config(_MODE, extra_top={"optimization": {"nlsq": nlsq}})
    )
    data = base._synthetic_data(_MODE, n_phi=5)
    if sigma is None:
        del data["sigma"]
    result = fit_nlsq_cmaes(data, config)
    assert result.device_info["method"] == "cmaes"
    assert sigma_source(result, _MODE) == expected


# --- hybrid streaming and the opt-in adapter ----------------------------------------


def _streaming_fit(
    monkeypatch, sigma, drop_data_sigma=False, per_angle_mode="auto", rows=None, hybrid=True
):
    """A real hybrid-streaming laminar fit whose stratified copy carries ``sigma``."""
    data, config = base._hybrid_streaming_fake_stratify_and_config(
        monkeypatch=monkeypatch, n_phi=3, per_angle_mode=per_angle_mode
    )
    if drop_data_sigma:
        del data["sigma"]
    stratify = NLSQWrapper._apply_stratification_if_needed

    def with_sigma(self, *args, **kwargs):
        stratified = stratify(self, *args, **kwargs)
        stratified.sigma = sigma
        if rows is not None:
            stratified.sigma_rows = rows * np.ones(stratified.g2_flat.size)
        return stratified

    monkeypatch.setattr(NLSQWrapper, "_apply_stratification_if_needed", with_sigma)
    result = fit_nlsq_jax(data, config, use_adapter=False)
    if hybrid:
        assert result.recovery_actions == ["hybrid_streaming_optimizer_method"]
    return result


@pytest.mark.parametrize(
    ("sigma", "drop_data_sigma", "expected"),
    [
        (np.full((3, 10, 10), 1e-4), False, "data"),
        (np.full((3, 10, 10), 0.01), True, "default_constant_0.01"),
        (None, False, "none_unweighted"),
    ],
    ids=["supplied_sigma", "placeholder_sigma", "unit_sigma"],
)
def test_hybrid_streaming_labels_the_sigma_it_divided_by(
    monkeypatch, sigma, drop_data_sigma, expected
):
    result = _streaming_fit(monkeypatch, sigma, drop_data_sigma)
    assert result.device_info["sigma_basis"] == expected
    assert sigma_source(result, _MODE) == expected


@pytest.mark.parametrize(
    ("sigma", "expected"),
    [
        (None, "none_unweighted"),
        (1e-4, "data_uniform_dropped"),
        ("heteroscedastic", "data_dropped"),
        ("near_uniform", "data_dropped"),
    ],
    ids=["no_sigma", "uniform_sigma", "heteroscedastic_sigma", "near_uniform_sigma"],
)
def test_adapter_labels_the_sigma_it_ignored(sigma, expected):
    config = ConfigManager(config_override=base._config(_MODE))
    result = fit_nlsq_jax(_data(sigma), config, use_adapter=True)
    assert result.device_info["fallback_occurred"] is False
    assert result.device_info["sigma_basis"] == expected
    assert sigma_source(result, _MODE) == expected


def test_adapter_chi_squared_is_the_raw_sum_of_squares_whatever_sigma_is_supplied():
    config = ConfigManager(config_override=base._config(_MODE))
    results = [
        fit_nlsq_jax(_data(s), config, use_adapter=True) for s in (None, 1e-4, "heteroscedastic")
    ]
    assert all(r.device_info.get("fallback_occurred") is False for r in results)
    chi2 = [r.chi_squared for r in results]
    assert np.isfinite(chi2[0]) and chi2[0] > 0
    assert chi2[1] == pytest.approx(chi2[0], rel=1e-9)
    assert chi2[2] == pytest.approx(chi2[0], rel=1e-9)


def test_a_direct_adapter_call_with_an_empty_sigma_is_unweighted():
    # fit_nlsq_jax never produces an empty sigma; a direct caller can.
    from xpcsjax.optimization.nlsq.adapter import NLSQAdapter

    obj, config, x0, bounds, scaling = _wrapper_inputs(None)
    obj.sigma = np.empty(0)
    result = NLSQAdapter().fit(
        obj, config, x0, bounds, analysis_mode=_MODE, per_angle_scaling_initial=scaling
    )
    assert result.device_info["sigma_basis"] == "none_unweighted"


@pytest.mark.parametrize("per_angle_mode", ["individual", "constant"])
def test_hybrid_streaming_labels_the_other_per_angle_modes(monkeypatch, per_angle_mode):
    result = _streaming_fit(monkeypatch, np.full((3, 10, 10), 1e-4), per_angle_mode=per_angle_mode)
    assert result.device_info["sigma_basis"] == "data"
    result = _streaming_fit(monkeypatch, None, per_angle_mode=per_angle_mode)
    assert result.device_info["sigma_basis"] == "none_unweighted"


def test_hybrid_streaming_rows_override_the_grid_in_the_label(monkeypatch):
    # No sigma was supplied (placeholder flag set) but the rows carry 0.5: the solve
    # divides by the rows, not by the placeholder.
    result = _streaming_fit(monkeypatch, None, drop_data_sigma=True, rows=0.5)
    assert result.device_info["sigma_basis"] == "data"
    result = _streaming_fit(monkeypatch, None, drop_data_sigma=True, rows=0.01)
    assert result.device_info["sigma_basis"] == "default_constant_0.01"


def test_hybrid_streaming_chi_squared_follows_the_labelled_sigma(monkeypatch):
    unit = _streaming_fit(monkeypatch, None)
    scaled = _streaming_fit(monkeypatch, np.full((3, 10, 10), 0.01))
    assert unit.device_info["sigma_basis"] == "none_unweighted"
    assert scaled.device_info["sigma_basis"] == "data"
    assert np.isfinite(unit.chi_squared) and unit.chi_squared > 0
    # chi-squared divides by sigma**2: 1e4 times the unit-weight value, up to the
    # small shift of the optimum between two solves.
    assert scaled.chi_squared == pytest.approx(1e4 * unit.chi_squared, rel=0.25)


def test_a_failed_hybrid_stream_keeps_a_label_from_the_fallback(monkeypatch):
    def fail(self, *args, **kwargs):
        raise RuntimeError("forced streaming failure")

    monkeypatch.setattr(NLSQWrapper, "_fit_with_stratified_hybrid_streaming", fail)
    result = _streaming_fit(monkeypatch, np.full((3, 10, 10), 1e-4), hybrid=False)
    assert result.device_info["fallback_occurred"] is True
    assert result.device_info["sigma_basis"] == "data"


def test_an_adapter_that_declines_leaves_the_wrapper_label(monkeypatch):
    from xpcsjax.optimization.nlsq.adapter import NLSQAdapter

    def decline(self, *args, **kwargs):
        raise ValueError("forced adapter decline")

    monkeypatch.setattr(NLSQAdapter, "fit", decline)
    config = ConfigManager(config_override=base._config(_MODE))
    result = fit_nlsq_jax(_data("heteroscedastic"), config, use_adapter=True)
    assert result.device_info["fallback_occurred"] is True
    assert result.device_info["sigma_basis"] == "data"
