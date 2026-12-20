"""CMA-ES 'ftol' counts as converged (#99); equal bounds fix a parameter (#100)."""

import copy

import numpy as np
import pytest
from nlsq.global_optimization.cmaes_optimizer import _run_end_reason

from tests.optimization import test_fixed_parameters_integration as base
from tests.optimization._heterodyne_fixtures import (
    make_cfgmgr_and_data,
    make_synthetic_two_component,
)
from xpcsjax.config import ConfigManager
from xpcsjax.config.heterodyne_parameter_space import ALL_PARAM_NAMES, HeterodyneParameterSpace
from xpcsjax.optimization.nlsq import adapter as adapter_module
from xpcsjax.optimization.nlsq import core as homodyne_core
from xpcsjax.optimization.nlsq import fit_nlsq
from xpcsjax.optimization.nlsq import heterodyne_core as hc
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.cmaes_wrapper import (
    CMAES_CONVERGED_REASONS,
    CMAESResult,
    CMAESWrapper,
    CMAESWrapperConfig,
)
from xpcsjax.optimization.nlsq.core import fit_nlsq_cmaes, fit_nlsq_jax
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.strategies import sequential as sequential_module

# --- #99: the reasons nlsq counts as converged --------------------------------


def test_installed_nlsq_converged_reasons_are_all_accepted():
    stagnated = _run_end_reason(1.0, 1e-8, 5)
    small_step = _run_end_reason(1e-9, 1e-8, 0)

    assert (stagnated, small_step) == ("ftol", "xtol")
    assert CMAES_CONVERGED_REASONS == {stagnated, small_step}


def _search_ending_with(monkeypatch, reason, model_value, popt=None, model=None, **diagnostics):
    """Run the wrapper on a stand-in search that ends with ``reason``."""

    class _Search:
        def __init__(self, config):
            pass

        def fit(self, f, xdata, ydata, p0, bounds, sigma=None):
            return {
                "popt": np.asarray(p0 if popt is None else popt),
                "pcov": None,
                "cmaes_diagnostics": {"convergence_reason": reason, **diagnostics},
            }

    monkeypatch.setattr("nlsq.global_optimization.CMAESOptimizer", _Search)
    wrapper = CMAESWrapper(CMAESWrapperConfig(refine_with_nlsq=False, normalize=False))
    x = np.arange(8.0)
    return wrapper.fit(
        model or (lambda x, a, b: a * x + b + model_value),
        x,
        2.0 * x + 1.0,
        np.array([2.0, 1.0]),
        (np.array([0.0, 0.0]), np.array([4.0, 4.0])),
    )


@pytest.mark.parametrize(
    ("reason", "converged"),
    [("ftol", True), ("xtol", True), ("max_restarts", False), ("max_generations", False)],
)
def test_search_end_reason_decides_convergence(monkeypatch, reason, converged):
    result = _search_ending_with(monkeypatch, reason, 0.0)

    assert result.success is converged
    assert result.diagnostics["converged"] is converged


@pytest.mark.parametrize("model_value", [np.nan, np.inf])
def test_search_without_a_finite_chi_squared_is_not_converged(monkeypatch, model_value):
    """nlsq ends a run whose every candidate failed with 'ftol' too."""
    result = _search_ending_with(monkeypatch, "ftol", model_value)

    assert result.success is False
    assert result.diagnostics["converged"] is False
    # Callers compare the reason itself with CMAES_CONVERGED_REASONS.
    assert result.diagnostics["convergence_reason"] == "non_finite_fitness"


def test_search_returning_a_non_finite_parameter_is_not_converged(monkeypatch):
    # A model that ignores the NaN coordinate, so chi-squared stays finite.
    result = _search_ending_with(
        monkeypatch, "ftol", 0.0, popt=[2.0, np.nan], model=lambda x, a, b: a * x
    )

    assert result.success is False
    assert result.diagnostics["converged"] is False
    assert result.diagnostics["convergence_reason"] == "non_finite_fitness"


def test_search_that_never_found_a_finite_fitness_is_not_converged(monkeypatch):
    """The returned point can be finite here although every candidate failed."""
    result = _search_ending_with(monkeypatch, "ftol", 0.0, best_fitness=np.inf)

    assert result.success is False
    assert result.diagnostics["convergence_reason"] == "non_finite_fitness"


@pytest.mark.skipif(not hc.HAS_CMAES, reason="cmaes backend not importable")
@pytest.mark.parametrize(
    ("reason", "quality", "status"),
    [("ftol", "good", "converged"), ("non_finite_fitness", "marginal", "failed")],
)
def test_kept_cmaes_vector_is_reported_by_its_end_reason(monkeypatch, reason, quality, status):
    def fake(model_func, xdata, ydata, p0, bounds, sigma=None, config=None, rank_residual_fn=None):
        return CMAESResult(
            parameters=np.asarray(p0, dtype=np.float64),
            covariance=None,
            chi_squared=0.0,
            success=True,
            diagnostics={"convergence_reason": reason},
            method_used="cmaes",
            nlsq_refined=True,
        )

    monkeypatch.setattr(hc, "fit_with_cmaes", fake)
    monkeypatch.setattr(hc, "_warmstart_auto_skip_decision", lambda *a, **k: (False, 0.0))
    model, c2, phi = make_synthetic_two_component(n_phi=2, n_t=12)
    config = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "enable_cmaes": True,
            "cmaes_max_iterations": 5,
            "max_nfev": 30,
        }
    )

    result = hc._fit_joint_cmaes_multi_phi(model, c2, phi, config, None)

    assert result.nlsq_diagnostics.get("global_escape") == "cmaes"
    assert (result.quality_flag, result.convergence_status) == (quality, status)


# --- #100: equal bounds fix the parameter, homodyne ---------------------------

_HELD_ALPHA = -1.0  # differs from the starting value -1.2


def _homodyne_fit(mode, *, bounds=None, fixed=None):
    extra = {"optimization": {"max_iterations": 3}}
    if bounds is not None:
        extra["parameter_space"] = {"bounds": [bounds]}
    config = ConfigManager(
        config_override=base._config(mode, fixed_parameters=fixed, extra_top=extra)
    )
    return fit_nlsq_jax(base._synthetic_data(mode, n_t=10, n_phi=2), config)


def _assert_same_fit(held, fixed):
    assert held.convergence_status == fixed.convergence_status
    assert held.convergence_status != "failed"
    np.testing.assert_allclose(held.parameters, fixed.parameters, rtol=1e-12)
    np.testing.assert_allclose(held.uncertainties, fixed.uncertainties, rtol=1e-12)
    np.testing.assert_allclose(held.chi_squared, fixed.chi_squared, rtol=1e-12)
    np.testing.assert_allclose(held.reduced_chi_squared, fixed.reduced_chi_squared, rtol=1e-12)


@pytest.mark.parametrize("route", ["in_memory", "out_of_core"])
@pytest.mark.parametrize("mode", ["laminar_flow", "static_anisotropic"])
def test_equal_bounds_fit_like_a_fixed_parameter(monkeypatch, mode, route):
    if route == "out_of_core":
        decision = StrategyDecision(
            strategy=NLSQStrategy.OUT_OF_CORE,
            threshold_gb=0.001,
            index_memory_gb=0.0,
            peak_memory_gb=1.0,
            reason="forced",
        )
        monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: decision)
    bounds = {"name": "alpha", "min": _HELD_ALPHA, "max": _HELD_ALPHA}

    held = _homodyne_fit(mode, bounds=bounds)
    fixed = _homodyne_fit(mode, fixed={"alpha": _HELD_ALPHA})

    names = list(base._PHYSICAL_BY_MODE[mode])
    index = len(held.parameters) - len(names) + names.index("alpha")
    assert held.parameters[index] == _HELD_ALPHA
    assert held.uncertainties[index] == 0.0
    _assert_same_fit(held, fixed)


def test_equal_bounds_with_the_same_fixed_value_are_accepted():
    bounds = {"name": "alpha", "min": _HELD_ALPHA, "max": _HELD_ALPHA}

    result = _homodyne_fit("static_anisotropic", bounds=bounds, fixed={"alpha": _HELD_ALPHA})

    assert result.convergence_status != "failed"


def test_equal_bounds_against_another_fixed_value_are_rejected():
    bounds = {"name": "alpha", "min": _HELD_ALPHA, "max": _HELD_ALPHA}

    with pytest.raises(ValueError, match="alpha.*fixed_parameters"):
        _homodyne_fit("static_anisotropic", bounds=bounds, fixed={"alpha": -1.1})


@pytest.mark.parametrize(
    "search",
    [
        {"cmaes": {"enable": True, "auto_select": False}},
        {"multi_start": {"enable": True, "n_starts": 3}},
    ],
    ids=["cmaes", "multi_start"],
)
def test_equal_bounds_hold_through_the_global_search(search):
    def fit(**extra):
        extra_top = {"optimization": {"nlsq": search}, **extra.pop("top", {})}
        config = base._config("laminar_flow", extra_top=extra_top, **extra)
        return fit_nlsq_jax(
            base._synthetic_data("laminar_flow"),
            ConfigManager(config_override=config),
            use_adapter=False,
        )

    bounds = {"name": "D_offset", "min": 37.5, "max": 37.5}
    held = fit(top={"parameter_space": {"bounds": [bounds]}})
    fixed = fit(fixed_parameters={"D_offset": 37.5})

    names = list(base._PHYSICAL_BY_MODE["laminar_flow"])
    index = len(held.parameters) - len(names) + names.index("D_offset")
    assert held.parameters[index] == 37.5
    assert held.uncertainties[index] == 0.0
    assert fixed.uncertainties[index] == 0.0


def test_cmaes_shear_weighting_uses_the_equal_bound_phi0(caplog):
    extra = {
        "optimization": {
            "nlsq": {
                "cmaes": {"enable": True, "auto_select": False},
                "anti_degeneracy": {"shear_weighting": {"enable": True}},
            }
        },
        "parameter_space": {"bounds": [{"name": "phi0", "min": 17.0, "max": 17.0}]},
    }
    config = ConfigManager(config_override=base._config("laminar_flow", extra_top=extra))

    # Called directly: no warm start has put the held value into x0 yet.
    with caplog.at_level("INFO"):
        fit_nlsq_cmaes(base._synthetic_data("laminar_flow", n_phi=5), config)

    applied = [m for m in caplog.messages if "[CMA-ES] Shear weighting applied" in m]
    assert applied
    assert all("phi0=17.0 deg" in m for m in applied)


def test_streaming_does_not_call_a_held_parameter_stuck_at_its_bound(monkeypatch, caplog):
    original = base._config

    def with_equal_bounds(*args, **kwargs):
        config = original(*args, **kwargs)
        value = config["initial_parameters"].pop("fixed_parameters")["D_offset"]
        config["parameter_space"] = {"bounds": [{"name": "D_offset", "min": value, "max": value}]}
        return config

    monkeypatch.setattr(base, "_config", with_equal_bounds)
    data, config = base._hybrid_streaming_fake_stratify_and_config(monkeypatch=monkeypatch)

    with caplog.at_level("WARNING"):
        result = fit_nlsq_jax(data, config, use_adapter=False)

    assert result.recovery_actions == ["hybrid_streaming_optimizer_method"]
    assert [m for m in caplog.messages if "D_offset" in m and "_bound" in m] == []


# --- #100: equal bounds fix the parameter, two_component ----------------------

_HELD_D0 = 9000.0  # differs from the fixture's starting value


def _two_component_config(*, bounds=None, initial=None):
    cfg, data = make_cfgmgr_and_data(n_phi=2, n_t=12)
    raw = copy.deepcopy(cfg.config)
    if bounds is not None:
        space = raw.setdefault("parameter_space", {})
        others = [b for b in space.get("bounds", []) if b.get("name") != bounds["name"]]
        space["bounds"] = [*others, bounds]
    if initial is not None:
        raw.setdefault("initial_parameters", {}).update(initial)
    return raw, data


def test_two_component_equal_bounds_fit_like_a_fixed_parameter():
    bounds = {"name": "D0_ref", "min": _HELD_D0, "max": _HELD_D0}
    held_raw, data = _two_component_config(bounds=bounds)
    fixed_raw, _ = _two_component_config(initial={"fixed_parameters": {"D0_ref": _HELD_D0}})

    held = fit_nlsq(data, ConfigManager(config_override=held_raw))
    fixed = fit_nlsq(data, ConfigManager(config_override=fixed_raw))

    _assert_same_fit(held, fixed)


def test_two_component_equal_bounds_hold_the_bound_value():
    bounds = {"name": "D0_ref", "min": _HELD_D0, "max": _HELD_D0}
    raw, _ = _two_component_config(bounds=bounds)

    space = HeterodyneParameterSpace.from_config(raw)

    assert space.values["D0_ref"] == _HELD_D0
    assert "D0_ref" not in space.varying_physics_names


@pytest.mark.parametrize(
    ("initial", "match"),
    [
        ({"fixed_parameters": {"D0_ref": 8000.0}}, "D0_ref.*fixed_parameters"),
        # The existing rules for a fixed parent and a fixed child of a tie apply.
        ({"tied_parameters": {"D0_sample": "D0_ref"}}, "D0_ref"),
        ({"tied_parameters": {"D0_ref": "D0_sample"}}, "D0_ref"),
    ],
)
def test_two_component_equal_bounds_conflicts_are_rejected(initial, match):
    bounds = {"name": "D0_ref", "min": _HELD_D0, "max": _HELD_D0}
    raw, _ = _two_component_config(bounds=bounds, initial=initial)

    with pytest.raises(ValueError, match=match):
        HeterodyneParameterSpace.from_config(raw)


@pytest.mark.parametrize(
    "search",
    [{}, {"multistart": True}, {"enable_cmaes": True, "cmaes_max_iterations": 5}],
    ids=["local", "multistart", "cmaes"],
)
@pytest.mark.parametrize("per_angle_mode", ["constant", "averaged", "individual"])
def test_two_component_held_parameter_reports_zero_uncertainty(per_angle_mode, search):
    raw, data = _two_component_config(initial={"fixed_parameters": {"D0_ref": _HELD_D0}})
    nlsq = raw.setdefault("optimization", {}).setdefault("nlsq", {})
    nlsq.update(search)
    nlsq.setdefault("anti_degeneracy", {})["per_angle_mode"] = per_angle_mode

    result = fit_nlsq(data, ConfigManager(config_override=raw))

    (held,) = np.flatnonzero(result.parameters == _HELD_D0)
    assert result.uncertainties[held] == 0.0
    row = result.covariance[held]
    if np.isfinite(result.covariance).any():
        assert np.all(row == 0.0)
    else:
        assert np.all(np.isnan(row))


# --- #100: a held value and its zero uncertainty on the exits without a solve --


def _boom(*args, **kwargs):
    raise RuntimeError("forced")


def _held_alpha_fit(nlsq=None, **kwargs):
    optimization = {"max_iterations": 3}
    if nlsq is not None:
        optimization["nlsq"] = nlsq
    extra = {
        "optimization": optimization,
        "parameter_space": {"bounds": [{"name": "alpha", "min": _HELD_ALPHA, "max": _HELD_ALPHA}]},
    }
    config = ConfigManager(config_override=base._config("static_anisotropic", extra_top=extra))
    data = base._synthetic_data("static_anisotropic", n_t=10, n_phi=2)
    return fit_nlsq_jax(data, config, **kwargs)


def _assert_held_alpha(result):
    names = list(base._PHYSICAL_BY_MODE["static_anisotropic"])
    index = len(result.parameters) - len(names) + names.index("alpha")
    assert result.parameters[index] == _HELD_ALPHA
    assert result.uncertainties[index] == 0.0


def test_held_uncertainty_is_zero_without_an_adapter_covariance(monkeypatch):
    def no_covariance(cov, n):
        return np.full((n, n), np.nan), np.full(n, np.nan), True

    monkeypatch.setattr(adapter_module, "finalize_covariance", no_covariance)

    result = _held_alpha_fit(use_adapter=True)

    assert result.device_info["adapter"] == "NLSQAdapter"
    assert result.nlsq_diagnostics["covariance_is_placeholder"]
    _assert_held_alpha(result)


@pytest.mark.skipif(not homodyne_core.HAS_CMAES, reason="cmaes backend not importable")
def test_held_uncertainty_is_zero_after_a_search_without_a_covariance():
    cmaes = {
        "enable": True,
        "auto_select": False,
        "nlsq_warmstart": False,
        "refine_with_nlsq": False,
        "max_generations": 3,
    }

    result = _held_alpha_fit({"cmaes": cmaes}, use_adapter=False)

    assert result.device_info["method"] == "cmaes"
    assert result.nlsq_diagnostics["covariance_is_placeholder"]
    _assert_held_alpha(result)


def test_failed_fit_reports_the_held_value(monkeypatch):
    monkeypatch.setattr(adapter_module.NLSQAdapter, "fit", _boom)
    monkeypatch.setattr(wrapper_module.NLSQWrapper, "fit", _boom)

    result = _held_alpha_fit()

    assert result.convergence_status == "failed"
    _assert_held_alpha(result)


@pytest.mark.skipif(not homodyne_core.HAS_CMAES, reason="cmaes backend not importable")
@pytest.mark.parametrize("stage", ["before_the_search", "during_the_search"])
def test_failed_search_reports_the_held_value(monkeypatch, stage):
    if stage == "during_the_search":
        monkeypatch.setattr(CMAESWrapper, "fit", _boom)
    else:
        monkeypatch.setattr(adapter_module, "get_or_create_model", _boom)
    cmaes = {"enable": True, "auto_select": False, "warmstart_auto_skip": False}

    result = _held_alpha_fit({"cmaes": cmaes}, use_adapter=False)

    assert result.convergence_status == "failed"
    assert result.device_info["method"] == "cmaes"
    _assert_held_alpha(result)


def test_sequential_average_keeps_a_held_value_exactly():
    extra = {
        "optimization": {
            "max_iterations": 3,
            "sequential": {"weighting": "uniform"},
            "stratification": {"force_sequential_fallback": True},
        },
        "parameter_space": {"bounds": [{"name": "alpha", "min": _HELD_ALPHA, "max": _HELD_ALPHA}]},
    }
    config = ConfigManager(config_override=base._config("static_anisotropic", extra_top=extra))
    data = base._synthetic_data("static_anisotropic", n_t=10, n_phi=1)

    result = fit_nlsq_jax(data, config, use_adapter=False)

    names = list(base._PHYSICAL_BY_MODE["static_anisotropic"])
    index = len(result.parameters) - len(names) + names.index("alpha")
    assert "Sequential" in str(result.recovery_actions)
    assert result.parameters[index] == _HELD_ALPHA


def _two_component_all_held(per_angle_mode):
    raw, data = _two_component_config()
    space = HeterodyneParameterSpace.from_config(raw)
    raw.setdefault("initial_parameters", {})["fixed_parameters"] = {
        name: float(space.values[name]) for name in ALL_PARAM_NAMES
    }
    nlsq = raw.setdefault("optimization", {}).setdefault("nlsq", {})
    nlsq.setdefault("anti_degeneracy", {})["per_angle_mode"] = per_angle_mode
    return ConfigManager(config_override=raw), data


def test_two_component_constant_mode_with_everything_held_is_an_error():
    config, data = _two_component_all_held("constant")

    with pytest.raises(ValueError, match="nothing left to optimize"):
        fit_nlsq(data, config)


def test_two_component_everything_held_still_fits_the_scaling():
    config, data = _two_component_all_held("averaged")

    assert fit_nlsq(data, config).convergence_status == "converged"


# --- a search must not end worse than it started, and its own verdict counts ----


def _search_result(parameters, chi_squared, converged):
    return CMAESResult(
        parameters=np.asarray(parameters, dtype=np.float64),
        covariance=None,
        chi_squared=chi_squared,
        success=True,
        diagnostics={"convergence_reason": "ftol", "converged": converged},
        method_used="cmaes",
        nlsq_refined=True,
    )


def _warm_start(converged, chi_squared):
    def run(self, *, p0, **kwargs):
        return {
            "adoptable": True,
            "success": converged,
            "popt": np.asarray(p0, dtype=np.float64),
            "pcov": None,
            "chi_squared": chi_squared,
            "cost": chi_squared,  # a robust warm start is eligible only with a finite cost
        }

    return run


@pytest.mark.skipif(not homodyne_core.HAS_CMAES, reason="cmaes backend not importable")
@pytest.mark.parametrize("warmstart", ["off", "not_adopted"])
def test_search_worse_than_the_start_returns_the_start(monkeypatch, warmstart):
    seen = {}

    def worse(self, model_func, xdata, ydata, p0, bounds, sigma=None, **kwargs):
        seen["start"] = np.array(p0, dtype=np.float64)
        return _search_result(bounds[1], 1e30, converged=True)

    monkeypatch.setattr(CMAESWrapper, "fit", worse)
    monkeypatch.setattr(
        CMAESWrapper,
        "_run_nlsq_refinement",
        lambda self, **kwargs: {"adoptable": False, "success": False, "chi_squared": None},
    )
    cmaes = {"enable": True, "auto_select": False, "nlsq_warmstart": warmstart != "off"}

    result = _held_alpha_fit({"cmaes": cmaes}, use_adapter=False)

    assert (result.convergence_status, result.quality_flag) == ("failed", "poor")
    assert result.chi_squared < 1e30
    # D0 and D_offset are the free physical parameters around the held alpha.
    np.testing.assert_array_equal(result.parameters[[-3, -1]], seen["start"][-2:])
    _assert_held_alpha(result)


@pytest.mark.skipif(not homodyne_core.HAS_CMAES, reason="cmaes backend not importable")
def test_search_no_worse_than_the_start_is_kept(monkeypatch):
    def same(self, model_func, xdata, ydata, p0, bounds, sigma=None, **kwargs):
        return _search_result(p0, 0.0, converged=True)

    monkeypatch.setattr(CMAESWrapper, "fit", same)
    cmaes = {"enable": True, "auto_select": False, "nlsq_warmstart": False}

    result = _held_alpha_fit({"cmaes": cmaes}, use_adapter=False)

    assert result.convergence_status == "converged"
    assert result.chi_squared == 0.0


@pytest.mark.skipif(not homodyne_core.HAS_CMAES, reason="cmaes backend not importable")
@pytest.mark.parametrize("auto_skip", [False, True], ids=["after_search", "auto_skip"])
@pytest.mark.parametrize("converged", [False, True])
def test_kept_warm_start_reports_its_own_verdict(monkeypatch, converged, auto_skip):
    def worse(self, model_func, xdata, ydata, p0, bounds, sigma=None, **kwargs):
        return _search_result(bounds[1], 1e30, converged=not converged)

    monkeypatch.setattr(CMAESWrapper, "fit", worse)
    monkeypatch.setattr(CMAESWrapper, "_run_nlsq_refinement", _warm_start(converged, 0.0))
    cmaes = {"enable": True, "auto_select": False, "warmstart_auto_skip": auto_skip}

    result = _held_alpha_fit({"cmaes": cmaes}, use_adapter=False)

    assert result.chi_squared == 0.0
    assert result.convergence_status == ("converged" if converged else "failed")


def _per_angle_search(monkeypatch, search):
    """Run the per-angle search with a local fit that raises."""

    def no_local_fit(*args, **kwargs):
        raise RuntimeError("forced")

    model, c2, phi = make_synthetic_two_component(n_phi=1, n_t=12)
    manager = model.param_manager
    lower, upper = manager.get_bounds()
    start = np.clip(manager.get_initial_values(), lower, upper)
    monkeypatch.setattr(hc, "_fit_local", no_local_fit)
    monkeypatch.setattr(hc, "fit_with_cmaes", lambda **kwargs: search(start, upper))
    return hc._fit_cmaes(model, c2[0], float(phi[0]), NLSQConfig(), None), start


@pytest.mark.skipif(not hc.HAS_CMAES, reason="cmaes backend not importable")
@pytest.mark.parametrize("eligible", [True, False])
def test_two_component_search_worse_than_the_start_returns_the_start(monkeypatch, eligible):
    def search(start, upper):
        result = _search_result(upper, 1e30, converged=True)
        result.success = eligible
        return result

    result, start = _per_angle_search(monkeypatch, search)

    assert not result.success
    np.testing.assert_array_equal(result.parameters, start)
    assert result.metadata["cmaes_winner"] == "start"
    assert result.metadata["global_escape"] == "cmaes_start_kept"
    assert result.metadata["quality_flag"] == "poor"
    assert result.fitted_correlation is not None


@pytest.mark.skipif(not hc.HAS_CMAES, reason="cmaes backend not importable")
@pytest.mark.parametrize("converged", [False, True])
def test_two_component_search_verdict_is_not_the_polish(monkeypatch, converged):
    result, start = _per_angle_search(
        monkeypatch, lambda start, upper: _search_result(start, 0.0, converged)
    )

    assert result.success is converged
    assert result.metadata["cmaes_winner"] == "cmaes"
    assert result.fitted_correlation is not None


# --- the verdict belongs to the returned values -------------------------------


def _refined_search(monkeypatch, reason, max_nfev):
    class _Search:
        def __init__(self, config):
            pass

        def fit(self, f, xdata, ydata, p0, bounds, sigma=None):
            return {"popt": np.asarray(p0), "cmaes_diagnostics": {"convergence_reason": reason}}

    monkeypatch.setattr("nlsq.global_optimization.CMAESOptimizer", _Search)
    config = CMAESWrapperConfig(
        normalize=False,
        refinement_workflow="standard",
        refinement_max_nfev=max_nfev,
        auto_memory=False,
    )
    x = np.arange(1.0, 9.0)
    return CMAESWrapper(config).fit(
        lambda x, a: a * x, x, 2.0 * x, np.array([1.0]), (np.array([0.0]), np.array([4.0]))
    )


@pytest.mark.parametrize(
    ("reason", "max_nfev", "converged"),
    [("xtol", 1, False), ("max_generations", 200, True)],
    ids=["refinement_unconverged", "refinement_converged"],
)
def test_refined_values_carry_the_refinement_verdict(monkeypatch, reason, max_nfev, converged):
    result = _refined_search(monkeypatch, reason, max_nfev)

    assert result.nlsq_refined
    assert result.diagnostics["refinement_converged"] is converged
    assert result.diagnostics["converged"] is converged


@pytest.mark.skipif(not hc.HAS_CMAES, reason="cmaes backend not importable")
@pytest.mark.parametrize(("per_angle_mode", "n_phi"), [("individual", 2), ("auto", 3)])
def test_joint_search_needs_its_refinement_to_converge_too(monkeypatch, per_angle_mode, n_phi):
    def fake(model_func, xdata, ydata, p0, bounds, sigma=None, config=None, rank_residual_fn=None):
        return CMAESResult(
            parameters=np.asarray(p0, dtype=np.float64),
            covariance=None,
            chi_squared=0.0,
            success=True,
            diagnostics={"convergence_reason": "ftol", "converged": False},
            method_used="cmaes",
            nlsq_refined=True,
        )

    monkeypatch.setattr(hc, "fit_with_cmaes", fake)
    monkeypatch.setattr(hc, "_warmstart_auto_skip_decision", lambda *a, **k: (False, 0.0))
    model, c2, phi = make_synthetic_two_component(n_phi=n_phi, n_t=12)
    config = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": per_angle_mode,
            "enable_cmaes": True,
            "cmaes_max_iterations": 5,
            "max_nfev": 30,
        }
    )

    result = hc.fit_nlsq_multi_phi(model, c2, phi, config, None)

    assert result.nlsq_diagnostics.get("global_escape") == "cmaes"
    assert result.convergence_status == "failed"


# --- held values on the remaining routes --------------------------------------


def test_multi_start_keeps_the_free_covariance_when_a_value_is_held():
    result = _held_alpha_fit(nlsq={"multi_start": {"enable": True, "n_starts": 1, "n_workers": 1}})

    _assert_held_alpha(result)
    names = list(base._PHYSICAL_BY_MODE["static_anisotropic"])
    index = len(result.parameters) - len(names) + names.index("alpha")
    assert np.all(np.delete(result.uncertainties, index) > 0.0)
    assert np.all(np.isfinite(result.covariance))
    assert np.all(result.covariance[index] == 0.0)
    assert np.all(result.covariance[:, index] == 0.0)


@pytest.mark.parametrize("measured", [True, False])
def test_sequential_held_covariance_needs_a_measurement(monkeypatch, measured):
    def solve(subset, residual_func, initial_params, bounds, **kwargs):
        n = len(initial_params)
        return {
            "parameters": np.asarray(initial_params),
            "covariance": np.eye(n) if measured else np.full((n, n), np.nan),
            "cost": 1.0,
            "success": True,
            "n_iterations": 1,
            "message": "",
            "n_points": subset.n_points,
            "phi_angle": subset.phi_angle,
            "jac_initial_norms": None,
            "jac_final_norms": None,
        }

    monkeypatch.setattr(sequential_module, "optimize_single_angle", solve)
    n_points = 12
    t = np.linspace(0.0, 1.0, n_points)

    result = sequential_module.optimize_per_angle_sequential(
        phi=np.zeros(n_points),
        t1=t,
        t2=t,
        g2_exp=t,
        residual_func=lambda params, *args: t,
        initial_params=np.array([1.0, 2.0]),
        bounds=(np.array([0.0, 2.0]), np.array([5.0, 2.0])),
    )

    covariance = result.combined_covariance
    if measured:
        assert np.all(covariance[1] == 0.0) and np.all(covariance[:, 1] == 0.0)
    else:
        assert np.all(np.isnan(covariance))


@pytest.mark.parametrize("sequential", [False, True], ids=["standard", "sequential"])
@pytest.mark.parametrize(
    ("name", "value", "transform"),
    [
        ("gamma_dot_t0", 0.01, {"enable_gamma_dot_log": True}),  # exp(log(v)) is off by one ulp
        ("beta", 0.1, {"enable_beta_centering": True, "beta_reference": 1e16}),  # gives 0.0
    ],
    ids=["gamma_log", "beta_centering"],
)
def test_a_shear_transform_leaves_a_held_value_alone(name, value, transform, sequential):
    def fit(nlsq):
        optimization = {"nlsq": nlsq}
        if sequential:
            optimization["stratification"] = {"force_sequential_fallback": True}
        extra = {
            "optimization": optimization,
            "parameter_space": {"bounds": [{"name": name, "min": value, "max": value}]},
        }
        config = ConfigManager(config_override=base._config("laminar_flow", extra_top=extra))
        return fit_nlsq_jax(base._synthetic_data("laminar_flow"), config, use_adapter=False)

    result = fit({"shear_transforms": transform})
    control = fit({})

    params = np.asarray(result.parameters).ravel()
    index = base._physical_index(len(params), base._ALL_PHYSICAL_NAMES, name)
    assert (result.device_info.get("strategy") == "sequential_per_angle") is sequential
    assert params[index] == value
    assert result.uncertainties[index] == 0.0
    # The transform only acts on the held value, so the solve itself is unchanged.
    np.testing.assert_array_equal(params, np.asarray(control.parameters).ravel())
    assert result.chi_squared == control.chi_squared
