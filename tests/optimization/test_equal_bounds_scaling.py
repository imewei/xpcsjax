"""#103: equal bounds on contrast or offset hold the scaling value (laminar_flow and static)."""

import copy

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from tests.optimization._heterodyne_fixtures import make_cfgmgr_and_data
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import fit_nlsq
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision

# Held values that differ from the simulated ones (contrast 0.3, offset 0.8).
_HELD = {"contrast": 0.25, "offset": 0.85}
_N_PHYSICAL = {"laminar_flow": 7, "static_anisotropic": 3}


def _fit(
    mode,
    n_phi,
    which,
    per_angle_mode=None,
    *,
    held=True,
    use_adapter=False,
    extra=None,
    n_t=10,
    **nlsq_extra,
):
    nlsq = {} if per_angle_mode is None else {"anti_degeneracy": {"per_angle_mode": per_angle_mode}}
    nlsq.update(nlsq_extra)
    top = {"optimization": {"max_iterations": 3, "nlsq": nlsq, **(extra or {})}}
    if held:
        value = _HELD[which]
        top["parameter_space"] = {"bounds": [{"name": which, "min": value, "max": value}]}
    config = ConfigManager(config_override=base._config(mode, extra_top=top))
    data = base._synthetic_data(mode, n_t=n_t, n_phi=n_phi)
    return fit_nlsq_jax(data, config, use_adapter=use_adapter)


def _head(result, mode):
    """``(contrast, offset, contrast_unc, offset_unc)`` of the dense scaling-first vector."""
    n_head = len(result.parameters) - _N_PHYSICAL[mode]
    n_phi = n_head // 2
    p, u = np.asarray(result.parameters), np.asarray(result.uncertainties)
    return p[:n_phi], p[n_phi:n_head], u[:n_phi], u[n_phi:n_head]


def _assert_held(result, mode, which):
    assert result.convergence_status != "failed"
    contrast, offset, contrast_unc, offset_unc = _head(result, mode)
    held, held_unc = (contrast, contrast_unc) if which == "contrast" else (offset, offset_unc)
    assert np.all(held == _HELD[which])
    assert np.all(held_unc == 0.0)
    free = offset if which == "contrast" else contrast
    assert np.all(np.isfinite(free))
    assert np.isfinite(result.chi_squared)


_LAMINAR_MODES = ["constant", "averaged", "individual"]


@pytest.mark.parametrize("which", ["contrast", "offset"])
@pytest.mark.parametrize("per_angle_mode", _LAMINAR_MODES)
def test_laminar_equal_scaling_bounds_hold_the_value(per_angle_mode, which):
    result = _fit("laminar_flow", 2, which, per_angle_mode)

    _assert_held(result, "laminar_flow", which)
    # A held scaling value is not a degree of freedom.
    n_phi = 2
    expected = {"constant": 7, "averaged": n_phi + 7, "individual": n_phi + 7}[per_angle_mode]
    assert result.nlsq_diagnostics["n_dof_effective"] == expected


@pytest.mark.parametrize("which", ["contrast", "offset"])
def test_static_equal_scaling_bounds_hold_the_value(which):
    result = _fit("static_anisotropic", 3, which)

    _assert_held(result, "static_anisotropic", which)
    assert result.nlsq_diagnostics["n_dof_effective"] == 3 + 3  # n_phi free scaling + 3 physics


def test_both_scaling_bounds_equal_hold_both_values():
    top = {
        "optimization": {"max_iterations": 3},
        "parameter_space": {
            "bounds": [
                {"name": "contrast", "min": 0.25, "max": 0.25},
                {"name": "offset", "min": 0.85, "max": 0.85},
            ]
        },
    }
    config = ConfigManager(config_override=base._config("static_anisotropic", extra_top=top))
    result = fit_nlsq_jax(base._synthetic_data("static_anisotropic", n_t=10, n_phi=2), config)

    contrast, offset, contrast_unc, offset_unc = _head(result, "static_anisotropic")
    assert result.convergence_status != "failed"
    assert np.all(contrast == 0.25)
    assert np.all(offset == 0.85)
    assert np.all(contrast_unc == 0.0)
    assert np.all(offset_unc == 0.0)


# --- two_component ------------------------------------------------------------

_HELD_TWO = {"contrast": 0.25, "offset": 1.05}  # the fixture simulates 0.3 and 1.0


def _two_component_fit(which, per_angle_mode, n_phi=3):
    cfg, data = make_cfgmgr_and_data(n_phi=n_phi, n_t=12)
    raw = copy.deepcopy(cfg.config)
    value = _HELD_TWO[which]
    space = raw.setdefault("parameter_space", {})
    space["bounds"] = [*space.get("bounds", []), {"name": which, "min": value, "max": value}]
    nlsq = raw.setdefault("optimization", {}).setdefault("nlsq", {})
    nlsq.setdefault("anti_degeneracy", {})["per_angle_mode"] = per_angle_mode
    return fit_nlsq(data, ConfigManager(config_override=raw)), n_phi


@pytest.mark.parametrize("which", ["contrast", "offset"])
@pytest.mark.parametrize("per_angle_mode", ["averaged", "individual"])
def test_two_component_equal_scaling_bounds_hold_the_value(per_angle_mode, which):
    result, n_phi = _two_component_fit(which, per_angle_mode)

    p = np.asarray(result.parameters)
    n_scaling = 1 if per_angle_mode == "averaged" else n_phi
    contrast, offset = p[:n_scaling], p[n_scaling : 2 * n_scaling]
    # The fixture's solve can stop at max_nfev; the hold is what is under test here.
    held = contrast if which == "contrast" else offset
    assert np.all(held == _HELD_TWO[which])
    assert np.all(np.isfinite(p))
    assert np.isfinite(result.chi_squared)
    # A held scaling value is not a degree of freedom: 14 physics + the scaling
    # parameters, minus the held ones.
    n_free = 14 + 2 * n_scaling - n_scaling
    assert result.nlsq_diagnostics["covariance_dof"]["n_params"] == n_free


@pytest.mark.parametrize("which", ["contrast", "offset"])
def test_two_component_constant_mode_freezes_the_held_value(which):
    result, n_phi = _two_component_fit(which, "constant")

    diag = result.nlsq_diagnostics
    frozen = np.asarray(diag[f"{which}_per_angle_fixed"])
    assert np.all(frozen == _HELD_TWO[which])


# --- the other routes ----------------------------------------------------------


def _force_route(monkeypatch, strategy):
    decision = StrategyDecision(strategy, 0.001, 0.0, 1.0, "forced")
    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: decision)


def test_adapter_route_holds_the_scaling_value():
    result = _fit("static_anisotropic", 3, "contrast", use_adapter=True)

    _assert_held(result, "static_anisotropic", "contrast")


def test_out_of_core_route_holds_the_scaling_value(monkeypatch):
    _force_route(monkeypatch, NLSQStrategy.OUT_OF_CORE)

    result = _fit("static_anisotropic", 2, "offset")

    contrast, offset, contrast_unc, offset_unc = _head(result, "static_anisotropic")
    assert np.all(offset == _HELD["offset"])
    assert np.all(offset_unc == 0.0)
    assert np.all(np.isfinite(contrast))
    # The held offsets are not degrees of freedom: n_phi more residual dof than a free fit.
    free = _fit("static_anisotropic", 2, "offset", held=False)
    dof_held = result.chi_squared / result.reduced_chi_squared
    dof_free = free.chi_squared / free.reduced_chi_squared
    assert round(dof_held - dof_free) == 2


def test_sequential_route_holds_the_scaling_value():
    result = _fit(
        "static_anisotropic",
        1,
        "contrast",
        extra={"stratification": {"force_sequential_fallback": True}},
    )

    contrast, _, contrast_unc, _ = _head(result, "static_anisotropic")
    assert np.all(contrast == _HELD["contrast"])
    assert np.all(contrast_unc == 0.0)


# --- the two routes that cannot hold: one named error, before any data preparation ---


def _no_data_preparation(monkeypatch):
    def _boom(*_a, **_k):
        raise AssertionError("the route refused too late: data preparation already started")

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "_apply_stratification_if_needed", _boom)


def test_homodyne_hybrid_streaming_names_the_unsupported_route(monkeypatch):
    from xpcsjax.optimization.exceptions import NLSQHeldScalingNotSupportedError

    _force_route(monkeypatch, NLSQStrategy.HYBRID_STREAMING)
    _no_data_preparation(monkeypatch)

    with pytest.raises(NLSQHeldScalingNotSupportedError) as raised:
        _fit("static_anisotropic", 2, "offset")

    assert raised.value.names == ["offset"]
    assert "hybrid streaming" in raised.value.route


def test_homodyne_stratified_least_squares_names_the_unsupported_route(monkeypatch):
    from xpcsjax.optimization.exceptions import NLSQHeldScalingNotSupportedError

    _force_route(monkeypatch, NLSQStrategy.STANDARD)
    _no_data_preparation(monkeypatch)

    # 2 angles x 710 x 710 = 1.008M points: stratified least squares is really selected.
    with pytest.raises(NLSQHeldScalingNotSupportedError) as raised:
        _fit("static_anisotropic", 2, "contrast", n_t=710)

    assert raised.value.names == ["contrast"]
    assert "stratified" in raised.value.route


class _PrecheckPassedError(Exception):
    """Raised by the stand-in for the first data-preparation step."""


@pytest.mark.parametrize(
    ("n_phi", "n_t", "extra"),
    [
        pytest.param(2, 710, {"stratification": {"enabled": False}}, id="stratification-off"),
        pytest.param(1, 1001, {}, id="single-angle"),
        pytest.param(2, 710, {"stratification": {"max_imbalance_ratio": 0.5}}, id="imbalance"),
        pytest.param(2, 710, {"stratification": {"force_sequential_fallback": True}}, id="forced"),
    ],
)
def test_homodyne_precheck_lets_fits_that_do_not_take_stratified_ls_through(
    monkeypatch, n_phi, n_t, extra
):
    # >= 1M points with a held scaling slot, but real routing never picks stratified LS.
    _force_route(monkeypatch, NLSQStrategy.STANDARD)

    def _reached(*_a, **_k):
        raise _PrecheckPassedError

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "_apply_stratification_if_needed", _reached)

    with pytest.raises(_PrecheckPassedError):
        _fit("static_anisotropic", n_phi, "contrast", n_t=n_t, extra=extra)


def _held_two_component(extra_nlsq=None):
    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    raw = copy.deepcopy(cfg.config)
    space = raw.setdefault("parameter_space", {})
    space["bounds"] = [*space.get("bounds", []), {"name": "offset", "min": 1.05, "max": 1.05}]
    raw.setdefault("optimization", {}).setdefault("nlsq", {}).update(extra_nlsq or {})
    return ConfigManager(config_override=raw), data


def test_two_component_hybrid_streaming_names_the_unsupported_route(monkeypatch):
    from xpcsjax.optimization.exceptions import NLSQHeldScalingNotSupportedError
    from xpcsjax.optimization.nlsq import heterodyne_memory
    from xpcsjax.optimization.nlsq import heterodyne_stratified_data as strat_data

    monkeypatch.setattr(
        heterodyne_memory,
        "select_nlsq_strategy",
        lambda *a, **k: StrategyDecision(heterodyne_memory.NLSQStrategy.LARGE, 0.0, 0.0, 1.0, "x"),
    )

    def _boom(*_a, **_k):
        raise AssertionError("refused too late: stratified data was already built")

    monkeypatch.setattr(strat_data, "build_heterodyne_stratified_data", _boom)
    cfg, data = _held_two_component({"hybrid_streaming": {"enable": True}})

    with pytest.raises(NLSQHeldScalingNotSupportedError) as raised:
        fit_nlsq(data, cfg)

    assert raised.value.names == ["offset"]
    assert "hybrid streaming" in raised.value.route


def test_two_component_stratified_least_squares_names_the_unsupported_route(monkeypatch):
    from xpcsjax.optimization import nlsq as nlsq_pkg
    from xpcsjax.optimization.exceptions import NLSQHeldScalingNotSupportedError

    monkeypatch.setattr(nlsq_pkg, "_estimate_heterodyne_points", lambda *_a, **_k: 2_000_000)
    cfg, data = _held_two_component()

    with pytest.raises(NLSQHeldScalingNotSupportedError) as raised:
        fit_nlsq(data, cfg)

    assert raised.value.names == ["offset"]
    assert "stratified" in raised.value.route


_ESCAPES = {
    "cmaes": {"enable_cmaes": True, "cmaes_warmstart_auto_skip": False, "cmaes_max_iterations": 3},
    "multistart": {"multistart": True, "multistart_n": 2},
    "nested_multistart": {"multi_start": {"enable": True, "n_starts": 2}},
}


@pytest.mark.parametrize("per_angle_mode", ["averaged", "individual", "constant"])
@pytest.mark.parametrize("escape", list(_ESCAPES))
def test_two_component_global_escapes_hold_the_scaling_value(escape, per_angle_mode):
    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    raw = copy.deepcopy(cfg.config)
    space = raw.setdefault("parameter_space", {})
    space["bounds"] = [*space.get("bounds", []), {"name": "offset", "min": 1.05, "max": 1.05}]
    nlsq = raw.setdefault("optimization", {}).setdefault("nlsq", {})
    nlsq.update(copy.deepcopy(_ESCAPES[escape]))
    nlsq.setdefault("anti_degeneracy", {})["per_angle_mode"] = per_angle_mode

    result = fit_nlsq(data, ConfigManager(config_override=raw))

    if per_angle_mode == "constant":
        assert np.all(np.asarray(result.nlsq_diagnostics["offset_per_angle_fixed"]) == 1.05)
        return
    n_scaling = 1 if per_angle_mode == "averaged" else 3
    p, u = np.asarray(result.parameters), np.asarray(result.uncertainties)
    assert np.all(p[n_scaling : 2 * n_scaling] == 1.05)
    assert np.all(u[n_scaling : 2 * n_scaling] == 0.0)


# --- review round: covariance with held slots --------------------------------


def test_finalize_covariance_keeps_structural_zeros_of_held_slots():
    from xpcsjax.optimization.nlsq.covariance import finalize_covariance

    held = np.array([True, False, False])
    pcov = np.zeros((3, 3))
    pcov[1:, 1:] = [[4.0, 1.0], [1.0, 9.0]]  # held row/column are structural zeros

    cov, unc, placeholder = finalize_covariance(pcov, 3, held=held)

    assert not placeholder
    np.testing.assert_array_equal(unc, [0.0, 2.0, 3.0])
    np.testing.assert_array_equal(cov, pcov)

    cov, unc, placeholder = finalize_covariance(None, 3, held=held)  # nothing measured
    assert placeholder
    assert unc[0] == 0.0 and np.all(np.isnan(unc[1:]))
    assert np.all(cov[0] == 0.0) and np.all(cov[:, 0] == 0.0)


@pytest.mark.parametrize("which", ["contrast", "offset"])
@pytest.mark.parametrize("per_angle_mode", ["averaged", "individual"])
def test_two_component_engine_route_reports_zero_uncertainty_for_held_scaling(
    per_angle_mode, which
):
    result, n_phi = _two_component_fit(which, per_angle_mode)

    n_scaling = 1 if per_angle_mode == "averaged" else n_phi
    first = 0 if which == "contrast" else n_scaling
    held = slice(first, first + n_scaling)
    assert np.all(np.asarray(result.uncertainties)[held] == 0.0)
    assert np.all(np.asarray(result.covariance)[held, :][:, held] == 0.0)


def test_reverted_floor_still_holds_scaling_and_zero_uncertainty(monkeypatch):
    """A floor that discards the solve must not lose the held slots."""
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    model.param_manager.set_bounds("contrast", 0.25, 0.25)
    monkeypatch.setattr(
        hc, "_apply_joint_keep_better_floor", lambda _f, x0, solved, **k: (np.asarray(x0), True)
    )
    config = NLSQConfig.from_dict(
        {"analysis_mode": "two_component", "per_angle_mode": "individual", "max_iterations": 3}
    )

    result = hc.fit_nlsq_multi_phi(model, c2, phi, config)

    assert np.all(np.asarray(result.parameters)[:3] == 0.25)
    assert np.all(np.asarray(result.uncertainties)[:3] == 0.0)
    assert np.all(np.asarray(result.covariance)[:3, :] == 0.0)


@pytest.mark.parametrize("held, solver_count", [(False, 16), (True, 15)])
def test_legacy_averaged_path_counts_solver_parameters_for_the_covariance(
    held, solver_count, monkeypatch
):
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq import heterodyne_data_prep
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    # The rescaling call itself, not only the metadata: main passed the solver's count.
    rescaled_with = []
    real = heterodyne_data_prep.covariance_on_valid_rows

    def _spy(*args, **kwargs):
        rescaled_with.append(kwargs["n_params"])
        return real(*args, **kwargs)

    monkeypatch.setattr(heterodyne_data_prep, "covariance_on_valid_rows", _spy)

    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    if held:
        model.param_manager.set_bounds("contrast", 0.25, 0.25)
    config = NLSQConfig.from_dict(
        {"analysis_mode": "two_component", "per_angle_mode": "averaged", "max_iterations": 3}
    )

    result = hc.fit_nlsq_multi_phi(model, c2, phi, config)

    assert result.nlsq_diagnostics["covariance_dof"]["n_params"] == solver_count
    assert rescaled_with == [solver_count]


def _sequential_fit_with_conflicting_initials():
    top = {
        "optimization": {
            "max_iterations": 3,
            "nlsq": {},
            "stratification": {"force_sequential_fallback": True},
        },
        "parameter_space": {"bounds": [{"name": "contrast", "min": 0.25, "max": 0.25}]},
    }
    overrides = {"contrast": [0.4, 0.45], "offset": [0.9, 0.9]}
    config = ConfigManager(
        config_override=base._config(
            "static_anisotropic", extra_initial={"per_angle_scaling": overrides}, extra_top=top
        )
    )
    data = base._synthetic_data("static_anisotropic", n_t=10, n_phi=2)
    return fit_nlsq_jax(data, config)


def _assert_sequential_contrast_held(result):
    contrast, offset, contrast_unc, _ = _head(result, "static_anisotropic")
    assert np.all(contrast == 0.25)
    assert np.all(contrast_unc == 0.0)
    assert np.all(np.isfinite(offset))


def test_sequential_route_holds_the_value_against_conflicting_per_angle_initials():
    """Per-angle initial overrides replace the scaling seed; the hold must not follow them."""
    _assert_sequential_contrast_held(_sequential_fit_with_conflicting_initials())


def test_sequential_seed_is_pinned_before_the_strategy_sees_it(monkeypatch):
    """Safeguard 1 (wrapper): the seed handed to the strategy carries the held value."""
    seen = []
    real = wrapper_module.optimize_per_angle_sequential

    def _spy(*args, **kwargs):
        seen.append(np.array(kwargs["initial_params"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(wrapper_module, "optimize_per_angle_sequential", _spy)

    _sequential_fit_with_conflicting_initials()

    assert len(seen) == 1
    assert np.all(seen[0][:2] == 0.25)  # [contrast x 2 | offset x 2 | physics]


def test_sequential_strategy_restores_held_values_from_the_bounds(monkeypatch):
    """Safeguard 2 (strategy): a seed that disagrees with equal bounds still yields the bound."""
    real = wrapper_module.optimize_per_angle_sequential

    def _corrupt(*args, **kwargs):
        seed = np.array(kwargs["initial_params"])
        seed[:2] = [0.4, 0.45]  # what the wrapper's pin would have prevented
        return real(*args, **{**kwargs, "initial_params": seed})

    monkeypatch.setattr(wrapper_module, "optimize_per_angle_sequential", _corrupt)

    _assert_sequential_contrast_held(_sequential_fit_with_conflicting_initials())


# --- global searches hold the value too ------------------------------------------


@pytest.mark.parametrize("which", ["contrast", "offset"])
def test_homodyne_multistart_holds_the_scaling_value(which):
    result = _fit("static_anisotropic", 2, which, multi_start={"enable": True, "n_starts": 3})

    contrast, offset, contrast_unc, offset_unc = _head(result, "static_anisotropic")
    held, held_unc = (contrast, contrast_unc) if which == "contrast" else (offset, offset_unc)
    assert np.all(held == _HELD[which])
    assert np.all(held_unc == 0.0)


@pytest.mark.parametrize("which", ["contrast", "offset"])
@pytest.mark.parametrize("per_angle_mode", _LAMINAR_MODES)
def test_homodyne_cmaes_holds_the_scaling_value(per_angle_mode, which):
    result = _fit(
        "laminar_flow",
        2,
        which,
        per_angle_mode,
        cmaes={"enable": True, "max_generations": 2, "population_size": 8},
    )

    contrast, offset, contrast_unc, offset_unc = _head(result, "laminar_flow")
    held, held_unc = (contrast, contrast_unc) if which == "contrast" else (offset, offset_unc)
    assert np.all(held == _HELD[which])
    assert np.all(held_unc == 0.0)


def test_two_component_held_fit_matches_an_independent_chi_squared():
    """Recompute the fit statistic from the returned parameters with the public kernel."""
    import jax.numpy as jnp

    from xpcsjax.core.heterodyne_jax_backend import compute_residuals

    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    raw = copy.deepcopy(cfg.config)
    space = raw.setdefault("parameter_space", {})
    space["bounds"] = [*space.get("bounds", []), {"name": "contrast", "min": 0.25, "max": 0.25}]
    raw.setdefault("optimization", {}).setdefault("nlsq", {}).setdefault("anti_degeneracy", {})[
        "per_angle_mode"
    ] = "individual"
    config = ConfigManager(config_override=raw)
    result = fit_nlsq(data, config)

    from xpcsjax.core.heterodyne_model_stateful import HeterodyneModel

    model = HeterodyneModel.from_config(raw)
    p = np.asarray(result.parameters)
    contrast, offset, physics = p[:3], p[3:6], p[6:]
    assert np.all(contrast == 0.25)
    ssr = 0.0
    for i, phi in enumerate(np.asarray(data["phi_angles_list"])):
        r = compute_residuals(
            jnp.asarray(physics, dtype=jnp.float64),
            model.t,
            model.q,
            model.dt,
            float(phi),
            jnp.asarray(data["c2_exp"][i], dtype=jnp.float64),
            None,
            float(contrast[i]),
            float(offset[i]),
        )
        ssr += float(np.sum(np.asarray(r) ** 2))
    np.testing.assert_allclose(ssr, result.chi_squared, rtol=1e-6)


# --- no hold: a CMA-ES backend failure returns what main returned ---------------------


def _cmaes_backend_fails(monkeypatch):
    from xpcsjax.optimization.nlsq.cmaes_wrapper import CMAESWrapper

    def _boom(self, *_a, **_k):
        raise RuntimeError("backend failed")

    monkeypatch.setattr(CMAESWrapper, "fit", _boom)


@pytest.mark.parametrize(
    ("per_angle_mode", "n_expected"),
    [("constant", 7), ("individual", 2 * 2 + 7)],
)
def test_cmaes_failure_without_a_hold_returns_the_live_vector(
    monkeypatch, per_angle_mode, n_expected
):
    _cmaes_backend_fails(monkeypatch)

    result = _fit(
        "laminar_flow",
        2,
        "contrast",
        per_angle_mode,
        held=False,
        cmaes={"enable": True, "max_generations": 2, "population_size": 8},
    )

    assert result.convergence_status == "failed"
    # The vector the backend was handed after the mode's layout change: what main returned.
    assert len(result.parameters) == n_expected


def test_cmaes_failure_with_a_hold_returns_the_held_value_in_the_live_vector(monkeypatch):
    _cmaes_backend_fails(monkeypatch)

    result = _fit(
        "laminar_flow",
        2,
        "contrast",
        "individual",
        cmaes={"enable": True, "max_generations": 2, "population_size": 8},
    )

    assert result.convergence_status == "failed"
    contrast, _, contrast_unc, _ = _head(result, "laminar_flow")
    assert np.all(contrast == _HELD["contrast"])
    assert np.all(contrast_unc == 0.0)


def test_two_component_cmaes_warmstart_auto_skip_counts_free_parameters_only(monkeypatch):
    from xpcsjax.optimization.nlsq import heterodyne_core

    seen = []
    real = heterodyne_core._warmstart_auto_skip_decision

    def _spy(config, kind, ssr, n_data, n_params, *a, **k):
        seen.append(n_params)
        return real(config, kind, ssr, n_data, n_params, *a, **k)

    monkeypatch.setattr(heterodyne_core, "_warmstart_auto_skip_decision", _spy)
    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    raw = copy.deepcopy(cfg.config)
    space = raw.setdefault("parameter_space", {})
    space["bounds"] = [*space.get("bounds", []), {"name": "offset", "min": 1.05, "max": 1.05}]
    nlsq = raw.setdefault("optimization", {}).setdefault("nlsq", {})
    nlsq.update({"enable_cmaes": True, "cmaes_max_iterations": 3})  # auto-skip stays on
    nlsq.setdefault("anti_degeneracy", {})["per_angle_mode"] = "individual"

    fit_nlsq(data, ConfigManager(config_override=raw))

    # 3 contrast + 3 offset + 14 physics, minus the 3 held offsets.
    assert seen == [3 + 14]


# --- direct calls to the strategy functions refuse before any preparation ---------------


def _held_resolved():
    from xpcsjax.optimization.nlsq.parameter_utils import ResolvedPhysicalParameters

    return ResolvedPhysicalParameters(
        physical_names=["D0"],
        values_full=np.array([1.0]),
        lower_full=np.array([0.0]),
        upper_full=np.array([2.0]),
        free_mask=np.array([True]),
        head_lower=np.array([0.1, 0.9]),
        head_upper=np.array([0.5, 0.9]),
    )


def test_homodyne_strategy_functions_refuse_a_held_scaling_value_up_front():
    from xpcsjax.optimization.exceptions import NLSQHeldScalingNotSupportedError
    from xpcsjax.optimization.nlsq.strategies.hybrid_streaming import (
        fit_with_stratified_hybrid_streaming,
    )
    from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
        fit_with_stratified_least_squares,
    )

    # None for the data: a guard placed after preparation would fail with a TypeError.
    for fn, route in (
        (fit_with_stratified_hybrid_streaming, "hybrid streaming"),
        (fit_with_stratified_least_squares, "stratified"),
    ):
        with pytest.raises(NLSQHeldScalingNotSupportedError) as raised:
            fn(None, True, ["D0"], np.zeros(3), None, None, resolved_physical=_held_resolved())
        assert raised.value.names == ["offset"]
        assert route in raised.value.route


def test_heterodyne_strategy_functions_refuse_a_held_scaling_value_up_front():
    from xpcsjax.core import HeterodyneModel
    from xpcsjax.optimization.exceptions import NLSQHeldScalingNotSupportedError
    from xpcsjax.optimization.nlsq.heterodyne_stratified_ls import (
        fit_heterodyne_stratified_least_squares,
    )
    from xpcsjax.optimization.nlsq.strategies.heterodyne_hybrid_streaming import (
        fit_with_stratified_hybrid_streaming_heterodyne,
    )

    cfg, _ = _held_two_component()
    model = HeterodyneModel.from_config(cfg.config)

    with pytest.raises(NLSQHeldScalingNotSupportedError, match="hybrid streaming"):
        fit_with_stratified_hybrid_streaming_heterodyne(
            stratified_data=None,
            model=model,
            physical_param_names=[],
            initial_params=np.zeros(1),
            bounds=(np.zeros(1), np.ones(1)),
        )
    with pytest.raises(NLSQHeldScalingNotSupportedError, match="stratified"):
        fit_heterodyne_stratified_least_squares(
            model=model, c2=None, phi=None, config=None, weights=None
        )


def test_out_of_core_held_scaling_uncertainty_is_zero_on_a_placeholder_covariance(monkeypatch):
    from xpcsjax.optimization.nlsq.strategies import out_of_core

    _force_route(monkeypatch, NLSQStrategy.OUT_OF_CORE)
    monkeypatch.setattr(out_of_core, "_inverse_normal_matrix", lambda *_a, **_k: None)

    result = _fit("static_anisotropic", 2, "offset")

    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    _, offset, _, offset_unc = _head(result, "static_anisotropic")
    contrast_unc = _head(result, "static_anisotropic")[2]
    assert np.all(offset == _HELD["offset"])
    assert np.all(offset_unc == 0.0)  # held: exactly zero even with no covariance
    assert np.all(np.isnan(contrast_unc))  # free: unknown


@pytest.mark.parametrize(
    ("lower", "upper", "names"),
    [
        pytest.param([0.3, 0.5, 0.0], [0.3, 1.5, 2.0], ["contrast"], id="compact-contrast"),
        pytest.param([0.1, 0.9, 0.0], [0.5, 0.9, 2.0], ["offset"], id="compact-offset"),
    ],
)
def test_homodyne_strategy_functions_refuse_equal_scaling_bounds_given_alone(lower, upper, names):
    from xpcsjax.optimization.exceptions import NLSQHeldScalingNotSupportedError
    from xpcsjax.optimization.nlsq.strategies.hybrid_streaming import (
        fit_with_stratified_hybrid_streaming,
    )
    from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
        fit_with_stratified_least_squares,
    )

    bounds = (np.array(lower), np.array(upper))
    # No resolved metadata: the equal bounds themselves are the only sign of the hold.
    for fn in (fit_with_stratified_hybrid_streaming, fit_with_stratified_least_squares):
        with pytest.raises(NLSQHeldScalingNotSupportedError) as raised:
            fn(None, True, ["D0"], np.zeros(3), bounds, None)
        assert raised.value.names == names


def test_homodyne_strategy_functions_accept_unequal_scaling_bounds_up_front():
    from xpcsjax.optimization.nlsq.parameter_utils import reject_held_scaling_in_bounds

    bounds = (np.array([0.1, 0.5, 0.0]), np.array([0.5, 1.5, 2.0]))
    reject_held_scaling_in_bounds(bounds, 3, 1, "hybrid streaming route")  # no raise
    reject_held_scaling_in_bounds(None, 3, 1, "hybrid streaming route")
    # A vector shorter than the bounds (physical slots already stripped) is not misread.
    reject_held_scaling_in_bounds(bounds, 2, 1, "hybrid streaming route")


def test_typed_refusal_inside_the_heterodyne_stratified_strategy_reaches_the_caller(monkeypatch):
    from xpcsjax.optimization import nlsq as nlsq_pkg
    from xpcsjax.optimization.exceptions import NLSQHeldScalingNotSupportedError
    from xpcsjax.optimization.nlsq import heterodyne_stratified_ls

    def _refuse(**_k):
        raise NLSQHeldScalingNotSupportedError(["offset"], "stratified least-squares route")

    monkeypatch.setattr(nlsq_pkg, "_estimate_heterodyne_points", lambda *_a, **_k: 2_000_000)
    monkeypatch.setattr(
        heterodyne_stratified_ls, "fit_heterodyne_stratified_least_squares", _refuse
    )
    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)  # nothing held: the public precheck passes

    # Not the in-memory fit the best-effort fallback would have run.
    with pytest.raises(NLSQHeldScalingNotSupportedError):
        fit_nlsq(data, cfg)
