"""#105: equal bounds hold a physical parameter when the solver classes are called directly.

``fit_nlsq_jax`` resolves the held parameters and hands them to the solver classes. A
caller that uses ``NLSQAdapter.fit`` or ``NLSQWrapper.fit`` itself must get the same rule.
"""

import copy
import logging

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from tests.optimization._heterodyne_fixtures import make_cfgmgr_and_data
from xpcsjax.config import ConfigManager
from xpcsjax.config.heterodyne_parameter_manager import (
    ParameterManager as HeterodyneParameterManager,
)
from xpcsjax.config.heterodyne_parameter_space import ALL_PARAM_NAMES
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.adapter import NLSQAdapter
from xpcsjax.optimization.nlsq.core import (
    _get_param_names,
    _load_initial_params_from_config,
    _normalize_data_to_object,
)
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

_MODE = "static_anisotropic"
_HELD = -1.0  # differs from the starting value -1.2
_N_PHYSICAL = 3  # D0, alpha, D_offset
_HELD_CONTRAST = 0.28  # near the simulated 0.3, so every per-angle fit still converges


def _force_out_of_core(monkeypatch):
    decision = StrategyDecision(NLSQStrategy.OUT_OF_CORE, 0.001, 0.0, 1.0, "forced")
    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: decision)


_ROUTES = {
    # route: (angles, extra optimization settings)
    "adapter": (2, None),
    "standard": (2, None),
    "out_of_core": (2, None),
    "sequential": (1, {"stratification": {"force_sequential_fallback": True}}),
}


def _direct_fit(
    route, monkeypatch, *, held, omit_bounds=False, dense_seed=False, free=False, loss=None
):
    """One direct solver call; ``held`` holds alpha by equal bounds, else ``fixed_parameters``.

    ``free`` holds nothing at all. ``dense_seed`` starts from
    ``[contrast x 2 | offset x 2 | physics]`` on two angles. ``loss`` pins
    ``optimization.nlsq.loss`` (the default is ``soft_l1``).
    """
    n_phi, extra = _ROUTES[route]
    if dense_seed:
        n_phi = 2
    optimization = {"max_iterations": 3, **(extra or {})}
    if loss is not None:
        optimization["nlsq"] = {"loss": loss}
    config = ConfigManager(
        config_override=base._config(
            _MODE,
            fixed_parameters=None if held or free else {"alpha": _HELD},
            extra_top={"optimization": optimization},
        )
    )
    data = base._synthetic_data(_MODE, n_t=10, n_phi=n_phi)
    initial, scaling = _load_initial_params_from_config(config, _MODE, data)
    names = _get_param_names(_MODE)
    x0 = np.array([initial[name] for name in names])
    lower = np.array([0.0, 0.5, 100.0, -2.0, -100.0])
    upper = np.array([1.0, 1.5, 1e5, 2.0, 100.0])
    if held:
        lower[names.index("alpha")] = upper[names.index("alpha")] = _HELD
    if dense_seed:
        x0, lower, upper = (
            np.concatenate([np.repeat(v[:2], 2), v[2:]]) for v in (x0, lower, upper)
        )
    obj = _normalize_data_to_object(data, config, logging.getLogger(__name__))
    if route == "out_of_core":
        _force_out_of_core(monkeypatch)
    solver = NLSQAdapter() if route == "adapter" else NLSQWrapper(enable_recovery=False)
    return solver.fit(
        obj,
        config,
        x0,
        None if omit_bounds else (lower, upper),
        analysis_mode=_MODE,
        per_angle_scaling_initial=scaling,
    )


@pytest.mark.parametrize("route", ["standard", "out_of_core", "sequential"])
def test_direct_call_without_bounds_holds_a_configured_fixed_parameter(route, monkeypatch):
    # The config's nominal alpha bounds are unequal; only fixed_parameters holds it.
    result = _direct_fit(route, monkeypatch, held=False, omit_bounds=True)

    index = len(result.parameters) - _N_PHYSICAL + 1  # alpha
    assert result.convergence_status != "failed"
    assert result.parameters[index] == _HELD
    assert result.uncertainties[index] == 0.0


def test_direct_call_with_a_dense_seed_and_no_bounds_holds_a_configured_fixed_parameter(
    monkeypatch,
):
    # Sequential only: a dense seed on the standard path does not converge even with explicit
    # bounds (rank-deficient Jacobian), so it says nothing about the omitted bounds.
    # Pinned to ``linear``: under the default ``soft_l1`` both per-angle sub-fits stop at the
    # 1000-function-evaluation budget (status 0) and the call raises "0/2 angles converged"; with
    # a 20000 budget they reach ftol at ~2500 evaluations. A convergence-budget matter, not the
    # held-parameter rule under test (the omitted-bounds soft_l1 case is covered above).
    result = _direct_fit(
        "sequential", monkeypatch, held=False, omit_bounds=True, dense_seed=True, loss="linear"
    )

    index = len(result.parameters) - _N_PHYSICAL + 1  # alpha
    assert len(result.parameters) == 2 * 2 + _N_PHYSICAL
    assert result.convergence_status != "failed"
    assert result.parameters[index] == _HELD
    assert result.uncertainties[index] == 0.0


@pytest.mark.parametrize("route", list(_ROUTES))
def test_direct_call_with_equal_bounds_holds_the_parameter(route, monkeypatch):
    held = _direct_fit(route, monkeypatch, held=True)
    fixed = _direct_fit(route, monkeypatch, held=False)

    index = len(held.parameters) - _N_PHYSICAL + 1  # alpha
    assert held.convergence_status != "failed"
    assert held.parameters[index] == _HELD
    assert held.uncertainties[index] == 0.0
    # A held value is not a degree of freedom: the fit matches the one that lists
    # the parameter as fixed, reduced chi-squared included.
    np.testing.assert_allclose(held.parameters, fixed.parameters, rtol=1e-9)
    np.testing.assert_allclose(held.reduced_chi_squared, fixed.reduced_chi_squared, rtol=1e-9)


# --- two_component parameter manager ------------------------------------------

_HELD_D0 = 9000.0  # differs from the fixture's starting value


def _manager():
    cfg, _ = make_cfgmgr_and_data(n_phi=2, n_t=12)
    return HeterodyneParameterManager.from_config(copy.deepcopy(cfg.config))


def test_set_bounds_with_equal_bounds_holds_the_parameter():
    pm = _manager()
    n_varying = pm.n_varying

    pm.set_bounds("D0_ref", _HELD_D0, _HELD_D0)

    assert "D0_ref" not in pm.varying_names
    assert pm.n_varying == n_varying - 1
    assert pm.get_parameter_dict()["D0_ref"] == _HELD_D0
    assert pm.get_full_values()[ALL_PARAM_NAMES.index("D0_ref")] == _HELD_D0
    assert len(pm.get_initial_values()) == len(pm.get_bounds()[0]) == n_varying - 1


@pytest.mark.parametrize(
    "tie", [{"D0_sample": "D0_ref"}, {"D0_ref": "D0_sample"}], ids=["parent", "child"]
)
def test_set_bounds_with_equal_bounds_on_a_tied_parameter_is_rejected(tie):
    cfg, _ = make_cfgmgr_and_data(n_phi=2, n_t=12)
    raw = copy.deepcopy(cfg.config)
    raw.setdefault("initial_parameters", {})["tied_parameters"] = tie
    pm = HeterodyneParameterManager.from_config(raw)

    with pytest.raises(ValueError, match="D0_ref"):
        pm.set_bounds("D0_ref", _HELD_D0, _HELD_D0)


def test_reseed_keeps_a_parameter_held_by_equal_bounds(caplog):
    pm = _manager()
    pm.set_bounds("D0_ref", _HELD_D0, _HELD_D0)
    full = np.array(pm.get_full_values())
    full[ALL_PARAM_NAMES.index("D0_ref")] = 1234.0

    with caplog.at_level("WARNING"):
        pm.reseed_initial_values(full)

    assert pm.get_parameter_dict()["D0_ref"] == _HELD_D0
    assert pm.get_full_values()[ALL_PARAM_NAMES.index("D0_ref")] == _HELD_D0
    # The warning names the parameter, the value it keeps and the value it ignored.
    assert any("D0_ref" in m and f"{_HELD_D0:g}" in m and "1234" in m for m in caplog.messages), (
        caplog.messages
    )
    # The other parameters still take the new starting point.
    pm.reseed_initial_values({"D0_sample": 4321.0})
    assert pm.get_parameter_dict()["D0_sample"] == 4321.0


@pytest.mark.parametrize("solver", [NLSQAdapter, NLSQWrapper], ids=["adapter", "wrapper"])
def test_direct_call_holds_a_scaling_value(solver):
    config = ConfigManager(
        config_override=base._config(_MODE, extra_top={"optimization": {"max_iterations": 3}})
    )
    data = base._synthetic_data(_MODE, n_t=10, n_phi=2)
    initial, scaling = _load_initial_params_from_config(config, _MODE, data)
    names = _get_param_names(_MODE)
    x0 = np.array([initial[name] for name in names])
    lower = np.array([0.0, 0.5, 100.0, -2.0, -100.0])
    upper = np.array([1.0, 1.5, 1e5, 2.0, 100.0])
    lower[0] = upper[0] = _HELD_CONTRAST  # contrast
    x0[0] = 0.3  # the start differs from the held value
    obj = _normalize_data_to_object(data, config, logging.getLogger(__name__))

    result = solver().fit(
        obj, config, x0, (lower, upper), analysis_mode=_MODE, per_angle_scaling_initial=scaling
    )

    assert result.convergence_status != "failed"
    # The adapter reports the compact [contrast, offset | physics]; the wrapper the dense head.
    n_contrast = 1 if solver is NLSQAdapter else 2
    assert np.all(result.parameters[:n_contrast] == _HELD_CONTRAST)
    assert np.all(result.uncertainties[:n_contrast] == 0.0)
    assert np.all(np.isfinite(result.parameters))


# --- direct two_component calls (#105 issue comments) -------------------------


def _held_model(n_phi=3, hold=("D0_ref",), all_physics=False):
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component

    model, c2, phi = make_synthetic_two_component(n_phi=n_phi, n_t=12)
    names = list(ALL_PARAM_NAMES) if all_physics else list(hold)
    for name in names:
        value = float(model.param_manager.get_parameter_dict()[name])
        model.param_manager.set_bounds(name, value, value)
    return model, c2, phi


def test_direct_all_held_constant_fit_names_the_problem():
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_multi_phi

    model, c2, phi = _held_model(all_physics=True)
    config = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": "constant"})

    with pytest.raises(ValueError, match="nothing left to optimize"):
        fit_nlsq_multi_phi(model, c2, phi, config)


@pytest.mark.parametrize("cmaes", [False, True], ids=["local", "cmaes"])
def test_direct_all_held_single_angle_fit_names_the_problem(cmaes):
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_jax

    model, c2, phi = _held_model(n_phi=1, all_physics=True)
    config = NLSQConfig.from_dict({"analysis_mode": "two_component", "max_iterations": 3})
    config.enable_cmaes = cmaes

    with pytest.raises(ValueError, match="nothing left to optimize"):
        fit_nlsq_jax(model, c2[0], float(phi[0]), config)


@pytest.mark.parametrize("failing", [False, True], ids=["success", "failure"])
def test_direct_single_angle_fit_returns_the_full_vector_with_held_entries(failing, monkeypatch):
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_jax

    model, c2, phi = _held_model(n_phi=1, hold=("D0_ref",))
    held_value = float(model.param_manager.get_parameter_dict()["D0_ref"])
    index = ALL_PARAM_NAMES.index("D0_ref")
    config = NLSQConfig.from_dict({"analysis_mode": "two_component", "max_iterations": 3})
    if failing:
        # Both solvers fail, so the fallback cannot supply a result.
        for solver in ("NLSQAdapter.fit_jax", "NLSQAdapter.fit", "NLSQWrapper.fit"):
            monkeypatch.setattr(
                f"xpcsjax.optimization.nlsq.heterodyne_adapter.{solver}",
                lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
            )

    result = fit_nlsq_jax(model, c2[0], float(phi[0]), config)

    params = np.asarray(result.parameters)
    assert params.size >= len(ALL_PARAM_NAMES)
    assert params[index] == held_value
    assert np.asarray(result.uncertainties)[index] == 0.0
    if failing:
        assert not result.success
    else:
        assert result.success
        # Every per-parameter field is in the full layout, the Jacobian included.
        assert result.jacobian is None or result.jacobian.shape[1] == len(ALL_PARAM_NAMES)
        if result.jacobian is not None:
            assert np.all(result.jacobian[:, index] == 0.0)


def test_full_vector_result_expands_the_jacobian_columns():
    from xpcsjax.optimization.nlsq.heterodyne_core import _with_held_entries
    from xpcsjax.optimization.nlsq.heterodyne_results import NLSQResult

    model, _, _ = _held_model(n_phi=1, hold=("D0_ref",))
    pm = model.param_manager
    n_vary = pm.n_varying
    result = NLSQResult(
        parameters=np.asarray(pm.get_initial_values()),
        parameter_names=list(pm.varying_names),
        success=True,
        message="ok",
        jacobian=np.ones((5, n_vary)),
    )

    full = _with_held_entries(result, model)

    assert full.jacobian.shape == (5, len(ALL_PARAM_NAMES))
    assert np.all(full.jacobian[:, ALL_PARAM_NAMES.index("D0_ref")] == 0.0)
    assert full.jacobian.sum() == 5 * n_vary


# --- direct calls with a scaling hold: dense layouts and bounds=None ----------------


def _scaling_fit(route, monkeypatch, *, dense, bounds_given, held_slots=(0,)):
    """Direct ``NLSQWrapper.fit`` with contrast slots held by equal bounds.

    ``dense`` uses the ``[c0, c1 | o0, o1 | physics]`` layout and holds ``held_slots`` of the
    contrast block (a mixed hold when one slot stays free); otherwise the compact layout
    holds the single contrast. ``bounds_given=False`` passes ``bounds=None`` and relies on
    the configured bounds.
    """
    n_phi = 2
    top = {
        "optimization": {
            "max_iterations": 3,
            **(
                {"stratification": {"force_sequential_fallback": True}}
                if route == "sequential"
                else {}
            ),
        }
    }
    if not dense:
        top["parameter_space"] = {
            "bounds": [{"name": "contrast", "min": _HELD_CONTRAST, "max": _HELD_CONTRAST}]
        }
    config = ConfigManager(config_override=base._config(_MODE, extra_top=top))
    data = base._synthetic_data(_MODE, n_t=10, n_phi=n_phi)
    initial, scaling = _load_initial_params_from_config(config, _MODE, data)
    names = _get_param_names(_MODE)
    physical = np.array([initial[name] for name in names[2:]])
    p_lo, p_hi = np.array([100.0, -2.0, -100.0]), np.array([1e5, 2.0, 100.0])
    p_lo = np.array([-1e4, -2.0, -1e5])
    p_hi = np.array([1e5, 2.0, 1e5])
    if dense:
        x0 = np.concatenate([[0.3] * n_phi, [0.8] * n_phi, physical])
        lower = np.concatenate([[0.0] * n_phi, [0.5] * n_phi, p_lo])
        upper = np.concatenate([[1.0] * n_phi, [1.5] * n_phi, p_hi])
        for slot in held_slots:
            x0[slot] = lower[slot] = upper[slot] = _HELD_CONTRAST
    else:
        x0 = np.concatenate([[_HELD_CONTRAST, 0.8], physical])
        lower = np.concatenate([[_HELD_CONTRAST, 0.5], p_lo])
        upper = np.concatenate([[_HELD_CONTRAST, 1.5], p_hi])
    obj = _normalize_data_to_object(data, config, logging.getLogger(__name__))
    if route == "out_of_core":
        _force_out_of_core(monkeypatch)
    return NLSQWrapper(enable_recovery=False).fit(
        obj,
        config,
        x0,
        (lower, upper) if bounds_given else None,
        analysis_mode=_MODE,
        per_angle_scaling_initial=scaling,
    )


@pytest.mark.parametrize("route", ["sequential", "out_of_core"])
@pytest.mark.parametrize("held_slots", [(0,), (1,), (0, 1)], ids=["first", "second", "both"])
def test_dense_scaling_head_holds_exactly_the_equal_bounds_slots(route, held_slots, monkeypatch):
    result = _scaling_fit(route, monkeypatch, dense=True, bounds_given=True, held_slots=held_slots)

    contrast = np.asarray(result.parameters)[:2]
    unc = np.asarray(result.uncertainties)[:2]
    for slot in range(2):
        if slot in held_slots:
            assert contrast[slot] == _HELD_CONTRAST
            assert unc[slot] == 0.0
        else:
            assert contrast[slot] != _HELD_CONTRAST  # a free slot is not mistaken for a held one
    assert np.all(np.isfinite(np.asarray(result.parameters)))


@pytest.mark.parametrize("route", ["sequential", "out_of_core"])
def test_bounds_none_uses_the_configured_equal_bounds(route, monkeypatch):
    result = _scaling_fit(route, monkeypatch, dense=False, bounds_given=False)

    contrast = np.asarray(result.parameters)[:2]
    assert np.all(contrast == _HELD_CONTRAST)
    assert np.all(np.asarray(result.uncertainties)[:2] == 0.0)


# --- the direct-call behaviour change, pinned on purpose ----------------------------


def _direct_wrapper_call(**config_kwargs):
    config = ConfigManager(
        config_override=base._config(
            _MODE, extra_top={"optimization": {"max_iterations": 3}}, **config_kwargs
        )
    )
    data = base._synthetic_data(_MODE, n_t=10, n_phi=2)
    initial, scaling = _load_initial_params_from_config(config, _MODE, data)
    x0 = np.array([initial[name] for name in _get_param_names(_MODE)])
    lower = np.array([0.0, 0.5, 100.0, -2.0, -100.0])
    upper = np.array([1.0, 1.5, 1e5, 2.0, 100.0])
    obj = _normalize_data_to_object(data, config, logging.getLogger(__name__))
    return NLSQWrapper(enable_recovery=False).fit(
        obj, config, x0, (lower, upper), analysis_mode=_MODE, per_angle_scaling_initial=scaling
    )


def test_direct_call_now_honours_active_parameters():
    # Before #105 a direct caller fitted every parameter whatever the config listed.
    result = _direct_wrapper_call(active_parameters=["D0", "alpha"])

    d_offset = len(result.parameters) - _N_PHYSICAL + 2
    assert result.parameters[d_offset] == 50.0  # the initial value, not fitted
    assert result.uncertainties[d_offset] == 0.0


def test_direct_call_now_validates_the_fixed_parameter_names():
    # #100's validation runs on a direct call too: a typo no longer passes silently.
    with pytest.raises(ValueError, match="D0_typo"):
        _direct_wrapper_call(fixed_parameters={"D0_typo": 1.0})


# --- dense per-angle seed on the standard direct route -------------------------


class _SolverBoundaryError(Exception):
    """Stops the fit once the standard solver has been handed its inputs."""


def _standard_solver_inputs(
    monkeypatch,
    *,
    dense,
    hold=(),
    rows=2,
    n_angles=2,
    conflicting_override=False,
    stub_covariance=False,
):
    """Run ``NLSQWrapper.fit`` on two angles up to the solver; return what it receives.

    ``dense`` seeds ``[c0, c1, o0, o1, *physical]``, otherwise the compact
    ``[c, o, *physical]``. ``hold`` lists slot names (``c0``/``c1``/``o0``/``o1``/``alpha``)
    held by equal bounds. Returns ``(solver_x0, solver_bounds, seed, lower, upper)`` where the
    last three are what the caller passed. ``rows`` sets how many angle rows a dense seed has and ``n_angles`` the angles in the data;
    ``conflicting_override`` adds a per-angle override that disagrees with the dense seed;
    ``stub_covariance`` makes the solver return a finite covariance and returns the fit result.
    """
    seen = {}

    def spy(self, **kwargs):
        seen["x0"] = np.asarray(kwargs["validated_params"])
        seen["bounds"] = kwargs["nlsq_bounds"]
        if stub_covariance:
            n = seen["x0"].size
            return seen["x0"], np.diag(np.arange(1.0, n + 1) ** 2) * 1e-4, {}, [], "converged"
        raise _SolverBoundaryError

    monkeypatch.setattr(NLSQWrapper, "_execute_optimization_with_fallback", spy)
    config = ConfigManager(
        config_override=base._config(_MODE, extra_top={"optimization": {"max_iterations": 3}})
    )
    data = base._synthetic_data(_MODE, n_t=10, n_phi=n_angles)
    initial, scaling = _load_initial_params_from_config(config, _MODE, data)
    physical = np.array([initial[name] for name in _get_param_names(_MODE)[2:]])
    p_lo, p_hi = np.array([100.0, -2.0, -100.0]), np.array([1e5, 2.0, 100.0])
    if dense:
        x0 = np.concatenate([[0.31, 0.29, 0.30][:rows], [0.81, 0.79, 0.80][:rows], physical])
        lower = np.concatenate([[0.0] * rows, [0.5] * rows, p_lo])
        upper = np.concatenate([[1.0] * rows, [1.5] * rows, p_hi])
        slots = {"c0": 0, "c1": 1, "o0": rows, "o1": rows + 1}
    else:
        x0 = np.concatenate([[0.3, 0.8], physical])
        lower = np.concatenate([[0.0, 0.5], p_lo])
        upper = np.concatenate([[1.0, 1.5], p_hi])
        slots = {}
    slots["alpha"] = x0.size - 2
    for name in hold:
        x0[slots[name]] = lower[slots[name]] = upper[slots[name]] = x0[slots[name]]
    if conflicting_override:
        scaling = {"contrast": [0.55, 0.45], "offset": [1.25, 1.35]}
    obj = _normalize_data_to_object(data, config, logging.getLogger(__name__))
    fit = NLSQWrapper(enable_recovery=False).fit
    args = (obj, config, x0, (lower, upper))
    kwargs = {"analysis_mode": _MODE, "per_angle_scaling_initial": scaling}
    if stub_covariance:
        return fit(*args, **kwargs), seen, x0
    with pytest.raises(_SolverBoundaryError):
        fit(*args, **kwargs)
    return seen["x0"], seen["bounds"], x0, lower, upper


@pytest.mark.parametrize("conflicting_override", [False, True], ids=["plain", "override"])
def test_standard_route_hands_a_dense_seed_to_the_solver_unchanged(
    conflicting_override, monkeypatch
):
    # [c0, c1, o0, o1, D0, alpha, D_offset]: 7 slots in, the same 7 slots and bounds out (#122).
    # A per-angle override only seeds a compact vector; it must not move a dense seed.
    solver_x0, (lo, hi), x0, lower, upper = _standard_solver_inputs(
        monkeypatch, dense=True, conflicting_override=conflicting_override
    )

    assert solver_x0.size == 2 * 2 + _N_PHYSICAL
    np.testing.assert_array_equal(solver_x0, x0)
    np.testing.assert_array_equal(lo, lower)
    np.testing.assert_array_equal(hi, upper)


def test_standard_route_expands_a_compact_seed_to_the_dense_layout(monkeypatch):
    # What fit_nlsq / fit_nlsq_jax build: [c, o, *physical] -> [c, c, o, o, *physical].
    solver_x0, (lo, hi), x0, lower, upper = _standard_solver_inputs(monkeypatch, dense=False)

    np.testing.assert_array_equal(solver_x0, np.concatenate([[x0[0]] * 2, [x0[1]] * 2, x0[2:]]))
    np.testing.assert_array_equal(lo, np.concatenate([[lower[0]] * 2, [lower[1]] * 2, lower[2:]]))
    np.testing.assert_array_equal(hi, np.concatenate([[upper[0]] * 2, [upper[1]] * 2, upper[2:]]))


@pytest.mark.parametrize(
    "hold", [("alpha",), ("c1",), ("o0",), ("c0", "o1", "alpha")], ids=lambda h: "+".join(h)
)
def test_standard_route_strips_exactly_the_held_slots_of_a_dense_seed(hold, monkeypatch):
    solver_x0, (lo, hi), x0, lower, upper = _standard_solver_inputs(
        monkeypatch, dense=True, hold=hold
    )
    slots = {"c0": 0, "c1": 1, "o0": 2, "o1": 3, "alpha": 5}
    keep = np.array([i not in {slots[h] for h in hold} for i in range(x0.size)])

    np.testing.assert_array_equal(solver_x0, x0[keep])
    np.testing.assert_array_equal(lo, lower[keep])
    np.testing.assert_array_equal(hi, upper[keep])


def test_standard_route_compact_hold_still_strips_the_expanded_slots(monkeypatch):
    # A compact alpha hold strips that physical slot; the head is still expanded per angle.
    solver_x0, _, x0, *_ = _standard_solver_inputs(monkeypatch, dense=False, hold=("alpha",))

    np.testing.assert_array_equal(
        solver_x0, np.concatenate([[x0[0]] * 2, [x0[1]] * 2, x0[2:3], x0[4:]])
    )


@pytest.mark.parametrize("held_slots", [(0,), (1,), (0, 1)], ids=["first", "second", "both"])
def test_standard_route_fit_holds_a_dense_contrast_slot(held_slots, monkeypatch):
    result = _scaling_fit(
        "standard", monkeypatch, dense=True, bounds_given=True, held_slots=held_slots
    )

    contrast = np.asarray(result.parameters)[:2]
    unc = np.asarray(result.uncertainties)[:2]
    for slot in range(2):
        if slot in held_slots:
            assert contrast[slot] == _HELD_CONTRAST
            assert unc[slot] == 0.0
        else:
            assert contrast[slot] != _HELD_CONTRAST
    assert np.all(np.isfinite(np.asarray(result.parameters)))


def test_standard_route_dense_hold_matches_the_compact_hold(monkeypatch):
    # Holding both contrast slots on a dense seed is the compact contrast hold: same solve,
    # same held values, and the held slots are not counted in the degrees of freedom.
    dense = _scaling_fit("standard", monkeypatch, dense=True, bounds_given=True, held_slots=(0, 1))
    compact = _scaling_fit("standard", monkeypatch, dense=False, bounds_given=True)

    np.testing.assert_allclose(dense.parameters, compact.parameters, rtol=1e-8)
    assert dense.nlsq_diagnostics["n_dof_effective"] == compact.nlsq_diagnostics["n_dof_effective"]
    np.testing.assert_allclose(dense.reduced_chi_squared, compact.reduced_chi_squared, rtol=1e-8)
    assert np.all(np.asarray(dense.uncertainties)[:2] == 0.0)


def _laminar_dense_call(
    monkeypatch, *, hold_first_contrast, contrast_bounds=None, contrast_seed=None
):
    """Laminar flow on three angles resolves to ``averaged``; hand it a dense seed.

    ``contrast_bounds`` is ``(lower[3], upper[3])`` and ``contrast_seed`` the three seeds.
    """
    seen = {}

    def spy(self, **kwargs):
        seen["x0"] = np.asarray(kwargs["validated_params"])
        seen["bounds"] = kwargs["nlsq_bounds"]
        raise _SolverBoundaryError

    monkeypatch.setattr(NLSQWrapper, "_execute_optimization_with_fallback", spy)
    mode, n_phi = "laminar_flow", 3
    config = ConfigManager(
        config_override=base._config(mode, extra_top={"optimization": {"max_iterations": 3}})
    )
    data = base._synthetic_data(mode, n_t=10, n_phi=n_phi)
    initial, scaling = _load_initial_params_from_config(config, mode, data)
    physical = np.array([initial[name] for name in _get_param_names(mode)[2:]])
    n_p = physical.size
    x0 = np.concatenate([[0.30, 0.31, 0.29], [0.80, 0.81, 0.79], physical])
    lower = np.concatenate([[0.0, 0.1, 0.2], [0.5, 0.6, 0.4], np.full(n_p, -1e5)])
    upper = np.concatenate([[1.0, 0.9, 0.8], [1.5, 1.4, 1.6], np.full(n_p, 1e5)])
    if contrast_bounds is not None:
        lower[:3], upper[:3] = contrast_bounds
    if contrast_seed is not None:
        x0[:3] = contrast_seed
    if hold_first_contrast:
        lower[0] = upper[0] = x0[0]
    obj = _normalize_data_to_object(data, config, logging.getLogger(__name__))
    try:
        NLSQWrapper(enable_recovery=False).fit(
            obj, config, x0, (lower, upper), analysis_mode=mode, per_angle_scaling_initial=scaling
        )
    except _SolverBoundaryError:
        pass
    return seen, x0, lower, upper


def test_averaged_mode_collapses_a_dense_seed_to_the_shared_pair(monkeypatch):
    seen, x0, lower, upper = _laminar_dense_call(monkeypatch, hold_first_contrast=False)

    n_p = x0.size - 6
    assert seen["x0"].size == 2 + n_p  # [contrast, offset | physical]
    np.testing.assert_allclose(seen["x0"][:2], [x0[:3].mean(), x0[3:6].mean()])
    np.testing.assert_array_equal(seen["x0"][2:], x0[6:])
    # one shared pair is bounded by the intersection of the per-angle bounds
    np.testing.assert_array_equal(seen["bounds"][0][:2], [lower[:3].max(), lower[3:6].max()])
    np.testing.assert_array_equal(seen["bounds"][1][:2], [upper[:3].min(), upper[3:6].min()])


def test_averaged_mode_refuses_a_held_slot_on_a_dense_seed(monkeypatch):
    with pytest.raises(ValueError, match="'averaged' per-angle mode"):
        _laminar_dense_call(monkeypatch, hold_first_contrast=True)


def test_standard_route_one_held_dense_slot_leaves_one_fewer_parameter(monkeypatch):
    free = _scaling_fit("standard", monkeypatch, dense=True, bounds_given=True, held_slots=())
    held = _scaling_fit("standard", monkeypatch, dense=True, bounds_given=True, held_slots=(1,))

    # The held slot is not a parameter: one more residual degree of freedom.
    dof_held = held.chi_squared / held.reduced_chi_squared
    dof_free = free.chi_squared / free.reduced_chi_squared
    assert round(dof_held - dof_free) == 1


def test_standard_route_dense_seed_without_bounds_holds_a_configured_fixed_parameter(monkeypatch):
    result = _direct_fit("standard", monkeypatch, held=False, omit_bounds=True, dense_seed=True)

    index = len(result.parameters) - _N_PHYSICAL + 1  # alpha
    assert result.parameters.size == 2 * 2 + _N_PHYSICAL
    assert result.parameters[index] == _HELD
    assert result.uncertainties[index] == 0.0


# --- review of #130: averaged collapse, layout guard, covariance placement -----


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        pytest.param([0.0, 0.6, 0.0], [0.4, 1.0, 1.0], id="empty"),
        pytest.param([0.0, 0.4, 0.0], [0.4, 1.0, 1.0], id="single-point"),
    ],
)
def test_averaged_mode_refuses_per_angle_bounds_without_a_common_range(lower, upper, monkeypatch):
    # The shared pair is bounded by the intersection; empty is invalid and a single point would
    # leave a fixed scalar in the solve although no slot is held.
    with pytest.raises(ValueError, match=r"contrast.*no common range"):
        _laminar_dense_call(
            monkeypatch,
            hold_first_contrast=False,
            contrast_bounds=(lower, upper),
            contrast_seed=[0.1, 0.5, 0.3] if lower[1] == 0.4 else [0.1, 0.7, 0.3],
        )


def test_averaged_mode_clips_the_mean_seed_into_the_shared_interval(monkeypatch):
    # Each seed is feasible for its own angle; their mean (0.267) is below the shared lower 0.6.
    seen, *_ = _laminar_dense_call(
        monkeypatch,
        hold_first_contrast=False,
        contrast_bounds=([0.0, 0.6, 0.0], [0.7, 1.0, 1.0]),
        contrast_seed=[0.1, 0.6, 0.1],
    )

    np.testing.assert_array_equal(seen["bounds"][0][0], 0.6)
    np.testing.assert_array_equal(seen["bounds"][1][0], 0.7)
    assert seen["x0"][0] == 0.6


def test_standard_route_refuses_a_held_seed_that_is_neither_compact_nor_dense(monkeypatch):
    # Two angles: compact is 5 slots, dense 7. A 9-slot seed (three angle rows) with a held
    # physical slot used to be read as compact and slotted wrongly.
    with pytest.raises(ValueError, match=r"exactly 5 slots .*compact.* or 7 slots .*dense"):
        _standard_solver_inputs(monkeypatch, dense=True, hold=("alpha",), rows=3)


def test_standard_route_refuses_an_overlength_held_seed_for_a_single_angle(monkeypatch):
    # One angle: compact == dense == 5 slots. A 7-slot seed with a held slot has no valid reading.
    with pytest.raises(ValueError, match=r"exactly 5 slots"):
        _standard_solver_inputs(monkeypatch, dense=True, hold=("alpha",), rows=2, n_angles=1)


def test_standard_route_dense_mixed_hold_places_the_covariance_on_the_free_slots(monkeypatch):
    # Hold c0 (head) and alpha (tail); the solver sees 5 slots and returns a finite covariance.
    result, seen, x0 = _standard_solver_inputs(
        monkeypatch, dense=True, hold=("c0", "alpha"), stub_covariance=True
    )

    assert seen["x0"].size == x0.size - 2
    unc = np.asarray(result.uncertainties)
    held = np.array([True, False, False, False, False, True, False])
    assert np.all(unc[held] == 0.0)
    free = unc[~held]
    assert np.all(np.isfinite(free)) and np.all(free > 0.0)
    # the stub variances are 1:4:9:16:25, so the free slots keep their order
    np.testing.assert_allclose(free / free[0], np.arange(1.0, 6.0))
