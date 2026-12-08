"""#121: equal contrast/offset bounds hold the scaling value on the large-dataset routes.

The routes are reached on small data: the stratified least-squares threshold is a module
constant (patched down here) and the chunk size is small, so the chunked code runs without
a 1M-row fit. Each fit is compared with the same fit on the in-memory route.
"""

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax

_HELD = {"contrast": 0.28, "offset": 0.85}  # simulated: contrast 0.3, offset 0.8
_N_PHYSICAL = {"laminar_flow": 7, "static_anisotropic": 3}


def _config(mode, which, per_angle_mode, *, held=True, chunk=200, max_iterations=60):
    nlsq = {} if per_angle_mode is None else {"anti_degeneracy": {"per_angle_mode": per_angle_mode}}
    top = {
        "optimization": {
            "max_iterations": max_iterations,
            "stratification": {"enabled": True, "target_chunk_size": chunk},
            "nlsq": nlsq,
        }
    }
    if held:
        value = _HELD[which]
        top["parameter_space"] = {"bounds": [{"name": which, "min": value, "max": value}]}
    return ConfigManager(config_override=base._config(mode, extra_top=top))


def _ls_fit(monkeypatch, mode, which, per_angle_mode, *, held=True, n_phi=3, in_memory=False):
    """One fit on the stratified-LS route (or, ``in_memory``, on the route it replaces)."""
    monkeypatch.setattr(wrapper_module, "STRATIFIED_LS_MIN_POINTS", 10**9 if in_memory else 1)
    config = _config(mode, which, per_angle_mode, held=held)
    data = base._synthetic_data(mode, n_t=10, n_phi=n_phi)
    result = fit_nlsq_jax(data, config, use_adapter=False)
    if not in_memory:
        assert result.recovery_actions == ["stratified_least_squares_method"]
    return result


def _head(result, mode):
    n_head = len(result.parameters) - _N_PHYSICAL[mode]
    n_phi = n_head // 2
    p, u = np.asarray(result.parameters), np.asarray(result.uncertainties)
    return p[:n_phi], p[n_phi:n_head], u[:n_phi], u[n_phi:n_head]


def _dof(result):
    return result.chi_squared / result.reduced_chi_squared


_LAMINAR_MODES = ["constant", "averaged", "individual"]


@pytest.mark.parametrize("which", ["contrast", "offset"])
@pytest.mark.parametrize(
    ("mode", "per_angle_mode"),
    [
        *(("laminar_flow", pam) for pam in _LAMINAR_MODES),
        ("static_anisotropic", None),
    ],
)
def test_stratified_ls_holds_the_scaling_value(monkeypatch, mode, per_angle_mode, which):
    held = _ls_fit(monkeypatch, mode, which, per_angle_mode)
    free = _ls_fit(monkeypatch, mode, which, per_angle_mode, held=False)
    memory = _ls_fit(monkeypatch, mode, which, per_angle_mode, in_memory=True)

    contrast, offset, contrast_unc, offset_unc = _head(held, mode)
    block, block_unc = (contrast, contrast_unc) if which == "contrast" else (offset, offset_unc)
    assert np.all(block == _HELD[which])
    assert np.all(block_unc == 0.0)
    assert np.all(np.isfinite(np.asarray(held.parameters)))
    # A held slot is not a parameter. ``averaged`` counts the expanded per-angle model, so its
    # shared slot is n_phi parameters; the frozen ``constant`` scaling never was one.
    n_removed = {"constant": 0}.get(per_angle_mode, 3)
    assert round(_dof(held) - _dof(free)) == n_removed
    # Same problem as the in-memory route: same degrees of freedom, same objective.
    assert round(_dof(held) - _dof(memory)) == 0
    assert held.convergence_status != "failed"
    assert np.isfinite(held.chi_squared)
    if mode == "static_anisotropic":  # a held slot can only constrain a converged solve
        assert held.chi_squared >= free.chi_squared * (1 - 1e-6)


# --- direct strategy calls: a hold given by dense bounds, per angle -------------------------


def _direct_ls(per_angle_mode, hold):
    import logging

    from tests.parity.test_laminar_execute_layers import _NAMES, _build_laminar_stratified_data
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
        fit_with_stratified_least_squares,
    )

    strat, init, bounds, _ = _build_laminar_stratified_data()
    lower, upper = np.array(bounds[0]), np.array(bounds[1])
    for slot, value in hold.items():
        lower[slot] = upper[slot] = init[slot] = value
    return fit_with_stratified_least_squares(
        strat,
        True,
        _NAMES,
        init,
        (lower, upper),
        logging.getLogger("test"),
        target_chunk_size=2000,
        anti_degeneracy_config={"enable": True, "per_angle_mode": per_angle_mode},
        nlsq_config_dict={"max_iterations": 30},
        analysis_mode=AnalysisMode.LAMINAR_FLOW,
    )


def test_direct_stratified_ls_holds_exactly_the_equal_bounds_slots_of_individual_mode():
    n_phi = 5
    hold = {1: 0.28, n_phi + 3: 0.85}  # contrast of angle 1, offset of angle 3
    popt, pcov, info = _direct_ls("individual", hold)

    assert popt.size == 2 * n_phi + 7
    for slot, value in hold.items():
        assert popt[slot] == value
        assert np.all(pcov[slot, :] == 0.0) and np.all(pcov[:, slot] == 0.0)
    free = [i for i in range(2 * n_phi) if i not in hold]
    assert np.all(popt[free] != 0.28) and np.all(np.isfinite(popt))
    assert info["n_params_effective"] == 2 * n_phi + 7 - len(hold)


def test_direct_stratified_ls_constant_mode_overwrites_the_frozen_value():
    popt, pcov, info = _direct_ls("constant", {2: 0.28})

    assert popt[2] == 0.28
    assert np.all(pcov[2, :] == 0.0)
    assert info["n_params_effective"] == 7  # the physics only; scaling was never a parameter


def test_direct_stratified_ls_averaged_mode_refuses_a_hold_on_some_angles():
    with pytest.raises(ValueError, match="every angle"):
        _direct_ls("averaged", {1: 0.28})


def test_direct_stratified_ls_averaged_mode_holds_a_slot_held_on_every_angle():
    popt, pcov, info = _direct_ls("averaged", dict.fromkeys(range(5), 0.28))

    assert np.all(popt[:5] == 0.28) and np.all(pcov[:5, :5] == 0.0)
    assert info["n_params_effective"] == 2 * 5 + 7 - 5


# --- two_component, stratified least-squares route (>= 1M points) ---------------------------

_TC_HELD = {"contrast": 0.28, "offset": 1.05}


def _two_component_fit(
    monkeypatch, which, per_angle_mode, *, held=True, big=True, extra=None, via="bounds"
):
    import copy

    from tests.optimization._heterodyne_fixtures import make_cfgmgr_and_data
    from xpcsjax.optimization import nlsq as nlsq_pkg
    from xpcsjax.optimization.nlsq import fit_nlsq

    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    raw = copy.deepcopy(cfg.config)
    if held and via == "bounds":
        value = _TC_HELD[which]
        space = raw.setdefault("parameter_space", {})
        space["bounds"] = [*space.get("bounds", []), {"name": which, "min": value, "max": value}]
    elif held:
        raw.setdefault("initial_parameters", {})["fixed_parameters"] = {which: _TC_HELD[which]}
    nlsq = raw.setdefault("optimization", {}).setdefault("nlsq", {})
    nlsq.setdefault("anti_degeneracy", {})["per_angle_mode"] = per_angle_mode
    nlsq.update(extra or {})
    raw["optimization"]["stratification"] = {"enabled": True, "target_chunk_size": 150}
    monkeypatch.setattr(
        nlsq_pkg, "_estimate_heterodyne_points", lambda *_a, **_k: 2_000_000 if big else 100
    )
    return fit_nlsq(data, ConfigManager(config_override=raw))


@pytest.mark.parametrize(
    ("which", "per_angle_mode"),
    [
        ("offset", "individual"),
        ("contrast", "averaged"),
        ("offset", "averaged"),
        ("contrast", "constant"),
        ("offset", "constant"),
    ],
)
def test_two_component_stratified_ls_holds_the_scaling_value(monkeypatch, which, per_angle_mode):
    from xpcsjax.optimization.nlsq.heterodyne_adapter import NLSQAdapter

    value = _TC_HELD[which]
    widths: list = []
    real_fit = NLSQAdapter.fit

    def spy(self, *args, **kwargs):
        widths.append(np.size(kwargs["initial_params"]))
        return real_fit(self, *args, **kwargs)

    monkeypatch.setattr(NLSQAdapter, "fit", spy)
    ls = _two_component_fit(monkeypatch, which, per_angle_mode)
    # The stratified-LS driver ran, and its solver saw the free vector: the free head slots plus
    # the 14 physical parameters (no head at all in constant mode).
    assert widths == [{"individual": 3 + 14, "averaged": 1 + 14, "constant": 14}[per_angle_mode]]
    monkeypatch.setattr(NLSQAdapter, "fit", real_fit)
    free = _two_component_fit(monkeypatch, which, per_angle_mode, held=False)
    mem = _two_component_fit(monkeypatch, which, per_angle_mode, big=False)

    n_blk = {"individual": 3, "averaged": 1, "constant": 0}[per_angle_mode]
    assert ls.nlsq_diagnostics["per_angle_mode"] == per_angle_mode
    if per_angle_mode == "constant":
        assert np.all(np.asarray(ls.nlsq_diagnostics[f"{which}_per_angle_fixed"]) == value)
    else:
        # head layout [contrast x n | offset x n | physics]
        sl = slice(0, n_blk) if which == "contrast" else slice(n_blk, 2 * n_blk)
        other = slice(n_blk, 2 * n_blk) if which == "contrast" else slice(0, n_blk)
        p, u = np.asarray(ls.parameters), np.asarray(ls.uncertainties)
        assert np.all(p[sl] == value)
        assert np.all(u[sl] == 0.0)
        assert np.all(np.isfinite(u[other])) and np.all(u[other] > 0.0)
        # The same fit on the in-memory route: same held value, same degrees of freedom.
        assert _dof(ls) == pytest.approx(_dof(mem), rel=1e-9)
        assert ls.reduced_chi_squared == pytest.approx(mem.reduced_chi_squared, rel=1e-2)
    # A held value can only constrain the solve.
    assert ls.chi_squared >= free.chi_squared * (1 - 1e-6)


@pytest.mark.parametrize("per_angle_mode", ["averaged", "individual"])
def test_two_component_stratified_ls_holds_a_fixed_parameters_scaling(monkeypatch, per_angle_mode):
    result = _two_component_fit(monkeypatch, "contrast", per_angle_mode, via="fixed_parameters")

    n_scaling = 1 if per_angle_mode == "averaged" else 3
    assert np.all(np.asarray(result.parameters)[:n_scaling] == _TC_HELD["contrast"])
    assert np.all(np.asarray(result.uncertainties)[:n_scaling] == 0.0)


def test_two_component_stratified_ls_skips_the_layers_that_need_every_scaling_slot(monkeypatch):
    extra = {"execute_layers": True, "enable_hierarchical": True}
    result = _two_component_fit(monkeypatch, "offset", "individual", extra=extra)

    assert result.nlsq_diagnostics["execute_layers_status"] == "skipped_held_scaling"
    assert result.nlsq_diagnostics["hierarchical_active"] is False
    assert np.all(np.asarray(result.parameters)[3:6] == _TC_HELD["offset"])


# --- laminar_flow, hybrid streaming route ---------------------------------------------------


def _hybrid_fit(
    monkeypatch,
    which,
    per_angle_mode,
    *,
    held=True,
    n_phi=3,
    spy=None,
    sigma=False,
    extra_nlsq=None,
):
    """One public laminar_flow fit that really reaches the streaming solver (1.2M tiled rows)."""
    import copy

    from nlsq.streaming.adaptive_hybrid import AdaptiveHybridStreamingOptimizer

    from tests.optimization import test_fixed_parameters_integration as laminar

    data, config = laminar._hybrid_streaming_fake_stratify_and_config(
        monkeypatch=monkeypatch,
        per_angle_mode=per_angle_mode,
        n_phi=n_phi,
        fixed_parameters={},
        extra_nlsq=extra_nlsq,
    )
    if held:
        raw = copy.deepcopy(config.config)
        value = _HELD[which]
        space = raw.setdefault("parameter_space", {})
        space["bounds"] = [*space.get("bounds", []), {"name": which, "min": value, "max": value}]
        config = ConfigManager(config_override=raw)
    if sigma:  # real, uneven weights on the (n_phi, 10, 10) grid the tiled rows index
        stratify = wrapper_module.NLSQWrapper._apply_stratification_if_needed
        grid = 1.0 + 0.5 * np.random.default_rng(3).random((n_phi, 10, 10))

        def with_sigma(self, *args, **kwargs):
            strat = stratify(self, *args, **kwargs)
            strat.sigma = grid
            strat.phi_raw = np.array([0.0, 45.0, 90.0, 135.0, 180.0])[:n_phi]
            return strat

        monkeypatch.setattr(
            wrapper_module.NLSQWrapper, "_apply_stratification_if_needed", with_sigma
        )
    if spy is not None:
        original = AdaptiveHybridStreamingOptimizer.fit

        def recording_fit(self, *args, **kwargs):
            spy.append(kwargs)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(AdaptiveHybridStreamingOptimizer, "fit", recording_fit)
    result = fit_nlsq_jax(data, config, use_adapter=False)
    assert result.recovery_actions == ["hybrid_streaming_optimizer_method"]
    return result


@pytest.mark.parametrize("which", ["contrast", "offset"])
@pytest.mark.parametrize("per_angle_mode", ["individual", "averaged", "constant"])
def test_hybrid_streaming_holds_the_scaling_value(monkeypatch, per_angle_mode, which):
    n_phi = 3
    seen: list = []
    held = _hybrid_fit(monkeypatch, which, per_angle_mode, spy=seen)
    free = _hybrid_fit(monkeypatch, which, per_angle_mode, held=False)

    contrast, offset, contrast_unc, offset_unc = _head(held, "laminar_flow")
    value, unc = (contrast, contrast_unc) if which == "contrast" else (offset, offset_unc)
    assert np.all(value == _HELD[which])
    assert np.all(unc == 0.0)
    other = offset if which == "contrast" else contrast
    assert np.all(np.isfinite(other))

    # The solver never saw the held slots: a held slot is not a parameter.
    n_solver = {"individual": 2 * n_phi - n_phi + 7, "averaged": 2 - 1 + 7, "constant": 7}
    assert len(seen[0]["p0"]) == n_solver[per_angle_mode]
    assert held.chi_squared > 0.0  # unit weights reach the result evaluation
    # The expanded constrained model of averaged counts n_phi parameters for its shared slot.
    if per_angle_mode == "individual":
        # The free individual fit reports chi^2 = 0 (its unit-sigma per-point residual is masked,
        # as on main), so there is no free DOF to compare with; the held one must be real.
        assert np.isfinite(_dof(held)) and _dof(held) > 0.0
        return
    expected = {"averaged": n_phi, "constant": 0}[per_angle_mode]
    assert round(_dof(held) - _dof(free)) == expected


# --- two_component, hybrid streaming route ----------------------------------------------------


def _tc_hybrid_fit(
    which,
    per_angle_mode,
    *,
    held=True,
    spy=None,
    weights=None,
    head_start=None,
    zero_pcov=False,
    readonly=False,
    start_out=None,
    rows=None,
):
    """Drive the real heterodyne hybrid-streaming strategy on a tiny synthetic dataset."""
    import copy

    from tests.optimization._heterodyne_fixtures import _build_cfgmgr, make_synthetic_two_component
    from xpcsjax.core.heterodyne_model_stateful import HeterodyneModel
    from xpcsjax.optimization.nlsq.heterodyne_result_builder import build_hybrid_streaming_result
    from xpcsjax.optimization.nlsq.heterodyne_stratified_data import (
        build_heterodyne_stratified_data,
    )
    from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as hs

    _, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    raw = copy.deepcopy(_build_cfgmgr(3, 12).config)
    if held:
        space = raw.setdefault("parameter_space", {})
        space["bounds"] = [
            *space.get("bounds", []),
            {"name": which, "min": _TC_HELD[which], "max": _TC_HELD[which]},
        ]
    model = HeterodyneModel.from_config(raw)
    grid = 1.0 + np.random.default_rng(5).random(c2.shape) if weights else None
    if weights == "tiny":  # a finite positive sigma of 1e-11, below the homodyne floor
        grid[0, 3, 5] = grid[0, 5, 3] = grid[1, 2, 7] = 1e22
    strat = build_heterodyne_stratified_data(model, c2, phi, weights=grid)
    lo, hi = model.param_manager.get_bounds()
    initial = np.asarray(model.param_manager.get_initial_values(), dtype=np.float64)
    if head_start is not None:  # a full-vector start: [head | physics]
        initial = np.concatenate(
            [np.full(2 if per_angle_mode == "averaged" else 6, head_start), initial]
        )

    if readonly:
        initial.setflags(write=False)
    if start_out is not None:
        start_out.append(initial.copy())

    real = hs.AdaptiveHybridStreamingOptimizer.fit
    if spy is not None or zero_pcov or rows is not None:

        def recording_fit(self, *args, **kwargs):
            if spy is not None:
                spy.append(np.asarray(kwargs["p0"]))
            if rows is not None:
                rows.append(len(kwargs["data_source"][1]))
            out = real(self, *args, **kwargs)
            if zero_pcov:  # a rank-deficient covariance
                out["pcov"] = np.zeros_like(np.asarray(out["pcov"]))
            return out

        hs.AdaptiveHybridStreamingOptimizer.fit = recording_fit
    try:
        popt, pcov, info = hs.fit_with_stratified_hybrid_streaming_heterodyne(
            stratified_data=strat,
            model=model,
            physical_param_names=list(model.param_manager.varying_names),
            initial_params=initial,
            bounds=(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)),
            hybrid_config={
                "warmup_iterations": 10,
                "max_warmup_iterations": 20,
                "gauss_newton_max_iterations": 10,
                "verbose": 0,
            },
            anti_degeneracy_config={"per_angle_mode": per_angle_mode},
        )
    finally:
        hs.AdaptiveHybridStreamingOptimizer.fit = real
    result = build_hybrid_streaming_result(
        model=model, popt=popt, pcov=pcov, info=info, phi_angles=phi
    )
    return result, info


@pytest.mark.parametrize("which", ["contrast", "offset"])
@pytest.mark.parametrize("per_angle_mode", ["individual", "averaged", "constant"])
def test_two_component_hybrid_streaming_holds_the_scaling_value(per_angle_mode, which):
    n_phi = 3
    seen: list = []
    held, info = _tc_hybrid_fit(which, per_angle_mode, spy=seen)
    free, _ = _tc_hybrid_fit(which, per_angle_mode, held=False)

    value = _TC_HELD[which]
    if per_angle_mode == "constant":
        # No head in the vector: the frozen per-angle value is the held one.
        frozen = held.nlsq_diagnostics[f"{which}_per_angle_fixed"]
        assert np.all(np.asarray(frozen) == value)
        assert len(seen[0]) == len(held.parameters)
    else:
        n_blk = n_phi if per_angle_mode == "individual" else 1
        sl = slice(0, n_blk) if which == "contrast" else slice(n_blk, 2 * n_blk)
        other = slice(n_blk, 2 * n_blk) if which == "contrast" else slice(0, n_blk)
        p, u = np.asarray(held.parameters), np.asarray(held.uncertainties)
        assert np.all(p[sl] == value)
        assert np.all(u[sl] == 0.0)
        assert np.all(np.isfinite(p[other]))
        # The solver vector lost exactly the held slots.
        assert len(seen[0]) == len(held.parameters) - n_blk
        # Held slots are not parameters: the degrees of freedom grow by n_phi (the shared
        # averaged slot counts n_phi in the expanded constrained model).
        assert _dof(held) - _dof(free) == pytest.approx(n_phi, abs=1e-6)
    assert info["n_held_scaling"] == (0 if per_angle_mode == "constant" else n_phi)
