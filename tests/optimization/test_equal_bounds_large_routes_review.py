"""Review of #131: wrong results, crashes and dishonest diagnostics on the held-scaling routes."""

import logging

import numpy as np
import pytest

from tests.optimization.test_equal_bounds_large_routes import (
    _HELD,
    _TC_HELD,
    _dof,
    _head,
    _hybrid_fit,
    _tc_hybrid_fit,
    _two_component_fit,
)

# --- 1. a start vector never moves a held value ---------------------------------------------


@pytest.mark.parametrize("which", ["contrast", "offset"])
@pytest.mark.parametrize("per_angle_mode", ["individual", "averaged"])
def test_two_component_hybrid_pins_the_held_value_over_a_start_vector(per_angle_mode, which):
    result, _ = _tc_hybrid_fit(which, per_angle_mode, head_start=0.9)

    n_blk = 3 if per_angle_mode == "individual" else 1
    sl = slice(0, n_blk) if which == "contrast" else slice(n_blk, 2 * n_blk)
    assert np.all(np.asarray(result.parameters)[sl] == _TC_HELD[which])  # the bound, exactly
    assert np.all(np.asarray(result.uncertainties)[sl] == 0.0)


# --- 2. uneven weights survive the reduced solve ---------------------------------------------


@pytest.mark.parametrize("which", ["contrast", "offset"])
def test_two_component_hybrid_individual_hold_keeps_uneven_weights(which):
    held, _ = _tc_hybrid_fit(which, "individual", weights=True)
    free, _ = _tc_hybrid_fit(which, "individual", held=False, weights=True)

    sl = slice(0, 3) if which == "contrast" else slice(3, 6)
    assert np.all(np.asarray(held.parameters)[sl] == _TC_HELD[which])
    assert np.all(np.isfinite(np.asarray(held.parameters)))
    assert _dof(held) - _dof(free) == pytest.approx(3, abs=1e-6)


@pytest.mark.parametrize("which", ["contrast", "offset"])
def test_homodyne_hybrid_individual_hold_keeps_uneven_weights(monkeypatch, which):
    held = _hybrid_fit(monkeypatch, which, "individual", sigma=True)

    contrast, offset, contrast_unc, offset_unc = _head(held, "laminar_flow")
    value, unc = (contrast, contrast_unc) if which == "contrast" else (offset, offset_unc)
    assert np.all(value == _HELD[which]) and np.all(unc == 0.0)
    assert np.all(np.isfinite(np.asarray(held.parameters)))
    assert np.isfinite(held.chi_squared) and held.chi_squared > 0.0
    assert np.isfinite(_dof(held)) and _dof(held) > 0.0


# --- review 2: start vector is not written through; unit weights; observation predicate -------


@pytest.mark.parametrize("held", [True, False])
@pytest.mark.parametrize("per_angle_mode", ["individual", "averaged"])
def test_two_component_hybrid_leaves_the_callers_start_vector_alone(per_angle_mode, held):
    start: list = []
    _tc_hybrid_fit(
        "contrast", per_angle_mode, held=held, head_start=0.9, readonly=True, start_out=start
    )
    # (a read-only start would have raised on the old write-through)


@pytest.mark.parametrize("which", ["contrast", "offset"])
def test_two_component_hybrid_whitened_hold_counts_every_observed_row(which):
    rows: list = []
    _result, info = _tc_hybrid_fit(which, "individual", weights="tiny", rows=rows)

    # Every pixel has a finite positive sigma, 1e-11 included: all of them are observations.
    assert rows[0] == info["n_data_points"] == info["n_data_rows"]


def test_homodyne_hybrid_held_averaged_with_custom_groups_uses_the_expanded_dof(monkeypatch):
    from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened

    seen: list = []
    real = whitened.data_covariance

    def spy(*args, **kwargs):
        seen.append(kwargs["n_params_effective"])
        return real(*args, **kwargs)

    monkeypatch.setattr(whitened, "data_covariance", spy)
    hybrid = {
        "enable": True,
        "warmup_iterations": 2,
        "max_warmup_iterations": 2,
        "gauss_newton_max_iterations": 2,
        "chunk_size": 100_000,
        "group_variance_indices": [[0, 2]],
    }
    _hybrid_fit(
        monkeypatch,
        "contrast",
        "averaged",
        extra_nlsq={
            "hybrid_streaming": hybrid,
            "anti_degeneracy": {
                "per_angle_mode": "averaged",
                "regularization": {"enable": True, "mode": "relative", "lambda": 1.0},
            },
        },
    )

    # 3 angles: 2*3 scaling + 7 physics, minus the 3 the held shared slot stands for.
    assert seen == [10]


# --- 3. a hold given only as metadata, no bounds ----------------------------------------------


def _resolved_with_head(names, init, lower_head, upper_head):
    from xpcsjax.optimization.nlsq.parameter_utils import ResolvedPhysicalParameters

    n_p = len(names)
    return ResolvedPhysicalParameters(
        physical_names=list(names),
        values_full=np.asarray(init[-n_p:], dtype=np.float64),
        lower_full=np.full(n_p, -1e6),
        upper_full=np.full(n_p, 1e6),
        free_mask=np.ones(n_p, dtype=bool),
        head_lower=np.asarray(lower_head, dtype=np.float64),
        head_upper=np.asarray(upper_head, dtype=np.float64),
    )


def _laminar_direct_inputs(held_value=0.28):
    from tests.parity.test_laminar_execute_layers import _NAMES, _build_laminar_stratified_data

    strat, init, _, _ = _build_laminar_stratified_data()
    init = np.array(init, dtype=np.float64)
    init[0] = held_value + 0.02  # the seed is not the held value; the metadata is
    resolved = _resolved_with_head(_NAMES, init, [held_value, 0.5], [held_value, 1.5])
    return strat, init, resolved, _NAMES


def test_direct_stratified_ls_honours_a_hold_given_only_as_resolved_metadata():
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
        fit_with_stratified_least_squares,
    )

    strat, init, resolved, names = _laminar_direct_inputs()
    popt, pcov, info = fit_with_stratified_least_squares(
        strat,
        True,
        names,
        init,
        None,
        logging.getLogger("test"),
        target_chunk_size=2000,
        anti_degeneracy_config={"enable": True, "per_angle_mode": "individual"},
        nlsq_config_dict={"max_iterations": 20},
        analysis_mode=AnalysisMode.LAMINAR_FLOW,
        resolved_physical=resolved,
    )

    assert np.all(popt[:5] == 0.28)  # contrast held on every angle
    assert np.all(pcov[:5, :] == 0.0)
    assert info["n_params_effective"] == 2 * 5 + 7 - 5


def test_direct_hybrid_streaming_honours_a_hold_given_only_as_resolved_metadata():
    from xpcsjax.config.parameter_registry import AnalysisMode  # noqa: F401
    from xpcsjax.optimization.nlsq.strategies.hybrid_streaming import (
        fit_with_stratified_hybrid_streaming,
    )

    strat, init, resolved, names = _laminar_direct_inputs()
    popt, pcov, info = fit_with_stratified_hybrid_streaming(
        strat,
        True,
        names,
        init,
        None,
        logging.getLogger("test"),
        hybrid_config={
            "warmup_iterations": 2,
            "max_warmup_iterations": 2,
            "gauss_newton_max_iterations": 2,
            "chunk_size": 2000,
        },
        anti_degeneracy_config={"enable": True, "per_angle_mode": "individual"},
        resolved_physical=resolved,
    )

    assert np.all(popt[:5] == 0.28)
    assert np.all(pcov[:5, :] == 0.0)


# --- 5. a numeric x_scale is cut like the seed and the bounds --------------------------------


def test_two_component_stratified_ls_cuts_a_numeric_x_scale_to_the_free_slots(monkeypatch):
    from xpcsjax.optimization.nlsq.heterodyne_adapter import NLSQAdapter

    seen = []
    real = NLSQAdapter.fit

    def spy(self, *args, **kwargs):
        seen.append((np.size(kwargs["initial_params"]), kwargs["config"].x_scale))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(NLSQAdapter, "fit", spy)
    result = _two_component_fit(monkeypatch, "contrast", "averaged", extra={"x_scale": [1.0] * 16})

    assert result.parameters[0] == _TC_HELD["contrast"]
    width, scale = seen[0]
    assert width == 15  # [offset | 14 physical]; the held contrast is not a solver slot
    assert np.size(scale) == width


# --- 6. a placeholder covariance keeps the structural zeros of a held slot --------------------


@pytest.mark.parametrize("cause", ["withheld", "rank_deficient"])
def test_two_component_hybrid_placeholder_covariance_keeps_the_held_zeros(cause):
    result, _ = _tc_hybrid_fit(
        "contrast",
        "averaged",
        weights=cause == "withheld",
        zero_pcov=cause == "rank_deficient",
    )

    cov = np.asarray(result.covariance)
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    assert np.all(cov[0, :] == 0.0) and np.all(cov[:, 0] == 0.0)  # held contrast
    assert np.all(np.isnan(cov[1:, 1:]))  # the free block is unknown
    assert result.uncertainties[0] == 0.0 and np.all(np.isnan(result.uncertainties[1:]))


def test_homodyne_hybrid_placeholder_covariance_keeps_the_held_zeros(monkeypatch):
    from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened

    def rank_deficient(model_fn, x, y, params, *, n_params_effective, chunk_size, loss="linear"):
        return np.zeros((len(params), len(params))), None  # the solver's covariance is singular

    monkeypatch.setattr(whitened, "data_covariance", rank_deficient)
    result = _hybrid_fit(monkeypatch, "contrast", "individual")

    cov = np.asarray(result.covariance)
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    assert np.all(cov[:3, :] == 0.0) and np.all(cov[:, :3] == 0.0)
    assert np.all(np.isnan(cov[3:, 3:]))
    assert np.all(np.asarray(result.uncertainties)[:3] == 0.0)


def test_homodyne_stratified_ls_placeholder_covariance_keeps_the_held_zeros(monkeypatch):
    from xpcsjax.optimization.nlsq import wrapper as wrapper_module
    from xpcsjax.optimization.nlsq.strategies import stratified_ls

    monkeypatch.setattr(stratified_ls, "_n_contributing_rows", lambda *a, **k: 1)  # no DOF left
    monkeypatch.setattr(wrapper_module, "STRATIFIED_LS_MIN_POINTS", 1)
    from tests.optimization.test_equal_bounds_large_routes import _config, base, fit_nlsq_jax

    config = _config("laminar_flow", "contrast", "individual")
    data = base._synthetic_data("laminar_flow", n_t=10, n_phi=3)
    result = fit_nlsq_jax(data, config, use_adapter=False)

    cov = np.asarray(result.covariance)
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    assert np.all(cov[:3, :] == 0.0) and np.all(cov[:, :3] == 0.0)
    assert np.all(np.isnan(cov[3:, 3:]))


# --- 7. a held head reports no L3 that did not run -------------------------------------------


@pytest.mark.parametrize("per_angle_mode", ["averaged", "individual"])
def test_stratified_ls_held_head_does_not_report_l3_as_executed(per_angle_mode):
    from tests.parity.test_laminar_execute_layers import _NAMES, _build_laminar_stratified_data
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
        fit_with_stratified_least_squares,
    )

    strat, init, (lower, upper), n_phi = _build_laminar_stratified_data()
    lower, upper = lower.copy(), upper.copy()
    lower[:n_phi] = upper[:n_phi] = 0.3  # contrast held on every angle
    _popt, _pcov, info = fit_with_stratified_least_squares(
        strat,
        True,
        _NAMES,
        init,
        (lower, upper),
        logging.getLogger("test"),
        target_chunk_size=2000,
        anti_degeneracy_config={
            "enable": True,
            "per_angle_mode": per_angle_mode,
            "execute_layers": True,
            "hierarchical": {"enable": False},
            "regularization": {"enable": True, "mode": "relative", "lambda": 1.0},
        },
        nlsq_config_dict={"max_iterations": 20},
        analysis_mode=AnalysisMode.LAMINAR_FLOW,
    )

    ad = info["anti_degeneracy"]
    assert ad["execute_layers_status"] == "skipped_held_scaling"
    assert "regularization" not in ad  # L3 did not run on a held head


# --- a placeholder covariance on the direct strategies keeps the held zeros (CI, ea0774a) ------


def _hold_contrast_everywhere(per_angle_mode):
    from tests.parity.test_laminar_execute_layers import _build_laminar_stratified_data

    strat, init, (lower, upper), n_phi = _build_laminar_stratified_data()
    lower, upper, init = lower.copy(), upper.copy(), init.copy()
    lower[:n_phi] = upper[:n_phi] = init[:n_phi] = 0.28
    return strat, init, (lower, upper), n_phi, {"enable": True, "per_angle_mode": per_angle_mode}


@pytest.mark.parametrize("per_angle_mode", ["individual", "averaged"])
def test_direct_stratified_ls_placeholder_covariance_keeps_the_held_zeros(
    monkeypatch, per_angle_mode
):
    from tests.parity.test_laminar_execute_layers import _NAMES
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.strategies import stratified_ls
    from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
        fit_with_stratified_least_squares,
    )

    monkeypatch.setattr(stratified_ls, "_n_contributing_rows", lambda *a, **k: 1)  # no DOF left
    strat, init, bounds, n_phi, ad = _hold_contrast_everywhere(per_angle_mode)
    _popt, pcov, info = fit_with_stratified_least_squares(
        strat,
        True,
        _NAMES,
        init,
        bounds,
        logging.getLogger("test"),
        target_chunk_size=2000,
        anti_degeneracy_config=ad,
        nlsq_config_dict={"max_iterations": 20},
        analysis_mode=AnalysisMode.LAMINAR_FLOW,
    )

    assert info["covariance_is_placeholder"] is True
    assert np.all(pcov[:n_phi, :] == 0.0) and np.all(pcov[:, :n_phi] == 0.0)
    assert np.all(np.isnan(pcov[n_phi:, n_phi:]))


@pytest.mark.parametrize("per_angle_mode", ["individual", "averaged"])
def test_direct_hybrid_placeholder_covariance_keeps_the_held_zeros(monkeypatch, per_angle_mode):
    from tests.parity.test_laminar_execute_layers import _NAMES
    from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened
    from xpcsjax.optimization.nlsq.strategies.hybrid_streaming import (
        fit_with_stratified_hybrid_streaming,
    )

    def nan_cov(model_fn, x, y, params, *, n_params_effective, chunk_size, loss="linear"):
        return np.full((len(params), len(params)), np.nan), "forced"

    monkeypatch.setattr(whitened, "data_covariance", nan_cov)
    strat, init, bounds, n_phi, ad = _hold_contrast_everywhere(per_angle_mode)
    _popt, pcov, info = fit_with_stratified_hybrid_streaming(
        strat,
        True,
        _NAMES,
        init,
        bounds,
        logging.getLogger("test"),
        hybrid_config={
            "warmup_iterations": 2,
            "max_warmup_iterations": 2,
            "gauss_newton_max_iterations": 2,
            "chunk_size": 2000,
        },
        anti_degeneracy_config=ad,
    )

    assert info["covariance_is_placeholder"] is True
    assert np.all(pcov[:n_phi, :] == 0.0) and np.all(pcov[:, :n_phi] == 0.0)
    assert np.all(np.isnan(pcov[n_phi:, n_phi:]))


@pytest.mark.parametrize(
    ("which", "per_angle_mode"), [("contrast", "averaged"), ("offset", "individual")]
)
def test_two_component_stratified_ls_placeholder_covariance_keeps_the_held_zeros(
    monkeypatch, which, per_angle_mode
):
    from tests.optimization.test_equal_bounds_large_routes import _two_component_fit
    from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as hsl
    from xpcsjax.optimization.nlsq.heterodyne_adapter import NLSQAdapter

    real = NLSQAdapter.fit

    def no_adapter_covariance(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        out.covariance = None
        return out

    def singular(*_a, **_k):
        raise ValueError("forced singular")

    monkeypatch.setattr(NLSQAdapter, "fit", no_adapter_covariance)
    monkeypatch.setattr(hsl, "gauss_newton_covariance", singular)
    result = _two_component_fit(monkeypatch, which, per_angle_mode)

    cov = np.asarray(result.covariance)
    n_blk = 1 if per_angle_mode == "averaged" else 3
    held = slice(0, n_blk) if which == "contrast" else slice(n_blk, 2 * n_blk)
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    assert np.all(cov[held, :] == 0.0) and np.all(cov[:, held] == 0.0)
    free = np.ones(cov.shape[0], dtype=bool)
    free[held] = False
    assert np.all(np.isnan(cov[np.ix_(free, free)]))
    assert np.all(np.asarray(result.uncertainties)[held] == 0.0)
