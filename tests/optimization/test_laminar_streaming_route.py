"""laminar_flow streaming against stratified least squares, and its guards."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import yaml
from nlsq import HybridStreamingConfig
from nlsq.streaming.adaptive_hybrid import AdaptiveHybridStreamingOptimizer

import xpcsjax
from tests.optimization import _hybrid_streaming_fixtures as small
from tests.optimization import test_fixed_parameters_integration as laminar
from xpcsjax.optimization.exceptions import NLSQNoObservationsError, NLSQTimeAxisError
from xpcsjax.optimization.nlsq import data_prep, parameter_utils
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened

_BLOCK = yaml.safe_load(
    (Path(xpcsjax.__file__).parent / "config/templates/xpcsjax_laminar_flow.yaml").read_text(
        encoding="utf-8"
    )
)["optimization"]["nlsq"]["hybrid_streaming"]
_STREAMED = ["hybrid_streaming_optimizer_method"]
_STRATIFIED = ["stratified_least_squares_method"]
_POOR = {"D0": 9600.0, "alpha": -1.08, "gamma_dot_t0": 0.013, "beta": 0.15}
_SHEAR_OFFSET = {"gamma_dot_t_offset": 0.002, "phi0": 5.0}
# At gamma_dot_t0 = 0.01 the shear phase is about 5 rad per frame, and stratified
# least squares ended at a far higher chi-squared than streaming.
_RESOLVED_SHEAR = {"gamma_dot_t0": 0.01 / np.pi}


def _uniform(n_phi):
    return np.full((n_phi, 10, 10), 0.01)


def _uneven(n_phi):
    return np.random.default_rng(7).uniform(0.005, 0.02, size=(n_phi, 10, 10))


def _fit(
    monkeypatch,
    sigma,
    *,
    route="streaming",
    start=None,
    truth=None,
    d_offset=37.5,
    anti_degeneracy=None,
    phi_order=None,
    n_phi=None,
    seen=None,
    loss="linear",
    mutate=None,
):
    """One public fit of the tiled 1.2M-point dataset on the chosen route."""
    n_phi = n_phi or sigma.shape[0]
    with monkeypatch.context() as mp:
        mp.setattr(laminar, "DT", 0.1)
        true_values = {**laminar.TRUE_PHYSICAL_LAMINAR, **(truth or {})}
        mp.setattr(laminar, "TRUE_PHYSICAL_LAMINAR", true_values)
        mp.setitem(laminar._PHYSICAL_BY_MODE, "laminar_flow", true_values)
        extra = {"hybrid_streaming": {**_BLOCK, "enable": True, "enable_checkpoints": False}}
        if route == "stratified":
            extra = {"use_streaming": False, "hybrid_streaming": {"enable": False}}
        # The routes are compared at one objective. The default is soft_l1, which the
        # stratified route minimizes but the streaming route does not yet, so pin the
        # objective both routes share.
        extra["loss"] = loss
        if anti_degeneracy is not None:
            extra["anti_degeneracy"] = anti_degeneracy
        data, config = laminar._hybrid_streaming_fake_stratify_and_config(
            monkeypatch=mp,
            n_phi=n_phi,
            extra_nlsq=extra,
            fixed_parameters={"D_offset": d_offset},
        )
        if route == "stratified":
            standard = StrategyDecision(
                strategy=NLSQStrategy.STANDARD,
                threshold_gb=1000.0,
                index_memory_gb=0.001,
                peak_memory_gb=0.001,
                reason="forced",
            )
            mp.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: standard)
        stratify = wrapper_module.NLSQWrapper._apply_stratification_if_needed

        def with_sigma(self, *args, **kwargs):
            out = stratify(self, *args, **kwargs)
            out.sigma = sigma
            if phi_order is not None:  # loader order differs from ascending phi
                out.phi_raw = np.asarray(data["phi"])[phi_order]
                out.sigma = sigma[phi_order]
            if mutate is not None:
                mutate(out)
            return out

        mp.setattr(wrapper_module.NLSQWrapper, "_apply_stratification_if_needed", with_sigma)
        values = config.config["initial_parameters"]["values"]
        names = config.config["initial_parameters"]["parameter_names"]
        for name, value in (start or {}).items():
            values[names.index(name)] = value
        if seen is not None:
            seen["g2"] = np.asarray(data["g2"])
        return fit_nlsq_jax(data, config, use_adapter=False)


def _spy_on_solver(monkeypatch):
    """Record what each real streaming solve receives."""
    calls = []
    original = AdaptiveHybridStreamingOptimizer.fit

    def spy(self, *args, **kwargs):
        calls.append({**kwargs, "config": self.config})
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AdaptiveHybridStreamingOptimizer, "fit", spy)
    return calls


def _spy_on_result(monkeypatch):
    """Record what the wrapper hands its result builder."""
    seen = {}
    original = wrapper_module.NLSQWrapper._create_fit_result

    def spy(self, *args, **kwargs):
        seen.update(kwargs)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "_create_fit_result", spy)
    return seen


def _assert_fitted_rows(call, sigma):
    """The solver saw every off-diagonal row above the sigma floor, once per tile."""
    x = np.asarray(call["data_source"][0]).astype(int)
    cells, counts = np.unique(x, axis=0, return_counts=True)
    off_diagonal = ~np.eye(10, dtype=bool)
    np.testing.assert_array_equal(cells, np.argwhere((sigma > 1e-10) & off_diagonal[None]))
    assert np.all(counts == 4000)


def _assert_cost_is_reported(result):
    """The solver's weighted cost is the public chi-squared."""
    assert result.streaming_diagnostics["weighted_cost"] == pytest.approx(
        result.chi_squared, rel=1e-8
    )


def _assert_matches(stream, strat, *, uncertainties=True):
    assert stream.recovery_actions == _STREAMED
    assert not stream.device_info.get("fallback_occurred")
    assert stream.convergence_status == strat.convergence_status == "converged"
    _assert_cost_is_reported(stream)
    assert stream.chi_squared == pytest.approx(strat.chi_squared, rel=1e-8)
    unc = np.asarray(strat.uncertainties)
    free = np.ones(unc.size, dtype=bool)
    free[unc.size - 5] = False  # D_offset: fixed, third of the seven physical slots
    assert np.all(np.isfinite(unc[free]) & (unc[free] > 0))
    diff = np.abs(np.asarray(stream.parameters) - np.asarray(strat.parameters))
    assert np.all(diff[free] <= 0.01 * unc[free])
    assert np.all(diff[~free] == 0)
    assert np.all(np.asarray(stream.uncertainties)[~free] == 0)
    if uncertainties:
        np.testing.assert_allclose(np.asarray(stream.uncertainties)[free], unc[free], rtol=0.01)


def test_poor_start_matches_stratified(monkeypatch):
    kwargs = {"start": _POOR}
    stream = _fit(monkeypatch, _uniform(3), **kwargs)
    _assert_matches(stream, _fit(monkeypatch, _uniform(3), route="stratified", **kwargs))


def test_uneven_sigma_with_unsorted_angles_matches_stratified(monkeypatch):
    calls = _spy_on_solver(monkeypatch)
    data = {}
    kwargs = {"truth": _SHEAR_OFFSET, "d_offset": 50.0, "phi_order": [4, 1, 0, 3, 2]}
    stream = _fit(monkeypatch, _uneven(5), seen=data, **kwargs)
    _assert_matches(stream, _fit(monkeypatch, _uneven(5), route="stratified", **kwargs))
    (call,) = calls
    x = np.asarray(call["data_source"][0]).astype(int)
    cells, first = np.unique(x, axis=0, return_index=True)  # one row per angle and time
    assert len(cells) == 5 * 90
    at = tuple(cells.T)
    # ``_uneven(5)`` is the ascending-phi grid, whatever order the loader used.
    np.testing.assert_allclose(
        np.asarray(call["data_source"][1])[first], data["g2"][at] / _uneven(5)[at], rtol=1e-12
    )
    # At contrast 0 and offset 1 the model is 1, so the whitened model is 1/sigma.
    weight = call["func"](cells, 0.0, 1.0, *call["p0"][2:])
    np.testing.assert_allclose(weight, 1.0 / _uneven(5)[at], rtol=1e-12)
    assert call["config"].enable_residual_weighting is False
    assert stream.nlsq_diagnostics["shear_weighting"] == "laminar_flow_inactive"


def test_rows_below_the_sigma_floor_stay_out_of_fit_and_covariance(monkeypatch):
    sigma = _uniform(3)
    rng = np.random.default_rng(7)
    sigma[rng.random(sigma.shape) < 0.05] = 0.0
    sigma[0, 0, 1] = 1e-12
    calls = _spy_on_solver(monkeypatch)
    covariance_rows = []
    original_covariance = whitened.data_covariance

    def covariance_spy(model_fn, x, y, params, **kwargs):
        covariance_rows.append(len(y))
        return original_covariance(model_fn, x, y, params, **kwargs)

    monkeypatch.setattr(whitened, "data_covariance", covariance_spy)
    stream = _fit(monkeypatch, sigma, truth=_RESOLVED_SHEAR)
    strat = _fit(monkeypatch, sigma, route="stratified", truth=_RESOLVED_SHEAR)
    (call,) = calls
    _assert_fitted_rows(call, sigma)
    assert covariance_rows == [len(call["data_source"][1])]
    dropped = np.count_nonzero((sigma <= 1e-10) & ~np.eye(10, dtype=bool)[None]) * 4000
    assert stream.streaming_diagnostics["n_rows_dropped_sigma"] == dropped > 0
    _assert_matches(stream, strat)


def test_shared_sigma_slab_weights_the_reported_chi_squared(monkeypatch):
    # No stratified reference: it mis-gathers a shared grid (see the spec's Limits).
    stream = _fit(monkeypatch, _uneven(1), n_phi=3)
    assert stream.recovery_actions == _STREAMED
    # layer 3 is configured on, but adds no penalty on this route
    assert stream.nlsq_diagnostics["regularization_active"] is False
    _assert_cost_is_reported(stream)


def test_absent_sigma_reports_the_unit_weight_chi_squared(monkeypatch):
    # Only a direct caller reaches this: the public entry point fills sigma.
    stream = _fit(monkeypatch, None, n_phi=3)
    assert stream.recovery_actions == _STREAMED
    assert stream.chi_squared > 0
    _assert_cost_is_reported(stream)


def test_no_observed_row_raises_without_fallback(monkeypatch):
    calls = _spy_on_solver(monkeypatch)
    fallbacks = []
    monkeypatch.setattr(
        wrapper_module.NLSQWrapper,
        "_fit_with_stratified_least_squares",
        lambda self, *a, **k: fallbacks.append(1),
    )
    with pytest.raises(NLSQNoObservationsError):
        _fit(monkeypatch, np.full((3, 10, 10), 1e-12))
    assert calls == fallbacks == []


def _fake_optimizer(monkeypatch, reply):
    """Replace NLSQ with a solver that answers ``reply(p0)``; return what it was given."""
    seen = {}

    class Fake:
        def __init__(self, config):
            seen["config"] = config

        def fit(self, **kwargs):
            seen.update(kwargs)
            return reply(np.asarray(kwargs["p0"], dtype=float))

    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", Fake)
    return seen


def _echo(**extra):
    return lambda p0: {"x": p0, "success": True, "streaming_diagnostics": {}, **extra}


@pytest.mark.parametrize(
    "scale, cause",
    [(np.nan, "non-finite"), (np.inf, "non-finite"), (2.0, "exceeds")],
)
def test_unusable_result_falls_back_with_the_reason(monkeypatch, scale, cause):
    def reply(p0):
        x = p0.copy()
        x[2] *= scale  # D0 in the [contrast, offset, D0, ...] solver layout
        return {"x": x, "success": True, "streaming_diagnostics": {}}

    _fake_optimizer(monkeypatch, reply)
    result = _fit(monkeypatch, _uniform(3))
    assert result.recovery_actions == _STRATIFIED
    reason = result.device_info["fallback_reason"]
    assert "streaming result rejected" in reason and cause in reason


@pytest.mark.parametrize(
    "success, reason, status",
    [
        (True, "Cost change below tolerance", "converged"),
        (False, "Maximum iterations reached", "max_iter"),
        (False, "Gauss-Newton stalled", "failed"),
    ],
)
def test_status_reaches_the_result(monkeypatch, success, reason, status):
    built = _spy_on_result(monkeypatch)
    _fake_optimizer(monkeypatch, _echo(success=success, convergence_reason=reason, status=0))
    result = _fit(monkeypatch, _uniform(3))
    assert result.recovery_actions == _STREAMED
    assert built["n_params_effective"] == 2 * 3 + 6  # averaged; D_offset is fixed
    assert result.convergence_status == status
    assert result.streaming_diagnostics["convergence_reason"] == reason
    assert result.streaming_diagnostics["solver_status"] == 0


def test_failed_phase_falls_back_with_the_solver_message(monkeypatch, caplog):
    message = "Fell back to best known parameters (MemoryError: out of memory)"
    _fake_optimizer(
        monkeypatch,
        _echo(success=False, convergence_reason="Phase failed", status=0, message=message),
    )
    result = _fit(monkeypatch, _uniform(3))
    assert result.recovery_actions == _STRATIFIED
    reason = result.device_info["fallback_reason"]
    assert "RuntimeError" in reason and message in reason
    (warning,) = [
        r for r in caplog.records if "Hybrid streaming optimization failed" in r.getMessage()
    ]
    assert warning.exc_info is not None  # the traceback is logged


def test_reduced_chi_squared_uses_the_covariance_parameter_count(monkeypatch):
    def fail(**kwargs):
        raise ValueError("no quantiles")

    monkeypatch.setattr(hs, "_compute_quantile_per_angle_scaling", fail)
    built = _spy_on_result(monkeypatch)
    _fake_optimizer(monkeypatch, _echo(success=True))
    result = _fit(monkeypatch, _uniform(3), anti_degeneracy={"per_angle_mode": "constant"})
    assert result.recovery_actions == _STREAMED
    # the pair is optimized after all, next to the six free physical parameters
    assert built["n_params_effective"] == 2 + 6


def test_dependent_parameters_report_unknown_uncertainties(monkeypatch):
    stratify_config = laminar._config

    def with_fixed_beta(mode, fixed_parameters=None, **kwargs):
        return stratify_config(mode, {**(fixed_parameters or {}), "beta": 0.0}, **kwargs)

    monkeypatch.setattr(laminar, "_config", with_fixed_beta)
    _fake_optimizer(monkeypatch, _echo())
    result = _fit(monkeypatch, _uniform(3), start={"beta": 0.0})
    assert result.recovery_actions == _STREAMED
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    uncertainties = np.asarray(result.uncertainties)
    assert np.isnan(np.delete(uncertainties, [8, 10])).all()
    np.testing.assert_array_equal(uncertainties[[8, 10]], 0.0)  # D_offset, beta: fixed


def _patch_expanded_bounds(monkeypatch, edit):
    """Let ``edit(lower, upper, n_angles)`` change the expanded per-angle bounds."""
    original = data_prep.expand_per_angle_parameters

    def expand(params, bounds, n_angles, n_physical, **kwargs):
        out = original(params, bounds, n_angles, n_physical, **kwargs)
        if bounds is None:
            return out
        lower, upper = (b.copy() for b in out.bounds)
        edit(lower, upper, n_angles)
        return dataclasses.replace(out, bounds=(lower, upper))

    monkeypatch.setattr(data_prep, "expand_per_angle_parameters", expand)


def _uneven_scaling_bounds(monkeypatch):
    """Give angle 0 a contrast cap and an offset floor the other angles do not share."""

    def edit(lower, upper, n_angles):
        upper[0] = 0.05
        lower[n_angles] = 1.4

    _patch_expanded_bounds(monkeypatch, edit)


def test_fixed_value_outside_its_free_bound_is_returned_unchanged(monkeypatch):
    def edit(lower, upper, n_angles):
        upper[2 * n_angles + 2] = 10.0  # D_offset is fixed at 37.5

    _patch_expanded_bounds(monkeypatch, edit)
    stream = _fit(monkeypatch, _uniform(3))
    assert stream.recovery_actions == _STREAMED
    assert stream.parameters[8] == 37.5
    _assert_cost_is_reported(stream)


def test_averaged_mode_uses_the_widest_bounds(monkeypatch):
    _uneven_scaling_bounds(monkeypatch)
    kwargs = {"truth": _RESOLVED_SHEAR}
    stream = _fit(monkeypatch, _uniform(3), **kwargs)
    _assert_matches(stream, _fit(monkeypatch, _uniform(3), route="stratified", **kwargs))
    assert stream.parameters[0] > 0.05 and stream.parameters[3] < 1.4  # angle 0


@pytest.mark.parametrize("uneven_bounds", [False, True], ids=["equal", "uneven"])
def test_constant_mode_streams_the_stratified_frozen_scaling(monkeypatch, uneven_bounds):
    if uneven_bounds:
        _uneven_scaling_bounds(monkeypatch)
    calls = _spy_on_solver(monkeypatch)
    frozen = {}

    def record(key, target, name):
        original = getattr(target, name)

        def spy(*args, **kwargs):
            frozen[key] = original(*args, **kwargs)
            return frozen[key]

        monkeypatch.setattr(target, name, spy)

    built = _spy_on_result(monkeypatch)
    record("streaming", hs, "_compute_quantile_per_angle_scaling")
    record("stratified", parameter_utils, "compute_quantile_per_angle_scaling")
    kwargs = {"anti_degeneracy": {"per_angle_mode": "constant"}}
    stream = _fit(monkeypatch, _uniform(3), **kwargs)
    assert built["n_params_effective"] == 6  # frozen scaling; D_offset is fixed
    strat = _fit(monkeypatch, _uniform(3), route="stratified", **kwargs)
    assert stream.recovery_actions == _STREAMED
    assert stream.convergence_status == "converged"
    physical = np.asarray(stream.uncertainties)[6:]  # D_offset is its third slot
    free = np.delete(physical, 2)
    assert np.all(np.isfinite(free) & (free > 0))
    assert physical[2] == 0
    (call,) = calls
    _assert_fitted_rows(call, _uniform(3))
    for ours, theirs in zip(frozen["streaming"], frozen["stratified"], strict=True):
        np.testing.assert_array_equal(ours, theirs)
    # frozen values outside angle 0's own bounds survive the final clip
    assert stream.parameters[0] > 0.05 and stream.parameters[3] < 1.4
    # stratified's evaluator and the streaming one, at the same final vector
    _assert_cost_is_reported(stream)
    assert stream.chi_squared <= strat.chi_squared * (1 + 1e-8)


class _RecordingLogger(small._NullLogger):
    def __init__(self):
        self.warnings = []

    def warning(self, msg, *args, **kwargs):
        self.warnings.append(msg % args if args else msg)


def _direct(
    monkeypatch,
    *,
    mode="auto",
    bounds=None,
    names=None,
    extra_ad=None,
    hybrid=None,
    reply=None,
    logger=None,
    sigma_edits=None,
):
    """Call the strategy on a small dataset with a fake solver."""
    data, n_phi = small._laminar_dataset(n_phi=3, n_t=5)
    data.sigma = np.random.default_rng(7).uniform(0.01, 0.03, (n_phi, 5, 5))
    for cell, value in (sigma_edits or {}).items():
        data.sigma[cell] = value
    names = names or small._PHYSICAL_NAMES
    values = {
        "D0": 1000.0,
        "alpha": 0.5,
        "D_offset": 10.0,
        "gamma_dot_t0": 0.01,
        "beta": 0.1,
        "gamma_dot_t_offset": 0.001,
        "phi0": 0.0,
    }
    p0 = np.concatenate([np.full(n_phi, 0.3), np.full(n_phi, 1.0), [values[n] for n in names]])
    if bounds is None:  # ``names`` is always a prefix of the physical names
        full = small._constant_mode_initial_and_bounds(n_phi)[1]
        bounds = tuple(b[: 2 * n_phi + len(names)] for b in full)
    seen = _fake_optimizer(monkeypatch, reply or _echo())
    monkeypatch.setattr(hs, "HYBRID_STREAMING_AVAILABLE", True)
    monkeypatch.setattr(hs, "HybridStreamingConfig", lambda **kw: kw)
    popt, _, info = hs.fit_with_stratified_hybrid_streaming(
        stratified_data=data,
        per_angle_scaling=True,
        physical_param_names=names,
        initial_params=p0,
        bounds=bounds,
        logger=logger or small._NullLogger(),
        hybrid_config=hybrid or {},
        anti_degeneracy_config={"per_angle_mode": mode, **(extra_ad or {})},
    )
    return seen, popt, info, data


def test_constant_mode_uses_the_widest_bounds_and_keeps_the_frozen_values(monkeypatch):
    lower = np.array([0.0, 0.2, 0.0, 0.6, 0.5, 0.7, 1.0, 0.1, 0.0, 0.0, -1.0, -1.0, -180.0])
    upper = np.array([0.4, 1.0, 0.8, 1.4, 1.5, 1.3, 1e5, 2.0, 100.0, 100.0, 1.0, 1.0, 180.0])
    captured = {}
    original = hs._compute_quantile_per_angle_scaling

    def spy(**kwargs):
        captured.update(kwargs)
        captured["out"] = original(**kwargs)
        return captured["out"]

    monkeypatch.setattr(hs, "_compute_quantile_per_angle_scaling", spy)
    _, popt, _, _ = _direct(monkeypatch, mode="constant", bounds=(lower, upper))
    assert captured["contrast_bounds"] == (0.0, 1.0)
    assert captured["offset_bounds"] == (0.5, 1.5)
    np.testing.assert_array_equal(popt[:3], captured["out"][0])
    np.testing.assert_array_equal(popt[3:6], captured["out"][1])
    assert popt[0] > upper[0]  # a per-angle clip would have moved it


@pytest.mark.parametrize(
    "rejected, method",
    [(False, "weighted_least_squares_start"), (True, "quantile_estimation_averaged")],
    ids=["kept", "rejected"],
)
def test_averaged_start_reaches_the_solver_and_is_labelled(monkeypatch, rejected, method):
    quantiles, starts = [], []
    quantile = hs._compute_quantile_per_angle_scaling
    solve = whitened.averaged_scaling_start

    def quantile_spy(**kwargs):
        quantiles.append(quantile(**kwargs))
        return quantiles[-1]

    def start_spy(model_fn, x, y, params, bounds, **kwargs):
        if rejected:
            out = params.copy(), False
        else:
            out = solve(model_fn, x, y, params, bounds, **kwargs)
        starts.append(out[0])
        return out

    monkeypatch.setattr(hs, "_compute_quantile_per_angle_scaling", quantile_spy)
    monkeypatch.setattr(whitened, "averaged_scaling_start", start_spy)
    seen, _, info, _ = _direct(monkeypatch)
    assert seen["sigma"] is None
    assert info["anti_degeneracy"]["averaged"]["method"] == method
    (scaling,), (start,) = quantiles, starts
    np.testing.assert_array_equal(seen["p0"], start)
    fallback = [np.mean(scaling[0]), np.mean(scaling[1])]
    if rejected:
        np.testing.assert_allclose(seen["p0"][:2], fallback, rtol=1e-12)
    else:
        assert not np.allclose(seen["p0"][:2], fallback)


def _bounds():
    return tuple(b.copy() for b in small._constant_mode_initial_and_bounds(3)[1])


def test_start_and_result_are_projected_onto_the_bounds(monkeypatch):
    lower, upper = _bounds()
    upper[7] = 0.4  # alpha, which starts at 0.5; index 3 in the solver's vector

    def beyond(p0):
        x = p0.copy()
        x[3] = 5.0
        return _echo(success=True)(x)

    seen, popt, _, _ = _direct(monkeypatch, bounds=(lower, upper), reply=beyond)
    assert seen["p0"][3] == 0.4
    assert popt[7] == 0.4


@pytest.mark.parametrize(
    "mode, quantiles_fail, expected",
    [("auto", False, 2 * 3 + 7), ("constant", False, 7), ("constant", True, 2 + 7)],
    ids=["averaged", "constant", "constant_without_quantiles"],
)
def test_covariance_and_info_share_the_parameter_count(monkeypatch, mode, quantiles_fail, expected):
    if quantiles_fail:

        def fail(**kwargs):
            raise ValueError("no quantiles")

        monkeypatch.setattr(hs, "_compute_quantile_per_angle_scaling", fail)
    counts = []
    covariance = whitened.data_covariance

    def spy(*args, **kwargs):
        counts.append(kwargs["n_params_effective"])
        return covariance(*args, **kwargs)

    monkeypatch.setattr(whitened, "data_covariance", spy)
    _, _, info, _ = _direct(monkeypatch, mode=mode)
    assert counts == [expected]
    assert info["n_params_effective"] == expected


def test_custom_groups_with_layer_3_off_are_whitened(monkeypatch):
    seen, _, info, _ = _direct(
        monkeypatch,
        extra_ad={"regularization": {"enable": False}},
        hybrid={"group_variance_indices": [[0, 2]]},
    )
    assert seen["sigma"] is None
    assert info["whitened"] is True


def test_rows_dropped_for_sigma_are_reported(monkeypatch):
    log = _RecordingLogger()
    edits = {(0, 0, 1): 0.0, (1, 2, 3): np.inf}
    _, _, info, _ = _direct(monkeypatch, sigma_edits=edits, logger=log)
    assert info["hybrid_streaming_diagnostics"]["n_rows_dropped_sigma"] == 2
    assert any("Dropped 2 rows (3.33%" in w for w in log.warnings)

    clean = _RecordingLogger()
    _, _, info, _ = _direct(monkeypatch, logger=clean)
    assert info["hybrid_streaming_diagnostics"]["n_rows_dropped_sigma"] == 0
    assert not any("Dropped" in w for w in clean.warnings)


def test_unknown_covariance_log_names_the_reason(monkeypatch):
    lower, upper = _bounds()
    lower[9] = upper[9] = 0.0  # gamma_dot_t0 held at 0, so beta has no effect
    log = _RecordingLogger()
    _, _, info, _ = _direct(monkeypatch, bounds=(lower, upper), logger=log)
    assert info["covariance_is_placeholder"] is True
    (warning,) = [w for w in log.warnings if "covariance" in w]
    assert "unknown (rank-deficient Jacobian)" in warning
    assert "singular or non-positive" not in warning


def test_the_streaming_optimizer_refuses_sigma():
    """The premise of the other routes' fallback: NLSQ raises a ``RuntimeError``."""
    x = np.linspace(0.0, 1.0, 8)
    optimizer = AdaptiveHybridStreamingOptimizer(HybridStreamingConfig(enable_checkpoints=False))
    with pytest.raises(NotImplementedError, match="sigma"):
        optimizer.fit(
            data_source=(x, x),
            func=lambda x, a: a * x,
            p0=np.ones(1),
            sigma=np.ones(8),
            verbose=0,
        )
    assert issubclass(NotImplementedError, RuntimeError)


@pytest.mark.parametrize(
    "case",
    [
        {
            "mode": "individual",
            "extra_ad": {"hierarchical": {"enable": False}},
        },
        {
            "names": ["D0", "alpha", "D_offset"],
            "extra_ad": {"hierarchical": {"enable": False}},
        },
        {
            "hybrid": {
                "enable_group_variance_regularization": True,
                "group_variance_indices": [[0, 1]],
            }
        },
        # layer 3 on only through the anti-degeneracy default
        {"hybrid": {"group_variance_indices": [[0, 2]]}},
    ],
    ids=["individual", "static", "custom_groups", "custom_groups_default_l3"],
)
def test_other_routes_keep_the_flat_sigma(monkeypatch, case):
    seen, _, info, data = _direct(monkeypatch, **case)
    x = np.asarray(seen["data_source"][0]).astype(int)
    np.testing.assert_array_equal(seen["data_source"][1], data.g2_flat)
    np.testing.assert_array_equal(seen["sigma"], data.sigma[x[:, 0], x[:, 1], x[:, 2]])
    assert "whitened" not in info and "convergence_status" not in info


def _t2_on_its_own_axis(data):
    data.t2_flat = data.t2_flat + 0.05


def _two_times_within_the_diagonal_tolerance(data):
    for name in ("t1_flat", "t2_flat"):
        t = getattr(data, name)
        setattr(data, name, np.where(np.isclose(t, 0.2), 0.1 + 1e-16, t))


@pytest.mark.parametrize(
    ("edit", "error"),
    [
        (_t2_on_its_own_axis, NLSQTimeAxisError),
        (_two_times_within_the_diagonal_tolerance, ValueError),
    ],
)
def test_time_axes_the_branch_cannot_index_are_refused(monkeypatch, edit, error):
    original = small._laminar_dataset

    def edited(**kwargs):
        data, n_phi = original(**kwargs)
        edit(data)
        return data, n_phi

    monkeypatch.setattr(small, "_laminar_dataset", edited)
    with pytest.raises(error, match="one time axis"):
        _direct(monkeypatch)


def test_gradient_monitor_observes_without_changing_the_fit(monkeypatch):
    calls = _spy_on_solver(monkeypatch)
    on = _fit(monkeypatch, _uniform(3), start=_POOR)
    off = _fit(
        monkeypatch,
        _uniform(3),
        start=_POOR,
        anti_degeneracy={"gradient_monitoring": {"enable": False}},
    )
    assert on.recovery_actions == off.recovery_actions == _STREAMED
    watched, unwatched = calls
    assert watched["config"].callback_frequency == 1
    assert watched.get("callback") is not None and unwatched.get("callback") is None
    np.testing.assert_array_equal(on.parameters, off.parameters)
    np.testing.assert_array_equal(on.uncertainties, off.uncertainties)
    assert on.chi_squared == off.chi_squared
    assert on.convergence_status == off.convergence_status
    block = on.nlsq_diagnostics["gradient_monitor"]
    assert block["n_observations"] > 0
    assert block["mechanism"] == "per_iteration_gradient_ratio"
    assert "gradient_monitor" not in off.nlsq_diagnostics


def test_frozen_scaling_has_no_monitor(monkeypatch):
    seen, _, info, _ = _direct(monkeypatch, mode="constant")
    assert seen.get("callback") is None
    assert "gradient_monitor" not in info["anti_degeneracy"]


def test_monitor_that_saw_nothing_is_not_reported(monkeypatch):
    log = _RecordingLogger()
    seen, _, info, _ = _direct(monkeypatch, logger=log)
    assert seen["callback"] is not None
    assert "gradient_monitor" not in info["anti_degeneracy"]
    assert any("recorded no observation" in w for w in log.warnings)
