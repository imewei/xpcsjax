"""Parameter counts, per-row sigma, dropped chunks, the time step and sigma uniformity."""

import copy
import logging
import threading
import time
import types
import warnings

import jax
import numpy as np
import pytest
from nlsq import CurveFit
from nlsq.result.optimize_warning import OptimizeWarning

from tests.optimization import _hybrid_streaming_fixtures as small
from tests.optimization._heterodyne_fixtures import (
    make_cfgmgr_and_data,
)
from tests.optimization.test_fixed_parameters_integration import (
    _PHYSICAL_BY_MODE,
    DT,
    L,
    Q,
    _config,
    _synthetic_data,
)
from tests.optimization.test_laminar_streaming_route import _echo, _fake_optimizer
from tests.optimization.test_observed_row_count import (
    _N_PHI,
    _carried_rows,
    _residual_sigma,
    _wrapper_inputs,
)
from xpcsjax.cli.plot_families import simulated
from xpcsjax.cli.plot_families.postfit import _save_fit_comparison_only
from xpcsjax.config import ConfigManager
from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.core.heterodyne_model_stateful import HeterodyneModel
from xpcsjax.optimization.nlsq import core as core_module
from xpcsjax.optimization.nlsq import fit_nlsq
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.adapter import NLSQAdapter
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.fit_computation import compute_theoretical_fits
from xpcsjax.optimization.nlsq.multistart import (
    MultiStartConfig,
    MultiStartResult,
    SingleStartResult,
    run_multistart_nlsq,
)
from xpcsjax.optimization.nlsq.parameter_utils import ResolvedPhysicalParameters
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs
from xpcsjax.optimization.nlsq.strategies import out_of_core
from xpcsjax.optimization.nlsq.strategies.residual import create_stratified_residual_function
from xpcsjax.optimization.nlsq.strategies.residual_jit import StratifiedResidualFunctionJIT
from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
    _n_contributing_rows,
    create_stratified_chunks,
)
from xpcsjax.optimization.nlsq.wrapper_out_of_core_route import run_out_of_core_route
from xpcsjax.service.fit_quality import compute_fit_quality
from xpcsjax.viz import nlsq_plots

# --- Out-of-core: one parameter count with a fixed parameter ------------------


@pytest.mark.parametrize("mode", ["laminar_flow", "static_anisotropic"])
def test_out_of_core_does_not_count_a_fixed_parameter(monkeypatch, mode):
    sigma = _residual_sigma(inf=True)
    data, config, physical = _wrapper_inputs(mode, sigma, {"max_iterations": 3})
    names = list(_PHYSICAL_BY_MODE[mode])
    truth = np.array([*[0.3] * _N_PHI, *[1.0] * _N_PHI, *physical])
    width = 0.5 * np.abs(truth) + 1e-3
    free = np.ones(len(names), dtype=bool)
    free[1] = False
    resolved = ResolvedPhysicalParameters(
        names,
        np.asarray(physical, dtype=float),
        (truth - width)[-len(names) :],
        (truth + width)[-len(names) :],
        free,
    )
    inverses = []
    original = out_of_core._inverse_normal_matrix

    def spy(matrix, count):
        inverses.append(original(matrix, count))
        return inverses[-1]

    monkeypatch.setattr(out_of_core, "_inverse_normal_matrix", spy)

    result = run_out_of_core_route(
        stratified_data=None,
        data=data,
        per_angle_scaling=True,
        physical_param_names=names,
        initial_params=truth * 1.02,
        bounds=(truth - width, truth + width),
        logger=logging.getLogger(__name__),
        config=config,
        analysis_mode=AnalysisMode(mode),
        n_points=data.g2.size,
        n_phi=_N_PHI,
        resolved_physical=resolved,
        start_time=time.time(),
        strategy_reason="forced",
        recovery_tag="out_of_core_delegation",
    )

    # Static keeps the all-rows row count; the parameter count is the same everywhere.
    n_rows = _carried_rows(sigma) if mode == "laminar_flow" else sigma.size
    n_free = len(truth) - 1
    assert result.reduced_chi_squared * (n_rows - n_free) == pytest.approx(
        result.chi_squared, rel=1e-12
    )
    columns = np.flatnonzero(np.r_[np.ones(2 * _N_PHI, dtype=bool), free])
    np.testing.assert_allclose(
        result.covariance[np.ix_(columns, columns)],
        result.chi_squared / (_carried_rows(sigma) - n_free) * inverses[-1],
        rtol=1e-12,
    )


# --- Repeated angles: every row keeps its own measurement's sigma -------------

_ORDERS = [[0.0, 45.0, 45.0, 90.0], [90.0, 45.0, 0.0, 45.0]]
_N_T = 6


def _tagged(phi_raw, *, mask=True):
    """Data whose slab ``k`` has g2 = 1 + k/10 and sigma = (k + 1)/100."""
    k = np.arange(len(phi_raw))[:, None, None] * np.ones((1, _N_T, _N_T))
    sigma = 0.01 * (k + 1)
    if mask:
        sigma[-1, 0, 1:4] = 0.0  # masked cells in the last measurement only
    t = np.arange(1, _N_T + 1) * DT
    return types.SimpleNamespace(
        phi=np.asarray(phi_raw), t1=t, t2=t, g2=1.0 + 0.1 * k, sigma=sigma, q=Q, L=L, dt=DT
    )


def _true_sigma(data, g2_rows, t1_idx, t2_idx):
    slab = np.rint((np.asarray(g2_rows) - 1.0) / 0.1).astype(int)
    return data.sigma[slab, t1_idx, t2_idx]


def _stratify(data, **stratification):
    config = ConfigManager(
        config_override=_config(
            "laminar_flow",
            extra_top={
                "optimization": {
                    "stratification": {"enabled": True, "target_chunk_size": 20, **stratification}
                }
            },
        )
    )
    return wrapper_module.NLSQWrapper()._apply_stratification_if_needed(
        data, True, config, logging.getLogger(__name__)
    )


@pytest.mark.parametrize("use_index_based", [False, True])
@pytest.mark.parametrize("phi_raw", _ORDERS)
def test_repeated_angle_rows_read_their_own_sigma(phi_raw, use_index_based):
    data = _tagged(phi_raw)
    stratified = _stratify(data, use_index_based=use_index_based)
    t1_idx = np.searchsorted(data.t1, stratified.t1_flat)
    t2_idx = np.searchsorted(data.t2, stratified.t2_flat)
    g2 = np.asarray(stratified.g2_flat)
    want = _true_sigma(data, g2, t1_idx, t2_idx)
    observed = (t1_idx != t2_idx) & (want > 0)

    per_point = wrapper_module.NLSQWrapper()._prepare_sigma_data(stratified, g2.size)
    np.testing.assert_array_equal(per_point, want)
    assert _n_contributing_rows(stratified) == np.count_nonzero(observed)

    chunked = create_stratified_chunks(stratified, 20)
    assert _n_contributing_rows(stratified, chunked.sigma) == np.count_nonzero(observed)
    names = list(_PHYSICAL_BY_MODE["laminar_flow"])
    # Contrast and offset 0 make the theory 0, so a residual is g2 / sigma.
    params = np.array([*[0.0] * 6, *_PHYSICAL_BY_MODE["laminar_flow"].values()])
    expected = np.divide(g2, want, out=np.zeros_like(g2), where=observed)
    jitted = StratifiedResidualFunctionJIT(chunked, True, names)
    np.testing.assert_allclose(
        np.asarray(jitted(params))[np.asarray(jitted.mask).ravel()], expected, rtol=1e-12
    )
    eager = create_stratified_residual_function(
        stratified_data=chunked,
        per_angle_scaling=True,
        physical_param_names=names,
        logger=None,
        validate=False,
    )
    np.testing.assert_allclose(np.asarray(eager(params)), expected, rtol=1e-12)


def test_unique_angles_carry_no_per_row_sigma():
    stratified = _stratify(_tagged([90.0, 45.0, 0.0]))
    assert getattr(stratified, "sigma_rows", None) is None
    assert getattr(create_stratified_chunks(stratified, 20), "sigma_rows", None) is None


@pytest.mark.parametrize("phi_raw", _ORDERS)
def test_sequential_repeated_angle_rows_read_their_own_sigma(monkeypatch, phi_raw):
    data = _tagged(phi_raw, mask=False)
    config = ConfigManager(
        config_override=_config(
            "laminar_flow",
            extra_top={"optimization": {"stratification": {"force_sequential_fallback": True}}},
        )
    )
    physical = list(_PHYSICAL_BY_MODE["laminar_flow"].values())
    truth = np.array([0.3, 1.0, *physical])
    width = 0.5 * np.abs(truth) + 1e-3
    original = wrapper_module.optimize_per_angle_sequential
    seen, residuals, chi_squared = [], [], []

    def spy(**kwargs):
        inner = kwargs["residual_func"]
        residuals.append(inner)
        flat = np.array(kwargs["initial_params"], dtype=float)
        flat[:6] = 0.0  # contrast and offset 0: a residual is g2 / sigma

        def checked(params, phi, t1, t2, g2, *sigma):
            out = inner(params, phi, t1, t2, g2, *sigma)
            if not isinstance(out, jax.core.Tracer):  # the eager call per angle
                used = g2 / np.asarray(inner(flat, phi, t1, t2, g2, *sigma)) - 1e-10
                t1_idx, t2_idx = np.searchsorted(data.t1, t1), np.searchsorted(data.t2, t2)
                seen.append((used, _true_sigma(data, g2, t1_idx, t2_idx)))
            return out

        return original(**{**kwargs, "residual_func": checked})

    reduced = wrapper_module._safe_reduced_chi_squared
    monkeypatch.setattr(wrapper_module, "optimize_per_angle_sequential", spy)
    monkeypatch.setattr(
        wrapper_module,
        "_safe_reduced_chi_squared",
        lambda chi2, *args: chi_squared.append(chi2) or reduced(chi2, *args),
    )

    result = wrapper_module.NLSQWrapper().fit(
        data,
        config,
        initial_params=truth * 1.02,
        bounds=(truth - width, truth + width),
        analysis_mode="laminar_flow",
    )

    assert seen
    for used, want in seen:
        np.testing.assert_allclose(used, want, rtol=1e-6)
    # The reported chi-squared weights each row by its own sigma too.
    phi, t1, t2 = (a.ravel() for a in np.meshgrid(data.phi, data.t1, data.t2, indexing="ij"))
    unweighted = residuals[0](
        result.parameters, phi, t1, t2, data.g2.ravel(), np.ones(data.g2.size)
    )
    assert chi_squared[-1] == pytest.approx(
        np.sum((np.asarray(unweighted) / data.sigma.ravel()) ** 2), rel=1e-6
    )


@pytest.mark.parametrize(
    "anti_degeneracy",
    [
        {"per_angle_mode": "auto"},  # whitened
        {"per_angle_mode": "individual", "hierarchical": {"enable": False}},
    ],
    ids=["whitened", "plain"],
)
@pytest.mark.parametrize("phi_raw", _ORDERS)
def test_streaming_repeated_angle_rows_read_their_own_sigma(monkeypatch, phi_raw, anti_degeneracy):
    data = _tagged(phi_raw)
    stratified = _stratify(data)
    seen = _fake_optimizer(monkeypatch, _echo())
    monkeypatch.setattr(hs, "HYBRID_STREAMING_AVAILABLE", True)
    monkeypatch.setattr(hs, "HybridStreamingConfig", lambda **kw: kw)
    names = small._PHYSICAL_NAMES
    initial, bounds = small._constant_mode_initial_and_bounds(3)

    hs.fit_with_stratified_hybrid_streaming(
        stratified_data=stratified,
        per_angle_scaling=True,
        physical_param_names=names,
        initial_params=initial,
        bounds=bounds,
        logger=small._NullLogger(),
        hybrid_config={},
        anti_degeneracy_config=anti_degeneracy,
    )

    x, y = (np.asarray(a) for a in seen["data_source"])
    t1_idx, t2_idx = x[:, 1].astype(int), x[:, 2].astype(int)
    if anti_degeneracy["per_angle_mode"] == "auto":
        # Contrast 0 and offset 1 make the model 1, so the whitened model is 1/sigma.
        weight = np.asarray(seen["func"](x, 0.0, 1.0, *seen["p0"][2:]))
        used, g2 = 1.0 / weight, y / weight
    else:
        used, g2 = np.asarray(seen["sigma"]), y
    np.testing.assert_allclose(used, _true_sigma(data, g2, t1_idx, t2_idx), rtol=1e-12)
    off_diagonal = len(phi_raw) * _N_T * (_N_T - 1)
    assert y.size == off_diagonal - (3 if anti_degeneracy["per_angle_mode"] == "auto" else 0)


@pytest.mark.parametrize("per_angle_mode", ["auto", "individual"])
def test_streaming_real_solve_with_a_repeated_angle(per_angle_mode):
    """The whitened solver and the layer 2 loss weigh rows as the residuals do."""
    raw = _synthetic_data("laminar_flow", n_t=_N_T, n_phi=3)
    slabs = [0, 1, 1, 2]
    data = _tagged(np.asarray(raw["phi"])[slabs], mask=False)
    data.g2 = np.asarray(raw["g2"])[slabs]
    stratified = _stratify(data)
    physical = _PHYSICAL_BY_MODE["laminar_flow"]
    truth = np.array([*[0.3] * 3, *[1.0] * 3, *physical.values()])
    width = 0.5 * np.abs(truth) + 1e-3

    popt, _, info = hs.fit_with_stratified_hybrid_streaming(
        stratified_data=stratified,
        per_angle_scaling=True,
        physical_param_names=list(physical),
        initial_params=truth * 1.02,
        bounds=(truth - width, truth + width),
        logger=small._NullLogger(),
        hybrid_config={},
        # Layer 3 off: the layer 2 loss is then the plain sum of squares.
        anti_degeneracy_config={
            "per_angle_mode": per_angle_mode,
            "regularization": {"enable": False},
        },
    )

    residuals = create_stratified_residual_function(
        stratified_data=create_stratified_chunks(stratified, 20),
        per_angle_scaling=True,
        physical_param_names=list(physical),
        logger=None,
        validate=False,
    )(popt)
    cost = (
        info["hybrid_streaming_diagnostics"]["weighted_cost"]
        if per_angle_mode == "auto"
        else info["final_loss"]
    )
    assert cost == pytest.approx(float(np.sum(np.asarray(residuals) ** 2)), rel=1e-8)


# --- Dropped NLSQ chunks ------------------------------------------------------

_CHUNK = 100


def _break_chunk(monkeypatch, fault):
    """Send fits through the chunked engine and break the chunk of row 0."""
    original_large = wrapper_module.curve_fit_large
    original_chunk_fit = CurveFit.curve_fit
    solved = []

    def large(*args, **kwargs):
        out = original_large(*args, **kwargs, size_threshold=10, chunk_size=_CHUNK)
        solved.append(np.asarray(out[0]))
        return out

    def chunk_fit(self, f, x, y, *args, **kwargs):
        rows = np.asarray(x).ravel()
        hit = fault is not None and rows.size <= _CHUNK and 0 in rows
        if hit and fault == "failed":
            raise RuntimeError("injected chunk failure")
        out = original_chunk_fit(self, f, x, y, *args, **kwargs)
        if hit:
            out.pcov = np.full_like(np.asarray(out.pcov), np.inf)
        return out

    monkeypatch.setattr(wrapper_module, "curve_fit_large", large)
    monkeypatch.setattr(CurveFit, "curve_fit", chunk_fit)
    return solved


def _large_inputs(**nlsq):
    data, config, physical = _wrapper_inputs(
        "laminar_flow",
        np.ones((3, 20, 20)),
        {
            "stratification": {"enabled": True, "target_chunk_size": 100},
            "nlsq": {"anti_degeneracy": {"per_angle_mode": "individual"}, **nlsq},
        },
    )
    config.config.setdefault("performance", {})["strategy_override"] = "large"
    return data, config, physical


def _chunked_fit(monkeypatch, fault, *, recovery=True):
    """Fit through the wrapper with one chunk broken."""
    solved = _break_chunk(monkeypatch, fault)
    data, config, physical = _large_inputs()
    truth = np.array([0.3, 1.0, *physical])
    width = 0.5 * np.abs(truth) + 1e-3
    result = wrapper_module.NLSQWrapper(enable_recovery=recovery).fit(
        data,
        config,
        initial_params=truth * 1.02,
        bounds=(truth - width, truth + width),
        analysis_mode="laminar_flow",
    )
    return result, solved


@pytest.mark.parametrize(
    ("fault", "message"),
    [("failed", "failed and were dropped"), ("unusable", "had unusable covariance")],
)
def test_dropped_chunk_is_not_converged(monkeypatch, fault, message):
    result, solved = _chunked_fit(monkeypatch, fault)

    assert solved, "the fit did not reach curve_fit_large"
    assert result.convergence_status == "partial"
    assert result.success is False
    assert result.quality_flag == "unknown"
    assert np.all(np.isnan(result.uncertainties))
    assert np.all(np.isnan(result.covariance))
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    notes = [a for a in result.recovery_actions if a.startswith("nlsq_dropped_chunks")]
    assert len(notes) == 1 and message in notes[0]
    # The fitted values are the solver's.
    np.testing.assert_allclose(result.parameters[-7:], solved[-1][-7:], rtol=1e-12)
    assert np.isfinite(result.chi_squared)


def test_chunked_fit_without_a_drop_is_unchanged(monkeypatch):
    result, solved = _chunked_fit(monkeypatch, None)

    assert solved
    assert result.convergence_status == "converged"
    assert np.all(np.isfinite(result.uncertainties))
    assert not [a for a in result.recovery_actions if a.startswith("nlsq_dropped_chunks")]


def test_dropped_chunk_capture_is_per_thread_and_forwards():
    from xpcsjax.optimization.nlsq.recovery import capture_dropped_chunks

    drop = "1 of 4 chunks failed and were dropped from the fit"
    barrier = threading.Barrier(2, timeout=60)
    found = {}

    def run(name, message):
        with capture_dropped_chunks() as sink:
            barrier.wait()
            if message:
                # Twice from one line: the once-per-location registry must not eat it.
                for _ in range(2):
                    warnings.warn(message, OptimizeWarning, stacklevel=1)
            barrier.wait()
        found[name] = sink

    before = (list(warnings.filters), warnings.showwarning)
    with warnings.catch_warnings(record=True) as seen:
        warnings.filterwarnings("always", category=UserWarning)
        warnings.simplefilter("ignore", OptimizeWarning)  # a UserWarning subclass: set last
        inside = (list(warnings.filters), warnings.showwarning)
        threads = [
            threading.Thread(target=run, args=("dropping", drop)),
            threading.Thread(target=run, args=("clean", None)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert (list(warnings.filters), warnings.showwarning) == inside
        with capture_dropped_chunks() as sink:
            warnings.warn("something else", UserWarning, stacklevel=1)
            warnings.warn("another optimize warning", OptimizeWarning, stacklevel=1)
    assert found == {"dropping": [drop, drop], "clean": []}
    assert sink == []
    # Unrelated warnings keep the caller's filters: shown or ignored as before.
    messages = [str(w.message) for w in seen]
    assert "something else" in messages and "another optimize warning" not in messages
    assert (list(warnings.filters), warnings.showwarning) == before


def test_multistart_keeps_a_dropped_chunk_best_unknown():
    notes = ["nlsq_dropped_chunks: 1 of 4 chunks failed and were dropped from the fit"]
    for actions, status, quality in ((notes, "partial", "unknown"), ([], "converged", "good")):
        best = SingleStartResult(
            start_idx=0,
            initial_params=np.ones(2),
            final_params=np.ones(2),
            chi_squared=1.0,
            reduced_chi_squared=1.0,
            success=not actions,
            covariance=np.full((2, 2), np.nan) if actions else np.eye(2),
        )
        best.recovery_actions = actions
        result = MultiStartResult(
            best=best,
            all_results=[best],
            config=MultiStartConfig(),
            strategy_used="full",
            n_successful=int(not actions),
            n_unique_basins=1,
            degeneracy_detected=False,
            total_wall_time=0.0,
        ).to_optimization_result()
        assert result.convergence_status == status
        assert result.quality_flag == quality
        assert result.recovery_actions == actions
        assert result.nlsq_diagnostics["covariance_is_placeholder"] is bool(actions)
        assert np.all(np.isnan(result.covariance)) is np.bool_(bool(actions))


def test_multistart_fit_with_a_dropped_chunk_is_not_converged(monkeypatch):
    solved = _break_chunk(monkeypatch, "failed")
    data, config, _ = _large_inputs(multi_start={"enable": True, "n_starts": 2, "n_workers": 1})
    raw = {
        "phi_angles_list": data.phi,
        "t1": data.t1,
        "t2": data.t2,
        "c2_exp": data.g2,
        "wavevector_q_list": np.array([data.q]),
        "sigma": data.sigma,
        "L": data.L,
        "dt": data.dt,
    }

    result = fit_nlsq_jax(raw, config)

    assert solved, "the fit did not reach curve_fit_large"
    assert result.convergence_status == "partial"
    assert result.quality_flag == "unknown"
    assert np.all(np.isnan(result.uncertainties))
    assert np.all(np.isnan(result.covariance))
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    assert [a for a in result.recovery_actions if a.startswith("nlsq_dropped_chunks")]


def test_multistart_does_not_raise_when_every_start_only_dropped_chunks():
    def dropped(data, start):
        return SingleStartResult(
            start_idx=0,
            initial_params=start,
            final_params=start,
            chi_squared=1.0,
            success=False,
            recovery_actions=["nlsq_dropped_chunks: 1 of 4 chunks failed and were dropped"],
        )

    config = MultiStartConfig(
        n_starts=2, n_workers=1, use_screening=False, raise_on_total_failure=True
    )
    result = run_multistart_nlsq(
        {"phi": np.zeros(4), "g2": np.ones(4)},
        np.array([[0.0, 1.0], [0.0, 1.0]]),
        config,
        dropped,
    )

    assert result.to_optimization_result().convergence_status == "partial"


# --- One time-step rule when dt is missing ------------------------------------

_STEP = 0.25  # neither of the removed 0.001 and 0.1 fallbacks


class _Captured(BaseException):
    """Stops a fit once the value under test is known."""


def _warned(caplog):
    return [r.getMessage() for r in caplog.records if "dt is missing" in r.getMessage()]


def test_resolve_time_step_rule(caplog):
    from xpcsjax.core.physics_utils import resolve_time_step

    t = np.array([0.6, 0.2, 0.4, 0.2])  # unsorted, repeated
    assert resolve_time_step(0.5, t) == 0.5 and not _warned(caplog)
    assert resolve_time_step(None, t) == pytest.approx(0.2)
    assert len(_warned(caplog)) == 1 and "not uniform" not in _warned(caplog)[0]
    # Non-uniform: the smallest spacing, and the warning says so.
    assert resolve_time_step(None, np.array([0.1, 0.2, 0.5])) == pytest.approx(0.1)
    assert "not uniform" in _warned(caplog)[-1]
    for bad in (None, np.array([]), np.array([0.1, 0.1]), np.array([0.1, np.nan])):
        with pytest.raises(ValueError, match="dt is missing"):
            resolve_time_step(None, bad)
    for dt in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="dt must be"):
            resolve_time_step(dt, t)


def _timed_inputs(dt):
    """Wrapper inputs on a ``_STEP`` axis; ``dt`` is on the data or nowhere."""
    data, config, physical = _wrapper_inputs(
        "laminar_flow",
        np.full((3, 20, 20), 0.01),
        {"nlsq": {"anti_degeneracy": {"per_angle_mode": "individual"}}},
    )
    assert "dt" not in str(sorted(config.config.get("analyzer_parameters", {})))
    assert "experimental_data" not in config.config
    data.t1 = data.t2 = np.arange(1, 21) * _STEP
    data.dt = dt
    if dt is None:
        del data.dt
    truth = np.array([*[0.3] * 3, *[1.0] * 3, *physical])
    width = 0.5 * np.abs(truth) + 1e-3
    return data, config, truth, (truth - width, truth + width)


def _as_dict(data):
    raw = {
        "phi_angles_list": data.phi,
        "t1": data.t1,
        "t2": data.t2,
        "c2_exp": data.g2,
        "wavevector_q_list": np.array([data.q]),
        "sigma": data.sigma,
        "L": data.L,
    }
    if hasattr(data, "dt"):
        raw["dt"] = data.dt
    return raw


def _stratified_residuals(dt, *, jitted):
    data = _tagged([0.0, 45.0, 90.0])
    data.t1 = data.t2 = np.arange(1, _N_T + 1) * _STEP
    data.dt = dt
    chunked = create_stratified_chunks(_stratify(data), 20)
    names = list(_PHYSICAL_BY_MODE["laminar_flow"])
    params = np.array([*[0.3] * 6, *_PHYSICAL_BY_MODE["laminar_flow"].values()])
    if jitted:
        return np.asarray(StratifiedResidualFunctionJIT(chunked, True, names)(params))
    eager = create_stratified_residual_function(
        stratified_data=chunked,
        per_angle_scaling=True,
        physical_param_names=names,
        logger=None,
        validate=False,
    )
    return np.asarray(eager(params))


def _route_out_of_core(dt):
    data, config, truth, bounds = _timed_inputs(dt)
    result = run_out_of_core_route(
        stratified_data=None,
        data=data,
        per_angle_scaling=True,
        physical_param_names=list(_PHYSICAL_BY_MODE["laminar_flow"]),
        initial_params=truth * 1.02,
        bounds=bounds,
        logger=logging.getLogger(__name__),
        config=config,
        analysis_mode=AnalysisMode("laminar_flow"),
        n_points=data.g2.size,
        n_phi=3,
        resolved_physical=None,
        start_time=time.time(),
        strategy_reason="forced",
        recovery_tag="out_of_core_delegation",
    )
    return np.asarray(result.parameters)


def _route_wrapper(dt):
    data, config, _, _ = _timed_inputs(dt)
    # The wrapper takes the compact [contrast, offset, *physical] vector.
    truth = np.array([0.3, 1.0, *_PHYSICAL_BY_MODE["laminar_flow"].values()])
    width = 0.5 * np.abs(truth) + 1e-3
    result = wrapper_module.NLSQWrapper().fit(
        data,
        config,
        initial_params=truth * 1.02,
        bounds=(truth - width, truth + width),
        analysis_mode="laminar_flow",
    )
    assert getattr(data, "dt", None) == dt  # the caller's object is untouched
    return np.asarray(result.parameters)


def _route_adapter(dt):
    data, config, truth, bounds = _timed_inputs(dt)
    result = NLSQAdapter().fit(
        data,
        config,
        initial_params=truth * 1.02,
        bounds=bounds,
        analysis_mode=AnalysisMode("laminar_flow"),
    )
    return np.asarray(result.parameters)


def _route_fit(dt, **nlsq):
    data, config, _, _ = _timed_inputs(dt)
    config.config["optimization"]["nlsq"].update(nlsq)
    raw = _as_dict(data)
    keys = set(raw)
    result = fit_nlsq_jax(raw, config)
    assert set(raw) == keys
    return np.asarray(result.parameters)


def _route_multistart(dt):
    multi_start = {"enable": True, "n_starts": 2, "n_workers": 1}
    return _route_fit(dt, multi_start=multi_start)


_ROUTES = {
    "jit": lambda dt: _stratified_residuals(dt, jitted=True),
    "eager": lambda dt: _stratified_residuals(dt, jitted=False),
    "out_of_core": _route_out_of_core,
    "wrapper": _route_wrapper,
    "adapter": _route_adapter,
    "fit": _route_fit,
    "multistart": _route_multistart,
}


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_every_route_derives_the_same_time_step(caplog, route):
    given = _ROUTES[route](_STEP)
    assert not _warned(caplog)
    derived = _ROUTES[route](None)

    np.testing.assert_allclose(derived, given, rtol=1e-8)
    assert len(_warned(caplog)) == 1


def test_cmaes_derives_the_time_step(monkeypatch, caplog):
    def model_at_start(self, model_func, xdata, p0, **kwargs):
        raise _Captured(np.asarray(model_func(xdata, *p0)))

    monkeypatch.setattr(core_module.CMAESWrapper, "_run_nlsq_refinement", model_at_start)
    models = []
    for dt in (_STEP, None):
        data, config, _, _ = _timed_inputs(dt)
        config.config["optimization"]["nlsq"]["cmaes"] = {"enable": True, "auto_select": False}
        with pytest.raises(_Captured) as seen:
            core_module.fit_nlsq_cmaes(_as_dict(data), config)
        models.append(seen.value.args[0])
        assert len(_warned(caplog)) == (dt is None)

    np.testing.assert_allclose(models[1], models[0], rtol=1e-12)


def test_two_component_fit_derives_dt_from_the_data(monkeypatch, caplog):
    config, data = make_cfgmgr_and_data(3, 12)
    del config.config["analyzer_parameters"]["dt"]
    data["t1"] = np.arange(12) * _STEP
    original = HeterodyneModel.from_config.__func__

    def stop(cls, cfg):
        raise _Captured(original(cls, cfg).dt)

    monkeypatch.setattr(HeterodyneModel, "from_config", classmethod(stop))
    with pytest.raises(_Captured) as seen:
        fit_nlsq(data, config)

    assert seen.value.args[0] == pytest.approx(_STEP)
    assert len(_warned(caplog)) == 1
    assert "dt" not in config.config["analyzer_parameters"]


def test_two_component_model_keeps_its_default_and_a_fit_passes_dt():
    from xpcsjax.core.physics_utils import config_with_time_step

    config, data = make_cfgmgr_and_data(3, 12)
    bare = copy.deepcopy(config.config)
    del bare["analyzer_parameters"]["dt"]
    # No fit data: the public constructor keeps its default.
    assert HeterodyneModel.from_config(bare).dt == 1.0

    filled = config_with_time_step(bare, {"t1": np.arange(12) * _STEP})
    assert HeterodyneModel.from_config(filled).dt == pytest.approx(_STEP)
    assert config_with_time_step(filled, {"t1": np.arange(12.0)}) is filled

    assert config_with_time_step(bare, data) is bare  # no dt and no axis here
    with pytest.raises(ValueError, match="dt is missing"):
        config_with_time_step(bare, {"t1": np.array([_STEP])})


@pytest.mark.parametrize("data_given", [True, False])
def test_simulated_plot_takes_dt_from_loaded_data_only(monkeypatch, tmp_path, data_given):
    config, data = make_cfgmgr_and_data(3, 12)
    del config.config["analyzer_parameters"]["dt"]
    data["t1"] = np.arange(12) * _STEP

    def stop(model, params, phi, t1, t2, **kwargs):
        raise _Captured(kwargs["dt"])

    monkeypatch.setattr(simulated, "_evaluate_model_c2", stop)
    with pytest.raises(_Captured) as seen:
        simulated._plot_simulated_from_config(
            config, 0.3, 1.0, "0", tmp_path, data if data_given else None
        )

    # From a config alone the previous default stays.
    assert seen.value.args[0] == pytest.approx(_STEP if data_given else 1.0)


def _after_fit_inputs(mode):
    """A config without ``dt``, its fit data on the ``_STEP`` axis, and a result."""
    if mode == "two_component":
        config, data = make_cfgmgr_and_data(3, 12)
        del config.config["analyzer_parameters"]["dt"]
        data["t1"] = data["t2"] = np.arange(12) * _STEP
        # The result plots require a gap in every mode.
        config.config["analyzer_parameters"]["geometry"] = {"stator_rotor_gap": L}
        n_params = len(config.get_model().parameter_names) + 6
    else:
        timed, config, truth, _ = _timed_inputs(None)
        config.config["analyzer_parameters"] = {
            "scattering": {"wavevector_q": Q},
            "geometry": {"stator_rotor_gap": L},
        }
        data = _as_dict(timed)
        n_params = truth.size
    result = types.SimpleNamespace(
        parameters=np.ones(n_params), reduced_chi_squared=1.0, nlsq_diagnostics={}
    )
    return config, data, result


@pytest.mark.parametrize("mode", ["laminar_flow", "two_component"])
@pytest.mark.parametrize("view", ["fit_quality", "result_plots", "comparison_plots"])
def test_views_of_a_fit_derive_dt_from_its_data(monkeypatch, caplog, tmp_path, view, mode):
    config, data, result = _after_fit_inputs(mode)

    def stop(model, result, data, config, *args, **kwargs):
        raise _Captured(config["analyzer_parameters"]["dt"])

    monkeypatch.setattr(nlsq_plots, "_evaluate_c2_per_angle", stop)
    calls = {
        "fit_quality": lambda: compute_fit_quality(result, data, config),
        "result_plots": lambda: nlsq_plots.generate_nlsq_plots(
            config.get_model(), result, data, config, tmp_path, parallel=False
        ),
        "comparison_plots": lambda: _save_fit_comparison_only(config, data, result, tmp_path),
    }
    with pytest.raises(_Captured) as seen:
        calls[view]()

    assert seen.value.args[0] == pytest.approx(_STEP)
    assert len(_warned(caplog)) == 1
    assert "dt" not in config.config["analyzer_parameters"]  # caller's config untouched


@pytest.mark.parametrize("n_times", [12, 1])
def test_theoretical_fits_derive_dt_from_the_data(n_times):
    t = np.arange(1, n_times + 1) * _STEP
    data = {
        "phi_angles_list": np.array([0.0, 90.0]),
        "c2_exp": np.ones((2, n_times, n_times)),
        "t1": t,
        "t2": t,
    }
    physical = list(_PHYSICAL_BY_MODE["laminar_flow"].values())
    result = types.SimpleNamespace(parameters=np.array([0.3, 0.3, 1.0, 1.0, *physical]))
    metadata = {"L": L, "q": Q}
    if n_times == 1:
        with pytest.raises(ValueError, match="dt is missing"):
            compute_theoretical_fits(result, data, metadata)
        return

    derived = compute_theoretical_fits(result, data, metadata)
    given = compute_theoretical_fits(result, data, {**metadata, "dt": _STEP})

    np.testing.assert_allclose(
        derived["c2_theoretical_raw"], given["c2_theoretical_raw"], rtol=1e-12
    )


# --- Tiny heteroscedastic sigma -----------------------------------------------


@pytest.mark.parametrize("uniform", [False, True])
def test_sigma_uniformity_is_relative_to_its_size(monkeypatch, uniform):
    sigma = np.full((3, 20, 20), 1e-9)
    sigma[:, ::2] *= 1 + 1e-7 if uniform else 2.0
    data, config, physical = _wrapper_inputs(
        "laminar_flow",
        sigma,
        {
            "stratification": {"enabled": True, "target_chunk_size": 100},
            "nlsq": {"anti_degeneracy": {"per_angle_mode": "individual"}},
        },
    )
    given = []
    original = wrapper_module.curve_fit

    def spy(*args, **kwargs):
        given.append(kwargs.get("sigma"))
        return original(*args, **kwargs)

    monkeypatch.setattr(wrapper_module, "curve_fit", spy)
    truth = np.array([0.3, 1.0, *physical])
    width = 0.5 * np.abs(truth) + 1e-3
    result = wrapper_module.NLSQWrapper().fit(
        data,
        config,
        initial_params=truth * 1.02,
        bounds=(truth - width, truth + width),
        analysis_mode="laminar_flow",
    )

    assert given
    if uniform:
        assert all(s is None for s in given)
    else:
        assert sorted(np.unique(given[0])) == [1e-9, 2e-9]
        assert result.chi_squared > 1e10  # (residual / sigma)^2, not the raw SSR


def test_adapter_warns_that_tiny_heteroscedastic_sigma_is_dropped(monkeypatch, caplog):
    sigma = np.full((3, 20, 20), 1e-9)
    sigma[:, ::2] *= 2.0
    data, config, _ = _wrapper_inputs("laminar_flow", sigma, {})

    def stop(*args, **kwargs):
        raise _Captured

    monkeypatch.setattr(core_module, "NLSQAdapter", stop)
    with pytest.raises(_Captured):
        fit_nlsq_jax(_as_dict(data), config, use_adapter=True)

    assert "sigma weighting" in caplog.text


def test_dropped_chunk_hook_put_back_by_another_thread_records_once():
    from xpcsjax.optimization.nlsq.recovery import capture_dropped_chunks

    drop = "1 of 4 chunks failed and were dropped from the fit"
    entered, release = threading.Event(), threading.Event()

    def other():
        with warnings.catch_warnings():
            entered.set()
            release.wait(timeout=60)

    with warnings.catch_warnings(record=True) as seen:
        before = (list(warnings.filters), warnings.showwarning)
        thread = threading.Thread(target=other)
        try:
            with capture_dropped_chunks():
                thread.start()
                assert entered.wait(timeout=60)
        finally:
            release.set()
            thread.join(timeout=60)
        # Leaving its block, the other thread put the closed capture's hook back.
        assert warnings.showwarning is not before[1]
        with capture_dropped_chunks() as sink:
            warnings.warn(drop, OptimizeWarning, stacklevel=1)
        assert sink == [drop]
        assert [str(w.message) for w in seen] == [drop]
        assert (list(warnings.filters), warnings.showwarning) == before


@pytest.mark.parametrize("raise_on_total_failure", [True, False])
def test_multistart_reports_a_dropped_start_over_a_lower_failed_one(raise_on_total_failure):
    note = "nlsq_dropped_chunks: 1 of 4 chunks failed and were dropped from the fit"
    outcomes = iter([(5.0, [note]), (1.0, [])])

    def single(data, start):
        chi_squared, actions = next(outcomes)
        return SingleStartResult(
            start_idx=0,
            initial_params=start,
            final_params=start,
            chi_squared=chi_squared,
            success=False,
            recovery_actions=actions,
        )

    config = MultiStartConfig(
        n_starts=2,
        n_workers=1,
        use_screening=False,
        raise_on_total_failure=raise_on_total_failure,
    )
    result = run_multistart_nlsq(
        {"phi": np.zeros(4), "g2": np.ones(4)},
        np.array([[0.0, 1.0], [0.0, 1.0]]),
        config,
        single,
    )

    assert result.best.chi_squared == 5.0
    reported = result.to_optimization_result()
    assert reported.convergence_status == "partial"
    assert reported.recovery_actions == [note]


def test_single_start_fit_carries_the_dropped_chunk_flag(monkeypatch):
    solved = _break_chunk(monkeypatch, "failed")
    data, config, _ = _large_inputs()
    physical = _PHYSICAL_BY_MODE["laminar_flow"]
    config.config["initial_parameters"]["fixed_parameters"] = {"D_offset": physical["D_offset"]}
    raw = _as_dict(data)
    assert raw["dt"] == DT

    result = fit_nlsq_jax(raw, config)

    assert solved
    assert result.convergence_status == "partial"
    assert result.quality_flag == "unknown"
    assert [a for a in result.recovery_actions if a.startswith("nlsq_dropped_chunks")]
    # A fixed parameter is known, flagged fit or not.
    fixed = len(result.parameters) - len(physical) + list(physical).index("D_offset")
    assert result.uncertainties[fixed] == 0.0
    assert np.isnan(np.delete(result.uncertainties, fixed)).all()
