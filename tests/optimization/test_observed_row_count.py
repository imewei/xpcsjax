"""laminar_flow: reduced chi-squared and covariance count the observed rows (#93).

An observed row is off the diagonal with a finite sigma above ``1e-10``.
"""

import logging
import time
import types

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import (
    _PHYSICAL_BY_MODE,
    DT,
    TRUE_PHYSICAL_LAMINAR,
    L,
    Q,
    _config,
    _synthetic_data,
)
from xpcsjax.config import ConfigManager
from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.nlsq import data_prep, wrapper_stratified_route
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.multistart import (
    MultiStartConfig,
    MultiStartResult,
    SingleStartResult,
    detect_degeneracy,
    run_multistart_nlsq,
)
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened
from xpcsjax.optimization.nlsq.strategies import out_of_core, stratified_ls
from xpcsjax.optimization.nlsq.wrapper_out_of_core_route import run_out_of_core_route
from xpcsjax.optimization.nlsq.wrapper_stratified_route import run_stratified_ls_route

_N_PHI, _N_T = 3, 10
_N_PARAMS = 2 * _N_PHI + len(TRUE_PHYSICAL_LAMINAR)  # per-angle scaling + physics
_ROUTES = {
    "stratified": ({"per_angle_mode": "auto"}, False, "stratified_least_squares_method"),
    "whitened": ({"per_angle_mode": "auto"}, True, "hybrid_streaming_optimizer_method"),
    "layer2": (
        {
            "per_angle_mode": "individual",
            "hierarchical": {
                "enable": True,
                "max_outer_iterations": 1,
                "physical_max_iterations": 3,
                "per_angle_max_iterations": 3,
            },
            "regularization": {"enable": False},
            "shear_weighting": {"enable": False},
        },
        True,
        "hybrid_streaming_optimizer_method",
    ),
}


def _masked_sigma():
    """Sigma grid with two off-diagonal cells and one diagonal cell below the floor."""
    sigma = np.full((_N_PHI, _N_T, _N_T), 0.01)
    sigma[0, 0, 1] = 1e-12
    sigma[1, 2, 5] = 0.0
    sigma[2, 4, 4] = 0.0
    return sigma


def _fit(monkeypatch, route, sigma, n_tile, mode="laminar_flow", loss=None):
    """Run the real stratified route on a small dataset with every cell repeated."""
    anti_degeneracy, streaming, tag = _ROUTES[route]
    standard = StrategyDecision(
        strategy=NLSQStrategy.STANDARD,
        threshold_gb=1000.0,
        index_memory_gb=0.001,
        peak_memory_gb=0.001,
        reason="forced",
    )
    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: standard)
    raw = _synthetic_data(mode, n_t=_N_T, n_phi=_N_PHI)
    t = np.arange(1, _N_T + 1) * DT
    phi, t1, t2 = (np.tile(a.ravel(), n_tile) for a in np.meshgrid(raw["phi"], t, t, indexing="ij"))
    g2 = np.asarray(raw["g2"])
    noisy = g2 + np.random.default_rng(0).normal(0.0, 1e-3, g2.shape)
    stratified = types.SimpleNamespace(
        phi_flat=phi,
        t1_flat=t1,
        t2_flat=t2,
        g2_flat=np.tile(noisy.ravel(), n_tile),
        sigma=sigma,
        phi_raw=np.asarray(raw["phi"]),
        q=Q,
        L=L,
        dt=DT,
    )
    nlsq = {"anti_degeneracy": anti_degeneracy}
    if loss is not None:  # absent means the default, soft_l1
        nlsq["loss"] = loss
    if streaming:
        nlsq["use_streaming"] = True
        nlsq["hybrid_streaming"] = {
            "enable": True,
            "enable_checkpoints": False,
            "warmup_iterations": 2,
            "max_warmup_iterations": 2,
            "gauss_newton_max_iterations": 3,
        }
    config = ConfigManager(
        config_override=_config(mode, extra_top={"optimization": {"nlsq": nlsq}})
    )
    truth = np.array([0.3, 1.0, *_PHYSICAL_BY_MODE[mode].values()])
    width = 0.5 * np.abs(truth) + 1e-3
    result = run_stratified_ls_route(
        wrapper_module.NLSQWrapper(),
        stratified_data=stratified,
        data=raw,
        per_angle_scaling=True,
        analysis_mode=AnalysisMode(mode),
        config=config,
        initial_params=truth * 1.02,
        bounds=(truth - width, truth + width),
        resolved_physical=None,
        logger=logging.getLogger(__name__),
        start_time=time.time(),
        stratification_diagnostics=None,
    )
    assert result is not None
    assert result.recovery_actions == [tag]
    return result


def _observed_rows(sigma, n_tile):
    off_diagonal = ~np.eye(_N_T, dtype=bool)[None]
    return n_tile * int(np.count_nonzero(off_diagonal & np.isfinite(sigma) & (sigma > 1e-10)))


def test_row_count_counts_every_repeat_and_drops_every_masked_sigma():
    t = np.arange(4.0)
    phi, t1, t2 = (np.tile(a.ravel(), 3) for a in np.meshgrid([5.0], t, t, indexing="ij"))
    sigma = np.ones((1, 4, 4))
    sigma[0, 0, 1:] = [1e-12, np.inf, np.nan]
    sigma[0, 1, 1] = 0.0  # diagonal: already excluded, not subtracted twice
    data = types.SimpleNamespace(phi_flat=phi, t1_flat=t1, t2_flat=t2, sigma=sigma)
    assert stratified_ls._n_contributing_rows(data) == 3 * (12 - 3)
    # one grid shared by all angles
    data.sigma = sigma[0]
    assert stratified_ls._n_contributing_rows(data) == 3 * (12 - 3)


@pytest.mark.parametrize("route", list(_ROUTES))
def test_reduced_chi2_and_covariance_use_the_observed_rows(monkeypatch, route):
    sigma, n_tile = _masked_sigma(), 3
    n_observed = _observed_rows(sigma, n_tile)
    assert n_observed == 3 * (270 - 2)
    counts = []
    if route == "stratified":
        original = stratified_ls.gauss_newton_covariance

        def spy(*args, **kwargs):
            counts.append(kwargs["n_valid"])
            return original(*args, **kwargs)

        monkeypatch.setattr(stratified_ls, "gauss_newton_covariance", spy)
    elif route == "whitened":
        original = whitened.data_covariance

        def spy(model_fn, x, y, params, **kwargs):
            counts.append(len(y))
            return original(model_fn, x, y, params, **kwargs)

        monkeypatch.setattr(whitened, "data_covariance", spy)
    else:
        # With H = 2 I the hierarchical covariance is s^2 on the diagonal (``linear``: the
        # Hessian covariance; a robust loss has the reweighted one, counted in the next test).
        monkeypatch.setattr(hs.jax, "hessian", lambda f: lambda p: 2.0 * hs.jnp.eye(p.size))

    result = _fit(monkeypatch, route, sigma, n_tile, loss="linear" if route == "layer2" else None)

    assert result.reduced_chi_squared * (n_observed - _N_PARAMS) == pytest.approx(
        result.chi_squared, rel=1e-12
    )
    if route == "layer2":
        np.testing.assert_allclose(
            np.diag(result.covariance), result.reduced_chi_squared, rtol=1e-8
        )
    else:
        assert counts == [n_observed]


def test_layer2_reweighted_covariance_counts_the_observed_rows(monkeypatch):
    sigma, n_tile = _masked_sigma(), 3
    n_observed = _observed_rows(sigma, n_tile)
    seen = []
    original = whitened.data_covariance

    def spy(model_fn, x, y, params, **kwargs):
        seen.append((kwargs["n_observations"], kwargs["n_params_effective"], len(y)))
        return original(model_fn, x, y, params, **kwargs)

    monkeypatch.setattr(whitened, "data_covariance", spy)
    result = _fit(monkeypatch, "layer2", sigma, n_tile)  # the default loss, soft_l1

    assert seen == [(n_observed, _N_PARAMS, seen[0][2])]
    assert seen[0][2] > n_observed  # the masked rows are in the arrays, not in the count
    assert result.reduced_chi_squared * (n_observed - _N_PARAMS) == pytest.approx(
        result.chi_squared, rel=1e-12
    )


@pytest.mark.parametrize("route", list(_ROUTES))
def test_no_observed_degrees_of_freedom_reports_nothing(monkeypatch, route):
    sigma = np.zeros((_N_PHI, _N_T, _N_T))
    sigma[:, 0, 1:4] = 0.01  # 9 observed rows for 13 parameters

    result = _fit(monkeypatch, route, sigma, n_tile=1)

    _assert_nothing_reported(result)


def _assert_nothing_reported(result):
    assert np.isnan(result.reduced_chi_squared)
    assert result.quality_flag == "unknown"
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    assert np.all(np.isnan(result.covariance))
    assert np.all(np.isnan(result.uncertainties))


def test_static_stratified_fit_keeps_the_row_count(monkeypatch):
    sigma, n_tile = _masked_sigma(), 3
    n_params = 2 * _N_PHI + len(_PHYSICAL_BY_MODE["static_anisotropic"])

    result = _fit(monkeypatch, "stratified", sigma, n_tile, mode="static_anisotropic")

    assert result.reduced_chi_squared * (n_tile * sigma.size - n_params) == pytest.approx(
        result.chi_squared, rel=1e-12
    )


def test_fit_result_without_an_observed_count_keeps_the_row_count():
    """The observed count is a laminar_flow rule; other callers pass nothing."""
    result = wrapper_module.NLSQWrapper()._create_fit_result(
        popt=np.ones(2),
        pcov=np.eye(2),
        residuals=np.ones(10),
        n_data=10,
        iterations=1,
        execution_time=0.0,
    )
    assert result.reduced_chi_squared == pytest.approx(10 / 8)


# --- Out-of-core and the wrapper's per-point stratified branch -----------------
#
# Both objectives keep a row with a tiny sigma, so the count is the rows that
# carry a residual: off the diagonal with a sigma that is not +inf. nlsq rejects a
# non-finite sigma, so only the out-of-core loop can see +inf.


def _residual_sigma(*, inf=False):
    """Heteroscedastic sigma with one cell at the 1e-10 floor, optionally +inf cells.

    The other cells are close to the floor so the covariance stays well-posed.
    """
    sigma = np.full((_N_PHI, _N_T, _N_T), 1e-9)
    sigma[:, ::2] = 2e-9
    sigma[2, 1, 6] = 1e-10
    if inf:
        sigma[0, 0, 1:4] = np.inf
        sigma[1, 3, 3] = np.inf  # diagonal: not subtracted twice
    return sigma


def _carried_rows(sigma):
    off_diagonal = ~np.eye(sigma.shape[-1], dtype=bool)[None]
    return int(np.count_nonzero(off_diagonal & ~np.isposinf(sigma)))


def _wrapper_inputs(mode, sigma, extra_optimization):
    n_phi, n_t = sigma.shape[:2]
    raw = _synthetic_data(mode, n_t=n_t, n_phi=n_phi)
    t = np.arange(1, n_t + 1) * DT
    data = types.SimpleNamespace(
        phi=np.asarray(raw["phi"]),
        t1=t,
        t2=t,
        g2=np.asarray(raw["g2"]),
        sigma=sigma,
        q=Q,
        L=L,
        dt=DT,
    )
    config = ConfigManager(
        config_override=_config(mode, extra_top={"optimization": extra_optimization})
    )
    physical = list(_PHYSICAL_BY_MODE[mode].values())
    return data, config, physical


def _per_point_fit(monkeypatch, mode, per_angle_mode, sigma):
    """Fit through the wrapper's per-point stratified branch; keep the solver pcov."""
    data, config, physical = _wrapper_inputs(
        mode,
        sigma,
        {
            "stratification": {"enabled": True, "target_chunk_size": 100},
            "nlsq": {"anti_degeneracy": {"per_angle_mode": per_angle_mode}},
        },
    )
    solver_pcov = []
    for name in ("curve_fit", "curve_fit_large"):
        original = getattr(wrapper_module, name)

        def spy(*args, _original=original, **kwargs):
            out = _original(*args, **kwargs)
            solver_pcov.append(np.asarray(out[1]))
            return out

        monkeypatch.setattr(wrapper_module, name, spy)
    per_point = []
    build = wrapper_module.NLSQWrapper._create_residual_function

    def build_spy(self, data, *args, **kwargs):
        per_point.append(hasattr(data, "phi_flat"))
        return build(self, data, *args, **kwargs)

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "_create_residual_function", build_spy)
    truth = np.array([0.3, 1.0, *physical])
    width = 0.5 * np.abs(truth) + 1e-3
    result = wrapper_module.NLSQWrapper().fit(
        data,
        config,
        initial_params=truth * 1.02,
        bounds=(truth - width, truth + width),
        analysis_mode=mode,
    )
    assert per_point == [True]
    return result, solver_pcov[-1]


@pytest.mark.parametrize("per_angle_mode", ["individual", "averaged"])
def test_per_point_branch_counts_the_rows_that_carry_a_residual(monkeypatch, per_angle_mode):
    sigma = _residual_sigma()
    n_carried, n_data = _carried_rows(sigma), sigma.size
    n_physical = len(TRUE_PHYSICAL_LAMINAR)

    result, solver_pcov = _per_point_fit(monkeypatch, "laminar_flow", per_angle_mode, sigma)

    assert result.reduced_chi_squared * (n_carried - _N_PARAMS) == pytest.approx(
        result.chi_squared, rel=1e-12
    )
    # nlsq scaled its pcov on every row and on the solver's parameter count.
    factor = (n_data - solver_pcov.shape[0]) / (n_carried - _N_PARAMS)
    np.testing.assert_allclose(
        result.covariance[-n_physical:, -n_physical:],
        solver_pcov[-n_physical:, -n_physical:] * factor,
        rtol=1e-12,
    )
    # The count does not touch the solve.
    monkeypatch.setattr(wrapper_module, "count_residual_rows", lambda *a, **k: n_data)
    other, _ = _per_point_fit(monkeypatch, "laminar_flow", per_angle_mode, sigma)
    np.testing.assert_array_equal(other.parameters, result.parameters)


def test_per_point_branch_without_degrees_of_freedom_reports_nothing(monkeypatch):
    sigma = np.full((5, 2, 2), 0.01)  # 20 rows, 10 off the diagonal, 17 parameters
    sigma[:, 0] = 0.02

    result, _ = _per_point_fit(monkeypatch, "laminar_flow", "individual", sigma)

    _assert_nothing_reported(result)


def test_static_per_point_fit_keeps_the_row_count(monkeypatch):
    sigma = _residual_sigma()  # diagonal rows are in this count
    n_params = 2 * _N_PHI + len(_PHYSICAL_BY_MODE["static_anisotropic"])

    result, _ = _per_point_fit(monkeypatch, "static_anisotropic", "individual", sigma)

    assert result.reduced_chi_squared * (sigma.size - n_params) == pytest.approx(
        result.chi_squared, rel=1e-12
    )


def _ooc_fit(monkeypatch, mode, sigma):
    """Run the real out-of-core loop and route; keep the last (J^T J)^-1."""
    data, config, physical = _wrapper_inputs(mode, sigma, {"max_iterations": 3})
    inverses = []
    original = out_of_core._inverse_normal_matrix

    def spy(matrix, count):
        inverses.append(original(matrix, count))
        return inverses[-1]

    monkeypatch.setattr(out_of_core, "_inverse_normal_matrix", spy)
    truth = np.array([*[0.3] * _N_PHI, *[1.0] * _N_PHI, *physical])
    width = 0.5 * np.abs(truth) + 1e-3
    result = run_out_of_core_route(
        stratified_data=None,
        data=data,
        per_angle_scaling=True,
        physical_param_names=list(_PHYSICAL_BY_MODE[mode]),
        initial_params=truth * 1.02,
        bounds=(truth - width, truth + width),
        logger=logging.getLogger(__name__),
        config=config,
        analysis_mode=AnalysisMode(mode),
        n_points=data.g2.size,
        n_phi=_N_PHI,
        resolved_physical=None,
        start_time=time.time(),
        strategy_reason="forced",
        recovery_tag="out_of_core_delegation",
    )
    return result, inverses[-1] if inverses else None


def test_out_of_core_counts_the_rows_that_carry_a_residual(monkeypatch):
    sigma = _residual_sigma(inf=True)
    n_carried = _carried_rows(sigma)

    result, inverse = _ooc_fit(monkeypatch, "laminar_flow", sigma)

    assert result.reduced_chi_squared * (n_carried - _N_PARAMS) == pytest.approx(
        result.chi_squared, rel=1e-12
    )
    np.testing.assert_allclose(result.covariance, result.reduced_chi_squared * inverse, rtol=1e-12)
    # The count does not touch the solve.
    monkeypatch.setattr(out_of_core, "count_residual_rows", lambda *a, **k: sigma.size)
    other, _ = _ooc_fit(monkeypatch, "laminar_flow", sigma)
    np.testing.assert_array_equal(other.parameters, result.parameters)


def test_out_of_core_without_degrees_of_freedom_reports_nothing(monkeypatch):
    sigma = np.full((_N_PHI, _N_T, _N_T), np.inf)
    sigma[:, 0, 1:4] = 0.01

    result, _ = _ooc_fit(monkeypatch, "laminar_flow", sigma)

    _assert_nothing_reported(result)


def test_static_out_of_core_fit_keeps_the_row_count(monkeypatch):
    sigma = _residual_sigma(inf=True)
    n_params = 2 * _N_PHI + len(_PHYSICAL_BY_MODE["static_anisotropic"])

    result, _ = _ooc_fit(monkeypatch, "static_anisotropic", sigma)

    assert result.reduced_chi_squared * (sigma.size - n_params) == pytest.approx(
        result.chi_squared, rel=1e-12
    )


# --- Multi-start: a NaN chi-squared is never ranked first or graded "poor" ----


def _start(chi_squared, *, success=True, reduced=1.0):
    return SingleStartResult(
        start_idx=0,
        initial_params=np.ones(2),
        final_params=np.ones(2),
        chi_squared=chi_squared,
        reduced_chi_squared=reduced,
        success=success,
    )


def test_multistart_reports_unknown_for_a_nan_reduced_chi2():
    best = _start(1.0, reduced=np.nan)
    result = MultiStartResult(
        best=best, all_results=[best], config=MultiStartConfig(), strategy_used="full"
    )
    assert result.to_optimization_result().quality_flag == "unknown"


@pytest.mark.parametrize("success", [True, False])
def test_multistart_never_picks_a_nan_chi2(success):
    # The NaN start comes first, where a plain min() would keep it.
    costs = iter([np.nan, 2.0, 3.0])

    result = run_multistart_nlsq(
        data={"c2_exp": np.ones((1, 4, 4)), "phi_angles_list": np.zeros(1)},
        bounds=np.array([[0.0, 1.0], [0.0, 1.0]]),
        config=MultiStartConfig(enable=True, n_starts=3, n_workers=1, use_screening=False),
        single_fit_func=lambda data, start: _start(next(costs), success=success),
    )

    assert np.isnan(result.all_results[0].chi_squared)
    assert result.best.chi_squared == 2.0


def test_degeneracy_check_ignores_a_nan_chi2():
    elsewhere = _start(np.nan)
    elsewhere.final_params = np.full(2, 10.0)
    assert detect_degeneracy([elsewhere, _start(2.0), _start(2.0)])[:2] == (False, 1)


# --- One parameter count for the covariance and reduced chi-squared ------------


@pytest.mark.parametrize(
    "anti_degeneracy",
    [
        {"enable": False, "per_angle_mode": "constant"},
        {"enable": False, "per_angle_mode": "auto"},
        {"per_angle_mode": "constant"},
    ],
)
def test_stratified_covariance_and_reduced_chi2_share_the_parameter_count(
    monkeypatch, anti_degeneracy
):
    """A disabled controller fits the dense vector whatever the mode token says."""
    monkeypatch.setitem(_ROUTES, "stratified", (anti_degeneracy, False, _ROUTES["stratified"][2]))
    sigma, n_tile = _masked_sigma(), 3
    counts = []
    original = stratified_ls.gauss_newton_covariance

    def spy(*args, **kwargs):
        counts.append(kwargs["n_params"])
        return original(*args, **kwargs)

    monkeypatch.setattr(stratified_ls, "gauss_newton_covariance", spy)

    result = _fit(monkeypatch, "stratified", sigma, n_tile)

    assert result.reduced_chi_squared * (
        _observed_rows(sigma, n_tile) - counts[-1]
    ) == pytest.approx(result.chi_squared, rel=1e-12)


# --- The row count: same value in blocks, computed once ------------------------


def _count_with_full_sorts(phi, t1, t2, sigma):
    """Reference: index the grid with ``np.unique(..., return_inverse=True)``."""
    axes = (t1, t2) if sigma.ndim == 2 else (phi, t1, t2)
    values = sigma[tuple(np.unique(axis, return_inverse=True)[1] for axis in axes)]
    observed = np.abs(t1 - t2) > 1e-15
    return int(np.count_nonzero(observed & np.isfinite(values) & (values > 1e-10)))


@pytest.mark.parametrize("block_rows", [1, 7, 64, 10_000])
@pytest.mark.parametrize("sigma_ndim", [2, 3])
def test_row_count_in_blocks_is_identical(monkeypatch, block_rows, sigma_ndim):
    monkeypatch.setattr(data_prep, "COUNT_BLOCK_ROWS", block_rows)
    rng = np.random.default_rng(5)
    # Unsorted rows with repeats; some grid values first appear in a late block.
    phi, t1, t2 = (
        rng.permutation(rng.choice(axis, 500))
        for axis in (np.array([50.0, -10.0, 120.0]), np.arange(6.0), np.arange(6.0))
    )
    t1[-1], phi[-1] = 99.0, -170.0
    shape = [np.unique(a).size for a in (phi, t1, t2)]
    sigma = rng.choice([1.0, 1e-12, 0.0, np.inf, np.nan], size=shape[-sigma_ndim:])
    data = types.SimpleNamespace(phi_flat=phi, t1_flat=t1, t2_flat=t2, sigma=sigma)

    assert stratified_ls._n_contributing_rows(data) == _count_with_full_sorts(phi, t1, t2, sigma)
    # Without phi_flat the rows are the sigma cells in order; one value is shared.
    flat = rng.choice([1.0, 0.0], size=t1.size)
    rows = types.SimpleNamespace(t1_flat=t1, t2_flat=t2, sigma=flat)
    assert stratified_ls._n_contributing_rows(rows) == np.count_nonzero((t1 != t2) & (flat > 0))
    rows.sigma = 1.0
    assert stratified_ls._n_contributing_rows(rows) == np.count_nonzero(t1 != t2)
    assert data_prep.count_residual_rows(t1, t2, flat, diagonal_tol=1e-15) == np.count_nonzero(
        t1 != t2
    )


def test_row_count_maps_unsorted_angles_to_sorted_sigma_slabs():
    """Sigma slabs are in sorted-angle order; the rows are not, and repeat unevenly."""
    t = np.arange(3.0)
    t1, t2 = (a.ravel() for a in np.meshgrid(t, t, indexing="ij"))
    phi = np.concatenate([np.full(9, 50.0), np.full(9, 50.0), np.full(9, 10.0)])
    sigma = np.ones((2, 3, 3))  # slab 0 is 10 deg, slab 1 is 50 deg
    sigma[0, 0, 1:] = 0.0  # 10 deg: 2 of its 6 off-diagonal cells masked
    data = types.SimpleNamespace(
        phi_flat=phi, t1_flat=np.tile(t1, 3), t2_flat=np.tile(t2, 3), sigma=sigma
    )
    assert stratified_ls._n_contributing_rows(data) == 2 * 6 + 4


@pytest.mark.parametrize("route", ["stratified", "whitened"])
def test_the_row_count_is_computed_once_per_fit(monkeypatch, route):
    calls = []
    original = stratified_ls._n_contributing_rows

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(stratified_ls, "_n_contributing_rows", spy)
    monkeypatch.setattr(wrapper_stratified_route, "_n_contributing_rows", spy)

    _fit(monkeypatch, route, _masked_sigma(), n_tile=3)

    assert len(calls) == 1
