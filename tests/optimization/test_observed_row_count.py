"""laminar_flow: reduced chi-squared and covariance count the observed rows (#93).

An observed row is off the diagonal with a finite sigma above ``1e-10``.
"""

import logging
import time
import types

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import (
    DT,
    TRUE_PHYSICAL_LAMINAR,
    L,
    Q,
    _config,
    _synthetic_data,
)
from xpcsjax.config import ConfigManager
from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened
from xpcsjax.optimization.nlsq.strategies import stratified_ls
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


def _fit(monkeypatch, route, sigma, n_tile):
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
    raw = _synthetic_data("laminar_flow", n_t=_N_T, n_phi=_N_PHI)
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
        config_override=_config("laminar_flow", extra_top={"optimization": {"nlsq": nlsq}})
    )
    truth = np.array([0.3, 1.0, *TRUE_PHYSICAL_LAMINAR.values()])
    width = 0.5 * np.abs(truth) + 1e-3
    result = run_stratified_ls_route(
        wrapper_module.NLSQWrapper(),
        stratified_data=stratified,
        data=raw,
        per_angle_scaling=True,
        analysis_mode=AnalysisMode.LAMINAR_FLOW,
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
        # With H = 2 I the hierarchical covariance is s^2 on the diagonal.
        monkeypatch.setattr(hs.jax, "hessian", lambda f: lambda p: 2.0 * hs.jnp.eye(p.size))

    result = _fit(monkeypatch, route, sigma, n_tile)

    assert result.reduced_chi_squared * (n_observed - _N_PARAMS) == pytest.approx(
        result.chi_squared, rel=1e-12
    )
    if route == "layer2":
        np.testing.assert_allclose(
            np.diag(result.covariance), result.reduced_chi_squared, rtol=1e-8
        )
    else:
        assert counts == [n_observed]


@pytest.mark.parametrize("route", list(_ROUTES))
def test_no_observed_degrees_of_freedom_reports_nothing(monkeypatch, route):
    sigma = np.zeros((_N_PHI, _N_T, _N_T))
    sigma[:, 0, 1:4] = 0.01  # 9 observed rows for 13 parameters

    result = _fit(monkeypatch, route, sigma, n_tile=1)

    assert np.isnan(result.reduced_chi_squared)
    assert result.quality_flag == "unknown"
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    assert np.all(np.isnan(result.covariance))
    assert np.all(np.isnan(result.uncertainties))


def test_static_fit_keeps_the_row_count():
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
