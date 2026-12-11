"""A zero-weight pixel is not an observation; a rank-deficient fit is not measured.

Covers the large-data host covariance, the CMA-ES warm-start skip, the
single-angle CMA-ES search (#86) and the sequential per-angle aggregate.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from tests.optimization._heterodyne_fixtures import (
    _config_dict,
    make_synthetic_two_component,
)
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import fit_nlsq, heterodyne_adapter, heterodyne_core
from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as stratified
from xpcsjax.optimization.nlsq.covariance import (
    gauss_newton_covariance,
    rank_deficient_covariance,
)
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_results import NLSQResult

_N_T = 12
# 10 observed pixels (5 symmetric pairs), fewer than the 14 or 16 parameters.
_FEW_PAIRS = [(1, 2), (2, 4), (3, 7), (5, 9), (6, 11)]


def _pair_weights(n_t, pairs):
    w = np.zeros((n_t, n_t))
    for i, j in pairs:
        w[i, j] = w[j, i] = 1.0
    return w


def _noisy(c2, seed=1):
    noise = np.random.default_rng(seed).normal(0, 2e-3, np.shape(c2))
    return np.asarray(c2) + (noise + np.swapaxes(noise, -1, -2)) / 2


# --- large-data host covariance -------------------------------------------------


def _fit_with_host_jacobian(monkeypatch, dependencies):
    """Stratified fit whose host Jacobian has the given exact column dependencies."""
    adapter_fit = heterodyne_adapter.NLSQAdapter.fit
    seen = {}

    def without_covariance(self, *args, **kwargs):
        result = adapter_fit(self, *args, **kwargs)
        result.covariance = None
        seen["names"] = list(self._parameter_names)
        return result

    def jacobian(residual_fn, popt):
        names = seen["names"]
        rows = np.asarray(residual_fn(popt)).size
        # Seed 20: plain inversion of these matrices yields a positive diagonal.
        J = np.random.default_rng(20).normal(size=(rows, popt.size))
        for target, sources in dependencies:
            J[:, names.index(target)] = sum(c * J[:, names.index(s)] for s, c in sources)
        seen["J"], seen["r"] = J, np.asarray(residual_fn(popt))
        return J

    monkeypatch.setattr(heterodyne_adapter.NLSQAdapter, "fit", without_covariance)
    monkeypatch.setattr(stratified, "_chunked_jacfwd_dense", jacobian)
    # several row blocks in the rank check, as at >= 1M points
    monkeypatch.setattr("xpcsjax.optimization.nlsq.covariance._QR_BLOCK_ROWS", 50)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=_N_T)
    config = NLSQConfig.from_dict({"analysis_mode": "two_component", "loss": "linear"})
    result = stratified.fit_heterodyne_stratified_least_squares(
        model=model, c2=_noisy(c2), phi=phi, config=config, weights=None, shuffle=False
    )
    return result, seen


@pytest.mark.parametrize(
    ("dependencies", "involved"),
    [
        (
            [("f2", [("f0", 3.0)]), ("f3", [("alpha_ref", 1.0), ("D0_ref", 0.7)])],
            {"f0", "f2", "f3", "alpha_ref", "D0_ref"},
        ),
        ([("f3", [("alpha_ref", 1.0), ("D0_ref", 0.7)])], {"f3", "alpha_ref", "D0_ref"}),
    ],
    ids=["beyond-the-pair", "not-the-pair"],
)
def test_host_covariance_is_unknown_only_for_the_null_space(
    monkeypatch, caplog, dependencies, involved
):
    with caplog.at_level("WARNING"):
        result, seen = _fit_with_host_jacobian(monkeypatch, dependencies)

    unknown = {n for n, u in zip(seen["names"], result.uncertainties, strict=True) if np.isnan(u)}
    assert unknown == involved
    assert not result.nlsq_diagnostics.get("covariance_is_placeholder")
    message = next(r.getMessage() for r in caplog.records if "null space" in r.getMessage())
    assert all(name in message for name in involved)


def test_host_covariance_keeps_the_other_parameters_for_the_pair(monkeypatch):
    result, seen = _fit_with_host_jacobian(monkeypatch, [("f2", [("f0", 3.0)])])

    names, J, r = seen["names"], seen["J"], seen["r"]
    reduced = np.delete(J, names.index("f2"), axis=1)
    s2 = np.sum(r**2) / (r.size - len(names))
    expected = np.sqrt(np.diag(np.linalg.inv(reduced.T @ reduced)) * s2)
    reduced_names = [n for n in names if n != "f2"]
    for name, sigma in zip(reduced_names, expected, strict=True):
        if name != "f0":
            np.testing.assert_allclose(result.uncertainties[names.index(name)], sigma)
    # The pair's own entries are the pseudo-inverse's, not a plain inversion's.
    pinv = rank_deficient_covariance(
        J,
        cost=0.5 * np.sum(r**2),
        n_data=r.size,
        pair=(names.index("f0"), names.index("f2")),
    )
    np.testing.assert_allclose(result.uncertainties, np.sqrt(np.diag(pinv)))
    assert not result.nlsq_diagnostics.get("covariance_is_placeholder")


def test_rank_checked_covariance_uses_observed_rows_and_the_robust_scale():
    rng = np.random.default_rng(0)
    J = rng.normal(size=(400, 5))
    J[:, 3] = 3.0 * J[:, 1]
    f = rng.normal(size=400)
    J[100:] = 0.0  # zero-weight rows stay in the residual
    f[100:] = 0.0

    cov = gauss_newton_covariance(
        f, J, n_valid=100, n_params=5, loss="soft_l1", check_rank=True, pair=(1, 3)
    )

    # soft_l1 by hand: rows scale by (1 + f^2)^-0.75, cost is sum 2 (sqrt(1 + f^2) - 1)
    reduced = np.delete(J * ((1 + f**2) ** -0.75)[:, None], 3, axis=1)
    s2 = np.sum(2 * (np.sqrt(1 + f**2) - 1)) / (100 - 5)
    expected = np.diag(np.linalg.inv(reduced.T @ reduced)) * s2
    # parameters 0, 2, 4 are columns 0, 2, 3 once column 3 is removed
    np.testing.assert_allclose(np.diag(cov)[[0, 2, 4]], expected[[0, 2, 3]])


# --- CMA-ES warm-start skip counts observations ---------------------------------


@pytest.mark.parametrize(
    ("mode", "n_phi"),
    [(None, 1), ("averaged", 1), ("constant", 1), (None, 2)],
    ids=["individual", "averaged", "constant", "two-angles"],
)
def test_joint_skip_decision_counts_observed_pixels(monkeypatch, tmp_path, mode, n_phi):
    # constant mode needs 100 finite samples for its quantile estimate
    n_t = 14 if mode == "constant" else _N_T
    _, c2, phi = make_synthetic_two_component(n_phi=n_phi, n_t=n_t)
    config = _config_dict(n_phi, n_t)
    config["optimization"]["nlsq"].update(
        enable_cmaes=True,
        cmaes_max_iterations=2,
        cmaes_max_restarts=0,
        cmaes_population_size=8,
        cmaes_restart_strategy="none",
    )
    if mode:
        config["optimization"]["nlsq"]["per_angle_mode"] = mode
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    decide = heterodyne_core._warmstart_auto_skip_decision
    decisions = []

    def spy(config, kind, ssr, n_data, *args, **kwargs):
        skip, reduced = decide(config, kind, ssr, n_data, *args, **kwargs)
        decisions.append((n_data, skip))
        return skip, reduced

    monkeypatch.setattr(heterodyne_core, "_warmstart_auto_skip_decision", spy)

    result = fit_nlsq(
        {
            "c2_exp": _noisy(c2),
            "phi_angles_list": phi,
            "weights": np.stack([_pair_weights(n_t, _FEW_PAIRS)] * n_phi),
        },
        ConfigManager(str(path)),
    )

    observed = 2 * len(_FEW_PAIRS) * n_phi
    n_data, skip = decisions[0]
    assert len(decisions) == 1 and n_data == observed
    if n_phi == 1:  # fewer observations than parameters
        assert skip is False
        # the search ran, and its result still has no measured uncertainty
        assert result.nlsq_diagnostics["covariance_is_placeholder"] is True


def _stub_local_solve(model, monkeypatch, *, success=True):
    def solve(_self, jax_residual_fn, initial_params, n_data, **_kwargs):
        return NLSQResult(
            parameters=np.asarray(initial_params),
            parameter_names=list(model.param_manager.varying_names),
            success=success,
            message="stub",
            final_cost=5e-11,
        )

    monkeypatch.setattr(heterodyne_core.NLSQAdapter, "fit_jax", solve)


def test_single_angle_fit_without_dof_runs_cmaes(monkeypatch):
    # 12 fitted pixels, 14 parameters, and a finite reduced chi-squared
    model, c2, phi = make_synthetic_two_component(n_phi=1, n_t=5)
    _stub_local_solve(model, monkeypatch)
    searched = []

    def search(p0, **_kwargs):
        searched.append(1)
        return SimpleNamespace(parameters=p0, success=False)

    monkeypatch.setattr(heterodyne_core, "fit_with_cmaes", search)

    heterodyne_core._fit_cmaes(model, _noisy(c2[0]), float(phi[0]), NLSQConfig(), None)

    assert searched == [1]


# --- #86: single-angle search uses the fitted pixels ----------------------------


class _StopError(Exception):
    pass


def test_single_angle_search_minimises_the_local_residual(monkeypatch):
    model, c2, phi = make_synthetic_two_component(n_phi=1, n_t=8)
    data = _noisy(c2[0])
    data[0, -1] = data[-1, 0] = np.nan  # frame 0 is never fitted
    weights = 1.0 - _pair_weights(8, [(2, 5)])
    captured = {}

    def search(**kwargs):
        captured.update(kwargs)
        raise _StopError

    monkeypatch.setattr(heterodyne_core, "fit_with_cmaes", search)
    config = NLSQConfig(enable_cmaes=True, cmaes_warmstart_auto_skip=False)

    with pytest.raises(_StopError):
        heterodyne_core._fit_cmaes(model, data, float(phi[0]), config, weights)

    contrast, offset = model.scaling.get_for_angle(0)
    local = heterodyne_core._make_numpy_residual_fn(
        model, data, float(phi[0]), weights, contrast, offset
    )
    searched = captured["model_func"](captured["xdata"], *captured["p0"])
    np.testing.assert_allclose(searched, local(captured["p0"]))
    assert captured["sigma"] is None
    np.testing.assert_array_equal(captured["ydata"], np.zeros(np.size(searched)))
    assert captured["xdata"].size == np.size(searched)


@pytest.mark.parametrize(
    ("n_t", "n_observed", "searched_variance"),
    [(_N_T, 60, 1.0), (_N_T, 10, 1.0), (5, None, 1.0), (_N_T, 60, np.inf)],
    ids=["some-dof", "no-dof", "no-dof-unmasked", "search-infinite"],
)
def test_cmaes_winner_covariance_counts_observations(
    monkeypatch, n_t, n_observed, searched_variance
):
    model, c2, phi = make_synthetic_two_component(n_phi=1, n_t=n_t)
    p = model.param_manager.n_varying
    n_rows = (n_t - 1) * (n_t - 2)
    weights = None
    if n_observed is not None:
        pairs = [(i, j) for i in range(1, n_t) for j in range(i + 1, n_t)]
        weights = _pair_weights(n_t, pairs[: n_observed // 2])
    _stub_local_solve(model, monkeypatch, success=False)
    monkeypatch.setattr(heterodyne_core, "NLSQWrapper", None)

    def search(p0, **_kwargs):
        return SimpleNamespace(
            parameters=p0,
            success=True,
            covariance=np.diag(np.full(p, searched_variance)),
            diagnostics={},
            message="ok",
        )

    monkeypatch.setattr(heterodyne_core, "fit_with_cmaes", search)

    result = heterodyne_core._fit_cmaes(model, _noisy(c2[0]), float(phi[0]), NLSQConfig(), weights)

    assert result.metadata["cmaes_winner"] == "cmaes"
    if n_observed == 60 and np.isfinite(searched_variance):
        np.testing.assert_allclose(result.covariance, np.eye(p) * (n_rows - p) / (n_observed - p))
    else:
        assert np.all(np.isnan(result.covariance))
        assert result.metadata["covariance_is_placeholder"] is True


@pytest.mark.parametrize("zero_weight", [False, True], ids=["unweighted", "zero-weight"])
def test_single_angle_search_rejects_non_finite_fitted_pixels(monkeypatch, zero_weight):
    model, c2, phi = make_synthetic_two_component(n_phi=1, n_t=_N_T)
    data = _noisy(c2[0])
    data[2, 5] = data[5, 2] = np.nan
    weights = 1.0 - _pair_weights(_N_T, [(2, 5)]) if zero_weight else None
    _stub_local_solve(model, monkeypatch, success=False)
    monkeypatch.setattr(heterodyne_core, "NLSQWrapper", None)

    def search(**_kwargs):
        raise AssertionError("the search must not run")

    monkeypatch.setattr(heterodyne_core, "fit_with_cmaes", search)

    with pytest.raises(ValueError, match="infs or NaNs"):
        heterodyne_core._fit_cmaes(model, data, float(phi[0]), NLSQConfig(), weights)


# --- sequential aggregate -------------------------------------------------------


@pytest.mark.parametrize("second", [None, np.nan, 1.0], ids=["absent", "not-finite", "present"])
def test_aggregate_is_unknown_only_when_an_angle_lacks_covariance(second):
    model, c2, phi = make_synthetic_two_component(n_phi=2, n_t=_N_T)
    p = model.param_manager.n_varying
    solves = [
        NLSQResult(
            parameters=np.asarray(model.param_manager.get_initial_values()),
            parameter_names=list(model.param_manager.varying_names),
            success=True,
            message="ok",
            covariance=cov,
            final_cost=0.5,
        )
        for cov in (np.eye(p), None if second is None else np.eye(p) * second)
    ]

    result = heterodyne_core._aggregate_individual_results(solves, model, phi, c2, 0.0)

    physics = result.uncertainties[4:]  # [2 contrasts | 2 offsets | physics]
    physics = physics[model.param_manager.varying_indices]
    if second == 1.0:
        assert np.all(np.isfinite(physics))
        assert not result.nlsq_diagnostics.get("covariance_is_placeholder")
    else:
        assert np.all(np.isnan(physics))
        assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
