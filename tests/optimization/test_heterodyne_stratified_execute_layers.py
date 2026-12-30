"""Phase 3 (steps 8-10): gated L2/L3 numeric execution on the heterodyne
stratified-LS path.

These tests pin the ``execute_layers`` contract:

* **Flag OFF (default)** — the stratified-LS solve is the single baseline solve;
  ``hierarchical_active`` / ``regularization_active`` stay ``False`` (the inert
  gate, byte-identical to pre-Phase-3 behavior).
* **Flag ON + ``enable_hierarchical``** — the L2 hierarchical solver runs on the
  inline canonical scaling-first ``[scaling | physics]`` residual (individual),
  and the result is accepted only under the keep-better guard (data-only SSR
  never worse than the baseline by more than ``tol``).
* **Flag ON + ``regularization_mode != "none"``** — L3 is configured; the
  reported ``chi_squared`` stays the *data-only* SSR (penalty rows never leak
  into the objective).
* **Keep-better rejection** — a worse L2 candidate is discarded and the baseline
  single-solve is returned, marked ``attempted_but_rejected``.

All fits use tiny synthetic data and call the driver directly (bypassing the
1M-point dispatch gate), so they run in well under a second each.
"""

from __future__ import annotations

import dataclasses
import sys

import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from tests.optimization._loss_spy import configured_cost_of, record_nlsq_calls
from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as _hsl
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_core import _resolve_effective_mode
from xpcsjax.optimization.nlsq.heterodyne_stratified_ls import (
    fit_heterodyne_stratified_least_squares,
)
from xpcsjax.optimization.nlsq.hierarchical import HierarchicalConfig, HierarchicalOptimizer


def _fit(model, c2, phi, cfg):
    return fit_heterodyne_stratified_least_squares(
        model=model, c2=c2, phi=phi, config=cfg, weights=None, shuffle=False
    )


def _baseline_and_cost(model, c2, phi, cfg):
    """Flag-off fit plus ``cost(parameters, loss)`` of its data-only residual.

    The replayed residual is checked against the published plain SSR, so the cost is of the data
    rows only (no penalty rows, no weights).
    """
    with record_nlsq_calls() as calls:
        baseline = _fit(model, c2, phi, cfg)
    cost = configured_cost_of(calls)
    assert cost(baseline.parameters, "linear") == pytest.approx(baseline.chi_squared, rel=1e-6)
    return baseline, cost


# ---------------------------------------------------------------------------
# Flag OFF — inert gate (regression net)
# ---------------------------------------------------------------------------


def test_execute_layers_off_individual_is_inert():
    """With ``execute_layers=False`` (default) the markers stay False."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": "individual"})
    assert _resolve_effective_mode(cfg, len(phi)) == "individual"
    res = _fit(model, c2, phi, cfg)
    assert res.nlsq_diagnostics["hierarchical_active"] is False
    assert res.nlsq_diagnostics["regularization_active"] is False
    assert np.isfinite(res.chi_squared)


# ---------------------------------------------------------------------------
# Flag ON — L2 executes (individual)
# ---------------------------------------------------------------------------


def test_execute_layers_on_individual_runs_hierarchical():
    """Flag ON + ``enable_hierarchical`` runs L2 on individual mode."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "execute_layers": True,
            "enable_hierarchical": True,
            "hierarchical_max_outer_iterations": 3,
        }
    )
    res = _fit(model, c2, phi, cfg)
    assert res.nlsq_diagnostics["hierarchical_active"] is True
    assert np.isfinite(res.chi_squared)
    n_physics = int(model.param_manager.n_varying)
    assert len(res.parameters) == n_physics + 2 * len(phi)


def test_execute_layers_l2_with_duplicate_phi_uses_deduplicated_count():
    """Debug-audit fix: the L2/L3 escape must index the joint
    ``[scaling | physics]`` vector using the DEDUPLICATED angle count, not
    the raw (duplicate-inclusive) ``len(phi)``. A duplicate phi value used
    to risk over-slicing past the scaling-block length."""
    model, c2, phi = make_synthetic_two_component(n_phi=4, n_t=20)
    phi = phi.copy()
    phi[-1] = phi[0]  # raw n_phi=4, deduplicated n_phi=3
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "execute_layers": True,
            "enable_hierarchical": True,
            "hierarchical_max_outer_iterations": 2,
        }
    )
    res = _fit(model, c2, phi, cfg)
    assert res.nlsq_diagnostics["hierarchical_active"] is True
    assert np.isfinite(res.chi_squared)


def test_execute_layers_honors_hierarchical_budget():
    """The L2 branch honors the config outer-iteration budget (review Fix 2/3)."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "execute_layers": True,
            "enable_hierarchical": True,
            "hierarchical_max_outer_iterations": 2,
        }
    )
    res = _fit(model, c2, phi, cfg)
    diag = res.nlsq_diagnostics
    assert diag["hierarchical_active"] is True
    # Provenance keys surfaced; outer iterations bounded by the configured budget.
    assert diag["execute_layers_kind"] == "L2_hierarchical"
    assert 0 <= int(diag["execute_layers_n_outer"]) <= 2
    assert "execute_layers_converged" in diag


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_execute_layers_keep_better_never_worse(loss):
    """The accepted L2 result is never worse than baseline beyond tol, in the configured loss."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    base_cfg = NLSQConfig.from_dict(
        {"analysis_mode": "two_component", "per_angle_mode": "individual", "loss": loss}
    )
    on_cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "loss": loss,
            "execute_layers": True,
            "enable_hierarchical": True,
            "hierarchical_max_outer_iterations": 3,
        }
    )
    baseline, cost = _baseline_and_cost(model, c2, phi, base_cfg)
    res_on = _fit(model, c2, phi, on_cfg)
    # the L2 candidate ran and was kept (otherwise the comparison below is baseline vs itself)
    assert res_on.nlsq_diagnostics["hierarchical_active"] is True
    assert cost(res_on.parameters, loss) <= cost(baseline.parameters, loss) * (1.0 + 1e-3)


# ---------------------------------------------------------------------------
# Flag ON — L3 objective separation
# ---------------------------------------------------------------------------


def test_execute_layers_l3_objective_separation():
    """L3 active → ``regularization_active`` True, penalty never in chi_squared."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "execute_layers": True,
            "enable_hierarchical": True,
            "regularization_mode": "adaptive",
            "group_variance_lambda": 0.01,
            "hierarchical_max_outer_iterations": 3,
        }
    )
    res = _fit(model, c2, phi, cfg)
    assert res.nlsq_diagnostics["regularization_active"] is True
    # chi2_per_angle sums to the reported (data-only) chi_squared — penalty rows
    # must not contaminate the objective.
    chi2_pa = np.asarray(res.nlsq_diagnostics["chi2_per_angle"], dtype=np.float64)
    assert np.isclose(chi2_pa.sum(), res.chi_squared, rtol=1e-6, atol=1e-9)


# ---------------------------------------------------------------------------
# Flag ON — L3-only (L2 disabled) on individual: row-append re-solve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_execute_layers_l3_only_individual_row_append(loss):
    """L3 configured but L2 disabled (individual) runs a row-append re-solve.

    ``regularization_active`` flips True; the keep-better guard ensures the
    data-only cost in the configured loss is never worse than baseline; ``hierarchical_active`` stays
    False (L2 was not enabled); the reported chi^2 is data-only (penalty rows
    never contaminate it).
    """
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    base = NLSQConfig.from_dict(
        {"analysis_mode": "two_component", "per_angle_mode": "individual", "loss": loss}
    )
    on = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "loss": loss,
            "execute_layers": True,
            "enable_hierarchical": False,
            "regularization_mode": "adaptive",
            "group_variance_lambda": 0.01,
        }
    )
    baseline, cost = _baseline_and_cost(model, c2, phi, base)
    res = _fit(model, c2, phi, on)
    assert res.nlsq_diagnostics["regularization_active"] is True
    assert res.nlsq_diagnostics["hierarchical_active"] is False
    assert cost(res.parameters, loss) <= cost(baseline.parameters, loss) * (1.0 + 1e-3)
    chi2_pa = np.asarray(res.nlsq_diagnostics["chi2_per_angle"], dtype=np.float64)
    assert np.isclose(chi2_pa.sum(), res.chi_squared, rtol=1e-6, atol=1e-9)


# ---------------------------------------------------------------------------
# Flag ON — averaged mode: L3 flag only, no L2, no numeric change
# ---------------------------------------------------------------------------


def test_execute_layers_averaged_l3_is_flag_only():
    """Averaged L3 penalty is degenerate-zero: flag flips, numerics unchanged."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    off = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": "averaged"})
    on = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "averaged",
            "execute_layers": True,
            "regularization_mode": "adaptive",
        }
    )
    res_off = _fit(model, c2, phi, off)
    res_on = _fit(model, c2, phi, on)
    assert res_on.nlsq_diagnostics["regularization_active"] is True
    # averaged has no per-angle DoF → L2 must not fire
    assert res_on.nlsq_diagnostics["hierarchical_active"] is False
    # degenerate-zero penalty → identical solution
    np.testing.assert_allclose(res_on.parameters, res_off.parameters, rtol=1e-8, atol=1e-10)
    assert np.isclose(res_on.chi_squared, res_off.chi_squared, rtol=1e-8)


# ---------------------------------------------------------------------------
# Flag ON — keep-better rejection (monkeypatch a deliberately-bad candidate)
# ---------------------------------------------------------------------------


def test_execute_layers_rejected_keeps_baseline(monkeypatch):
    """A worse L2 candidate is discarded; the baseline solve is returned."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    base_cfg = NLSQConfig.from_dict(
        {"analysis_mode": "two_component", "per_angle_mode": "individual"}
    )
    on_cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "execute_layers": True,
            "enable_hierarchical": True,
            "hierarchical_max_outer_iterations": 2,
        }
    )
    baseline = _fit(model, c2, phi, base_cfg)

    # Force the L2 runner to return a wrecked per-angle scaling (a much worse SSR),
    # so the keep-better guard must reject it and fall back to the baseline solve.
    def _bad_runner(*, p0_start, n_physics, **_kwargs):
        bad = np.asarray(p0_start, dtype=np.float64).copy()
        bad[n_physics:] = bad[n_physics:] + 100.0  # inflate scaling tail -> huge SSR
        return {"popt": bad, "n_outer": 1, "success": True}

    monkeypatch.setattr(_hsl, "_run_hierarchical_layers", _bad_runner)

    res = _fit(model, c2, phi, on_cfg)
    # Baseline kept → markers honest (not executed), params match the baseline.
    assert res.nlsq_diagnostics["hierarchical_active"] is False
    assert res.nlsq_diagnostics.get("execute_layers_status") == "attempted_but_rejected"
    np.testing.assert_allclose(res.parameters, baseline.parameters, rtol=1e-6, atol=1e-8)


def test_execute_layers_exception_falls_back_to_baseline(monkeypatch):
    """A raising L2 runner is caught (best-effort): baseline is returned, honestly.

    Plan oracle 'Robust fallback: forced L2/L3 failure returns the baseline,
    marked honestly' — a layer failure must never break the fit.
    """
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    base_cfg = NLSQConfig.from_dict(
        {"analysis_mode": "two_component", "per_angle_mode": "individual"}
    )
    on_cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "execute_layers": True,
            "enable_hierarchical": True,
            "hierarchical_max_outer_iterations": 2,
        }
    )
    baseline = _fit(model, c2, phi, base_cfg)

    def _raising_runner(**_kwargs):
        raise RuntimeError("forced L2 failure for fallback test")

    monkeypatch.setattr(_hsl, "_run_hierarchical_layers", _raising_runner)

    res = _fit(model, c2, phi, on_cfg)  # must NOT raise
    assert res.nlsq_diagnostics["hierarchical_active"] is False
    assert res.nlsq_diagnostics.get("execute_layers_status") == "attempted_but_rejected"
    np.testing.assert_allclose(res.parameters, baseline.parameters, rtol=1e-6, atol=1e-8)


def test_execute_layers_l2_reports_real_covariance(monkeypatch):
    """An accepted L2 candidate must route through the host-jacfwd Gauss-Newton
    covariance at the L2 popt (``s² (JᵀJ)⁻¹``), not the identity placeholder
    that used to ship every uncertainty as exactly 1.0.

    The tiny synthetic fixture is degenerate at the L2 popt (``ref == sample``
    zeroes the fraction columns; the bounded solve rests on bounds), so a real
    ``J`` there is singular and correctly yields NaN — see the next test. Here
    the Jacobian is stubbed with a well-conditioned one to pin the WIRING:
    accepted L2 → recompute → finite, strictly positive uncertainties, no flag."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "execute_layers": True,
            "enable_hierarchical": True,
            "hierarchical_max_outer_iterations": 2,
        }
    )
    rng = np.random.default_rng(0)
    seen: dict[str, np.ndarray] = {}

    def _well_conditioned_jacobian(fn, x, *, col_block=4):
        n_out = int(np.asarray(fn(x)).shape[0])
        n_in = int(np.asarray(x).size)
        seen["x"] = np.asarray(x, dtype=np.float64).copy()
        return rng.normal(size=(n_out, n_in)) * (1.0 + np.arange(n_in))

    monkeypatch.setattr(_hsl, "_chunked_jacfwd_dense", _well_conditioned_jacobian)
    res = _fit(model, c2, phi, cfg)
    diag = res.nlsq_diagnostics
    assert diag["execute_layers_kind"] == "L2_hierarchical"
    assert not diag.get("covariance_is_placeholder", False)
    # Covariance evaluated at the L2 popt, not the baseline.
    np.testing.assert_allclose(seen["x"], np.asarray(res.parameters), rtol=0, atol=0)
    n = len(res.parameters)
    assert res.covariance.shape == (n, n)
    assert np.all(np.isfinite(res.covariance))
    assert not np.array_equal(res.covariance, np.eye(n))
    assert np.all(np.isfinite(res.uncertainties))
    assert np.all(res.uncertainties > 0), "pinv null-space would report 0.0 = infinite precision"
    assert not np.allclose(res.uncertainties, 1.0)


def test_execute_layers_l2_singular_jacobian_reports_nan_not_pinv(monkeypatch):
    """On the accepted-L2 branch a singular JᵀJ must NOT fall back to pinv (which
    reports null-space variance as exactly 0.0); it must report all-NaN and set
    ``covariance_is_placeholder`` so the builder emits NaN uncertainties."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "execute_layers": True,
            "enable_hierarchical": True,
            "hierarchical_max_outer_iterations": 2,
        }
    )

    def _zero_jacobian(fn, x, col_block=4):
        n_out = int(np.asarray(fn(x)).shape[0])
        return np.zeros((n_out, int(np.asarray(x).size)), dtype=np.float64)

    monkeypatch.setattr(_hsl, "_chunked_jacfwd_dense", _zero_jacobian)
    res = _fit(model, c2, phi, cfg)
    diag = res.nlsq_diagnostics
    assert diag["execute_layers_kind"] == "L2_hierarchical"
    assert diag["covariance_is_placeholder"] is True
    assert np.all(np.isnan(res.uncertainties))
    assert np.all(np.isnan(res.covariance))


def test_execute_layers_l3_only_singular_jacobian_reports_nan_not_pinv(monkeypatch):
    """The no-pinv rule applies to the L3-only recompute branch too: a singular
    JᵀJ at the accepted L3 popt yields all-NaN + ``covariance_is_placeholder``,
    never a pseudo-inverse with 0.0 null-space variance."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "execute_layers": True,
            "enable_hierarchical": False,
            "regularization_mode": "adaptive",
            "group_variance_lambda": 0.01,
        }
    )

    def _zero_jacobian(fn, x, col_block=4):
        n_out = int(np.asarray(fn(x)).shape[0])
        return np.zeros((n_out, int(np.asarray(x).size)), dtype=np.float64)

    monkeypatch.setattr(_hsl, "_chunked_jacfwd_dense", _zero_jacobian)
    res = _fit(model, c2, phi, cfg)
    diag = res.nlsq_diagnostics
    assert diag["regularization_active"] is True
    assert diag["hierarchical_active"] is False
    assert diag["covariance_is_placeholder"] is True
    assert np.all(np.isnan(res.uncertainties))


def test_execute_layers_covariance_recompute_skipped_over_memory_budget(monkeypatch):
    """When the dense Jacobian would exceed the memory budget the recompute is
    skipped up-front: all-NaN uncertainties, flag set, parameters untouched."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "execute_layers": True,
            "enable_hierarchical": False,
            "regularization_mode": "adaptive",
            "group_variance_lambda": 0.01,
        }
    )
    real_select = _hsl.select_nlsq_strategy

    def _tiny_budget(n_points, n_params):
        return dataclasses.replace(real_select(n_points, n_params), threshold_gb=0.0)

    monkeypatch.setattr(_hsl, "select_nlsq_strategy", _tiny_budget)

    def _must_not_run(fn, x, col_block=4):
        raise AssertionError("dense Jacobian recompute ran despite exceeding the budget")

    monkeypatch.setattr(_hsl, "_chunked_jacfwd_dense", _must_not_run)
    res = _fit(model, c2, phi, cfg)
    assert res.nlsq_diagnostics["covariance_is_placeholder"] is True
    assert np.all(np.isnan(res.uncertainties))
    assert np.all(np.isfinite(res.parameters))


@pytest.mark.parametrize(
    ("hierarchical", "expected"),
    [
        ({"physical_max_iterations": None, "per_angle_max_iterations": None}, (sys.maxsize,) * 2),
        ({}, (sys.maxsize,) * 2),
        ({"physical_max_iterations": 7, "per_angle_max_iterations": 3}, (7, 3)),
    ],
)
def test_layer2_limits_come_from_the_config(monkeypatch, hierarchical, expected):
    """C044 (2026-12-24): the stages stopped at a hard-coded 30/20 and 5 outer passes."""
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = NLSQConfig.from_dict(
        {
            "loss": "linear",
            "anti_degeneracy": {
                "per_angle_mode": "individual",
                "execute_layers": True,
                "hierarchical": {"enable": True, "max_outer_iterations": 12, **hierarchical},
            },
        }
    )
    seen = {}

    def _spy(*, p0_start, hier_cfg, **_kwargs):
        seen.update(hier_cfg)
        return {"popt": np.asarray(p0_start), "n_outer": 1, "success": True}

    monkeypatch.setattr(_hsl, "_run_hierarchical_layers", _spy)
    _fit(model, c2, phi, cfg)
    assert (seen["physical_max_iterations"], seen["per_angle_max_iterations"]) == expected
    assert seen["max_outer_iterations"] == 12


def test_layer2_stage_without_a_limit_terminates():
    """An unlimited stage runs past the old 30 iterations and still terminates."""
    scale = np.logspace(0, 3, 6)
    opt = HierarchicalOptimizer(
        HierarchicalConfig(
            physical_max_iterations=sys.maxsize, per_angle_max_iterations=sys.maxsize
        ),
        n_phi=1,
        n_physical=6,
    )

    def loss(x):
        z = scale * (x[2:] - 0.3)
        return float(np.sum(z**2) + 5.0 * np.sum(z[1:] * z[:-1]) ** 2 + np.sum(x[:2] ** 2))

    res = opt.fit(loss, None, np.full(8, 0.9), (np.full(8, -5.0), np.full(8, 5.0)))
    assert 30 < res.history[0]["stage1_iterations"] < 100_000
    assert res.fun < 1e-3
