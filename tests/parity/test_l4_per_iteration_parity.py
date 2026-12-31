import numpy as np

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_multi_phi

# ---------------------------------------------------------------------------
# Homodyne (laminar_flow) — Task 3.
#
# The hard safety property: wiring the per-iteration L4 monitor into the live
# laminar_flow solve must leave the result BIT-IDENTICAL. The monitor is
# strictly observational.
#
# The load-bearing, dependency-free guard is ``test_homodyne_l4_is_diagnostic_only``
# below — it runs unconditionally and asserts monitor-ON == monitor-OFF (bit-
# identical popt + chi2), the observational property.
# ---------------------------------------------------------------------------


def _homodyne_gradient_monitor_block(result):
    """Pull the L4 ``gradient_monitor`` block from a homodyne result.

    The block lives under ``nlsq_diagnostics`` (the same key heterodyne uses).
    """
    diag = getattr(result, "nlsq_diagnostics", None)
    assert diag is not None, "homodyne result carries no nlsq_diagnostics"
    assert "gradient_monitor" in diag, "no gradient_monitor block in nlsq_diagnostics"
    return diag["gradient_monitor"]


def _homodyne_result_params(result):
    for attr in ("parameters", "popt", "x"):
        if hasattr(result, attr):
            return np.asarray(getattr(result, attr), dtype=np.float64)
    raise AttributeError("no parameter attribute on result")


def _homodyne_result_chi2(result):
    for attr in ("chi_squared", "chi2", "final_cost", "cost"):
        if hasattr(result, attr):
            return getattr(result, attr)
    raise AttributeError("no chi-squared attribute on result")


def test_homodyne_l4_is_diagnostic_only():
    """Monitoring ON vs OFF must produce bit-identical popt and chi2."""
    from tests.optimization.test_l4_callback_observational import _build_laminar_fit

    fit_nlsq, data, cfg_on = _build_laminar_fit()
    # The in-memory laminar route runs only Layer 4, so its own gate is the one difference.
    cfg_on.config["optimization"]["nlsq"]["anti_degeneracy"]["gradient_monitoring"] = {
        "enable": True
    }

    _, data_off, cfg_off = _build_laminar_fit()
    cfg_off.config["optimization"]["nlsq"]["anti_degeneracy"]["gradient_monitoring"] = {
        "enable": False
    }

    r_on = fit_nlsq(data, cfg_on)
    r_off = fit_nlsq(data_off, cfg_off)

    assert "gradient_monitor" in r_on.nlsq_diagnostics
    assert "gradient_monitor" not in (r_off.nlsq_diagnostics or {})
    assert np.array_equal(_homodyne_result_params(r_on), _homodyne_result_params(r_off))
    assert _homodyne_result_chi2(r_on) == _homodyne_result_chi2(r_off)
    # Covariance (pcov) bit-identity is part of the same hard gate as popt + chi2.
    cov_on = getattr(r_on, "covariance", None)
    cov_off = getattr(r_off, "covariance", None)
    if cov_on is not None and cov_off is not None:
        assert np.array_equal(np.asarray(cov_on), np.asarray(cov_off), equal_nan=True)


def test_homodyne_l4_is_per_iteration_block():
    """The laminar result's gradient_monitor block must carry the canonical
    keys, and when per-iteration it must have recorded >= 2 observations."""
    from tests.optimization.test_l4_callback_observational import _build_laminar_fit

    fit_nlsq, data, cfg = _build_laminar_fit()
    cfg.config["optimization"]["nlsq"]["anti_degeneracy"]["gradient_monitoring"] = {"enable": True}

    res = fit_nlsq(data, cfg)
    gm = _homodyne_gradient_monitor_block(res)
    assert "collapse_detected" in gm and "max_gradient_ratio" in gm
    # The laminar STANDARD curve_fit path wires the per-iteration callback
    # explicitly (Phase-0 seam), so the live mechanism MUST be
    # per_iteration_gradient_ratio. Strict assertion catches a silent regression
    # to the post-solve covariance-condition fallback.
    assert gm["mechanism"] == "per_iteration_gradient_ratio"
    assert gm["n_observations"] >= 2


def test_heterodyne_l4_is_per_iteration_block():
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "averaged",
            "enable_gradient_monitoring": True,
        }
    )
    res = fit_nlsq_multi_phi(model, c2, phi, cfg, weights=None)
    gm = res.nlsq_diagnostics["gradient_monitor"]
    assert "collapse_detected" in gm and "max_gradient_ratio" in gm
    # Production wires the per-iteration callback explicitly on the heterodyne
    # joint-fit path, so the live mechanism MUST be per_iteration_gradient_ratio
    # (empirically n_observations ~= 782 for this fixture). Asserting strictly
    # here means a future regression that silently degrades the joint-fit path to
    # the post-solve covariance-condition fallback fails CI instead of passing
    # vacuously through a permissive `mechanism in (...)` check.
    assert gm["mechanism"] == "per_iteration_gradient_ratio"
    assert gm["n_observations"] >= 2


def test_heterodyne_l4_is_diagnostic_only():
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    on = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "averaged",
            "enable_gradient_monitoring": True,
        }
    )
    off = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "averaged",
            "enable_gradient_monitoring": False,
        }
    )
    r_on = fit_nlsq_multi_phi(model, c2, phi, on, weights=None)
    r_off = fit_nlsq_multi_phi(model, c2, phi, off, weights=None)
    assert np.array_equal(np.asarray(r_on.parameters), np.asarray(r_off.parameters))
    assert r_on.chi_squared == r_off.chi_squared
    # Covariance (pcov) bit-identity is part of the same hard gate as popt + chi2.
    # The fixture is seeded off the fraction model's singular point (see _F1 in
    # tests/optimization/_heterodyne_fixtures.py), so both branches must carry
    # a REAL covariance — a NaN placeholder on either side is a failure here,
    # not a parity pass.
    assert r_on.nlsq_diagnostics["covariance_is_placeholder"] is False
    assert r_off.nlsq_diagnostics["covariance_is_placeholder"] is False
    assert np.array_equal(np.asarray(r_on.covariance), np.asarray(r_off.covariance), equal_nan=True)


# ---------------------------------------------------------------------------
# Task 4 additions: cross-mode block-key parity + fallback coverage
# ---------------------------------------------------------------------------

_EXPECTED_GM_KEYS = {
    "collapse_detected",
    "trigger_count",
    "min_gradient_ratio",
    "max_gradient_ratio",
    "n_observations",
    "ratio_threshold",
    "consecutive_triggers",
    "mechanism",
}


def test_both_modes_emit_same_l4_block_keys():
    """Heterodyne AND laminar_flow must emit the SAME canonical gradient_monitor
    key set — L4 is a shared mechanism, so the block contract is mode-agnostic.

    Heterodyne side locks to the canonical keys; the laminar side is fitted with
    monitoring enabled and its block-key set is asserted EQUAL to the heterodyne
    block's, so a future divergence in either result builder fails CI.
    """
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    het = fit_nlsq_multi_phi(
        model,
        c2,
        phi,
        NLSQConfig.from_dict(
            {
                "analysis_mode": "two_component",
                "per_angle_mode": "averaged",
                "enable_gradient_monitoring": True,
            }
        ),
        weights=None,
    )
    het_keys = set(het.nlsq_diagnostics["gradient_monitor"])
    assert het_keys >= _EXPECTED_GM_KEYS

    # Laminar counterpart: same shared L4 block, asserted to carry the SAME keys.
    from tests.optimization.test_l4_callback_observational import _build_laminar_fit

    fit_nlsq, data, cfg = _build_laminar_fit()
    cfg.config["optimization"]["nlsq"]["anti_degeneracy"]["gradient_monitoring"] = {"enable": True}
    lam = fit_nlsq(data, cfg)
    lam_keys = set(lam.nlsq_diagnostics["gradient_monitor"])
    assert lam_keys == het_keys


def test_l4_fallback_block_when_no_observations():
    """An empty monitor (callback never fired) must produce mechanism='post_solve_fallback'."""
    from xpcsjax.optimization.nlsq.gradient_monitor import (
        GradientCollapseMonitor,
        GradientMonitorConfig,
        gradient_monitor_diagnostics,
    )

    mon = GradientCollapseMonitor(
        GradientMonitorConfig(), physical_indices=[0], per_angle_indices=[1]
    )
    block = gradient_monitor_diagnostics(mon)  # empty history
    assert block["mechanism"] == "post_solve_fallback"
    assert "collapse_detected" in block
    assert "max_gradient_ratio" in block
