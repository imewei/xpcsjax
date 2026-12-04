"""Row-order invariance of heterodyne fits: permuting (phi, c2) rows must not change the fit."""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_engine_route import fit_two_component_via_engine

pytestmark = [pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian:UserWarning")]


def _data():
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    # Distinct per-angle contrast/offset so a mis-ordered frozen scaling changes the SSR.
    c2 = 1.0 + (c2 - 1.0) * np.array([1.0, 0.5, 1.5])[:, None, None]
    c2 = c2 + np.array([0.0, 0.03, 0.06])[:, None, None]
    return model, c2, phi


def test_engine_constant_mode_is_row_order_invariant() -> None:
    cfg = NLSQConfig(per_angle_mode="constant")
    model, c2, phi = _data()
    asc = fit_two_component_via_engine(model, c2, phi, cfg)
    model_r, _, _ = make_synthetic_two_component(n_phi=3, n_t=12)
    rev = fit_two_component_via_engine(model_r, c2[::-1].copy(), phi[::-1].copy(), cfg)
    np.testing.assert_allclose(rev.chi_squared, asc.chi_squared, rtol=1e-6)
    np.testing.assert_allclose(rev.parameters, asc.parameters, rtol=1e-4, atol=1e-8)
    d_a, d_r = asc.nlsq_diagnostics, rev.nlsq_diagnostics
    np.testing.assert_allclose(
        d_r["contrast_per_angle_fixed"], d_a["contrast_per_angle_fixed"][::-1], rtol=1e-12
    )
    np.testing.assert_allclose(d_r["chi2_per_angle"], d_a["chi2_per_angle"][::-1], rtol=1e-4)


def test_engine_averaged_quantile_diagnostics_follow_row_order() -> None:
    cfg = NLSQConfig(per_angle_mode="averaged")
    model, c2, phi = _data()
    asc = fit_two_component_via_engine(model, c2, phi, cfg)
    model_r, _, _ = make_synthetic_two_component(n_phi=3, n_t=12)
    rev = fit_two_component_via_engine(model_r, c2[::-1].copy(), phi[::-1].copy(), cfg)
    for key in ("contrast_per_angle_quantile", "offset_per_angle_quantile"):
        np.testing.assert_allclose(
            rev.nlsq_diagnostics[key], asc.nlsq_diagnostics[key][::-1], rtol=1e-12
        )


@pytest.mark.parametrize("mode", ["constant", "averaged", "individual"])
def test_stratified_ls_is_row_order_invariant(mode: str) -> None:
    from xpcsjax.optimization.nlsq.heterodyne_stratified_ls import (
        fit_heterodyne_stratified_least_squares,
    )

    model, c2, phi = _data()
    cfg = NLSQConfig(per_angle_mode=mode)

    def fit(m, c, p):
        return fit_heterodyne_stratified_least_squares(
            model=m, c2=c, phi=p, config=cfg, weights=None, target_chunk_size=200, shuffle=False
        )

    asc = fit(model, c2, phi)
    model_r, _, _ = make_synthetic_two_component(n_phi=3, n_t=12)
    rev = fit(model_r, c2[::-1].copy(), phi[::-1].copy())
    np.testing.assert_allclose(rev.chi_squared, asc.chi_squared, rtol=1e-4)
    n = len(phi)
    pa, pr = np.asarray(asc.parameters), np.asarray(rev.parameters)
    if mode == "individual":
        np.testing.assert_allclose(pr[:n], pa[:n][::-1], rtol=1e-3, atol=1e-6)
        np.testing.assert_allclose(pr[n : 2 * n], pa[n : 2 * n][::-1], rtol=1e-3, atol=1e-6)
        np.testing.assert_allclose(pr[2 * n :], pa[2 * n :], rtol=1e-3, atol=1e-6)
        cov_a, cov_r = np.asarray(asc.covariance), np.asarray(rev.covariance)
        perm = np.concatenate(
            [np.arange(n)[::-1], n + np.arange(n)[::-1], np.arange(2 * n, len(pa))]
        )
        np.testing.assert_allclose(
            np.diag(cov_r), np.diag(cov_a)[perm], rtol=1e-2, atol=1e-12, equal_nan=True
        )
    else:
        np.testing.assert_allclose(pr, pa, rtol=1e-3, atol=1e-6)
    da, dr = asc.nlsq_diagnostics, rev.nlsq_diagnostics
    np.testing.assert_allclose(dr["chi2_per_angle"], da["chi2_per_angle"][::-1], rtol=1e-3)
    if mode == "constant":
        np.testing.assert_allclose(
            dr["contrast_per_angle_fixed"], da["contrast_per_angle_fixed"][::-1], rtol=1e-12
        )
        np.testing.assert_allclose(
            dr["offset_per_angle_fixed"], da["offset_per_angle_fixed"][::-1], rtol=1e-12
        )


@pytest.mark.parametrize("mode", ["individual", "constant"])
def test_hybrid_streaming_follows_input_angle_order(monkeypatch, mode: str) -> None:
    import xpcsjax.optimization.nlsq as nlsq_pkg
    from tests.optimization.test_heterodyne_hybrid_streaming import (
        _Cfg,
        _install_model_stub,
        _make_synthetic_heterodyne,
    )
    from xpcsjax.optimization.nlsq import heterodyne_memory as hm

    model, c2, phi = _make_synthetic_heterodyne(n_phi=3, n_t=8)
    c2 = 1.0 + (c2 - 1.0) * np.array([1.0, 0.5, 1.5])[:, None, None]
    _install_model_stub(monkeypatch, model)

    class _Dec:
        strategy = hm.NLSQStrategy.STREAMING
        peak_memory_gb = 99.0
        threshold_gb = 1.0

    monkeypatch.setattr(hm, "select_nlsq_strategy", lambda *a, **k: _Dec())
    cfg = _Cfg(
        {
            "analysis_mode": "two_component",
            "optimization": {
                "nlsq": {
                    "hybrid_streaming": {"enable": True},
                    "anti_degeneracy": {"per_angle_mode": mode},
                }
            },
        }
    )

    def fit(c, p):
        return nlsq_pkg.fit_nlsq({"c2_exp": c, "phi_angles_list": p}, cfg)

    asc = fit(c2, phi)
    rev = fit(c2[::-1].copy(), phi[::-1].copy())
    n = len(phi)
    np.testing.assert_allclose(rev.nlsq_diagnostics["phi_angles"], phi[::-1])
    pa, pr = np.asarray(asc.parameters), np.asarray(rev.parameters)
    if mode == "individual":
        np.testing.assert_allclose(pr[:n], pa[:n][::-1], rtol=1e-8)
        np.testing.assert_allclose(pr[n : 2 * n], pa[n : 2 * n][::-1], rtol=1e-8)
        np.testing.assert_allclose(pr[2 * n :], pa[2 * n :], rtol=1e-8)
    else:
        np.testing.assert_allclose(pr, pa, rtol=1e-8)
    if mode == "constant":
        for key in ("contrast_per_angle_fixed", "offset_per_angle_fixed"):
            np.testing.assert_allclose(
                rev.nlsq_diagnostics[key], asc.nlsq_diagnostics[key][::-1], rtol=1e-12
            )
