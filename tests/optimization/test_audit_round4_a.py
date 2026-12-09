"""Regression tests for audit round 4, batch A (indices 1, 2, 7, 12, 18)."""

from __future__ import annotations

import jax
import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component


# --- index 1: stratified-LS residual must be finite for a masked non-finite pixel
def test_stratified_residual_masked_nonfinite_pixel_is_zero_and_finite():
    from xpcsjax.optimization.nlsq.heterodyne_stratified_data import (
        build_heterodyne_stratified_data,
    )
    from xpcsjax.optimization.nlsq.heterodyne_stratified_ls import (
        build_joint_pointwise_residual,
    )

    model, c2, phi = make_synthetic_two_component(n_phi=2, n_t=10)
    weights = np.ones_like(c2)
    c2_bad = c2.copy()
    c2_bad[0, 2, 5] = np.nan
    c2_bad[1, 3, 7] = np.inf
    weights[0, 2, 5] = 0.0
    weights[1, 3, 7] = 0.0

    def _build(c2_in):
        strat = build_heterodyne_stratified_data(model, c2_in, phi, weights=weights)
        return build_joint_pointwise_residual(
            model=model,
            stratified_data=strat,
            per_angle_mode="averaged",
            init_scaling=np.array([0.3, 1.0]),
        )

    fn_bad, x_bad, _y, p0, _meta = _build(c2_bad)
    fn_ok, *_ = _build(c2)

    r_bad = np.asarray(fn_bad(p0))
    r_ok = np.asarray(fn_ok(p0))
    assert np.all(np.isfinite(r_bad))
    jac = np.asarray(jax.jacfwd(fn_bad)(p0))
    assert np.all(np.isfinite(jac))

    masked = np.isin(
        np.arange(r_bad.size),
        [
            i
            for i in range(r_bad.size)
            if (x_bad[i] == [0, 2, 5]).all() or (x_bad[i] == [1, 3, 7]).all()
        ],
    )
    assert masked.sum() == 2
    assert np.all(r_bad[masked] == 0.0)
    # Valid pixels bit-identical to the clean-data residual.
    np.testing.assert_array_equal(r_bad[~masked], r_ok[~masked])


# --- index 2: out-of-range phi_indices must be rejected
@pytest.mark.parametrize("bad", [3, -1])
def test_estimate_per_angle_scaling_rejects_out_of_range_phi(bad):
    from xpcsjax.core.heterodyne_scaling_utils import estimate_per_angle_scaling

    n = 300
    rng = np.random.default_rng(0)
    c2 = 1.0 + 0.2 * rng.random(n)
    t1 = rng.random(n)
    t2 = rng.random(n)
    phi_idx = np.arange(n) % 3
    phi_idx[0] = bad
    with pytest.raises(ValueError, match="phi_indices"):
        estimate_per_angle_scaling(c2, t1, t2, phi_idx, 3, (0.0, 1.0), (0.5, 1.5))


# --- index 7: joint escapes must report real elapsed time
def test_joint_escape_results_carry_wall_time(monkeypatch):
    from xpcsjax.optimization.nlsq import heterodyne_core as hc
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    if not hc.HAS_CMAES:
        pytest.skip("cmaes backend not importable")

    seen: list[tuple[str, float]] = []
    orig = hc._build_joint_result

    def _spy(*args, **kwargs):
        res = orig(*args, **kwargs)
        if kwargs.get("global_escape") is not None:
            seen.append((kwargs["global_escape"], res.execution_time))
        return res

    monkeypatch.setattr(hc, "_build_joint_result", _spy)
    model, c2, phi = make_synthetic_two_component(n_phi=2, n_t=10)
    for extra in (
        {"enable_cmaes": True, "cmaes_max_iterations": 3},
        {"multistart": True, "multistart_n": 2},
    ):
        cfg = NLSQConfig.from_dict(
            {
                "analysis_mode": "two_component",
                "per_angle_mode": "individual",
                "max_nfev": 20,
                **extra,
            }
        )
        hc.fit_nlsq_multi_phi(model, c2, phi, cfg, None)
    assert len(seen) == 2
    assert all(t > 0.0 for _, t in seen), seen


# --- index 18: explicit-null anti_degeneracy sub-blocks must not crash
def test_heterodyne_streaming_null_anti_degeneracy_subblocks(monkeypatch):
    import xpcsjax.optimization.nlsq.strategies.heterodyne_hybrid_streaming as hs
    from tests.optimization.test_heterodyne_hybrid_streaming import _make_synthetic_heterodyne
    from xpcsjax.optimization.nlsq.heterodyne_stratified_data import (
        build_heterodyne_stratified_data,
    )

    class _FakeOpt:
        def __init__(self, config):
            pass

        def fit(self, data_source, func, p0, bounds=None, sigma=None, **kw):
            n = len(p0)
            return {
                "x": np.zeros(n),
                "pcov": np.eye(n),
                "perr": np.zeros(n),
                "nit": 1,
                "success": True,
            }

    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _FakeOpt)
    model, c2, phi = _make_synthetic_heterodyne(n_phi=2, n_t=8)
    strat = build_heterodyne_stratified_data(model, c2, phi, weights=None)
    lo, hi = model.param_manager.get_bounds()
    hs.fit_with_stratified_hybrid_streaming_heterodyne(
        stratified_data=strat,
        model=model,
        physical_param_names=list(model.param_manager.varying_names),
        initial_params=np.asarray(model.param_manager.get_initial_values()),
        bounds=(np.asarray(lo), np.asarray(hi)),
        hybrid_config={"verbose": 0},
        anti_degeneracy_config={
            "per_angle_mode": "individual",
            "regularization": None,
            "gradient_monitoring": None,
            "hierarchical": None,
        },
    )
