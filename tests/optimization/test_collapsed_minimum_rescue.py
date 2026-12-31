"""Regression tests for issues #165 and #166: retries of collapsed fits."""

from __future__ import annotations

import logging
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.config.manager import ConfigManager
from xpcsjax.core.diagonal_correction import apply_diagonal_correction
from xpcsjax.core.physics_nlsq import compute_g2_scaled
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.recovery import (
    build_least_squares_rescue_params,
    raise_d_offset_bound,
)
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper


def _synthetic_static_problem(
    n_frames: int = 32,
    *,
    q: float = 0.0238,
    dt: float = 0.1,
    D0: float = 1000.0,
    alpha: float = 0.5,
    D_offset: float = 10.0,
    contrast: float | list[float] = 0.3,
    offset: float | list[float] = 1.0,
    noise: float = 5e-4,
    seed: int = 42,
    n_phi: int = 4,
    loss: str = "linear",
    fixed_parameters: dict[str, float] | None = None,
    bounds_override: list[dict[str, Any]] | None = None,
    per_angle_scaling_init: dict[str, list[float]] | None = None,
) -> tuple[dict[str, Any], ConfigManager]:
    phi = np.linspace(0.0, 90.0, n_phi)
    t = np.arange(n_frames, dtype=np.float64) * dt
    params = jnp.array([D0, alpha, D_offset])
    c_arr = np.broadcast_to(np.asarray(contrast, dtype=float), (n_phi,))
    o_arr = np.broadcast_to(np.asarray(offset, dtype=float), (n_phi,))
    g2 = np.stack(
        [
            np.asarray(
                compute_g2_scaled(
                    params,
                    jnp.array(t),
                    jnp.array(t),
                    jnp.array([phi[i]]),
                    q,
                    2e6,
                    c_arr[i],
                    o_arr[i],
                    dt,
                )
            )[0]
            for i in range(n_phi)
        ]
    )
    rng = np.random.default_rng(seed)
    c2 = g2 + rng.normal(0.0, noise, size=g2.shape)
    c2 = np.stack([np.asarray(apply_diagonal_correction(c2[i])) for i in range(n_phi)])
    data = {
        "wavevector_q_list": np.array([q]),
        "phi_angles_list": phi,
        "t1": t,
        "t2": t,
        "c2_exp": c2,
    }
    init_block: dict[str, Any] = {
        "parameter_names": ["D0", "alpha", "D_offset"],
        "values": [D0, alpha, D_offset],
    }
    if fixed_parameters is not None:
        init_block["fixed_parameters"] = fixed_parameters
    if per_angle_scaling_init is not None:
        init_block["per_angle_scaling"] = per_angle_scaling_init
    cfg_dict: dict[str, Any] = {
        "analysis_mode": "static_anisotropic",
        "analyzer_parameters": {
            "dt": dt,
            "start_frame": 1,
            "end_frame": n_frames,
            "frame_step": 1,
            "time_unit": "seconds",
            "scattering": {"wavevector_q": q},
        },
        "initial_parameters": init_block,
        "optimization": {
            "nlsq": {
                "loss": loss,
                "progress": {"verbose": 0},
            }
        },
    }
    if bounds_override is not None:
        cfg_dict["parameter_space"] = {"bounds": bounds_override}
    return data, ConfigManager(config_override=cfg_dict)


def _synthetic_laminar_problem(
    n_frames: int = 32,
    *,
    q: float = 0.025,
    dt: float = 0.1,
    L: float = 2e6,
    D0: float = 1000.0,
    alpha: float = 0.5,
    D_offset: float = 10.0,
    gamma_dot_t0: float = 1e-5,
    noise: float = 5e-4,
    seed: int = 42,
    n_phi: int = 4,
    per_angle_mode: str = "auto",
    loss: str = "soft_l1",
) -> tuple[dict[str, Any], ConfigManager]:
    phi = np.linspace(0.0, 90.0, n_phi)
    t = np.arange(n_frames, dtype=np.float64) * dt
    params = jnp.array([D0, alpha, D_offset, gamma_dot_t0, 0.0, 0.0, 0.0])
    g2 = np.asarray(
        compute_g2_scaled(params, jnp.array(t), jnp.array(t), jnp.array(phi), q, L, 0.3, 1.0, dt)
    )
    rng = np.random.default_rng(seed)
    c2 = g2 + rng.normal(0.0, noise, size=g2.shape)
    c2 = np.stack([np.asarray(apply_diagonal_correction(c2[i])) for i in range(n_phi)])
    data = {
        "wavevector_q_list": np.array([q]),
        "phi_angles_list": phi,
        "t1": t,
        "t2": t,
        "c2_exp": c2,
    }
    cfg_dict: dict[str, Any] = {
        "analysis_mode": "laminar_flow",
        "analyzer_parameters": {
            "dt": dt,
            "start_frame": 1,
            "end_frame": n_frames,
            "frame_step": 1,
            "time_unit": "seconds",
            "scattering": {"wavevector_q": q},
            "geometry": {"stator_rotor_gap": L},
        },
        "initial_parameters": {
            "parameter_names": [
                "D0",
                "alpha",
                "D_offset",
                "gamma_dot_t0",
                "beta",
                "gamma_dot_t_offset",
                "phi0",
            ],
            "values": [D0, alpha, D_offset, gamma_dot_t0, 0.0, 0.0, 0.0],
        },
        "optimization": {
            "nlsq": {
                "loss": loss,
                "progress": {"verbose": 0},
                "anti_degeneracy": {"per_angle_mode": per_angle_mode},
            }
        },
    }
    return data, ConfigManager(config_override=cfg_dict)


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_issue_165_static_collapsed_fit_rescued(
    loss: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #165: 32-frame static_anisotropic fit from 0.3/0.8 start rescues the bad minimum."""
    data, cfg = _synthetic_static_problem(n_frames=32, loss=loss)
    with caplog.at_level(logging.WARNING, logger="xpcsjax.optimization.nlsq.wrapper"):
        result = fit_nlsq_jax(data, cfg)

    phys = result.parameters[-3:]
    assert result.convergence_status == "converged"
    assert result.chi_squared < 1e-2
    assert abs(phys[0] - 1000.0) < 25.0
    assert abs(phys[1] - 0.5) < 0.05
    assert abs(phys[2] - 10.0) < 25.0
    assert not result.nlsq_diagnostics.get("covariance_is_placeholder", False)
    assert np.all(np.isfinite(result.uncertainties))
    assert "collapsed_fit_scaling_rescue" in result.recovery_actions
    assert any("collapsed" in rec.getMessage().lower() for rec in caplog.records)


def test_varying_per_angle_scaling_collapse_rescued() -> None:
    """Collapse with different offsets per angle (pooled NRMSE ~0.46, within-angle ~1.0) rescues."""
    data, cfg = _synthetic_static_problem(
        n_frames=32,
        contrast=[0.2, 0.3, 0.4, 0.5],
        offset=[0.9, 1.0, 1.1, 1.2],
        loss="soft_l1",
    )
    result = fit_nlsq_jax(data, cfg)

    phys = result.parameters[-3:]
    assert result.chi_squared < 1e-2
    assert abs(phys[0] - 1000.0) < 25.0
    assert abs(phys[2] - 10.0) < 25.0
    assert not result.nlsq_diagnostics.get("covariance_is_placeholder", False)
    assert "collapsed_fit_scaling_rescue" in result.recovery_actions


@pytest.mark.parametrize(
    ("n_frames", "q", "gamma_dot_t0"),
    # In the second case the angles have different means, so the spread must be taken per angle.
    [(32, 0.025, 1e-5), (48, 0.0237, 1e-2)],
)
def test_laminar_flow_collapse_rescued(n_frames: int, q: float, gamma_dot_t0: float) -> None:
    """laminar_flow in auto (averaged) mode also collapses and is rescued."""
    data, cfg = _synthetic_laminar_problem(n_frames=n_frames, q=q, gamma_dot_t0=gamma_dot_t0)
    result = fit_nlsq_jax(data, cfg)

    phys = result.parameters[-7:]
    assert result.chi_squared < 0.1
    assert abs(phys[0] - 1000.0) < 30.0
    assert abs(phys[2] - 10.0) < 30.0
    assert "collapsed_fit_scaling_rescue" in result.recovery_actions


def test_healthy_and_noncollapsed_rank_deficient_fits_cost_no_second_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-collapsed fits (healthy or rank-deficient-but-accurate) never trigger a second solve."""
    calls = 0
    orig = NLSQWrapper._execute_optimization_with_fallback

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(NLSQWrapper, "_execute_optimization_with_fallback", spy)

    # 1. Healthy static fit (28 frames, linear loss does not collapse)
    data_ok, cfg_ok = _synthetic_static_problem(n_frames=28, loss="linear")
    res_ok = fit_nlsq_jax(data_ok, cfg_ok)
    assert calls == 1
    assert res_ok.chi_squared < 1e-2
    assert "collapsed_fit_scaling_rescue" not in res_ok.recovery_actions

    # 2. Rank-deficient-but-accurate laminar fit (weak shear, 2 angles, nrmse ~ 0.01)
    calls = 0
    data_rd, cfg_rd = _synthetic_laminar_problem(
        n_frames=32, q=0.0238, gamma_dot_t0=1e-5, n_phi=2, per_angle_mode="auto"
    )
    res_rd = fit_nlsq_jax(data_rd, cfg_rd)
    assert calls == 1
    assert res_rd.chi_squared < 1e-2
    assert res_rd.nlsq_diagnostics.get("covariance_is_placeholder", False) is True
    assert "collapsed_fit_scaling_rescue" not in res_rd.recovery_actions


def test_rescue_respects_fixed_params_held_scaling_and_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rescue honours fixed physical parameters, equal-bounds holds, and custom scaling bounds."""
    # Fixed physical parameter (alpha=0.5) + tight offset upper bound (1.02)
    bounds = [
        {"name": "contrast", "min": 0.0, "max": 1.0},
        {"name": "offset", "min": 0.5, "max": 1.02},
        {"name": "D0", "min": 100.0, "max": 100000.0},
        {"name": "alpha", "min": -2.0, "max": 2.0},
        {"name": "D_offset", "min": -100000.0, "max": 100000.0},
    ]
    data, cfg = _synthetic_static_problem(
        n_frames=32,
        loss="soft_l1",
        fixed_parameters={"alpha": 0.5},
        bounds_override=bounds,
    )
    res = fit_nlsq_jax(data, cfg)
    assert res.chi_squared < 1e-2
    assert "collapsed_fit_scaling_rescue" in res.recovery_actions
    assert res.parameters[-2] == 0.5
    assert res.uncertainties[-2] == 0.0
    assert np.all(res.parameters[4:8] <= 1.02 + 1e-12)

    # Equal-bounds held contrast (0.3 == 0.3), free offset -> rescue respects held contrast
    bounds_held_c = [
        {"name": "contrast", "min": 0.3, "max": 0.3},
        {"name": "offset", "min": 0.5, "max": 1.5},
        {"name": "D0", "min": 100.0, "max": 100000.0},
        {"name": "alpha", "min": -2.0, "max": 2.0},
        {"name": "D_offset", "min": -100000.0, "max": 100000.0},
    ]
    data_hc, cfg_hc = _synthetic_static_problem(
        n_frames=32, loss="soft_l1", bounds_override=bounds_held_c
    )
    res_hc = fit_nlsq_jax(data_hc, cfg_hc)
    assert res_hc.chi_squared < 1e-2
    assert np.all(res_hc.parameters[:4] == 0.3)
    assert np.all(res_hc.uncertainties[:4] == 0.0)

    # Both contrast and offset held fixed by equal bounds -> no free scaling start, no second solve
    calls = 0
    orig = NLSQWrapper._execute_optimization_with_fallback

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(NLSQWrapper, "_execute_optimization_with_fallback", spy)
    bounds_both_held = [
        {"name": "contrast", "min": 0.3, "max": 0.3},
        {"name": "offset", "min": 0.8, "max": 0.8},
        {"name": "D0", "min": 100.0, "max": 100000.0},
        {"name": "alpha", "min": -2.0, "max": 2.0},
        {"name": "D_offset", "min": -100000.0, "max": 100000.0},
    ]
    data_bh, cfg_bh = _synthetic_static_problem(
        n_frames=32, loss="soft_l1", bounds_override=bounds_both_held
    )
    res_bh = fit_nlsq_jax(data_bh, cfg_bh)
    assert calls == 1
    assert np.all(res_bh.parameters[:4] == 0.3)
    assert np.all(res_bh.parameters[4:8] == 0.8)


def test_user_supplied_bad_scaling_start_is_rescued() -> None:
    """User-supplied contrast/offset is a start, not a constraint; rescue still recovers."""
    data, cfg = _synthetic_static_problem(
        n_frames=32,
        loss="soft_l1",
        per_angle_scaling_init={"contrast": [0.3] * 4, "offset": [0.75] * 4},
    )
    res = fit_nlsq_jax(data, cfg)
    assert res.chi_squared < 1e-2
    assert abs(res.parameters[-3] - 1000.0) < 25.0
    assert "collapsed_fit_scaling_rescue" in res.recovery_actions


def test_rescue_keeps_original_when_rescue_does_not_lower_cost_or_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rescue never adopts a worse-cost candidate and never crashes if the retry raises."""
    orig = NLSQWrapper._execute_optimization_with_fallback
    data, cfg = _synthetic_static_problem(n_frames=32, loss="linear")

    # Case 1: second call returns a strictly higher-cost parameter vector
    call_idx = 0
    first_popt: list[np.ndarray] = []

    def worse_second(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal call_idx
        call_idx += 1
        out = orig(self, *args, **kwargs)
        if call_idx == 1:
            first_popt.append(np.array(out[0], copy=True))
            return out
        # Shift offsets far away so cost is much higher
        bad_popt = np.array(out[0], copy=True)
        bad_popt[4:8] = 0.55
        return bad_popt, out[1], out[2], out[3], "converged"

    monkeypatch.setattr(NLSQWrapper, "_execute_optimization_with_fallback", worse_second)
    res_worse = fit_nlsq_jax(data, cfg)
    assert call_idx == 2
    assert np.allclose(res_worse.parameters, first_popt[0])
    assert "collapsed_fit_scaling_rescue_kept_original" in res_worse.recovery_actions
    assert "collapsed_fit_scaling_rescue" not in res_worse.recovery_actions

    # Case 2: second call raises RuntimeError -> original fit kept cleanly
    call_idx = 0

    def raising_second(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return orig(self, *args, **kwargs)
        raise RuntimeError("simulated rescue failure")

    monkeypatch.setattr(NLSQWrapper, "_execute_optimization_with_fallback", raising_second)
    res_err = fit_nlsq_jax(data, cfg)
    assert call_idx == 2
    assert res_err.convergence_status == "converged"
    assert np.allclose(res_err.parameters, first_popt[0])
    assert "collapsed_fit_scaling_rescue_kept_original" in res_err.recovery_actions


def test_rescue_never_adopts_a_retry_that_dropped_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """A retry that left data out is not comparable, however low its cost."""
    orig = NLSQWrapper._execute_optimization_with_fallback
    data, cfg = _synthetic_static_problem(n_frames=32, loss="linear")
    fits: list[np.ndarray] = []

    def flag_second(self: Any, *args: Any, **kwargs: Any) -> Any:
        popt, pcov, info, actions, status = orig(self, *args, **kwargs)
        fits.append(np.array(popt, copy=True))
        if len(fits) == 2:
            info = {**info, "dropped_chunks": ["chunk 3"]}
        return popt, pcov, info, actions, status

    monkeypatch.setattr(NLSQWrapper, "_execute_optimization_with_fallback", flag_second)
    result = fit_nlsq_jax(data, cfg)
    assert len(fits) == 2
    np.testing.assert_array_equal(result.parameters, fits[0])
    assert "collapsed_fit_scaling_rescue_kept_original" in result.recovery_actions
    assert result.quality_flag == "poor"


def test_rescue_compares_configured_loss_cost_not_raw_ssr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under a robust loss (cauchy), rescue keeps the lower configured-loss cost."""
    from xpcsjax.optimization.nlsq.robust_loss import host_cost

    orig = NLSQWrapper._execute_optimization_with_fallback
    data, cfg = _synthetic_static_problem(n_frames=32, loss="cauchy")
    # Inject a huge single-point outlier so a good fit has LOWER cauchy cost than the
    # collapsed constant fit even if an outlier inflates raw SSR.
    data["c2_exp"][0, 5, 10] += 50.0

    call_idx = 0
    seen_costs: list[tuple[float, float]] = []

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal call_idx
        call_idx += 1
        out = orig(self, *args, **kwargs)
        fn = kwargs["wrapped_residual_fn"]
        res = np.asarray(fn(kwargs["xdata"], *out[0])) - np.asarray(kwargs["ydata"])
        seen_costs.append((float(np.sum(res**2)), host_cost(res, "cauchy")))
        return out

    monkeypatch.setattr(NLSQWrapper, "_execute_optimization_with_fallback", spy)
    result = fit_nlsq_jax(data, cfg)
    assert call_idx == 2
    # Rescued fit lowered the configured cauchy cost and was adopted
    assert seen_costs[1][1] < seen_costs[0][1]
    assert "collapsed_fit_scaling_rescue" in result.recovery_actions
    assert abs(result.parameters[-3] - 1000.0) < 30.0


# --- partial collapse: the diffusion term is lost, the shear term still varies (#166) ----


@pytest.mark.parametrize(
    ("n_frames", "gamma_dot_t0", "per_angle_mode", "loss", "tags"),
    [
        # Explains nothing at first; the quantile retry then loses the diffusion term.
        (28, 1e-2, "auto", "soft_l1", ["collapsed_fit_scaling_rescue", "lost_diffusion_rescue"]),
        (32, 1e-2, "auto", "linear", ["collapsed_fit_scaling_rescue", "lost_diffusion_rescue"]),
        # Loses the diffusion term in the first solve.
        (32, 1e-3, "individual", "soft_l1", ["lost_diffusion_rescue"]),
    ],
)
def test_lost_diffusion_term_is_rescued(
    monkeypatch: pytest.MonkeyPatch,
    n_frames: int,
    gamma_dot_t0: float,
    per_angle_mode: str,
    loss: str,
    tags: list[str],
) -> None:
    """The issue's fits reach the noise level within two extra solves."""
    calls = _count_solves(monkeypatch)
    data, cfg = _synthetic_laminar_problem(
        n_frames=n_frames,
        q=0.0237,
        gamma_dot_t0=gamma_dot_t0,
        per_angle_mode=per_angle_mode,
        loss=loss,
    )
    result = fit_nlsq_jax(data, cfg)

    assert result.chi_squared < 1.5 * 5e-4**2 * data["c2_exp"].size
    assert np.all(np.isfinite(result.uncertainties))
    assert abs(result.parameters[-7] - 1000.0) < 50.0
    assert abs(result.parameters[-5] - 10.0) < 50.0
    assert result.quality_flag == "good"
    assert [a for a in result.recovery_actions if "rescue" in a] == tags
    assert len(calls) <= 3


def test_true_negative_d_offset_is_not_held_at_the_temporary_bound() -> None:
    """The release solve uses the user's bounds, so a negative D_offset is recovered."""
    data, cfg = _synthetic_laminar_problem(
        n_frames=32, q=0.0237, D_offset=-400.0, gamma_dot_t0=1e-3
    )
    cfg.config["initial_parameters"]["values"][:4] = [3000.0, 0.5, -100.0, 3e-4]
    result = fit_nlsq_jax(data, cfg)
    assert "lost_diffusion_rescue" in result.recovery_actions
    assert result.chi_squared < 1.5 * 5e-4**2 * data["c2_exp"].size
    assert result.parameters[-5] < -200.0


def test_lost_diffusion_rescue_honours_a_fixed_parameter_and_shear_transforms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Physics is read at the right slots of a stripped, shear-transformed solver vector."""
    data, cfg = _synthetic_laminar_problem(
        n_frames=32, q=0.0237, gamma_dot_t0=1e-3, per_angle_mode="individual"
    )
    cfg.config["initial_parameters"]["fixed_parameters"] = {"D0": 1000.0}
    cfg.config["optimization"]["nlsq"]["shear_transforms"] = {"enable_gamma_dot_log": True}
    seen: list[Any] = []
    orig = wrapper_module.apply_forward_shear_transforms_to_vector

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = orig(*args, **kwargs)
        seen.append(out[1])
        return out

    monkeypatch.setattr(wrapper_module, "apply_forward_shear_transforms_to_vector", spy)
    result = fit_nlsq_jax(data, cfg)
    assert seen and seen[0]  # the transform was active
    assert "lost_diffusion_rescue" in result.recovery_actions
    assert result.parameters[-7] == 1000.0
    assert result.chi_squared < 1.5 * 5e-4**2 * data["c2_exp"].size


def _count_solves(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    orig = NLSQWrapper._execute_optimization_with_fallback

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(NLSQWrapper, "_execute_optimization_with_fallback", spy)
    return calls


def test_least_squares_scaling_recovers_contrast_and_offset() -> None:
    """Exact for a model that is linear in the scaling, and inside the bounds."""
    g = np.exp(-np.linspace(0.0, 3.0, 50))
    y = 0.3 * g + 1.0
    start = np.array([0.9, 0.6, 7.0])
    bounds = (np.array([0.0, 0.5, 0.0]), np.array([1.0, 1.5, 10.0]))
    out = build_least_squares_rescue_params(start, lambda p: p[0] * g + p[1] - y, 2, bounds)
    np.testing.assert_allclose(out, [0.3, 1.0, 7.0], atol=1e-6)
    bounds[1][1] = 0.9
    out = build_least_squares_rescue_params(start, lambda p: p[0] * g + p[1] - y, 2, bounds)
    assert np.all((out >= bounds[0]) & (out <= bounds[1]))


@pytest.mark.parametrize(
    ("start", "lower", "upper", "lost", "expected"),
    [
        (10.0, -1e5, 1e5, False, (10.0, 0.0)),
        (-50.0, -1e5, 1e5, False, (-50.0, -50.0)),
        (-5e3, -1e5, 1e5, True, (0.0, 0.0)),  # a start without diffusion is not kept
        (-50.0, -100.0, -10.0, True, (-50.0, -100.0)),  # no room in the user's bounds
        (10.0, 0.0, 1e5, False, (10.0, 0.0)),
    ],
)
def test_raise_d_offset_bound(
    start: float, lower: float, upper: float, lost: bool, expected: tuple[float, float]
) -> None:
    x0, bounds = np.array([1000.0, start]), (np.array([100.0, lower]), np.array([1e5, upper]))
    new_x0, new_bounds = raise_d_offset_bound(x0, bounds, 1, start_is_lost=lost)
    assert (new_x0[1], new_bounds[0][1]) == expected
    assert (x0[1], bounds[0][1]) == (start, lower)  # the caller's arrays are untouched
    assert (new_bounds is bounds) == (expected[1] == lower)


def test_collapsed_adapter_uses_wrapper(caplog: pytest.LogCaptureFixture) -> None:
    """A converged flat adapter fit must reach the wrapper's rescue (#167)."""
    data, config = _synthetic_static_problem(q=0.0237, seed=1)
    with caplog.at_level(logging.WARNING):
        result = fit_nlsq_jax(data, config, use_adapter=True)
    assert result.device_info["fallback_occurred"]
    assert "collaps" in result.device_info["fallback_reason"]
    assert result.device_info["adapter"] == "NLSQWrapper"
    assert result.quality_flag == "good"
    assert result.chi_squared < 0.002
    assert "quality is 'poor'" not in caplog.text


@pytest.mark.parametrize("outcome", ["raises", "failed", "partial"])
def test_failed_rescue_keeps_collapsed_adapter(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, outcome: str
) -> None:
    from xpcsjax.optimization.nlsq.results import OptimizationResult

    def unsuccessful(self: NLSQWrapper, **kwargs: Any) -> OptimizationResult:
        if outcome == "raises":
            raise ValueError("per_angle_mode rejected")
        residuals = np.asarray(kwargs["data"].g2).ravel() - 1.0
        return self._create_fit_result(
            popt=np.asarray(kwargs["initial_params"]),
            pcov=np.eye(len(kwargs["initial_params"])),
            residuals=residuals,
            n_data=residuals.size,
            iterations=1,
            execution_time=0.1,
            convergence_status="failed" if outcome == "failed" else "converged",
            dropped_chunks=["1 of 4 chunks failed"] if outcome == "partial" else None,
        )

    monkeypatch.setattr(NLSQWrapper, "fit", unsuccessful)
    data, config = _synthetic_static_problem(q=0.0237, seed=1)
    result = fit_nlsq_jax(data, config, use_adapter=True)
    assert result.device_info["adapter"] == "NLSQAdapter"
    assert ("per_angle_mode" if outcome == "raises" else outcome) in result.device_info[
        "wrapper_error"
    ]
    assert result.device_info["fallback_occurred"]
    assert result.quality_flag == "poor"
    assert result.nlsq_diagnostics["explains_data"] is False
    assert sum("quality is 'poor'" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("wrapper_raises", [False, True])
def test_adapter_fit_without_diffusion_uses_wrapper(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, wrapper_raises: bool
) -> None:
    """A lost diffusion term alone (#166) also triggers the fallback, and is named if kept."""
    monkeypatch.setattr("xpcsjax.optimization.nlsq.results._explains_nothing", lambda *a: False)
    if wrapper_raises:

        def broken(self: NLSQWrapper, **kwargs: Any) -> None:
            raise RuntimeError("no fit")

        monkeypatch.setattr(NLSQWrapper, "fit", broken)
    data, config = _synthetic_static_problem(q=0.0237, seed=1)
    result = fit_nlsq_jax(data, config, use_adapter=True)
    assert result.device_info["fallback_occurred"]
    assert result.quality_flag == ("poor" if wrapper_raises else "good")
    assert caplog.text.count("lost its diffusion term") == int(wrapper_raises)


def test_both_routes_collapsed_keep_wrapper(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Without a usable rescue start, judge the wrapper's own flat fit once."""
    monkeypatch.setattr(
        "xpcsjax.optimization.nlsq.wrapper.build_quantile_rescue_params",
        lambda *args, **kwargs: None,
    )
    data, config = _synthetic_static_problem(q=0.0237, seed=1)
    result = fit_nlsq_jax(data, config, use_adapter=True)
    assert result.device_info["adapter"] == "NLSQWrapper"
    assert result.quality_flag == "poor"
    assert result.nlsq_diagnostics["explains_data"] is False
    assert sum("quality is 'poor'" in r.getMessage() for r in caplog.records) == 1
