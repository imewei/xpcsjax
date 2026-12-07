"""The direct heterodyne joint solves forward ``x_scale`` in their own slot order.

A numeric ``x_scale`` is given in the canonical scaling-first order
``[scaling | physics]`` (the order the engine route and stratified-LS use). The
direct ``averaged`` solve is physics-first, so it needs the two scaling slots
moved to the tail.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.nlsq import heterodyne_constant_mode as hcm
from xpcsjax.optimization.nlsq import heterodyne_core as hc
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig, joint_x_scale

N_PHI = 3


def _solver(mode):
    return {
        "constant": (hcm, hcm._fit_joint_constant_multi_phi),
        "averaged": (hc, hc._fit_joint_averaged_multi_phi),
        "individual": (hc, hc._fit_joint_multi_phi),
    }[mode]


def _n_joint(mode, n_physics):
    return n_physics + {"constant": 0, "averaged": 2, "individual": 2 * N_PHI}[mode]


def _solve(monkeypatch, mode, x_scale):
    """Run one direct joint solve; return (x_scale seen by the backend, n_physics)."""
    model, c2, phi = make_synthetic_two_component(n_phi=N_PHI, n_t=16)
    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": mode})
    cfg.enable_gradient_monitoring = False
    n_physics = len(model.param_manager.varying_names)
    cfg.x_scale = x_scale(_n_joint(mode, n_physics)) if callable(x_scale) else x_scale

    module, fit = _solver(mode)
    seen = []

    class _Spy(module.NLSQAdapter):
        def fit(self, *args, **kwargs):
            config = next(a for a in (*args, *kwargs.values()) if isinstance(a, NLSQConfig))
            seen.append(config.x_scale)
            return super().fit(*args, **kwargs)

    monkeypatch.setattr(module, "NLSQAdapter", _Spy)
    fit(model, c2, phi, cfg, None)
    assert seen, "the direct joint solve never reached the adapter"
    return seen[0], n_physics


def _ramp(n):
    return [1.0 + i for i in range(n)]


@pytest.mark.parametrize("mode", ["constant", "averaged", "individual"])
def test_default_jac_reaches_the_backend(monkeypatch, mode):
    seen, _ = _solve(monkeypatch, mode, "jac")
    assert seen == "jac"


@pytest.mark.parametrize("mode", ["constant", "individual"])
def test_numeric_x_scale_is_forwarded_unchanged(monkeypatch, mode):
    seen, n_physics = _solve(monkeypatch, mode, _ramp)
    np.testing.assert_array_equal(seen, _ramp(_n_joint(mode, n_physics)))


def test_averaged_moves_the_scaling_slots_to_the_tail(monkeypatch):
    seen, n_physics = _solve(monkeypatch, "averaged", _ramp)
    given = _ramp(n_physics + 2)
    np.testing.assert_array_equal(seen, given[2:] + given[:2])


@pytest.mark.parametrize("mode", ["constant", "averaged", "individual"])
def test_wrong_length_x_scale_raises(monkeypatch, mode):
    with pytest.raises(ValueError, match="x_scale has"):
        _solve(monkeypatch, mode, lambda n: [1.0] * (n + 1))


@pytest.mark.parametrize("mode", ["averaged", "individual"])
def test_hierarchical_warm_start_takes_the_physics_slots(monkeypatch, mode):
    model, c2, phi = make_synthetic_two_component(n_phi=N_PHI, n_t=16)
    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": mode})
    cfg.enable_gradient_monitoring = False
    cfg.enable_hierarchical = True
    n_physics = len(model.param_manager.varying_names)
    given = _ramp(_n_joint(mode, n_physics))
    cfg.x_scale = given
    seen = []

    for module in (hcm, hc):

        class _Spy(module.NLSQAdapter):
            def fit(self, *args, **kwargs):
                config = next(a for a in (*args, *kwargs.values()) if isinstance(a, NLSQConfig))
                seen.append(config.x_scale)
                return super().fit(*args, **kwargs)

        monkeypatch.setattr(module, "NLSQAdapter", _Spy)

    _solver(mode)[1](model, c2, phi, cfg, None)

    np.testing.assert_array_equal(seen[0], given[-n_physics:])
    assert len(seen[1]) == len(given)
    assert cfg.x_scale == given


def test_individual_scaling_entries_follow_ascending_phi(monkeypatch):
    """The engine route and stratified-LS sort angles; the direct solve must agree."""
    model, c2, phi = make_synthetic_two_component(n_phi=N_PHI, n_t=16)
    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": "individual"})
    cfg.enable_gradient_monitoring = False
    given = _ramp(_n_joint("individual", len(model.param_manager.varying_names)))
    cfg.x_scale = np.asarray(given)
    seen = []

    class _Spy(hc.NLSQAdapter):
        def fit(self, *args, **kwargs):
            config = next(a for a in (*args, *kwargs.values()) if isinstance(a, NLSQConfig))
            seen.append(config.x_scale)
            return super().fit(*args, **kwargs)

    monkeypatch.setattr(hc, "NLSQAdapter", _Spy)
    order = np.argsort(np.asarray(phi))[::-1]  # caller passes angles descending

    hc._fit_joint_multi_phi(model, np.asarray(c2)[order], np.asarray(phi)[order], cfg, None)

    expected = given[:N_PHI][::-1] + given[N_PHI : 2 * N_PHI][::-1] + given[2 * N_PHI :]
    np.testing.assert_array_equal(seen[0], expected)
    np.testing.assert_array_equal(cfg.x_scale, given)  # the config is not mutated


def test_repeated_angles_keep_the_ascending_order():
    out = joint_x_scale([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 7, head_phi=[90.0, 0.0, 0.0])
    np.testing.assert_array_equal(out, [3.0, 1.0, 2.0, 6.0, 4.0, 5.0, 7.0])


def test_individual_head_is_a_contrast_block_then_an_offset_block():
    """The ascending-phi reorder relies on this layout of the direct individual solve."""
    model, c2, phi = make_synthetic_two_component(n_phi=N_PHI, n_t=16)
    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": "individual"})
    names = list(hc._build_joint_problem(model, c2, phi, cfg, None).meta["joint_param_names"])
    assert names[: 2 * N_PHI] == [f"{k}_{i}" for k in ("contrast", "offset") for i in range(N_PHI)]
