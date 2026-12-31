"""``anti_degeneracy.enable: false`` switches layers 2-5 off on every route (#160).

Each route test compares the master switch with the same config that switches every layer
off in its own block: the two must be the same fit, with the same scaling layout.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from tests.optimization import _hybrid_streaming_fixtures as small
from tests.optimization._heterodyne_fixtures import (
    make_cfgmgr_and_data,
    make_synthetic_two_component,
)
from tests.optimization.test_heterodyne_hybrid_streaming import _make_synthetic_heterodyne
from tests.optimization.test_l4_callback_observational import _build_laminar_fit
from xpcsjax.optimization.nlsq import fit_nlsq
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_multi_phi

_LAYERS = ("hierarchical", "regularization", "gradient_monitoring", "shear_weighting")
_ON = {
    "per_angle_mode": "individual",
    "execute_layers": True,
    "hierarchical": {"enable": True, "max_outer_iterations": 2},
    "regularization": {"enable": True, "mode": "relative", "lambda": 5.0},
    "gradient_monitoring": {"enable": True},
}
_EACH_OFF = {"per_angle_mode": "individual", **{name: {"enable": False} for name in _LAYERS}}


def _assert_same_fit(a, b):
    np.testing.assert_array_equal(np.asarray(a.parameters), np.asarray(b.parameters))
    assert a.chi_squared == b.chi_squared


def _assert_layers_off(diag):
    assert diag["hierarchical_active"] is False
    assert diag["regularization_active"] is False
    assert "gradient_monitor" not in diag


@pytest.mark.parametrize(
    "block",
    [
        {"anti_degeneracy": {**_ON, "enable": False}},
        {"enable_anti_degeneracy": False, "anti_degeneracy": _ON},
        # As for Layer 3, an explicit nested off switch wins over a flat "on".
        {"enable_anti_degeneracy": True, "anti_degeneracy": {**_ON, "enable": False}},
        {
            "enable_anti_degeneracy": False,
            "enable_hierarchical": True,
            "execute_layers": True,
            "regularization_mode": "adaptive",
            "enable_gradient_monitoring": True,
            "per_angle_mode": "individual",
        },
    ],
)
def test_two_component_config_switches_every_layer_off(block):
    cfg = NLSQConfig.from_dict(block)
    assert cfg.enable_anti_degeneracy is False
    assert cfg.enable_hierarchical is False
    assert cfg.execute_layers is False
    assert cfg.regularization_mode == "none"
    assert cfg.enable_gradient_monitoring is False
    assert cfg.per_angle_mode == "individual"  # the scaling layout is not the switch's business


@pytest.mark.parametrize("enable", [{}, {"enable": True}, {"enable": None}])
def test_two_component_config_keeps_layers_when_not_off(enable):
    cfg = NLSQConfig.from_dict({"anti_degeneracy": {**_ON, **enable}})
    assert cfg.enable_anti_degeneracy is True
    assert cfg.enable_hierarchical is True
    assert cfg.execute_layers is True
    assert cfg.regularization_mode == "relative"
    assert cfg.enable_gradient_monitoring is True


def _joint(anti_degeneracy):
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    cfg = NLSQConfig.from_dict({"max_nfev": 40, "anti_degeneracy": anti_degeneracy})
    return fit_nlsq_multi_phi(model, c2, phi, cfg)


def test_two_component_joint_fit():
    assert _joint(_ON).nlsq_diagnostics["hierarchical_active"] is True  # the layers do run
    off = _joint({**_ON, "enable": False})
    _assert_layers_off(off.nlsq_diagnostics)
    assert off.nlsq_diagnostics["per_angle_mode"] == "individual"
    _assert_same_fit(off, _joint(_EACH_OFF))


def _dispatch(nlsq):
    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    cfg.config["optimization"]["nlsq"].update(nlsq)
    return fit_nlsq(data, cfg)


@pytest.mark.parametrize(
    "off", [{"anti_degeneracy": {**_ON, "enable": False}}, {"enable_anti_degeneracy": False}]
)
def test_two_component_stratified(monkeypatch, caplog, off):
    monkeypatch.setattr(
        "xpcsjax.optimization.nlsq._estimate_heterodyne_points", lambda c2, phi: 2_000_000
    )
    on = {"anti_degeneracy": _ON}
    assert _dispatch(on).nlsq_diagnostics["execute_layers_status"].startswith(("exec", "att"))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="xpcsjax"):
        result = _dispatch({**on, **off})
    _assert_layers_off(result.nlsq_diagnostics)
    assert "execute_layers_status" not in result.nlsq_diagnostics
    assert "ANTI-DEGENERACY: Layer" not in caplog.text  # no banner for a layer that is off
    notes = [r for r in caplog.records if "anti_degeneracy" in r.getMessage() and "off" in r.msg]
    assert [r.levelno for r in notes] == [logging.INFO]
    _assert_same_fit(result, _dispatch({"anti_degeneracy": _EACH_OFF}))


def _two_component_streaming(anti_degeneracy):
    from xpcsjax.optimization.nlsq.heterodyne_stratified_data import (
        build_heterodyne_stratified_data,
    )
    from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as hhs

    model, c2, phi = _make_synthetic_heterodyne(n_phi=2, n_t=8)
    lower, upper = model.param_manager.get_bounds()
    popt, _, info = hhs.fit_with_stratified_hybrid_streaming_heterodyne(
        stratified_data=build_heterodyne_stratified_data(model, c2, phi, weights=None),
        model=model,
        physical_param_names=list(model.param_manager.varying_names),
        initial_params=np.asarray(model.param_manager.get_initial_values()),
        bounds=(np.asarray(lower), np.asarray(upper)),
        hybrid_config={"enable": True, "warmup_iterations": 30, "chunk_size": 4000},
        anti_degeneracy_config=anti_degeneracy,
    )
    return np.asarray(popt), info["anti_degeneracy"]


def test_two_component_streaming():
    popt, diag = _two_component_streaming({**_ON, "enable": False})
    _assert_layers_off(diag)
    assert diag["per_angle_mode"] == "individual"
    np.testing.assert_array_equal(popt, _two_component_streaming(_EACH_OFF)[0])


def test_flat_switch_reaches_two_component_streaming(monkeypatch):
    """The streaming fitter reads the raw block, so the flat field has to be put into it."""
    from xpcsjax.optimization.nlsq import heterodyne_memory
    from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as hhs

    class _ReachedError(Exception):
        pass

    seen = {}

    def fake(**kwargs):
        seen.update(kwargs["anti_degeneracy_config"])
        raise _ReachedError

    monkeypatch.setattr(hhs, "fit_with_stratified_hybrid_streaming_heterodyne", fake)
    monkeypatch.setattr(
        heterodyne_memory,
        "select_nlsq_strategy",
        lambda *a: heterodyne_memory.StrategyDecision(
            strategy=heterodyne_memory.NLSQStrategy.LARGE,
            threshold_gb=1.0,
            peak_memory_gb=9.0,
            reason="forced",
        ),
    )
    with pytest.raises(_ReachedError):
        _dispatch(
            {
                "enable_anti_degeneracy": False,
                "anti_degeneracy": _ON,
                "hybrid_streaming": {"enable": True},
            }
        )
    assert seen["enable"] is False
    assert seen["per_angle_mode"] == "individual"


def test_laminar_in_memory():
    def run(anti_degeneracy):
        fit, data, cfg = _build_laminar_fit()
        cfg.config["optimization"]["nlsq"]["anti_degeneracy"] = anti_degeneracy
        return fit(data, cfg)

    monitored = {"gradient_monitoring": {"enable": True}}
    on, off = run(monitored), run({**monitored, "enable": False})
    assert "gradient_monitor" in on.nlsq_diagnostics
    assert "gradient_monitor" not in (off.nlsq_diagnostics or {})
    _assert_same_fit(on, off)  # Layer 4 only observes, and the scaling layout is unchanged


def _laminar_streaming(monkeypatch, anti_degeneracy):
    from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs

    class _Optimizer(small._CapturingOptimizer):
        def __init__(self, config):
            super().__init__(config)
            captured["config"] = config

    captured = {}
    monkeypatch.setattr(hs, "HYBRID_STREAMING_AVAILABLE", True)
    monkeypatch.setattr(hs, "HybridStreamingConfig", lambda **kw: kw)
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _Optimizer)
    data, n_phi = small._laminar_dataset()
    initial, bounds = small._constant_mode_initial_and_bounds(n_phi)
    _, _, info = hs.fit_with_stratified_hybrid_streaming(
        stratified_data=data,
        per_angle_scaling=True,
        physical_param_names=small._PHYSICAL_NAMES,
        initial_params=initial,
        bounds=bounds,
        logger=small._NullLogger(),
        hybrid_config={},
        anti_degeneracy_config=anti_degeneracy,
    )
    return captured["config"], info["anti_degeneracy"]


def test_laminar_streaming(monkeypatch):
    config, diag = _laminar_streaming(monkeypatch, {**_ON, "enable": False})
    assert diag["per_angle_mode"] == "individual"
    for layer in ("hierarchical", "adaptive_regularization", "gradient_monitor", "shear_weighting"):
        assert diag[f"{layer}_enabled"] is False, layer
    assert (config, diag) == _laminar_streaming(monkeypatch, _EACH_OFF)
