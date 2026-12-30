"""Regression tests for #158: --max-iterations and --tolerance reach all fit routes."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np

from tests._instrument import fill_instrument_settings
from tests.optimization._heterodyne_fixtures import make_cfgmgr_and_data
from xpcsjax.config import ConfigManager
from xpcsjax.core.homodyne_model import HomodyneModel
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig as HeterodyneNLSQConfig
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.service.fit import FitOverrides, apply_overrides, run_fit


def test_apply_overrides_sets_all_route_keys():
    cm = SimpleNamespace(config={})
    apply_overrides(cm, FitOverrides(max_iterations=7, tolerance=1e-2))

    opt = cm.config["optimization"]
    nlsq = opt["nlsq"]
    assert opt["max_iterations"] == 7
    assert nlsq["max_iterations"] == 7
    assert nlsq["max_nfev"] == 7
    assert nlsq["ftol"] == 1e-2
    assert nlsq["xtol"] == 1e-2
    assert nlsq["gtol"] == 1e-2
    assert nlsq["tolerance"] == 1e-2

    # Both solver config parsers receive the overridden values cleanly.
    het = HeterodyneNLSQConfig.from_dict(nlsq)
    hom = NLSQConfig.from_dict(nlsq)
    assert het.max_nfev == 7
    assert het.ftol == 1e-2 and het.xtol == 1e-2 and het.gtol == 1e-2
    assert hom.max_iterations == 7
    assert hom.ftol == 1e-2 and hom.xtol == 1e-2 and hom.gtol == 1e-2


def test_max_iterations_override_caps_two_component_fit():
    """#158: --max-iterations must reach nlsq.max_nfev on two_component fits."""
    cfg_base, data = make_cfgmgr_and_data(n_phi=3, n_t=8)
    # Perturb initial D0_ref away from the data-generating truth so the solver needs
    # multiple evaluations to converge.
    cfg_dict = copy.deepcopy(cfg_base.config)
    cfg_dict.setdefault("parameters", {}).setdefault("reference", {})["D0_ref"] = {"value": 5.0e4}

    cm_cap1 = ConfigManager(config_override=copy.deepcopy(cfg_dict))
    res_cap1 = run_fit(cm_cap1, data, overrides=FitOverrides(max_iterations=1))

    cm_cap200 = ConfigManager(config_override=copy.deepcopy(cfg_dict))
    res_cap200 = run_fit(cm_cap200, data, overrides=FitOverrides(max_iterations=200))

    assert res_cap1.convergence_status == "max_iter"
    assert res_cap1.iterations < res_cap200.iterations
    assert res_cap1.chi_squared > res_cap200.chi_squared


def _static_isotropic_problem(*, extra_opt: dict) -> tuple[dict, dict]:
    n_t = 12
    phi = np.array([0.0, 45.0, 90.0], dtype=np.float64)
    truth = np.array([2500.0, -0.3, 15.0], dtype=np.float64)
    base_cfg = fill_instrument_settings(
        {
            "analysis_mode": "static_isotropic",
            "initial_parameters": {
                "parameter_names": ["D0", "alpha", "D_offset"],
                "values": [400.0, 0.2, 0.0],
            },
            "parameter_space": {
                "bounds": [
                    {"name": "D0", "min": 10.0, "max": 1e5},
                    {"name": "alpha", "min": -1.5, "max": 1.5},
                    {"name": "D_offset", "min": -100.0, "max": 500.0},
                ]
            },
            "optimization": extra_opt,
        },
        q=0.01,
        dt=0.1,
        end_frame=n_t,
    )
    model = HomodyneModel(base_cfg)
    c2 = np.asarray(model.compute_c2(truth, phi, contrast=0.35, offset=1.0), dtype=np.float64)
    t = np.asarray(model.time_array, dtype=np.float64)
    data = {
        "c2_exp": c2,
        "phi_angles_list": phi,
        "t1": t,
        "t2": t,
        "wavevector_q_list": np.array([0.01], dtype=np.float64),
    }
    return base_cfg, data


def test_tolerance_override_reaches_sequential_route():
    """#158: --tolerance must reach nlsq.tolerance on the sequential per-angle route."""
    cfg_dict, data = _static_isotropic_problem(
        extra_opt={
            "stratification": {"force_sequential_fallback": True},
            "nlsq": {"loss": "linear", "max_iterations": 500},
        }
    )

    cm_loose = ConfigManager(config_override=copy.deepcopy(cfg_dict))
    res_loose = run_fit(cm_loose, data, overrides=FitOverrides(tolerance=1e-1))

    cm_tight = ConfigManager(config_override=copy.deepcopy(cfg_dict))
    res_tight = run_fit(cm_tight, data, overrides=FitOverrides(tolerance=1e-12))

    assert res_loose.iterations < res_tight.iterations
    assert res_loose.chi_squared > res_tight.chi_squared


def test_max_iterations_override_caps_out_of_core_route(monkeypatch):
    """#158: --max-iterations must reach optimization.max_iterations on out-of-core fits."""
    decision = StrategyDecision(NLSQStrategy.OUT_OF_CORE, 0.001, 0.0, 1.0, "forced")
    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: decision)

    cfg_dict, data = _static_isotropic_problem(
        extra_opt={
            "max_iterations": 50,
            "nlsq": {"loss": "linear", "max_iterations": 500},
        }
    )

    cm_cap1 = ConfigManager(config_override=copy.deepcopy(cfg_dict))
    res_cap1 = run_fit(cm_cap1, data, overrides=FitOverrides(max_iterations=1))

    cm_cap30 = ConfigManager(config_override=copy.deepcopy(cfg_dict))
    res_cap30 = run_fit(cm_cap30, data, overrides=FitOverrides(max_iterations=30))

    assert res_cap1.iterations <= 1
    assert res_cap1.iterations < res_cap30.iterations
    assert res_cap1.chi_squared > res_cap30.chi_squared
