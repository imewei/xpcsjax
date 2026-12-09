"""Audit round 7 (batch A) regression tests."""

from __future__ import annotations

import copy
import dataclasses
import logging
import time
from types import SimpleNamespace

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from tests.optimization._heterodyne_fixtures import (
    make_cfgmgr_and_data,
    make_synthetic_two_component,
)
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import core as homodyne_core
from xpcsjax.optimization.nlsq import fit_nlsq, heterodyne_data_prep
from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as hsl
from xpcsjax.optimization.nlsq.adapter import AdapterConfig, NLSQAdapter
from xpcsjax.optimization.nlsq.config import NLSQConfig
from xpcsjax.optimization.nlsq.core import (
    _get_param_names,
    _load_initial_params_from_config,
    _normalize_data_to_object,
)
from xpcsjax.optimization.nlsq.data_prep import validate_bounds
from xpcsjax.optimization.nlsq.fallback_chain import (
    OptimizationStrategy,
    execute_optimization_with_fallback,
)
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig as HetNLSQConfig
from xpcsjax.optimization.nlsq.result_builder import ResultBuilder

# --- index 1: adapter, bounds=None with a held physical parameter -------------------------


def test_adapter_unbounded_fit_with_a_fixed_parameter_does_not_crash():
    mode = "static_anisotropic"
    cfg = base._config(
        mode,
        fixed_parameters={"alpha": -1.2},
        extra_top={"optimization": {"max_iterations": 5}},
    )
    config = ConfigManager(config_override=cfg)
    data = base._synthetic_data(mode, n_t=10, n_phi=2)
    initial, scaling = _load_initial_params_from_config(config, mode, data)
    x0 = np.array([initial[name] for name in _get_param_names(mode)])
    obj = _normalize_data_to_object(data, config, logging.getLogger(__name__))
    solver = NLSQAdapter(AdapterConfig(enable_cache=False))

    result = solver.fit(
        obj, config, x0, None, analysis_mode=mode, per_angle_scaling_initial=scaling
    )

    assert np.all(np.isfinite(result.parameters))


# --- index 2: on_iteration dropped on the global-escape routes is announced --------------


@pytest.mark.parametrize("route", ["cmaes", "multi_start"])
def test_on_iteration_dropped_by_global_escape_is_warned(monkeypatch, route):
    mode = "static_anisotropic"
    nlsq = {"max_iterations": 3, route: {"enable": True}}
    config = ConfigManager(
        config_override=base._config(mode, extra_top={"optimization": {"nlsq": nlsq}})
    )

    class _Stub:
        sigma_is_default = False

        def to_optimization_result(self):
            return self

    monkeypatch.setattr(homodyne_core, "HAS_CMAES", True)
    monkeypatch.setattr(homodyne_core, "HAS_MULTISTART", True)
    monkeypatch.setattr(homodyne_core, "fit_nlsq_cmaes", lambda **kw: _Stub())
    monkeypatch.setattr(homodyne_core, "fit_nlsq_multistart", lambda **kw: _Stub())
    warnings: list[str] = []
    monkeypatch.setattr(
        homodyne_core.logger, "warning", lambda msg, *a, **k: warnings.append(str(msg) % a)
    )

    homodyne_core.fit_nlsq_jax(
        base._synthetic_data(mode, n_t=10, n_phi=2), config, on_iteration=lambda i, c: None
    )

    assert any("on_iteration" in w for w in warnings)


# --- index 3: ResultBuilder tolerates a None iteration count -------------------------------


@pytest.mark.parametrize(
    "info", [{"nit": None}, {"nit": float("nan")}, {"nit": None, "iterations": 7}]
)
def test_result_builder_none_iteration_count(info):
    out = (
        ResultBuilder()
        .with_parameters(np.array([1.0, 2.0]))
        .with_covariance(np.eye(2))
        .with_data_size(100)
        .with_info(info)
        .build()
    )
    assert out["iterations"] == info.get("iterations", 0)


# --- index 4: averaged DOF, held physics slot counts once ----------------------------------


def _averaged_dof_params(monkeypatch, held):
    seen: list[int] = []
    real = heterodyne_data_prep.noise_normalized_reduced_chi2

    def spy(*args, **kwargs):
        seen.append(int(kwargs["n_params"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(heterodyne_data_prep, "noise_normalized_reduced_chi2", spy)
    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    raw = copy.deepcopy(cfg.config)
    if held:
        space = raw.setdefault("parameter_space", {})
        space["bounds"] = [{"name": "v_offset", "min": 0.0, "max": 0.0}]
    nlsq = raw.setdefault("optimization", {}).setdefault("nlsq", {})
    nlsq.setdefault("anti_degeneracy", {})["per_angle_mode"] = "averaged"
    fit_nlsq(data, ConfigManager(config_override=raw))
    return seen[-1]


def test_averaged_dof_subtracts_a_held_physics_slot_once(monkeypatch):
    free = _averaged_dof_params(monkeypatch, held=False)
    held = _averaged_dof_params(monkeypatch, held=True)
    assert free - held == 1


# --- index 5: stratified-LS wall time includes the layer solve -----------------------------


def test_stratified_wall_time_includes_layer_solve(monkeypatch):
    ticks = iter(range(0, 10_000, 100))  # each clock read advances 100 s
    monkeypatch.setattr(hsl, "time", SimpleNamespace(perf_counter=lambda: float(next(ticks))))
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = HetNLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "per_angle_mode": "individual",
            "execute_layers": True,
            "enable_hierarchical": True,
            "hierarchical_max_outer_iterations": 2,
        }
    )
    res = hsl.fit_heterodyne_stratified_least_squares(
        model=model, c2=c2, phi=phi, config=cfg, weights=None, shuffle=False
    )
    assert res.nlsq_diagnostics["hierarchical_active"] is True
    # The baseline solve takes seconds on the real clock; only the layer interval is 100 s.
    assert res.execution_time >= 100.0


# --- index 7 / 10: quoted flags and numbers in the NLSQ config -------------------------------


@pytest.mark.parametrize("raw", ["false", "no", "0", "off"])
def test_quoted_false_flag_is_false(raw):
    cfg = NLSQConfig.from_dict({"streaming": {"enable": raw}, "stratified": {"enable": raw}})
    assert cfg.enable_streaming is False
    assert cfg.enable_stratified is False


def test_native_and_null_flags_unchanged():
    assert NLSQConfig.from_dict({"streaming": {"enable": True}}).enable_streaming is True
    assert dataclasses.asdict(NLSQConfig.from_dict({"streaming": {"enable": None}})) == (
        dataclasses.asdict(NLSQConfig.from_dict({}))
    )


def test_optional_cmaes_numbers_are_coerced():
    cfg = NLSQConfig.from_dict(
        {
            "cmaes": {
                "popsize": "50",
                "seed": 7.0,
                "max_generations": None,
                "data_chunk_size": "1000",
                "population_batch_size": "8",
            }
        }
    )
    assert (cfg.cmaes_popsize, cfg.cmaes_seed, cfg.cmaes_max_generations) == (50, 7, None)
    assert (cfg.cmaes_data_chunk_size, cfg.cmaes_population_batch_size) == (1000, 8)
    assert isinstance(cfg.cmaes_popsize, int)
    cfg.validate()  # must not raise TypeError


# --- index 9: fallback chain, standard no-recovery branch with bounds=None -------------------


def test_fallback_standard_branch_forwards_infinite_bounds():
    seen: list = []

    def solver(*args, bounds=None, **kwargs):
        seen.append(bounds)
        if bounds is None:
            raise TypeError("bounds must not be None")
        return np.array([2.0, 1.3]), np.diag([1e-4, 2e-4])

    x = np.arange(20) / 10.0
    execute_optimization_with_fallback(
        strategy=OptimizationStrategy.STANDARD,
        wrapped_residual_fn=lambda xd, a, b: a * np.exp(-b * xd),
        xdata=x,
        ydata=2.0 * np.exp(-1.3 * x),
        validated_params=np.array([1.0, 1.0]),
        nlsq_bounds=None,
        loss_name="linear",
        x_scale_value="jac",
        config=None,
        start_time=time.time(),
        log=logging.getLogger("test_audit_round7_a"),
        enable_recovery=False,
        execute_with_recovery_fn=None,
        fit_with_hybrid_streaming_fn=None,
        streaming_available=False,
        curve_fit_fn=solver,
        curve_fit_large_fn=solver,
    )
    assert seen
    assert all(b is not None and b[0] == -np.inf and b[1] == np.inf for b in seen)


# --- index 11: validate_bounds with list inputs ---------------------------------------------


def test_validate_bounds_checks_list_inputs_elementwise():
    with pytest.raises(ValueError, match="Invalid bounds"):
        validate_bounds(([0.0, 5.0], [1.0, 2.0]), 2)
    lower, upper = validate_bounds(([0.0, 1.0], [1.0, 2.0]), 2)
    assert lower.dtype == np.float64
    assert upper.dtype == np.float64
