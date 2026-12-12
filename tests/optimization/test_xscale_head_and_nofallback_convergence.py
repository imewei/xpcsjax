"""F0 (x_scale head length for compressed modes) and F25 (recovery-off convergence)."""

import logging
import time

import jax.numpy as jnp
import numpy as np
import pytest
from nlsq import curve_fit, curve_fit_large

from tests.optimization.test_observed_row_count import _wrapper_inputs
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.fallback_chain import (
    OptimizationStrategy,
    execute_optimization_with_fallback,
)
from xpcsjax.optimization.nlsq.transforms import build_per_parameter_x_scale

_PHYS = ["D0", "alpha", "D_offset", "gamma_dot_t0", "beta", "gamma_dot_t_offset", "phi0"]


@pytest.mark.parametrize(
    ("head", "n_angles", "expected_head"),
    [(None, 3, 6), (2, 3, 2), (0, 3, 0), (6, 3, 6)],
)
def test_build_x_scale_head_length(head, n_angles, expected_head):
    scale = build_per_parameter_x_scale(
        True, n_angles, _PHYS, "laminar_flow", {"contrast": 2.0}, scaling_head_size=head
    )
    assert scale is not None
    assert len(scale) == expected_head + len(_PHYS)
    assert np.all(scale[: expected_head // 2] == 2.0)


@pytest.mark.parametrize("strategy_override", ["large", "chunked"])
@pytest.mark.parametrize("per_angle_mode", ["averaged", "constant"])
def test_compressed_modes_x_scale_matches_x0_on_large_tiers(
    monkeypatch, per_angle_mode, strategy_override
):
    data, config, physical = _wrapper_inputs(
        "laminar_flow",
        np.ones((3, 20, 20)),
        {
            "stratification": {"enabled": True, "target_chunk_size": 100},
            "nlsq": {
                "anti_degeneracy": {"per_angle_mode": per_angle_mode},
                "gtol": 3.3e-7,
                "max_iterations": 137,
            },
        },
    )
    config.config.setdefault("performance", {})["strategy_override"] = strategy_override
    seen = []
    convergence = []
    original = wrapper_module.curve_fit_large

    def spy(*args, **kwargs):
        options = kwargs["strategy"].chunked.options
        seen.append((np.asarray(options["x_scale"]), np.asarray(kwargs["p0"])))
        convergence.append((options.get("gtol"), options.get("max_nfev")))
        return original(*args, **kwargs)

    monkeypatch.setattr(wrapper_module, "curve_fit_large", spy)

    truth = np.array([0.3, 1.0, *physical])
    width = 0.5 * np.abs(truth) + 1e-3
    result = wrapper_module.NLSQWrapper(enable_recovery=False).fit(
        data,
        config,
        initial_params=truth * 1.02,
        bounds=(truth - width, truth + width),
        analysis_mode="laminar_flow",
    )

    assert seen, "the fit did not reach curve_fit_large"
    for x_scale, p0 in seen:
        assert x_scale.shape == p0.shape
    assert set(convergence) == {(3.3e-7, 137)}  # recovery off still gets the settings
    assert np.all(np.isfinite(result.parameters))


# --- F25 ----------------------------------------------------------------------


def _model(x, a, b):
    return a * jnp.exp(-b * x)


def _run(strategy, convergence, spies):
    x = np.arange(400) / 100.0
    y = 2.0 * np.exp(-1.3 * x) + 1e-3 * np.random.default_rng(0).normal(size=400)

    def std(*args, **kwargs):
        spies.append(kwargs)
        return curve_fit(*args, **kwargs)

    def large(*args, **kwargs):
        # Solver options travel inside the strategy; record them as plain keywords.
        spies.append({**kwargs, **kwargs["strategy"].chunked.options})
        return curve_fit_large(*args, **kwargs)

    return execute_optimization_with_fallback(
        strategy=strategy,
        wrapped_residual_fn=_model,
        xdata=x,
        ydata=y,
        validated_params=np.array([1.0, 1.0]),
        nlsq_bounds=(np.array([0.1, 0.1]), np.array([10.0, 10.0])),
        loss_name="linear",
        x_scale_value="jac",
        config=None,
        start_time=time.time(),
        log=logging.getLogger("test_f25"),
        enable_recovery=False,
        execute_with_recovery_fn=None,
        fit_with_hybrid_streaming_fn=None,
        streaming_available=False,
        curve_fit_fn=std,
        curve_fit_large_fn=large,
        convergence=convergence,
    )


@pytest.mark.parametrize("strategy", [OptimizationStrategy.STANDARD, OptimizationStrategy.LARGE])
def test_no_recovery_solves_honour_convergence_settings(strategy):
    spies: list[dict] = []
    _run(strategy, {"gtol": 1e-9, "ftol": 1e-8, "xtol": 1e-10, "max_nfev": 77}, spies)
    kw = spies[0]
    assert (kw["gtol"], kw["ftol"], kw["xtol"], kw["max_nfev"]) == (1e-9, 1e-8, 1e-10, 77)


@pytest.mark.parametrize("convergence", [None, {}])
@pytest.mark.parametrize("strategy", [OptimizationStrategy.STANDARD, OptimizationStrategy.LARGE])
def test_no_recovery_solves_keep_defaults_when_unset(strategy, convergence):
    spies: list[dict] = []
    _run(strategy, convergence, spies)
    kw = spies[0]
    assert (kw["gtol"], kw["ftol"], kw["max_nfev"]) == (1e-6, 1e-6, 5000)
    assert "xtol" not in kw
