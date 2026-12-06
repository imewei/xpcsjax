"""Lower layers load dt and the gap L from the configuration; none substitutes or reads the data.

``fit_nlsq_jax`` resolves both before it calls a solver, but a caller can reach the adapter or
the out-of-core strategy directly. A missing configured value must raise there too: the
``1.0`` (gap) and ``0.001`` (dt) stand-ins and the data-carried values are gone.
"""

import logging
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.optimization import test_fit_input_axes as axes
from xpcsjax.config.instrument_settings import InstrumentSettingsError
from xpcsjax.optimization.exceptions import NLSQTimeAxisError
from xpcsjax.optimization.nlsq import parallel_accumulator
from xpcsjax.optimization.nlsq.adapter import NLSQAdapter
from xpcsjax.optimization.nlsq.core import (
    _get_param_names,
    _load_initial_params_from_config,
    _normalize_data_to_object,
)
from xpcsjax.optimization.nlsq.data_prep import require_single_time_axis
from xpcsjax.optimization.nlsq.strategies.out_of_core import fit_with_out_of_core_accumulation

_MODE = "laminar_flow"
_LOG = logging.getLogger(__name__)


def _adapter_inputs() -> tuple[Any, Any, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    config = axes._config()
    data = axes._data()
    obj = _normalize_data_to_object(data, config, _LOG)
    initial, _ = _load_initial_params_from_config(config, _MODE, data)
    x0 = np.array([initial[name] for name in _get_param_names(_MODE)])
    lower = np.array([0.0, 0.5, 100.0, -2.0, -100.0, 0.0, -1.0, -1.0, -10.0])[: x0.size]
    upper = np.array([1.0, 1.5, 1e5, 2.0, 100.0, 1.0, 1.0, 1.0, 10.0])[: x0.size]
    return obj, config, x0, (lower, upper)


def test_the_adapter_raises_without_a_configured_dt_even_if_the_data_carries_one() -> None:
    obj, config, x0, bounds = _adapter_inputs()
    config.config["analyzer_parameters"].pop("dt")
    obj.dt = 0.1  # a data dt is checked against the configuration, never used in its place
    with pytest.raises(InstrumentSettingsError, match="analyzer_parameters.dt"):
        NLSQAdapter().fit(obj, config, x0, bounds, analysis_mode=_MODE)


def test_the_adapter_raises_without_a_configured_gap_even_if_the_data_carries_one() -> None:
    obj, config, x0, bounds = _adapter_inputs()
    config.config["analyzer_parameters"]["geometry"].pop("stator_rotor_gap")
    obj.L = 2.0e6  # the old code used this, or 1.0 when the data had none
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        NLSQAdapter().fit(obj, config, x0, bounds, analysis_mode=_MODE)


def test_the_adapter_uses_the_configured_values_not_the_data_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xpcsjax.optimization.nlsq import adapter as adapter_module

    obj, config, x0, bounds = _adapter_inputs()
    configured_dt = float(config.config["analyzer_parameters"]["dt"])
    configured_gap = float(config.config["analyzer_parameters"]["geometry"]["stator_rotor_gap"])
    obj.dt, obj.L = 7.0 * configured_dt, 3.0 * configured_gap
    seen: dict[str, float] = {}

    def spy(**kwargs: Any) -> Any:
        seen.update(dt=kwargs["dt"], L=kwargs["L"])
        raise NLSQTimeAxisError("stop")

    monkeypatch.setattr(adapter_module, "get_or_create_model", spy)
    with pytest.raises(NLSQTimeAxisError):
        NLSQAdapter().fit(obj, config, x0, bounds, analysis_mode=_MODE)
    assert seen == {"dt": configured_dt, "L": configured_gap}


def test_the_time_axis_check_tolerance_ignores_a_data_dt() -> None:
    t = np.arange(10) * 0.1
    data = {"t1": t, "t2": t + 1e-3, "g2": np.ones((1, 10, 10))}
    with pytest.raises(NLSQTimeAxisError):
        require_single_time_axis({**data, "dt": 1e12})  # atol = 1e-12 * dt would be 1.0


def _ooc(config: Any, data_dt: float | None) -> Any:
    n_t = 4
    t = np.arange(float(n_t))
    data = SimpleNamespace(
        phi=np.array([0.0]),
        t1=t,
        t2=t,
        g2=np.ones((1, n_t, n_t)),
        sigma=None,
        q=0.01,
        L=1e6,
        dt=data_dt,
    )
    return fit_with_out_of_core_accumulation(
        None, data, False, ["D0"], np.array([1.0]), None, _LOG, config
    )


def test_out_of_core_raises_without_a_configured_dt_not_a_0_001_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(parallel_accumulator, "create_ooc_kernels", lambda **_kwargs: (None, None))
    for data_dt in (None, 0.5):
        with pytest.raises(InstrumentSettingsError, match="analyzer_parameters.dt"):
            _ooc({}, data_dt)


class _StopError(Exception):
    """Raised by a spy to end a call once the value under test was captured."""


_LAMINAR_PHYSICAL = np.array([1.0e3, 0.5, 10.0, 1.0e-3, 0.5, 0.0, 0.0])


def test_post_fit_theory_resolves_the_gap_for_the_mode_it_unpacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No mode override and no top-level mode: the parameter layout says laminar_flow."""
    from xpcsjax.optimization.nlsq import fit_computation

    gap = 2.0e6
    config = {"analyzer_parameters": {"dt": 0.125, "geometry": {"stator_rotor_gap": gap}}}
    n_angles, n_t = 2, 4
    t1, t2 = np.meshgrid(np.arange(n_t) * 0.125, np.arange(n_t) * 0.125, indexing="ij")
    data = {
        "phi_angles_list": np.array([0.0, 45.0]),
        "c2_exp": np.ones((n_angles, n_t, n_t)),
        "t1": t1,
        "t2": t2,
    }
    params = np.concatenate([np.full(n_angles, 0.5), np.full(n_angles, 1.0), _LAMINAR_PHYSICAL])
    seen: dict[str, float] = {}

    def spy(**kwargs: Any) -> Any:
        seen["L"] = kwargs["L"]
        raise _StopError

    monkeypatch.setattr(fit_computation, "compute_g2_batch", spy)
    with pytest.raises(_StopError):
        fit_computation.compute_theoretical_fits(
            SimpleNamespace(parameters=params), data, {"q": 0.01}, config=config
        )
    assert seen["L"] == gap


def test_out_of_core_resolves_the_gap_for_the_laminar_layout_without_a_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A direct call that omits ``analysis_mode`` must not turn the shear term off (L=0)."""
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.core import _get_physical_param_names

    gap = 2.0e6
    config = {"analyzer_parameters": {"dt": 0.5, "geometry": {"stator_rotor_gap": gap}}}
    seen: dict[str, float] = {}

    def spy(**kwargs: Any) -> Any:
        seen["L"] = kwargs["L_val"]
        raise _StopError

    monkeypatch.setattr(parallel_accumulator, "create_ooc_kernels", spy)
    t = np.arange(4.0)
    data = SimpleNamespace(
        phi=np.array([0.0]), t1=t, t2=t, g2=np.ones((1, 4, 4)), sigma=None, q=0.01, L=gap, dt=0.5
    )
    names = _get_physical_param_names(AnalysisMode.LAMINAR_FLOW)
    with pytest.raises(_StopError):
        fit_with_out_of_core_accumulation(
            None, data, False, names, _LAMINAR_PHYSICAL, None, _LOG, config
        )
    assert seen["L"] == gap


def test_the_time_floor_follows_the_grid_dtype() -> None:
    """A float64 ``dt`` must not promote a float32 grid's result to float64."""
    import jax.numpy as jnp

    from xpcsjax.core.physics_utils import calculate_diffusion_coefficient, calculate_shear_rate

    grid = jnp.asarray([0.0, 0.125, 0.25], dtype=jnp.float32)
    dt = jnp.asarray(0.125, dtype=jnp.float64)
    assert calculate_diffusion_coefficient(grid, 1e3, -0.63, 0.0, dt).dtype == jnp.float32
    assert calculate_shear_rate(grid, 1e-2, -0.63, 0.0, dt).dtype == jnp.float32
