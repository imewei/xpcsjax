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


_LAMINAR_NAMES = ["D0", "alpha", "D_offset", "gamma_dot_t0", "beta", "gamma_dot_t_offset", "phi0"]


def _ooc_laminar(config: Any, data_gap: float | None) -> Any:
    n_t = 4
    t = np.arange(float(n_t)) * 0.1
    data = SimpleNamespace(
        phi=np.array([0.0]),
        t1=t,
        t2=t,
        g2=np.ones((1, n_t, n_t)),
        sigma=None,
        q=0.01,
        L=data_gap,
        dt=0.1,
    )
    return fit_with_out_of_core_accumulation(
        None,
        data,
        False,
        _LAMINAR_NAMES,
        np.array([1.0e3, 0.5, 10.0, 1.0e-3, 0.5, 0.0, 0.0]),
        None,
        _LOG,
        config,
    )


def test_out_of_core_laminar_takes_the_gap_from_the_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seven physical parameters mean laminar_flow even with no mode given anywhere."""
    seen: dict[str, Any] = {}

    def spy(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise _StopError

    monkeypatch.setattr(parallel_accumulator, "create_ooc_kernels", spy)
    config = {"analyzer_parameters": {"dt": 0.1, "geometry": {"stator_rotor_gap": 2.0e6}}}
    with pytest.raises(_StopError):
        _ooc_laminar(config, data_gap=1.0)  # the data's gap is not used
    assert seen["L_val"] == 2.0e6
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        _ooc_laminar({"analyzer_parameters": {"dt": 0.1}}, data_gap=1.0)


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


@pytest.mark.parametrize("relabel", [False, True])
def test_out_of_core_resolves_the_gap_for_the_laminar_layout_without_a_mode(
    monkeypatch: pytest.MonkeyPatch, relabel: bool
) -> None:
    """A direct call that omits ``analysis_mode`` must not turn the shear term off (L=0).

    The kernel decides on the SIZE of the physical slice (>= 7 means shear), not on the labels,
    so the same seven values must get the gap whatever the slots are called. The vector is the
    real scalar-scaling layout: ``[contrast, offset, *physical]``.
    """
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
    if relabel:
        names = [f"slot_{i}" for i in range(len(names))]
    params = np.concatenate([[0.5, 1.0], _LAMINAR_PHYSICAL])
    with pytest.raises(_StopError):
        fit_with_out_of_core_accumulation(None, data, False, names, params, None, _LOG, config)
    assert seen["L"] == gap


def test_the_time_floor_follows_the_grid_dtype() -> None:
    """A float64 ``dt`` must not promote a float32 grid's result to float64."""
    import jax.numpy as jnp

    from xpcsjax.core.physics_utils import calculate_diffusion_coefficient, calculate_shear_rate

    grid = jnp.asarray([0.0, 0.125, 0.25], dtype=jnp.float32)
    dt = jnp.asarray(0.125, dtype=jnp.float64)
    assert calculate_diffusion_coefficient(grid, 1e3, -0.63, 0.0, dt).dtype == jnp.float32
    assert calculate_shear_rate(grid, 1e-2, -0.63, 0.0, dt).dtype == jnp.float32


def test_a_float16_grid_keeps_a_finite_floor() -> None:
    """Narrowing the floor to float16 rounds it to one subnormal unit and overflows ``t**alpha``."""
    import jax.numpy as jnp

    from xpcsjax.core.physics_utils import calculate_diffusion_coefficient, calculate_shear_rate

    grid = jnp.asarray([0.0, 0.125, 0.25], dtype=jnp.float16)
    dt = jnp.asarray(2.8 * 2**-24, dtype=jnp.float32)
    assert bool(jnp.all(jnp.isfinite(calculate_diffusion_coefficient(grid, 1.0, -0.67, 0.0, dt))))
    assert bool(jnp.all(jnp.isfinite(calculate_shear_rate(grid, 1.0, -0.67, 0.0, dt))))


def test_the_time_floor_is_unchanged_for_integer_and_float64_grids() -> None:
    """The dtype cast must only narrow a float result; it must not touch other grids."""
    import jax.numpy as jnp

    from xpcsjax.core.physics_utils import calculate_diffusion_coefficient, calculate_shear_rate

    # An integer grid: the floor is dt/2 = 0.0625, not an interval truncated to 0.
    ints = jnp.asarray([0, 1, 2])
    expected = 1e3 * 0.0625**-0.63
    assert float(calculate_diffusion_coefficient(ints, 1e3, -0.63, 0.0, 0.125)[0]) == (
        pytest.approx(expected, rel=1e-12)
    )
    assert float(calculate_shear_rate(ints, 1e3, -0.63, 0.0, 0.125)[0]) == (
        pytest.approx(expected, rel=1e-12)
    )
    # A float64 grid with a float32 interval below the 1e-8 guard: the guard keeps the
    # precision it always had (the literal is weakly typed and follows the interval).
    grid = jnp.asarray([0.0, 0.125, 0.25], dtype=jnp.float64)
    tiny = jnp.asarray(1e-9, dtype=jnp.float32)
    guard = float(np.float32(1e-8))
    got = float(calculate_diffusion_coefficient(grid, 1e3, -0.63, 0.0, tiny)[0])
    assert got == pytest.approx(1e3 * guard**-0.63, rel=1e-14)
