"""dt is loaded from the configuration; the t1 spacing only verifies it."""

from types import SimpleNamespace

import numpy as np
import pytest

from xpcsjax.optimization.nlsq.wrapper import _resolve_time_step

_T = np.arange(1, 6) * 0.1


def test_a_missing_dt_is_an_error_not_derived_from_the_spacing():
    with pytest.raises(ValueError, match="not derived"):
        _resolve_time_step(SimpleNamespace(t1=_T))


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan"), float("inf")])
def test_a_non_positive_or_non_finite_dt_is_rejected(bad):
    with pytest.raises(ValueError):
        _resolve_time_step(SimpleNamespace(dt=bad, t1=_T))


def test_a_matching_spacing_is_silent(caplog):
    with caplog.at_level("WARNING"):
        assert _resolve_time_step(SimpleNamespace(dt=0.1, t1=_T)) == 0.1
    assert "differs" not in caplog.text


def test_a_spacing_that_disagrees_is_logged_and_the_configured_dt_is_kept(caplog):
    with caplog.at_level("WARNING"):
        assert _resolve_time_step(SimpleNamespace(dt=0.5, t1=_T)) == 0.5
    assert "differs from the t1 spacing" in caplog.text


@pytest.mark.parametrize("t1", [None, ["0", "0.1"], [], [0.1]])
def test_the_spacing_check_never_raises_on_unusable_axes(t1):
    assert _resolve_time_step(SimpleNamespace(dt=0.1, t1=t1)) == 0.1


def test_a_tiny_dt_is_compared_on_a_relative_scale(caplog):
    t = np.arange(1, 6) * 1e-9
    with caplog.at_level("WARNING"):
        _resolve_time_step(SimpleNamespace(dt=1e-10, t1=t))
    assert "differs from the t1 spacing" in caplog.text


@pytest.mark.parametrize("dt", [0.02, 0.1, 3.0])
def test_power_law_floor_uses_the_configured_dt_not_the_array_spacing(dt):
    """The near-zero time floor is dt/2 from the configuration, never the grid spacing."""
    import jax.numpy as jnp

    from xpcsjax.core.physics_utils import calculate_diffusion_coefficient, calculate_shear_rate

    t = jnp.array([0.0, 5.0, 10.0])  # spacing 5 s, whatever the configured dt is
    for fn in (calculate_diffusion_coefficient, calculate_shear_rate):
        out = fn(t, 2.0, -0.5, 0.1, dt)
        # t=0 is clamped to dt/2: 2 * (dt/2)**-0.5 + 0.1; a derived or fixed floor gives another value
        assert float(out[0]) == pytest.approx(2.0 * (dt / 2) ** -0.5 + 0.1, rel=1e-12)
