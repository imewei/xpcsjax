"""A35: ParameterManager mutators keep the config invariants (finite bounds, no active fixed param)."""

import pytest

from xpcsjax.config.heterodyne_parameter_manager import ParameterManager


def _state(pm):
    lower, upper = pm.get_bounds()
    return (
        dict(pm.space.vary),
        dict(pm.space.bounds),
        dict(pm.space.values),
        tuple(map(float, lower)),
        tuple(map(float, upper)),
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), "abc", 10**400])
def test_set_bounds_rejects_nonfinite_and_leaves_state_unchanged(bad):
    pm = ParameterManager()
    before = _state(pm)
    with pytest.raises(ValueError):
        pm.set_bounds("D0_sample", bad, 5.0)
    with pytest.raises(ValueError):
        pm.set_bounds("D0_sample", 1.0, bad)
    assert _state(pm) == before


def test_equal_bounds_cannot_be_reactivated_until_widened():
    pm = ParameterManager()
    pm.set_bounds("D0_ref", 10.0, 10.0)
    assert not pm.space.vary["D0_ref"]
    before = _state(pm)
    with pytest.raises(ValueError, match="equal bounds"):
        pm.set_vary("D0_ref", True)
    assert _state(pm) == before and not pm.space.vary["D0_ref"]
    pm.set_bounds("D0_ref", 5.0, 20.0)
    pm.set_vary("D0_ref", True)
    assert pm.space.vary["D0_ref"]


def test_ordinary_mutators_still_work():
    pm = ParameterManager()
    pm.set_bounds("D0_sample", 1.0, 5.0)
    assert pm.space.bounds["D0_sample"] == (1.0, 5.0)
    pm.set_vary("D0_sample", False)
    pm.set_vary("D0_sample", True)


def test_coerce_finite_float_reports_oversized_int_as_value_error():
    from xpcsjax.config.types import coerce_finite_float

    with pytest.raises(ValueError, match="too large"):
        coerce_finite_float(10**400, context="x")
    with pytest.raises(TypeError):  # existing invalid-type behaviour is unchanged
        coerce_finite_float(None, context="x")
    assert coerce_finite_float("1e3", context="x") == 1000.0
