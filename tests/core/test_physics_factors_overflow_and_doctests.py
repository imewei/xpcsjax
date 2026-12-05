"""A20/A21: PhysicsFactors derived-factor overflow is a ValueError, and its doctests execute."""

import doctest

import pytest

from xpcsjax.core import physics_factors
from xpcsjax.core.physics_factors import PhysicsFactors


@pytest.mark.parametrize("q", [1e200, 10**400])
def test_overflowing_q_is_a_value_error(q):
    with pytest.raises(ValueError, match="overflows|not finite"):
        PhysicsFactors.from_config(q=q, L=2e6, dt=0.1)


def test_nominal_factors_unchanged():
    f = PhysicsFactors.from_config(q=0.01, L=2e6, dt=0.1)
    assert f.wavevector_q_squared_half_dt == 0.5 * 0.01**2 * 0.1
    assert f.to_tuple() == (f.wavevector_q_squared_half_dt, f.sinc_prefactor)


def test_module_doctests_pass():
    result = doctest.testmod(physics_factors)
    assert result.attempted > 0 and result.failed == 0
