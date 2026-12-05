"""A28: concrete non-numeric parameters are violations, not silently skipped."""

import jax
import jax.numpy as jnp
import numpy as np

from xpcsjax.core.physics import validate_parameters_detailed


def test_text_parameter_is_a_violation():
    r = validate_parameters_detailed(np.array(["broken"]), [(0.0, 1.0)], ["D0"])
    assert not r.valid and r.parameters_checked == 0
    assert "D0" in r.violations[0] and "not a finite real number" in r.violations[0]


def test_integer_beyond_float_range_is_a_violation_with_short_text():
    r = validate_parameters_detailed(np.array([10**400], dtype=object), [(0.0, 1.0)], ["D0"])
    assert not r.valid
    assert len(r.violations[0]) < 200


def test_numeric_inputs_unchanged():
    ok = validate_parameters_detailed(np.array([0.5]), [(0.0, 1.0)])
    assert ok.valid and ok.parameters_checked == 1
    bad = validate_parameters_detailed(np.array([2.0]), [(0.0, 1.0)])
    assert not bad.valid and "above" in bad.violations[0]


def test_jax_tracer_skip_is_preserved():
    @jax.jit
    def f(p):
        assert validate_parameters_detailed(p, [(0.0, 1.0)]).valid
        return p.sum()

    assert float(f(jnp.asarray([5.0]))) == 5.0
