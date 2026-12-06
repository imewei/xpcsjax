"""A22: safe_exp must stay finite for the dtype it computes in, not only for float64."""

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.core.math_primitives import safe_exp


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16, jnp.bfloat16])
def test_narrow_float_dtypes_stay_finite_and_keep_dtype(dtype):
    out = safe_exp(jnp.asarray([100.0, 1000.0, -1000.0, jnp.inf, -jnp.inf], dtype=dtype))
    assert out.dtype == dtype
    assert bool(jnp.all(jnp.isfinite(out)))


def test_float32_in_range_values_are_exact():
    x = jnp.asarray([-5.0, 0.0, 1.0, 80.0], dtype=jnp.float32)
    np.testing.assert_allclose(safe_exp(x), jnp.exp(x), rtol=0)


def test_float64_keeps_the_700_cap_and_values():
    x = jnp.asarray([600.0, 700.0, 705.0, 1e4])
    out = safe_exp(x)
    assert out.dtype == jnp.float64
    np.testing.assert_array_equal(out[:2], jnp.exp(jnp.asarray([600.0, 700.0])))
    np.testing.assert_array_equal(out[2:], jnp.exp(700.0))


def test_nan_propagates_in_float32_and_jit_still_applies():
    out = safe_exp(jnp.asarray([jnp.nan, 1.0], dtype=jnp.float32))
    assert bool(jnp.isnan(out[0])) and bool(jnp.isfinite(out[1]))
    assert safe_exp(np.asarray([1000.0], dtype=np.float32)).dtype == jnp.float32


def test_integer_input_is_finite():
    assert bool(jnp.all(jnp.isfinite(safe_exp(jnp.asarray([5, 100000])))))


def test_float32_keeps_valid_exponents_near_the_bound():
    x = jnp.asarray([88.5], dtype=jnp.float32)
    out = safe_exp(x)
    assert bool(jnp.isfinite(out[0]))
    np.testing.assert_array_equal(out, jnp.exp(x))  # 88.5 is below log(max): not clipped


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16, jnp.bfloat16])
def test_lower_clamp_is_unchanged_for_narrow_dtypes(dtype):
    x = jnp.asarray([-1000.0, -700.0], dtype=dtype)
    np.testing.assert_array_equal(safe_exp(x), jnp.exp(jnp.clip(x, -700.0, 700.0)))
    assert float(safe_exp(jnp.asarray([-1000.0], dtype=jnp.float16))[0]) == 0.0


@pytest.mark.parametrize("dtype", [jnp.int8, jnp.int32])
def test_integer_input_keeps_the_promoted_result_dtype_range_under_x64(dtype):
    # Under x64 the weak float bounds promote integers to float64, so exp(100) is finite and exact
    # (a float32-derived cap would truncate it to 3.4e38).
    out = safe_exp(jnp.asarray([100], dtype=dtype))
    assert out.dtype == jnp.float64
    np.testing.assert_array_equal(out, jnp.exp(jnp.asarray([100.0])))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16, jnp.bfloat16])
def test_finite_values_just_below_the_bound_match_jnp_exp(dtype):
    # bfloat16 log(max) rounds DOWN to 88.5, which is itself a finite exponent and must be kept.
    bound = {jnp.float32: 88.5, jnp.float16: 11.0, jnp.bfloat16: 88.5}[dtype]
    x = jnp.asarray([bound], dtype=dtype)
    assert bool(jnp.isfinite(jnp.exp(x))[0])
    np.testing.assert_array_equal(safe_exp(x), jnp.exp(x))
