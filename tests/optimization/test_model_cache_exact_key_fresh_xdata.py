"""A52: model cache keys q/dt exactly; the xdata conversion is never served stale."""

import numpy as np
import pytest

from xpcsjax.optimization.nlsq import adapter

PHI = np.array([0.0])
PARAMS = (0.5, 1.0, 1000.0, 0.5, 10.0)


def _xdata(t2_shift=0.0):
    t = np.linspace(0.1, 1.0, 6)
    return np.column_stack([t, t + t2_shift + 0.1, np.zeros(6)])


@pytest.fixture(autouse=True)
def _fresh_cache():
    adapter.clear_model_cache()
    yield
    adapter.clear_model_cache()


def test_q_and_dt_differing_beyond_ten_decimals_do_not_share_a_model():
    _, f1, hit1 = adapter.get_or_create_model("static_isotropic", PHI, 0.01000000001, dt=0.1)
    _, f2, hit2 = adapter.get_or_create_model("static_isotropic", PHI, 0.01000000004, dt=0.1)
    assert not hit1 and not hit2 and f1 is not f2
    _, g1, _ = adapter.get_or_create_model("static_isotropic", PHI, 0.01, dt=0.1 + 1e-12)
    _, g2, hit = adapter.get_or_create_model("static_isotropic", PHI, 0.01, dt=0.1 + 4e-12)
    assert not hit and g1 is not g2
    # identical settings still hit
    assert adapter.get_or_create_model("static_isotropic", PHI, 0.01000000004, dt=0.1)[2]


def test_in_place_edit_of_a_writable_xdata_is_not_served_stale():
    _, f, _ = adapter.get_or_create_model("static_isotropic", PHI, 0.01, dt=0.1)
    x = _xdata()
    before = np.asarray(f(x, *PARAMS)).copy()
    x[:, 1] += 5.0  # same object, new t2
    after = np.asarray(f(x, *PARAMS))
    expected = np.asarray(f(x.copy(), *PARAMS))
    assert not np.allclose(before, after)
    np.testing.assert_array_equal(after, expected)


def test_xdata_views_and_repeated_calls_always_reflect_current_values():
    _, f, _ = adapter.get_or_create_model("static_isotropic", PHI, 0.01, dt=0.1)
    base = _xdata()
    view = base.view()
    view.flags.writeable = False  # read-only view of a writable base is still mutable
    out1 = np.asarray(f(view, *PARAMS))
    np.testing.assert_array_equal(out1, np.asarray(f(view, *PARAMS)))
    base[:, 1] += 5.0
    np.testing.assert_array_equal(np.asarray(f(view, *PARAMS)), np.asarray(f(base.copy(), *PARAMS)))


def test_model_func_still_traces_under_jit_and_grad():
    import jax
    import jax.numpy as jnp

    _, f, _ = adapter.get_or_create_model("static_isotropic", PHI, 0.01, dt=0.1)
    x = _xdata()
    p = jnp.asarray(PARAMS)
    eager = np.asarray(f(x, *PARAMS))
    np.testing.assert_allclose(np.asarray(jax.jit(lambda q: f(x, *q))(p)), eager)
    g = jax.grad(lambda q: jnp.sum(f(x, *q)))(p)
    assert np.all(np.isfinite(np.asarray(g)))
