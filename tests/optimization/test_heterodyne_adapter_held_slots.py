"""The heterodyne adapter reduces equal-bounds slots out of the solve (#103 review)."""

import jax.numpy as jnp
import numpy as np

from xpcsjax.optimization.nlsq.heterodyne_adapter import NLSQAdapter
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

_TARGET = np.array([1.0, 2.0, 3.0])


def _residual(p):
    return jnp.asarray(p) - _TARGET


def _bounds():
    return np.array([-10.0, 2.5, -10.0]), np.array([10.0, 2.5, 10.0])  # slot 1 held at 2.5


def test_numeric_x_scale_is_sliced_to_the_free_slots():
    config = NLSQConfig(x_scale=np.array([1.0, 2.0, 3.0]), max_nfev=50)

    result = NLSQAdapter(["a", "b", "c"]).fit(
        _residual, np.array([0.0, 2.5, 0.0]), _bounds(), config
    )

    assert result.success
    np.testing.assert_allclose(result.parameters, [1.0, 2.5, 3.0], atol=1e-6)
    assert result.uncertainties[1] == 0.0


def test_callback_receives_the_full_parameter_vector():
    seen = []

    def callback(iteration, cost, params, info=None, **kw):
        seen.append(np.asarray(params).size)

    NLSQAdapter(["a", "b", "c"]).fit(
        _residual, np.array([0.0, 2.5, 0.0]), _bounds(), NLSQConfig(max_nfev=50), callback=callback
    )

    assert seen
    assert set(seen) == {3}


def test_fallback_wrapper_holds_equal_bounds_slots_too():
    from xpcsjax.optimization.nlsq.heterodyne_adapter import NLSQWrapper

    result = NLSQWrapper(["a", "b", "c"], max_retries=1).fit(
        _residual, np.array([0.0, 2.9, 0.0]), _bounds(), NLSQConfig(max_nfev=50)
    )

    assert result.success
    np.testing.assert_allclose(result.parameters, [1.0, 2.5, 3.0], atol=1e-6)
    assert result.uncertainties[1] == 0.0
