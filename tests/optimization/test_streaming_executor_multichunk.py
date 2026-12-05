"""A63: StreamingExecutor must work when the optimizer evaluates the model chunk by chunk."""

import logging

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.optimization.nlsq import get_executor

_CONFIG = {
    "chunk_size": 16,
    "warmup_iterations": 5,
    "max_warmup_iterations": 10,
    "gauss_newton_max_iterations": 15,
    "normalize": False,
}
_BOUNDS = (np.array([0.0, 0.0]), np.array([3.0, 3.0]))


def _problem():
    repeated = np.tile(np.arange(8, dtype=np.float64), 8)  # 64 rows, every x repeated
    xdata = np.column_stack((repeated + 0.25, repeated - 0.5))
    return xdata, 2 * xdata[:, 0] + 1


def _run(residual, xdata, ydata):
    return get_executor("streaming", _CONFIG).execute(
        residual, xdata, ydata, np.array([1.5, 2.0]), _BOUNDS, "linear", 1.0,
        logging.getLogger(__name__),
    )  # fmt: skip


def test_plain_residual_is_evaluated_per_chunk_and_recovers_the_line():
    xdata, ydata = _problem()
    seen = []

    def residual(x, slope, intercept):
        seen.append(np.shape(x)[0])
        return ydata_of(x) - (slope * x[..., 0] + intercept)

    def ydata_of(x):
        return 2 * x[..., 0] + 1

    result = _run(residual, xdata, ydata)
    assert result.convergence_status == "converged"
    np.testing.assert_allclose(result.popt, [2.0, 1.0], rtol=5e-5, atol=2e-5)
    assert min(seen) < len(ydata), "the residual never saw a partial chunk"


def test_jax_residual_callback_is_gathered_at_the_chunk_rows():
    xdata, ydata = _problem()
    xj, yj = jnp.asarray(xdata), jnp.asarray(ydata)

    class Residual:
        def jax_residual(self, params):
            return yj - (params[0] * xj[:, 0] + params[1])

    result = _run(Residual(), xdata, ydata)
    np.testing.assert_allclose(result.popt, [2.0, 1.0], rtol=5e-5, atol=2e-5)


@pytest.mark.parametrize("shuffle", [False, True])
def test_arbitrary_row_order_is_preserved(shuffle):
    xdata, ydata = _problem()
    if shuffle:
        order = np.random.default_rng(0).permutation(len(ydata))
        xdata, ydata = xdata[order], ydata[order]

    def residual(x, slope, intercept):
        return 2 * x[..., 0] + 1 - (slope * x[..., 0] + intercept)

    result = _run(residual, xdata, ydata)
    np.testing.assert_allclose(result.popt, [2.0, 1.0], rtol=5e-5, atol=2e-5)
