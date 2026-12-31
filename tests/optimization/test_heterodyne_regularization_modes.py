"""Layer 3 modes on the ``two_component`` joint fit (#161)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.nlsq.adaptive_regularization import (
    AdaptiveRegularizationConfig,
    AdaptiveRegularizer,
)
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_core import _build_joint_problem, fit_nlsq_multi_phi

_LAMBDA = 5.0
# Token on two_component -> the regularizer's own name for it.
_MODES = {
    "relative": "relative",
    "adaptive": "relative",
    "absolute": "absolute",
    "tikhonov": "absolute",
    "auto": "auto",
}


def _config(mode, **kwargs):
    regularization = {"enable": True, "mode": mode, "lambda": _LAMBDA}
    return NLSQConfig.from_dict(
        {
            "loss": "linear",
            "anti_degeneracy": {"per_angle_mode": "individual", "regularization": regularization},
            **kwargs,
        }
    )


@pytest.mark.parametrize("n_phi", [5, 6])  # either side of the "auto" rule, n_phi > 5
@pytest.mark.parametrize("mode", list(_MODES))
def test_penalty_rows_follow_the_regularizer(mode, n_phi):
    """The rows' sum of squares is the regularizer's penalty at unit MSE and one point."""
    model, c2, phi = make_synthetic_two_component(n_phi=n_phi, n_t=6)
    problem = _build_joint_problem(model, c2, phi, _config(mode), None)
    x = np.array(problem.x0)
    x[:n_phi] = np.linspace(0.2, 0.4, n_phi)
    x[n_phi : 2 * n_phi] = np.linspace(0.9, 1.2, n_phi)
    n_data = np.asarray(problem.meta["base_residual_fn"](x)).size
    rows = np.asarray(problem.joint_residual_fn(x))[n_data:]

    regularizer = AdaptiveRegularizer(
        AdaptiveRegularizationConfig(
            mode=_MODES[mode], lambda_base=_LAMBDA, auto_tune_lambda=False
        ),
        n_phi=n_phi,
    )
    assert rows.size == 2
    expected = regularizer.compute_regularization(x, mse=1.0, n_points=1)
    assert float(np.sum(rows**2)) == pytest.approx(expected, rel=1e-12)

    # The solver starts from equal per-angle scaling, where a plain std has a NaN derivative.
    jac = jax.jacfwd(lambda p: problem.joint_residual_fn(p)[n_data:])(jnp.asarray(problem.x0))
    assert np.all(np.isfinite(np.asarray(jac)))


def test_mode_changes_the_joint_fit():
    def chi2(mode):
        model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
        c2 = 1.0 + (c2 - 1.0) * np.array([0.7, 1.0, 1.3])[:, None, None]
        return fit_nlsq_multi_phi(model, c2, phi, _config(mode, max_nfev=60)).chi_squared

    relative = chi2("relative")
    assert chi2("adaptive") == relative
    assert chi2("absolute") != relative
    assert chi2("auto") == chi2("absolute")  # 3 angles


@pytest.mark.parametrize("mode", ["relative", "absolute", "auto", "none", "adaptive", "tikhonov"])
def test_validate_accepts_every_mode(mode):
    assert NLSQConfig(regularization_mode=mode).validate() == []
