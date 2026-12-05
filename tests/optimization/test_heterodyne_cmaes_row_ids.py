"""A63: heterodyne CMA-ES model closures return the rows a chunked evaluation asks for."""

import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.nlsq import heterodyne_core as core
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_jax, fit_nlsq_multi_phi

pytestmark = pytest.mark.skipif(not core.HAS_CMAES, reason="cma not installed")


def _config(mode):
    return NLSQConfig(
        per_angle_mode=mode, enable_cmaes=True, cmaes_warmstart_auto_skip=False,
        cmaes_max_iterations=2, cmaes_population_size=5, cmaes_restart_strategy="none",
        cmaes_max_restarts=0, max_nfev=2, loss="linear",
    )  # fmt: skip


@pytest.fixture
def checked(monkeypatch):
    actual = core.fit_with_cmaes
    seen = []

    def record(**kwargs):
        evaluate, x, p0 = (kwargs[k] for k in ("model_func", "xdata", "p0"))
        full = np.asarray(evaluate(x, *p0))
        assert full.shape == np.shape(x), "model output must match the row count"
        ids = np.array([x.size - 1, 0, 1, x.size // 2, 0])  # permuted and repeated
        np.testing.assert_array_equal(np.asarray(evaluate(x[ids], *p0)), full[ids])
        seen.append(full.size)
        return actual(**kwargs)

    monkeypatch.setattr(core, "fit_with_cmaes", record)
    return seen


def test_per_angle_cmaes_gathers_by_row_id(checked):
    model, c2, phi = make_synthetic_two_component(n_phi=1, n_t=12)
    fit_nlsq_jax(model, c2[0], float(phi[0]), _config("individual"))
    assert checked


@pytest.mark.parametrize("mode", ["averaged", "individual"])
def test_joint_cmaes_gathers_by_row_id(mode, checked):
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    fit_nlsq_multi_phi(model, c2, phi, _config(mode))
    assert checked
