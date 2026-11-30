"""Parameter counts, per-row sigma, dropped chunks, the time step and sigma uniformity."""

import logging
import time

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import _PHYSICAL_BY_MODE
from tests.optimization.test_observed_row_count import (
    _N_PHI,
    _carried_rows,
    _residual_sigma,
    _wrapper_inputs,
)
from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.nlsq.parameter_utils import ResolvedPhysicalParameters
from xpcsjax.optimization.nlsq.strategies import out_of_core
from xpcsjax.optimization.nlsq.wrapper_out_of_core_route import run_out_of_core_route

# --- Out-of-core: one parameter count with a fixed parameter ------------------


@pytest.mark.parametrize("mode", ["laminar_flow", "static_anisotropic"])
def test_out_of_core_does_not_count_a_fixed_parameter(monkeypatch, mode):
    sigma = _residual_sigma(inf=True)
    data, config, physical = _wrapper_inputs(mode, sigma, {"max_iterations": 3})
    names = list(_PHYSICAL_BY_MODE[mode])
    truth = np.array([*[0.3] * _N_PHI, *[1.0] * _N_PHI, *physical])
    width = 0.5 * np.abs(truth) + 1e-3
    free = np.ones(len(names), dtype=bool)
    free[1] = False
    resolved = ResolvedPhysicalParameters(
        names,
        np.asarray(physical, dtype=float),
        (truth - width)[-len(names) :],
        (truth + width)[-len(names) :],
        free,
    )
    inverses = []
    original = out_of_core._inverse_normal_matrix

    def spy(matrix, count):
        inverses.append(original(matrix, count))
        return inverses[-1]

    monkeypatch.setattr(out_of_core, "_inverse_normal_matrix", spy)

    result = run_out_of_core_route(
        stratified_data=None,
        data=data,
        per_angle_scaling=True,
        physical_param_names=names,
        initial_params=truth * 1.02,
        bounds=(truth - width, truth + width),
        logger=logging.getLogger(__name__),
        config=config,
        analysis_mode=AnalysisMode(mode),
        n_points=data.g2.size,
        n_phi=_N_PHI,
        resolved_physical=resolved,
        start_time=time.time(),
        strategy_reason="forced",
        recovery_tag="out_of_core_delegation",
    )

    # Static keeps the all-rows row count; the parameter count is the same everywhere.
    n_rows = _carried_rows(sigma) if mode == "laminar_flow" else sigma.size
    n_free = len(truth) - 1
    assert result.reduced_chi_squared * (n_rows - n_free) == pytest.approx(
        result.chi_squared, rel=1e-12
    )
    columns = np.flatnonzero(np.r_[np.ones(2 * _N_PHI, dtype=bool), free])
    np.testing.assert_allclose(
        result.covariance[np.ix_(columns, columns)],
        result.chi_squared / (_carried_rows(sigma) - n_free) * inverses[-1],
        rtol=1e-12,
    )
