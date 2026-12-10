"""The out-of-core solver must move every identifiable parameter (issue #91).

Its parameters differ by many orders of magnitude. Solving the unscaled damped
system with a relative cutoff discarded the ``D0`` direction, so the fit returned
the starting ``D0`` and reported ``converged``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as helpers
from tests.optimization.test_homodyne_covariance_contract import _force_strategy
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.strategies.out_of_core import _inverse_normal_matrix

# 3 angles x 10 x 10 frames, less the diagonal: the expected chi-squared when
# ``sigma`` equals the noise level.
_N_OBSERVED = 270


def _fit(monkeypatch, mode, start, **config_kwargs):
    """Fit synthetic data on the forced out-of-core tier from ``start``."""
    _force_strategy(monkeypatch, "OUT_OF_CORE")
    # Frames 0.1 s apart make every parameter, the shear ones included, visible.
    monkeypatch.setattr(helpers, "DT", 0.1)
    config = helpers._config(mode, **config_kwargs)
    names = config["initial_parameters"]["parameter_names"]
    truth = config["initial_parameters"]["values"]
    config["initial_parameters"]["values"] = [
        start.get(name, value) for name, value in zip(names, truth, strict=True)
    ]
    result = fit_nlsq_jax(
        helpers._synthetic_data(mode), ConfigManager(config_override=config), use_adapter=False
    )
    assert result.recovery_actions == ["out_of_core_delegation"]
    physics = dict(zip(names, np.asarray(result.parameters)[-len(names) :], strict=True))
    return result, physics


@pytest.mark.parametrize("mode", ["static_isotropic", "static_anisotropic", "laminar_flow"])
def test_perturbed_start_reaches_the_truth(monkeypatch, mode):
    start = {"D0": 9600.0, "alpha": -1.08}
    if mode == "laminar_flow":
        start |= {"gamma_dot_t0": 0.013, "beta": 0.15}

    result, physics = _fit(monkeypatch, mode, start)

    assert result.convergence_status == "converged"
    assert physics["D0"] == pytest.approx(8000.0, rel=0.02)
    assert physics["alpha"] == pytest.approx(-1.2, abs=0.01)
    assert result.chi_squared < 1.2 * _N_OBSERVED


def test_parameter_held_at_a_bound_leaves_the_others_at_their_optimum(monkeypatch):
    start = {"D0": 9600.0, "alpha": -1.08, "D_offset": 0.0}
    bounds = {"parameter_space": {"bounds": [{"name": "D_offset", "min": -1000.0, "max": 20.0}]}}

    bounded, physics = _fit(monkeypatch, "static_isotropic", start, extra_top=bounds)
    # The reference: the same limit imposed by holding D_offset fixed at it.
    fixed, _ = _fit(monkeypatch, "static_isotropic", start, fixed_parameters={"D_offset": 20.0})

    assert physics["D_offset"] == pytest.approx(20.0)
    assert bounded.convergence_status == "converged"
    assert bounded.chi_squared == pytest.approx(fixed.chi_squared, rel=1e-6)


def test_fixed_parameter_outside_bounds_keeps_its_configured_value(monkeypatch):
    start = {"D0": 9600.0, "alpha": -1.08}
    bounds = {"parameter_space": {"bounds": [{"name": "D_offset", "min": -1000.0, "max": 20.0}]}}

    _, physics = _fit(
        monkeypatch,
        "static_isotropic",
        start,
        extra_top=bounds,
        fixed_parameters={"D_offset": 50.0},
    )

    # The bound projection must not move a pinned slot.
    assert physics["D_offset"] == 50.0


# At beta = 0 the two shear columns are identical; at 1e-12 they differ only
# below what the normal equations can resolve.
@pytest.mark.parametrize("beta", [0.0, 1e-12])
def test_dependent_parameters_have_unknown_uncertainties(monkeypatch, beta):
    # gamma_dot_t0 and gamma_dot_t_offset only enter as their sum.
    result, _ = _fit(monkeypatch, "laminar_flow", {}, fixed_parameters={"beta": beta})

    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    uncertainties = np.asarray(result.uncertainties)
    n_physical = len(helpers._ALL_PHYSICAL_NAMES)
    fixed_slot = len(uncertainties) - n_physical + helpers._ALL_PHYSICAL_NAMES.index("beta")
    assert uncertainties[fixed_slot] == 0.0
    assert np.all(np.isnan(np.delete(uncertainties, fixed_slot)))


def test_parameter_without_effect_is_not_reported_converged(monkeypatch):
    # The model clips a negative shear rate, so beta and phi0 stop changing the
    # residual: the solver cannot move them.
    result, _ = _fit(
        monkeypatch,
        "laminar_flow",
        {},
        fixed_parameters={"gamma_dot_t0": 1e-6, "gamma_dot_t_offset": -0.01},
    )

    assert result.convergence_status == "failed"
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True


def test_covariance_survives_a_very_large_point_count():
    # This tier runs on huge datasets; fits here have a smallest-to-largest
    # eigenvalue ratio near 1e-7, far above round-off.
    matrix = 4.0 * np.array([[1.0, 1.0 - 2e-7], [1.0 - 2e-7, 1.0]])

    inverse = _inverse_normal_matrix(matrix, count=10**9)

    assert inverse is not None
    np.testing.assert_allclose(inverse @ matrix, np.eye(2), atol=1e-6)
