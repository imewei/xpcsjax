"""F12: NLSQAdapter drops the t1==t2 diagonal points instead of fitting raw theory to them."""

import logging

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from xpcsjax.config import ConfigManager
from xpcsjax.config.instrument_settings import InstrumentSettingsError
from xpcsjax.optimization.nlsq.adapter import AdapterConfig, NLSQAdapter
from xpcsjax.optimization.nlsq.core import (
    _get_param_names,
    _load_initial_params_from_config,
    _normalize_data_to_object,
)

_MODE = "static_anisotropic"
_N_T = 10
_N_PHI = 2


def _fit(*, perturb_diagonal=0.0, enable_cache=True, solver_config=None, data_edit=None):
    config = ConfigManager(
        config_override=base._config(_MODE, extra_top={"optimization": {"max_iterations": 20}})
    )
    data = base._synthetic_data(_MODE, n_t=_N_T, n_phi=_N_PHI)
    if perturb_diagonal:
        idx = np.arange(_N_T)
        data["g2"][:, idx, idx] += perturb_diagonal
    if data_edit is not None:
        data = data_edit(data)
    initial, scaling = _load_initial_params_from_config(config, _MODE, data)
    names = _get_param_names(_MODE)
    x0 = np.array([initial[name] for name in names])
    lower = np.array([0.0, 0.5, 100.0, -2.0, -100.0])
    upper = np.array([1.0, 1.5, 1e5, 2.0, 100.0])
    obj = _normalize_data_to_object(data, config, logging.getLogger(__name__))
    solver = NLSQAdapter(AdapterConfig(enable_cache=enable_cache))
    return solver.fit(
        obj,
        solver_config or config,
        x0,
        (lower, upper),
        analysis_mode=_MODE,
        per_angle_scaling_initial=scaling,
    )


@pytest.mark.parametrize("enable_cache", [True, False], ids=["cache_on", "cache_off"])
def test_diagonal_only_perturbation_changes_nothing(enable_cache):
    clean = _fit(enable_cache=enable_cache)
    dirty = _fit(perturb_diagonal=5.0, enable_cache=enable_cache)

    assert clean.convergence_status != "failed"
    np.testing.assert_array_equal(dirty.parameters, clean.parameters)
    assert dirty.chi_squared == clean.chi_squared
    assert dirty.reduced_chi_squared == clean.reduced_chi_squared


@pytest.mark.parametrize("enable_cache", [True, False], ids=["cache_on", "cache_off"])
def test_reduced_chi2_denominator_counts_only_off_diagonal_rows(enable_cache):
    result = _fit(perturb_diagonal=5.0, enable_cache=enable_cache)

    n_params = len(result.parameters)
    n_off_diagonal = _N_PHI * (_N_T * _N_T - _N_T)
    expected = result.chi_squared / (n_off_diagonal - n_params)
    assert result.reduced_chi_squared == pytest.approx(expected, rel=1e-12)


def test_all_diagonal_data_is_rejected():
    def only_diagonal(data):
        for key in ("g2", "sigma"):
            if key in data:
                data[key] = data[key][..., :1, :1]
        for key in ("t1", "t2"):
            data[key] = data[key][:1, :1]
        return data

    with pytest.raises(ValueError, match="t1 == t2 diagonal"):
        _fit(data_edit=only_diagonal)


def test_missing_config_dt_is_never_defaulted():
    # Only the solver sees the config without dt; data preparation gets the full one.
    no_dt = base._config(_MODE)
    del no_dt["analyzer_parameters"]["dt"]
    solver_config = ConfigManager(config_override=no_dt)
    with pytest.raises(InstrumentSettingsError, match="analyzer_parameters.dt"):
        _fit(solver_config=solver_config)
