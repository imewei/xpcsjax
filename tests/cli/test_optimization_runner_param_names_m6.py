"""M6: homodyne results carry no diagnostics names; label them from the config."""

from __future__ import annotations

import logging

import numpy as np

from xpcsjax.cli.optimization_runner import _build_param_dict, _warn_nlsq_bound_saturation
from xpcsjax.optimization.nlsq.results import OptimizationResult

NAMES = ["contrast_0", "offset_0", "D0", "alpha", "D_offset"]


class _Cfg:
    config = {"analysis_mode": "static_anisotropic"}

    def get_active_parameters(self):
        return ["D0", "alpha", "D_offset"]


def _result(n: int = 5, unc=None, diagnostics=None) -> OptimizationResult:
    return OptimizationResult(
        parameters=np.linspace(1.0, 2.0, n),
        uncertainties=np.full(n, 0.1) if unc is None else unc,
        covariance=None,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        convergence_status="converged",
        iterations=1,
        execution_time=0.1,
        device_info={},
        nlsq_diagnostics=diagnostics or {},
    )


def test_param_dict_uses_config_names_for_homodyne():
    assert list(_build_param_dict(_result(), _Cfg())) == NAMES


def test_param_dict_keeps_generic_names_without_config_or_on_length_mismatch():
    assert list(_build_param_dict(_result())) == [f"param_{i}" for i in range(5)]
    # 4 values cannot be (2*n_angles + 3 physics): names unresolvable -> param_i
    assert list(_build_param_dict(_result(4), _Cfg())) == [f"param_{i}" for i in range(4)]


def test_unidentified_mark_lands_on_named_parameter():
    diag = {"covariance_unidentified_parameters": ["D_offset"]}
    out = _build_param_dict(_result(diagnostics=diag), _Cfg())
    assert out["D_offset"]["uncertainty_identifiable"] is False


def test_bound_saturation_warning_names_the_parameter(caplog):
    unc = np.array([0.1, 0.1, 0.0, 0.1, 0.1])
    with caplog.at_level(logging.WARNING, logger="xpcsjax"):
        _warn_nlsq_bound_saturation(_result(unc=unc), _Cfg())
    assert any("D0" in r.getMessage() for r in caplog.records)
