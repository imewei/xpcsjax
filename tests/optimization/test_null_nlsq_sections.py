"""YAML ``null`` sections under ``optimization`` must read as absent, not crash."""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from tests.optimization.test_homodyne_covariance_contract import _force_strategy
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq.core import _is_nlsq_diagnostics_enabled, fit_nlsq_jax

_NULL_SECTIONS = [
    {"optimization": None},
    {"optimization": {"nlsq": None}},
    {"optimization": {"nlsq": {"diagnostics": None}}},
]


@pytest.mark.parametrize("extra", _NULL_SECTIONS)
def test_diagnostics_flag_tolerates_null_sections(extra):
    assert _is_nlsq_diagnostics_enabled({"analysis_mode": "laminar_flow", **extra}) is False


def test_diagnostics_flag_still_reads_enabled():
    cfg = {"optimization": {"nlsq": {"diagnostics": {"enabled": True}}}}
    assert _is_nlsq_diagnostics_enabled(cfg) is True


@pytest.mark.parametrize("extra", _NULL_SECTIONS)
def test_out_of_core_fit_tolerates_null_sections(monkeypatch, extra):
    _force_strategy(monkeypatch, "OUT_OF_CORE")
    data = _synthetic_data("laminar_flow")
    cm = ConfigManager(config_override=_config("laminar_flow", extra_top=extra))
    res = fit_nlsq_jax(data, cm, use_adapter=False)
    assert res.recovery_actions == ["out_of_core_delegation"]
    assert np.all(np.isfinite(np.asarray(res.parameters)))
