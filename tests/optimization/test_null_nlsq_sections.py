"""YAML ``null`` sections under ``optimization`` must read as absent, not crash."""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from tests.optimization.test_homodyne_covariance_contract import _force_strategy
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import fit_nlsq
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


_BAD_ANTI_DEGENERACY = [
    {"optimization": "auto"},
    {"optimization": {"nlsq": "auto"}},
    {"optimization": {"nlsq": {"anti_degeneracy": "auto"}}},
    {"optimization": {"nlsq": {"anti_degeneracy": None}}},
]


@pytest.mark.parametrize("extra", _BAD_ANTI_DEGENERACY)
def test_out_of_core_fit_reads_a_scalar_optional_section_as_absent(monkeypatch, extra):
    """STANDARD ignores ``anti_degeneracy: auto`` with a warning; OUT_OF_CORE must too (A78)."""
    _force_strategy(monkeypatch, "OUT_OF_CORE")
    data = _synthetic_data("laminar_flow")
    cm = ConfigManager(config_override=_config("laminar_flow", extra_top=extra))
    res = fit_nlsq_jax(data, cm, use_adapter=False)
    assert res.recovery_actions == ["out_of_core_delegation"]
    assert np.all(np.isfinite(np.asarray(res.parameters)))


@pytest.mark.parametrize("extra", _NULL_SECTIONS)
def test_out_of_core_fit_tolerates_null_sections(monkeypatch, extra):
    _force_strategy(monkeypatch, "OUT_OF_CORE")
    data = _synthetic_data("laminar_flow")
    cm = ConfigManager(config_override=_config("laminar_flow", extra_top=extra))
    res = fit_nlsq_jax(data, cm, use_adapter=False)
    assert res.recovery_actions == ["out_of_core_delegation"]
    assert np.all(np.isfinite(np.asarray(res.parameters)))


@pytest.mark.parametrize(
    "optimization",
    [
        "auto",
        {"nlsq": "auto"},
        {"nlsq": {"cmaes": None}},
        {"nlsq": {"multi_start": None}},
        {"nlsq": {"anti_degeneracy": None}},
        {"stratification": None},
        {"stratification": {"force_sequential_fallback": True}, "sequential": None},
    ],
)
def test_public_fit_treats_blank_optional_sections_as_absent(optimization):
    data = _synthetic_data("laminar_flow")
    config = ConfigManager(config_override=_config(extra_top={"optimization": optimization}))
    result = fit_nlsq(data, config)
    assert result.convergence_status != "failed"


@pytest.mark.parametrize("key", ["stratification", "anti_degeneracy"])
def test_stratified_route_tolerates_blank_sections(monkeypatch, key):
    from xpcsjax.optimization.nlsq import wrapper

    monkeypatch.setattr(wrapper, "STRATIFIED_LS_MIN_POINTS", 1)
    monkeypatch.setattr(wrapper, "should_use_stratification", lambda **kwargs: (True, "forced"))
    optimization = (
        {"stratification": None} if key == "stratification" else {"nlsq": {"anti_degeneracy": None}}
    )
    config = ConfigManager(config_override=_config(extra_top={"optimization": optimization}))
    result = fit_nlsq(_synthetic_data("laminar_flow"), config)
    assert result.recovery_actions == ["stratified_least_squares_method"]
