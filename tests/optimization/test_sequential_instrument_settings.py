"""Forced-sequential fits take q, the gap and dt from the data or config, never invent them."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.config.instrument_settings import InstrumentSettingsError
from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.nlsq.core import _resolve_gap_for_local_fit, fit_nlsq_jax
from xpcsjax.optimization.nlsq.strategies import sequential
from xpcsjax.optimization.nlsq.strategies.sequential import _normalize_least_squares_kwargs


def _fit(mode, omit=None, *, sequential_opts=None, nlsq_opts=None, gap_in_config=False):
    """Run the real public forced-sequential fit; return ``(result, x_scales seen by the solver)``."""
    raw = _config(
        mode,
        extra_top={
            "optimization": {
                "nlsq": {"progress": {"enable": False, "verbose": 0}, **(nlsq_opts or {})},
                "sequential": {"weighting": "uniform", **(sequential_opts or {})},
                "stratification": {"force_sequential_fallback": True},
            }
        },
    )
    data = _synthetic_data(mode, n_t=8, n_phi=2)
    if gap_in_config:
        raw = {**raw, "analyzer_parameters": {"geometry": {"stator_rotor_gap": data["L"]}}}
    current = {k: v for k, v in data.items() if k != omit}
    engine = sequential._get_nlsq_engine()
    original = engine.least_squares
    scales = []

    def spy(**kwargs):
        scales.append(kwargs.get("x_scale"))
        return original(**kwargs)

    with patch.object(engine, "least_squares", spy):
        result = fit_nlsq_jax(
            SimpleNamespace(**current), ConfigManager(config_override=raw), use_adapter=False
        )
    return result, scales


@pytest.mark.parametrize("mode", ["static_isotropic", "laminar_flow"])
def test_missing_q_fails_before_any_solve(mode):
    result, scales = _fit(mode, "q")
    assert result.convergence_status == "failed" and not scales


@pytest.mark.parametrize("mode", ["static_isotropic", "laminar_flow"])
def test_missing_dt_is_derived_like_a_normal_fit(mode):
    assert _fit(mode, "dt")[0].convergence_status == "converged"


def test_missing_gap_fails_for_laminar_flow_only():
    assert _fit("laminar_flow", "L")[0].convergence_status == "failed"
    assert _fit("laminar_flow", "L", gap_in_config=True)[0].convergence_status == "converged"
    assert _fit("static_isotropic", "L")[0].convergence_status == "converged"


def test_gap_uses_the_analysis_mode_argument_over_the_config_default():
    static_cfg = ConfigManager(config_override=_config("static_isotropic"))
    with pytest.raises(InstrumentSettingsError):
        _resolve_gap_for_local_fit(static_cfg, None, AnalysisMode.LAMINAR_FLOW)


def test_unset_x_scale_keeps_the_backend_default_and_explicit_values_are_forwarded():
    assert _fit("static_isotropic")[1] == [None, None]
    assert _fit("static_isotropic", nlsq_opts={"x_scale": "jac"})[1] == ["jac", "jac"]


@pytest.mark.parametrize("raw", [None, "0.5", ""])
def test_min_success_rate_reads_a_malformed_value_as_numeric_or_default(raw):
    result, _ = _fit("static_isotropic", sequential_opts={"min_success_rate": raw})
    assert result.convergence_status == "converged"


def test_jac_token_survives_normalisation_and_other_strings_are_still_dropped():
    assert _normalize_least_squares_kwargs({"x_scale": "jac"}, 3, None) == {"x_scale": "jac"}
    assert _normalize_least_squares_kwargs({"x_scale": "bogus"}, 3, None) == {}
