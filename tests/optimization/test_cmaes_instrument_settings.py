"""A54: dt and the laminar gap come from the configuration only; they are never invented.

``dt`` and the Couette gap ``L`` describe the instrument. A value carried by the data is checked
against the configured one (a difference is logged) and is never used in its place.
"""

import logging

import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.config.instrument_settings import InstrumentSettingsError
from xpcsjax.optimization.nlsq.core import (
    _normalize_data_to_object,
    _resolve_dt_for_local_fit,
    _resolve_gap_for_local_fit,
    fit_nlsq_cmaes,
)

_CMAES = {
    "optimization": {
        "nlsq": {
            "cmaes": {
                "enable": True,
                "max_generations": 1,
                "max_restarts": 0,
                "refine_with_nlsq": False,
                "nlsq_warmstart": False,
            }
        }
    }
}
_LOG = logging.getLogger("t")


def _cfg(mode, *, dt=True, gap=True, extra=None):
    """A ConfigManager whose analyzer_parameters may omit dt and/or the gap."""
    cfg = ConfigManager(config_override=_config(mode, extra_top=extra or {}))
    params = cfg.config["analyzer_parameters"]
    if not dt:
        params.pop("dt")
    if not gap:
        params["geometry"].pop("stator_rotor_gap")
    return cfg


def _data(mode, **extra):
    data = _synthetic_data(mode, n_t=6, n_phi=2)
    data.update(extra)
    return data


# --- CMA-ES route -----------------------------------------------------------------------------
def test_laminar_without_configured_dt_or_gap_is_rejected_even_if_the_data_has_them():
    with pytest.raises(InstrumentSettingsError) as err:
        fit_nlsq_cmaes(
            _data("laminar_flow"), _cfg("laminar_flow", dt=False, gap=False, extra=_CMAES)
        )
    assert "dt" in str(err.value) and "stator_rotor_gap" in str(err.value)


def test_laminar_with_dt_but_no_configured_gap_is_rejected():
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        fit_nlsq_cmaes(_data("laminar_flow"), _cfg("laminar_flow", gap=False, extra=_CMAES))


def test_static_without_configured_dt_is_rejected_but_needs_no_gap():
    with pytest.raises(InstrumentSettingsError) as err:
        fit_nlsq_cmaes(
            _data("static_isotropic"), _cfg("static_isotropic", dt=False, gap=False, extra=_CMAES)
        )
    assert "dt" in str(err.value) and "stator_rotor_gap" not in str(err.value)


def test_static_with_configured_dt_and_no_gap_still_fits():
    cfg = _cfg("static_isotropic", gap=False, extra=_CMAES)
    assert fit_nlsq_cmaes(_data("static_isotropic"), cfg) is not None


def test_a_data_dt_and_gap_never_replace_the_configuration():
    # A wrong data dt / L is ignored: the fit runs on the configured values.
    data = _data("laminar_flow", dt=123.0, L=1.0)
    assert fit_nlsq_cmaes(data, _cfg("laminar_flow", extra=_CMAES)) is not None


def test_a_numeric_string_configured_gap_is_rejected():
    cfg = _cfg("laminar_flow", extra=_CMAES)
    cfg.config["analyzer_parameters"]["geometry"]["stator_rotor_gap"] = "1.0e6"
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        fit_nlsq_cmaes(_data("laminar_flow"), cfg)


def test_an_unreadable_analysis_mode_is_an_error_not_a_static_no_gap_fit():
    with pytest.raises(ValueError, match="bogus"):
        _resolve_gap_for_local_fit(_cfg("laminar_flow"), None, "bogus")


# --- resolvers --------------------------------------------------------------------------------
def test_gap_and_dt_come_from_the_configuration_and_a_data_difference_is_logged(caplog):
    cfg = _cfg("laminar_flow")
    gap = cfg.config["analyzer_parameters"]["geometry"]["stator_rotor_gap"]
    dt = cfg.config["analyzer_parameters"]["dt"]
    with caplog.at_level("WARNING"):
        assert _resolve_gap_for_local_fit(cfg, 123.0) == gap
        assert _resolve_dt_for_local_fit(cfg, 123.0) == dt
    assert caplog.text.count("differs from the configured") == 2
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert _resolve_gap_for_local_fit(cfg, gap) == gap
        assert _resolve_dt_for_local_fit(cfg, dt) == dt
        assert _resolve_gap_for_local_fit(cfg, "not a number") == gap
    assert "differs" not in caplog.text


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan"), 10**400, "fast", True])
def test_an_invalid_configured_dt_is_rejected(bad):
    cfg = _cfg("static_isotropic")
    cfg.config["analyzer_parameters"]["dt"] = bad
    with pytest.raises(InstrumentSettingsError, match="analyzer_parameters.dt"):
        _resolve_dt_for_local_fit(cfg)


# --- public local-fit route (fit_nlsq_jax) ----------------------------------------------------
def test_local_laminar_fit_without_gap_is_rejected_not_invented():
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        _normalize_data_to_object(_data("laminar_flow"), _cfg("laminar_flow", gap=False), _LOG)


def test_local_fit_without_configured_dt_is_rejected_even_if_the_data_has_one():
    with pytest.raises(InstrumentSettingsError, match="analyzer_parameters.dt"):
        _normalize_data_to_object(
            _data("static_isotropic"), _cfg("static_isotropic", dt=False), _LOG
        )


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan"), 10**400, "far"])
def test_local_laminar_invalid_gap_is_rejected(bad):
    cfg = _cfg("laminar_flow")
    cfg.config["analyzer_parameters"]["geometry"]["stator_rotor_gap"] = bad
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        _normalize_data_to_object(_data("laminar_flow"), cfg, _LOG)


def test_local_legacy_distance_is_reported_not_used_as_gap():
    cfg = _cfg("laminar_flow", gap=False)
    cfg.config.setdefault("experimental_data", {})["sample_detector_distance"] = 5.0e6
    with pytest.raises(InstrumentSettingsError, match="no longer read"):
        _normalize_data_to_object(_data("laminar_flow"), cfg, _LOG)


def test_local_gap_and_dt_are_the_configured_ones_not_the_data_ones():
    cfg = _cfg("laminar_flow")
    cfg.config["analyzer_parameters"]["geometry"]["stator_rotor_gap"] = 2.5e6
    obj = _normalize_data_to_object(_data("laminar_flow", L=123.0, dt=77.0), cfg, _LOG)
    assert obj.L == 2.5e6 and obj.dt == cfg.config["analyzer_parameters"]["dt"]
    assert (
        _normalize_data_to_object(_data("static_isotropic"), _cfg("static_isotropic"), _LOG).L
        == 0.0
    )


@pytest.mark.parametrize("bad", [-1.0, 0.0, float("nan"), float("inf"), 10**400, None])
def test_local_an_unusable_data_gap_is_ignored(bad):
    cfg = _cfg("laminar_flow")
    cfg.config["analyzer_parameters"]["geometry"]["stator_rotor_gap"] = 2.5e6
    assert _normalize_data_to_object(_data("laminar_flow", L=bad), cfg, _LOG).L == 2.5e6


def test_an_object_input_gets_the_configured_dt_and_gap_without_changing_the_callers_object():
    from types import SimpleNamespace

    cfg = _cfg("laminar_flow")
    cfg.config["analyzer_parameters"]["geometry"]["stator_rotor_gap"] = 2.5e6
    original = SimpleNamespace(**_data("laminar_flow", L=4e6, dt=0.5))
    out = _normalize_data_to_object(original, cfg, _LOG)
    assert out.L == 2.5e6 and out.dt == cfg.config["analyzer_parameters"]["dt"]
    assert original.L == 4e6 and original.dt == 0.5  # the caller's object is untouched


def test_an_object_input_without_a_configured_dt_is_rejected():
    from types import SimpleNamespace

    obj = SimpleNamespace(**_data("static_isotropic"))
    with pytest.raises(InstrumentSettingsError, match="analyzer_parameters.dt"):
        _normalize_data_to_object(obj, _cfg("static_isotropic", dt=False), _LOG)


@pytest.mark.parametrize("bad", [True, "0.1", float("nan"), 10**400, 0.0])
def test_the_dt_resolver_accepts_only_a_positive_finite_number(bad):
    cfg = {"analyzer_parameters": {"dt": bad}}
    with pytest.raises(InstrumentSettingsError, match="analyzer_parameters.dt"):
        _resolve_dt_for_local_fit(cfg)
    assert _resolve_dt_for_local_fit({"analyzer_parameters": {"dt": 0.25}}) == 0.25


def test_a_plain_dict_config_and_a_scalar_section_are_handled_like_a_config_manager():
    plain = {
        "analysis_mode": "laminar_flow",
        "analyzer_parameters": {"geometry": {"stator_rotor_gap": 2e6}},
    }
    assert _resolve_gap_for_local_fit(plain) == 2e6
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        _resolve_gap_for_local_fit({"analysis_mode": "laminar_flow", "analyzer_parameters": 3})
    with pytest.raises(InstrumentSettingsError, match="analyzer_parameters.dt"):
        _resolve_dt_for_local_fit({"analyzer_parameters": True})
