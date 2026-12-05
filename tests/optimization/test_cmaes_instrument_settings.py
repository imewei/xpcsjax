"""A54: ``fit_nlsq_cmaes`` never invents dt or the laminar gap."""

import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.config.instrument_settings import InstrumentSettingsError
from xpcsjax.optimization.nlsq.core import fit_nlsq_cmaes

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


def _bare(mode, **drop):
    data = _synthetic_data(mode, n_t=6, n_phi=2)
    for key in ("dt", "L"):
        if key in drop or mode and drop.get("all"):
            data.pop(key, None)
    return data, ConfigManager(config_override=_config(mode, extra_top=_CMAES))


def test_laminar_without_dt_or_gap_is_rejected():
    data, cfg = _bare("laminar_flow", all=True)
    with pytest.raises(InstrumentSettingsError) as err:
        fit_nlsq_cmaes(data, cfg)
    assert "dt" in str(err.value) and "stator_rotor_gap" in str(err.value)


def test_laminar_with_dt_but_no_gap_is_rejected():
    data, cfg = _bare("laminar_flow", L=True)
    data["dt"] = 0.1
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        fit_nlsq_cmaes(data, cfg)


def test_static_without_dt_is_rejected_but_needs_no_gap():
    data, cfg = _bare("static_isotropic", all=True)
    with pytest.raises(InstrumentSettingsError) as err:
        fit_nlsq_cmaes(data, cfg)
    assert "dt" in str(err.value) and "stator_rotor_gap" not in str(err.value)


def test_static_with_explicit_dt_and_no_gap_still_fits():
    data, cfg = _bare("static_isotropic", L=True)
    data["dt"] = 0.1
    assert fit_nlsq_cmaes(data, cfg) is not None


def test_explicit_data_overrides_are_honoured_for_laminar():
    data, cfg = _bare("laminar_flow", all=True)
    data["dt"], data["L"] = 0.1, 1.0e6
    assert fit_nlsq_cmaes(data, cfg) is not None


def test_a_numeric_string_gap_is_rejected_here_as_on_the_local_route():
    data, cfg = _bare("laminar_flow", all=True)
    data["dt"], data["L"] = 0.1, "1.0e6"
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        fit_nlsq_cmaes(data, cfg)


def test_an_unreadable_analysis_mode_is_an_error_not_a_static_no_gap_fit():
    from xpcsjax.optimization.nlsq.core import _resolve_gap_for_local_fit

    cfg = ConfigManager(config_override=_config("laminar_flow"))
    with pytest.raises(ValueError, match="bogus"):
        _resolve_gap_for_local_fit(cfg, None, "bogus")


def test_static_ignores_an_invalid_gap_it_never_uses():
    data, cfg = _bare("static_isotropic", L=True)
    data["dt"], data["L"] = 0.1, "not a gap"
    assert fit_nlsq_cmaes(data, cfg) is not None


# --- public local-fit route (fit_nlsq_jax): same instrument-versus-distance policy -----------
def _local(mode, *, drop_L=True, config_extra=None, data_extra=None):
    data = _synthetic_data(mode, n_t=6, n_phi=2)
    if drop_L:
        data.pop("L", None)
    data.update(data_extra or {})
    return data, ConfigManager(config_override=_config(mode, extra_top=config_extra or {}))


def test_local_laminar_fit_without_gap_is_rejected_not_invented():
    from xpcsjax.optimization.nlsq.core import _normalize_data_to_object

    data, cfg = _local("laminar_flow")
    cfg.config.get("analyzer_parameters", {}).get("geometry", {}).pop("stator_rotor_gap", None)
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        _normalize_data_to_object(data, cfg, __import__("logging").getLogger("t"))


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan"), 10**400, "far"])
def test_local_laminar_invalid_gap_is_rejected(bad):
    from xpcsjax.optimization.nlsq.core import _normalize_data_to_object

    data, cfg = _local("laminar_flow")
    cfg.config.setdefault("analyzer_parameters", {}).setdefault("geometry", {})[
        "stator_rotor_gap"
    ] = bad
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        _normalize_data_to_object(data, cfg, __import__("logging").getLogger("t"))


def test_local_legacy_distance_is_reported_not_used_as_gap():
    from xpcsjax.optimization.nlsq.core import _normalize_data_to_object

    data, cfg = _local("laminar_flow")
    cfg.config.get("analyzer_parameters", {}).get("geometry", {}).pop("stator_rotor_gap", None)
    cfg.config.setdefault("experimental_data", {})["sample_detector_distance"] = 5.0e6
    with pytest.raises(InstrumentSettingsError, match="no longer read"):
        _normalize_data_to_object(data, cfg, __import__("logging").getLogger("t"))


def test_local_valid_gap_static_no_gap_and_explicit_data_gap_are_preserved():
    from xpcsjax.optimization.nlsq.core import _normalize_data_to_object

    log = __import__("logging").getLogger("t")
    data, cfg = _local("laminar_flow")
    gap = 2.5e6
    cfg.config.setdefault("analyzer_parameters", {}).setdefault("geometry", {})[
        "stator_rotor_gap"
    ] = gap
    assert _normalize_data_to_object(data, cfg, log).L == gap
    data, cfg = _local("laminar_flow", data_extra={"L": 123.0})
    assert _normalize_data_to_object(data, cfg, log).L == 123.0
    data, cfg = _local("static_isotropic")
    assert _normalize_data_to_object(data, cfg, log).L == 0.0


@pytest.mark.parametrize("bad", [-1.0, 0.0, float("nan"), float("inf"), 10**400])
def test_local_explicit_invalid_data_gap_is_rejected_for_laminar_but_ignored_for_static(bad):
    from xpcsjax.optimization.nlsq.core import _normalize_data_to_object

    log = __import__("logging").getLogger("t")
    data, cfg = _local("laminar_flow", data_extra={"L": bad})
    cfg.config.setdefault("analyzer_parameters", {}).setdefault("geometry", {})[
        "stator_rotor_gap"
    ] = 2.5e6
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        _normalize_data_to_object(data, cfg, log)
    data, cfg = _local("static_isotropic", data_extra={"L": bad})
    assert _normalize_data_to_object(data, cfg, log).L == 0.0


def test_local_explicit_none_gap_falls_back_to_configuration():
    from xpcsjax.optimization.nlsq.core import _normalize_data_to_object

    log = __import__("logging").getLogger("t")
    data, cfg = _local("laminar_flow", data_extra={"L": None})
    cfg.config.setdefault("analyzer_parameters", {}).setdefault("geometry", {})[
        "stator_rotor_gap"
    ] = 2.5e6
    assert _normalize_data_to_object(data, cfg, log).L == 2.5e6
    data, cfg = _local("laminar_flow", data_extra={"L": None})
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        _normalize_data_to_object(data, cfg, log)
