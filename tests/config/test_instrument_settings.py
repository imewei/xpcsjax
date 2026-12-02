"""The instrument settings checker: values come from the configuration only."""

from __future__ import annotations

import copy
import json
import math

import pytest

from xpcsjax.config import ConfigManager
from xpcsjax.config.instrument_settings import (
    InstrumentSettings,
    InstrumentSettingsError,
    instrument_problems,
    require_instrument_settings,
)


def _cfg(mode: str = "laminar_flow", **overrides) -> dict:
    ap: dict = {
        "dt": 0.1,
        "start_frame": 1,
        "end_frame": 100,
        "frame_step": 1,
        "time_unit": "seconds",
        "scattering": {"wavevector_q": 0.0237},
        "geometry": {"stator_rotor_gap": 2000000.0},
    }
    ap.update(overrides)
    return {"analysis_mode": mode, "analyzer_parameters": ap}


def test_valid_laminar_returns_all_settings():
    s = require_instrument_settings(_cfg())
    assert isinstance(s, InstrumentSettings)
    assert (s.dt, s.start_frame, s.end_frame, s.q, s.gap) == (0.1, 1, 100, 0.0237, 2000000.0)
    assert s.n_frames == 100


@pytest.mark.parametrize("mode", ["static_anisotropic", "static_isotropic", "two_component"])
def test_gap_not_required_outside_laminar_flow_and_reported_none(mode):
    cfg = _cfg(mode)
    del cfg["analyzer_parameters"]["geometry"]
    assert require_instrument_settings(cfg).gap is None


def test_gap_given_outside_laminar_is_ignored():
    cfg = _cfg("static_isotropic")
    cfg["analyzer_parameters"]["geometry"] = {"stator_rotor_gap": -5}
    assert require_instrument_settings(cfg).gap is None


def test_gap_required_for_laminar_flow():
    cfg = _cfg()
    del cfg["analyzer_parameters"]["geometry"]
    with pytest.raises(
        InstrumentSettingsError, match="analyzer_parameters.geometry.stator_rotor_gap"
    ):
        require_instrument_settings(cfg)


def test_every_missing_key_is_named_in_one_error():
    cfg = {"analysis_mode": "laminar_flow", "analyzer_parameters": {}}
    with pytest.raises(InstrumentSettingsError) as ei:
        require_instrument_settings(cfg)
    for key in (
        "dt",
        "start_frame",
        "end_frame",
        "frame_step",
        "time_unit",
        "analyzer_parameters.scattering.wavevector_q",
        "analyzer_parameters.geometry.stator_rotor_gap",
    ):
        assert key in str(ei.value)
    assert len(ei.value.missing) == 7


def test_blank_values_count_as_missing():
    cfg = _cfg(dt=None, start_frame="", end_frame=None)
    missing, _invalid, _structural = instrument_problems(cfg)
    assert {
        "analyzer_parameters.dt",
        "analyzer_parameters.start_frame",
        "analyzer_parameters.end_frame",
    } <= set(missing)


@pytest.mark.parametrize(
    "key,value",
    [
        ("dt", 0),
        ("dt", -0.1),
        ("dt", math.nan),
        ("dt", math.inf),
        ("dt", True),
        ("dt", "0.1"),
        ("start_frame", 0),
        ("start_frame", 1.5),
        ("start_frame", True),
        ("end_frame", -1),
        ("end_frame", 0),
        ("end_frame", 1),  # == start_frame
        ("end_frame", 50.5),
        ("frame_step", 2),
        ("time_unit", "ms"),
    ],
)
def test_invalid_values_are_rejected_with_the_key_named(key, value):
    with pytest.raises(InstrumentSettingsError) as ei:
        require_instrument_settings(_cfg(**{key: value}))
    assert f"analyzer_parameters.{key}" in str(ei.value)


def test_end_frame_must_exceed_start_frame():
    with pytest.raises(InstrumentSettingsError, match="end_frame"):
        require_instrument_settings(_cfg(start_frame=10, end_frame=10))


def test_integral_float_frames_from_yaml_are_not_accepted_as_bool_but_ints_ok():
    s = require_instrument_settings(_cfg(start_frame=2, end_frame=7))
    assert s.n_frames == 6


@pytest.mark.parametrize("bad", [0, -1.0, math.nan, True, "0.02"])
def test_q_must_be_finite_positive_number(bad):
    cfg = _cfg()
    cfg["analyzer_parameters"]["scattering"]["wavevector_q"] = bad
    with pytest.raises(InstrumentSettingsError, match="wavevector_q"):
        require_instrument_settings(cfg)


@pytest.mark.parametrize("bad", [0, -2.0, math.inf, True])
def test_gap_must_be_finite_positive_when_required(bad):
    cfg = _cfg()
    cfg["analyzer_parameters"]["geometry"]["stator_rotor_gap"] = bad
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        require_instrument_settings(cfg)


@pytest.mark.parametrize(
    "mutate,old,new",
    [
        (lambda c: c.update(temporal={"dt": 0.1}), "temporal.dt", "analyzer_parameters.dt"),
        (lambda c: c.update(dt=0.1), "dt", "analyzer_parameters.dt"),
        (
            lambda c: c.setdefault("experimental_data", {}).update(dt=0.1),
            "experimental_data.dt",
            "analyzer_parameters.dt",
        ),
        (
            lambda c: c["analyzer_parameters"].update(temporal={"dt": 0.1}),
            "analyzer_parameters.temporal.dt",
            "analyzer_parameters.dt",
        ),
        (
            lambda c: c.update(scattering={"wavevector_q": 0.02}),
            "scattering.wavevector_q",
            "analyzer_parameters.scattering.wavevector_q",
        ),
        (
            lambda c: c["analyzer_parameters"].update(wavevector_q=0.02),
            "analyzer_parameters.wavevector_q",
            "analyzer_parameters.scattering.wavevector_q",
        ),
        (
            lambda c: c.setdefault("experimental_data", {}).update(
                geometry={"stator_rotor_gap": 1.0}
            ),
            "experimental_data.geometry.stator_rotor_gap",
            "analyzer_parameters.geometry.stator_rotor_gap",
        ),
        (
            lambda c: c.update(temporal={"time_length": 100}),
            "temporal.time_length",
            "analyzer_parameters.end_frame",
        ),
        (
            lambda c: c.update(temporal={"t_start": 1}),
            "temporal.t_start",
            "analyzer_parameters.start_frame",
        ),
    ],
)
def test_old_key_locations_error_naming_the_accepted_key(mutate, old, new):
    cfg = _cfg()
    mutate(cfg)
    with pytest.raises(InstrumentSettingsError) as ei:
        require_instrument_settings(cfg)
    assert old in str(ei.value)
    assert new in str(ei.value)


def test_root_scattering_section_without_q_is_fine():
    cfg = _cfg()
    cfg["scattering"] = {"phi_angles": [0.0, 90.0]}
    require_instrument_settings(cfg)


def test_sample_detector_distance_is_not_a_gap_substitute():
    cfg = _cfg()
    del cfg["analyzer_parameters"]["geometry"]
    cfg["experimental_data"] = {"sample_detector_distance": 5e6}
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        require_instrument_settings(cfg)


def test_mode_argument_overrides_and_synonyms_resolve():
    cfg = _cfg("heterodyne")
    del cfg["analyzer_parameters"]["geometry"]
    assert require_instrument_settings(cfg).gap is None
    cfg2 = _cfg("laminar_flow")
    del cfg2["analyzer_parameters"]["geometry"]
    assert require_instrument_settings(cfg2, "static_isotropic").gap is None


def test_unresolvable_mode_is_an_error_naming_analysis_mode():
    cfg = _cfg()
    del cfg["analysis_mode"]
    with pytest.raises(InstrumentSettingsError, match="analysis_mode"):
        require_instrument_settings(cfg)


def test_config_manager_mapping_and_json_behave_identically(tmp_path):
    good = _cfg()
    bad = _cfg(dt=-1)
    for raw, ok in ((good, True), (bad, False)):
        via_json = json.loads(json.dumps(raw))
        path = tmp_path / ("c.yaml")
        import yaml

        path.write_text(yaml.safe_dump(copy.deepcopy(raw)))
        mgr = ConfigManager(str(path))
        for source in (raw, via_json, mgr):
            if ok:
                assert require_instrument_settings(source).dt == 0.1
            else:
                with pytest.raises(InstrumentSettingsError):
                    require_instrument_settings(source)


def test_validate_env_flag_does_not_skip_the_check(monkeypatch):
    monkeypatch.setenv("XPCSJAX_VALIDATE_CONFIG", "false")
    with pytest.raises(InstrumentSettingsError):
        require_instrument_settings(_cfg(dt=0))


def test_error_is_a_value_error_with_grouped_lists():
    with pytest.raises(ValueError) as ei:
        require_instrument_settings(_cfg(dt=None, end_frame=-1))
    err = ei.value
    assert isinstance(err, InstrumentSettingsError)
    assert err.missing == ("analyzer_parameters.dt",)
    assert any("end_frame" in s for s in err.invalid)


def test_need_gap_false_makes_mode_optional_and_gap_none():
    cfg = _cfg()
    del cfg["analysis_mode"]
    del cfg["analyzer_parameters"]["geometry"]
    assert require_instrument_settings(cfg, need_gap=False).gap is None


def test_need_gap_true_requires_gap_in_any_mode():
    cfg = _cfg("static_isotropic")
    del cfg["analyzer_parameters"]["geometry"]
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        require_instrument_settings(cfg, need_gap=True)
