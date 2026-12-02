"""Templates, drafts and validation: instrument settings are blank, never defaulted."""

from __future__ import annotations

import pytest
import yaml

from xpcsjax.cli import config_generator
from xpcsjax.cli.config_template import generate_config, validate_config_file
from xpcsjax.config import ConfigManager
from xpcsjax.config.instrument_settings import instrument_problems, require_instrument_settings
from xpcsjax.data.validators import validate_frame_range
from xpcsjax.service.config import template_dict, validate_config

MODES = ["static_anisotropic", "static_isotropic", "laminar_flow", "two_component"]


@pytest.mark.parametrize("mode", MODES)
def test_template_ships_every_instrument_setting_blank(mode):
    ap = template_dict(mode)["analyzer_parameters"]
    for key in ("dt", "start_frame", "end_frame", "frame_step", "time_unit"):
        assert key in ap and ap[key] is None
    assert ap["scattering"]["wavevector_q"] is None
    if mode == "laminar_flow":
        assert ap["geometry"]["stator_rotor_gap"] is None
    else:
        assert "geometry" not in ap


@pytest.mark.parametrize("mode", MODES)
def test_blank_template_is_incomplete_not_invalid(mode):
    missing, invalid, structural = instrument_problems(template_dict(mode))
    assert not invalid and not structural
    expected = 7 if mode == "laminar_flow" else 6
    assert len(missing) == expected


@pytest.mark.parametrize("mode", MODES)
def test_generated_draft_is_incomplete_and_validate_exits_zero(mode, tmp_path, capsys, monkeypatch):
    out = generate_config(mode, tmp_path / "c.yaml")
    report = validate_config_file(out)
    assert report.ok and report.status == "incomplete"
    assert "analyzer_parameters.dt" in report.incomplete

    monkeypatch.setattr("sys.argv", ["xpcsjax-config", "--validate", "--output", str(out)])
    with pytest.raises(SystemExit) as ei:
        config_generator.main()
    assert ei.value.code == 0
    text = capsys.readouterr().out
    assert "INCOMPLETE" in text and "analyzer_parameters.dt" in text


def test_validate_exits_nonzero_for_invalid_settings(tmp_path, monkeypatch):
    out = generate_config("static_isotropic", tmp_path / "c.yaml", dt=-1.0)
    report = validate_config_file(out)
    assert not report.ok and report.status == "invalid"
    monkeypatch.setattr("sys.argv", ["xpcsjax-config", "--validate", "--output", str(out)])
    with pytest.raises(SystemExit) as ei:
        config_generator.main()
    assert ei.value.code == 1


def test_validate_flags_old_key_location(tmp_path):
    out = generate_config("static_isotropic", tmp_path / "c.yaml")
    cfg = yaml.safe_load(out.read_text(encoding="utf-8"))
    cfg["temporal"] = {"dt": 0.1}
    out.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    report = validate_config_file(out)
    assert report.status == "invalid"
    assert any("analyzer_parameters.dt" in e for e in report.errors)


def test_validate_env_flag_does_not_skip_instrument_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("XPCSJAX_VALIDATE_CONFIG", "false")
    out = generate_config("static_isotropic", tmp_path / "c.yaml", dt=0.0)
    assert validate_config_file(out).status == "invalid"


def test_generate_config_fills_provided_values_and_leaves_the_rest_blank(tmp_path):
    out = generate_config(
        "laminar_flow",
        tmp_path / "c.yaml",
        q=0.03,
        dt=0.05,
        start_frame=2,
        time_length=500,
        frame_step=1,
        time_unit="seconds",
        gap=1.5e6,
    )
    s = require_instrument_settings(yaml.safe_load(out.read_text(encoding="utf-8")))
    assert (s.dt, s.start_frame, s.end_frame, s.q, s.gap) == (0.05, 2, 500, 0.03, 1.5e6)
    assert validate_config_file(out).status == "valid"

    partial = generate_config("laminar_flow", tmp_path / "p.yaml", dt=0.05)
    ap = yaml.safe_load(partial.read_text(encoding="utf-8"))["analyzer_parameters"]
    assert ap["dt"] == 0.05 and ap["end_frame"] is None and ap["scattering"]["wavevector_q"] is None


def test_gap_given_to_a_non_laminar_draft_is_not_written(tmp_path):
    out = generate_config("static_isotropic", tmp_path / "c.yaml", gap=1e6)
    assert "geometry" not in yaml.safe_load(out.read_text(encoding="utf-8"))["analyzer_parameters"]


def test_interactive_builder_asks_for_every_setting_with_no_defaults(monkeypatch):
    from xpcsjax.cli.config_template import interactive_builder

    answers = iter(["/d.h5", "0.02", "0.1", "1", "", "100", "1", "seconds", "2e6", "0", "./out"])
    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    cfg = interactive_builder("laminar_flow")
    ap = cfg["analyzer_parameters"]
    # The empty answer to end_frame re-asks; nothing is defaulted.
    assert sum("Ending frame" in p for p in prompts) == 2
    assert (ap["dt"], ap["start_frame"], ap["end_frame"], ap["frame_step"]) == (0.1, 1, 100, 1)
    assert ap["time_unit"] == "seconds" and ap["geometry"]["stator_rotor_gap"] == 2e6
    assert require_instrument_settings(cfg).n_frames == 100


def test_validate_config_reports_three_states():
    base = template_dict("static_isotropic")
    assert validate_config(base).status == "incomplete"
    assert validate_config(base).ok
    full = {
        **base,
        "analyzer_parameters": {
            "dt": 0.1,
            "start_frame": 1,
            "end_frame": 10,
            "frame_step": 1,
            "time_unit": "seconds",
            "scattering": {"wavevector_q": 0.02},
        },
    }
    assert validate_config(full).status == "valid"
    full["analyzer_parameters"]["dt"] = -1
    rep = validate_config(full)
    assert rep.status == "invalid" and not rep.ok


def test_fallback_config_carries_no_instrument_values(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    cm = ConfigManager(str(bad))
    assert cm.config["analyzer_parameters"] == {}


def test_validate_frame_range_rejects_minus_one_sentinel():
    assert validate_frame_range(1, -1)
    assert validate_frame_range(1, 0)
    assert validate_frame_range(1, 10) == []
