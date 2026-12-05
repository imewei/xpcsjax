"""A45: --plot-simulated-data validates instrument settings like the fit does."""

import pytest
import yaml

from xpcsjax.cli.main import main

BASE = {
    "analysis_mode": "static_isotropic",
    "analyzer_parameters": {
        "start_frame": 1,
        "end_frame": 6,
        "dt": 0.5,
        "frame_step": 1,
        "time_unit": "seconds",
        "scattering": {"wavevector_q": 0.0054},
    },
}


def _run(tmp_path, config):
    path = tmp_path / "sim.yaml"
    path.write_text(yaml.safe_dump(config))
    code = main(
        ["--config", str(path), "--plot-simulated-data", "--phi-angles", "0",
         "--output", str(tmp_path / "out")]
    )  # fmt: skip
    return code, list((tmp_path / "out").rglob("*.png"))


def _config(**analyzer):
    cfg = yaml.safe_load(yaml.safe_dump(BASE))
    cfg["analyzer_parameters"].update(analyzer)
    return cfg


def test_valid_config_still_renders_a_figure(tmp_path):
    code, figures = _run(tmp_path, _config())
    assert code == 0 and len(figures) == 1


def test_unsupported_frame_step_fails_without_a_figure(tmp_path):
    code, figures = _run(tmp_path, _config(frame_step=2))
    assert code != 0 and not figures


@pytest.mark.parametrize("key", ["dt", "frame_step", "time_unit", "end_frame"])
def test_missing_setting_fails_instead_of_using_a_default(tmp_path, key):
    cfg = _config()
    del cfg["analyzer_parameters"][key]
    code, figures = _run(tmp_path, cfg)
    assert code != 0 and not figures


def test_obsolete_temporal_section_is_not_a_fallback(tmp_path):
    cfg = _config()
    del cfg["analyzer_parameters"]["dt"]
    cfg["temporal"] = {"dt": 0.5, "time_length": 6}
    code, figures = _run(tmp_path, cfg)
    assert code != 0 and not figures
