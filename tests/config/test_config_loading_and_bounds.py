"""Regression coverage for file loading and homodyne holds."""

from pathlib import Path

import pytest

from xpcsjax.config.manager import ConfigManager
from xpcsjax.config.parameter_space import ParameterSpace
from xpcsjax.service.config import load_config


@pytest.mark.parametrize(
    ("filename", "content", "problem"),
    [
        ("bad.yaml", "x: [", "expected"),
        ("bad.json", "{", "Expecting"),
        ("bad.yml", "[]", "mapping"),
        ("bad.json", "null", "mapping"),
        ("empty.yaml", "", "mapping"),
    ],
)
@pytest.mark.parametrize("loader", [ConfigManager, load_config])
def test_bad_file(tmp_path: Path, filename, content, problem, loader):
    path = tmp_path / filename
    path.write_text(content)
    with pytest.raises(ValueError, match=f"(?s){filename}.*{problem}"):
        loader(path)


def test_reload_normalizes_mode(tmp_path: Path):
    path = tmp_path / "mode.yaml"
    path.write_text("analysis_mode: heterodyne")
    manager = ConfigManager(path)
    manager.load_config()
    assert manager.analysis_mode == "two_component"


def config_with_bound(**options):
    return {
        "analysis_mode": "static_isotropic",
        "initial_parameters": {
            "parameter_names": ["D0", "alpha", "D_offset"],
            "values": [100, -1, 3],
        },
        "parameter_space": {"bounds": [{"name": "D_offset", "min": 0, "max": 10, **options}]},
    }


@pytest.mark.parametrize(("options", "expected"), [({"value": 7}, 7), ({}, 3)])
def test_hold(options, expected):
    config = config_with_bound(vary=False, **options)
    manager = ConfigManager(config_override=config)
    bound = manager.get_parameter_bounds(["D_offset"])[0]
    assert (bound["min"], bound["max"]) == (expected, expected)
    assert ParameterSpace.from_config(config).get_bounds("D_offset") == (expected, expected)


def test_invalid_hold():
    with pytest.raises(ValueError, match="D_offset.*outside"):
        ConfigManager(
            config_override=config_with_bound(vary=False, value=11)
        ).get_parameter_bounds()


@pytest.mark.parametrize("options", [{}, {"vary": True}])
def test_unused_value(options, caplog):
    manager = ConfigManager(config_override=config_with_bound(value=7, **options))
    bound = manager.get_parameter_bounds(["D_offset"])[0]
    assert (bound["min"], bound["max"]) == (0, 10)
    assert "D_offset" in caplog.text and "ignored" in caplog.text


@pytest.mark.parametrize(
    "initial", [None, {"values": None}, {"parameter_names": ["D_offset"], "values": [None]}]
)
@pytest.mark.parametrize("options", [{}, {"value": None}])
def test_missing_hold_value(initial, options):
    config = config_with_bound(vary=False, **options)
    if initial is None:
        del config["initial_parameters"]
    else:
        config["initial_parameters"] = initial
    with pytest.raises(ValueError, match=r"D_offset.*set value.*initial_parameters.values"):
        ConfigManager(config_override=config).get_parameter_bounds()


def test_numeric_zero_holds():
    config = config_with_bound(vary=0, value=7)
    assert ParameterSpace.from_config(config).get_bounds("D_offset") == (7, 7)


def test_null_value_uses_initial():
    config = config_with_bound(vary=False, value=None)
    assert ParameterSpace.from_config(config).get_bounds("D_offset") == (3, 3)


@pytest.mark.parametrize("flag", ["false", 2, None])
def test_invalid_vary(flag):
    with pytest.raises(ValueError, match="D_offset.*vary.*expected a boolean"):
        ParameterSpace.from_config(config_with_bound(vary=flag))


def test_laminar_hold_resolves_initial_alias():
    config = {
        "analysis_mode": "laminar_flow",
        "initial_parameters": {"parameter_names": ["gamma_dot_0"], "values": [0.02]},
        "parameter_space": {
            "bounds": [{"name": "gamma_dot_t0", "min": 0, "max": 1, "vary": False}]
        },
    }
    bound = ConfigManager(config_override=config).get_parameter_bounds(["gamma_dot_t0"])[0]
    assert (bound["min"], bound["max"]) == (0.02, 0.02)
