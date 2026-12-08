"""``--initial-*`` changes the flagged start value and nothing else."""

import argparse
import copy
from pathlib import Path

import pytest

import xpcsjax
from xpcsjax.cli.config_handling import apply_cli_overrides
from xpcsjax.config import ConfigManager

TEMPLATES = Path(xpcsjax.__file__).parent / "config" / "templates"
HOMODYNE = ["laminar_flow", "static_anisotropic", "static_isotropic"]
MODES = [*HOMODYNE, "two_component"]
# mode -> (CLI attribute, parameter, a second parameter that can be held)
FLAG = {mode: ("initial_D0", "D0", "alpha") for mode in HOMODYNE}
FLAG["two_component"] = ("initial_f0", "f0", "alpha_ref")


def _template(mode):
    return ConfigManager(str(TEMPLATES / f"xpcsjax_{mode}.yaml")).config


def _starts_and_fitted(config, mode):
    """Start value of every parameter and the fitted names, as the fit sees them."""
    manager = ConfigManager(config_override=copy.deepcopy(config))
    if mode == "two_component":
        from xpcsjax.config.heterodyne_parameter_manager import HeterodyneParameterManager

        heterodyne = HeterodyneParameterManager.from_config(manager.config)
        return heterodyne.get_parameter_dict(), list(heterodyne.varying_names)

    from xpcsjax.optimization.nlsq.core import _load_initial_params_from_config

    starts, _ = _load_initial_params_from_config(manager, mode, None)
    return starts, manager.get_active_parameters()


def _variant(mode, case):
    config = _template(mode)
    block = config["initial_parameters"]
    _, flagged, other = FLAG[mode]
    names = block["parameter_names"]
    if case in ("full", "partial", "full+active"):
        starts, _ = _starts_and_fitted(config, mode)
        values = {n: starts.get(n, 0.5) for n in names}
        values[other] = -0.25  # a value no default has
        if case == "partial":
            block["parameter_names"] = [flagged, other]
        block["values"] = [values[n] for n in block["parameter_names"]]
    if case.endswith("+active"):
        block["active_parameters"] = [flagged]
    if case == "null+fixed":
        block["fixed_parameters"] = {other: -0.25}
    return config


@pytest.mark.parametrize(
    "case", ["null", "full", "partial", "null+active", "full+active", "null+fixed"]
)
@pytest.mark.parametrize("mode", MODES)
def test_flag_changes_only_its_own_start(mode, case):
    attr, flagged, _ = FLAG[mode]
    config = _variant(mode, case)
    before, fitted_before = _starts_and_fitted(config, mode)
    requested = 0.123

    manager = ConfigManager(config_override=copy.deepcopy(config))
    apply_cli_overrides(manager, argparse.Namespace(**{attr: requested}))
    after, fitted_after = _starts_and_fitted(manager.config, mode)

    assert after == pytest.approx({**before, flagged: requested})
    assert fitted_after == fitted_before


def test_flag_matches_an_alias_in_the_yaml():
    config = _template("laminar_flow")
    block = config["initial_parameters"]
    block["parameter_names"] = ["D0", "alpha", "D_offset", "gamma_dot_0"]
    block["values"] = [1000.0, -1.0, 1.0, 0.01]
    manager = ConfigManager(config_override=config)

    apply_cli_overrides(manager, argparse.Namespace(initial_gamma_dot_t0=0.02))

    assert len(manager.config["initial_parameters"]["parameter_names"]) == 4
    starts, _ = _starts_and_fitted(manager.config, "laminar_flow")
    assert starts["gamma_dot_t0"] == 0.02


def test_flag_keeps_configured_scaling():
    config = _template("static_isotropic")
    block = config["initial_parameters"]
    block["parameter_names"] = ["D0", "alpha", "D_offset", "contrast"]
    block["values"] = [1000.0, -1.0, 1.0, 0.17]
    manager = ConfigManager(config_override=config)

    apply_cli_overrides(manager, argparse.Namespace(initial_D0=2000.0))

    starts, _ = _starts_and_fitted(manager.config, "static_isotropic")
    assert (starts["D0"], starts["contrast"]) == (2000.0, 0.17)


@pytest.mark.parametrize("section", ["parameters", "parameter_space"])
def test_flag_beats_a_two_component_value_read_after_the_flat_list(section):
    config = _template("two_component")
    if section == "parameters":
        config["parameters"] = {"velocity": {"v_beta": {"value": 0.4}, "v0": {"value": 7.0}}}
    else:
        entries = {e["name"]: e for e in config["parameter_space"]["bounds"]}
        entries["v_beta"]["value"], entries["v0"]["value"] = 0.4, 7.0
    manager = ConfigManager(config_override=config)

    apply_cli_overrides(manager, argparse.Namespace(initial_v_beta=0.7))

    starts, _ = _starts_and_fitted(manager.config, "two_component")
    assert (starts["beta"], starts["v0"]) == (0.7, 7.0)  # beta = v_beta
