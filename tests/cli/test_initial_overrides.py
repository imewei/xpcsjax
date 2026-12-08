"""``--initial-*`` changes the flagged start value and nothing else."""

import argparse
import copy
import logging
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

    starts, _ = _load_initial_params_from_config(manager, mode)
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
    config["initial_parameters"] = {"parameter_names": ["v_beta"], "values": [0.5]}
    manager = ConfigManager(config_override=config)

    apply_cli_overrides(manager, argparse.Namespace(initial_v_beta=0.7))

    starts, _ = _starts_and_fitted(manager.config, "two_component")
    assert (starts["beta"], starts["v0"]) == (0.7, 7.0)  # beta = v_beta


def _run(mode, block, extra=None, **flags):
    config = _template(mode)
    config["initial_parameters"] = block
    config.update(extra or {})
    manager = ConfigManager(config_override=config)
    apply_cli_overrides(manager, argparse.Namespace(**flags))
    return _starts_and_fitted(manager.config, mode)[0]


_STATIC = {"parameter_names": ["D0", "alpha", "D_offset"], "values": [1000.0, -1.0, 1.0]}


def test_flag_for_a_fitted_name_missing_from_the_list():
    block = {"parameter_names": ["alpha"], "values": [-1.0], "active_parameters": ["D0", "alpha"]}
    assert _run("static_isotropic", block, initial_D0=5.0)["D0"] == 5.0


def test_values_without_names_stay_ignored():
    starts = _run("static_isotropic", {"values": [1.0, 2.0, 3.0]}, initial_D0=5.0)
    assert (starts["D0"], starts["alpha"]) == (5.0, -1.5)


def test_null_valued_list_from_another_mode_is_replaced():
    block = {"parameter_names": ["D0", "alpha", "D_offset", "zzz"], "values": None}
    block["active_parameters"] = ["D0", "alpha", "D_offset"]
    assert _run("static_isotropic", block, initial_D0=5.0)["D0"] == 5.0


@pytest.mark.parametrize(
    "block",
    [
        {"parameter_names": ["f0", "alpha_ref"], "values": [0.3, 0.0]},
        {"parameter_names": ["v0"], "values": [7.0], "active_parameters": ["beta", "v0"]},
    ],
    ids=["short-list", "internal-name-active"],
)
def test_two_component_flag_follows_the_fitted_set(block):
    assert _run("two_component", block, initial_v_beta=0.7)["beta"] == 0.7


def _bounds(config, name):
    return next(e for e in config["parameter_space"]["bounds"] if e["name"] == name)


def _initial(**keys):
    return lambda config: config["initial_parameters"].update(keys)


# case -> (mode, how to hold the parameter, flag that must then do nothing)
UNFITTED = {
    "not-active": ("static_isotropic", _initial(active_parameters=["alpha"]), "initial_D0"),
    "fixed": ("static_isotropic", _initial(fixed_parameters={"D0": 900.0}), "initial_D0"),
    "equal-bounds": (
        "static_isotropic",
        lambda c: _bounds(c, "D0").update(min=900.0, max=900.0),
        "initial_D0",
    ),
    "two-vary-false-grouped": (
        "two_component",
        lambda c: c.update(parameters={"velocity": {"v0": {"value": 9.0, "vary": False}}}),
        "initial_v0",
    ),
    "two-vary-false-bounds": (
        "two_component",
        lambda c: _bounds(c, "v0").update(value=9.0, vary=False),
        "initial_v0",
    ),
    "two-fixed": ("two_component", _initial(fixed_parameters={"v0": 9.0}), "initial_v0"),
    "two-equal-bounds": (
        "two_component",
        lambda c: _bounds(c, "v0").update(min=9.0, max=9.0),
        "initial_v0",
    ),
    "two-tied": ("two_component", _initial(tied_parameters={"f1": "f2"}), "initial_f1"),
    # --initial-beta / --initial-phi0 are laminar_flow flags, not v_beta / phi0_het
    "two-laminar-beta": ("two_component", _initial(), "initial_beta"),
    "two-laminar-phi0": ("two_component", _initial(), "initial_phi0"),
}


@pytest.mark.parametrize("case", sorted(UNFITTED))
def test_flag_on_an_unfitted_parameter_changes_nothing_and_warns(case, caplog):
    mode, hold, attr = UNFITTED[case]
    config = _template(mode)
    hold(config)
    manager = ConfigManager(config_override=config)
    before = copy.deepcopy(manager.config)

    with caplog.at_level(logging.WARNING):
        apply_cli_overrides(manager, argparse.Namespace(**{attr: 0.5}))

    assert manager.config == before
    assert "ignored" in caplog.text


@pytest.mark.parametrize(
    "block",
    [
        {"parameter_names": ["D0", "alhpa", "D_offset"], "values": [1000.0, -1.2, 3.0]},
        {"active_parameters": ["D0", "alhpa"]},
    ],
    ids=["parameter_names", "active_parameters"],
)
def test_misspelled_name_stops_the_run(block):
    with pytest.raises(ValueError, match="alhpa"):
        _run("static_isotropic", block, initial_D0=5.0)


def test_homodyne_does_not_read_two_component_aliases():
    names = ["D0", "alpha", "D_offset", "gamma_dot_t0", "beta", "gamma_dot_t_offset", "phi0"]
    block = {"parameter_names": [*names, "phi0_het"], "values": [1e3, -1, 1, 0.01, 0, 0, 1, 2]}
    starts = _run("laminar_flow", block, initial_D0=5.0)
    assert (starts["D0"], starts["phi0"]) == (5.0, 1.0)


def test_a_longer_mode_list_still_loads():
    starts = _run(
        "static_isotropic",
        {"parameter_names": [*_STATIC["parameter_names"], "beta"], "values": [9.0, -1.0, 1.0, 0.2]},
        initial_alpha=-0.5,
    )
    assert (starts["D0"], starts["alpha"]) == (9.0, -0.5)
