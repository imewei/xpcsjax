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


def test_diagnostics_flag_accepts_legacy_enable_spelling():
    cfg = {"optimization": {"nlsq": {"diagnostics": {"enable": True}}}}
    assert _is_nlsq_diagnostics_enabled(cfg) is True


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "nan"])
def test_initial_parameter_values_reject_non_finite(bad):
    from types import SimpleNamespace

    from xpcsjax.optimization.nlsq.core import _load_initial_params_from_config

    cfg = SimpleNamespace(
        config={
            "initial_parameters": {
                "parameter_names": ["D0", "alpha", "D_offset"],
                "values": [1000.0, bad, 0.0],
            }
        }
    )
    with pytest.raises(ValueError, match="initial_parameters.values"):
        _load_initial_params_from_config(cfg, "static_isotropic", None)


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


@pytest.mark.parametrize(
    ("diagnostics", "expected"),
    [
        ({"enabled": False}, False),
        ({"enabled": True}, True),
        ({"enable": False}, False),
        ({"enabled": False, "enable": True}, False),  # ``enabled`` wins
        ({}, True),  # dataclass default
    ],
)
def test_nlsq_config_from_dict_reads_both_diagnostics_spellings(diagnostics, expected):
    from xpcsjax.optimization.nlsq.config import NLSQConfig

    cfg = NLSQConfig.from_dict({"diagnostics": diagnostics})
    assert cfg.enable_diagnostics is expected
    # The serialized form round-trips.
    assert NLSQConfig.from_dict(cfg.to_dict()).enable_diagnostics is expected


@pytest.mark.parametrize("mode", ["laminar_flow", "static_anisotropic", "static_isotropic"])
def test_shipped_template_with_null_values_gives_a_full_start(mode):
    from pathlib import Path

    import xpcsjax
    from xpcsjax.optimization.nlsq.core import (
        _get_param_names,
        _load_initial_params_from_config,
    )

    template = Path(xpcsjax.__file__).parent / "config" / "templates" / f"xpcsjax_{mode}.yaml"
    config = ConfigManager(str(template))
    assert config.config["initial_parameters"]["values"] is None

    params, _ = _load_initial_params_from_config(config, mode, None)

    assert sorted(params) == sorted(_get_param_names(mode))


def test_null_values_still_apply_per_angle_scaling():
    from types import SimpleNamespace

    from xpcsjax.optimization.nlsq.core import _load_initial_params_from_config

    scaling = {"contrast": [0.2, 0.3], "offset": [0.9, 1.0]}
    initial = {"parameter_names": ["D0"], "values": None, "per_angle_scaling": scaling}
    cfg = SimpleNamespace(config={"initial_parameters": initial})

    _, per_angle = _load_initial_params_from_config(cfg, "static_isotropic", None)

    assert per_angle == scaling


@pytest.mark.parametrize("section", [None, {"parameter_names": None, "values": [1.0]}])
def test_null_initial_parameters_fall_back(section):
    from types import SimpleNamespace

    from xpcsjax.optimization.nlsq.core import _load_initial_params_from_config

    cfg = SimpleNamespace(config={"initial_parameters": section})

    assert _load_initial_params_from_config(cfg, "static_isotropic", None) == (None, None)


@pytest.mark.parametrize("mode", ["laminar_flow", "static_anisotropic"])
def test_fit_runs_with_null_initial_values(mode):
    config = ConfigManager(config_override=_config(mode, extra_initial={"values": None}))

    result = fit_nlsq_jax(_synthetic_data(mode), config)

    assert np.all(np.isfinite(np.asarray(result.parameters)))


@pytest.mark.parametrize(
    "initial",
    [
        {"active_parameters": ["D0"]},
        {"parameter_names": ["D0"], "values": [1000.0]},
    ],
)
@pytest.mark.parametrize("mode", ["laminar_flow", "static_anisotropic"])
def test_fit_runs_when_some_parameters_have_no_value(mode, initial):
    import argparse

    from xpcsjax.cli.config_handling import apply_cli_overrides
    from xpcsjax.optimization.nlsq.core import _get_default_initial_params

    config = ConfigManager(config_override=_config(mode, extra_initial={"values": None, **initial}))
    apply_cli_overrides(config, argparse.Namespace(initial_D0=1000.0))

    result = fit_nlsq_jax(_synthetic_data(mode), config)

    parameters = np.asarray(result.parameters)
    assert np.all(np.isfinite(parameters))
    # alpha is not fitted in either case, so it stays at its built-in start.
    assert _get_default_initial_params(mode)["alpha"] in parameters


@pytest.mark.parametrize(
    "block", [None, {"parameter_names": ["D0", "alpha", "D_offset"]}], ids=["no-block", "no-values"]
)
def test_flag_leaves_the_scaling_start_alone(monkeypatch, block):
    import argparse
    import copy

    from xpcsjax.cli.config_handling import apply_cli_overrides
    from xpcsjax.optimization.nlsq import core

    mode = "static_isotropic"
    config = _config(mode)
    del config["initial_parameters"]
    if block is not None:
        config["initial_parameters"] = dict(
            block, per_angle_scaling={"contrast": [0.1], "offset": [1.0]}
        )
    data = _synthetic_data(mode)

    class _StopError(Exception):
        pass

    starts: list = []
    real = core._params_to_array

    def spy(params, analysis_mode):
        x0 = np.asarray(real(params, analysis_mode)).tolist()
        starts.append(dict(zip(core._get_param_names(analysis_mode), x0, strict=True)))
        raise _StopError

    monkeypatch.setattr(core, "_params_to_array", spy)
    for flags in ({}, {"initial_D0": 1234.0}):
        manager = ConfigManager(config_override=copy.deepcopy(config))
        apply_cli_overrides(manager, argparse.Namespace(**flags))
        with pytest.raises(_StopError):
            fit_nlsq_jax(data, manager)

    assert starts[1] == pytest.approx({**starts[0], "D0": 1234.0})
    # The loader alone (CMA-ES path) also matches its own unflagged fallback.
    loaded, per_angle = core._load_initial_params_from_config(manager, mode, data)
    defaults = core._get_default_initial_params(mode)
    assert (loaded["contrast"], loaded["offset"]) == (defaults["contrast"], defaults["offset"])
    assert per_angle is None
