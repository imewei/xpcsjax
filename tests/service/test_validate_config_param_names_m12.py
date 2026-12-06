"""M12: malformed initial_parameters.parameter_names / section are reported, not mis-parsed."""

from __future__ import annotations

import copy

import pytest

from xpcsjax.config import ConfigManager
from xpcsjax.service.config import template_dict, validate_config


@pytest.mark.parametrize("bad", ["D0", 5, {"a": 1}, [1, 2], ["D0", None]])
def test_validate_rejects_non_string_list_names(bad):
    cfg = copy.deepcopy(template_dict("laminar_flow"))
    cfg["initial_parameters"]["parameter_names"] = bad
    report = validate_config(cfg)
    assert not report.ok
    assert any("parameter_names" in e for e in report.errors)
    # a bare string must not be split into per-character "not used by mode" warnings
    assert not any("'D'" in w for w in report.warnings)


def test_validate_null_names_still_allowed():
    cfg = copy.deepcopy(template_dict("laminar_flow"))
    cfg["initial_parameters"]["parameter_names"] = None
    cfg["initial_parameters"]["values"] = None
    assert not any("parameter_names" in e for e in validate_config(cfg).errors)


@pytest.mark.parametrize("bad", ["x", [1.0], 3.5])
def test_get_initial_parameters_rejects_non_mapping_section(bad):
    cfg = copy.deepcopy(template_dict("laminar_flow"))
    cfg["initial_parameters"] = bad
    with pytest.raises(ValueError, match="initial_parameters"):
        ConfigManager(config_override=cfg).get_initial_parameters()


@pytest.mark.parametrize("section", [None, {}])
def test_missing_section_keeps_midpoint_defaults(section):
    cfg = copy.deepcopy(template_dict("laminar_flow"))
    cfg["initial_parameters"] = section
    assert ConfigManager(config_override=cfg).get_initial_parameters()


def test_validate_reports_integer_beyond_float_range_instead_of_raising():
    cfg = copy.deepcopy(template_dict("static_isotropic"))
    cfg["initial_parameters"]["values"] = [10**400, 0, 0]
    report = validate_config(cfg)
    assert not report.ok
    assert any("is not numeric" in e for e in report.errors), report.errors
