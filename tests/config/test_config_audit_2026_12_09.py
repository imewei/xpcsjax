"""Regressions for the 2026-12-09 config audit (second batch)."""

from __future__ import annotations

import pytest

from xpcsjax.config import ConfigManager
from xpcsjax.config.heterodyne_parameter_space import HeterodyneParameterSpace


def test_midpoint_defaults_exclude_fixed_parameters() -> None:
    config = {
        "analysis_mode": "laminar_flow",
        "initial_parameters": {
            "parameter_names": ["D0", "alpha", "D_offset"],
            "values": None,
            "fixed_parameters": {"D_offset": 10.0},
        },
    }
    params = ConfigManager(config_override=config).get_initial_parameters()
    assert "D_offset" not in params
    assert {"D0", "alpha"} <= set(params)


@pytest.mark.parametrize(
    "parameters",
    [{"reference": [1, 2]}, {"reference": 3}, [{"reference": {}}], "x"],
)
def test_heterodyne_malformed_parameters_section_raises_value_error(parameters) -> None:
    with pytest.raises(ValueError, match="parameters"):
        HeterodyneParameterSpace.from_config({"parameters": parameters})
