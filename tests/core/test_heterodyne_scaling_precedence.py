"""A34: grouped parameters.scaling values win over the legacy scaling block (documented order)."""

import copy

from tests._instrument import fill_instrument_settings
from xpcsjax.core.heterodyne_model_stateful import HeterodyneModel


def _cfg(**extra):
    cfg = fill_instrument_settings({"analysis_mode": "two_component"}, q=0.01, end_frame=20)
    cfg.update(copy.deepcopy(extra))
    return cfg


def _initial(model):
    return float(model.scaling.contrast[0]), float(model.scaling.offset[0])


def test_grouped_values_win_over_legacy_block():
    model = HeterodyneModel.from_config(
        _cfg(
            scaling={"initial_contrast": 0.3, "initial_offset": 1.0},
            parameters={"scaling": {"contrast": {"value": 0.7}, "offset": {"value": 1.2}}},
        )
    )
    assert _initial(model) == (0.7, 1.2)
    assert model.param_manager.space.scaling_values == {"contrast": 0.7, "offset": 1.2}


def test_each_value_resolves_independently():
    model = HeterodyneModel.from_config(
        _cfg(
            scaling={"initial_contrast": 0.3, "initial_offset": 1.0},
            parameters={"scaling": {"contrast": {"value": 0.7}}},
        )
    )
    assert _initial(model) == (0.7, 1.0)


def test_legacy_only_config_is_preserved():
    model = HeterodyneModel.from_config(
        _cfg(scaling={"initial_contrast": 0.3, "initial_offset": 1.1})
    )
    assert _initial(model) == (0.3, 1.1)


def test_registry_default_when_nothing_given():
    model = HeterodyneModel.from_config(_cfg())
    space = model.param_manager.space.scaling_values
    assert _initial(model) == (space["contrast"], space["offset"])
