"""Regression test for grouped-format value/bounds coercion (audit C10).

The grouped `parameters.{group}.{param}` branch of ParameterSpace.from_config
stored value/min/max without float() coercion, so YAML string scalars (e.g.
a quoted "458.3") propagated as str into space.values / space.bounds, unlike
the flat/list-format paths which coerce.
"""

from __future__ import annotations

import pytest

from xpcsjax.config.heterodyne_parameter_space import ParameterSpace


def test_grouped_format_coerces_string_scalars_to_float():
    config = {
        "parameters": {
            "velocity": {
                "v0": {"value": "458.3", "min": "0.0", "max": "1000.0", "vary": True},
            }
        }
    }
    space = ParameterSpace.from_config(config)

    assert isinstance(space.values["v0"], float)
    assert space.values["v0"] == 458.3
    lo, hi = space.bounds["v0"]
    assert isinstance(lo, float) and isinstance(hi, float)
    assert (lo, hi) == (0.0, 1000.0)


# --- Fix 1 regression: non-finite YAML numerics rejected at the coercion
# boundary instead of silently reaching the live NLSQ x0/bounds arrays -------


def test_grouped_format_rejects_nan_value():
    config = {"parameters": {"velocity": {"v0": {"value": "nan"}}}}
    with pytest.raises(ValueError, match="non-finite"):
        ParameterSpace.from_config(config)


def test_grouped_format_rejects_inf_bounds():
    config = {"parameters": {"velocity": {"v0": {"min": "-inf", "max": "1000.0"}}}}
    with pytest.raises(ValueError, match="non-finite"):
        ParameterSpace.from_config(config)


def test_parameter_space_bounds_list_rejects_nan():
    config = {"parameter_space": {"bounds": [{"name": "v_beta", "min": "nan", "max": "2.0"}]}}
    with pytest.raises(ValueError, match="non-finite"):
        ParameterSpace.from_config(config)


def test_parameter_space_bounds_list_rejects_inf_value():
    config = {
        "parameter_space": {
            "bounds": [{"name": "v_beta", "min": "-2.0", "max": "2.0", "value": "inf"}]
        }
    }
    with pytest.raises(ValueError, match="non-finite"):
        ParameterSpace.from_config(config)


def test_grouped_format_rejects_inverted_bounds():
    config = {"parameters": {"velocity": {"v0": {"min": "1000.0", "max": "0.0"}}}}
    with pytest.raises(ValueError, match="exceeds max"):
        ParameterSpace.from_config(config)


def test_parameter_space_bounds_list_rejects_inverted_bounds():
    config = {"parameter_space": {"bounds": [{"name": "v_beta", "min": "2.0", "max": "-2.0"}]}}
    with pytest.raises(ValueError, match="exceeds max"):
        ParameterSpace.from_config(config)


def test_equal_bounds_allowed():
    """min == max is a fixed parameter, not an error (mirrors the registry)."""
    config = {"parameters": {"velocity": {"v0": {"min": "50.0", "max": "50.0"}}}}
    assert ParameterSpace.from_config(config).bounds["v0"] == (50.0, 50.0)


def test_initial_parameters_flat_format_rejects_nan():
    config = {
        "initial_parameters": {
            "parameter_names": ["v0"],
            "values": ["nan"],
        }
    }
    with pytest.raises(ValueError, match="non-finite"):
        ParameterSpace.from_config(config)


# --- Debug-audit fix: grouped-format ingestion now applies
# _INBOUND_NAME_ALIAS (v_beta -> beta, phi0_het -> phi0), matching the flat
# initial_parameters / list-format bounds / tied_parameters paths that
# already did. Before the fix, using the public template names in grouped
# format raised "Unknown parameter key" -- a hard rejection of a documented,
# user-facing config shape. ------------------------------------------------


def test_grouped_format_accepts_public_velocity_alias():
    config = {"parameters": {"velocity": {"v_beta": {"value": "1.5", "vary": True}}}}
    space = ParameterSpace.from_config(config)
    assert space.values["beta"] == 1.5


def test_grouped_format_accepts_public_angle_alias():
    config = {"parameters": {"angle": {"phi0_het": {"value": "12.0", "vary": True}}}}
    space = ParameterSpace.from_config(config)
    assert space.values["phi0"] == 12.0


def test_grouped_format_rejects_alias_and_canonical_collision():
    """A config specifying both spellings of the same parameter must raise,
    not silently drop one (last-key-wins would hide a real config bug)."""
    config = {
        "parameters": {
            "velocity": {
                "beta": {"value": "1.0"},
                "v_beta": {"value": "2.0"},
            }
        }
    }
    with pytest.raises(ValueError, match="both an alias and its canonical name"):
        ParameterSpace.from_config(config)


def test_one_sided_bounds_merge_with_registry_default_grouped_and_list():
    """A lone min or max overrides that endpoint and keeps the other (homodyne parity)."""
    from xpcsjax.config.heterodyne_parameter_space import ParameterSpace

    base = ParameterSpace.from_config({}).bounds["D0_ref"]
    grouped = ParameterSpace.from_config({"parameters": {"reference": {"D0_ref": {"max": 5e3}}}})
    assert grouped.bounds["D0_ref"] == (base[0], 5e3)
    listed = ParameterSpace.from_config(
        {"parameter_space": {"bounds": [{"name": "D0_ref", "min": 10.0}]}}
    )
    assert listed.bounds["D0_ref"] == (10.0, base[1])
    with pytest.raises(ValueError, match="exceeds max"):
        ParameterSpace.from_config(
            {"parameters": {"reference": {"D0_ref": {"min": base[1] + 1.0}}}}
        )


def test_debug_logs_format_coerced_floats_not_raw_strings(caplog, monkeypatch):
    """A numeric string from YAML ("1e5") must not break %.6g in debug logs."""
    import logging

    errors: list[tuple] = []
    monkeypatch.setattr(logging.Handler, "handleError", lambda self, rec: errors.append(rec))
    config = {
        "initial_parameters": {
            "parameter_names": ["v0"],
            "values": ["1e2"],
            "fixed_parameters": {"v_offset": "0.5"},
        }
    }
    with caplog.at_level(logging.DEBUG, logger="xpcsjax.config.heterodyne_parameter_space"):
        space = ParameterSpace.from_config(config)
    assert "flat-format override" in caplog.text
    assert space.values["v0"] == 100.0
    assert errors == []
