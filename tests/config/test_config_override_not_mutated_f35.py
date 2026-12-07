"""F35: ConfigManager must not write normalized fields into the caller's dict."""

from __future__ import annotations

import copy

from xpcsjax.config.manager import ConfigManager


def _base() -> dict:
    return {
        "analysis_mode": "static_isotropic",
        "experimental_data": {"data_folder_path": "/data", "data_file_name": "a.hdf"},
    }


def test_override_dict_is_not_mutated() -> None:
    base = _base()
    before = copy.deepcopy(base)
    ConfigManager(config_override=base)
    assert base == before


def test_two_managers_from_one_base_see_their_own_filename() -> None:
    base = _base()
    first = ConfigManager(config_override=base)
    base["experimental_data"]["data_file_name"] = "b.hdf"
    second = ConfigManager(config_override=base)
    assert first.config["experimental_data"]["file_path"].endswith("a.hdf")
    assert second.config["experimental_data"]["file_path"].endswith("b.hdf")
