"""F35: ConfigManager must not write normalized fields into the caller's dict."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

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


def _paths(manager: ConfigManager) -> tuple[Path, str]:
    exp = manager.config["experimental_data"]
    return Path(exp["file_path"]), exp["data_file_name"]


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("experimental_data.data_file_name", "b.hdf", "/data/b.hdf"),
        ("experimental_data.data_folder_path", "/other", "/other/a.hdf"),
        ("experimental_data.file_path", "/new/c.hdf", "/new/c.hdf"),
    ],
)
def test_update_config_keeps_the_last_written_data_path(key, value, expected) -> None:
    # The loader prefers file_path, so a stale one silently loads the old file.
    manager = ConfigManager(config_override=_base())
    manager.update_config(key, value)
    assert _paths(manager) == (Path(expected), Path(expected).name)
    manager.update_config("analysis_mode", "static_anisotropic")
    assert _paths(manager) == (Path(expected), Path(expected).name)


def test_update_config_renames_a_file_path_only_config() -> None:
    manager = ConfigManager(
        config_override={
            "analysis_mode": "static_isotropic",
            "experimental_data": {"file_path": "/data/a.hdf"},
        }
    )
    manager.update_config("experimental_data.data_file_name", "b.hdf")
    assert _paths(manager) == (Path("/data/b.hdf"), "b.hdf")


def test_update_config_ignores_a_stale_lone_legacy_key() -> None:
    # file_path is what gets loaded, so a leftover name must not come back.
    manager = ConfigManager(
        config_override={
            "analysis_mode": "static_isotropic",
            "experimental_data": {"file_path": "/data/a.hdf", "data_file_name": "stale.hdf"},
        }
    )
    manager.update_config("experimental_data.data_folder_path", "/new")
    assert _paths(manager) == (Path("/new/a.hdf"), "a.hdf")
