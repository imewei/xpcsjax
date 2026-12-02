"""The loader takes dt, frames and q from the configuration only."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from tests._instrument import loader_settings
from xpcsjax.data.xpcs_loader import XPCSConfigurationError, XPCSDataLoader


def _cfg(tmp_path, **ap):
    base = {
        "dt": 0.1,
        "start_frame": 1,
        "end_frame": 4,
        "frame_step": 1,
        "time_unit": "seconds",
        "scattering": {"wavevector_q": 0.02},
    }
    base.update(ap)
    return {
        "experimental_data": {"data_folder_path": str(tmp_path), "data_file_name": "x.h5"},
        "analyzer_parameters": base,
    }


def test_complete_settings_load_without_a_gap(tmp_path):
    loader = XPCSDataLoader(config_dict=_cfg(tmp_path))
    assert (loader.settings.dt, loader.settings.q, loader.settings.gap) == (0.1, 0.02, None)


@pytest.mark.parametrize("key", ["dt", "start_frame", "end_frame", "frame_step", "time_unit"])
def test_missing_setting_is_an_error_naming_the_key(tmp_path, key):
    cfg = _cfg(tmp_path)
    del cfg["analyzer_parameters"][key]
    with pytest.raises(XPCSConfigurationError, match=f"analyzer_parameters.{key}"):
        XPCSDataLoader(config_dict=cfg)


def test_missing_q_is_an_error(tmp_path):
    cfg = _cfg(tmp_path)
    del cfg["analyzer_parameters"]["scattering"]
    with pytest.raises(XPCSConfigurationError, match="wavevector_q"):
        XPCSDataLoader(config_dict=cfg)


def test_end_frame_minus_one_is_rejected(tmp_path):
    with pytest.raises(XPCSConfigurationError, match="-1"):
        XPCSDataLoader(config_dict=_cfg(tmp_path, end_frame=-1))


def test_root_level_dt_is_an_old_location_error(tmp_path):
    cfg = _cfg(tmp_path)
    del cfg["analyzer_parameters"]["dt"]
    cfg["dt"] = 0.1
    with pytest.raises(XPCSConfigurationError, match="analyzer_parameters.dt"):
        XPCSDataLoader(config_dict=cfg)


def _bare(q):
    loader = XPCSDataLoader.__new__(XPCSDataLoader)
    loader.settings = loader_settings(q=q)
    return loader


def test_closest_q_has_no_distance_limit_and_reports_the_difference(caplog):
    with caplog.at_level(logging.INFO, logger="xpcsjax.data.xpcs_loader"):
        idx = _bare(0.5)._select_optimal_wavevector(np.array([0.01, 0.02, 0.03]))
    assert idx == 2  # 0.47 away: still selected
    assert "deviation: 0.470000" in caplog.text


def test_closest_q_tie_takes_the_first():
    assert _bare(0.5)._select_optimal_wavevector(np.array([0.25, 0.75])) == 0
