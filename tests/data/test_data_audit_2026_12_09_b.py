"""Regressions for the 2026-12-09 data-module audit, second batch."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from xpcsjax.data.filtering_utils import XPCSDataFilter
from xpcsjax.data.phi_filtering import PhiAngleFilter
from xpcsjax.data.preprocessing import PreprocessingPipeline
from xpcsjax.data.quality_controller import QualityControlConfig
from xpcsjax.data.validators import validate_by_rules
from xpcsjax.data.xpcs_loader import XPCSDataLoader


def _preproc_data() -> dict:
    return {"c2_exp": np.ones((1, 4, 4)), "t1": np.arange(4.0), "t2": np.arange(4.0)}


def test_provenance_write_failure_is_non_fatal(monkeypatch) -> None:
    loader = XPCSDataLoader.__new__(XPCSDataLoader)
    loader.config = {"preprocessing": {"enabled": True, "save_provenance": True}}

    def _boom() -> str:
        raise PermissionError("read-only data folder")

    data = _preproc_data()
    ok = SimpleNamespace(
        success=True, stage_results={}, provenance=SimpleNamespace(warnings=[]), data=data
    )
    monkeypatch.setattr(PreprocessingPipeline, "process", lambda self, d: ok)
    monkeypatch.setattr(loader, "_get_provenance_path", _boom)
    assert loader._apply_preprocessing_pipeline(data) is data


@pytest.mark.parametrize("section", [None, [1, 2], "x"])
def test_validate_by_rules_non_mapping_section(section) -> None:
    assert validate_by_rules({"data_filtering": section}, "data_filtering") == []


@pytest.mark.parametrize("value", [False, None, "off", "Disabled"])
def test_auto_repair_off_spellings_disable_repair(value) -> None:
    cfg = QualityControlConfig.from_config_dict({"quality_control": {"auto_repair": value}})
    assert cfg.auto_repair == "disabled"


def test_auto_repair_true_and_case() -> None:
    assert QualityControlConfig.from_config_dict(
        {"quality_control": {"auto_repair": True}}
    ).auto_repair == ("conservative")
    assert QualityControlConfig.from_config_dict(
        {"quality_control": {"auto_repair": "AGGRESSIVE"}}
    ).auto_repair == ("aggressive")


@pytest.mark.parametrize(
    "cfg",
    [
        {"optimization_config": None},
        {"optimization_config": {"angle_filtering": None}},
        {"optimization_config": {"angle_filtering": {"target_ranges": [{"min_angle": None}]}}},
    ],
)
def test_phi_filter_null_sections_and_bounds(cfg) -> None:
    f = PhiAngleFilter(cfg)
    assert f.target_ranges


def test_phi_filter_default_ranges_not_aliased() -> None:
    f = PhiAngleFilter({})
    assert f.target_ranges is not PhiAngleFilter.DEFAULT_TARGET_RANGES
    f.target_ranges.append((0.0, 1.0))
    assert (0.0, 1.0) not in PhiAngleFilter.DEFAULT_TARGET_RANGES
    assert f.get_angle_statistics(np.array([0.0, 10.0]))["target_ranges"] is not f.target_ranges


def test_data_filter_null_sections() -> None:
    XPCSDataFilter({"data_filtering": None})
    XPCSDataFilter({"data_filtering": {"combine_criteria": None}})
