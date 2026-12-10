"""Regressions for 2026-12-09 audit round 6 (batch B: findings 12-15, 17-19)."""

from __future__ import annotations

import os
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from xpcsjax.cli.config_handling import resolve_output_dir
from xpcsjax.config.physics_validators import ConstraintSeverity, validate_single_parameter
from xpcsjax.data.filtering_utils import XPCSDataFilter
from xpcsjax.data.memory_manager import AdvancedMemoryManager
from xpcsjax.data.phi_filtering import PhiAngleFilter
from xpcsjax.data.quality_controller import QualityControlConfig
from xpcsjax.device import cpu as device_cpu

# --- 12: QualityControlConfig type validation -------------------------------


def test_qc_config_null_and_bad_types_take_defaults() -> None:
    cfg = QualityControlConfig.from_config_dict(
        {
            "quality_control": {
                "pass_threshold": None,
                "warn_threshold": "high",
                "excellent_threshold": float("nan"),
                "enabled": None,
                "enable_raw_validation": "no",
                "repair_nan_values": "garbage",
                "parallel_validation": None,
            }
        }
    )
    assert cfg.pass_threshold == 50.0
    assert cfg.warn_threshold == 70.0
    assert cfg.excellent_threshold == 85.0
    assert cfg.enabled is True
    assert cfg.enable_raw_validation is False  # "no" parses as False
    assert cfg.repair_nan_values is False  # unrecognised string -> default
    assert cfg.parallel_validation is False


def test_qc_config_valid_values_kept() -> None:
    cfg = QualityControlConfig.from_config_dict(
        {"quality_control": {"pass_threshold": 60, "enabled": False}}
    )
    assert cfg.pass_threshold == 60.0
    assert cfg.enabled is False


# --- 13: XPCSDataFilter nulls -----------------------------------------------


def test_data_filter_null_scalars_use_defaults() -> None:
    f = XPCSDataFilter(
        {"data_filtering": {"enabled": None, "fallback_on_empty": None, "validation_level": None}}
    )
    assert f.enabled is False
    assert f.fallback_on_empty is True
    assert f.validation_level == "basic"


# --- 14: PhiAngleFilter nulls -----------------------------------------------


def test_phi_filter_null_flags_use_defaults() -> None:
    f = PhiAngleFilter(
        {
            "optimization_config": {
                "angle_filtering": {"enabled": None, "fallback_to_all_angles": None}
            }
        }
    )
    assert f.filtering_enabled is True
    assert f.fallback_enabled is True


# --- 15: AdvancedMemoryManager nulls ----------------------------------------


def test_memory_manager_null_flags_use_defaults() -> None:
    mgr = AdvancedMemoryManager({"memory": {"gc_optimization": None, "enable_monitoring": None}})
    try:
        assert mgr._gc_optimization_enabled is True
        assert mgr.pressure_monitor._monitoring_active is True
    finally:
        mgr.shutdown()


# --- 17: output dir expansion ------------------------------------------------


def test_output_dir_expands_user_and_vars(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows expanduser reads this
    monkeypatch.setenv("XPCS_OUT", str(tmp_path / "o"))
    args = Namespace(output=None)
    cm = SimpleNamespace(config={"output": {"directory": "~/results"}})
    assert resolve_output_dir(args, cm) == tmp_path / "results"
    cm = SimpleNamespace(config={"output": {"directory": "${XPCS_OUT}/x"}})
    assert resolve_output_dir(args, cm) == tmp_path / "o" / "x"
    cm = SimpleNamespace(config={"output_settings": {"output_dir": "~/legacy"}})
    assert resolve_output_dir(args, cm) == tmp_path / "legacy"
    cm = SimpleNamespace(config={"output": {"base_directory": "~/b", "directory": "d"}})
    assert resolve_output_dir(args, cm) == tmp_path / "b" / "d"


# --- 18: explicit num_threads clamp ------------------------------------------


@pytest.mark.parametrize("bad", [0, -4])
def test_cpu_hpc_explicit_nonpositive_threads_clamped(
    monkeypatch: pytest.MonkeyPatch, bad: int
) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES"):
        monkeypatch.setenv(var, "x")
    out = device_cpu.configure_cpu_hpc(num_threads=bad)
    assert out["threads_configured"] == 1
    assert os.environ["OMP_NUM_THREADS"] == "1"


# --- 19: per-angle scaling names ---------------------------------------------


@pytest.mark.parametrize(
    "name,value",
    [("contrast_0", 5.0), ("contrast_3", -0.1), ("offset_2", -1.0), ("offset_0", 0.0)],
)
def test_per_angle_scaling_names_hit_error_rules(name: str, value: float) -> None:
    v = validate_single_parameter(name, value, ConstraintSeverity.ERROR)
    assert len(v) == 1
    assert v[0].param == name
    assert v[0].severity == ConstraintSeverity.ERROR


def test_per_angle_scaling_valid_value_clean() -> None:
    assert validate_single_parameter("contrast_1", 0.5) == []
    assert validate_single_parameter("unknown_param_3", -9.0) == []
