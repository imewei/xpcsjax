"""Regressions for 2026-12-09 audit round 4 (batch C): null scalars, finite angles, aliases."""

from __future__ import annotations

import pytest

from xpcsjax.config.heterodyne_parameter_manager import HeterodyneParameterManager
from xpcsjax.config.parameter_manager import ParameterManager
from xpcsjax.config.types import AnalysisMode
from xpcsjax.data.memory_manager import AdvancedMemoryManager
from xpcsjax.data.xpcs_loader import XPCSConfigurationError, XPCSDataLoader
from xpcsjax.utils import logging as lm


@pytest.mark.parametrize("key", ["data_folder_path", "data_file_name"])
def test_null_required_experimental_data_scalar_is_configuration_error(tmp_path, key) -> None:
    exp = {"data_folder_path": str(tmp_path), "data_file_name": "dummy.npz"}
    exp[key] = None  # type: ignore[assignment]
    cfg = {
        "experimental_data": exp,
        "analyzer_parameters": {
            "dt": 0.1,
            "start_frame": 1,
            "end_frame": 6,
            "frame_step": 1,
            "time_unit": "seconds",
            "scattering": {"wavevector_q": 0.01},
        },
    }
    with pytest.raises(XPCSConfigurationError, match=key):
        XPCSDataLoader(config_dict=cfg, configure_logging=False)


@pytest.mark.parametrize(
    "key",
    [
        "warning_threshold",
        "critical_threshold",
        "monitoring_interval",
        "jax_cache_clear_cooldown_s",
    ],
)
def test_null_memory_scalars_use_defaults(key) -> None:
    mgr = AdvancedMemoryManager({"memory": {"enable_monitoring": False, key: None}})
    assert mgr._jax_cache_clear_cooldown_s == 60.0
    mon = mgr.pressure_monitor
    assert (mon.warning_threshold, mon.critical_threshold, mon.monitoring_interval) == (
        0.75,
        0.9,
        1.0,
    )


def test_phi_angles_non_finite_warns() -> None:
    from xpcsjax.cli.args_parser import create_parser, validate_args

    parser = create_parser()
    ok = parser.parse_args(["--config", __file__, "--phi-angles", "0,45,90"])
    assert not any("--phi-angles" in w for w in validate_args(ok))
    for bad in ("0,nan,90", "0,inf"):
        args = parser.parse_args(["--config", __file__, "--phi-angles", bad])
        assert any("--phi-angles" in w for w in validate_args(args))


def test_fractional_log_rotation_size_not_truncated(monkeypatch) -> None:
    mgr = lm.MinimalLogger()
    captured: dict = {}
    monkeypatch.setattr(mgr, "configure", lambda **kw: captured.update(kw) or None)
    mgr.configure_from_dict({"file": {"enabled": True, "max_size_mb": 0.5}})
    assert captured["max_size_mb"] == 0.5


def test_heterodyne_validate_physical_constraints_honours_aliases() -> None:
    pm = HeterodyneParameterManager.from_config({})
    canonical = pm.validate_physical_constraints({"beta": 3.0})
    aliased = pm.validate_physical_constraints({"v_beta": 3.0})
    assert canonical.warnings and aliased.warnings == canonical.warnings


def test_heterodyne_validate_physical_constraints_rejects_unknown_name() -> None:
    pm = HeterodyneParameterManager.from_config({})
    with pytest.raises(ValueError, match="not_a_param"):
        pm.validate_physical_constraints({"not_a_param": 1.0})


def test_duplicate_active_parameters_rejected() -> None:
    cfg = {"initial_parameters": {"active_parameters": ["D0", "D0", "alpha"]}}
    pm = ParameterManager(cfg, analysis_mode=AnalysisMode.STATIC_ISOTROPIC)
    with pytest.raises(ValueError, match="D0"):
        pm.get_active_parameters()
