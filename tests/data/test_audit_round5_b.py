"""Regressions for 2026-12-09 audit round 5 (batch B)."""

from __future__ import annotations

import json
import logging
import math

import numpy as np
import pytest

from xpcsjax.config.manager import ConfigManager
from xpcsjax.config.parameter_manager import ParameterManager
from xpcsjax.data.angle_filtering import (
    apply_angle_filtering,
    apply_angle_filtering_for_optimization,
    apply_angle_filtering_for_plot,
)
from xpcsjax.data.quality_controller import DataQualityController
from xpcsjax.data.validation import ValidationIssue
from xpcsjax.utils.logging import JSONFormatter


def test_non_finite_issue_cleared_by_nan_repair() -> None:
    qc = DataQualityController({"quality_control": {"enabled": True}})
    issue = ValidationIssue(
        severity="error",
        category="data_quality",
        message="Non-finite values found in c2_exp: 3 values",
        recommendation="",
    )
    assert qc._issue_was_repaired(issue, ["Repaired NaN values in c2_exp"])


def _null_bound_config() -> dict:
    return {
        "phi_filtering": {
            "enabled": True,
            "target_ranges": [{"min_angle": None, "max_angle": 10.0}],
        }
    }


def test_null_angle_bound_apply_angle_filtering() -> None:
    phi = np.array([-20.0, 0.0, 5.0, 50.0])
    c2 = np.zeros((4, 2, 2))
    idx, _, _ = apply_angle_filtering(phi, c2, _null_bound_config())
    assert idx == [0, 1, 2]


def test_null_angle_bound_for_optimization_and_plot() -> None:
    phi = np.array([-20.0, 0.0, 5.0, 50.0])
    c2 = np.zeros((4, 2, 2))
    data = {"phi_angles_list": phi, "c2_exp": c2}
    out = apply_angle_filtering_for_optimization(data, _null_bound_config())
    assert len(out["phi_angles_list"]) == 3
    idx, _, _ = apply_angle_filtering_for_plot(phi, c2, {"config": _null_bound_config()})
    assert idx == [0, 1, 2]


def test_config_generator_reports_oserror(tmp_path, monkeypatch, capsys) -> None:
    from xpcsjax.cli import config_generator as cg

    def boom(**_kw):
        raise PermissionError("read-only filesystem")

    monkeypatch.setattr(cg, "generate_config", boom)
    out = tmp_path / "cfg.yaml"
    monkeypatch.setattr(
        "sys.argv", ["xpcsjax-config", "--mode", "static_isotropic", "--output", str(out)]
    )
    with pytest.raises(SystemExit) as ei:
        cg.main()
    assert ei.value.code == 1
    assert "read-only filesystem" in capsys.readouterr().out


def test_json_formatter_keeps_message_with_tuple_context_key() -> None:
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "hello world", None, None)
    rec.context = {("a", 1): 2}  # type: ignore[attr-defined]
    parsed = json.loads(JSONFormatter().format(rec))
    assert parsed["message"] == "hello world"
    assert parsed["context"] == {"('a', 1)": 2}


def test_fixed_parameters_alias_canonicalized_and_finite() -> None:
    cfg = {
        "analysis_mode": "laminar_flow",
        "initial_parameters": {"fixed_parameters": {"gamma_dot_0": 2.0}},
    }
    fixed = ParameterManager(cfg, "laminar_flow").get_fixed_parameters()
    assert fixed == {"gamma_dot_t0": 2.0}

    bad = {
        "analysis_mode": "laminar_flow",
        "initial_parameters": {"fixed_parameters": {"D0": float("nan")}},
    }
    with pytest.raises(ValueError):
        ParameterManager(bad, "laminar_flow").get_fixed_parameters()
    assert math.isfinite(fixed["gamma_dot_t0"])


def test_config_validation_error_reset_on_early_return(tmp_path) -> None:
    good = tmp_path / "ok.yaml"
    good.write_text("a: 1\n")
    cm = ConfigManager(str(good))
    cm.config_validation_error = ValueError("stale")
    cm.config_file = None  # type: ignore[assignment]  # the remaining early return
    cm.load_config()
    assert cm.config_validation_error is None


def test_failed_reload_keeps_the_loaded_config(tmp_path) -> None:
    good = tmp_path / "ok.yaml"
    good.write_text("a: 1\n")
    cm = ConfigManager(str(good))
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    cm.config_file = str(bad)
    with pytest.raises(ValueError, match="bad.json"):
        cm.load_config()
    assert cm.config["a"] == 1
