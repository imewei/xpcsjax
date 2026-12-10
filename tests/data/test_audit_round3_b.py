"""Regressions for audit round 3 (batch b): filtering, config, CLI, viz, parameter manager."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from xpcsjax.cli.args_parser import create_parser
from xpcsjax.config import ConfigManager
from xpcsjax.config.parameter_manager import ParameterManager
from xpcsjax.data.filtering_utils import XPCSDataFilter
from xpcsjax.viz import nlsq_plots


def _select(filtering: dict, phi: list[float]) -> list[int]:
    cfg = {"data_filtering": {"enabled": True, **filtering}}
    q = np.full(len(phi), 0.01)
    res = XPCSDataFilter(cfg).apply_filtering(q, np.asarray(phi))
    return sorted(res.selected_indices.tolist())


def test_one_sided_max_does_not_fold_plus_180() -> None:
    # 180 > 100, so a raw one-sided comparison must not select it.
    assert _select({"phi_range": {"max": 100}}, [180.0, 90.0]) == [1]


def test_one_sided_min_does_not_fold_minus_180() -> None:
    assert _select({"phi_range": {"min": 100}}, [-180.0, 180.0]) == [1]


def test_values_without_parameter_names_warns(caplog: pytest.LogCaptureFixture) -> None:
    cfg = {
        "analysis_mode": "static_isotropic",
        "initial_parameters": {"values": [1000.0, 0.5, 10.0]},
    }
    with caplog.at_level(logging.WARNING):
        ConfigManager(config_override=cfg).get_initial_parameters()
    assert any("parameter_names" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "names",
    [["D0", "D0", "D_offset"], ["gamma_dot_0", "gamma_dot_t0", "D0"]],
)
def test_duplicate_initial_parameter_names_rejected(names: list[str]) -> None:
    cfg = {
        "analysis_mode": "laminar_flow",
        "initial_parameters": {"parameter_names": names, "values": [1.0, 2.0, 3.0]},
    }
    with pytest.raises(ValueError, match="duplicate"):
        ConfigManager(config_override=cfg).get_initial_parameters()


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_phi_flag_rejects_non_finite(bad: str) -> None:
    with pytest.raises(SystemExit):
        create_parser().parse_args(["--config", "c.yaml", "--phi", "0", bad])


def test_lzma_runtime_error_falls_back_to_deflate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _StopError(Exception):
        pass

    seen: list[str] = []

    def fake_write(path: Path, arrays: dict, *, compression: str) -> None:
        seen.append(compression)
        if compression == "lzma":
            # What zipfile raises when the interpreter lacks the lzma module.
            raise RuntimeError("Compression requires the (missing) lzma module")
        raise _StopError

    monkeypatch.setattr(nlsq_plots, "_write_npz_compressed", fake_write)
    n = 4
    with pytest.raises(_StopError):
        nlsq_plots._save_fit_artifacts(
            c2_exp=np.ones((1, n, n)),
            c2_fitted=np.ones((1, n, n)),
            residuals=np.zeros((1, n, n)),
            phi_angles=np.array([0.0]),
            t1=np.arange(n, dtype=float),
            t2=np.arange(n, dtype=float),
            q=0.01,
            L=None,
            dt=1.0,
            params=np.array([1.0, 0.5, 0.1]),
            uncertainties=np.array([0.1, 0.1, 0.1]),
            parameter_names=["D0", "alpha", "D_offset"],
            contrast=0.5,
            offset=1.0,
            reduced_chi_squared=1.0,
            convergence_status="converged",
            iterations=1,
            execution_time=1.0,
            analysis_mode=nlsq_plots.AnalysisMode.STATIC_ISOTROPIC,
            output_dir=tmp_path,
        )
    assert seen == ["lzma", "deflate"]


@pytest.mark.parametrize("entries", [["D0", 1], ["D0", ["alpha"]]])
def test_non_string_active_parameters_raise_value_error(entries: list) -> None:
    pm = ParameterManager(
        {"initial_parameters": {"active_parameters": entries}}, "static_isotropic"
    )
    with pytest.raises(ValueError, match="active_parameters"):
        pm.get_active_parameters()
