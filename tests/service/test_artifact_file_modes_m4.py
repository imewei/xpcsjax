"""M4: atomic result writers must honour the process umask (not mkstemp's 0600)."""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Iterator

import numpy as np
import pytest

from xpcsjax.optimization.nlsq.results import OptimizationResult

# Windows has no umask: stat() reports 0o666 for every writable file, so the
# POSIX mode bits asserted here cannot hold there.
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX umask file modes")


@pytest.fixture
def umask002() -> Iterator[None]:
    old = os.umask(0o002)
    try:
        yield
    finally:
        os.umask(old)


def _mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _result() -> OptimizationResult:
    return OptimizationResult(
        parameters=np.array([1.0, 2.0]),
        uncertainties=None,
        covariance=None,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        convergence_status="converged",
        iterations=1,
        execution_time=0.01,
        device_info={"device": "cpu"},
    )


def test_service_persist_writers(tmp_path, umask002):
    from xpcsjax.service.persist import merge_fitted_c2, save_results_json, save_results_npz

    assert _mode(save_results_json(_result(), tmp_path)) == 0o664
    npz = save_results_npz(_result(), tmp_path)
    assert _mode(npz) == 0o664
    fitted = tmp_path / "c2_fitted_data.npz"
    np.savez(fitted, c2_fitted=np.zeros((1, 2, 2)))
    assert merge_fitted_c2(npz, fitted)
    assert _mode(npz) == 0o664
    assert not list(tmp_path.glob("*.tmp"))


def test_io_nlsq_writers(tmp_path, umask002):
    from xpcsjax.io.nlsq_writers import _atomic_json_dump, save_nlsq_npz_file

    target = tmp_path / "p.json"
    _atomic_json_dump({"a": 1}, target)
    assert _mode(target) == 0o664

    c2 = np.zeros((1, 2, 2))
    save_nlsq_npz_file(
        np.array([0.0]),
        c2,
        c2,
        c2,
        None,
        np.zeros((1, 2)),
        np.zeros((1, 2)),
        c2,
        c2,
        np.arange(2.0),
        np.arange(2.0),
        0.01,
        tmp_path,
    )
    (npz,) = tmp_path.glob("*.npz")
    assert _mode(npz) == 0o664


def test_viz_writers(tmp_path, umask002):
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.viz.nlsq_plots import _save_fit_artifacts

    c2 = np.zeros((1, 2, 2))
    _save_fit_artifacts(
        c2_exp=c2,
        c2_fitted=c2,
        residuals=c2,
        phi_angles=np.array([0.0]),
        t1=np.arange(2.0),
        t2=np.arange(2.0),
        q=0.01,
        L=None,
        dt=0.1,
        params=np.array([1.0, 2.0]),
        uncertainties=np.array([0.1, 0.1]),
        parameter_names=["a", "b"],
        contrast=0.5,
        offset=1.0,
        reduced_chi_squared=1.0,
        convergence_status="converged",
        iterations=1,
        execution_time=0.1,
        analysis_mode=AnalysisMode.STATIC_ISOTROPIC,
        output_dir=tmp_path,
        compression="none",
    )
    assert _mode(tmp_path / "c2_fitted_data.npz") == 0o664
    assert _mode(tmp_path / "simulation_config_fitted.json") == 0o664


def test_gui_project_file(tmp_path, umask002):
    from xpcsjax.gui.project.model import Project
    from xpcsjax.gui.project.persist import save_project

    target = tmp_path / "s.xpcsproj"
    save_project(Project(), target)
    assert _mode(target) == 0o664
