"""fit_nlsq rejects NaN/inf input arrays; a failed fit publishes no NRMSE."""

from __future__ import annotations

import math

import numpy as np
import pytest

import xpcsjax.service.fit_quality as fq
from tests.optimization._heterodyne_fixtures import make_cfgmgr_and_data
from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import fit_nlsq
from xpcsjax.optimization.nlsq.results import OptimizationResult


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_homodyne_rejects_non_finite_g2(bad: float) -> None:
    data = _synthetic_data("laminar_flow")
    data["g2"] = data["g2"].copy()
    data["g2"][1, 2, 3] = bad
    with pytest.raises(ValueError, match="g2"):
        fit_nlsq(data, ConfigManager(config_override=_config("laminar_flow")))


@pytest.mark.parametrize("key", ["c2_exp", "phi_angles_list"])
def test_heterodyne_rejects_non_finite(key: str) -> None:
    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    data = dict(data)
    data[key] = np.array(data[key], dtype=float)
    data[key].flat[1] = np.nan
    with pytest.raises(ValueError, match=key):
        fit_nlsq(data, cfg)


def test_nan_q_metadata_is_not_rejected() -> None:
    data = {"c2_exp": np.ones((2, 4, 4)), "wavevector_q_list": np.array([np.nan, 0.01])}
    from xpcsjax.optimization.nlsq import _require_finite_arrays

    _require_finite_arrays(data)  # no raise


def test_failed_fit_withholds_nrmse(monkeypatch) -> None:
    block = {"nrmse": 0.05, "n_valid": 10}
    monkeypatch.setattr(fq, "compute_fit_quality", lambda *a, **k: dict(block))
    res = OptimizationResult(
        parameters=np.zeros(2),
        uncertainties=np.zeros(2),
        covariance=np.zeros((2, 2)),
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        convergence_status="failed",
        iterations=1,
        execution_time=0.0,
        device_info={},
    )
    fq.attach_fit_quality(res, {}, None)  # type: ignore[arg-type]
    out = res.nlsq_diagnostics["fit_quality"]
    assert math.isnan(out["nrmse"])
    assert res.convergence_status == "failed"
