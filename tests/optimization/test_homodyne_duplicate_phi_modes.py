"""Homodyne fits on data with duplicate phi rows (several (q, phi) bins sharing a phi).

Per-angle scaling slots are SORTED-UNIQUE phi slots, so the returned parameter vector is
``2 * n_unique + n_physical`` in every per-angle mode, with matching covariance/uncertainties.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import fit_nlsq
from xpcsjax.optimization.nlsq.parameter_utils import compute_quantile_per_angle_scaling

pytestmark = [
    pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian:UserWarning"),
    pytest.mark.filterwarnings("ignore:Could not compute SVD for condition number:UserWarning"),
]

_SRC_ROW = {0.0: 0, 45.0: 1, 90.0: 2}
_N_PHYSICAL = 7


def _dup_data(phi_rows: list[float]) -> dict:
    base = _synthetic_data("laminar_flow", n_phi=3)
    phi = np.asarray(phi_rows, dtype=float)
    # each duplicate row gets a small distinct offset so rows are not identical copies
    g2 = np.stack([base["g2"][_SRC_ROW[p]] + 0.003 * i for i, p in enumerate(phi)])
    return {**base, "phi": phi, "g2": g2, "sigma": 1e-4 * np.ones_like(g2)}


@pytest.mark.parametrize("mode", ["constant", "individual", "averaged"])
@pytest.mark.parametrize("phi_rows", [[0.0, 0.0, 45.0], [45.0, 0.0, 0.0, 90.0]])
def test_fit_nlsq_duplicate_phi_uses_unique_slots(phi_rows: list[float], mode: str) -> None:
    extra = {"optimization": {"nlsq": {"anti_degeneracy": {"per_angle_mode": mode}}}}
    cm = ConfigManager(config_override=_config("laminar_flow", extra_top=extra))
    res = fit_nlsq(_dup_data(phi_rows), cm)
    n_unique = len(set(phi_rows))
    n_params = np.asarray(res.parameters).size
    assert n_params == 2 * n_unique + _N_PHYSICAL
    assert np.asarray(res.covariance).shape == (n_params, n_params)
    assert np.asarray(res.uncertainties).shape == (n_params,)
    assert np.isfinite(res.chi_squared)


def test_quantile_scaling_raw_grid_with_duplicate_phi() -> None:
    """Raw (non-stratified) grid object whose phi axis repeats an angle."""
    n_t = 12
    t = np.arange(1, n_t + 1) * 1e-3
    lag = np.abs(t[:, None] - t[None, :])
    cube = np.stack([1.0 + 0.3 * np.exp(-lag / 4e-3) + 0.01 * i for i in range(3)])
    grid = type(
        "Grid",
        (),
        {"phi": np.array([0.0, 0.0, 45.0]), "t1": t, "t2": t, "g2": cube},
    )()
    contrast, offset = compute_quantile_per_angle_scaling(grid)
    assert np.asarray(contrast).shape == (2,)  # sorted-unique slots
    assert np.asarray(offset).shape == (2,)


@pytest.mark.parametrize("mode", ["constant", "individual", "averaged"])
def test_cmaes_explicit_initial_params_duplicate_phi(mode: str) -> None:
    """Explicit ``initial_params`` is the only x0 input (always 2 + n_physical long).

    The ``2 * n_phi + n_physical`` x0 branches in ``fit_nlsq_cmaes`` are unreachable from it,
    so duplicate phi cannot be mis-sized there; the returned layout stays self-consistent.
    """
    from tests.optimization.test_cmaes_duplicate_phi import _dup_phi_data
    from tests.optimization.test_fixed_parameters_integration import TRUE_PHYSICAL_LAMINAR
    from xpcsjax.optimization.nlsq.core import fit_nlsq_cmaes

    extra = {
        "optimization": {
            "nlsq": {
                "cmaes": {"enable": True, "auto_select": False},
                "anti_degeneracy": {"per_angle_mode": mode},
            }
        }
    }
    cm = ConfigManager(config_override=_config("laminar_flow", extra_top=extra))
    res = fit_nlsq_cmaes(
        _dup_phi_data(),
        cm,
        initial_params={"contrast": 0.3, "offset": 0.8, **TRUE_PHYSICAL_LAMINAR},
    )
    n_params = np.asarray(res.parameters).size
    assert np.asarray(res.covariance).shape == (n_params, n_params)
    assert np.asarray(res.uncertainties).shape == (n_params,)
    if mode == "constant":
        assert n_params == 2 * 2 + _N_PHYSICAL  # frozen scaling: sorted-unique slots
    elif mode == "individual":
        assert n_params == 2 * 3 + _N_PHYSICAL  # CMA-ES individual: one slot per row
