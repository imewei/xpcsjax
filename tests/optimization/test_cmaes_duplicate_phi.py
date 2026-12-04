"""CMA-ES on data with duplicate phi rows (several (q, phi) bins sharing a phi)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq.core import fit_nlsq_cmaes

pytestmark = [pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian:UserWarning")]


def _dup_phi_data() -> dict:
    data = _synthetic_data("laminar_flow")
    # rows: phi = [0, 0, 45] (row 1 duplicates row 0's angle, with a different offset)
    data["phi"] = np.array([0.0, 0.0, 45.0])
    data["g2"] = data["g2"].copy()
    data["g2"][1] = data["g2"][0] + 0.05
    return data


def _fit(mode: str):
    extra = {
        "optimization": {
            "nlsq": {
                "cmaes": {"enable": True, "auto_select": False},
                "anti_degeneracy": {"per_angle_mode": mode},
            }
        }
    }
    return fit_nlsq_cmaes(
        _dup_phi_data(), ConfigManager(config_override=_config("laminar_flow", extra_top=extra))
    )


def test_cmaes_duplicate_phi_constant_mode_runs() -> None:
    res = _fit("constant")
    n_params = np.asarray(res.parameters).size
    assert n_params == 2 * 2 + 7  # two unique angles' scaling + laminar_flow physics
    assert res.covariance is None or np.asarray(res.covariance).shape == (n_params, n_params)
    assert res.uncertainties is None or np.asarray(res.uncertainties).size == n_params


def test_viz_uses_row_indexed_scaling_for_duplicate_phi() -> None:
    """Row-indexed scaling vector (CMA-ES duplicate-phi layout) is read row by row."""
    from xpcsjax.viz import nlsq_plots

    seen: list[tuple[float, float]] = []

    class _Model:
        def compute_c2_single_angle(self, physical, phi, contrast, offset):
            seen.append((contrast, offset))
            return np.zeros((2, 2))

    contrasts = np.array([0.1, 0.2, 0.3])
    offsets = np.array([1.1, 1.2, 1.3])
    phi_rows = np.array([0.0, 0.0, 45.0])
    data = {"phi_angles_list": phi_rows}
    import unittest.mock as mock

    with (
        mock.patch.object(nlsq_plots, "_is_homodyne_family", return_value=True),
        mock.patch.object(
            nlsq_plots,
            "_homodyne_scaling_arrays",
            return_value=(contrasts, offsets, np.zeros(7), None),
        ),
        mock.patch.object(nlsq_plots, "_stateful_model_at_fit_q", side_effect=lambda m, d: m),
    ):
        for i, phi in enumerate(phi_rows):
            nlsq_plots._evaluate_c2_per_angle(
                _Model(), SimpleNamespace(), data, {}, float(phi), phi_index=i
            )
    assert seen == [(0.1, 1.1), (0.2, 1.2), (0.3, 1.3)]


def test_viz_sorted_unique_scaling_unchanged_for_unique_phi() -> None:
    import unittest.mock as mock

    from xpcsjax.viz import nlsq_plots

    seen: list[tuple[float, float]] = []

    class _Model:
        def compute_c2_single_angle(self, physical, phi, contrast, offset):
            seen.append((contrast, offset))
            return np.zeros((2, 2))

    phi_rows = np.array([45.0, 0.0])  # descending rows -> sorted slots [1, 0]
    data = {"phi_angles_list": phi_rows}
    with (
        mock.patch.object(nlsq_plots, "_is_homodyne_family", return_value=True),
        mock.patch.object(
            nlsq_plots,
            "_homodyne_scaling_arrays",
            return_value=(np.array([0.1, 0.2]), np.array([1.1, 1.2]), np.zeros(7), None),
        ),
        mock.patch.object(nlsq_plots, "_stateful_model_at_fit_q", side_effect=lambda m, d: m),
    ):
        for i, phi in enumerate(phi_rows):
            nlsq_plots._evaluate_c2_per_angle(
                _Model(), SimpleNamespace(), data, {}, float(phi), phi_index=i
            )
    assert seen == [(0.2, 1.2), (0.1, 1.1)]
