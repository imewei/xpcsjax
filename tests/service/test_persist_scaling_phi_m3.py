"""M3: persisted homodyne artifacts name the phi angle of each scaling slot.

The homodyne scaling head is stored in sorted-unique phi order, while the data
(and the merged ``phi_angles``) are in row order. Without ``scaling_phi_deg`` an
unsorted angle list mislabels every ``contrast_i`` / ``offset_i``.
"""

from __future__ import annotations

import json

import numpy as np

from xpcsjax.optimization.nlsq.results import OptimizationResult
from xpcsjax.service.persist import (
    merge_fitted_c2,
    save_results,
    save_results_json,
    save_results_npz,
)

PHI_ROWS = np.array([80.0, 40.0, 0.0])


class _Cfg:
    def __init__(self, mode: str) -> None:
        self.config = {"analysis_mode": mode}
        self.config_file = "config.yaml"

    def get_active_parameters(self):
        return ["D0", "alpha", "D_offset"]


def _result(n: int) -> OptimizationResult:
    return OptimizationResult(
        parameters=np.arange(float(n)),
        uncertainties=None,
        covariance=None,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        convergence_status="converged",
        iterations=1,
        execution_time=0.01,
        device_info={"device": "cpu"},
    )


def test_npz_and_json_carry_sorted_scaling_phi(tmp_path):
    cfg = _Cfg("static_anisotropic")
    result = _result(2 * 3 + 3)  # 3 angles -> contrast(3) | offset(3) | physics(3)
    save_results(result, tmp_path, "both", cfg, None, phi_angles=PHI_ROWS)

    with np.load(tmp_path / "nlsq_result.npz", allow_pickle=False) as npz:
        np.testing.assert_array_equal(npz["scaling_phi_deg"], [0.0, 40.0, 80.0])
    payload = json.loads((tmp_path / "nlsq_result.json").read_text())
    assert payload["scaling_phi_deg"] == [0.0, 40.0, 80.0]


def test_npz_and_json_carry_repeated_phi_in_slot_order(tmp_path):
    phi = [80.0, 0.0, 80.0]
    cfg = _Cfg("laminar_flow")
    save_results(_result(13), tmp_path, "both", cfg, None, phi_angles=phi)

    with np.load(tmp_path / "nlsq_result.npz", allow_pickle=False) as npz:
        np.testing.assert_array_equal(npz["scaling_phi_deg"], phi)
    payload = json.loads((tmp_path / "nlsq_result.json").read_text(encoding="utf-8"))
    assert payload["scaling_phi_deg"] == phi


def test_not_written_for_two_component_or_without_phi(tmp_path):
    result = _result(9)
    p = save_results_npz(result, tmp_path, _Cfg("two_component"), phi_angles=PHI_ROWS)
    with np.load(p, allow_pickle=False) as npz:
        assert "scaling_phi_deg" not in npz.files
    p = save_results_npz(result, tmp_path, _Cfg("static_anisotropic"), filename="b.npz")
    with np.load(p, allow_pickle=False) as npz:
        assert "scaling_phi_deg" not in npz.files
    j = save_results_json(result, tmp_path, _Cfg("static_anisotropic"), phi_angles=[0.0])
    assert "scaling_phi_deg" not in json.loads(j.read_text())  # 1 angle != 3 slots


def test_merge_fitted_c2_adds_axis_when_save_was_not_given_phi(tmp_path):
    cfg = _Cfg("static_anisotropic")
    npz_path = save_results_npz(_result(9), tmp_path, cfg)
    fitted = tmp_path / "c2_fitted_data.npz"
    np.savez(fitted, phi_angles=PHI_ROWS, c2_fitted=np.zeros((3, 2, 2)))
    assert merge_fitted_c2(npz_path, fitted)
    with np.load(npz_path, allow_pickle=False) as npz:
        np.testing.assert_array_equal(npz["phi_angles"], PHI_ROWS)
        np.testing.assert_array_equal(npz["scaling_phi_deg"], [0.0, 40.0, 80.0])
