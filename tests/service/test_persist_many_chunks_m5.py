"""M5: >1000-chunk stratification diagnostics must not abort result persistence."""

from __future__ import annotations

import json

import numpy as np

from xpcsjax.optimization.nlsq.results import OptimizationResult
from xpcsjax.optimization.nlsq.strategies.chunking import compute_stratification_diagnostics
from xpcsjax.service.persist import save_results


def test_save_results_survives_1200_chunks(tmp_path):
    phi = np.tile(np.array([0.0, 45.0, 90.0]), 12_000)  # 36000 points
    diag = compute_stratification_diagnostics(phi, phi, 1.0, target_chunk_size=30)
    assert diag.n_chunks > 1000 and len(diag.chunk_sizes) > 1000

    result = OptimizationResult(
        parameters=np.array([1.0, 2.0]),
        uncertainties=None,
        covariance=None,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        convergence_status="converged",
        iterations=1,
        execution_time=0.01,
        device_info={"device": "cpu"},
        stratification_diagnostics=diag,
    )
    save_results(result, tmp_path, "both", None, None)

    strat = json.loads((tmp_path / "nlsq_result.json").read_text())["metadata"][
        "stratification_diagnostics"
    ]
    assert strat["n_chunks"] == diag.n_chunks
    assert "chunk_balance" in strat and "angle_coverage" in strat
    assert "chunk_sizes" not in strat and "angles_per_chunk" not in strat
    with np.load(tmp_path / "nlsq_result.npz", allow_pickle=False) as npz:
        assert npz["parameters"].shape == (2,)
