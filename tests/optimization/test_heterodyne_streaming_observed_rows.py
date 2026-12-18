"""A robust layer-2 covariance counts the rows its objective uses.

``sigma_weighted_residuals`` zeroes the residual (and so the Jacobian) of a row whose sigma is at
or below ``SIGMA_FLOOR``; such a row is not an observation. The robust driver counts observations
with the same mask, so the covariance denominator and the reported fit statistics agree with the
objective. ``linear`` keeps its count (every row with a positive finite sigma).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.optimization.test_heterodyne_hybrid_streaming import _make_synthetic_heterodyne
from xpcsjax.optimization.nlsq.heterodyne_stratified_data import build_heterodyne_stratified_data
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as hs


def _fit(loss: str, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], list[int | None]]:
    seen: list[int | None] = []
    real = hs.whitened.data_covariance

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("n_observations"))
        return real(*args, **kwargs)

    monkeypatch.setattr(hs.whitened, "data_covariance", spy)
    model, c2, phi = _make_synthetic_heterodyne(n_phi=3, n_t=6)
    c2 = c2 + np.random.default_rng(20261218).normal(0.0, 1e-3, size=c2.shape)
    weights = np.ones_like(c2)
    weights[1, 2, 4] = 1e22  # sigma = 1 / sqrt(w) = 1e-11: below SIGMA_FLOOR
    strat = build_heterodyne_stratified_data(model, c2, phi, weights=weights)
    lo, hi = model.param_manager.get_bounds()
    _, _, info = hs.fit_with_stratified_hybrid_streaming_heterodyne(
        stratified_data=strat,
        model=model,
        physical_param_names=list(model.param_manager.varying_names),
        initial_params=np.asarray(model.param_manager.get_initial_values(), dtype=np.float64),
        bounds=(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)),
        hybrid_config={
            "warmup_iterations": 5,
            "max_warmup_iterations": 10,
            "gauss_newton_max_iterations": 5,
            "verbose": 0,
        },
        anti_degeneracy_config={
            "per_angle_mode": "individual",
            "hierarchical": {"enable": True, "max_outer_iterations": 2},
        },
        loss=loss,
    )
    return info, seen


def test_robust_layer2_counts_rows_the_objective_uses(monkeypatch: pytest.MonkeyPatch) -> None:
    info, seen = _fit("soft_l1", monkeypatch)
    assert info["n_data_points"] < info["n_data_rows"]  # the sigma = 1e-11 row(s) are not counted
    assert seen == [info["n_data_points"]]


def test_linear_counts_every_positive_sigma_row(monkeypatch: pytest.MonkeyPatch) -> None:
    info, _ = _fit("linear", monkeypatch)
    assert info["n_data_points"] == info["n_data_rows"]
