"""One observation mask per route: the count, the solve, the covariance and the SSR agree.

A row whose sigma is at or below ``SIGMA_FLOOR`` has its residual (and Jacobian) zeroed by the
robust layer-2 objective (``sigma_weighted_residuals``): it is not an observation there. The plain
solve keeps every row with a finite positive sigma (``observed_equal_sigma_rows``), so there it
is one. The robust driver counts, covers and sums exactly the rows its route solved.
``linear`` keeps its count (every row with a positive finite sigma).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.optimization.test_heterodyne_hybrid_streaming import _make_synthetic_heterodyne
from tests.optimization.test_unified_loss_matrix import _two_component_problem
from xpcsjax.optimization.exceptions import NLSQNoObservationsError
from xpcsjax.optimization.nlsq.data_prep import observed_sigma_mask
from xpcsjax.optimization.nlsq.heterodyne_result_builder import build_hybrid_streaming_result
from xpcsjax.optimization.nlsq.heterodyne_stratified_data import build_heterodyne_stratified_data
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as hs


def _fit(
    loss: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str = "individual",
    uniform_sigma: float | None = None,
    hold_contrast: bool = False,
    spike: float = 0.0,
    well_posed: bool = False,
) -> tuple[dict[str, Any], list[int | None], Any, Any, np.ndarray, Any]:
    seen: list[int | None] = []
    real = hs.whitened.data_covariance

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("n_observations"))
        return real(*args, **kwargs)

    monkeypatch.setattr(hs.whitened, "data_covariance", spy)
    if well_posed:  # 5 varying physics parameters against 126 rows: a covariance exists
        model, c2, phi = _two_component_problem(n_phi=3, n_t=8)
    else:
        model, c2, phi = _make_synthetic_heterodyne(n_phi=3, n_t=6)
    # noise at the stated sigma: whitened residuals of order 1, so a covariance exists
    noise = 1e-3 if uniform_sigma is None else uniform_sigma
    c2 = c2 + np.random.default_rng(20261218).normal(0.0, noise, size=c2.shape)
    weights = np.ones_like(c2)
    if uniform_sigma is None:
        weights[1, 2, 4] = 1e22  # sigma = 1 / sqrt(w) = 1e-11: below SIGMA_FLOOR
        c2[1, 2, 4] += spike  # a residual the dropped row would add to a sum of squares
    else:
        weights[:] = 1.0 / uniform_sigma**2
    if hold_contrast:
        model.param_manager.set_bounds("contrast", 0.3, 0.3)
    strat = build_heterodyne_stratified_data(model, c2, phi, weights=weights)
    lo, hi = model.param_manager.get_bounds()
    names = list(model.param_manager.varying_names)
    start = np.asarray(model.param_manager.get_initial_values(), dtype=np.float64)
    kwargs: dict[str, Any] = {
        "stratified_data": strat,
        "model": model,
        "physical_param_names": names,
        "initial_params": start,
        "bounds": (np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)),
        "hybrid_config": {
            "warmup_iterations": 5,
            "max_warmup_iterations": 10,
            "gauss_newton_max_iterations": 5,
            "verbose": 0,
        },
        "anti_degeneracy_config": {
            "per_angle_mode": mode,
            "hierarchical": {"enable": mode == "individual", "max_outer_iterations": 2},
        },
        "loss": loss,
    }
    popt, pcov, info = hs.fit_with_stratified_hybrid_streaming_heterodyne(**kwargs)
    result = build_hybrid_streaming_result(
        model=model, popt=popt, pcov=pcov, info=info, phi_angles=phi
    )
    return info, seen, result, strat, popt, (model, names, mode)


def test_robust_layer2_counts_rows_the_objective_uses(monkeypatch: pytest.MonkeyPatch) -> None:
    info, seen, *_ = _fit("soft_l1", monkeypatch)
    assert info["n_data_points"] < info["n_data_rows"]  # the sigma = 1e-11 row(s) are not counted
    assert seen == [info["n_data_points"]]


def test_robust_layer2_ssr_sums_the_rows_the_objective_uses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The numerator (SSR, fitted and frozen baseline) leaves out the dropped row too."""
    info, _, _, strat, popt, (model, names, mode) = _fit("soft_l1", monkeypatch, spike=0.5)
    model_fn, x_data, y_data, _, meta = hs.build_heterodyne_pointwise_model(
        stratified_data=strat, model=model, physical_param_names=names, per_angle_mode=mode
    )
    keep = observed_sigma_mask(meta["sigma"])
    assert not keep.all()
    pred = np.asarray(model_fn(x_data, *popt))
    sq = (np.asarray(y_data) - pred) ** 2
    np.testing.assert_allclose(info["ssr"], sq[keep].sum(), rtol=1e-12)
    assert sq[~keep].sum() > 0.2  # the dropped row's spike would have shown up in a full sum
    assert info["ssr_frozen_baseline"] >= 0.0
    assert info["n_data_points"] == int(keep.sum())


@pytest.mark.parametrize("hold_contrast", [False, True], ids=["plain", "held"])
def test_robust_plain_solve_counts_and_sums_the_rows_it_solved_with_one_sub_floor_row(
    monkeypatch: pytest.MonkeyPatch, hold_contrast: bool
) -> None:
    """One sigma of 1e-11 among sigma 1: the plain solve drops that row, so the observation count,
    the covariance divisor, the SSR and the frozen baseline must drop it too."""
    info, seen, _, strat, popt, (model, names, mode) = _fit(
        "soft_l1", monkeypatch, mode="averaged", hold_contrast=hold_contrast, spike=0.5,
        well_posed=True,
    )  # fmt: skip
    model_fn, x_data, y_data, _, meta = hs.build_heterodyne_pointwise_model(
        stratified_data=strat, model=model, physical_param_names=names, per_angle_mode=mode
    )
    keep = observed_sigma_mask(meta["sigma"])
    assert not keep.all()
    assert info["n_data_points"] == int(keep.sum()) < info["n_data_rows"]
    assert seen and set(seen) == {info["n_data_points"]}  # the covariance divisor
    sq = (np.asarray(y_data) - np.asarray(model_fn(x_data, *popt))) ** 2
    np.testing.assert_allclose(info["ssr"], sq[keep].sum(), rtol=1e-12)
    assert sq[~keep].sum() > 0.2  # the dropped row's spike would have shown up in a full sum
    assert info["ssr_frozen_baseline"] >= 0.0


def test_linear_counts_every_positive_sigma_row(monkeypatch: pytest.MonkeyPatch) -> None:
    info, *_ = _fit("linear", monkeypatch)
    assert info["n_data_points"] == info["n_data_rows"]


@pytest.mark.parametrize("hold_contrast", [False, True], ids=["plain", "held"])
def test_robust_plain_solve_counts_the_rows_it_solved(
    monkeypatch: pytest.MonkeyPatch, hold_contrast: bool
) -> None:
    """Uniform sigma above the floor: the plain solve keeps every row, so does the count."""
    info, _, result, *_ = _fit(
        "soft_l1",
        monkeypatch,
        mode="averaged",
        uniform_sigma=1e-3,
        hold_contrast=hold_contrast,
        well_posed=True,
    )
    assert info["n_data_points"] == info["n_data_rows"] > 0
    # The reduced chi-squared is defined (DOF = rows - 11 > 0) and graded. The covariance itself is
    # the fixture's business (its f0/f2 pair can be collinear at a short solve), not asserted here.
    assert np.isfinite(result.reduced_chi_squared)
    assert result.quality_flag != "unknown"


@pytest.mark.parametrize("hold_contrast", [False, True], ids=["plain", "held"])
def test_robust_plain_solve_with_sub_floor_sigma_has_no_observation(
    monkeypatch: pytest.MonkeyPatch, hold_contrast: bool
) -> None:
    """Uniform sigma below the floor is not an observation: whitening by it would put the target
    at 1e11 and the bounded loss would round away, so the plain solve declines."""
    with pytest.raises((ValueError, NLSQNoObservationsError), match="no observations"):
        _fit(
            "soft_l1",
            monkeypatch,
            mode="averaged",
            uniform_sigma=1e-11,
            hold_contrast=hold_contrast,
            well_posed=True,
        )


def test_robust_layer2_with_no_observed_row_is_not_a_converged_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every sigma below the floor: layer 2 zeroes every residual, so the zero SSR is no fit."""
    info, _, result, *_ = _fit("soft_l1", monkeypatch, mode="individual", uniform_sigma=1e-11)
    assert info["n_data_points"] == 0
    assert info["success"] is False
    assert "no observations" in info["failure_reason"]
    assert result.convergence_status != "converged"
