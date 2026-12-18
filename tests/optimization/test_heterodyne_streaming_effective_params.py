"""Heterodyne hybrid streaming counts the fitted parameters once.

``averaged`` fits two scaling scalars but the model consumes ``2 * n_phi`` per-angle scaling
values, so the constrained model has ``2 * n_phi + n_physics`` parameters (the DOF the result
builder uses). The covariance, its placeholder and the reduced chi-squared all read that one
count: with no residual DOF none of them is published.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.optimization.test_unified_loss_matrix import _two_component_problem
from xpcsjax.optimization.nlsq.heterodyne_result_builder import build_hybrid_streaming_result
from xpcsjax.optimization.nlsq.heterodyne_stratified_data import build_heterodyne_stratified_data
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as streaming
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened

_N_PHYSICS = 5  # the matrix fixture holds nine of the fourteen physics parameters


def _fit(loss: str, *, n_phi: int, n_t: int, observed: int | None = None, mode: str = "averaged"):
    model, c2, phi = _two_component_problem(n_phi=n_phi, n_t=n_t)
    rng = np.random.default_rng(1)
    c2 = c2 * (1 + 0.01 * rng.normal(size=c2.shape))
    weights = None
    if observed is not None:  # keep ``observed`` fitted pixels (frame 0 and the diagonal are not)
        cells = [(a, i, j) for a in range(n_phi) for i in range(1, n_t) for j in range(i + 1, n_t)]
        weights = np.zeros(c2.shape)
        for k in rng.choice(len(cells), observed, replace=False):
            weights[cells[k]] = 1.0
    strat = build_heterodyne_stratified_data(model, c2, phi, weights=weights)
    lower, upper = model.param_manager.get_bounds()
    popt, pcov, info = streaming.fit_with_stratified_hybrid_streaming_heterodyne(
        stratified_data=strat,
        model=model,
        physical_param_names=list(model.param_manager.varying_names),
        initial_params=np.asarray(model.param_manager.get_initial_values()),
        bounds=(np.asarray(lower), np.asarray(upper)),
        hybrid_config={"enable": True, "warmup_iterations": 30, "chunk_size": 4000},
        anti_degeneracy_config={"per_angle_mode": mode},
        loss=loss,
    )
    result = build_hybrid_streaming_result(
        model=model, popt=popt, pcov=pcov, info=info, phi_angles=phi
    )
    return popt, pcov, info, result


_NO_DOF_CASES = pytest.mark.parametrize(
    "case",
    [{"n_phi": 3, "n_t": 8, "observed": 10}, {"n_phi": 5, "n_t": 3}],
    ids=["masked", "dense"],
)


@_NO_DOF_CASES
def test_robust_no_residual_dof_publishes_no_covariance_and_no_reduced_chi2(
    case: dict[str, Any],
) -> None:
    """10 observed rows against 3 or 5 angles x 2 + 5 physics parameters (11 or 15)."""
    popt, pcov, info, result = _fit("soft_l1", **case)
    assert info["n_data_points"] == 10
    assert info["n_params_effective"] == 2 * case["n_phi"] + _N_PHYSICS
    assert info["covariance_is_placeholder"] is True
    assert np.isnan(pcov).all()
    assert np.isnan(result.reduced_chi_squared)
    # a solve that failed stays "poor"; one that converged has no statistic to grade it by
    assert result.quality_flag == ("poor" if result.convergence_status == "failed" else "unknown")
    unc = np.asarray(result.uncertainties)
    assert not np.isfinite(unc[unc != 0]).any()  # a held parameter's uncertainty stays exactly 0


def test_linear_keeps_the_pre_existing_counts() -> None:
    """``linear`` publishes what main (c99a24b) publishes: the no-DOF rule is robust-only.

    Unmasked, 10 observations against 7 solver parameters: main forces no placeholder (only a
    masked fit with ``n_data_points <= len(popt)`` got one), so the solver's covariance and the
    graded reduced chi-squared stand.
    """
    popt, pcov, info, result = _fit("linear", n_phi=5, n_t=3)
    assert info["n_data_points"] == info["n_data_rows"] == 10
    assert "n_params_effective" not in info
    assert info["covariance_is_placeholder"] is False
    assert np.isfinite(pcov).all()
    assert np.isfinite(result.reduced_chi_squared)
    assert result.quality_flag != "unknown"


def test_linear_masked_no_dof_is_as_on_main() -> None:
    popt, pcov, info, result = _fit("linear", n_phi=3, n_t=8, observed=10)
    assert info["n_data_points"] == 10 != info["n_data_rows"]
    assert "n_params_effective" not in info
    assert info["covariance_is_placeholder"] is True
    assert np.isnan(pcov).all()
    assert np.isnan(result.reduced_chi_squared)
    assert result.quality_flag == "poor"  # as on main: that solve failed, and "poor" is its grade


@pytest.mark.parametrize("loss", ["soft_l1", "linear"])
def test_well_posed_fit_keeps_its_covariance(loss: str) -> None:
    _, pcov, info, result = _fit(loss, n_phi=3, n_t=8)
    assert info["n_data_points"] > 11
    assert info.get("n_params_effective") == (11 if loss != "linear" else None)  # robust-only key
    assert info["covariance_is_placeholder"] is False
    assert np.isfinite(pcov).all()
    assert np.isfinite(result.reduced_chi_squared)


def test_robust_covariance_uses_the_shared_count(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []
    real = whitened.data_covariance

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["n_params_effective"])
        return real(*args, **kwargs)

    monkeypatch.setattr(whitened, "data_covariance", spy)
    _, _, info, _ = _fit("soft_l1", n_phi=3, n_t=8)
    assert seen == [info["n_params_effective"]] == [11]
