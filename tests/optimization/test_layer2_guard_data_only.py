"""The robust layer-2 descent guard compares DATA cost, not the penalised objective.

Plan rule: the cost counts data rows only for comparisons; the layer-3 penalty gets the loss
inside the solve. Start data cost 1 + penalty 1 (total 2) against an iterate with data cost 1.1
+ penalty 0 (total 1.1): the iterate costs more data, so the start is kept. The full objective
must still be finite at the retained point.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest

from tests.optimization import _hybrid_streaming_fixtures as _small
from tests.optimization import test_layer2_chunked_heterodyne as _het
from tests.optimization.test_streaming_time_axes import _LOWER, _PHYSICS, _UPPER
from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer, HierarchicalResult
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as het
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hom

_REG = {"enable": True, "mode": "relative", "lambda": 1.0}


def _table_objective(
    real: type, start: dict[str, Any], table: dict[str, tuple[float, ...]]
) -> type:
    """``table[point] = (data, penalty[, ssr])``: the full value is ``data + penalty``, the data
    value alone without a penalty, and the published sum of squares (the ``_ssr_term`` objective)
    ``ssr`` (default 1)."""

    class Objective(real):  # type: ignore[valid-type, misc]
        def __init__(self, term: Any, *args: Any, **kwargs: Any) -> None:
            super().__init__(term, *args, **kwargs)
            self._is_ssr = getattr(term, "__name__", "") == "_ssr_term"

        def value_and_grad(self, params: Any, aux: Any = None) -> Any:
            _, grad = super().value_and_grad(params, aux)
            row = table["start" if np.allclose(params, start["p0"]) else "iterate"]
            if self._is_ssr:
                return (row[2] if len(row) > 2 else 1.0), grad
            return row[0] + (row[1] if self._penalty is not None else 0.0), grad

    return Objective


def _solver(seen: dict[str, Any]) -> Any:
    """Return the start moved on slot 0; record the start the objective tables key on."""

    def fit(self: Any, **kwargs: Any) -> HierarchicalResult:
        seen["p0"] = np.asarray(kwargs["p0"], dtype=np.float64)
        x = seen["p0"].copy()
        x[0] += 1e-3
        return HierarchicalResult(x=x, fun=0.0, success=True, n_outer_iterations=1)

    return fit


def _heterodyne(monkeypatch: pytest.MonkeyPatch, table: dict, loss: str) -> tuple[Any, Any, Any]:
    model, strat = _het._dataset()
    lo, hi = model.param_manager.get_bounds()
    p0 = np.asarray(model.param_manager.get_initial_values(), dtype=np.float64)
    seen: dict[str, Any] = {}
    monkeypatch.setattr(HierarchicalOptimizer, "fit", _solver(seen))
    monkeypatch.setattr(
        het, "ChunkedObjective", _table_objective(het.ChunkedObjective, seen, table)
    )
    popt, _, info = het.fit_with_stratified_hybrid_streaming_heterodyne(
        stratified_data=strat,
        model=model,
        physical_param_names=list(model.param_manager.varying_names),
        initial_params=p0,
        bounds=(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)),
        hybrid_config={"warmup_iterations": 5, "max_warmup_iterations": 10, "verbose": 0},
        anti_degeneracy_config={
            "per_angle_mode": "individual",
            "hierarchical": _het._HIERARCHICAL,
            "regularization": _REG,
        },
        loss=loss,
    )
    return popt, seen["p0"], info


def _homodyne(monkeypatch: pytest.MonkeyPatch, table: dict, loss: str) -> tuple[Any, Any, Any]:
    data, n_phi = _small._laminar_dataset()
    p0 = np.concatenate([np.full(n_phi, 0.3), np.full(n_phi, 1.0), _PHYSICS])
    seen: dict[str, Any] = {}
    monkeypatch.setattr(HierarchicalOptimizer, "fit", _solver(seen))
    monkeypatch.setattr(
        hom, "ChunkedObjective", _table_objective(hom.ChunkedObjective, seen, table)
    )
    popt, _, info = hom.fit_with_stratified_hybrid_streaming(
        stratified_data=data,
        per_angle_scaling=True,
        physical_param_names=_small._PHYSICAL_NAMES,
        initial_params=p0,
        bounds=(
            np.concatenate([np.zeros(n_phi), np.full(n_phi, 0.5), _LOWER]),
            np.concatenate([np.ones(n_phi), np.full(n_phi, 1.5), _UPPER]),
        ),
        logger=logging.getLogger(__name__),
        hybrid_config={"verbose": 0},
        anti_degeneracy_config={
            "per_angle_mode": "individual",
            "hierarchical": {"enable": True, "max_outer_iterations": 1},
            "regularization": _REG,
            "gradient_monitoring": {"enable": False},
        },
        loss=loss,
    )
    return popt, seen["p0"], info


_BOTH = pytest.mark.parametrize("run", [_heterodyne, _homodyne], ids=["heterodyne", "homodyne"])
_NAN = float("nan")


def _moved(p0: np.ndarray) -> np.ndarray:
    """The iterate the stub solver returns: the start moved on slot 0."""
    out = p0.copy()
    out[0] += 1e-3
    return out


@_BOTH
def test_a_lower_penalty_does_not_buy_a_costlier_data_fit(
    monkeypatch: pytest.MonkeyPatch, run: Any
) -> None:
    popt, p0, info = run(monkeypatch, {"start": (1.0, 1.0), "iterate": (1.1, 0.0)}, "huber")
    np.testing.assert_allclose(np.asarray(popt), p0)  # the start is retained
    assert info["success"] is False


@_BOTH
def test_a_lower_data_cost_is_kept_whatever_the_penalty(
    monkeypatch: pytest.MonkeyPatch, run: Any
) -> None:
    popt, p0, _ = run(monkeypatch, {"start": (1.0, 0.0), "iterate": (0.9, 5.0)}, "huber")
    np.testing.assert_allclose(np.asarray(popt), _moved(p0))  # the iterate is retained


@_BOTH
def test_an_iterate_with_a_non_finite_penalty_never_wins_on_data_cost(
    monkeypatch: pytest.MonkeyPatch, run: Any
) -> None:
    """Start data 1 + finite penalty, iterate data 0.9 + NaN penalty: the start is retained."""
    popt, p0, info = run(monkeypatch, {"start": (1.0, 0.5), "iterate": (0.9, _NAN)}, "huber")
    np.testing.assert_allclose(np.asarray(popt), p0)
    assert info["success"] is False
    assert "non-finite" in info["failure_reason"]


@_BOTH
def test_a_start_with_a_non_finite_penalty_does_not_displace_an_eligible_iterate(
    monkeypatch: pytest.MonkeyPatch, run: Any
) -> None:
    """Start data 1 + NaN penalty, iterate data 1.1 + finite penalty: the iterate is retained."""
    popt, p0, info = run(monkeypatch, {"start": (1.0, _NAN), "iterate": (1.1, 0.0)}, "huber")
    np.testing.assert_allclose(np.asarray(popt), _moved(p0))
    assert info["success"] is True  # the solver's own verdict
    assert "failure_reason" not in info


@_BOTH
def test_an_iterate_whose_published_sum_of_squares_overflows_never_wins(
    monkeypatch: pytest.MonkeyPatch, run: Any
) -> None:
    """Cheaper in data cost and finite in the full objective, but chi-squared is infinite."""
    table = {"start": (1.0, 0.0, 8.0), "iterate": (0.5, 0.0, float("inf"))}
    popt, p0, info = run(monkeypatch, table, "huber")
    np.testing.assert_allclose(np.asarray(popt), p0)
    assert info["success"] is False
    assert "non-finite" in info["failure_reason"]


@_BOTH
def test_a_start_whose_published_sum_of_squares_overflows_does_not_displace_the_iterate(
    monkeypatch: pytest.MonkeyPatch, run: Any
) -> None:
    table = {"start": (1.0, 0.0, float("inf")), "iterate": (1.1, 0.0, 8.0)}
    popt, p0, info = run(monkeypatch, table, "huber")
    np.testing.assert_allclose(np.asarray(popt), _moved(p0))
    assert "failure_reason" not in info


@_BOTH
def test_when_neither_point_is_eligible_the_start_is_kept_and_no_fit(
    monkeypatch: pytest.MonkeyPatch, run: Any
) -> None:
    table = {"start": (1.0, _NAN), "iterate": (0.9, _NAN)}
    popt, p0, info = run(monkeypatch, table, "huber")
    np.testing.assert_allclose(np.asarray(popt), p0)
    assert info["success"] is False
    assert "non-finite" in info["failure_reason"]


@pytest.mark.parametrize("run", [_heterodyne, _homodyne], ids=["heterodyne", "homodyne"])
def test_linear_is_unchanged(monkeypatch: pytest.MonkeyPatch, run: Any) -> None:
    popt, p0, _ = run(monkeypatch, {"start": (1.0, 1.0), "iterate": (1.1, 0.0)}, "linear")
    np.testing.assert_allclose(np.asarray(popt), _moved(p0))
