"""CMA-ES candidate comparisons use the configured-loss cost (unified NLSQ loss, Task 14).

The search (Task 12) and the polish (Task 13) minimize the configured loss, so every comparison
that judges a CMA-ES candidate must rank by the same cost: the polish skip and adoption in the
wrapper, the laminar Phase 3 and start guard in ``core.py``, and the heterodyne escapes. The
warm-start auto-skip stays on the plain sum of squares (it gates on a conditioning threshold),
and everything reported (``chi_squared``, ``final_cost``) stays the plain sum of squares.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("evosax")

from xpcsjax.optimization.nlsq import heterodyne_core
from xpcsjax.optimization.nlsq.cmaes_wrapper import (
    CMAESResult,
    CMAESWrapper,
    fit_with_cmaes,
)
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_results import NLSQResult
from xpcsjax.optimization.nlsq.robust_loss import host_cost, stamp_cost, take_cost

from ._heterodyne_fixtures import make_synthetic_two_component
from .test_unified_loss_cmaes import _BOUNDS, _P0, _TRUTH, _cfg, _model, _outlier_data

# One residual of 20 against 100 of 0.9: the first has the larger sum of squares (400 > 81) and
# the lower soft_l1 cost (about 38 < 69). Coordinates (p, q) -> residual [p] + [q] * 100.
_BIG = (20.0, 0.0)
_MANY = (0.0, 0.9)


def _two_scale(p: Any, q: Any, n: int = 101) -> Any:
    return jnp.concatenate([jnp.reshape(p, (1,)), q * jnp.ones(n - 1)])


def _ssr(point: tuple[float, float]) -> float:
    return float(np.sum(np.asarray(_two_scale(*point)) ** 2))


def test_the_synthetic_pair_ranks_oppositely_by_ssr_and_by_cost() -> None:
    assert _ssr(_BIG) > _ssr(_MANY)
    assert host_cost(np.asarray(_two_scale(*_BIG)), "soft_l1") < host_cost(
        np.asarray(_two_scale(*_MANY)), "soft_l1"
    )


# --- cmaes_wrapper: the result carries the cost, the polish is judged on it -----------------


def test_cmaes_result_has_no_new_public_field() -> None:
    """The ranking cost rides in ``diagnostics``; the dataclass keeps the fields it had on main."""
    from dataclasses import fields

    assert [f.name for f in fields(CMAESResult)] == [
        "parameters",
        "covariance",
        "chi_squared",
        "success",
        "diagnostics",
        "method_used",
        "nlsq_refined",
        "message",
    ]


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_result_cost_is_the_configured_loss_cost_of_the_raw_residual(loss: str) -> None:
    x, y = _outlier_data()
    res = fit_with_cmaes(_model, x, y, _P0, _BOUNDS, config=_cfg(loss))
    raw = y - np.asarray(_model(x, *res.parameters))
    assert res.chi_squared == pytest.approx(float(np.sum(raw**2)))
    assert res.diagnostics["ranking_cost"] == pytest.approx(host_cost(raw, loss))
    if loss == "linear":
        assert res.diagnostics["ranking_cost"] == res.chi_squared


def _crafted_refinement(chi_squared: float, cost: float) -> Any:
    def run(self: Any, *, p0: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "adoptable": True,
            "success": True,
            "popt": np.asarray(p0, dtype=np.float64) + 0.01,
            "pcov": None,
            "chi_squared": chi_squared,
            "cost": cost,
            "mesg": "crafted",
        }

    return run


def _fit_with_polish(loss: str, monkeypatch: pytest.MonkeyPatch, chi2: float, cost: float) -> Any:
    monkeypatch.setattr(CMAESWrapper, "_run_nlsq_refinement", _crafted_refinement(chi2, cost))
    x, y = _outlier_data()
    return fit_with_cmaes(_model, x, y, _P0, _BOUNDS, config=_cfg(loss, refine_with_nlsq=True))


@pytest.mark.parametrize(
    ("chi2", "cost", "adopted_soft_l1", "adopted_linear"),
    [
        (0.0, 1e12, False, True),  # lower sum of squares, worse cost
        (1e12, 0.0, True, False),  # higher sum of squares, lower cost
    ],
)
def test_polish_adoption_ranks_by_the_cost_under_a_robust_loss(
    monkeypatch: pytest.MonkeyPatch,
    chi2: float,
    cost: float,
    adopted_soft_l1: bool,
    adopted_linear: bool,
) -> None:
    assert _fit_with_polish("soft_l1", monkeypatch, chi2, cost).nlsq_refined is adopted_soft_l1
    assert _fit_with_polish("linear", monkeypatch, chi2, cost).nlsq_refined is adopted_linear


def _penalized_rows(a: Any) -> Any:
    """Residual rows ``[data, penalty]``: the search region (``a <= 1``) has data residual 1 and
    penalty 3, the polished point (``a > 1``) data residual 2 and penalty 0."""
    inside = a <= 1.0
    return jnp.stack([jnp.where(inside, 1.0, 2.0), jnp.where(inside, 3.0, 0.0)])


def _penalized_fit(monkeypatch: pytest.MonkeyPatch, loss: str, *, ranked_by_data: bool) -> Any:
    def refine(self: Any, **kwargs: Any) -> dict[str, Any]:
        full = np.asarray(_penalized_rows(2.0))  # the polish ends at a = 2: rows [2, 0]
        return {
            "adoptable": True,
            "success": True,
            "popt": np.array([2.0]),
            "pcov": None,
            "chi_squared": float(np.sum(full**2)),
            "cost": host_cost(full, loss),
            "mesg": "crafted",
        }

    monkeypatch.setattr(CMAESWrapper, "_run_nlsq_refinement", refine)
    rank = (lambda p: np.asarray(_penalized_rows(p[0]))[:1]) if ranked_by_data else None
    return fit_with_cmaes(
        lambda x, a: _penalized_rows(a),
        np.arange(2.0),
        np.zeros(2),
        np.array([0.5]),
        (np.array([0.0]), np.array([1.0])),
        config=_cfg(loss, refine_with_nlsq=True),
        rank_residual_fn=rank,
    )


def test_polish_gate_ranks_by_the_data_rows_not_the_penalty_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Huber: the search scores 1 + 5 = 6 with its penalty row, the polish 3 + 0 = 3, but on the
    data rows alone the search costs 1 and the polish 3: the polish is not adopted."""
    assert host_cost(np.asarray(_penalized_rows(0.5)), "huber") == pytest.approx(6.0)
    assert host_cost(np.asarray(_penalized_rows(2.0)), "huber") == pytest.approx(3.0)
    assert (
        _penalized_fit(monkeypatch, "huber", ranked_by_data=False).nlsq_refined is True
    )  # premise
    assert _penalized_fit(monkeypatch, "huber", ranked_by_data=True).nlsq_refined is False


def test_ranking_cost_is_the_data_only_cost_the_gates_ranked_the_point_by(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Huber, residuals [1, 3] with row 2 a penalty: the gates see the data row (cost 1), and so
    does the published ``ranking_cost`` (the full rows cost 6)."""
    ranked = _penalized_fit(monkeypatch, "huber", ranked_by_data=True)
    assert ranked.nlsq_refined is False
    assert ranked.diagnostics["ranking_cost"] == pytest.approx(1.0)
    # no callback: the retained (polished) point keeps its full-residual cost
    full = _penalized_fit(monkeypatch, "huber", ranked_by_data=False)
    assert full.diagnostics["ranking_cost"] == pytest.approx(3.0)


def _overflowing_penalty_rows(a: Any) -> Any:
    """Rows ``[data, penalty]``: the search region (``a <= 1``) has data residual 0 and a penalty of
    1e155 (its sum of squares overflows), the polished point (``a > 1``) data residual 1, no penalty."""
    inside = a <= 1.0
    return jnp.stack([jnp.where(inside, 0.0, 1.0), jnp.where(inside, 1e155, 0.0)])


@pytest.mark.parametrize("ranked_by_data", [True, False])
def test_an_ineligible_search_point_does_not_veto_an_adoptable_polish(
    monkeypatch: pytest.MonkeyPatch, ranked_by_data: bool
) -> None:
    """The search point's full residual overflows (infinite sum of squares), so it is not an
    eligible point whatever its data rows cost (0 here). The finite polish is adopted."""

    def refine(self: Any, **kwargs: Any) -> dict[str, Any]:
        full = np.asarray(_overflowing_penalty_rows(2.0))  # the polish ends at a = 2: rows [1, 0]
        return {
            "adoptable": True,
            "success": True,
            "popt": np.array([2.0]),
            "pcov": None,
            "chi_squared": float(np.sum(full**2)),
            "cost": host_cost(full, "huber"),
            "mesg": "crafted",
        }

    monkeypatch.setattr(CMAESWrapper, "_run_nlsq_refinement", refine)
    rank = (lambda p: np.asarray(_overflowing_penalty_rows(p[0]))[:1]) if ranked_by_data else None
    res = fit_with_cmaes(
        lambda x, a: _overflowing_penalty_rows(a),
        np.arange(2.0),
        np.zeros(2),
        np.array([0.5]),
        (np.array([0.0]), np.array([1.0])),
        config=_cfg("huber", refine_with_nlsq=True),
        rank_residual_fn=rank,
    )
    assert res.nlsq_refined is True
    np.testing.assert_allclose(res.parameters, [2.0])


@pytest.mark.parametrize(("loss", "adopted"), [("soft_l1", False), ("linear", True)])
def test_a_polish_with_a_non_finite_parameter_is_not_adopted_under_a_robust_loss(
    monkeypatch: pytest.MonkeyPatch, loss: str, adopted: bool
) -> None:
    """The model ignores ``b``: a polish ending at ``b = NaN`` ties the search on every finite score
    but is no parameter vector. ``linear`` keeps its behavior (it adopts the tie)."""
    x, y = np.linspace(0.0, 1.0, 20), np.full(20, 2.0)

    def refine(self: Any, *, p0: Any, **kwargs: Any) -> dict[str, Any]:
        point = np.asarray(p0, dtype=np.float64).copy()
        point[1] = np.nan
        r = y - point[0]
        return {
            "adoptable": True,
            "success": True,
            "popt": point,
            "pcov": None,
            "chi_squared": float(np.sum(r**2)),
            "cost": host_cost(r, loss),
            "mesg": "crafted",
        }

    monkeypatch.setattr(CMAESWrapper, "_run_nlsq_refinement", refine)
    res = fit_with_cmaes(
        lambda xx, a, b: a * jnp.ones_like(xx),
        x,
        y,
        np.array([1.0, 0.0]),
        (np.array([0.0, -1.0]), np.array([4.0, 1.0])),
        config=_cfg(loss, refine_with_nlsq=True),
    )
    assert res.nlsq_refined is adopted
    assert bool(np.all(np.isfinite(res.parameters))) is not adopted


def test_a_data_scorer_does_not_change_the_linear_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """``linear`` ranks as it always did (the scorer is a robust-loss feature)."""
    res = _penalized_fit(monkeypatch, "linear", ranked_by_data=True)
    assert (
        res.nlsq_refined is _penalized_fit(monkeypatch, "linear", ranked_by_data=False).nlsq_refined
    )


def test_adoption_log_names_the_cost_that_decided_it_and_reports_the_ssr_apart(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    res = _fit_with_polish("soft_l1", monkeypatch, 1e12, 0.0)  # the SSR rises, the cost falls
    assert res.nlsq_refined is True
    (line,) = [r.getMessage() for r in caplog.records if "Refinement improved" in r.getMessage()]
    assert "soft_l1 cost" in line and "0.0000e+00" in line
    assert "chi2" in line and "1.0000e+12" in line  # the SSR is reported, separately
    assert "improved chi2" not in line  # not presented as an SSR improvement


def test_linear_adoption_log_wording_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    res = _fit_with_polish("linear", monkeypatch, 0.0, 0.0)
    assert res.nlsq_refined is True
    (line,) = [r.getMessage() for r in caplog.records if "Refinement improved" in r.getMessage()]
    assert line.startswith("[CMA-ES] Refinement improved chi2: ")
    assert line.endswith("% improvement)")


def test_a_polish_that_pulls_the_fit_back_toward_the_outliers_is_not_adopted() -> None:
    """Real run: a plain-SSR polish lowers the sum of squares but raises the robust cost."""
    x, y = _outlier_data()
    cfg = _cfg(
        "soft_l1",
        refine_with_nlsq=True,
        refinement_loss="linear",
        refinement_workflow="standard",
        refinement_max_nfev=100,
    )
    res = fit_with_cmaes(_model, x, y, _P0, _BOUNDS, config=cfg)
    polish = CMAESWrapper(cfg)._run_nlsq_refinement(_model, x, y, res.parameters, _BOUNDS)
    assert polish["chi_squared"] < res.chi_squared  # the premise: SSR improves ...
    assert polish["cost"] > res.diagnostics["ranking_cost"]  # ... while the robust cost gets worse
    assert res.nlsq_refined is False
    assert res.diagnostics.get("refinement_rejected") is True
    # the search's robust answer is kept: nearer the truth than the polish
    assert np.linalg.norm(res.parameters - _TRUTH) < np.linalg.norm(polish["popt"] - _TRUTH)


class _PolishSpy:
    def __init__(self) -> None:
        self.calls = 0


@pytest.fixture
def polish_spy(monkeypatch: pytest.MonkeyPatch) -> _PolishSpy:
    spy = _PolishSpy()

    def run(self: Any, **kwargs: Any) -> dict[str, Any]:
        spy.calls += 1
        return {"adoptable": False, "success": False, "chi_squared": None, "mesg": "spy"}

    monkeypatch.setattr(CMAESWrapper, "_run_nlsq_refinement", run)
    return spy


def _fit_against_warm_start(loss: str, **warm: float | None) -> None:
    x, y = _outlier_data()
    cfg = _cfg(loss, refine_with_nlsq=True, max_generations=20)
    CMAESWrapper(cfg).fit(_model, x, y, _P0, _BOUNDS, **warm)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("warm_chi2", "warm_cost", "skipped"),
    [
        (1e-9, 1e9, False),  # SSR says "10x worse", the cost says "close": the polish runs
        (1e9, 1e-9, True),  # SSR says "close", the cost says "10x worse": skipped
        (1e-9, None, False),  # no cost for the warm start: the units are never mixed
    ],
)
def test_polish_skip_compares_the_cost_to_the_warm_start_cost(
    polish_spy: _PolishSpy, warm_chi2: float, warm_cost: float | None, skipped: bool
) -> None:
    _fit_against_warm_start("soft_l1", warmstart_chi2=warm_chi2, warmstart_cost=warm_cost)
    assert (polish_spy.calls == 0) is skipped


def test_polish_skip_under_linear_keeps_comparing_the_sum_of_squares(
    polish_spy: _PolishSpy,
) -> None:
    _fit_against_warm_start("linear", warmstart_chi2=1e-9, warmstart_cost=1e9)
    assert polish_spy.calls == 0
    _fit_against_warm_start("linear", warmstart_chi2=1e9, warmstart_cost=1e-9)
    assert polish_spy.calls == 1


def test_the_polish_skip_ratio_keeps_its_value() -> None:
    from xpcsjax.optimization.nlsq import cmaes_wrapper

    assert cmaes_wrapper._REFINEMENT_SKIP_CHI2_RATIO == 10.0


# --- core.py: Phase 3 and the start guard of fit_nlsq_cmaes ---------------------------------


def _search(parameters: Any, chi2: float, cost: float | None) -> CMAESResult:
    return CMAESResult(
        parameters=np.asarray(parameters, dtype=np.float64),
        covariance=None,
        chi_squared=chi2,
        success=True,
        diagnostics={"convergence_reason": "ftol", "converged": True, "ranking_cost": cost},
        method_used="cmaes",
        nlsq_refined=True,
    )


def _core_fit(
    monkeypatch: pytest.MonkeyPatch,
    loss: str,
    *,
    search: tuple[float, float | None],
    warm: tuple[float, float | None] | None,
    auto_skip: bool = False,
    seen: dict[str, Any] | None = None,
) -> Any:
    from .test_ftol_and_equal_bounds import _held_alpha_fit

    def fit(self: Any, model_func: Any, xdata: Any, ydata: Any, p0: Any, bounds: Any, **kw: Any):
        if seen is not None:
            seen.update(kw)
            seen["called"] = True
        return _search(p0, *search)

    def refine(self: Any, **kwargs: Any) -> dict[str, Any]:
        if warm is None:
            return {"adoptable": False, "success": False, "chi_squared": None}
        out = {
            "adoptable": True,
            "success": True,
            "popt": np.asarray(kwargs["p0"], dtype=np.float64),
            "pcov": None,
            "chi_squared": warm[0],
        }
        if warm[1] is not None:
            out["cost"] = warm[1]
        return out

    monkeypatch.setattr(CMAESWrapper, "fit", fit)
    monkeypatch.setattr(CMAESWrapper, "_run_nlsq_refinement", refine)
    cmaes = {
        "enable": True,
        "auto_select": False,
        "nlsq_warmstart": warm is not None,
        "warmstart_auto_skip": auto_skip,
    }
    return _held_alpha_fit({"loss": loss, "cmaes": cmaes}, use_adapter=False)


@pytest.mark.parametrize(
    ("loss", "winner_chi2"),
    [("soft_l1", 20.0), ("linear", 10.0)],
)
def test_core_phase3_keeps_the_candidate_with_the_lower_cost(
    monkeypatch: pytest.MonkeyPatch, loss: str, winner_chi2: float
) -> None:
    """Warm start: SSR 10, cost 5. Search: SSR 20, cost 1e-12. Only ``linear`` keeps the warm start."""
    result = _core_fit(monkeypatch, loss, search=(20.0, 1e-12), warm=(10.0, 5.0))
    assert result.chi_squared == winner_chi2  # chi_squared is always the plain sum of squares


@pytest.mark.parametrize(
    ("loss", "search", "warm", "metric"),
    [
        ("soft_l1", (20.0, 1e-12), (10.0, 5.0), None),  # warm start loses on cost: no message
        ("soft_l1", (5.0, 9.0), (10.0, 2.0), "soft_l1 cost"),  # higher SSR, lower cost
        ("soft_l1", (20.0, None), (10.0, 5.0), "chi-squared"),  # no cost: the gate used the SSR
        ("linear", (20.0, 1e-12), (10.0, 5.0), "chi-squared"),
    ],
)
def test_core_warm_start_message_names_the_metric_the_gate_used(
    monkeypatch: pytest.MonkeyPatch,
    loss: str,
    search: tuple[float, float | None],
    warm: tuple[float, float],
    metric: str | None,
) -> None:
    from xpcsjax.optimization.nlsq import core

    built: list[CMAESResult] = []

    def record(*args: Any, **kwargs: Any) -> CMAESResult:
        built.append(CMAESResult(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(core, "CMAESResult", record)
    _core_fit(monkeypatch, loss, search=search, warm=warm)
    selected = [r for r in built if r.diagnostics.get("selected") == "nlsq_warmstart"]
    if metric is None:
        assert not selected
    else:
        (kept,) = selected
        assert kept.message == f"NLSQ warm-start selected over CMA-ES (lower {metric})"


def test_core_phase3_keeps_the_warm_start_with_the_lower_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _core_fit(monkeypatch, "soft_l1", search=(5.0, 9.0), warm=(10.0, 2.0))
    assert result.chi_squared == 10.0


def test_core_hands_the_warm_start_cost_to_the_search(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    _core_fit(monkeypatch, "soft_l1", search=(20.0, 1.0), warm=(10.0, 5.0), seen=seen)
    assert seen["warmstart_chi2"] == 10.0
    assert seen["warmstart_cost"] == 5.0


def test_core_warm_start_auto_skip_stays_on_the_sum_of_squares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A good warm-start SSR skips the search even when its robust cost is large.

    The cost stays below the start's (about 2.3e5 here): a warm start costing more is not adopted.
    """
    seen: dict[str, Any] = {}
    result = _core_fit(
        monkeypatch,
        "soft_l1",
        search=(0.0, 0.0),
        warm=(1e-9, 1e5),
        auto_skip=True,
        seen=seen,
    )
    assert "called" not in seen
    assert result.chi_squared == 1e-9


@pytest.mark.parametrize(
    ("loss", "search", "returns_start"),
    [
        ("soft_l1", (0.0, 1e30), True),  # a perfect SSR with a cost worse than the start
        ("soft_l1", (1e30, 0.0), False),  # an enormous SSR with a perfect cost
        ("linear", (0.0, 1e30), False),
        ("linear", (1e30, 0.0), True),
    ],
)
def test_core_start_guard_ranks_by_the_cost(
    monkeypatch: pytest.MonkeyPatch,
    loss: str,
    search: tuple[float, float],
    returns_start: bool,
) -> None:
    result = _core_fit(monkeypatch, loss, search=search, warm=None)
    assert (result.convergence_status == "failed") is returns_start
    if returns_start:
        assert result.chi_squared < 1e29  # reported as the plain sum of squares of the start


@pytest.mark.parametrize(
    "warm",
    [
        (float("inf"), 5.0),  # a bounded loss: finite cost, overflowed sum of squares
        (10.0, float("inf")),
        (10.0, float("nan")),
        (10.0, None),  # a robust warm start with no cost cannot be ranked by it
    ],
)
def test_core_ineligible_robust_warm_start_neither_seeds_nor_wins(
    monkeypatch: pytest.MonkeyPatch, warm: tuple[float, float | None]
) -> None:
    """An ineligible warm start is dropped; with an ineligible search too, the start guard runs."""
    seen: dict[str, Any] = {}
    result = _core_fit(
        monkeypatch, "soft_l1", search=(float("inf"), float("inf")), warm=warm, seen=seen
    )
    assert seen["warmstart_chi2"] == float("inf") and seen["warmstart_cost"] is None
    assert result.convergence_status == "failed"  # the starting values, marked failed
    assert np.isfinite(result.chi_squared)


def test_core_without_a_cost_falls_back_to_the_sum_of_squares_on_both_sides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A search or warm start that carries no cost cannot be compared by cost: both use SSR."""
    result = _core_fit(monkeypatch, "soft_l1", search=(20.0, None), warm=(10.0, 5.0))
    assert result.chi_squared == 10.0


# --- heterodyne: the averaged / constant escape ----------------------------------------------


def _hetero_config(loss: str, **kw: Any) -> NLSQConfig:
    fields: dict[str, Any] = {
        "loss": loss,
        "enable_cmaes": True,
        "cmaes_warmstart_auto_skip": False,
        "cmaes_max_iterations": 60,
        "cmaes_population_size": 24,
        "cmaes_restart_strategy": "none",
        "cmaes_max_restarts": 0,
        "cmaes_sigma0": 0.3,
    }
    fields.update(kw)
    return NLSQConfig(**fields)


def _escape(
    monkeypatch: pytest.MonkeyPatch,
    loss: str,
    base_residual_fn: Any,
    x_warm: Any,
    candidate: Any,
    **kw: Any,
) -> tuple[Any, Any, Any]:
    monkeypatch.setattr(
        heterodyne_core, "_cmaes_joint_candidate", lambda *a, **k: (np.asarray(candidate), True)
    )
    x_warm = np.asarray(x_warm, dtype=np.float64)
    return heterodyne_core._apply_global_escape(
        "cmaes",
        base_residual_fn,
        x_warm,
        np.full_like(x_warm, -1e6),
        np.full_like(x_warm, 1e6),
        _hetero_config(loss, **kw),
        ["a", "b"],
        _hetero_config(loss, **kw),
        {},
    )


def _synthetic_residual(x: Any) -> Any:
    return _two_scale(x[0], x[1])


@pytest.mark.parametrize(
    ("loss", "tag"), [("soft_l1", "cmaes"), ("linear", "cmaes_warmstart_kept")]
)
def test_averaged_escape_keeps_the_candidate_with_the_lower_cost(
    monkeypatch: pytest.MonkeyPatch, loss: str, tag: str
) -> None:
    x, got, _ = _escape(monkeypatch, loss, _synthetic_residual, _MANY, _BIG)
    assert got == tag
    np.testing.assert_array_equal(x, _BIG if tag == "cmaes" else _MANY)


def test_averaged_escape_auto_skip_stays_on_the_sum_of_squares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def explode(*a: Any, **k: Any) -> Any:
        raise AssertionError("the search must not run")

    monkeypatch.setattr(heterodyne_core, "_cmaes_joint_candidate", explode)
    config = _hetero_config("soft_l1", cmaes_warmstart_auto_skip=True)
    config.cmaes_warmstart_skip_threshold = 1e9
    x, got, _ = heterodyne_core._apply_global_escape(
        "cmaes",
        _synthetic_residual,
        np.asarray(_MANY),
        np.full(2, -1e6),
        np.full(2, 1e6),
        config,
        ["a", "b"],
        config,
        {},
    )
    assert got == "cmaes_warmstart_auto_skip"


def test_a_robust_cmaes_candidate_survives_the_escape_against_the_plain_fit() -> None:
    """Real run: the SSR optimum has the lower sum of squares; the robust search has the lower cost."""
    import nlsq

    x, y = _outlier_data()
    plain, _ = nlsq.curve_fit(_model, x, y, p0=_P0, bounds=_BOUNDS, loss="linear")
    yj, xj = jnp.asarray(y), jnp.asarray(x)

    def residual(p: Any) -> Any:
        return yj - _model(xj, p[0], p[1])

    config = _hetero_config("soft_l1")
    got_x, tag, _ = heterodyne_core._apply_global_escape(
        "cmaes",
        residual,
        np.asarray(plain, dtype=np.float64),
        _BOUNDS[0],
        _BOUNDS[1],
        config,
        ["a", "b"],
        config,
        {},
    )
    assert tag == "cmaes"
    raw_plain = np.asarray(residual(np.asarray(plain)))
    raw_kept = np.asarray(residual(got_x))
    assert np.sum(raw_kept**2) > np.sum(raw_plain**2)
    assert host_cost(raw_kept, "soft_l1") < host_cost(raw_plain, "soft_l1")
    assert np.linalg.norm(got_x - _TRUTH) < np.linalg.norm(np.asarray(plain) - _TRUTH)


# --- heterodyne: the per-angle escape --------------------------------------------------------

_U = 1e-3  # the synthetic residual's unit, in parameter space


def _per_angle_fixture(
    monkeypatch: pytest.MonkeyPatch,
    loss: str,
    start: tuple[float, float],
    warm: tuple[float, float] | None,
    cand: tuple[float, float],
) -> tuple[Any, Any]:
    """Run ``_fit_cmaes`` with every solve replaced and the residual replaced by ``_two_scale``."""
    model, c2, phi = make_synthetic_two_component(n_phi=1, n_t=10)
    pm = model.param_manager
    init = np.asarray(pm.get_initial_values(), dtype=np.float64)
    vi = np.asarray(pm.varying_indices)
    full0 = np.asarray(pm.expand_varying_to_full(init), dtype=np.float64)

    def vec(point: tuple[float, float]) -> np.ndarray:
        out = init.copy()
        out[0] += (point[0] - start[0]) * _U
        out[1] += (point[1] - start[1]) * _U
        return out

    def fake_residuals(full: Any, *args: Any) -> Any:
        full = jnp.asarray(full)
        p = start[0] + (full[vi[0]] - full0[vi[0]]) / _U
        q = start[1] + (full[vi[1]] - full0[vi[1]]) / _U
        return _two_scale(p, q)

    names = list(pm.varying_names)
    if warm is None:
        warm_result = NLSQResult(
            parameters=init, parameter_names=names, success=False, message="failed"
        )
    else:
        warm_result = NLSQResult(
            parameters=vec(warm), parameter_names=names, success=True, message="ok", final_cost=1.0
        )
    monkeypatch.setattr(heterodyne_core, "_fit_local", lambda *a, **k: warm_result)
    monkeypatch.setattr(heterodyne_core, "compute_residuals", fake_residuals)
    monkeypatch.setattr(
        heterodyne_core,
        "fit_with_cmaes",
        lambda **kw: CMAESResult(
            parameters=vec(cand),
            covariance=None,
            chi_squared=0.0,
            success=True,
            diagnostics={"converged": True, "convergence_reason": "ftol"},
        ),
    )
    config = _hetero_config(loss)
    result = heterodyne_core._fit_cmaes(
        model, c2[0], float(phi[0]), config, weights=None, angle_idx=0
    )
    return result, vec


@pytest.mark.parametrize(("loss", "winner"), [("soft_l1", "cmaes"), ("linear", "nlsq")])
def test_per_angle_phase3_keeps_the_candidate_with_the_lower_cost(
    monkeypatch: pytest.MonkeyPatch, loss: str, winner: str
) -> None:
    result, vec = _per_angle_fixture(monkeypatch, loss, start=(30.0, 30.0), warm=_MANY, cand=_BIG)
    assert result.metadata["cmaes_winner"] == winner
    kept = _BIG if winner == "cmaes" else _MANY
    np.testing.assert_allclose(result.parameters, vec(kept))
    # what is reported stays the plain sum of squares (halved): never the robust cost
    assert result.metadata["cmaes_cost"] == pytest.approx(0.5 * _ssr(_BIG))
    assert result.metadata["nlsq_warmstart_cost"] == pytest.approx(0.5 * _ssr(_MANY))
    if winner == "cmaes":
        assert result.final_cost == pytest.approx(0.5 * _ssr(_BIG))


@pytest.mark.parametrize(("loss", "winner"), [("soft_l1", "start"), ("linear", "cmaes")])
def test_per_angle_start_guard_ranks_by_the_cost(
    monkeypatch: pytest.MonkeyPatch, loss: str, winner: str
) -> None:
    """The start has the larger SSR (400 > 81) but the lower cost (38 < 69) than the search point."""
    result, _ = _per_angle_fixture(monkeypatch, loss, start=_BIG, warm=None, cand=_MANY)
    assert result.metadata["cmaes_winner"] == winner
    if winner == "start":
        assert result.final_cost == pytest.approx(0.5 * _ssr(_BIG))  # the plain sum of squares


def test_off_diag_cost_reports_the_plain_sum_of_squares_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, c2, _ = make_synthetic_two_component(n_phi=1, n_t=10)
    monkeypatch.setattr(heterodyne_core, "compute_residuals", lambda full, *a: _two_scale(*_BIG))
    pm = model.param_manager
    args = (pm, model.t, model.q, model.dt, 0.0, jnp.asarray(c2[0]), None, 1.0, 1.0)
    init = pm.get_initial_values()
    assert heterodyne_core._off_diag_cost(init, *args) == pytest.approx(0.5 * _ssr(_BIG))
    ranked = heterodyne_core._off_diag_cost(init, *args, loss="soft_l1")
    assert ranked == pytest.approx(0.5 * host_cost(np.asarray(_two_scale(*_BIG)), "soft_l1"))


# --- heterodyne: the joint individual-mode escape --------------------------------------------


@pytest.mark.parametrize(
    ("loss", "stamped", "tag", "label"),
    [
        ("soft_l1", True, "cmaes", "cost"),  # a scored warm start: ranked by cost
        ("soft_l1", False, "cmaes_warmstart_kept", "SSR"),  # no stamped cost (R6): both on the SSR
        ("linear", False, "cmaes_warmstart_kept", "SSR"),
    ],
)
def test_joint_escape_keeps_the_candidate_with_the_lower_cost(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loss: str,
    stamped: bool,
    tag: str,
    label: str,
) -> None:
    model, c2, phi = make_synthetic_two_component(n_phi=2, n_t=10)
    config = _hetero_config(loss, per_angle_mode="individual")
    config.cmaes_n_seeds = 2  # the multi-seed diagnostic names the unit the draws were ranked in
    real_build = heterodyne_core._build_joint_problem
    seen: dict[str, Any] = {}

    def build(*args: Any, **kwargs: Any) -> Any:
        prob = real_build(*args, **kwargs)
        x0 = np.asarray(prob.x0, dtype=np.float64)
        seen["x0"] = x0
        n_rows = int(np.asarray(prob.meta["base_residual_fn"](x0)).size)  # the real row count
        seen["n"] = n_rows
        prob.meta["base_residual_fn"] = lambda x: _two_scale(
            (x[0] - x0[0]) / _U, (x[1] - x0[1]) / _U, n_rows
        )
        seen["data_only"] = prob.meta["base_residual_fn"]
        return prob

    def at(point: tuple[float, float]) -> np.ndarray:
        out = seen["x0"].copy()
        out[0] += point[0] * _U
        out[1] += point[1] * _U
        return out

    def fake_warm(*args: Any, **kwargs: Any) -> Any:
        prob = kwargs.get("prob")
        x0 = np.asarray(prob.x0, dtype=np.float64)
        seen["x0"] = x0
        out = x0.copy()
        out[1] += _MANY[1] * _U
        warm = SimpleNamespace(
            parameters=out,
            chi_squared=float(np.sum(np.asarray(_two_scale(*_MANY, seen["n"])) ** 2)),
            success=True,
            convergence_status="converged",
            nlsq_diagnostics={},
        )
        if stamped:  # what ``stamp_fit`` does for a solve that minimized the loss
            stamp_cost(warm, np.asarray(_two_scale(*_MANY, seen["n"])), loss, loss_aware=True)
        return warm

    monkeypatch.setattr(heterodyne_core, "_build_joint_problem", build)
    monkeypatch.setattr(heterodyne_core, "_fit_joint_multi_phi", fake_warm)

    def held(**kw: Any) -> CMAESResult:
        seen["rank_residual_fn"] = kw.get("rank_residual_fn")
        return CMAESResult(
            parameters=at(_BIG),
            covariance=None,
            chi_squared=0.0,
            success=True,
            diagnostics={"converged": True, "convergence_reason": "ftol"},
        )

    monkeypatch.setattr(heterodyne_core, "_fit_with_cmaes_held", held)
    with caplog.at_level(logging.INFO, logger=heterodyne_core.logger.name):
        heterodyne_core._fit_joint_cmaes_multi_phi(model, c2, phi, config, None)
    # the polish gate ranks by the data rows (no penalty rows) under every loss it is given
    assert seen["rank_residual_fn"] is seen["data_only"]
    kept = [r.getMessage() for r in caplog.records if "Joint CMA-ES escape: warm" in r.getMessage()]
    assert len(kept) == 1 and f"kept {tag} " in kept[0]
    (seed_line,) = [r.getMessage() for r in caplog.records if "kept seed=" in r.getMessage()]
    assert f"(data-only {label}=" in seed_line


def test_joint_escape_does_not_publish_the_carried_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    """The warm fit is returned verbatim on auto-skip: its private cost must already be taken."""
    model, c2, phi = make_synthetic_two_component(n_phi=2, n_t=10)
    config = _hetero_config("soft_l1", per_angle_mode="individual", cmaes_warmstart_auto_skip=True)
    config.cmaes_warmstart_skip_threshold = 1e9
    real_fit = heterodyne_core._fit_joint_multi_phi

    def stamping(*args: Any, **kwargs: Any) -> Any:
        res = real_fit(*args, **kwargs)
        stamp_cost(res, np.zeros(3), "soft_l1", loss_aware=True)
        return res

    monkeypatch.setattr(heterodyne_core, "_fit_joint_multi_phi", stamping)
    out = heterodyne_core._fit_joint_cmaes_multi_phi(model, c2, phi, config, None)
    assert take_cost(out) is None


# --- a bounded loss must not make a point with an overflowing sum of squares eligible ----------


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")  # overflow is the input
def test_configured_cost_is_inf_when_the_sum_of_squares_overflows_under_a_bounded_loss() -> None:
    from xpcsjax.optimization.nlsq.cmaes_wrapper import _configured_cost

    r = np.array([1e200, 0.5])
    ssr = float(np.sum(r**2))
    assert not np.isfinite(ssr) and np.isfinite(host_cost(r, "arctan"))  # the premise
    assert _configured_cost(r, ssr, "arctan") == float("inf")
    assert _configured_cost(r, ssr, "linear") == ssr


def test_off_diag_cost_is_inf_when_the_sum_of_squares_overflows_under_a_bounded_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, c2, _ = make_synthetic_two_component(n_phi=1, n_t=10)
    big = jnp.asarray([1e200, 0.5])
    monkeypatch.setattr(heterodyne_core, "compute_residuals", lambda full, *a: big)
    pm = model.param_manager
    args = (pm, model.t, model.q, model.dt, 0.0, jnp.asarray(c2[0]), None, 1.0, 1.0)
    init = pm.get_initial_values()
    assert np.isfinite(host_cost(np.asarray(big), "arctan"))
    assert heterodyne_core._off_diag_cost(init, *args, loss="arctan") == float("inf")


def test_per_angle_phase3_never_keeps_a_candidate_whose_sum_of_squares_overflows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SSR inf, arctan cost about 1.6 (bounded): still ineligible against a finite warm start."""
    result, _ = _per_angle_fixture(
        monkeypatch, "arctan", start=(30.0, 30.0), warm=_MANY, cand=(1e200, 0.0)
    )
    assert result.metadata["cmaes_winner"] == "nlsq"


def test_core_phase3_never_keeps_a_search_whose_sum_of_squares_overflows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _core_fit(monkeypatch, "arctan", search=(float("inf"), 0.0), warm=(10.0, 5.0))
    assert result.chi_squared == 10.0


def test_polish_with_an_overflowing_sum_of_squares_is_not_adopted_under_a_bounded_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _fit_with_polish("arctan", monkeypatch, float("inf"), 0.0).nlsq_refined is False


# --- core.py: a warm start is judged against the original start in the configured loss ------


def _costlier_warm_start(
    monkeypatch: pytest.MonkeyPatch, loss: str, *, auto_skip: bool
) -> tuple[Any, dict[str, float]]:
    """A warm start with the lower sum of squares and the higher configured cost than the start.

    Huber residuals ``[4, 0]`` cost 7 (SSR 16); ``[2.5, 2.5]`` cost 8 (SSR 12.5): the same ratios
    here, taken from the real start. The search then returns something worse than both.
    """
    from .test_ftol_and_equal_bounds import _held_alpha_fit

    start: dict[str, float] = {}

    def refine(self: Any, **kwargs: Any) -> dict[str, Any]:
        r = np.asarray(kwargs["ydata"]) - np.asarray(
            kwargs["model_func"](kwargs["xdata"], *kwargs["p0"])
        )
        if kwargs["sigma"] is not None:
            r = r / kwargs["sigma"]
        start["chi2"], start["cost"] = float(np.sum(r**2)), host_cost(r, loss)
        return {
            "adoptable": True,
            "success": True,
            "popt": np.asarray(kwargs["p0"], dtype=np.float64),
            "pcov": None,
            "chi_squared": start["chi2"] * 12.5 / 16.0,
            "cost": start["cost"] * 8.0 / 7.0,
        }

    def fit(self: Any, model_func: Any, xdata: Any, ydata: Any, p0: Any, bounds: Any, **kw: Any):
        return _search(p0, 1e30, 1e30)

    monkeypatch.setattr(CMAESWrapper, "fit", fit)
    monkeypatch.setattr(CMAESWrapper, "_run_nlsq_refinement", refine)
    cmaes = {
        "enable": True,
        "auto_select": False,
        "nlsq_warmstart": True,
        "warmstart_auto_skip": auto_skip,
        "warmstart_skip_threshold": 1e30,
    }
    return _held_alpha_fit({"loss": loss, "cmaes": cmaes}, use_adapter=False), start


@pytest.mark.parametrize("auto_skip", [False, True])
def test_core_a_warm_start_costing_more_than_the_start_is_not_adopted(
    monkeypatch: pytest.MonkeyPatch, auto_skip: bool
) -> None:
    result, start = _costlier_warm_start(monkeypatch, "huber", auto_skip=auto_skip)
    assert result.convergence_status == "failed"  # the starting values, marked failed
    assert result.chi_squared == pytest.approx(start["chi2"])


@pytest.mark.parametrize("auto_skip", [False, True])
def test_core_linear_keeps_a_warm_start_with_the_lower_sum_of_squares(
    monkeypatch: pytest.MonkeyPatch, auto_skip: bool
) -> None:
    result, start = _costlier_warm_start(monkeypatch, "linear", auto_skip=auto_skip)
    assert result.chi_squared == pytest.approx(start["chi2"] * 12.5 / 16.0)
