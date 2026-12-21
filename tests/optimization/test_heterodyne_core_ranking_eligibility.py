"""A joint heterodyne candidate whose penalised residual is not finite is no fit (robust only).

The joint escapes and the keep-better floor rank a point by the configured cost of its DATA rows,
but the solve minimized the data rows plus the penalty rows. A point where that residual's sum of
squares is not finite has no valid objective, so it ranks last whatever its data rows cost. The
averaged and constant layouts add only zero penalty rows (their search objective is the data
residual), so they need no such check. ``linear`` is unchanged.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.nlsq import heterodyne_core as hc
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.robust_loss import data_cost, ssr_is_finite

_OVERFLOW = 1e155  # its square overflows float64


def test_data_cost_ranks_a_point_with_a_non_finite_objective_last() -> None:
    data = lambda p: np.array([p[0]])  # noqa: E731
    full = lambda p: np.array([p[0], _OVERFLOW])  # noqa: E731
    point = np.array([0.5, 0.0])
    assert np.isfinite(data_cost(point, None, data, "cauchy"))
    assert np.isfinite(data_cost(point, None, data, "cauchy", lambda p: np.array([p[0], 1.0])))
    assert data_cost(point, None, data, "cauchy", full) == np.inf
    assert not ssr_is_finite([_OVERFLOW]) and ssr_is_finite([1.0, 2.0])


@pytest.mark.parametrize("loss", ["soft_l1", "linear"])
def test_floor_does_not_keep_a_solve_whose_penalised_residual_is_not_finite(loss: str) -> None:
    """The solve's data rows are cheaper than the start's, its penalty rows overflow."""
    data = lambda x: jnp.array([x[0]])  # noqa: E731
    full = lambda x: jnp.array([x[0], jnp.where(x[0] < 1.0, _OVERFLOW, 0.0)])  # noqa: E731
    x0, solved = np.array([3.0]), np.array([0.5])
    kept, reverted = hc._apply_joint_keep_better_floor(
        data, x0, solved, loss=loss, objective_residual_fn=full
    )
    # linear never looks at the objective: its behaviour is unchanged
    assert reverted is (loss != "linear")
    np.testing.assert_allclose(kept, x0 if loss != "linear" else solved)


def _config(**extra: Any) -> NLSQConfig:
    fields = {"analysis_mode": "two_component", "per_angle_mode": "individual", "loss": "soft_l1"}
    return NLSQConfig.from_dict({**fields, **extra})


def _overflow_at_the_candidate(monkeypatch: pytest.MonkeyPatch, state: dict[str, Any]) -> None:
    """Every joint problem gets one more penalty row: overflowing at ``state["candidate"]``."""
    real = hc._build_joint_problem

    def build(*args: Any, **kwargs: Any) -> Any:
        prob = real(*args, **kwargs)
        base = prob.joint_residual_fn

        def full(x: Any) -> Any:
            r = base(x)
            cand = state.get("candidate")
            if cand is None:
                return jnp.concatenate([r, jnp.zeros(1)])
            near = jnp.max(jnp.abs(x - cand)) < 1e-12
            return jnp.concatenate([r, jnp.where(near, _OVERFLOW, 0.0)[None]])

        return dataclasses.replace(prob, joint_residual_fn=full)

    monkeypatch.setattr(hc, "_build_joint_problem", build)


def _shifted(point: np.ndarray, data_fn: Any) -> np.ndarray:
    """``point`` moved by 1e-10 along the first parameter (a tie within the keep-better tolerance)."""
    options = [point + np.eye(point.size)[0] * s * 1e-10 for s in (1.0, -1.0)]
    return min(options, key=lambda q: float(np.sum(np.asarray(data_fn(q)) ** 2)))


def test_joint_cmaes_escape_does_not_keep_a_candidate_with_a_non_finite_objective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("evosax")
    state: dict[str, Any] = {}
    _overflow_at_the_candidate(monkeypatch, state)

    def cmaes(**kwargs: Any) -> Any:
        state["candidate"] = jnp.asarray(
            _shifted(np.asarray(kwargs["p0"]), kwargs["rank_residual_fn"])
        )
        return SimpleNamespace(
            success=True,
            parameters=np.asarray(state["candidate"]),
            diagnostics={"convergence_reason": "ftol", "converged": True},
        )

    monkeypatch.setattr(hc, "_fit_with_cmaes_held", cmaes)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = _config(enable_cmaes=True, cmaes_warmstart_auto_skip=False)
    res = hc.fit_nlsq_multi_phi(model, c2, phi, cfg, weights=None)
    assert res.nlsq_diagnostics["global_escape"] == "cmaes_warmstart_kept"


def test_joint_multistart_escape_does_not_keep_a_best_start_with_a_non_finite_objective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state: dict[str, Any] = {}
    _overflow_at_the_candidate(monkeypatch, state)

    def run(*, single_fit_func: Any, bounds: Any, **kwargs: Any) -> Any:
        prob = hc._build_joint_problem(model, c2, phi, cfg, None)
        start = single_fit_func({}, prob.x0)  # the solve the default fit repeats
        data_fn = prob.meta["base_residual_fn"]
        state["candidate"] = jnp.asarray(_shifted(np.asarray(start.final_params), data_fn))
        best = dataclasses.replace(start, final_params=np.asarray(state["candidate"]), success=True)
        return SimpleNamespace(best=best)

    monkeypatch.setattr(hc, "run_multistart_nlsq", run)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = _config(multistart=True, multistart_n=2)
    res = hc.fit_nlsq_multi_phi(model, c2, phi, cfg, weights=None)
    assert res.nlsq_diagnostics["global_escape"] == "multistart_default_kept"
