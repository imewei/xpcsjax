"""The per-angle CMA-ES warm start is judged against the original start in the configured loss.

Huber residuals ``[4, 0]`` cost 7 (SSR 16); ``[2.5, 2.5]`` cost 8 (SSR 12.5): a warm start with the
lower sum of squares can cost more than the start. It must then neither seed the search, nor
trigger the auto-skip, nor win Phase 3 past the original-start guard. ``linear`` is unchanged.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import xpcsjax.optimization.nlsq.heterodyne_core as hc
from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_results import NLSQResult

# (reported 0.5 * SSR, configured cost) at the start, the warm start and the search result
_COSTS = {"start": (8.0, 3.5), "warm": (6.25, 4.0), "search": (50.0, 50.0)}


def _run(
    monkeypatch: pytest.MonkeyPatch, loss: str, *, auto_skip: bool, warm_cost: float | None = None
) -> tuple[NLSQResult, dict[str, Any], dict[str, np.ndarray]]:
    model, c2, phi = make_synthetic_two_component(n_phi=1, n_t=20)
    start = np.clip(model.param_manager.get_initial_values(), *model.param_manager.get_bounds())
    points = {"start": start, "warm": start * 1.01, "search": start * 1.02}
    names = list(model.param_manager.varying_names)
    seen: dict[str, Any] = {}

    def local(*args: Any, **kwargs: Any) -> NLSQResult:
        return NLSQResult(
            parameters=points["warm"].copy(),
            parameter_names=names,
            success=True,
            message="ok",
            final_cost=1.0,
            reduced_chi_squared=0.1,  # below the auto-skip threshold
        )

    def cost(params: Any, *args: Any, loss: str = "linear") -> float:
        for key, point in points.items():
            if np.allclose(params, point):
                return _COSTS[key][0 if loss == "linear" else 1]
        raise AssertionError("unexpected point")

    def search(**kwargs: Any) -> Any:
        seen["p0"] = np.asarray(kwargs["p0"])
        return SimpleNamespace(
            success=True,
            parameters=points["search"].copy(),
            covariance=None,
            chi_squared=100.0,
            diagnostics={},
            message="",
        )

    monkeypatch.setattr(hc, "_fit_local", local)
    monkeypatch.setattr(hc, "_off_diag_cost", cost)
    monkeypatch.setattr(hc, "fit_with_cmaes", search)
    cfg = NLSQConfig.from_dict(
        {
            "analysis_mode": "two_component",
            "enable_cmaes": True,
            "loss": loss,
            "cmaes_warmstart_auto_skip": auto_skip,
        }
    )
    res = hc._fit_cmaes(model, c2[0], float(phi[0]), cfg, None)
    return res, seen, points


@pytest.mark.parametrize("auto_skip", [False, True])
def test_a_warm_start_costing_more_than_the_start_is_not_used(
    monkeypatch: pytest.MonkeyPatch, auto_skip: bool
) -> None:
    res, seen, points = _run(monkeypatch, "huber", auto_skip=auto_skip)
    np.testing.assert_allclose(
        seen["p0"], points["start"]
    )  # the search did not start at the warm start
    assert res.metadata["cmaes_winner"] == "start"  # it was no better than the start
    assert res.success is False


def test_a_warm_start_costing_no_more_than_the_start_still_skips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(_COSTS, "warm", (6.25, 3.0))
    res, seen, _ = _run(monkeypatch, "huber", auto_skip=True)
    assert "p0" not in seen  # auto-skip: the search never ran
    assert res.metadata["global_escape"] == "cmaes_warmstart_auto_skip"


def test_linear_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    res, seen, _ = _run(monkeypatch, "linear", auto_skip=True)
    assert "p0" not in seen
    assert res.metadata["global_escape"] == "cmaes_warmstart_auto_skip"
