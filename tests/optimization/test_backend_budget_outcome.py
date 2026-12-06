"""A61: a backend that exhausts its evaluation budget is not reported as converged."""

import logging

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import fit_nlsq_jax
from xpcsjax.optimization.nlsq.fallback_chain import apply_backend_outcome


@pytest.mark.parametrize("budget", [4, 1])
def test_real_laminar_fit_with_tiny_budget_reports_max_iter_not_converged(budget, caplog):
    data = _synthetic_data("laminar_flow", n_t=6, n_phi=2)
    cfg = ConfigManager(
        config_override=_config(
            "laminar_flow", extra_top={"optimization": {"nlsq": {"max_iterations": budget}}}
        )
    )
    with caplog.at_level(logging.INFO, logger="xpcsjax.optimization.nlsq.wrapper"):
        result = fit_nlsq_jax(data, cfg)
    assert result.convergence_status == "max_iter"
    # The post-processing summary reports that status, not one inferred from costs.
    lines = [m for m in caplog.messages if m.startswith(("SUCCESS:", "FAILED:", "MAX_ITER:"))]
    assert [m.split(":")[0] for m in lines] == ["MAX_ITER"]
    assert "Iterations: " in lines[0] and "function evaluations: " in lines[0]
    assert not [m for m in caplog.messages if m.startswith("  Cost:") or "\n  Cost:" in m]
    assert not result.success
    assert result.iterations > 0  # the real evaluation count, not 0
    assert np.all(np.isfinite(result.parameters))  # the candidate is kept


class _R:
    def __init__(self, **kw):
        self.__dict__.update(kw)


@pytest.mark.parametrize(
    ("kw", "status", "expected"),
    [
        ({"success": True, "status": 1, "nfev": 7}, "converged", "converged"),
        ({"success": False, "status": 0, "nfev": 4}, "converged", "max_iter"),
        ({"success": False, "status": -1, "nfev": 4}, "converged", "failed"),
        ({"success": False, "status": 0, "nfev": 4}, "failed", "failed"),
        ({}, "converged", "converged"),  # no metadata: heuristic kept
    ],
)
def test_apply_backend_outcome_mapping(kw, status, expected):
    info: dict = {}
    assert apply_backend_outcome(_R(**kw), info, status) == expected
    assert info.get("nfev") == kw.get("nfev")
    assert apply_backend_outcome((np.zeros(1), np.eye(1)), {}, "converged") == "converged"
