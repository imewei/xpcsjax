"""Audit round 8 (batch A): recovery x_scale, engine-route x_scale length, null strings, attempts."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.nlsq.config import NLSQConfig as HomodyneNLSQConfig
from xpcsjax.optimization.nlsq.fallback_chain import OptimizationStrategy
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_engine_route import fit_two_component_via_engine
from xpcsjax.optimization.nlsq.recovery import execute_with_recovery
from xpcsjax.optimization.nlsq.wrapper import _resolve_recovery_max_attempts

_X = np.arange(4.0)
_Y = 2.0 + 3.0 * _X
_P0 = np.array([1.0, 1.0])


def _recover(solver, x_scale_value, max_attempts=None):
    return execute_with_recovery(
        lambda x, a, b: a + b * x,
        _X,
        _Y,
        _P0.copy(),
        None,
        OptimizationStrategy.STANDARD,
        logging.getLogger("test_audit_round8_a"),
        "linear",
        x_scale_value,
        lambda result, _strategy: (*result, {}),
        solver,
        solver,
        max_attempts=max_attempts,
    )


# --- index 7: the engine route validates x_scale length like the other joint paths ---------


def test_engine_route_rejects_wrong_length_x_scale():
    model, data, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    cfg = NLSQConfig(loss="linear", max_nfev=3, x_scale=np.ones(2))
    with pytest.raises(ValueError, match="x_scale has 2 entries"):
        fit_two_component_via_engine(model, data, phi, cfg, None)


# --- index 8: a YAML null on a string field takes the default -----------------------------


def test_null_string_fields_take_defaults():
    nulls = {
        "workflow": None,
        "goal": None,
        "loss": None,
        "hybrid_streaming": {"normalization_strategy": None},
        "multi_start": {"sampling_strategy": None},
        "anti_degeneracy": {
            "per_angle_mode": None,
            "regularization": {"mode": None},
            "gradient_monitoring": {"response": None},
        },
        "cmaes": {
            "preset": None,
            "restart_strategy": None,
            "refinement_workflow": None,
            "refinement_loss": None,
        },
    }
    got = HomodyneNLSQConfig.from_dict(nulls)
    want = HomodyneNLSQConfig.from_dict({})
    for name in (
        "workflow",
        "goal",
        "loss",
        "hybrid_normalization_strategy",
        "multi_start_sampling_strategy",
        "per_angle_mode",
        "regularization_mode",
        "gradient_collapse_response",
        "cmaes_preset",
        "cmaes_restart_strategy",
        "cmaes_refinement_workflow",
    ):
        assert getattr(got, name) is not None, name
        assert getattr(got, name) == getattr(want, name), name
    # A null refinement_loss means "follow loss": the unset value is None, same as absent.
    assert got.cmaes_refinement_loss is None
    assert want.cmaes_refinement_loss is None


# --- index 9: recovery.max_attempts bounds the recovery loop ------------------------------


def _count_attempts(max_attempts):
    calls: list[int] = []

    def solver(*_a, **_k):
        calls.append(1)
        return np.array([2.0, 3.0]), np.full((2, 2), np.inf)

    _recover(solver, "jac", max_attempts)
    return len(calls)


def test_recovery_max_attempts_is_resolved_from_config():
    assert _resolve_recovery_max_attempts({"recovery": {"max_attempts": 2}}) == 2
    assert _resolve_recovery_max_attempts({"recovery": {"max_attempts": None}}) is None
    assert _resolve_recovery_max_attempts({"recovery": {"max_attempts": "x"}}) is None
    assert _resolve_recovery_max_attempts({}) is None


@pytest.mark.parametrize("attempts,expected", [(None, 3), (2, 2), (1, 1), (0, 1)])
def test_recovery_loop_honours_max_attempts(attempts, expected):
    assert _count_attempts(attempts) == expected


# --- index 4: attribute-style results keep nit/status/cost like dict results ---------------


def test_attribute_result_keeps_nit_status_cost():
    from types import SimpleNamespace

    from xpcsjax.optimization.nlsq.result_builder import normalize_nlsq_result

    obj = SimpleNamespace(x=np.array([1.0, 2.0]), pcov=np.eye(2), nit=7, status=1, cost=0.25)
    _, _, info = normalize_nlsq_result(obj, "test")
    assert (info["nit"], info["status"], info["cost"]) == (7, 1, 0.25)
