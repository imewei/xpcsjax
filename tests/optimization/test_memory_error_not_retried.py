"""A typed allocation failure is one attempt, never a retry or a denser fallback (A77)."""

import logging
import time

import numpy as np
import pytest

from xpcsjax.optimization.nlsq.fallback_chain import (
    OptimizationStrategy,
    execute_optimization_with_fallback,
)
from xpcsjax.optimization.nlsq.recovery import diagnose_error, execute_with_recovery

_NUMPY_ALLOC = "Unable to allocate 12.0 GiB for an array with shape (1000000000,)"
_LOG = logging.getLogger("test_memory_error_not_retried")


def _model(x, a, b):
    return a * np.exp(-b * x)


def _recover(curve_fit_fn, strategy=OptimizationStrategy.STANDARD, **kwargs):
    x = np.arange(20) / 10.0
    return execute_with_recovery(
        residual_fn=_model,
        xdata=x,
        ydata=_model(x, 2.0, 1.3),
        initial_params=np.array([1.0, 1.0]),
        bounds=(np.array([0.1, 0.1]), np.array([10.0, 10.0])),
        strategy=strategy,
        log=_LOG,
        loss_name="linear",
        x_scale_value="jac",
        handle_nlsq_result_fn=lambda r, s: (r[0], r[1], {}),
        curve_fit_fn=curve_fit_fn,
        curve_fit_large_fn=kwargs.pop("curve_fit_large_fn", curve_fit_fn),
        **kwargs,
    )


@pytest.mark.parametrize("error", [MemoryError(), MemoryError(_NUMPY_ALLOC)])
def test_typed_memory_error_is_unrecoverable(error):
    d = diagnose_error(error, np.ones(2), None, 0)
    assert d["error_type"] == "out_of_memory"
    assert d["recovery_strategy"]["action"] == "no_recovery_available"


def test_text_contract_and_unrelated_errors_are_unchanged():
    out = diagnose_error(RuntimeError("RESOURCE_EXHAUSTED: Out of memory"), np.ones(2), None, 0)
    assert out["recovery_strategy"]["action"] == "no_recovery_available"
    other = diagnose_error(RuntimeError("something odd"), np.ones(2), None, 0)
    assert other["recovery_strategy"]["action"] == "generic_perturbation_5pct"


@pytest.mark.parametrize("message", ["", _NUMPY_ALLOC])
def test_recovery_runs_one_attempt_and_reraises_the_original(message):
    calls = []

    def fit(*a, **k):
        calls.append(1)
        raise MemoryError(message)

    with pytest.raises(MemoryError) as raised:
        _recover(fit)
    assert len(calls) == 1
    assert str(raised.value) == message


def test_text_based_out_of_memory_is_still_a_runtime_error_after_one_attempt():
    calls = []

    def fit(*a, **k):
        calls.append(1)
        raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory")

    with pytest.raises(RuntimeError, match="unrecoverable"):
        _recover(fit)
    assert len(calls) == 1


def test_an_accepted_earlier_solve_is_kept_when_a_retry_runs_out_of_memory():
    calls = []

    def fit(*a, **k):
        calls.append(1)
        if len(calls) == 1:  # moved, but covariance is NaN: kept as the best unknown candidate
            return np.array([2.0, 1.3]), np.full((2, 2), np.nan)
        raise MemoryError(_NUMPY_ALLOC)

    popt, pcov, info, _, status = _recover(fit)

    assert len(calls) == 2 and status == "converged"
    assert info["covariance_is_placeholder"] is True and np.all(np.isnan(pcov))
    np.testing.assert_allclose(popt, [2.0, 1.3])


@pytest.mark.parametrize("enable_recovery", [True, False])
@pytest.mark.parametrize(
    ("failure", "raised"),
    [
        (MemoryError(_NUMPY_ALLOC), MemoryError),
        (RuntimeError("RESOURCE_EXHAUSTED: Out of memory"), RuntimeError),
    ],
    ids=["typed", "text"],
)
def test_fallback_chain_does_not_degrade_to_a_denser_tier(enable_recovery, failure, raised):
    large, standard = [], []

    def large_fn(*a, **k):
        large.append(1)
        raise failure

    def standard_fn(*a, **k):
        standard.append(1)
        return np.array([2.0, 1.3]), np.eye(2) * 1e-4

    x = np.arange(20) / 10.0
    with pytest.raises(raised):
        execute_optimization_with_fallback(
            strategy=OptimizationStrategy.LARGE,
            wrapped_residual_fn=_model,
            xdata=x,
            ydata=_model(x, 2.0, 1.3),
            validated_params=np.array([1.0, 1.0]),
            nlsq_bounds=(np.array([0.1, 0.1]), np.array([10.0, 10.0])),
            loss_name="linear",
            x_scale_value="jac",
            config=None,
            start_time=time.time(),
            log=_LOG,
            enable_recovery=enable_recovery,
            execute_with_recovery_fn=lambda **k: _recover_with(k, standard_fn, large_fn),
            fit_with_hybrid_streaming_fn=None,
            streaming_available=False,
            curve_fit_fn=standard_fn,
            curve_fit_large_fn=large_fn,
        )
    assert len(large) == 1 and not standard


def _recover_with(kwargs, standard_fn, large_fn):
    """The wrapper's ``_execute_with_recovery``: ``logger`` is the executor's ``log``."""
    log = kwargs.pop("logger")
    kwargs = {**kwargs, "log": log}
    return execute_with_recovery(
        **kwargs,
        handle_nlsq_result_fn=lambda r, strategy: (r[0], r[1], {}),
        curve_fit_fn=standard_fn,
        curve_fit_large_fn=large_fn,
    )


@pytest.mark.parametrize(
    "message",
    ["Cannot infer layout of the argument", "cannot infer dtype", "no information available"],
)
def test_words_containing_inf_or_nan_are_not_numerical_instability(message):
    d = diagnose_error(RuntimeError(message), np.ones(2), None, 0)
    assert d["error_type"] != "numerical_instability"
    assert d["recovery_strategy"]["action"] == "generic_perturbation_5pct"


@pytest.mark.parametrize(
    "message",
    ["residual is NaN", "Jacobian contains NaNs", "array contains infinities", "cost is inf", "value was -inf", "infs found",
     "infinite residual", "result is Infinity", "parameters are not finite"],
)  # fmt: skip
def test_real_non_finite_messages_still_reset_to_the_bounds_centre(message):
    d = diagnose_error(RuntimeError(message), np.ones(2), None, 0)
    assert d["error_type"] == "numerical_instability"
    assert d["recovery_strategy"]["action"] == "reset_to_bounds_center"
