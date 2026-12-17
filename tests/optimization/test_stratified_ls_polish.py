"""The stratified solve restarts from a status 2, 3 or 4 stop until a restart gains nothing (#117).

NLSQ's trust-region solve can stop on a tiny step or cost change while a collapsed trust
radius leaves it away from a minimum. The cost it reports as converged is then above the
cost a restart reaches.
"""

import logging
import types

import numpy as np
import pytest
from nlsq import LeastSquares

from tests.optimization import test_observed_row_count as observed
from xpcsjax.optimization.exceptions import NLSQOptimizationError
from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
    _MAX_POLISH_RESTARTS,
    _native_solve_usable,
    _polish_early_stop,
)

_FTOL = 1e-8  # the default of ``fit_with_stratified_least_squares``
_LOG = logging.getLogger(__name__)


def _solve(status, cost, x=(1.0, 2.0), success=None):
    """A stand-in for one ``least_squares`` result."""
    return {
        "x": np.array(x),
        "cost": cost,
        "status": status,
        "success": status > 0 if success is None else success,
        "pcov": np.eye(2) * cost,
    }


def _ls(*outcomes):
    """A stand-in solver that returns (or raises) each outcome in turn and counts its calls."""
    calls = []

    def least_squares(**kwargs):
        calls.append(kwargs)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    return types.SimpleNamespace(least_squares=least_squares, calls=calls)


@pytest.mark.parametrize("status", [2, 3, 4])
@pytest.mark.parametrize(
    ("restart_cost", "kept"),
    [
        (100.0 * (1.0 - 2.0 * _FTOL), True),
        (100.0 * (1.0 - 1.01 * _FTOL), True),
        (100.0 * (1.0 - 0.99 * _FTOL), False),
        (100.0, False),
        (100.0 * 1.5, False),
    ],
)
def test_the_restart_is_kept_only_when_cheaper_by_more_than_ftol_times_cost(
    status, restart_cost, kept
):
    first = _solve(status, 100.0, x=(1.0, 2.0))
    restart = _solve(1, restart_cost, x=(1.5, 2.5))
    ls = _ls(restart)

    result = _polish_early_stop(ls, {"x0": None}, first, _FTOL, _LOG)

    np.testing.assert_array_equal(ls.calls[0]["x0"], first["x"])  # it restarts from the result
    assert len(ls.calls) == 1
    assert result is (restart if kept else first)
    if not kept:  # parameters, covariance and status are the first solve's, untouched
        np.testing.assert_array_equal(result["x"], [1.0, 2.0])
        np.testing.assert_array_equal(result["pcov"], 100.0 * np.eye(2))
        assert result["status"] == status


def test_a_restart_whose_squared_residuals_overflow_does_not_replace_the_incumbent():
    """``arctan`` keeps the native cost finite for residuals near 1e153, whose squares overflow."""
    incumbent_fun = np.array([3.0, 3.0, 3.0, 3.0])
    first = {**_solve(2, 2.92, x=(1.0,)), "fun": incumbent_fun}
    overflow = {**_solve(1, 2.356, x=(2.0,)), "fun": np.array([8e153, 8e153, 8e153, 0.0])}

    assert _native_solve_usable(first, "arctan")
    assert not _native_solve_usable(overflow, "arctan")
    assert _native_solve_usable(overflow, "linear")  # linear is unchanged

    result = _polish_early_stop(_ls(overflow), {"loss": "arctan"}, first, _FTOL, _LOG)

    assert result is first
    np.testing.assert_array_equal(result["x"], [1.0])


@pytest.mark.parametrize("status", [0, 1, -1])
def test_other_statuses_are_not_restarted(status):
    ls = _ls(_solve(1, 1.0))
    first = _solve(status, 100.0)

    assert _polish_early_stop(ls, {}, first, _FTOL, _LOG) is first
    assert not ls.calls


def test_a_cheaper_restart_that_did_not_succeed_does_not_replace_the_result():
    first = _solve(3, 100.0)
    exhausted = _solve(0, 99.9)  # max_nfev reached: success is False

    assert _polish_early_stop(_ls(exhausted), {}, first, _FTOL, _LOG) is first


@pytest.mark.parametrize("error", [ValueError("bad"), RuntimeError("bad"), FloatingPointError("x")])
def test_an_ordinary_restart_error_keeps_the_first_result(error, caplog):
    first = _solve(3, 100.0)

    with caplog.at_level(logging.WARNING):
        assert _polish_early_stop(_ls(error), {}, first, _FTOL, _LOG) is first

    assert "Polish restart failed" in caplog.text


@pytest.mark.parametrize("error", [NLSQOptimizationError("nan"), MemoryError()])
def test_a_typed_restart_failure_propagates(error):
    with pytest.raises(type(error)):
        _polish_early_stop(_ls(error), {}, _solve(3, 100.0), _FTOL, _LOG)


def test_a_kept_restart_that_stops_early_again_is_restarted_until_it_gains_nothing():
    first = _solve(4, 100.0, x=(1.0, 2.0))
    second = _solve(3, 50.0, x=(1.1, 2.1))
    third = _solve(3, 25.0, x=(1.2, 2.2))
    flat = _solve(3, 25.0, x=(1.3, 2.3))  # no gain: not kept, ends the chain
    ls = _ls(second, third, flat)

    result = _polish_early_stop(ls, {}, first, _FTOL, _LOG)

    assert result is third
    assert len(ls.calls) == 3
    np.testing.assert_array_equal(ls.calls[1]["x0"], second["x"])  # each from the last kept
    np.testing.assert_array_equal(ls.calls[2]["x0"], third["x"])


def test_the_restarts_stop_at_the_cap_even_when_each_still_gains():
    costs = [100.0 / 2 ** (k + 1) for k in range(_MAX_POLISH_RESTARTS + 3)]
    ls = _ls(*[_solve(3, c) for c in costs])

    result = _polish_early_stop(ls, {}, _solve(3, 100.0), _FTOL, _LOG)

    assert len(ls.calls) == _MAX_POLISH_RESTARTS
    assert result["cost"] == costs[_MAX_POLISH_RESTARTS - 1]


def test_a_superseded_solve_releases_its_dense_residual_and_jacobian():
    first = {**_solve(3, 100.0), "fun": np.zeros(4), "jac": np.zeros((4, 2))}
    second = {**_solve(3, 50.0), "fun": np.zeros(4), "jac": np.zeros((4, 2))}
    third = {**_solve(1, 25.0), "fun": np.zeros(4), "jac": np.zeros((4, 2))}

    # a status 1 stop ends the chain: the cheaper fourth outcome is never asked for
    ls = _ls(second, third, _solve(3, 10.0))

    result = _polish_early_stop(ls, {}, first, _FTOL, _LOG)

    assert result is third and len(ls.calls) == 2
    assert "jac" in third and "fun" in third  # the one returned is whole
    assert "jac" not in first and "fun" not in first
    assert "jac" not in second and "fun" not in second


def test_a_rejected_restart_after_a_kept_one_returns_the_kept_solve_whole():
    first = {**_solve(3, 100.0), "fun": np.zeros(4), "jac": np.zeros((4, 2))}
    kept = {**_solve(3, 50.0), "fun": np.zeros(4), "jac": np.zeros((4, 2))}
    ls = _ls(kept, _solve(0, 10.0))  # cheaper but success is False

    assert _polish_early_stop(ls, {}, first, _FTOL, _LOG) is kept
    assert len(ls.calls) == 2
    assert "jac" in kept and "fun" in kept
    assert "jac" not in first and "fun" not in first


@pytest.mark.parametrize("error", [NLSQOptimizationError("nan"), MemoryError()])
def test_a_typed_error_on_a_later_restart_propagates(error):
    with pytest.raises(type(error)):
        _polish_early_stop(_ls(_solve(3, 50.0), error), {}, _solve(3, 100.0), _FTOL, _LOG)


def test_a_later_restart_error_keeps_the_best_solve_so_far(caplog):
    first = _solve(3, 100.0)
    better = _solve(3, 50.0)

    with caplog.at_level(logging.WARNING):
        assert _polish_early_stop(_ls(better, ValueError("bad")), {}, first, _FTOL, _LOG) is better

    assert "Polish restart failed" in caplog.text


# --- the real solver on a small fixture -----------------------------------------------


@pytest.fixture
def solves(monkeypatch):
    """Record every ``least_squares`` call of the stratified solve: (result, call kwargs)."""
    calls = []
    real = LeastSquares.least_squares

    def spy(self, *args, **kwargs):
        result = real(self, *args, **kwargs)
        calls.append((result, kwargs))
        return result

    monkeypatch.setattr(LeastSquares, "least_squares", spy)
    return calls


def _fit(monkeypatch, mode, n_t, loss="linear"):
    monkeypatch.setattr(observed, "_N_T", n_t)
    monkeypatch.setattr(observed, "_N_PHI", 3)
    route = ({"per_angle_mode": mode}, False, "stratified_least_squares_method")
    monkeypatch.setitem(observed._ROUTES, "stratified", route)
    return observed._fit(
        monkeypatch, "stratified", np.full((3, n_t, n_t), 1e-3), n_tile=1, loss=loss
    )


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_a_second_solve_from_the_returned_parameters_gains_nothing(monkeypatch, solves, loss):
    # 3 angles, averaged scaling, 19,200 rows: the first solve stops with status 3 and
    # first-order optimality 156, 1.4e-5 above the cost a restart reaches.
    result = _fit(monkeypatch, "auto", 80, loss)

    fitted = list(solves)
    # The kept solve is the one whose parameters were returned. chi-squared is the plain sum of
    # squares, which is the native cost only under ``linear``, so it cannot pick the solve.
    returned = np.asarray(result.parameters)
    kept = min(
        fitted,
        key=lambda call: np.max(
            np.abs(returned[-(call[0]["x"].size - 2) :] / call[0]["x"][2:] - 1.0)
        ),
    )
    assert kept[1]["loss"] == loss
    again = LeastSquares().least_squares(**{**kept[1], "x0": np.asarray(kept[0]["x"])})

    # The real ftol. The polished cost sits about 3e-9 from the best reached, so on a CPU
    # whose trajectory differs this bound is the one to revisit, not the polish.
    assert again["cost"] > kept[0]["cost"] * (1.0 - _FTOL)
    # a restart ran and was kept; the chain ended on a restart that gained nothing
    assert len(fitted) >= 2 and kept[0] is not fitted[0][0]


def test_a_converged_stop_keeps_the_first_solve(monkeypatch, solves):
    """A restart that gains less than ``ftol`` is dropped: the result is the first solve's."""
    result = _fit(monkeypatch, "constant", 30)

    first = solves[0][0]
    # chi-squared is summed again from the final residuals, so it can differ from the solver
    # cost by round-off (1 ULP on some CPUs); a kept restart would differ by about ftol.
    np.testing.assert_allclose(result.chi_squared, 2.0 * first["cost"], rtol=1e-12)
    # the physics tail of the dense vector is the first solve's
    np.testing.assert_allclose(result.parameters[-first["x"].size :], first["x"], rtol=1e-12)
