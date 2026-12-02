"""The stratified solve restarts once from a status 2, 3 or 4 stop (#117).

NLSQ's trust-region solve can stop on a tiny step or cost change while a collapsed trust
radius leaves it away from a minimum. The cost it reports as converged is then above the
cost a restart reaches.
"""

import numpy as np
import pytest
from nlsq import LeastSquares

from tests.optimization import test_observed_row_count as observed

_FTOL = 1e-8  # the default of ``fit_with_stratified_least_squares``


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


def _fit(monkeypatch, mode, n_t):
    monkeypatch.setattr(observed, "_N_T", n_t)
    monkeypatch.setattr(observed, "_N_PHI", 3)
    monkeypatch.setitem(
        observed._ROUTES,
        "stratified",
        ({"per_angle_mode": mode}, False, "stratified_least_squares_method"),
    )
    return observed._fit(monkeypatch, "stratified", np.full((3, n_t, n_t), 1e-3), n_tile=1)


def test_a_second_solve_from_the_returned_parameters_gains_nothing(monkeypatch, solves):
    # 3 angles, averaged scaling, 19,200 rows: the first solve stops with status 3 and
    # first-order optimality 156, 1.4e-5 above the cost a restart reaches.
    result = _fit(monkeypatch, "auto", 80)

    fitted = list(solves)
    kept = min(fitted, key=lambda call: abs(2.0 * call[0]["cost"] - result.chi_squared))
    again = LeastSquares().least_squares(**{**kept[1], "x0": np.asarray(kept[0]["x"])})

    assert again["cost"] > kept[0]["cost"] * (1.0 - 100 * _FTOL)
    assert len(fitted) == 2 and kept[0] is fitted[1][0]  # the polish ran and was kept


def test_a_converged_stop_keeps_the_first_solve(monkeypatch, solves):
    """A restart that gains less than ``ftol`` is dropped: the result is the first solve's."""
    result = _fit(monkeypatch, "constant", 30)

    np.testing.assert_array_equal(result.chi_squared, 2.0 * solves[0][0]["cost"])
