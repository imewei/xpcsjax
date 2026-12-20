"""An out-of-core fit whose cost or sum of squares is not finite is not reported as converged.

Targets of opposite sign and magnitude 1e154 give a finite robust cost (``huber`` is linear in
the residual) and exactly cancelling gradients, so the fit is stationary at the start; but the
sum of squares, ``20 * 1e308``, overflows to ``inf``.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.optimization.nlsq import parallel_accumulator as pa
from xpcsjax.optimization.nlsq.robust_loss import host_cost
from xpcsjax.optimization.nlsq.strategies import out_of_core

_LOG = logging.getLogger(__name__)
_N_T = 5
_N_ROWS = _N_T * (_N_T - 1)
# Stationary at the start: every pair of rows cancels exactly.
_CANCELLING = np.where(np.arange(_N_ROWS) % 2 == 0, 1e154, -1e154)
# Descends the cauchy cost of the 18 ordinary rows in several accepted steps and stops on xtol
# and ftol. The two outliers add a constant to that cost and almost nothing to its gradient,
# and keep the sum of squares infinite.
_OUTLIERS = np.concatenate([np.tile([1.0, 4.0], (_N_ROWS - 2) // 2), [1e154, -1e154]])


def _fit(
    monkeypatch,
    loss: str,
    targets: np.ndarray,
    max_iterations: int = 20,
    start: float = 0.0,
    bounds=None,
):
    """One parameter p, residual ``target - p`` on every row, started at ``start``."""

    def residual(p):
        return jnp.asarray(targets) - p[0]

    def fake_kernels(**_kwargs):
        def accumulate(p, *_args):
            return pa.chunk_normal_equations(
                residual(jnp.asarray(p)), -jnp.ones((_N_ROWS, 1)), loss
            )

        def chi2(p, *_args):
            r = np.asarray(residual(jnp.asarray(p)))
            return float(np.sum(r * r)) if loss == "linear" else host_cost(r, loss)

        return accumulate, chi2

    monkeypatch.setattr(pa, "create_ooc_kernels", fake_kernels)
    t = np.arange(float(_N_T))
    data = SimpleNamespace(
        phi=np.array([0.0]),
        t1=t,
        t2=t,
        g2=np.ones((1, _N_T, _N_T)),
        sigma=None,
        q=0.01,
        L=1e6,
        dt=1.0,
    )
    return out_of_core.fit_with_out_of_core_accumulation(
        None,
        data,
        False,
        ["D0"],
        np.full(1, start),
        bounds,
        _LOG,
        {"analyzer_parameters": {"dt": 1.0}, "optimization": {"max_iterations": max_iterations}},
        loss=loss,
    )


def test_stationary_exit_with_a_nonfinite_cost_or_ssr_is_not_converged(monkeypatch):
    _, _, info = _fit(monkeypatch, "huber", _CANCELLING)
    assert info["chi_squared"] == np.inf
    assert info["convergence_status"] == "failed"
    assert "non-finite" in info["failure_reason"]


def test_linear_is_not_checked_as_on_main(monkeypatch):
    """The non-finite check is robust-only: ``linear`` takes main's status and publishes no reason."""
    _, _, info = _fit(monkeypatch, "linear", _CANCELLING)
    assert info["chi_squared"] == np.inf
    assert "failure_reason" not in info
    assert info["convergence_status"] != "failed"


def test_xtol_ftol_exit_with_a_nonfinite_ssr_is_not_converged(monkeypatch):
    popt, _, info = _fit(monkeypatch, "cauchy", _OUTLIERS)
    assert info["iterations"] > 1 and 1.0 < popt[0] < 4.0  # the fit itself is fine ...
    assert info["chi_squared"] == np.inf  # ... but its sum of squares overflows
    assert info["convergence_status"] == "failed"
    assert "non-finite" in info["failure_reason"]


def test_finite_inputs_still_converge(monkeypatch):
    _, _, info = _fit(monkeypatch, "huber", np.full(_N_ROWS, 2.0))
    assert info["convergence_status"] == "converged"
    assert "failure_reason" not in info


def test_budget_exit_with_a_nonfinite_ssr_is_not_a_plain_max_iter(monkeypatch):
    """One iteration is not convergence, yet the overflowed sum of squares is still named."""
    _, _, info = _fit(monkeypatch, "cauchy", _OUTLIERS, max_iterations=1)
    assert info["iterations"] == 1
    assert info["chi_squared"] == np.inf
    assert info["convergence_status"] == "failed"
    assert "non-finite" in info["failure_reason"]


def test_budget_exit_with_a_finite_ssr_is_still_max_iter(monkeypatch):
    _, _, info = _fit(monkeypatch, "cauchy", np.tile([1.0, 4.0], _N_ROWS // 2), max_iterations=1)
    assert info["convergence_status"] == "max_iter"
    assert "failure_reason" not in info


@pytest.mark.parametrize("loss", ["linear", "huber", "soft_l1", "cauchy", "arctan"])
@pytest.mark.parametrize(("target", "start"), [(2.0, 1.0), (-2.0, 0.0)], ids=["upper", "lower"])
def test_a_minimum_on_an_active_bound_converges(monkeypatch, loss, target, start):
    """Residual ``target - p`` with ``p`` in [0, 1], started on the bound the cost falls towards:
    the minimum is the bound itself, every step points out of the box and clips back to it."""
    popt, _, info = _fit(
        monkeypatch,
        loss,
        np.full(_N_ROWS, target),
        start=start,
        bounds=(np.zeros(1), np.ones(1)),
    )
    np.testing.assert_allclose(popt, [start])
    assert info["convergence_status"] == "converged", info["convergence_status"]
