"""Out-of-core robust fits reach scipy's optimum where the loss floors the curvature.

``huber``, ``cauchy`` and ``arctan`` floor a row's Gauss-Newton weight ``rho' + 2 rho'' z`` to
machine epsilon once the residual is large (``soft_l1`` never does). Where most rows are
floored, the loss-scaled ``J^T J`` is near zero; with unit coordinates and damping taken from
it, even the most damped trial step was huge and the fit stopped ``line_search_stalled``.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares

from tests.optimization.test_parallel_accumulator import shm_required
from tests.optimization.test_unified_loss_stage2 import _Problem
from xpcsjax.optimization.nlsq import parallel_accumulator as pa
from xpcsjax.optimization.nlsq.covariance import _rho
from xpcsjax.optimization.nlsq.strategies import out_of_core

LOSSES = ["linear", "soft_l1", "huber", "cauchy", "arctan"]
_LOG = logging.getLogger(__name__)


def _cost(r: np.ndarray, loss: str) -> float:
    return float(np.sum(r * r)) if loss == "linear" else float(np.sum(_rho(loss, r * r)[0]))


def _scipy_cost(fun, jac, start, loss: str) -> float:
    """``sum(rho)`` at scipy's optimum (scipy reports half of it)."""
    ref = least_squares(
        fun,
        start,
        jac=jac,
        loss=loss,
        f_scale=1.0,
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-14,
        max_nfev=5000,
    )
    return 2.0 * float(ref.cost)


# (a) one parameter, residual 2 - p on every row ------------------------------------------

_N_T = 5  # 20 off-diagonal rows


def _one_parameter_fit(monkeypatch, loss: str):
    """Fit ``r = 2 - p`` from ``p = 0`` through the real per-chunk rule (fake physics only)."""

    def residual(p):
        return jnp.full(_N_T * (_N_T - 1), 2.0) - p[0]

    def fake_kernels(**_kwargs):
        def accumulate(p, *_args):
            p = jnp.asarray(p)
            J = -jnp.ones((_N_T * (_N_T - 1), 1))
            return pa.chunk_normal_equations(residual(p), J, loss)

        def chi2(p, *_args):
            return _cost(np.asarray(residual(jnp.asarray(p))), loss)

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
        np.zeros(1),
        None,
        _LOG,
        {"analyzer_parameters": {"dt": 1.0}, "optimization": {"max_iterations": 50}},
        loss=loss,
    )


@pytest.mark.parametrize("loss", LOSSES)
def test_one_parameter_fit_from_far_off_reaches_the_optimum(monkeypatch, loss):
    popt, _, info = _one_parameter_fit(monkeypatch, loss)

    assert info["convergence_status"] == "converged"
    assert popt[0] == pytest.approx(2.0, abs=1e-6)
    expected = _scipy_cost(
        lambda p: 2.0 - np.full(20, p[0]), lambda p: -np.ones((20, 1)), np.zeros(1), loss
    )
    # scipy's optimum is an exact fit (cost 0), so compare absolutely: within 1e-3 of the
    # start's cost would be meaningless, 1e-10 is the cost of |p - 2| <= 2e-6.
    assert expected < 1e-12
    assert _cost(2.0 - np.full(20, popt[0]), loss) <= 1e-10


# (b) static-mode data with 10-sigma outliers, started 1-2 % off ---------------------------

_SHIFT = np.array([0.05] * 6 + [0.03, -0.02, 0.1])


@pytest.fixture(scope="module")
def problem():
    return _Problem()


def _fun(problem):
    return lambda p: np.asarray(problem.residual(jnp.asarray(p)))


def _jac(problem):
    return lambda p: np.asarray(problem.jacobian(jnp.asarray(p)))


def _check_against_scipy(problem, loss, popt, info, start):
    """Same cost as scipy from the same start (1e-3 relative), and a stationary point."""
    expected = _scipy_cost(_fun(problem), _jac(problem), start, loss)
    reached = _cost(_fun(problem)(popt), loss)
    assert reached == pytest.approx(expected, rel=1e-3)
    assert info["convergence_status"] == "converged"
    # Stationary in the metric of the first-order weights rho' (Cauchy-Schwarz pairing).
    f, J = _fun(problem)(popt), _jac(problem)(popt)
    w = np.ones_like(f) if loss == "linear" else _rho(loss, f * f)[1]
    gradient = J.T @ (w * f)
    scale = np.sqrt(np.einsum("i,ij,ij->j", w, J, J)) * np.sqrt(np.sum(w * f * f))
    assert np.max(np.abs(gradient) / scale) < 1e-6


@pytest.mark.parametrize("frac", [0.2, -0.2])
@pytest.mark.parametrize("loss", LOSSES)
def test_outlier_fit_started_off_reaches_scipys_optimum(problem, loss, frac):
    # 0.2 * _SHIFT: 1 % on contrast/offset, 0.6 / -0.4 / 2 % on D0 / alpha / D_offset.
    start = problem.truth * (1.0 + frac * _SHIFT)
    popt, _, info = problem.fit(loss, start)
    _check_against_scipy(problem, loss, popt, info, start)
    assert info["chi_squared"] == pytest.approx(problem.ssr(popt), rel=1e-9)


@shm_required
def test_the_worker_pool_reaches_the_same_optimum(problem, monkeypatch):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(var, "1")
    monkeypatch.setattr(out_of_core, "calculate_adaptive_chunk_size", lambda **_k: 25)
    monkeypatch.setattr(pa, "should_use_parallel_compute", lambda n: True)
    started = []
    original = pa.OOCComputePool.__init__

    def spy(self, *args, **kwargs):
        started.append(kwargs["physics_config"]["loss"])
        original(self, *args, **kwargs)

    monkeypatch.setattr(pa.OOCComputePool, "__init__", spy)
    start = problem.truth * (1.0 + 0.2 * _SHIFT)
    popt, _, info = problem.fit("cauchy", start)

    assert started == ["cauchy"]
    _check_against_scipy(problem, "cauchy", popt, info, start)
