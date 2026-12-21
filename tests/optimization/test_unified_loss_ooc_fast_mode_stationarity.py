"""A sampled-cost stall is not reported as convergence where the loss floors the curvature.

In ``fast_chi2_mode`` the line search compares costs over every 10th chunk, while the gradient
and the normal equations come from every row. Here the sampled chunk pulls ``p`` up while the
two unsampled rows pull it down: every downhill trial raises the sampled cost and is rejected.
The stall must then be judged on the full gradient (1.5 at ``p = 0``, a downhill direction).
Under huber the two unsampled rows are floored; their ``sum(f_scaled**2)`` (~4.5e15) used to
inflate the stationarity threshold to ~95, so the stall was reported ``converged``.

The sample only pre-screens trial steps: when it rejects every damping, the search is repeated on
the full-data cost, which finds the downhill step. The fit now reaches the full-cost optimum and
reports ``converged`` only there (a premature ``converged`` or a ``line_search_stalled`` left at
``p = 0`` are both wrong).
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.optimization.nlsq import parallel_accumulator as pa
from xpcsjax.optimization.nlsq.covariance import _rho
from xpcsjax.optimization.nlsq.strategies import out_of_core

_LOG = logging.getLogger(__name__)
# Flat rows of a (1, 2, 2) grid; r = p - target. Chunk 0 (the only sampled one) holds row 0.
_TARGET = np.array([0.5, -3.0, -3.0, 0.0])
_CHUNKS = [np.array([0]), np.array([1]), np.array([2])]


def _cost(r, loss):
    return float(np.sum(r * r)) if loss == "linear" else float(np.sum(_rho(loss, r * r)[0]))


def _fit(monkeypatch, loss, *, fast):
    def fake_kernels(**_kwargs):
        def accumulate(p, _phi, _t1, _t2, target, _sigma):
            r = jnp.asarray(p)[0] - jnp.asarray(target)
            return pa.chunk_normal_equations(r, jnp.ones((r.size, 1)), loss)

        def chi2(p, _phi, _t1, _t2, target, _sigma):
            return _cost(np.asarray(p)[0] - np.asarray(target), loss)

        return accumulate, chi2

    monkeypatch.setattr(pa, "create_ooc_kernels", fake_kernels)
    monkeypatch.setattr(out_of_core, "get_stratified_chunk_iterator", lambda *_a: _CHUNKS)
    t = np.arange(2.0)
    data = SimpleNamespace(
        phi=np.array([0.0]),
        t1=t,
        t2=t,
        g2=_TARGET.reshape(1, 2, 2),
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
        fast_chi2_mode=fast,
        loss=loss,
    )


def test_the_fixture_premise(monkeypatch):
    # The full huber cost falls downhill (10.25 at 0, 8 at -1) while the sampled one rises.
    full = [_cost(p - _TARGET[:3], "huber") for p in (0.0, -1.0)]
    assert full == [pytest.approx(10.25), pytest.approx(8.0)]
    assert _cost(-1.0 - _TARGET[:1], "huber") > _cost(0.0 - _TARGET[:1], "huber")


@pytest.mark.parametrize("loss", ["linear", "soft_l1", "huber", "cauchy", "arctan"])
def test_a_sampled_stall_is_resolved_on_the_full_cost_and_converges_at_the_optimum(
    monkeypatch, loss
):
    popt, _, info = _fit(monkeypatch, loss, fast=True)

    # No downhill direction is left at the returned point: the gradient, normalised as in
    # test_unified_loss_ooc_robust_convergence (weights rho', Cauchy-Schwarz), is ~0.
    r = popt[0] - _TARGET[:3]
    w = np.ones_like(r) if loss == "linear" else _rho(loss, r * r)[1]
    cosine = abs(np.sum(w * r)) / (np.sqrt(np.sum(w)) * np.sqrt(np.sum(w * r * r)))
    assert cosine < 1e-3
    assert info["convergence_status"] == "converged"


@pytest.mark.parametrize("loss", ["huber", "cauchy", "arctan"])
def test_the_full_cost_fit_reaches_the_optimum_and_reports_converged(monkeypatch, loss):
    popt, _, info = _fit(monkeypatch, loss, fast=False)

    r = popt[0] - _TARGET[:3]
    assert info["convergence_status"] == "converged"
    assert abs(np.sum(_rho(loss, r * r)[1] * r)) < 1e-6
