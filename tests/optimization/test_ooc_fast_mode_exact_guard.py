"""``fast_chi2_mode`` samples the line-search cost; the fit it returns must not depend on it.

The sampled cost (every 10th chunk, rescaled) may only prune trial steps. A step is accepted on
the full-data cost, and a stall is declared only after the same search over the full-data cost has
also failed, so the returned point never costs more (under the configured loss) than the start or
than a step the sample rejected.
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
_LOSSES = ["linear", "soft_l1", "huber", "cauchy", "arctan"]


def _cost(r, loss) -> float:
    r = np.asarray(r, dtype=float)
    return float(np.sum(r * r)) if loss == "linear" else float(np.sum(_rho(loss, r * r)[0]))


def _fit(monkeypatch, loss, target, *, fast, jac=1.0, max_iterations=50):
    """Fit one parameter to one row per chunk (``r = p - target``); chunk 0 is the sampled one."""

    def fake_kernels(**_kwargs):
        def accumulate(p, _phi, _t1, _t2, row, _sigma):
            r = jnp.asarray(p)[0] - jnp.asarray(row)
            return pa.chunk_normal_equations(r, jac * jnp.ones((r.size, 1)), loss)

        def chi2(p, _phi, _t1, _t2, row, _sigma):
            return _cost(np.asarray(p)[0] - np.asarray(row), loss)

        return accumulate, chi2

    n = len(target)
    monkeypatch.setattr(pa, "create_ooc_kernels", fake_kernels)
    monkeypatch.setattr(
        out_of_core, "get_stratified_chunk_iterator", lambda *_a: [np.array([i]) for i in range(n)]
    )
    monkeypatch.setattr(pa, "should_use_parallel_compute", lambda *_a: False)  # in-process kernels
    # A (1, n, n) grid whose first n flat rows are the chunks; the fake kernels ignore t1/t2.
    t = np.arange(float(n))
    g2 = np.zeros(n * n)
    g2[:n] = target
    data = SimpleNamespace(
        phi=np.array([0.0]),
        t1=t,
        t2=t,
        g2=g2.reshape(1, n, n),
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
        {"analyzer_parameters": {"dt": 1.0}, "optimization": {"max_iterations": max_iterations}},
        fast_chi2_mode=fast,
        loss=loss,
    )


# 12 chunks so that only chunk 0 and 10 are sampled (stride 10): chunk 0 pulls p up, the rest down.
_STALL = np.array([0.5] + [-3.0] * 11)


@pytest.mark.parametrize("loss", _LOSSES)
def test_a_step_the_sample_rejects_but_the_full_cost_accepts_is_not_lost(monkeypatch, loss):
    popt, _, info = _fit(monkeypatch, loss, _STALL, fast=True)
    reference, _, _ = _fit(monkeypatch, loss, _STALL, fast=False)

    # The full-data cost is no higher than at the start or (convex losses; arctan has a local
    # minimum near 0.14 that the exact search also stops in) at the step the sample rejected.
    full = lambda p: _cost(p - _STALL, loss)  # noqa: E731
    assert full(popt[0]) <= full(0.0)
    if loss != "arctan":
        assert full(popt[0]) <= full(-1.0)
    assert info["convergence_status"] == "converged"
    assert full(popt[0]) <= full(reference[0]) * (1 + 1e-6) + 1e-9


# Chunks 0 and 10 (the sampled ones) lie far above; the rest slightly below. A Jacobian 10x too small
# makes every step 10x too long: it lands near 125, closer to the sampled targets (100) than the
# start, while the full cost rises past the start's (the full optimum is near 12.5).
_OVERSHOOT = np.array([100.0] + [-5.0] * 9 + [100.0, -5.0])


@pytest.mark.parametrize("loss", _LOSSES)
def test_a_step_the_sample_accepts_but_the_full_cost_rejects_is_not_kept(monkeypatch, loss):
    popt, _, info = _fit(monkeypatch, loss, _OVERSHOOT, fast=True, jac=0.1, max_iterations=1)

    full = lambda p: _cost(p - _OVERSHOOT, loss)  # noqa: E731
    assert full(popt[0]) <= full(0.0)
    assert info["chi_squared"] == pytest.approx(float(np.sum((popt[0] - _OVERSHOOT) ** 2)))


@pytest.mark.parametrize("loss", _LOSSES)
def test_the_default_does_not_change(monkeypatch, loss):
    # fast_chi2_mode off: the same search as before (full cost for the trial and the reference).
    popt, _, info = _fit(monkeypatch, loss, _STALL, fast=False)
    assert info["convergence_status"] == "converged"
    assert info["fast_chi2_mode"] is False
