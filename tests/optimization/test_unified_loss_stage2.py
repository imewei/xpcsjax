"""Stage 2 of the unified NLSQ loss: routes that minimize the configured loss.

Task 9: the out-of-core accumulator scales every chunk with the configured loss
(``robust_scale``), accepts or rejects a step on the cost ``sum(rho)``, stops on it, and
reports the plain sum of squares as ``chi_squared``.
"""

from __future__ import annotations

import logging
import types
from collections.abc import Callable
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares

from tests.optimization import test_fixed_parameters_integration as helpers
from tests.optimization.test_heterodyne_hybrid_streaming import _make_synthetic_heterodyne
from tests.optimization.test_laminar_streaming_route import _echo, _fake_optimizer
from tests.optimization.test_laminar_streaming_route import _fit as _laminar_fit
from tests.optimization.test_parallel_accumulator import shm_required
from xpcsjax.config import ConfigManager
from xpcsjax.core.jax_backend import compute_g2_scaled
from xpcsjax.optimization.nlsq import heterodyne_adapter
from xpcsjax.optimization.nlsq import parallel_accumulator as pa
from xpcsjax.optimization.nlsq.covariance import (
    _rho,
    gauss_newton_covariance,
    robust_scale_residual_jacobian,
)
from xpcsjax.optimization.nlsq.heterodyne_memory import NLSQStrategy
from xpcsjax.optimization.nlsq.heterodyne_stratified_data import build_heterodyne_stratified_data
from xpcsjax.optimization.nlsq.robust_loss import (
    robust_cost,
    robust_residual,
    robust_streaming_model,
    solve_applies_loss,
)
from xpcsjax.optimization.nlsq.strategies import executors as executors_module
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as heterodyne_streaming
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs
from xpcsjax.optimization.nlsq.strategies import out_of_core
from xpcsjax.optimization.nlsq.strategies.executors import StreamingExecutor
from xpcsjax.optimization.nlsq.strategies.hybrid_streaming import (
    fit_with_hybrid_streaming_optimizer,
)

LOSSES = ["soft_l1", "huber", "cauchy", "arctan"]
_NAMES = ["D0", "alpha", "D_offset"]
_N_PHI, _N_T = 3, 10
_SIGMA = 1e-4  # the noise level of the synthetic data
_OUTLIER = 1e-3  # 10 sigma, on every 10th row


class _Problem:
    """Static-mode data with outliers, and a model residual of its own for the references."""

    def __init__(self) -> None:
        raw = helpers._synthetic_data("static_isotropic", n_t=_N_T, n_phi=_N_PHI)
        t = np.arange(1, _N_T + 1) * helpers.DT
        self.phi = np.asarray(raw["phi"])
        self.t = t
        g2 = np.array(raw["g2"], dtype=float)
        g2.reshape(-1)[::10] += _OUTLIER
        self.g2 = g2
        self.data = types.SimpleNamespace(
            phi=self.phi,
            t1=t,
            t2=t,
            g2=g2,
            sigma=np.full(g2.shape, _SIGMA),
            q=helpers.Q,
            L=helpers.L,
            dt=helpers.DT,
        )
        self.truth = np.array(
            [*[helpers.CONTRAST] * _N_PHI, *[helpers.OFFSET] * _N_PHI, 8000.0, -1.2, 50.0]
        )
        # Off the optimum in every direction. The start is close enough (residuals of a few
        # sigma) for plain Gauss-Newton to converge under every loss, as scipy's trf does;
        # `far` is only evaluated, never fitted from.
        shift = np.array([0.05] * 6 + [0.03, -0.02, 0.1])
        self.start = self.truth * (1.0 + 0.003 * shift)
        self.far = self.truth * (1.0 + shift)
        t1, t2 = np.meshgrid(t, t, indexing="ij")
        self._t1, self._t2 = jnp.asarray(t1), jnp.asarray(t2)
        self._g2 = jnp.asarray(g2)
        self._off_diagonal = jnp.asarray(~np.eye(_N_T, dtype=bool))
        self.residual = jax.jit(self._residual)
        self.jacobian = jax.jit(jax.jacfwd(self._residual))

    def _residual(self, p):
        physical = jnp.concatenate([p[2 * _N_PHI :], jnp.zeros(4)])
        rows = []
        for i, phi in enumerate(self.phi):
            theory = compute_g2_scaled(
                physical,
                self._t1,
                self._t2,
                jnp.asarray(phi),
                helpers.Q,
                helpers.L,
                p[i],
                p[_N_PHI + i],
                helpers.DT,
            )[0]
            rows.append(jnp.where(self._off_diagonal, (self._g2[i] - theory) / _SIGMA, 0.0))
        return jnp.concatenate([r.ravel() for r in rows])

    def ssr(self, p) -> float:
        r = np.asarray(self.residual(jnp.asarray(p)))
        return float(np.sum(r * r))

    def cost(self, p, loss: str) -> float:
        r = np.asarray(self.residual(jnp.asarray(p)))
        return float(np.sum(_rho(loss, r * r)[0]))

    def flat(self):
        phi, t1, t2 = np.meshgrid(self.phi, self.t, self.t, indexing="ij")
        return phi.ravel(), t1.ravel(), t2.ravel(), self.g2.ravel(), self.data.sigma.ravel()

    def config(self, **optimization):
        return ConfigManager(
            config_override=helpers._config(
                "static_isotropic", extra_top={"optimization": optimization}
            )
        )

    def fit(self, loss, start=None, *, fast=False, **optimization):
        optimization.setdefault("max_iterations", 200)
        return out_of_core.fit_with_out_of_core_accumulation(
            stratified_data=None,
            data=self.data,
            per_angle_scaling=True,
            physical_param_names=_NAMES,
            initial_params=np.array(self.start if start is None else start),
            bounds=None,
            log=logging.getLogger(__name__),
            config=self.config(**optimization),
            fast_chi2_mode=fast,
            loss=loss,
        )

    def kernels(self, loss):
        t = jnp.asarray(self.t)
        return pa.create_ooc_kernels(
            per_angle_scaling=True,
            n_phi=_N_PHI,
            phi_unique=jnp.asarray(self.phi),
            t1_unique_global=t,
            t2_unique_global=t,
            n_t1=_N_T,
            n_t2=_N_T,
            q_val=helpers.Q,
            L_val=helpers.L,
            dt_val=helpers.DT,
            loss=loss,
        )


@pytest.fixture(scope="module")
def problem():
    return _Problem()


@pytest.fixture
def small_chunks(monkeypatch):
    """~25 rows per chunk: the 300 rows split into a dozen chunks (the pool needs >= 10)."""
    monkeypatch.setattr(out_of_core, "calculate_adaptive_chunk_size", lambda **_k: 25)


@pytest.fixture(scope="module")
def optima(problem):
    """The soft_l1 optimum A and the plain least-squares optimum B of the same data."""
    a = problem.fit("soft_l1")[0]
    b = problem.fit("linear")[0]
    # The premise of the acceptance tests: B has the lower sum of squares, A the lower cost.
    assert problem.ssr(b) < problem.ssr(a)
    assert problem.cost(a, "soft_l1") < problem.cost(b, "soft_l1")
    return a, b


# (a) the per-chunk rule -----------------------------------------------------------------


@pytest.mark.parametrize("loss", LOSSES)
def test_per_chunk_scaling_uses_the_configured_loss(problem, loss):
    phi, t1, t2, g2, sigma = problem.flat()
    p = jnp.asarray(problem.far)
    accumulate, chi2 = problem.kernels(loss)
    plain_accumulate, _ = problem.kernels("linear")
    edges = [0, 90, 200, g2.size]  # three uneven chunks
    jtj = jtr = 0.0
    cost = stationary_sq = ssr = 0.0
    metric = 0.0
    cost_only = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        args = (phi[lo:hi], t1[lo:hi], t2[lo:hi], g2[lo:hi], sigma[lo:hi])
        a, b, c = accumulate(p, *args)
        jtj, jtr = jtj + np.asarray(a), jtr + np.asarray(b)
        cost, stationary_sq, ssr = (
            x + float(y) for x, y in zip((cost, stationary_sq, ssr), c[:3], strict=True)
        )
        metric = metric + np.asarray(c[3:])
        cost_only += float(chi2(p, *args))

    # The rule is applied per row, so the chunk sums are the whole-data host values.
    f = np.asarray(problem.residual(p))
    J = np.asarray(problem.jacobian(p))
    f_s, J_s, ref_cost = robust_scale_residual_jacobian(f, J, loss=loss)
    np.testing.assert_allclose(jtj, J_s.T @ J_s, rtol=1e-9)
    np.testing.assert_allclose(jtr, J_s.T @ f_s, rtol=1e-9, atol=1e-9 * np.abs(jtr).max())
    # Sums over 300 rows of values near 1e3: summation order differs from numpy's at ~1e-11.
    np.testing.assert_allclose(cost, ref_cost, rtol=1e-9)
    np.testing.assert_allclose(cost_only, ref_cost, rtol=1e-9)
    np.testing.assert_allclose(ssr, np.sum(f * f), rtol=1e-9)
    # The damping metric: rho' + 2 rho'' z per row, rho' where robust_scale floors that to eps.
    _, rho1, rho2 = _rho(loss, f * f)
    curvature = rho1 + 2.0 * rho2 * f * f
    floored = curvature < np.finfo(float).eps
    weights = np.where(floored, rho1, curvature)
    np.testing.assert_allclose(metric, weights @ (J * J), rtol=1e-9)
    # Its stationarity partner sum((rho' f)**2 / w): sum(f_scaled**2) on the unfloored rows.
    np.testing.assert_allclose(stationary_sq, np.sum((rho1 * f) ** 2 / weights), rtol=1e-9)
    if not floored.any():
        np.testing.assert_allclose(stationary_sq, np.sum(f_s * f_s), rtol=1e-9)
    # Not vacuous: the plain kernel gives different normal equations on the same rows.
    plain_jtj = sum(
        np.asarray(plain_accumulate(p, *(x[lo:hi] for x in (phi, t1, t2, g2, sigma)))[0])
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    )
    assert not np.allclose(jtj, plain_jtj, rtol=1e-3)


def test_unknown_loss_is_rejected_by_the_kernel_factory(problem):
    with pytest.raises(ValueError, match="unknown robust loss"):
        problem.kernels("bogus")


# (b) acceptance on the cost -------------------------------------------------------------


def test_a_lower_ssr_but_higher_cost_step_is_rejected_under_soft_l1_and_accepted_under_linear(
    problem, optima
):
    a, b = optima
    ssr_a, ssr_b = problem.ssr(a), problem.ssr(b)

    # From the soft_l1 optimum every step towards B lowers the sum of squares and raises the cost.
    kept, _, info = problem.fit("soft_l1", a)
    assert problem.cost(kept, "soft_l1") <= problem.cost(a, "soft_l1") * (1 + 1e-9)
    assert problem.ssr(kept) - ssr_b > 0.5 * (ssr_a - ssr_b)
    assert info["cost"] == pytest.approx(problem.cost(kept, "soft_l1"), rel=1e-9)

    # The same start under plain least squares takes those steps.
    moved, _, _ = problem.fit("linear", a)
    assert problem.ssr(moved) < ssr_a - 0.5 * (ssr_a - ssr_b)


def test_a_robust_fit_descends_the_cost_not_the_sum_of_squares(problem, optima):
    a, b = optima
    # From B, soft_l1 accepts steps that RAISE the sum of squares because they lower the cost.
    moved, _, info = problem.fit("soft_l1", b)
    assert problem.ssr(moved) > problem.ssr(b)
    assert problem.cost(moved, "soft_l1") < problem.cost(b, "soft_l1")
    assert info["cost"] == pytest.approx(problem.cost(a, "soft_l1"), rel=1e-4)


# (c) the worker path and fast_chi2_mode -------------------------------------------------


@shm_required
def test_the_worker_kernels_carry_the_loss(problem, monkeypatch):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(var, "1")
    phi, t1, t2, g2, sigma = problem.flat()
    p = np.asarray(problem.start)
    boundaries = [(0, g2.size)]
    for loss in ("linear", "soft_l1", "cauchy"):
        accumulate, chi2 = problem.kernels(loss)
        with pa.OOCSharedArrays(phi, t1, t2, g2, sigma, boundaries) as shared:
            physics_config = {
                "phi_unique": problem.phi,
                "t1_unique": problem.t,
                "t2_unique": problem.t,
                "per_angle_scaling": True,
                "n_phi": _N_PHI,
                "n_t1": _N_T,
                "n_t2": _N_T,
                "q": helpers.Q,
                "L": helpers.L,
                "dt": helpers.DT,
                "loss": loss,
            }
            try:
                pa._ooc_worker_init(shared.get_refs(), physics_config, boundaries, 1)
                jtj, jtr, third = pa._ooc_compute_chunk((p, 0))
                worker_chi2 = pa._ooc_compute_chi2_chunk((p, 0))
            finally:
                pa._ooc_worker_cleanup()
        ref_jtj, ref_jtr, ref_third = accumulate(jnp.asarray(p), phi, t1, t2, g2, sigma)
        np.testing.assert_allclose(jtj, np.asarray(ref_jtj), rtol=1e-12)
        np.testing.assert_allclose(jtr, np.asarray(ref_jtr), rtol=1e-12)
        np.testing.assert_allclose(np.asarray(third), np.asarray(ref_third), rtol=1e-12)
        np.testing.assert_allclose(worker_chi2, float(chi2(jnp.asarray(p), phi, t1, t2, g2, sigma)))
        assert np.ndim(third) == (0 if loss == "linear" else 1)


@shm_required
def test_the_worker_pool_rejects_the_same_step(problem, optima, small_chunks, monkeypatch):
    a, b = optima
    ssr_a, ssr_b = problem.ssr(a), problem.ssr(b)
    monkeypatch.setattr(pa, "should_use_parallel_compute", lambda n: True)
    # A pool hides the iteration; the spy proves the fit really ran on it.
    started = []
    original = pa.OOCComputePool.__init__

    def spy(self, *args, **kwargs):
        started.append(kwargs["physics_config"]["loss"])
        original(self, *args, **kwargs)

    monkeypatch.setattr(pa.OOCComputePool, "__init__", spy)

    kept, _, info = problem.fit("soft_l1", a, max_iterations=30)

    assert started == ["soft_l1"]
    assert problem.cost(kept, "soft_l1") <= problem.cost(a, "soft_l1") * (1 + 1e-9)
    assert problem.ssr(kept) - ssr_b > 0.5 * (ssr_a - ssr_b)
    assert info["cost"] == pytest.approx(problem.cost(kept, "soft_l1"), rel=1e-9)


def test_fast_chi2_mode_estimates_the_cost(problem, optima, small_chunks):
    a, b = optima
    # 12 chunks, every 10th evaluated: the estimate must still be the cost, so the fit leaves B
    # for A although that raises the sum of squares.
    moved, _, info = problem.fit("soft_l1", b, fast=True)
    assert problem.cost(moved, "soft_l1") < problem.cost(b, "soft_l1")
    assert problem.ssr(moved) > problem.ssr(b)
    assert info["fast_chi2_mode"] is True
    # The reported numbers are not subsampled.
    assert info["cost"] == pytest.approx(problem.cost(moved, "soft_l1"), rel=1e-9)


# (d) chi_squared stays the plain sum of squares -----------------------------------------


@pytest.mark.parametrize("loss", LOSSES)
def test_chi_squared_is_the_plain_sum_of_squares_at_the_returned_parameters(problem, loss):
    popt, pcov, info = problem.fit(loss)
    assert info["chi_squared"] == pytest.approx(problem.ssr(popt), rel=1e-9)
    assert info["cost"] == pytest.approx(problem.cost(popt, loss), rel=1e-9)
    assert info["loss"] == loss
    assert info["cost"] != pytest.approx(info["chi_squared"], rel=1e-3)  # the two are distinct
    assert np.all(np.isfinite(pcov))


def test_covariance_pairs_the_scaled_normal_matrix_with_the_cost(problem):
    popt, pcov, info = problem.fit("soft_l1")
    f = np.asarray(problem.residual(jnp.asarray(popt)))
    J = np.asarray(problem.jacobian(jnp.asarray(popt)))
    f_s, J_s, cost = robust_scale_residual_jacobian(f, J, loss="soft_l1")
    dof = info["n_observed"] - info["n_params_effective"]
    expected = cost / dof * np.linalg.inv(J_s.T @ J_s)
    np.testing.assert_allclose(pcov, expected, rtol=1e-6)


# (e) against scipy, and `linear` unchanged ---------------------------------------------


@pytest.mark.parametrize("loss", LOSSES)
def test_cost_matches_scipy_least_squares(problem, loss):
    def fun(p):
        return np.asarray(problem.residual(jnp.asarray(p)))

    def jac(p):
        return np.asarray(problem.jacobian(jnp.asarray(p)))

    reference = least_squares(
        fun,
        problem.start,
        jac=jac,
        loss=loss,
        f_scale=1.0,
        x_scale="jac",
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-14,
        max_nfev=2000,
    )
    popt, _, info = problem.fit(loss)

    # scipy reports 0.5 * sum(rho); the route reports sum(rho).
    assert info["cost"] == pytest.approx(2.0 * reference.cost, rel=1e-3)
    assert info["cost"] == pytest.approx(problem.cost(popt, loss), rel=1e-9)


def test_linear_keeps_the_plain_least_squares_contract(problem):
    popt, _, info = problem.fit("linear")
    # No robust-loss keys, and the cost slot is the sum of squares itself.
    assert "cost" not in info
    assert "loss" not in info
    assert info["chi_squared"] == pytest.approx(problem.ssr(popt), rel=1e-9)
    accumulate, _ = problem.kernels("linear")
    phi, t1, t2, g2, sigma = problem.flat()
    _, _, third = accumulate(jnp.asarray(popt), phi, t1, t2, g2, sigma)
    assert np.ndim(third) == 0


# the route: the loss reaches the accumulator, the cost reaches the ranking -----------------


def _route(fit_ooc, **kwargs):
    from tests.optimization.test_out_of_core_route import _FakeConfig, _NullLogger
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.wrapper_out_of_core_route import run_out_of_core_route

    return run_out_of_core_route(
        stratified_data=None,
        data=object(),
        per_angle_scaling=True,
        physical_param_names=["p0", "p1", "p2"],
        initial_params=np.zeros(9),
        bounds=None,
        logger=_NullLogger(),
        config=_FakeConfig({}),
        analysis_mode=AnalysisMode.STATIC_ISOTROPIC,
        n_points=1_000,
        n_phi=3,
        resolved_physical=None,
        start_time=0.0,
        strategy_reason="forced",
        recovery_tag="out_of_core_delegation",
        fit_ooc=fit_ooc,
        **kwargs,
    )


def _canned(**extra):
    seen = {}

    def fit(*, initial_params, **kwargs):
        seen.update(kwargs)
        info = {"chi_squared": 130.0, "convergence_status": "converged", "iterations": 5, **extra}
        return np.zeros(len(initial_params)), np.eye(len(initial_params)), info

    return fit, seen


def test_the_route_hands_the_loss_to_the_accumulator():
    fit, seen = _canned()
    _route(fit, loss_name="cauchy")
    assert seen["loss"] == "cauchy"
    fit, seen = _canned()
    _route(fit)
    assert seen["loss"] == "linear"


def test_the_route_carries_the_accumulated_cost_for_ranking():
    from xpcsjax.optimization.nlsq.robust_loss import ranking_costs, take_cost

    fit, _ = _canned(cost=77.5, loss="soft_l1")
    with ranking_costs():
        assert take_cost(_route(fit, loss_name="soft_l1", rank_loss="soft_l1")) == 77.5
        # Nobody asked to rank: no cost is attached (and linear never attaches one).
        assert take_cost(_route(fit, loss_name="soft_l1")) is None
    # The explicit ``rank_loss`` is the request, as for every other homodyne route: a multistart
    # worker passes ``_rank_cost=True`` without entering ``ranking_costs()``.
    assert take_cost(_route(fit, loss_name="soft_l1", rank_loss="soft_l1")) == 77.5
    fit, _ = _canned()  # a linear accumulator reports no cost
    with ranking_costs():
        assert take_cost(_route(fit, rank_loss="soft_l1")) is None


def test_the_route_publishes_the_failure_reason_of_a_failed_fit():
    reason = "non-finite cost or sum of squares (cost=1.0, ssr=inf)"
    fit, _ = _canned(convergence_status="failed", failure_reason=reason)
    result = _route(fit, loss_name="cauchy")
    assert result.convergence_status == "failed"
    assert result.nlsq_diagnostics["failure_reason"] == reason
    fit, _ = _canned()
    assert "failure_reason" not in _route(fit, loss_name="cauchy").nlsq_diagnostics


@pytest.mark.parametrize(
    ("cost", "ssr"), [(float("nan"), 130.0), (float("inf"), 130.0), (77.5, float("inf"))]
)
def test_a_non_finite_cost_or_overflowed_sum_of_squares_is_ineligible(cost, ssr):
    from xpcsjax.optimization.nlsq.robust_loss import ranking_costs, take_cost

    fit, _ = _canned(cost=cost, chi_squared=ssr, loss="soft_l1")
    with ranking_costs():
        stamped = take_cost(_route(fit, loss_name="soft_l1", rank_loss="soft_l1"))
    assert stamped == float("inf")


@pytest.mark.parametrize(
    ("optimization", "expected"),
    [
        ({}, "soft_l1"),  # the wrapper's default loss
        ({"nlsq": {"loss": "huber"}}, "huber"),
        ({"nlsq": {"loss": "linear"}}, "linear"),
    ],
)
def test_the_wrapper_fits_the_configured_loss_out_of_core(monkeypatch, optimization, expected):
    from tests.optimization.test_homodyne_covariance_contract import _force_strategy
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax

    _force_strategy(monkeypatch, "OUT_OF_CORE")
    losses = []
    original = pa.create_ooc_kernels

    def spy(**kwargs):
        losses.append(kwargs.get("loss", "linear"))
        return original(**kwargs)

    monkeypatch.setattr(pa, "create_ooc_kernels", spy)
    optimization = {"max_iterations": 3, **optimization}
    optimization["nlsq"] = {"max_iterations": 3, **optimization.get("nlsq", {})}
    config = helpers._config("static_isotropic", extra_top={"optimization": optimization})
    result = fit_nlsq_jax(
        helpers._synthetic_data("static_isotropic"),
        ConfigManager(config_override=config),
        use_adapter=False,
    )

    assert result.recovery_actions == ["out_of_core_delegation"]
    assert losses == [expected]


def test_a_multistart_worker_ranks_an_out_of_core_start_by_its_cost(monkeypatch):
    """The worker asks for the cost itself (``_rank_cost=True``), outside any ``ranking_costs()``
    block: the out-of-core start must still arrive scored, not ranked by chi-squared."""
    from tests.optimization.test_homodyne_covariance_contract import _force_strategy
    from xpcsjax.optimization.nlsq import core

    _force_strategy(monkeypatch, "OUT_OF_CORE")
    optimization = {"max_iterations": 3, "nlsq": {"max_iterations": 3, "loss": "soft_l1"}}
    config = ConfigManager(
        config_override=helpers._config(
            "static_isotropic", extra_top={"optimization": optimization}
        )
    )
    worker = core._SingleFitWorker(config, True, "static_isotropic")
    values = dict(
        zip(
            config.config["initial_parameters"]["parameter_names"],
            config.config["initial_parameters"]["values"],
            strict=True,
        )
    )
    start = np.array(
        [
            values.get(n, 0.5 if n == "contrast" else 1.0)
            for n in core._get_param_names("static_isotropic")
        ]
    )
    out = worker(helpers._synthetic_data("static_isotropic"), start)
    assert out.data_cost is not None and np.isfinite(out.data_cost)


def test_both_out_of_core_call_sites_pass_the_loss_and_the_ranking_loss():
    import ast
    from pathlib import Path

    package = Path(out_of_core.__file__).parents[1]
    for name in ("wrapper.py", "wrapper_stratified_route.py"):
        tree = ast.parse((package / name).read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "run_out_of_core_route"
        ]
        assert len(calls) == 1, name
        assert {"loss_name", "rank_loss"} <= {k.arg for k in calls[0].keywords}, name


# --- Task 10: streaming routes ---------------------------------------------------------------
# Real solves: the basic fallback (4 losses x 3 starts against SciPy), StreamingExecutor, the
# adapter's STREAMING tier. Spied (the optimizer is replaced by a recorder, then the captured
# model is probed row by row): the laminar stratified route and the two_component route, whose
# real fits take minutes. Every spy compares a non-linear capture with a ``linear`` capture.

_STREAM_N = 600
_STREAM_X = np.linspace(0.0, 3.0, _STREAM_N)
_STREAM_Y = 2.0 * np.exp(-1.3 * _STREAM_X) + 0.01 * np.random.default_rng(3).standard_normal(
    _STREAM_N
)
_STREAM_Y[::37] += 2.5  # outliers beyond f_scale = 1, so huber differs from linear too
_STREAM_START = {"optimum": [2.0, 1.3], "offset": [2.2, 1.4], "far": [1.0, 0.5]}


def _stream_raw_residual(p: np.ndarray) -> np.ndarray:
    return _STREAM_Y - p[0] * np.exp(-p[1] * _STREAM_X)


def _stream_cost(p: np.ndarray, loss: str) -> float:
    return float(robust_cost(jnp.asarray(_stream_raw_residual(np.asarray(p))), loss))


class _StreamResidual:
    """A stratified-style residual: the full residual vector from the parameters alone."""

    def jax_residual(self, p: Any) -> Any:
        return jnp.asarray(_STREAM_Y) - p[0] * jnp.exp(-p[1] * jnp.asarray(_STREAM_X))


def _scipy_cost(loss: str) -> float:
    ref = least_squares(_stream_raw_residual, [2.0, 1.3], loss=loss, x_scale="jac")
    return _stream_cost(ref.x, loss)


class _Recorder:
    """An optimizer that records its ``fit`` call and answers with the start point."""

    calls: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, config: Any = None) -> None:
        self.config = config

    def fit(self, **kwargs: Any) -> dict[str, Any]:
        type(self).calls.append({**kwargs, "config": self.config})
        return {"x": np.asarray(kwargs["p0"], dtype=float), "success": True}


def _g(r: np.ndarray, loss: str) -> np.ndarray:
    return np.asarray(robust_residual(jnp.asarray(r), loss))


def test_streaming_model_is_the_data_minus_g_of_the_residual_by_row_id() -> None:
    y = np.array([5.0, 1.0, 3.0, 9.0, 2.0])
    model = lambda x, a: a * jnp.asarray(x)[..., 0] if np.ndim(x) == 2 else a * jnp.asarray(x)  # noqa: E731
    wrapped = robust_streaming_model(model, y, "soft_l1")
    ids = np.array([4, 0, 3])  # shuffled, with an interior gap
    x_flat = ids.astype(float)
    expect = y[ids] - _g(y[ids] - model(x_flat, 2.0), "soft_l1")
    np.testing.assert_allclose(wrapped(x_flat, 2.0), expect, rtol=1e-13)
    x_cols = np.column_stack([x_flat, np.zeros(3), ids.astype(float)])  # ids in the last column
    np.testing.assert_allclose(wrapped(x_cols, 2.0), expect, rtol=1e-13)
    assert robust_streaming_model(model, y, "linear") is model


@pytest.mark.parametrize("start", list(_STREAM_START))
@pytest.mark.parametrize("loss", LOSSES)
def test_basic_streaming_reaches_the_scipy_cost(loss: str, start: str) -> None:
    p, pcov, info = fit_with_hybrid_streaming_optimizer(
        _StreamResidual(),
        _STREAM_X,
        _STREAM_Y,
        np.array(_STREAM_START[start]),
        None,
        logging.getLogger("t10"),
        loss=loss,
    )
    reference = _scipy_cost(loss)
    assert _stream_cost(p, loss) <= reference * (1 + 1e-3)
    assert _stream_cost(p, loss) >= reference * (1 - 1e-9)  # it is a minimum of that very cost
    # The loss is not a no-op here: the linear optimum costs more under it.
    linear_p = least_squares(_stream_raw_residual, [2.0, 1.3]).x
    assert _stream_cost(linear_p, loss) > reference * (1 + 1e-3)
    # The covariance is nlsq's estimator for this loss, from the raw residual (not the wrapped one).
    jac = np.column_stack(
        [-np.exp(-p[1] * _STREAM_X), p[0] * _STREAM_X * np.exp(-p[1] * _STREAM_X)]
    )
    expect = gauss_newton_covariance(
        _stream_raw_residual(p), -jac, n_valid=_STREAM_N, n_params=2, loss=loss
    )
    np.testing.assert_allclose(pcov, expect, rtol=1e-6)
    assert not info["covariance_is_placeholder"]


def _record(monkeypatch: pytest.MonkeyPatch, module: Any) -> list[dict[str, Any]]:
    _Recorder.calls = []
    monkeypatch.setattr(module, "AdaptiveHybridStreamingOptimizer", _Recorder)
    return _Recorder.calls


@pytest.mark.parametrize("loss", ["linear", "huber"])
def test_basic_streaming_hands_nlsq_the_data_as_target(
    monkeypatch: pytest.MonkeyPatch, loss: str
) -> None:
    calls = _record(monkeypatch, hs)
    p0 = np.array([2.0, 1.3])
    fit_with_hybrid_streaming_optimizer(
        _StreamResidual(), _STREAM_X, _STREAM_Y, p0, None, logging.getLogger("t10"), loss=loss
    )
    (call,) = calls
    ids, target = call["data_source"]
    np.testing.assert_array_equal(ids, np.arange(_STREAM_N))  # same ids as today, 1-D
    np.testing.assert_array_equal(target, _STREAM_Y)  # the data, never a zero target
    raw = _STREAM_Y - _stream_raw_residual(p0)  # y - r: the model
    expect = raw if loss == "linear" else _STREAM_Y - _g(_stream_raw_residual(p0), loss)
    np.testing.assert_allclose(call["func"](ids, *p0), expect, rtol=1e-12)


def test_streaming_executor_minimizes_the_loss_and_keeps_the_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = StreamingExecutor({"chunk_size": 5000}).execute(
        _StreamResidual(),
        _STREAM_X,
        _STREAM_Y,
        np.array([1.0, 0.5]),
        (np.array([-10.0, -10.0]), np.array([10.0, 10.0])),
        "cauchy",
        1.0,
        logging.getLogger("t10"),
    )
    assert _stream_cost(result.popt, "cauchy") <= _scipy_cost("cauchy") * (1 + 1e-3)
    assert not result.info.get("covariance_is_placeholder")
    assert np.isfinite(result.pcov).all()
    calls = _record(monkeypatch, executors_module)
    StreamingExecutor().execute(
        _StreamResidual(), _STREAM_X, _STREAM_Y, np.array([2.0, 1.3]), None, "arctan", 1.0,
        logging.getLogger("t10"),
    )  # fmt: skip
    ids, target = calls[0]["data_source"]
    np.testing.assert_array_equal(target, _STREAM_Y)
    np.testing.assert_allclose(
        calls[0]["func"](ids, 2.0, 1.3),
        _STREAM_Y - _g(_stream_raw_residual(np.array([2.0, 1.3])), "arctan"),
        rtol=1e-12,
    )


@pytest.fixture
def adapter_streaming() -> Any:
    wrapper = heterodyne_adapter.NLSQWrapper(["a", "b"])
    xdata = np.arange(_STREAM_N, dtype=np.float64)
    residual = jnp.asarray

    def wrapped(x: Any, *params: Any) -> Any:
        full = jnp.asarray(_STREAM_Y) - params[0] * jnp.exp(-params[1] * jnp.asarray(_STREAM_X))
        return residual(full)[jnp.asarray(x).astype(jnp.result_type(int))]

    def call(loss: str, p0: list[float]) -> Any:
        return wrapper._call_tier(
            tier=NLSQStrategy.STREAMING,
            wrapped_fn=wrapped,
            xdata=xdata,
            ydata=np.zeros(_STREAM_N),
            p0=np.array(p0),
            lower_bounds=np.array([-np.inf, -np.inf]),
            upper_bounds=np.array([np.inf, np.inf]),
            n_data=_STREAM_N,
            n_params=2,
            method="trf",
            loss=loss,
        )

    return call, wrapped


@pytest.mark.parametrize("loss", ["soft_l1", "arctan"])
def test_adapter_streaming_tier_minimizes_the_loss_and_reports_the_raw_residual(
    adapter_streaming: Any, loss: str
) -> None:
    call, wrapped = adapter_streaming
    raw = call(loss, [1.0, 0.5])
    popt = np.asarray(raw["x"])
    assert _stream_cost(popt, loss) <= _scipy_cost(loss) * (1 + 1e-3)
    # ``fun`` is the raw residual, so chi-squared and the convergence heuristics read the SSR.
    expected = _stream_raw_residual(popt)  # atol: jnp.exp vs np.exp differ by 1 ulp of O(1) operands
    np.testing.assert_allclose(
        raw["fun"], expected, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(expected)))
    )
    jac = np.column_stack(
        [-np.exp(-popt[1] * _STREAM_X), popt[0] * _STREAM_X * np.exp(-popt[1] * _STREAM_X)]
    )
    expect = gauss_newton_covariance(
        _stream_raw_residual(popt), -jac, n_valid=_STREAM_N, n_params=2, loss=loss
    )
    np.testing.assert_allclose(raw["pcov"], expect, rtol=1e-6)


def test_adapter_streaming_tier_target_and_linear_call_arguments(
    monkeypatch: pytest.MonkeyPatch, adapter_streaming: Any
) -> None:
    call, wrapped = adapter_streaming
    calls = _record(monkeypatch, heterodyne_adapter)
    call("linear", [2.0, 1.3])
    call("cauchy", [2.0, 1.3])
    lin, rob = calls
    assert lin["func"] is wrapped  # linear: the optimizer is called exactly as before
    for c in (lin, rob):
        np.testing.assert_array_equal(c["data_source"][0], np.arange(_STREAM_N))
        np.testing.assert_array_equal(c["data_source"][1], np.zeros(_STREAM_N))
    ids = np.arange(_STREAM_N, dtype=float)
    expect = _g(_stream_raw_residual(np.array([2.0, 1.3])), "cauchy")  # y = 0: f = g(r)
    # atol: a near-zero residual entry would compare the 1-ulp jnp.exp vs np.exp noise
    np.testing.assert_allclose(
        rob["func"](ids, 2.0, 1.3), expect, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(expect)))
    )


_STRATIFY_AND_CONFIG = helpers._hybrid_streaming_fake_stratify_and_config


def _capture_laminar(monkeypatch: pytest.MonkeyPatch, loss: str) -> dict[str, Any]:
    seen = _fake_optimizer(monkeypatch, _echo())
    original = _STRATIFY_AND_CONFIG  # not the patched one: a second capture would chain onto it

    def with_loss(*args: Any, **kwargs: Any) -> Any:
        kwargs["extra_nlsq"] = {**kwargs["extra_nlsq"], "loss": loss}
        return original(*args, **kwargs)

    monkeypatch.setattr(helpers, "_hybrid_streaming_fake_stratify_and_config", with_loss)
    _laminar_fit(monkeypatch, np.full((3, 10, 10), 0.01), n_phi=3)
    return dict(seen)


def test_laminar_streaming_wraps_the_whitened_model_and_keeps_the_grid_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lin = _capture_laminar(monkeypatch, "linear")
    rob = _capture_laminar(monkeypatch, "soft_l1")
    x_lin, y_lin = lin["data_source"]
    x_rob, y_rob = rob["data_source"]
    np.testing.assert_array_equal(y_rob, y_lin)  # the (whitened) data stays the target
    assert x_rob.shape == (len(y_lin), x_lin.shape[1] + 1)
    np.testing.assert_array_equal(
        x_rob[:, :-1], x_lin
    )  # column 0 (phi group) and any id: unchanged
    np.testing.assert_array_equal(x_rob[:, -1], np.arange(len(y_lin)))
    # nlsq's own residual weighting is left as it is (warm-up only).
    assert rob["config"].enable_residual_weighting == lin["config"].enable_residual_weighting
    rows = np.arange(0, len(y_lin), len(y_lin) // 50)
    p0 = np.asarray(lin["p0"], dtype=float)
    model = np.asarray(lin["func"](x_lin[rows], *p0))
    expect = y_lin[rows] - _g(y_lin[rows] - model, "soft_l1")
    np.testing.assert_allclose(np.asarray(rob["func"](x_rob[rows], *p0)), expect, rtol=1e-10)


def _capture_heterodyne(
    monkeypatch: pytest.MonkeyPatch, loss: str, weights: np.ndarray | None = None
) -> dict[str, Any]:
    calls = _record(monkeypatch, heterodyne_streaming)
    model, c2, phi = _make_synthetic_heterodyne()
    strat = build_heterodyne_stratified_data(model, c2, phi, weights=weights)
    lower, upper = model.param_manager.get_bounds()
    heterodyne_streaming.fit_with_stratified_hybrid_streaming_heterodyne(
        stratified_data=strat,
        model=model,
        physical_param_names=list(model.param_manager.varying_names),
        initial_params=np.asarray(model.param_manager.get_initial_values()),
        bounds=(np.asarray(lower), np.asarray(upper)),
        hybrid_config={"enable": True, "warmup_iterations": 30, "chunk_size": 4000},
        anti_degeneracy_config={"per_angle_mode": "constant"},
        loss=loss,
    )
    return calls[-1]


def test_two_component_streaming_wraps_the_model_and_leaves_linear_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lin = _capture_heterodyne(monkeypatch, "linear")
    rob = _capture_heterodyne(monkeypatch, "cauchy")
    x_lin, y_lin = lin["data_source"]
    x_rob, y_rob = rob["data_source"]
    np.testing.assert_array_equal(y_rob, y_lin)
    np.testing.assert_array_equal(x_rob[:, :-1], x_lin)
    np.testing.assert_array_equal(x_rob[:, -1], np.arange(len(y_lin)))
    rows = np.arange(0, len(y_lin), max(1, len(y_lin) // 40))
    p0 = np.asarray(lin["p0"], dtype=float)
    model = np.asarray(lin["func"](x_lin[rows], *p0))
    # a perturbed target makes the residual large enough for g to differ from the identity
    expect = y_lin[rows] - _g(y_lin[rows] - model, "cauchy")
    np.testing.assert_allclose(np.asarray(rob["func"](x_rob[rows], *p0)), expect, rtol=1e-10)


def test_two_component_uniform_sigma_is_divided_out_before_the_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = np.full((2, 8, 8), 0.25)  # sigma = 2 wherever it is observed
    weights[:, 3, :] = 0.0  # interior rows without an observation
    lin = _capture_heterodyne(monkeypatch, "linear", weights)
    rob = _capture_heterodyne(monkeypatch, "soft_l1", weights)
    x_lin, y_lin = lin["data_source"]
    x_rob, y_rob = rob["data_source"]
    assert len(y_rob) == len(y_lin) < 2 * 8 * 8  # the masked rows are not fitted
    ratio = y_lin / y_rob
    assert not np.isclose(ratio[0], 1.0)  # a uniform non-unit sigma
    np.testing.assert_allclose(ratio, ratio[0])  # linear: unwhitened; robust: whitened by it
    rows = np.arange(0, len(y_rob), max(1, len(y_rob) // 40))
    p0 = np.asarray(lin["p0"], dtype=float)
    model = np.asarray(lin["func"](x_lin[rows], *p0)) / ratio[0]
    expect = y_rob[rows] - _g(y_rob[rows] - model, "soft_l1")
    np.testing.assert_allclose(np.asarray(rob["func"](x_rob[rows], *p0)), expect, rtol=1e-10)


def test_provenance_a_streaming_fit_ranks_as_scored() -> None:
    assert solve_applies_loss({"strategy": "streaming"})
    assert solve_applies_loss(None)


# --- Task 11: streaming layer 2 and its covariance ---------------------------------------------
# Layer 2 minimizes ``sum(rho(w * r**2))`` (laminar: ``w`` the shear weight, ``r`` the
# sigma-divided residual; two_component: ``w = 1``). The start/end guard of the whitened route
# already compares costs (``check_streaming_result`` is fed ``weighted_cost(..., loss)``).
# Spied: the solver is replaced by one that returns the start point, so each fit is one pass of
# compile and evaluation. ``linear`` is compared against with the same spy.

import functools  # noqa: E402

from tests.optimization import _hybrid_streaming_fixtures as _small  # noqa: E402
from tests.optimization import test_layer2_chunked_heterodyne as _het_l2  # noqa: E402
from tests.optimization.test_streaming_time_axes import _LOWER, _PHYSICS, _UPPER  # noqa: E402
from xpcsjax.optimization.nlsq.hierarchical import (  # noqa: E402
    HierarchicalOptimizer,
    HierarchicalResult,
)
from xpcsjax.optimization.nlsq.robust_loss import rho  # noqa: E402
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened  # noqa: E402


class _Layer2Spy:
    """What a layer-2 fit did: its objectives, its covariance calls and its Hessian calls."""

    def __init__(self) -> None:
        self.objectives: list[Any] = []
        self.covariance_calls: list[dict[str, Any]] = []
        self.hessian_calls = 0
        self.result: tuple[np.ndarray, np.ndarray, dict[str, Any]] | None = None
        self.bounds: tuple[np.ndarray, np.ndarray] | None = None

    def term_per_row(self, params: np.ndarray, i: int) -> float:
        """The data term of the one row ``i``, on the weights the fit last used."""
        objective = self.objectives[0]
        rows = tuple(None if a is None else a[i : i + 1] for a in objective.data)
        return float(objective.term(jnp.asarray(params), rows, objective.aux))


def _spy_objective(spy: _Layer2Spy, real: type) -> type:
    class Objective(real):  # type: ignore[valid-type, misc]
        def __init__(self, term: Any, rows: Any, **kwargs: Any) -> None:
            super().__init__(term, rows, **kwargs)
            self.term, self.data, self.aux = term, rows, None
            spy.objectives.append(self)

        def value_and_grad(self, params: Any, aux: Any = None) -> Any:
            self.aux = aux
            return super().value_and_grad(params, aux)

        def hessian(self, params: Any, aux: Any = None) -> Any:
            spy.hessian_calls += 1
            return super().hessian(params, aux)

    return Objective


def _spy_covariance(spy: _Layer2Spy, mp: pytest.MonkeyPatch, module: Any, stub: Any) -> None:
    real = whitened.data_covariance

    def data_covariance(*args: Any, **kwargs: Any) -> Any:
        spy.covariance_calls.append(kwargs)
        return real(*args, **kwargs) if stub is None else stub(*args, **kwargs)

    mp.setattr(module.whitened, "data_covariance", data_covariance)


def _solver_at_start(self: Any, **kwargs: Any) -> HierarchicalResult:
    p0 = np.asarray(kwargs["p0"], dtype=np.float64)
    return HierarchicalResult(
        x=p0, fun=float(kwargs["loss_fn"](p0)), success=True, n_outer_iterations=1
    )


def _fail_factorization(*args: Any, **kwargs: Any) -> Any:
    raise np.linalg.LinAlgError("singular matrix")


@functools.cache
def _laminar_layer2(loss: str, regularization: bool = False, stub: str = "") -> _Layer2Spy:
    spy = _Layer2Spy()
    data, n_phi = _small._laminar_dataset()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HierarchicalOptimizer, "fit", _solver_at_start)
        mp.setattr(hs, "ChunkedObjective", _spy_objective(spy, hs.ChunkedObjective))
        if stub == "unknown":
            unknown = lambda *a, **k: (np.full((15, 15), np.nan), "rank-deficient Jacobian")  # noqa: E731
        elif stub == "known":
            unknown = lambda *a, **k: (3.0 * np.eye(15), None)  # noqa: E731
        elif stub == "linalg_error":
            unknown = _fail_factorization
        else:
            unknown = None
        _spy_covariance(spy, mp, hs, unknown)
        spy.result = hs.fit_with_stratified_hybrid_streaming(
            stratified_data=data,
            per_angle_scaling=True,
            physical_param_names=_small._PHYSICAL_NAMES,
            initial_params=np.concatenate([np.full(n_phi, 0.3), np.full(n_phi, 1.0), _PHYSICS]),
            bounds=(
                np.concatenate([np.zeros(n_phi), np.full(n_phi, 0.5), _LOWER]),
                np.concatenate([np.ones(n_phi), np.full(n_phi, 1.5), _UPPER]),
            ),
            logger=logging.getLogger(__name__),
            hybrid_config={"verbose": 0},
            anti_degeneracy_config={
                "per_angle_mode": "individual",
                "hierarchical": {"enable": True, "max_outer_iterations": 1},
                "regularization": {"enable": True, "mode": "relative"}
                if regularization
                else {"enable": False},
                "gradient_monitoring": {"enable": False},
            },
            loss=loss,
        )
    return spy


@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
def test_laminar_layer2_data_term_is_rho_of_the_shear_weighted_residual(loss: str) -> None:
    lin, rob = _laminar_layer2("linear"), _laminar_layer2(loss)
    assert rob.objectives[0].aux is not None  # the shear table: layer 5 is on
    assert np.allclose(rob.objectives[0].aux, lin.objectives[0].aux)
    p = np.asarray(_small_start(), dtype=np.float64)
    differs = 0
    for i in range(0, 80, 5):
        w_r2 = lin.term_per_row(p, i)  # linear: w * r**2 of the row
        expect = float(rho(loss, jnp.sqrt(w_r2)))
        np.testing.assert_allclose(rob.term_per_row(p, i), expect, rtol=1e-12, atol=1e-300)
        differs += not np.isclose(expect, w_r2, rtol=1e-6)
    assert differs  # the loss changed at least one row: the check has power


def _small_start() -> np.ndarray:
    n_phi = 4
    return np.concatenate([np.full(n_phi, 0.31), np.full(n_phi, 1.02), _PHYSICS * 1.01])


def test_laminar_layer2_penalty_sees_the_cost_in_place_of_the_sum_of_squares() -> None:
    lin, rob = _laminar_layer2("linear", True), _laminar_layer2("soft_l1", True)
    objective = rob.objectives[0]
    p = jnp.asarray(_small_start())
    cost = float(sum(rob.term_per_row(np.asarray(p), i) for i in range(80)))
    ssr = float(sum(lin.term_per_row(np.asarray(p), i) for i in range(80)))
    assert not np.isclose(cost, ssr, rtol=1e-6)
    value = float(objective.value_and_grad(p, objective.aux)[0])
    penalty = float(objective._penalty(p, jnp.asarray(cost)))
    np.testing.assert_allclose(value, cost + penalty, rtol=1e-10)  # the penalty took the cost


def test_laminar_layer2_covariance_is_the_reweighted_one_over_the_observed_rows() -> None:
    lin, rob = _laminar_layer2("linear"), _laminar_layer2("soft_l1")
    assert lin.hessian_calls == 1 and not lin.covariance_calls  # linear: the Hessian, as before
    assert rob.hessian_calls == 0  # a robust loss: not the Hessian of rho
    (call,) = rob.covariance_calls  # and the post-solve block does not recompute it
    assert call["loss"] == "soft_l1"
    assert call["n_observations"] == 80 and call["n_params_effective"] == 15
    assert call["sigma"] is None
    np.testing.assert_allclose(call["shear_weights"], rob.objectives[0].aux)


def _static_layer2(masked_phi: tuple[int, ...]) -> _Layer2Spy:
    """A static_isotropic individual layer-2 fit whose sigma is below the floor at ``masked_phi``."""
    spy = _Layer2Spy()
    data, n_phi = _small._laminar_dataset()
    sigma = np.ones((n_phi, 5, 5))
    sigma[list(masked_phi)] = 1e-11  # below SIGMA_FLOOR: the objective zeroes those rows
    data.sigma = sigma
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HierarchicalOptimizer, "fit", _solver_at_start)
        mp.setattr(hs, "ChunkedObjective", _spy_objective(spy, hs.ChunkedObjective))
        _spy_covariance(spy, mp, hs, None)
        spy.result = hs.fit_with_stratified_hybrid_streaming(
            stratified_data=data,
            per_angle_scaling=True,
            physical_param_names=_small._PHYSICAL_NAMES[:3],
            initial_params=np.concatenate([np.full(n_phi, 0.3), np.full(n_phi, 1.0), _PHYSICS[:3]]),
            bounds=(
                np.concatenate([np.zeros(n_phi), np.full(n_phi, 0.5), _LOWER[:3]]),
                np.concatenate([np.ones(n_phi), np.full(n_phi, 1.5), _UPPER[:3]]),
            ),
            logger=logging.getLogger(__name__),
            hybrid_config={"verbose": 0},
            anti_degeneracy_config={
                "per_angle_mode": "individual",
                "hierarchical": {"enable": True, "max_outer_iterations": 1},
                "regularization": {"enable": False},
                "gradient_monitoring": {"enable": False},
            },
            loss="soft_l1",
        )
    return spy


def test_static_layer2_counts_the_rows_its_objective_observes() -> None:
    spy = _static_layer2((0,))  # one angle of four: 20 of 80 rows masked
    (call,) = spy.covariance_calls
    assert call["n_observations"] == 60  # the observed rows, not all 80
    assert spy.result is not None and spy.result[2]["success"] is True


def test_static_layer2_with_every_row_masked_is_no_fit() -> None:
    spy = _static_layer2((0, 1, 2, 3))
    assert spy.result is not None
    _, pcov, info = spy.result
    assert info["success"] is False and "no observations" in info["failure_reason"]
    assert np.all(np.isnan(pcov)) and info["covariance_is_placeholder"] is True


def _layer2_returning(shift: float) -> tuple[_Layer2Spy, np.ndarray]:
    """A laminar robust layer-2 fit whose solver returns its start moved by ``shift`` (all slots)."""
    spy = _Layer2Spy()
    data, n_phi = _small._laminar_dataset()
    p0 = np.concatenate([np.full(n_phi, 0.3), np.full(n_phi, 1.0), _PHYSICS])

    def solver(self: Any, **kwargs: Any) -> HierarchicalResult:
        x = (
            np.asarray(kwargs["p0"], dtype=np.float64)
            + shift * np.r_[np.ones(2 * n_phi), np.zeros(7)]
        )
        return HierarchicalResult(
            x=x, fun=float(kwargs["loss_fn"](x)), success=True, n_outer_iterations=1
        )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HierarchicalOptimizer, "fit", solver)
        mp.setattr(hs, "ChunkedObjective", _spy_objective(spy, hs.ChunkedObjective))
        spy.result = hs.fit_with_stratified_hybrid_streaming(
            stratified_data=data,
            per_angle_scaling=True,
            physical_param_names=_small._PHYSICAL_NAMES,
            initial_params=p0,
            bounds=(
                np.concatenate([np.zeros(n_phi), np.full(n_phi, 0.5), _LOWER]),
                np.concatenate([np.ones(n_phi) + 1, np.full(n_phi, 1.5) + 1, _UPPER]),
            ),
            logger=logging.getLogger(__name__),
            hybrid_config={"verbose": 0},
            anti_degeneracy_config={
                "per_angle_mode": "individual",
                "hierarchical": {"enable": True, "max_outer_iterations": 1},
                "regularization": {"enable": False},
                "gradient_monitoring": {"enable": False},
            },
            loss="soft_l1",
        )
    return spy, p0


def test_laminar_layer2_keeps_its_start_when_the_returned_vector_costs_more() -> None:
    spy, p0 = _layer2_returning(0.6)
    objective = spy.objectives[0]

    def cost_at(q: np.ndarray) -> float:
        return float(objective.value_and_grad(np.asarray(q), objective.aux)[0])

    moved = p0 + 0.6 * np.r_[np.ones(8), np.zeros(7)]
    assert cost_at(moved) > cost_at(p0)  # the candidate really is worse
    assert spy.result is not None
    np.testing.assert_allclose(np.asarray(spy.result[0]), p0)
    assert spy.result[2]["success"] is False


def test_laminar_layer2_returns_a_candidate_that_costs_no_more() -> None:
    spy, p0 = _layer2_returning(0.0)  # the start itself: equal cost
    assert spy.result is not None
    np.testing.assert_allclose(np.asarray(spy.result[0]), p0)


@pytest.mark.parametrize(
    ("layer2", "weighted"),
    [(True, True), (False, True), (False, False)],
    ids=["layer2", "plain", "plain_unit_weights"],
)
def test_static_layer2_public_reduced_chi_squared_uses_the_rows_the_fit_observed(
    monkeypatch: pytest.MonkeyPatch, layer2: bool, weighted: bool
) -> None:
    """Public fit: covariance and chi-squared share the rows the solve used.

    Weighted: sigma 1e-11 on one of four angles leaves 270 of 360 off-diagonal rows. Unit
    weights (no sigma): all 360, the 40 diagonal rows being dropped. ``plain`` is the
    individual-mode solve without layer 2 (the optimizer is stubbed to return its start);
    ``layer2`` stubs the hierarchical solver the same way.
    """
    from xpcsjax.optimization.nlsq import wrapper as wrapper_module
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
    from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision

    n_phi, n_t = 4, 10
    forced = StrategyDecision(
        strategy=NLSQStrategy.HYBRID_STREAMING,
        threshold_gb=1000.0,
        index_memory_gb=0.001,
        peak_memory_gb=0.001,
        reason="forced",
    )
    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: forced)
    monkeypatch.setattr(wrapper_module, "STRATIFIED_LS_MIN_POINTS", 1)  # a small fixture
    raw = helpers._synthetic_data("static_isotropic", n_t=n_t, n_phi=n_phi)
    t = np.arange(1, n_t + 1) * helpers.DT
    t1, t2 = np.meshgrid(t, t, indexing="ij")
    sigma = np.ones((n_phi, n_t, n_t))
    sigma[0] = 1e-11  # below SIGMA_FLOOR: the layer-2 objective zeroes the angle's rows
    stratified_sigma = sigma if weighted else None

    def stratify(self: Any, *args: Any, **kwargs: Any) -> Any:
        return types.SimpleNamespace(
            phi_flat=np.repeat(raw["phi"], n_t * n_t),
            t1_flat=np.tile(t1.ravel(), n_phi),
            t2_flat=np.tile(t2.ravel(), n_phi),
            g2_flat=np.concatenate([raw["g2"][i].ravel() for i in range(n_phi)]),
            sigma=stratified_sigma,
            q=helpers.Q,
            L=helpers.L,
            dt=helpers.DT,
        )

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "_apply_stratification_if_needed", stratify)
    monkeypatch.setattr(HierarchicalOptimizer, "fit", _solver_at_start)
    _fake_optimizer(monkeypatch, _echo())
    nlsq_block = {
        "use_streaming": True,
        "loss": "soft_l1",
        "hybrid_streaming": {"enable": True, "chunk_size": 100_000},
        "anti_degeneracy": {
            "per_angle_mode": "individual",
            "hierarchical": {"enable": layer2, "max_outer_iterations": 1},
        },
    }
    config = ConfigManager(
        config_override=helpers._config(
            "static_isotropic", extra_top={"optimization": {"nlsq": nlsq_block}}
        )
    )
    result = fit_nlsq_jax(raw, config, use_adapter=False)

    assert result.recovery_actions == ["hybrid_streaming_optimizer_method"]
    n_observed, n_params = (3 if weighted else 4) * n_t * (n_t - 1), 2 * n_phi + 3
    assert result.reduced_chi_squared == pytest.approx(
        result.chi_squared / (n_observed - n_params), rel=1e-9
    )


def test_laminar_layer2_keeps_the_reweighted_covariance_it_computed() -> None:
    spy = _laminar_layer2("soft_l1", stub="known")
    assert spy.result is not None
    _, pcov, info = spy.result
    assert len(spy.covariance_calls) == 1
    np.testing.assert_array_equal(pcov, 3.0 * np.eye(15))
    assert info["covariance_is_placeholder"] is False


def test_laminar_layer2_unknown_covariance_is_nan_and_flagged_without_raising() -> None:
    spy = _laminar_layer2("soft_l1", stub="unknown")
    assert spy.result is not None
    _, pcov, info = spy.result
    assert len(spy.covariance_calls) == 1  # the reweighted covariance ran, and said unknown
    assert np.all(np.isnan(pcov))
    assert info["covariance_is_placeholder"] is True
    assert info["hybrid_streaming_diagnostics"]["covariance_is_placeholder"] is True


def test_laminar_layer2_factorization_failure_keeps_the_fit_and_flags_the_covariance() -> None:
    clean = _laminar_layer2("soft_l1", stub="known")
    failed = _laminar_layer2("soft_l1", stub="linalg_error")  # raised inside the covariance step
    assert clean.result is not None and failed.result is not None
    popt, pcov, info = failed.result
    np.testing.assert_array_equal(popt, clean.result[0])  # the completed fit survives
    assert np.all(np.isnan(pcov))
    assert info["covariance_is_placeholder"] is True
    assert info["hybrid_streaming_diagnostics"]["covariance_is_placeholder"] is True


@pytest.mark.parametrize(("loss", "applied"), [("linear", False), ("soft_l1", True)])
def test_laminar_layer2_reports_whether_it_applied_the_loss(loss: str, applied: bool) -> None:
    spy = _laminar_layer2(loss)
    assert spy.result is not None
    assert spy.result[2]["solve_applied_loss"] is applied


def _heterodyne_layer2(loss: str, weighted: bool, stub: bool | str = False) -> _Layer2Spy:
    return _heterodyne_layer2_cached(loss, weighted, stub)


@functools.cache
def _heterodyne_layer2_cached(loss: str, weighted: bool, stub: bool | str) -> _Layer2Spy:
    spy = _Layer2Spy()
    model, strat = _het_l2._weighted_dataset() if weighted else _het_l2._dataset()
    lower, upper = model.param_manager.get_bounds()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HierarchicalOptimizer, "fit", _solver_at_start)
        mp.setattr(
            heterodyne_streaming,
            "ChunkedObjective",
            _spy_objective(spy, heterodyne_streaming.ChunkedObjective),
        )
        _spy_covariance(
            spy,
            mp,
            heterodyne_streaming,
            _fail_factorization
            if stub == "linalg_error"
            else (lambda *a, **k: (np.full((22, 22), np.nan), "rank-deficient Jacobian"))
            if stub
            else None,
        )
        spy.result = heterodyne_streaming.fit_with_stratified_hybrid_streaming_heterodyne(
            stratified_data=strat,
            model=model,
            physical_param_names=list(model.param_manager.varying_names),
            initial_params=np.asarray(model.param_manager.get_initial_values(), dtype=np.float64),
            bounds=(np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)),
            hybrid_config={"verbose": 0, "chunk_size": 32},
            anti_degeneracy_config={
                "per_angle_mode": "individual",
                "hierarchical": _het_l2._HIERARCHICAL,
                "regularization": {"enable": False},
            },
            loss=loss,
        )
    return spy


def _heterodyne_layer2_returning(shift: float) -> tuple[_Layer2Spy, np.ndarray, np.ndarray]:
    """A robust two_component layer-2 fit whose solver returns its start, scaling head moved.

    Returns the spy, the native start vector the solver was given and the vector it returned.
    """
    spy = _Layer2Spy()
    model, strat = _het_l2._dataset()
    lower, upper = model.param_manager.get_bounds()
    seen: dict[str, np.ndarray] = {}

    def solver(self: Any, **kwargs: Any) -> HierarchicalResult:
        p0 = np.asarray(kwargs["p0"], dtype=np.float64)
        n_scaling = len(p0) - 14
        x = p0 + shift * np.r_[np.ones(n_scaling), np.zeros(14)]
        seen["p0"], seen["x"] = p0, x
        return HierarchicalResult(
            x=x, fun=float(kwargs["loss_fn"](x)), success=True, n_outer_iterations=1
        )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HierarchicalOptimizer, "fit", solver)
        mp.setattr(
            heterodyne_streaming,
            "ChunkedObjective",
            _spy_objective(spy, heterodyne_streaming.ChunkedObjective),
        )
        spy.result = heterodyne_streaming.fit_with_stratified_hybrid_streaming_heterodyne(
            stratified_data=strat,
            model=model,
            physical_param_names=list(model.param_manager.varying_names),
            initial_params=np.asarray(model.param_manager.get_initial_values(), dtype=np.float64),
            bounds=(np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)),
            hybrid_config={"verbose": 0, "chunk_size": 32},
            anti_degeneracy_config={
                "per_angle_mode": "individual",
                "hierarchical": _het_l2._HIERARCHICAL,
                "regularization": {"enable": False},
            },
            loss="soft_l1",
        )
    return spy, seen["p0"], seen["x"]


def test_two_component_layer2_keeps_its_start_when_the_returned_vector_costs_more() -> None:
    spy, p0, moved = _heterodyne_layer2_returning(0.6)
    objective = spy.objectives[0]

    def cost_at(q: np.ndarray) -> float:
        return float(objective.value_and_grad(np.asarray(q))[0])

    assert cost_at(moved) > cost_at(p0)  # the candidate really is worse
    assert spy.result is not None
    np.testing.assert_allclose(np.asarray(spy.result[0]), p0)
    assert spy.result[2]["success"] is False


@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
def test_two_component_layer2_data_term_is_rho_of_the_sigma_divided_residual(loss: str) -> None:
    lin, rob = _heterodyne_layer2("linear", True), _heterodyne_layer2(loss, True)
    assert rob.objectives[0].data[2] is not None  # uneven sigma, with masked pixels
    p = np.asarray(rob.result[0] if rob.result else 0.0) * 1.003
    differs = 0
    for i in range(0, len(rob.objectives[0].data[1]), 7):
        r2 = lin.term_per_row(p, i)  # linear: (r / sigma)**2 of the row (0 for a masked pixel)
        expect = float(rho(loss, jnp.sqrt(r2)))
        np.testing.assert_allclose(rob.term_per_row(p, i), expect, rtol=1e-12, atol=1e-300)
        differs += not np.isclose(expect, r2, rtol=1e-6)
    assert differs


def test_two_component_layer2_covariance_and_provenance() -> None:
    lin, rob = _heterodyne_layer2("linear", True), _heterodyne_layer2("soft_l1", True)
    assert lin.hessian_calls == 1 and not lin.covariance_calls
    assert rob.hessian_calls == 0
    (call,) = rob.covariance_calls
    assert call["loss"] == "soft_l1" and call["n_params_effective"] == 22
    assert call["n_observations"] == rob.result[2]["n_data_points"] == 165  # 3 masked pixels out
    assert call["sigma"] is not None
    assert lin.result[2]["solve_applied_loss"] is False
    assert rob.result[2]["solve_applied_loss"] is True


def test_two_component_layer2_factorization_failure_keeps_the_fit_and_flags_the_covariance() -> (
    None
):
    clean = _heterodyne_layer2("soft_l1", False)
    failed = _heterodyne_layer2("soft_l1", False, stub="linalg_error")
    popt, pcov, info = failed.result
    np.testing.assert_array_equal(popt, clean.result[0])
    assert np.all(np.isnan(pcov))
    assert info["covariance_is_placeholder"] is True


def test_two_component_layer2_unknown_covariance_is_nan_and_flagged() -> None:
    spy = _heterodyne_layer2("soft_l1", False, stub=True)
    _, pcov, info = spy.result
    assert len(spy.covariance_calls) == 1  # the reweighted covariance ran, and said unknown
    assert np.all(np.isnan(pcov))
    assert info["covariance_is_placeholder"] is True
    assert info["hybrid_streaming_diagnostics"]["covariance_is_placeholder"] is True


def _constant_model(x: Any, a: Any) -> Any:
    return a * jnp.ones(jnp.shape(x)[0])


def test_the_start_end_guard_compares_costs_not_sums_of_squares() -> None:
    y = np.array([0.0] * 8 + [8.0])  # one outlier: the least-squares optimum chases it
    x = np.zeros((9, 3))
    start, end = np.array([0.0]), np.array([8.0 / 9.0])  # the sum of squares falls 64 -> 7.1
    ssr = [whitened.weighted_cost(_constant_model, x, y, p, chunk_size=4) for p in (start, end)]
    assert ssr[1] < ssr[0]
    soft = [
        whitened.weighted_cost(_constant_model, x, y, p, chunk_size=4, loss="soft_l1")
        for p in (start, end)
    ]
    assert soft[1] > soft[0]  # but the soft_l1 cost rises 14.1 -> 17.7
    whitened.check_streaming_result(end, ssr[0], ssr[1])  # linear: accepted
    with pytest.raises(RuntimeError, match="exceeds the start"):
        whitened.check_streaming_result(end, soft[0], soft[1])


@pytest.mark.parametrize("loss", ["linear", *LOSSES])
def test_streaming_covariance_equals_one_block_gauss_newton(loss: str) -> None:
    rng = np.random.default_rng(11)
    n = 61
    x = np.column_stack([rng.integers(0, 3, n), rng.integers(0, 10, n)]).astype(np.int32)
    y = 1.4 * np.exp(-0.3 * x[:, 1]) + 0.05 * rng.standard_normal(n)
    y[::9] += 3.0  # beyond f_scale = 1: huber differs from linear
    sigma = rng.uniform(0.5, 1.5, n)
    sigma[4] = 0.0  # an unusable sigma drops the row
    sigma[20] = np.nan
    weights = np.array([0.4, 1.0, 1.6])
    p = np.array([1.3, 0.28])

    def model(rows: Any, a: Any, b: Any) -> Any:
        return a * jnp.exp(-b * rows[:, 1].astype(jnp.float64))

    def weighted(q: Any) -> Any:  # the residual the layer-2 data term squares: sqrt(w) * r / sigma
        r = whitened.sigma_weighted_residuals(jnp.asarray(y) - model(x, *q), sigma)
        return r * jnp.sqrt(jnp.asarray(weights)[x[:, 0]])

    f = np.asarray(weighted(jnp.asarray(p)))
    jac = np.asarray(jax.jacfwd(weighted)(jnp.asarray(p)))
    n_obs = int(np.sum(np.isfinite(sigma) & (sigma > 1e-10)))
    expect = gauss_newton_covariance(f, jac, n_valid=n_obs, n_params=2, loss=loss)
    got, reason = whitened.data_covariance(
        model,
        x,
        y,
        p,
        n_params_effective=2,
        chunk_size=8,  # eight chunks and a short last one
        loss=loss,
        sigma=sigma,
        shear_weights=weights,
        n_observations=n_obs,
    )
    assert reason is None
    np.testing.assert_allclose(got, expect, rtol=1e-8)
    if loss != "linear":
        plain = whitened.data_covariance(
            model, x, y, p, n_params_effective=2, chunk_size=8, loss="linear", sigma=sigma,
            shear_weights=weights, n_observations=n_obs,
        )[0]  # fmt: skip
        assert not np.allclose(got, plain, rtol=1e-3)  # the loss mattered


# --- Task 11 follow-up: the real layer-2 solver, no stub ---------------------------------------
# A few rows carry large residuals. The robust solve must descend its own objective from a
# perturbed start and end lower on it than the ``linear`` fit does (which chases the outliers).


def _covariance_is_finite_or_flagged(pcov: np.ndarray, info: dict[str, Any]) -> bool:
    return bool(np.all(np.isfinite(pcov))) or (
        bool(np.all(np.isnan(pcov))) and info["covariance_is_placeholder"] is True
    )


def _record_start(spy: _Layer2Spy, mp: pytest.MonkeyPatch) -> None:
    """Keep the vector the real layer-2 solver starts from (``spy.start``)."""
    real_fit = HierarchicalOptimizer.fit

    def fit(self: Any, **kwargs: Any) -> Any:
        spy.start = np.array(kwargs["p0"], dtype=np.float64)
        spy.bounds = tuple(np.asarray(b, dtype=np.float64) for b in kwargs["bounds"])  # type: ignore[assignment]
        return real_fit(self, **kwargs)

    mp.setattr(HierarchicalOptimizer, "fit", fit)


# The data are a constant plus noise of 0.01 under unit sigma. An outlier of 1.0 (the old size) is
# one f_scale: once the fit absorbs its share of it the residual is just under huber's knee, where
# huber and the squared loss almost coincide. How far under depends on the platform: the squared
# and huber fits differed by 7e-2 on the maintainer's machine and by 4.5e-6 on CI. At 3 every
# outlier is well beyond the knee (separations 2e-2 to 0.4 here, for all four losses). At 2 the
# huber fit takes over 40 minutes to settle; the full node takes about 25 minutes at 3.
_L2_OUTLIER = 3.0


@functools.cache
def _real_laminar_layer2(loss: str, hier: tuple[tuple[str, float], ...] = ()) -> _Layer2Spy:
    spy = _Layer2Spy()
    data, n_phi = _small._laminar_dataset()
    rng = np.random.default_rng(5)
    g2 = np.asarray(data.g2_flat) + 0.01 * rng.standard_normal(len(data.g2_flat))
    g2[[7, 41]] += _L2_OUTLIER  # 2 of 80 rows (2.5%), 3 f_scale off
    data.g2_flat = g2
    start = np.concatenate(
        [np.full(n_phi, 0.35), np.full(n_phi, 1.05), np.asarray(_PHYSICS) * 1.02]
    )
    with pytest.MonkeyPatch.context() as mp:
        _record_start(spy, mp)
        mp.setattr(hs, "ChunkedObjective", _spy_objective(spy, hs.ChunkedObjective))
        spy.result = hs.fit_with_stratified_hybrid_streaming(
            stratified_data=data,
            per_angle_scaling=True,
            physical_param_names=_small._PHYSICAL_NAMES,
            initial_params=start,
            bounds=(
                np.concatenate([np.zeros(n_phi), np.full(n_phi, 0.5), _LOWER]),
                np.concatenate([np.ones(n_phi), np.full(n_phi, 1.5), _UPPER]),
            ),
            logger=logging.getLogger(__name__),
            hybrid_config={"verbose": 0},
            anti_degeneracy_config={
                "per_angle_mode": "individual",
                "hierarchical": {"enable": True, "max_outer_iterations": 1, **dict(hier)},
                "regularization": {"enable": False},
                "gradient_monitoring": {"enable": False},
            },
            loss=loss,
        )
    return spy


@functools.cache
def _real_heterodyne_layer2(
    loss: str,
    hier: tuple[tuple[str, float], ...] = (),
    outliers: bool = True,
    capture: bool = False,
) -> _Layer2Spy:
    """``capture``: no layer 2; a recorder replaces the plain solver and keeps its problem."""
    spy = _Layer2Spy()
    model, c2, phi = _make_synthetic_heterodyne(n_phi=4, n_t=8)
    c2 = c2 + np.random.default_rng(20261201).normal(0.0, 1e-3, size=c2.shape)
    # 5 of the 168 fitted pixels (3%; frame 0 and the diagonal are not fitted) are far off,
    # beyond f_scale = 1 so that the loss differs from the square there.
    t1, t2 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    fitted = np.argwhere((t1 != t2) & (t1 > 0) & (t2 > 0))
    for k, (i, j) in enumerate(fitted[::9][:5] if outliers else []):
        c2[k % 4, i, j] += 3.0
    strat = build_heterodyne_stratified_data(model, c2, phi, weights=None)
    lower, upper = model.param_manager.get_bounds()
    start = np.asarray(model.param_manager.get_initial_values(), dtype=np.float64)
    with pytest.MonkeyPatch.context() as mp:
        _record_start(spy, mp)
        mp.setattr(
            heterodyne_streaming,
            "ChunkedObjective",
            _spy_objective(spy, heterodyne_streaming.ChunkedObjective),
        )
        calls = _record(mp, heterodyne_streaming) if capture else []
        spy.result = heterodyne_streaming.fit_with_stratified_hybrid_streaming_heterodyne(
            stratified_data=strat,
            model=model,
            physical_param_names=list(model.param_manager.varying_names),
            initial_params=start * np.where(np.arange(start.size) % 2 == 0, 1.03, 0.97),
            bounds=(np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)),
            hybrid_config={"verbose": 0, "chunk_size": 64},
            anti_degeneracy_config={
                "per_angle_mode": "individual",
                "hierarchical": {
                    **_het_l2._HIERARCHICAL,
                    **dict(hier),
                    **({"enable": False} if capture else {}),
                },
                "regularization": {"enable": False},
            },
            loss=loss,
        )
    if capture:
        spy.captured = calls[-1]
    return spy


def _check_real_solve(robust: _Layer2Spy, linear: _Layer2Spy) -> None:
    assert robust.result is not None and linear.result is not None
    popt, pcov, info = robust.result
    objective = robust.objectives[0]

    def cost(p: np.ndarray) -> float:  # the robust objective, at the final weights
        return float(objective.term(jnp.asarray(p), objective.data, objective.aux))

    assert np.isfinite(cost(robust.start))
    assert cost(popt) <= cost(robust.start)
    assert cost(popt) < cost(linear.result[0])  # robust beats the sum-of-squares fit on its cost
    assert info["solve_applied_loss"] is True
    assert _covariance_is_finite_or_flagged(pcov, info)


def test_real_laminar_layer2_solve_descends_the_robust_cost_below_the_linear_fit() -> None:
    _check_real_solve(_real_laminar_layer2("soft_l1"), _real_laminar_layer2("linear"))


def test_real_two_component_layer2_solve_descends_the_robust_cost_below_the_linear_fit() -> None:
    _check_real_solve(_real_heterodyne_layer2("soft_l1"), _real_heterodyne_layer2("linear"))


# --- Task 15 follow-up: layer 2 against a direct minimizer of its own objective ----------------
# The tests above compare with the ``linear`` fit. These check the other half: each of the four
# losses ends where a bounded L-BFGS-B on the same scalar objective (the layer-2 data term, at the
# weights the fit used) ends, within the matrix tolerance. Layer 2 alternates two blocks under
# iteration caps, so the fixture gets enough of them to converge.

_L2_REFERENCE_TOLERANCE = 1e-3
# The two_component fixture is ill-conditioned: the direct minimizer's own end point moves by
# about 1e-3 between starts, and layer 2 (measured 6e-5 to 1.5e-3 over the four losses) creeps
# the same way. 3e-3 is twice the worst measured gap and well under the loss separation.
_HETERODYNE_L2_REFERENCE_TOLERANCE = 3e-3
_HETERODYNE_L2_BUDGET: tuple[tuple[str, float], ...] = (
    ("max_outer_iterations", 10),
    ("physical_max_iterations", 60),
    ("per_angle_max_iterations", 60),
)
_LAMINAR_L2_BUDGET: tuple[tuple[str, float], ...] = (
    ("max_outer_iterations", 40),
    ("physical_max_iterations", 400),
    ("per_angle_max_iterations", 200),
    ("outer_tolerance", 1e-12),
)


def _objective_cost(spy: _Layer2Spy, params: np.ndarray) -> float:
    objective = spy.objectives[0]
    return float(objective.term(jnp.asarray(params), objective.data, objective.aux))


def _direct_minimum(spy: _Layer2Spy) -> float:
    """Lowest cost of the layer-2 objective that bounded L-BFGS-B reaches from the fit's start."""
    from scipy.optimize import minimize

    objective = spy.objectives[0]
    assert spy.result is not None and spy.bounds is not None
    value_and_grad = jax.jit(
        jax.value_and_grad(lambda p: objective.term(p, objective.data, objective.aux))
    )

    def fun(x: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = value_and_grad(jnp.asarray(x))
        return float(value), np.asarray(grad)

    lower, upper = spy.bounds
    best = np.inf
    for x0 in (spy.start, spy.result[0]):
        result = minimize(
            fun, x0, jac=True, bounds=list(zip(lower, upper, strict=True)), method="L-BFGS-B",
            options={"maxiter": 20000, "maxfun": 50000, "ftol": 1e-15, "gtol": 1e-12},
        )  # fmt: skip
        best = min(best, float(result.fun))
    return best


def _check_layer2_reference(
    run: Callable[[str], _Layer2Spy], loss: str, tolerance: float = _L2_REFERENCE_TOLERANCE
) -> None:
    spy, plain = run(loss), run("linear")
    assert spy.result is not None and plain.result is not None
    ours, reference = _objective_cost(spy, spy.result[0]), _direct_minimum(spy)
    relative = (ours - reference) / reference
    gap = (_objective_cost(spy, plain.result[0]) - reference) / reference
    print(
        f"LAYER2 loss={loss} ours={ours:.12g} reference={reference:.12g} relative={relative:+.3e} "
        f"separation={gap:.3e}"
    )
    assert abs(relative) <= tolerance, f"{loss}: relative {relative:+.3e}"
    assert gap > tolerance, f"the fixture does not separate the loss ({gap:.2e})"


@pytest.mark.parametrize("loss", LOSSES)
def test_real_laminar_layer2_reaches_the_direct_minimum_of_its_objective(loss: str) -> None:
    _check_layer2_reference(lambda m: _real_laminar_layer2(m, _LAMINAR_L2_BUDGET), loss)


@pytest.mark.parametrize("loss", LOSSES)
def test_real_two_component_layer2_reaches_the_direct_minimum_of_its_objective(loss: str) -> None:
    _check_layer2_reference(
        lambda m: _real_heterodyne_layer2(m, _HETERODYNE_L2_BUDGET),
        loss,
        _HETERODYNE_L2_REFERENCE_TOLERANCE,
    )
