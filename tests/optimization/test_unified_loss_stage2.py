"""Stage 2 of the unified NLSQ loss: routes that minimize the configured loss.

Task 9: the out-of-core accumulator scales every chunk with the configured loss
(``robust_scale``), accepts or rejects a step on the cost ``sum(rho)``, stops on it, and
reports the plain sum of squares as ``chi_squared``.
"""

from __future__ import annotations

import logging
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares

from tests.optimization import test_fixed_parameters_integration as helpers
from tests.optimization.test_parallel_accumulator import shm_required
from xpcsjax.config import ConfigManager
from xpcsjax.core.jax_backend import compute_g2_scaled
from xpcsjax.optimization.nlsq import parallel_accumulator as pa
from xpcsjax.optimization.nlsq.covariance import _rho, robust_scale_residual_jacobian
from xpcsjax.optimization.nlsq.strategies import out_of_core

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
    cost = scaled_sq = ssr = 0.0
    cost_only = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        args = (phi[lo:hi], t1[lo:hi], t2[lo:hi], g2[lo:hi], sigma[lo:hi])
        a, b, c = accumulate(p, *args)
        jtj, jtr = jtj + np.asarray(a), jtr + np.asarray(b)
        cost, scaled_sq, ssr = (
            x + float(y) for x, y in zip((cost, scaled_sq, ssr), c, strict=True)
        )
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
    np.testing.assert_allclose(scaled_sq, np.sum(f_s * f_s), rtol=1e-9)
    np.testing.assert_allclose(ssr, np.sum(f * f), rtol=1e-9)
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
    assert take_cost(_route(fit, loss_name="soft_l1", rank_loss="soft_l1")) is None
    fit, _ = _canned()  # a linear accumulator reports no cost
    with ranking_costs():
        assert take_cost(_route(fit, rank_loss="soft_l1")) is None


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
