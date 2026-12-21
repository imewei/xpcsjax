"""Stage 2 route by loss matrix: every custom-solver route minimizes the configured loss.

Stage 1's ``test_unified_loss_reference.py`` covers the routes that hand ``loss=`` to nlsq
(in-memory, stratified, sequential, fallback tiers, layer 2). This file covers the Stage 2
routes, where nlsq cannot take the loss and the solve applies it itself: out-of-core
reweighting, the streaming routes (which hand nlsq's optimizer ``y - g(y - model)``), and the
CMA-ES search and polish. Each route runs under ``soft_l1``, ``huber``, ``cauchy`` and
``arctan`` and is held to three checks.

(a) The configured loss reached the solve. Routes whose solver sees a transformed model are
    checked transform-aware: nlsq's optimizer squares and sums ``target - func(x, *p)``, so that
    sum must equal the configured cost of the RAW residual at every probed parameter point
    (``sum g(r)**2 == sum rho(r**2)``). A route that handed nlsq the plain model fails this
    under a non-linear loss. Out-of-core is checked on the loss handed to the chunk kernels
    and on the reported cost; the CMA-ES polish on the ``loss`` of nlsq's ``curve_fit``.
(b) On the well-conditioned fixture with outliers, the route's robust cost at its returned
    parameters is within 1e-3 relative of ``scipy.optimize.least_squares`` with the same loss,
    started from the same point on the same raw residual. The plain least-squares optimum must
    miss that reference by more than 1e-3, so a route that ignored the loss cannot pass.
(c) On noise-only data, ``soft_l1`` moves no parameter by more than 3 sigma of the ``linear`` fit.

The laminar and two_component hybrid streaming routes get check (a) on the full-size fixtures,
whose real fits take minutes: the optimizer is replaced by a recorder (as in
``test_unified_loss_stage2.py``) and the captured model is probed. Check (b) runs the real plain
streaming solve (laminar ``averaged``, two_component ``constant``) on a small outlier fixture and
compares its cost with SciPy's, so both routes are held to the same reference as the others. The
two_component fixture holds nine of the fourteen physics parameters: the full problem has several
near-equal local minima and SciPy and the streaming solver settle in different ones. Their
noise-only check is not run here.
The Stage 1 routes are in ``test_unified_loss_reference.py``; ``test_the_matrices_cover_every_route``
pins that the two files together name every route.

``test_matrix_subset`` (two routes, one loss each) runs in ``make verify``; the route by loss
matrix is a ``HEAVY_NODES`` node (``make test-heavy-serial``).
"""

from __future__ import annotations

import importlib.util
import logging
import unittest.mock
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import nlsq
import numpy as np
import pytest
from scipy.optimize import least_squares

from tests.optimization import _hybrid_streaming_fixtures as _small
from tests.optimization import test_fixed_parameters_integration as laminar
from tests.optimization import test_unified_loss_reference as stage1
from tests.optimization import test_unified_loss_stage2 as stage2
from xpcsjax.optimization.nlsq import heterodyne_adapter
from xpcsjax.optimization.nlsq import parallel_accumulator as pa
from xpcsjax.optimization.nlsq.heterodyne_memory import NLSQStrategy
from xpcsjax.optimization.nlsq.heterodyne_stratified_data import build_heterodyne_stratified_data
from xpcsjax.optimization.nlsq.robust_loss import host_cost, robust_residual
from xpcsjax.optimization.nlsq.strategies import executors as executors_module
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as heterodyne_streaming
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs
from xpcsjax.optimization.nlsq.strategies.executors import StreamingExecutor
from xpcsjax.optimization.nlsq.strategies.hybrid_streaming import (
    fit_with_hybrid_streaming_optimizer,
)

LOSSES = ["soft_l1", "huber", "cauchy", "arctan"]
TOLERANCE = 1e-3
_LOG = logging.getLogger("test_unified_loss_matrix")

# The synthetic fits converge to a noise floor; nlsq's stability guard says so.
pytestmark = pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian")

_HAS_EVOSAX = importlib.util.find_spec("evosax") is not None


# --- one fit of one route --------------------------------------------------------------------


@dataclass
class Fit:
    """A route's returned parameters and what the references need to judge them."""

    params: np.ndarray
    sigma: np.ndarray | None  # sqrt(diag(pcov)) when the route reports a usable covariance
    residual: Callable[[np.ndarray], np.ndarray]  # the RAW residual, data minus model
    p0: np.ndarray
    bounds: tuple[np.ndarray, np.ndarray] | None = None
    jac: Callable[[np.ndarray], np.ndarray] | None = None


def _sigma(pcov: Any) -> np.ndarray | None:
    if pcov is None:
        return None
    diagonal = np.diag(np.asarray(pcov, dtype=float))
    return np.sqrt(np.where(diagonal > 0, diagonal, np.nan))


def _scipy(fit: Fit, loss: str) -> Any:
    bounds = (-np.inf, np.inf) if fit.bounds is None else fit.bounds
    return least_squares(
        fit.residual,
        fit.p0,
        jac="2-point" if fit.jac is None else fit.jac,
        bounds=bounds,
        loss=loss,
        f_scale=1.0,
        x_scale="jac",
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-14,
        max_nfev=4000,
    )


def _cost(fit: Fit, params: np.ndarray, loss: str) -> float:
    return host_cost(fit.residual(np.asarray(params, dtype=float)), loss)


def _reference_cost(fit: Fit, loss: str, at: str | None = None) -> float:
    """Cost (under ``at``, default ``loss``) of SciPy's ``least_squares(loss=loss)`` optimum."""
    return _cost(fit, _scipy(fit, loss).x, at or loss)


def _assert_transform(
    call: dict[str, Any], raw: Callable[[np.ndarray], np.ndarray], loss: str, points: list[Any]
) -> None:
    """nlsq squares ``target - func(x, *p)``: that sum is the configured cost of the raw residual."""
    ids, target = call["data_source"]
    for p in points:
        p = np.asarray(p, dtype=float)
        seen = np.asarray(target) - np.asarray(call["func"](ids, *p))
        assert float(np.sum(seen**2)) == pytest.approx(host_cost(raw(p), loss), rel=1e-9), (
            f"the solver minimizes a different objective than loss={loss!r}"
        )


def _probe_points(fit_params: np.ndarray, p0: np.ndarray) -> list[np.ndarray]:
    return [p0, fit_params, 0.7 * fit_params + 0.3 * p0]


# --- streaming fixture: one exponential, outliers beyond f_scale -----------------------------

_N = 600
_X = np.linspace(0.0, 3.0, _N)
_START = np.array([2.2, 1.4])


def _stream_y(outliers: bool) -> np.ndarray:
    y = 2.0 * np.exp(-1.3 * _X) + 0.01 * np.random.default_rng(3).standard_normal(_N)
    if outliers:
        y[::37] += 2.5
    return y


class _StreamResidual:
    """A stratified-style residual: the full residual vector from the parameters alone."""

    def __init__(self, y: np.ndarray) -> None:
        self.y = y

    def jax_residual(self, p: Any) -> Any:
        return jnp.asarray(self.y) - p[0] * jnp.exp(-p[1] * jnp.asarray(_X))


def _stream_fit(y: np.ndarray, popt: Any, pcov: Any) -> Fit:
    def residual(p: np.ndarray) -> np.ndarray:
        return y - p[0] * np.exp(-p[1] * _X)

    def jac(p: np.ndarray) -> np.ndarray:
        e = np.exp(-p[1] * _X)
        return np.column_stack([-e, p[0] * _X * e])

    return Fit(np.asarray(popt, dtype=float), _sigma(pcov), residual, _START, None, jac)


def _spy_optimizer(monkeypatch: pytest.MonkeyPatch, module: Any) -> list[dict[str, Any]]:
    """Record the keyword arguments of every ``AdaptiveHybridStreamingOptimizer.fit``, then run it."""
    calls: list[dict[str, Any]] = []
    real = module.AdaptiveHybridStreamingOptimizer

    class Spy(real):  # type: ignore[valid-type, misc]
        def fit(self, *args: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return super().fit(*args, **kwargs)

    monkeypatch.setattr(module, "AdaptiveHybridStreamingOptimizer", Spy)
    return calls


def _check_streaming_call(call: dict[str, Any], fit: Fit, loss: str) -> None:
    np.testing.assert_array_equal(call["data_source"][0], np.arange(_N))
    _assert_transform(call, fit.residual, loss, _probe_points(fit.params, fit.p0))


def _run_streaming_basic(monkeypatch, loss, outliers) -> Fit:
    y = _stream_y(outliers)
    calls = _spy_optimizer(monkeypatch, hs)
    p, pcov, info = fit_with_hybrid_streaming_optimizer(
        _StreamResidual(y), _X, y, _START, None, _LOG, loss=loss
    )
    assert not info.get("covariance_is_placeholder")
    fit = _stream_fit(y, p, pcov)
    _check_streaming_call(calls[-1], fit, loss)
    return fit


def _run_streaming_executor(monkeypatch, loss, outliers) -> Fit:
    y = _stream_y(outliers)
    calls = _spy_optimizer(monkeypatch, executors_module)
    result = StreamingExecutor({"chunk_size": 5000}).execute(
        _StreamResidual(y),
        _X,
        y,
        _START,
        (np.array([-10.0, -10.0]), np.array([10.0, 10.0])),
        loss,
        1.0,
        _LOG,
    )
    assert not result.info.get("covariance_is_placeholder")
    fit = _stream_fit(y, result.popt, result.pcov)
    fit.bounds = (np.array([-10.0, -10.0]), np.array([10.0, 10.0]))
    _check_streaming_call(calls[-1], fit, loss)
    return fit


def _run_streaming_adapter_tier(monkeypatch, loss, outliers) -> Fit:
    y = _stream_y(outliers)
    calls = _spy_optimizer(monkeypatch, heterodyne_adapter)

    def wrapped(x: Any, *params: Any) -> Any:  # the adapter's residual-of-ids convention
        full = jnp.asarray(y) - params[0] * jnp.exp(-params[1] * jnp.asarray(_X))
        return full[jnp.asarray(x).astype(jnp.result_type(int))]

    raw = heterodyne_adapter.NLSQWrapper(["a", "b"])._call_tier(
        tier=NLSQStrategy.STREAMING,
        wrapped_fn=wrapped,
        xdata=np.arange(_N, dtype=np.float64),
        ydata=np.zeros(_N),
        p0=_START.copy(),
        lower_bounds=np.array([-np.inf, -np.inf]),
        upper_bounds=np.array([np.inf, np.inf]),
        n_data=_N,
        n_params=2,
        method="trf",
        loss=loss,
    )
    fit = _stream_fit(y, raw["x"], raw["pcov"])
    # ``fun`` is the RAW residual, so chi-squared and the convergence heuristics read the SSR.
    # The floor is on the residual's own scale: jnp.exp and np.exp differ by 1 ulp of the O(1)
    # operands, so a bare rtol on a near-zero entry would compare sub-ulp noise.
    expected = fit.residual(fit.params)
    np.testing.assert_allclose(
        raw["fun"], expected, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(expected)))
    )
    _check_streaming_call(calls[-1], fit, loss)
    return fit


# --- out-of-core -------------------------------------------------------------------------------

_PROBLEMS: dict[bool, stage2._Problem] = {}


def _problem(outliers: bool) -> stage2._Problem:
    if outliers not in _PROBLEMS:
        with unittest.mock.patch.object(stage2, "_OUTLIER", stage2._OUTLIER if outliers else 0.0):
            _PROBLEMS[outliers] = stage2._Problem()
    return _PROBLEMS[outliers]


def _run_out_of_core(monkeypatch, loss, outliers) -> Fit:
    problem = _problem(outliers)
    handed: list[str] = []
    real = pa.create_ooc_kernels

    def spy(*args: Any, **kwargs: Any) -> Any:
        handed.append(kwargs["loss"])
        return real(*args, **kwargs)

    monkeypatch.setattr(pa, "create_ooc_kernels", spy)
    popt, pcov, info = problem.fit(loss)
    assert handed == [loss], f"the chunk kernels were built with {handed}, not {loss!r}"
    fit = Fit(
        np.asarray(popt, dtype=float),
        _sigma(pcov),
        lambda p: np.asarray(problem.residual(jnp.asarray(p))),
        np.asarray(problem.start, dtype=float),
        None,
        lambda p: np.asarray(problem.jacobian(jnp.asarray(p))),
    )
    if loss != "linear":  # the linear contract carries no cost slot
        assert info["cost"] == pytest.approx(_cost(fit, fit.params, loss), rel=1e-9)
    return fit


# --- CMA-ES search and polish ------------------------------------------------------------------

_CMA_TRUTH = np.array([2.0, 1.3])
_CMA_BOUNDS = (np.array([0.1, 0.1]), np.array([6.0, 6.0]))
_CMA_START = np.array([1.0, 0.5])


def _cma_data(outliers: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    x = np.linspace(0.0, 3.0, 120)
    y = np.array(_CMA_TRUTH[0] * np.exp(-_CMA_TRUTH[1] * x) + 0.01 * rng.standard_normal(x.size))
    if outliers:
        y[rng.choice(x.size, size=x.size // 6, replace=False)] += 4.0
    return x, y


def _cma_model(x: Any, a: Any, b: Any) -> Any:
    return a * jnp.exp(-b * x)


def _run_cmaes(monkeypatch, loss, outliers, *, polish: bool) -> Fit:
    import nlsq.global_optimization as nlsq_go

    from xpcsjax.optimization.nlsq.cmaes_wrapper import CMAESWrapperConfig, fit_with_cmaes

    x, y = _cma_data(outliers)
    searches: list[dict[str, Any]] = []
    polishes: list[Any] = []
    real_fit, real_curve_fit = nlsq_go.CMAESOptimizer.fit, nlsq.curve_fit

    def search(self: Any, f: Any, xdata: Any, ydata: Any, *args: Any, **kwargs: Any) -> Any:
        searches.append({"f": f, "x": xdata, "y": ydata, "sigma": kwargs.get("sigma")})
        return real_fit(self, f, xdata, ydata, *args, **kwargs)

    def polish_spy(*args: Any, **kwargs: Any) -> Any:
        polishes.append(kwargs.get("loss"))
        return real_curve_fit(*args, **kwargs)

    monkeypatch.setattr(nlsq_go.CMAESOptimizer, "fit", search)
    monkeypatch.setattr(nlsq, "curve_fit", polish_spy)
    config = CMAESWrapperConfig(
        loss=loss,
        seed=11,
        popsize=24,
        # The polish cell stops the search short, so that the polish is due: after 80 generations
        # the search sits on the optimum to machine precision, the polish ties it to the last
        # digit, and whether the keep-better gate adopts a tie depends on the platform's rounding
        # (it did not on the CI runners: "Refinement did not improve ... 1.2020e+02 -> 1.2020e+02").
        max_generations=6 if polish else 80,
        restart_strategy="none",
        max_restarts=0,
        refine_with_nlsq=polish,
        refinement_workflow="standard",
        auto_memory=False,
        normalize=False,  # the fitness then takes the physical parameters, as the probe does
        sigma=0.3,
        **({} if polish else {"tol_fun": 1e-14, "tol_x": 1e-12}),
    )
    result = fit_with_cmaes(_cma_model, x, y, _CMA_START, _CMA_BOUNDS, config=config)

    def raw(p: np.ndarray) -> np.ndarray:
        return y - np.asarray(_cma_model(x, *p))

    if polish:
        assert result.nlsq_refined and polishes, "the polish did not run"
        # The polish was due: it moved the point (a tie would pass or fail on rounding alone).
        assert abs(result.diagnostics["chi_squared_improvement"]) > 1e-5, "no polish was due"
        assert set(polishes) == {loss}, f"the polish solved {polishes}, not {loss!r}"
    else:
        assert not result.nlsq_refined and not polishes, "the search was polished"
    # The search fitness is the sum of squares of g(r): the configured cost of the raw residual.
    (call,) = searches
    for p in _probe_points(result.parameters, _CMA_START):
        seen = np.asarray(call["y"]) - np.asarray(call["f"](call["x"], *p))
        assert float(np.sum(seen**2)) == pytest.approx(host_cost(raw(p), loss), rel=1e-9)
    # ``chi_squared`` stays the plain sum of squares of the raw residual.
    assert result.chi_squared == pytest.approx(
        host_cost(raw(result.parameters), "linear"), rel=1e-9
    )
    sigma = None if result.covariance is None else _sigma(result.covariance)
    # The search alone reports no covariance; the noise-only check then needs the Jacobian.
    jacobian = jax.jacfwd(lambda p: jnp.asarray(y) - _cma_model(jnp.asarray(x), *p))

    def jac(p: np.ndarray) -> np.ndarray:
        return np.asarray(jacobian(jnp.asarray(p)))

    return Fit(
        np.asarray(result.parameters, dtype=float),
        sigma,
        raw,
        _CMA_START,
        _CMA_BOUNDS,
        None if polish else jac,
    )


def _run_cmaes_polish(monkeypatch, loss, outliers) -> Fit:
    return _run_cmaes(monkeypatch, loss, outliers, polish=True)


def _run_cmaes_search(monkeypatch, loss, outliers) -> Fit:
    """The CMA-ES search alone (no polish): its own result must reach the reference."""
    return _run_cmaes(monkeypatch, loss, outliers, polish=False)


# --- the two hybrid streaming routes: a real solve on a small outlier fixture ------------------
#
# The full-size fixtures take minutes; these are the same drivers on a few dozen rows. The raw
# residual the references need is the linear route's model, read off a recorder (no solve).


def _capture_linear_problem(run: Callable[[str], Any], module: Any) -> dict[str, Any]:
    """Run ``run("linear")`` against a recorder: the model, rows, start and bounds it would solve."""
    with pytest.MonkeyPatch.context() as mp:
        calls = stage2._record(mp, module)
        run("linear")
    return calls[-1]


def _fit_from_capture(captured: dict[str, Any], popt: Any, pcov: Any) -> Fit:
    func, (x, y) = captured["func"], captured["data_source"]
    x, y = jnp.asarray(x), jnp.asarray(y)
    residual = jax.jit(lambda p: y - jnp.ravel(func(x, *p)))
    jacobian = jax.jit(jax.jacfwd(residual))
    bounds = captured["bounds"]
    return Fit(
        np.asarray(popt, dtype=float),
        _sigma(pcov),
        lambda p: np.asarray(residual(jnp.asarray(p))),
        np.asarray(captured["p0"], dtype=float),
        None if bounds is None else (np.asarray(bounds[0]), np.asarray(bounds[1])),
        lambda p: np.asarray(jacobian(jnp.asarray(p))),
    )


def _laminar_streaming_data(outliers: bool) -> Any:
    raw = laminar._synthetic_data("laminar_flow", n_t=6, n_phi=4)
    t1, t2, phi = raw["t1"], raw["t2"], raw["phi"]
    off_diagonal = ~np.eye(t1.shape[0], dtype=bool)
    g2 = np.array(raw["g2"], dtype=float)
    g2 += 1e-3 * np.random.default_rng(5).standard_normal(g2.shape)
    if outliers:
        g2.reshape(-1)[::9] += 1.5  # beyond f_scale = 1 on 12 of 120 rows
    data = _small._FakeStratifiedData(
        np.concatenate([np.full(int(off_diagonal.sum()), p) for p in phi]),
        np.tile(t1[off_diagonal], len(phi)),
        np.tile(t2[off_diagonal], len(phi)),
        np.concatenate([g[off_diagonal] for g in g2]),
    )
    data.q, data.L, data.dt = laminar.Q, laminar.L, laminar.DT
    return data


def _laminar_streaming_args(outliers: bool) -> dict[str, Any]:
    truth = np.array(list(laminar.TRUE_PHYSICAL_LAMINAR.values()))
    start_physical = np.where(truth == 0.0, 0.0, truth * 1.03)
    lower = np.array([1.0, -2.0, 0.0, 0.0, -1.0, -1.0, -90.0])
    upper = np.array([1e5, 2.0, 1000.0, 1.0, 1.0, 1.0, 90.0])
    return {
        "stratified_data": _laminar_streaming_data(outliers),
        "per_angle_scaling": True,
        "physical_param_names": _small._PHYSICAL_NAMES,
        "initial_params": np.concatenate([np.full(4, 0.31), np.full(4, 0.81), start_physical]),
        "bounds": (
            np.concatenate([np.zeros(4), np.full(4, 0.5), lower]),
            np.concatenate([np.ones(4), np.full(4, 1.5), upper]),
        ),
        "logger": _LOG,
        "hybrid_config": {"verbose": 0},
        "anti_degeneracy_config": {
            "per_angle_mode": "averaged",
            "hierarchical": {"enable": False},
            "regularization": {"enable": False},
            "gradient_monitoring": {"enable": False},
        },
    }


def _run_laminar_streaming_real(monkeypatch, loss, outliers) -> Fit:
    args = _laminar_streaming_args(outliers)
    captured = _capture_linear_problem(
        lambda mode: hs.fit_with_stratified_hybrid_streaming(**args, loss=mode), hs
    )
    popt, pcov, info = hs.fit_with_stratified_hybrid_streaming(**args, loss=loss)
    assert info["solve_applied_loss"] is (loss != "linear")
    popt = np.asarray(popt, dtype=float)
    # The result carries the per-angle layout; the averaged solve optimized [contrast, offset, *physics].
    np.testing.assert_array_equal(popt[:4], popt[0])
    np.testing.assert_array_equal(popt[4:8], popt[4])
    keep = np.concatenate([[0, 4], np.arange(8, popt.size)])
    reduced_cov = None if pcov is None else np.asarray(pcov, dtype=float)[np.ix_(keep, keep)]
    return _fit_from_capture(captured, popt[keep], reduced_cov)


def _weighted_individual_streaming_args() -> dict[str, Any]:
    """The laminar streaming fixture in ``individual`` mode: no layers, uneven per-pixel sigma."""
    args = _laminar_streaming_args(True)
    data = args["stratified_data"]
    data.sigma = 0.01 * (1.0 + 3.0 * np.random.default_rng(3).random((4, 6, 6)))
    args["anti_degeneracy_config"] = {
        **args["anti_degeneracy_config"],
        "per_angle_mode": "individual",
        "shear_weighting": {"enable": False},  # it would switch layer 2 back on
    }
    return args


@pytest.mark.parametrize("loss", LOSSES)
def test_weighted_individual_laminar_streaming_reaches_the_reference(monkeypatch, loss):
    """Plain (no layer 2) individual-mode streaming with uneven sigma solves the weighted loss.

    NLSQ refuses ``sigma``, so the driver divides data and model by it first (as the averaged
    route does); before, the solve raised and the wrapper fell back to stratified least squares.
    The reference is SciPy on ``(y - model) / sigma`` of the rows the solver saw.
    """
    args = _weighted_individual_streaming_args()
    captured = _capture_linear_problem(
        lambda mode: hs.fit_with_stratified_hybrid_streaming(**args, loss=mode), hs
    )
    sigma = np.asarray(captured["sigma"], dtype=float)  # per row, what the linear route is handed
    fit = _fit_from_capture(captured, captured["p0"], None)
    raw = fit.residual
    popt, _, info = hs.fit_with_stratified_hybrid_streaming(**args, loss=loss)
    assert info["solve_applied_loss"] is True
    assert info["anti_degeneracy"]["per_angle_mode"] == "individual"
    weighted = Fit(
        np.asarray(popt, dtype=float),
        None,
        lambda p: raw(p) / sigma,
        fit.p0,
        fit.bounds,
        lambda p: np.asarray(fit.jac(p)) / sigma[:, None],  # type: ignore[misc]
    )
    check_reference("laminar_streaming_individual_weighted", loss, weighted)


def _held_shear_weighted_streaming_args() -> dict[str, Any]:
    """Laminar streaming, ``individual`` mode, one contrast held, shear weights unequal.

    A held slot turns layer 2 off, so the shear weights reach the plain solve, not layer 2.
    """
    args = _laminar_streaming_args(True)
    lower, upper = (b.copy() for b in args["bounds"])
    lower[0] = upper[0] = 0.31  # the first angle's contrast is held
    args["bounds"] = (lower, upper)
    args["anti_degeneracy_config"] = {
        **args["anti_degeneracy_config"],
        "per_angle_mode": "individual",
        "shear_weighting": {"enable": True},
    }
    return args


@pytest.mark.parametrize("loss", LOSSES)
def test_held_slot_streaming_warms_up_on_the_loss_of_the_weighted_residual(monkeypatch, loss):
    """Warm-up minimizes ``rho(w * r**2)`` (layer 2's objective), not nlsq's ``w * rho(r**2)``.

    The warm-up loss the optimizer builds is compared with the mean of ``rho(w * r**2)`` over the
    rows at several parameter vectors; the later phases stay unweighted.
    """
    args = _held_shear_weighted_streaming_args()
    captured = _capture_linear_problem(
        lambda mode: hs.fit_with_stratified_hybrid_streaming(**args, loss=mode), hs
    )
    weights = np.asarray(captured["config"].residual_weights, dtype=float)
    assert weights.max() / weights.min() > 2.0  # unequal, or the cell cannot fail
    fit = _fit_from_capture(captured, captured["p0"], None)

    seen: dict[str, Any] = {}
    real_fit = hs.AdaptiveHybridStreamingOptimizer.fit

    def spy(self, *a, **kw):
        out = real_fit(self, *a, **kw)
        seen["optimizer"], seen["data"], seen["func"] = self, kw["data_source"], kw["func"]
        return out

    monkeypatch.setattr(hs.AdaptiveHybridStreamingOptimizer, "fit", spy)
    _, _, info = hs.fit_with_stratified_hybrid_streaming(**args, loss=loss)
    assert info["solve_applied_loss"] is True
    optimizer = seen["optimizer"]
    assert optimizer.config.enable_residual_weighting is False  # nlsq's weights are off
    x, y = (jnp.asarray(a) for a in seen["data"])
    root = np.sqrt(weights[np.asarray(x[:, 0]).astype(int)])
    warmup_loss = optimizer._create_warmup_loss_fn()
    rng = np.random.default_rng(0)
    for scale in (0.0, 0.02, 0.05):
        p = np.asarray(fit.p0) * (1.0 + scale * rng.standard_normal(len(fit.p0)))
        expected = host_cost(root * fit.residual(p), loss) / len(y)
        got = float(warmup_loss(optimizer.normalizer.normalize(jnp.asarray(p)), x, y))
        assert got == pytest.approx(expected, rel=1e-8)
        # The solve itself (Gauss-Newton and the covariance) sees the unweighted transform g(r).
        unweighted = np.asarray(y - jnp.ravel(seen["func"](x, *p)))
        np.testing.assert_allclose(
            unweighted, np.asarray(robust_residual(jnp.asarray(fit.residual(p)), loss)), rtol=1e-9
        )


def test_held_slot_streaming_under_linear_keeps_nlsqs_warmup_weights(monkeypatch):
    args = _held_shear_weighted_streaming_args()
    seen: dict[str, Any] = {}
    real_fit = hs.AdaptiveHybridStreamingOptimizer.fit

    def spy(self, *a, **kw):
        seen["optimizer"] = self
        return real_fit(self, *a, **kw)

    monkeypatch.setattr(hs.AdaptiveHybridStreamingOptimizer, "fit", spy)
    hs.fit_with_stratified_hybrid_streaming(**args, loss="linear")
    optimizer = seen["optimizer"]
    assert optimizer.config.enable_residual_weighting is True
    assert "_create_warmup_loss_fn" not in vars(optimizer)  # nlsq's own warm-up loss


@pytest.mark.parametrize("weighted", [True, False], ids=["sigma", "no_sigma"])
def test_plain_individual_streaming_keeps_the_start_when_the_solver_raises_the_cost(
    monkeypatch, weighted
):
    """``individual``, layer 2 off, robust, with or without sigma: the start/end cost guard of the
    whitened route applies. A backend result that reports success with a vector costing more
    than the start is replaced by the start, marked failed."""
    args = _laminar_streaming_args(True)
    data = args["stratified_data"]
    if weighted:
        data.sigma_rows = np.full(len(data.g2_flat), 0.05)
    args["anti_degeneracy_config"] = {
        **args["anti_degeneracy_config"],
        "per_angle_mode": "individual",
        "shear_weighting": {"enable": False},
    }
    seen: dict[str, Any] = {}

    def worse(self, *a, **kw):
        p0 = np.asarray(kw["p0"], dtype=float)
        seen["p0"] = p0
        x = p0 + np.where(np.arange(p0.size) >= 8, 0.3 * np.abs(p0) + 0.3, 0.0)
        return {"x": x, "pcov": np.eye(p0.size), "success": True, "streaming_diagnostics": {}}

    monkeypatch.setattr(hs.AdaptiveHybridStreamingOptimizer, "fit", worse)
    popt, _, info = hs.fit_with_stratified_hybrid_streaming(**args, loss="huber")
    assert info["solve_applied_loss"] is True
    np.testing.assert_allclose(np.asarray(popt), seen["p0"])
    assert info["success"] is False
    assert "kept the start" in info["message"]
    assert info["failure_reason"] == info["convergence_reason"] == "cost_raised_kept_start"


# The default 14-parameter two_component problem is degenerate (several near-equal local
# minima, SciPy and the streaming solver settle in different ones). Holding the velocity and
# offset parameters leaves five fitted parameters and a problem both solvers solve alike.
_TWO_COMPONENT_FIXED = (
    "D_offset_ref", "D_offset_sample", "v0", "v_beta", "v_offset", "f1", "f2", "f3", "phi0_het",
)  # fmt: skip


def _two_component_problem(n_phi: int, n_t: int) -> tuple[Any, np.ndarray, np.ndarray]:
    from tests._instrument import template_config
    from xpcsjax.config import ConfigManager
    from xpcsjax.core.heterodyne_jax_backend import compute_c2_heterodyne
    from xpcsjax.core.heterodyne_model_stateful import HeterodyneModel

    config = template_config("two_component")
    defaults = HeterodyneModel.from_config(ConfigManager(config_override=config).config)
    names = config["initial_parameters"]["parameter_names"]
    full = defaults.param_manager.get_full_values()
    config["initial_parameters"]["fixed_parameters"] = {
        name: float(full[names.index(name)]) for name in _TWO_COMPONENT_FIXED
    }
    model = HeterodyneModel.from_config(ConfigManager(config_override=config).config)
    model.sync_time_axis(np.arange(1, n_t + 1, dtype=np.float64) * model.dt)
    phi = np.linspace(-5.0, 5.0, n_phi).astype(np.float64)
    values = jnp.asarray(model.param_manager.get_full_values(), dtype=jnp.float64)
    contrast, offset = model.scaling.get_for_angle(0)
    c2 = np.stack(
        [
            np.asarray(
                compute_c2_heterodyne(
                    values, model.t, model.q, model.dt, float(p), contrast, offset
                )
            )
            for p in phi
        ]
    )
    return model, c2, phi


def _two_component_streaming_args(outliers: bool) -> dict[str, Any]:
    model, c2, phi = _two_component_problem(n_phi=2, n_t=8)
    c2 = c2 + np.random.default_rng(20261201).normal(0.0, 1e-3, size=c2.shape)
    if outliers:  # 4 of the 84 fitted pixels, beyond f_scale = 1
        t1, t2 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        fitted = np.argwhere((t1 != t2) & (t1 > 0) & (t2 > 0))
        for k, (i, j) in enumerate(fitted[::11][:4]):
            c2[k % 2, i, j] += 3.0
    strat = build_heterodyne_stratified_data(model, c2, phi, weights=None)
    lower, upper = model.param_manager.get_bounds()
    start = np.asarray(model.param_manager.get_initial_values(), dtype=np.float64)
    return {
        "stratified_data": strat,
        "model": model,
        "physical_param_names": list(model.param_manager.varying_names),
        "initial_params": start * np.where(np.arange(start.size) % 2 == 0, 1.03, 0.97),
        "bounds": (np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)),
        "hybrid_config": {"verbose": 0, "chunk_size": 64},
        "anti_degeneracy_config": {"per_angle_mode": "constant"},
    }


def _run_two_component_streaming_real(monkeypatch, loss, outliers) -> Fit:
    args = _two_component_streaming_args(outliers)
    solve = heterodyne_streaming.fit_with_stratified_hybrid_streaming_heterodyne
    captured = _capture_linear_problem(lambda mode: solve(**args, loss=mode), heterodyne_streaming)
    popt, pcov, info = solve(**args, loss=loss)
    assert info["solve_applied_loss"] is (loss != "linear")
    assert len(popt) == len(captured["p0"])
    return _fit_from_capture(captured, popt, pcov)


def _uniform_sigma_args(sigma: float) -> dict[str, Any]:
    args = _two_component_streaming_args(True)
    strat = args["stratified_data"]
    strat.sigma = np.full((2, 8, 8), sigma)
    return args


@pytest.mark.parametrize("sigma", [1e-18, 1e-10])
def test_sub_floor_sigma_is_not_an_observation_on_the_plain_two_component_route(sigma):
    """At or below ``SIGMA_FLOOR`` the whitened target would be 1e10 or more and the bounded
    loss would round away: before, the backend got a 1e18 target and reported success."""
    solve = heterodyne_streaming.fit_with_stratified_hybrid_streaming_heterodyne
    with pytest.raises(ValueError, match="no observations"):
        solve(**_uniform_sigma_args(sigma), loss="arctan")


@pytest.mark.parametrize("sigma", [1e-3])
def test_uniform_sigma_above_the_floor_reaches_the_reference_on_the_plain_route(sigma):
    args = _uniform_sigma_args(sigma)
    solve = heterodyne_streaming.fit_with_stratified_hybrid_streaming_heterodyne
    captured = _capture_linear_problem(lambda mode: solve(**args, loss=mode), heterodyne_streaming)
    raw = _fit_from_capture(captured, captured["p0"], None)
    popt, _, info = solve(**args, loss="arctan")
    assert info["solve_applied_loss"] is True
    weighted = Fit(
        np.asarray(popt, dtype=float),
        None,
        lambda p: raw.residual(p) / sigma,
        raw.p0,
        raw.bounds,
        lambda p: np.asarray(raw.jac(p)) / sigma,  # type: ignore[misc]
    )
    check_reference(f"two_component_streaming_sigma_{sigma:g}", "arctan", weighted)


# --- the two hybrid streaming routes whose real fits take minutes (check (a) only) -------------


def _run_laminar_streaming_capture(monkeypatch, loss) -> None:
    lin = stage2._capture_laminar(monkeypatch, "linear")
    rob = stage2._capture_laminar(monkeypatch, loss)
    _assert_capture(lin, rob, loss)


def _run_two_component_streaming_capture(monkeypatch, loss) -> None:
    lin = stage2._capture_heterodyne(monkeypatch, "linear")
    rob = stage2._capture_heterodyne(monkeypatch, loss)
    _assert_capture(lin, rob, loss)


def _assert_capture(lin: dict[str, Any], rob: dict[str, Any], loss: str) -> None:
    """The recorder saw ``y - g(y - model)`` for the model the linear route hands nlsq."""
    x_lin, y_lin = lin["data_source"]
    x_rob, y_rob = rob["data_source"]
    np.testing.assert_array_equal(y_rob, y_lin)  # the (whitened) data stays the target
    p0 = np.asarray(lin["p0"], dtype=float)
    for scale in (1.0, 1.4):  # off the data, so the residual leaves the quadratic regime
        p = p0 * scale
        raw = np.asarray(y_lin) - np.asarray(lin["func"](x_lin, *p))
        seen = np.asarray(y_rob) - np.asarray(rob["func"](x_rob, *p))
        assert float(np.sum(seen**2)) == pytest.approx(host_cost(raw, loss), rel=1e-9)


# --- the matrix --------------------------------------------------------------------------------

REAL_SOLVE_ROUTES: dict[str, Callable[..., Fit]] = {
    "laminar_streaming": _run_laminar_streaming_real,
    "two_component_streaming": _run_two_component_streaming_real,
}
ROUTES: dict[str, Callable[..., Fit]] = {
    "out_of_core": _run_out_of_core,
    "streaming_basic": _run_streaming_basic,
    "streaming_executor": _run_streaming_executor,
    "streaming_adapter_tier": _run_streaming_adapter_tier,
    "cmaes_polish": _run_cmaes_polish,
}
CAPTURE_ROUTES: dict[str, Callable[..., None]] = {
    "laminar_streaming": _run_laminar_streaming_capture,
    "two_component_streaming": _run_two_component_streaming_capture,
}
_NEEDS_EVOSAX = {"cmaes_polish"}


def _gated(route: str) -> Any:
    if route in _NEEDS_EVOSAX and not _HAS_EVOSAX:
        return pytest.param(route, marks=pytest.mark.skip(reason="evosax is not installed"))
    return route


def check_reference(route: str, loss: str, fit: Fit) -> None:
    """The route's cost is within 1e-3 of SciPy's, and plain least squares could not pass."""
    ours = _cost(fit, fit.params, loss)
    reference = _reference_cost(fit, loss)
    relative = (ours - reference) / reference
    print(f"MATRIX route={route} loss={loss} ours={ours:.12g} reference={reference:.12g} "
          f"relative={relative:+.3e}")  # fmt: skip
    assert abs(relative) <= TOLERANCE, f"{route} {loss}: relative {relative:+.3e} vs SciPy"
    plain = _reference_cost(fit, "linear", at=loss)
    gap = (plain - reference) / reference
    assert gap > TOLERANCE, f"{route} {loss}: the fixture does not separate the loss ({gap:.2e})"


def check_noise_only(route: str, soft: Fit, linear: Fit) -> None:
    """Without outliers, ``soft_l1`` moves the fit by no more than 3 sigma of the linear fit.

    Per parameter when the linear fit reports an uncertainty for at least half of them; else (a
    fixture with unidentified directions reports none) by the length of the shift in the Fisher
    metric of the linear fit, ``sqrt(d.T @ J.T @ J @ d) / s``: a shift along a direction the data
    do not constrain costs nothing, one along a constrained direction costs its noise units.
    """
    delta = soft.params - linear.params
    sigma = linear.sigma
    usable = np.zeros(delta.size, dtype=bool) if sigma is None else np.isfinite(sigma) & (sigma > 0)
    if usable.sum() >= delta.size // 2 and sigma is not None:
        worst = float(np.max(np.abs(delta[usable]) / sigma[usable]))
        label = f"max|d|/sigma={worst:.3e} usable={int(usable.sum())}/{delta.size}"
    else:
        assert linear.jac is not None, f"{route}: the linear fit reports no uncertainty"
        r, jac = linear.residual(linear.params), np.asarray(linear.jac(linear.params))
        noise = np.sqrt(r @ r / (r.size - linear.params.size))
        worst = float(np.linalg.norm(jac @ delta) / noise)
        label = f"fisher|d|/s={worst:.3e} (no usable covariance)"
    print(f"NOISE-ONLY route={route} {label}")
    assert worst <= 3.0, f"{route}: soft_l1 moved the fit by {worst:.2f} sigma on noise only"


def test_matrix_subset(monkeypatch):
    """Two routes, one loss each: the streaming fallback and the executor reach the reference."""
    check_reference(
        "streaming_basic", "soft_l1", ROUTES["streaming_basic"](monkeypatch, "soft_l1", True)
    )
    check_reference(
        "streaming_executor", "cauchy", ROUTES["streaming_executor"](monkeypatch, "cauchy", True)
    )


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("route", [_gated(r) for r in [*ROUTES, *CAPTURE_ROUTES]])
def test_route_loss_matrix(monkeypatch, route, loss):
    if route in CAPTURE_ROUTES:
        # Check (a), see the module docstring. Its patches (a fake optimizer) must not outlive it:
        # the real solve below needs the real optimizer.
        with pytest.MonkeyPatch.context() as capture_patch:
            CAPTURE_ROUTES[route](capture_patch, loss)
        check_reference(route, loss, REAL_SOLVE_ROUTES[route](monkeypatch, loss, True))
    else:
        check_reference(route, loss, ROUTES[route](monkeypatch, loss, True))


@pytest.mark.skipif(not _HAS_EVOSAX, reason="evosax is not installed")
@pytest.mark.parametrize("loss", LOSSES)
def test_unpolished_cmaes_search_reaches_the_reference(monkeypatch, loss):
    check_reference("cmaes_search", loss, _run_cmaes_search(monkeypatch, loss, True))


@pytest.mark.parametrize("route", [_gated(r) for r in [*ROUTES, *REAL_SOLVE_ROUTES]])
def test_noise_only_soft_l1_stays_within_noise_of_linear(monkeypatch, route):
    # The two stratified hybrid streaming routes run for real here, as in the reference matrix.
    run = ROUTES.get(route) or REAL_SOLVE_ROUTES[route]
    soft = run(monkeypatch, "soft_l1", False)
    linear = run(monkeypatch, "linear", False)
    check_noise_only(route, soft, linear)


# --- noise-only runs of the paths the reference matrix reaches by other means --------------------
# Both streaming layer-2 drivers run for real on their stage-2 fixtures (without the outliers), at
# the iteration budget the layer-2 reference tests use; the unpolished CMA-ES search is the search
# alone. The acceptance rule is ``check_noise_only``'s: no wider tolerance.


def _layer2_fit(spy: stage2._Layer2Spy, plain: stage2._Layer2Spy) -> Fit:
    """The layer-2 result, with the raw residual and Jacobian of the plain solver's problem."""
    assert spy.result is not None
    popt, pcov, _info = spy.result
    assert len(popt) == len(plain.captured["p0"]), "layer 2 and the plain solve share one layout"
    return _fit_from_capture(plain.captured, popt, pcov)


# Not the reference tests' budget (4x the work): this fixture has the model's own data and starts
# 3% from the truth, so the two solves only have to settle, not to reach a direct minimizer.
_LAMINAR_NOISE_BUDGET = {
    "max_outer_iterations": 10,
    "physical_max_iterations": 100,
    "per_angle_max_iterations": 60,
}


def _laminar_layer2_noise_args(layer2: bool) -> dict[str, Any]:
    """The model-generated laminar fixture, individual scaling; layer 2 at the reference budget.

    Without layer 2 (and without shear weighting, which switches layer 2 on by itself) the same
    problem goes to a recorder, which gives the raw residual and Jacobian the check needs.
    """
    args = _laminar_streaming_args(False)
    args["anti_degeneracy_config"] = {
        "per_angle_mode": "individual",
        "hierarchical": {"enable": layer2, **_LAMINAR_NOISE_BUDGET},
        "regularization": {"enable": False},
        "gradient_monitoring": {"enable": False},
        **({} if layer2 else {"shear_weighting": {"enable": False}}),
    }
    return args


def _run_laminar_layer2_noise(monkeypatch, loss: str) -> Fit:
    plain = _laminar_layer2_noise_args(False)
    captured = _capture_linear_problem(
        lambda mode: hs.fit_with_stratified_hybrid_streaming(**plain, loss=mode), hs
    )
    popt, pcov, info = hs.fit_with_stratified_hybrid_streaming(
        **_laminar_layer2_noise_args(True), loss=loss
    )
    assert info["solve_applied_loss"] is (loss != "linear")
    assert len(popt) == len(captured["p0"]), "layer 2 and the plain solve share one layout"
    return _fit_from_capture(captured, popt, pcov)


def _run_two_component_layer2_noise(monkeypatch, loss: str) -> Fit:
    budget = stage2._HETERODYNE_L2_BUDGET
    return _layer2_fit(
        stage2._real_heterodyne_layer2(loss, budget, False),
        stage2._real_heterodyne_layer2("linear", (), False, True),
    )


NOISE_ONLY_EXTRA_ROUTES: dict[str, Callable[..., Fit]] = {
    "laminar_layer2": _run_laminar_layer2_noise,
    "two_component_layer2": _run_two_component_layer2_noise,
}


@pytest.mark.parametrize("route", list(NOISE_ONLY_EXTRA_ROUTES))
def test_noise_only_streaming_layer2_stays_within_noise_of_linear(monkeypatch, route):
    run = NOISE_ONLY_EXTRA_ROUTES[route]
    check_noise_only(route, run(monkeypatch, "soft_l1"), run(monkeypatch, "linear"))


@pytest.mark.skipif(not _HAS_EVOSAX, reason="evosax is not installed")
def test_noise_only_unpolished_cmaes_search_stays_within_noise_of_linear(monkeypatch):
    soft = _run_cmaes_search(monkeypatch, "soft_l1", False)
    linear = _run_cmaes_search(monkeypatch, "linear", False)
    check_noise_only("cmaes_search", soft, linear)


def test_the_matrices_cover_every_route():
    """Stage 1 and Stage 2 matrices name every route of the spec's two stage tables."""
    stage1_routes = {
        "homodyne_in_memory",
        "homodyne_stratified",
        "homodyne_sequential",
        "homodyne_large_in_memory",
        "homodyne_large_chunked",
        "homodyne_laminar_layer2",
        "two_component_engine",
        "two_component_stratified",
        "two_component_layer2",
        "two_component_wrapper_standard",
        "two_component_wrapper_large",
    }
    assert stage1_routes <= set(stage1.ALL_ROUTES)
    assert not set(ROUTES) & set(CAPTURE_ROUTES)
    assert set(REAL_SOLVE_ROUTES) == set(CAPTURE_ROUTES)  # each also has a real-solve reference
    assert set(ROUTES) | set(CAPTURE_ROUTES) == {
        "out_of_core",
        "streaming_basic",
        "streaming_executor",
        "streaming_adapter_tier",
        "cmaes_polish",
        "laminar_streaming",
        "two_component_streaming",
    }


def test_laminar_streaming_layer2_with_no_observed_row_is_not_a_success():
    """Every sigma below the floor: layer 2 zeroes every residual, so its zero cost is no fit."""
    args = _laminar_streaming_args(True)
    args["stratified_data"].sigma = np.full((4, 6, 6), 1e-11)
    args["anti_degeneracy_config"] = {
        "per_angle_mode": "individual",
        "hierarchical": {"enable": True},
        "regularization": {"enable": False},
        "gradient_monitoring": {"enable": False},
    }
    _, _, info = hs.fit_with_stratified_hybrid_streaming(**args, loss="soft_l1")
    assert info["anti_degeneracy"]["hierarchical_enabled"] is True
    assert info["success"] is False
    assert "no observations" in info["failure_reason"]
