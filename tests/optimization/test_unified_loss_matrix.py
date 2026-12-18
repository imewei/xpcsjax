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

The laminar and two_component hybrid streaming routes are checked on (a) only: their real fits
take minutes, so the optimizer is replaced by a recorder (as in ``test_unified_loss_stage2.py``)
and the captured model is probed. Their reference-cost and noise-only checks are not run here.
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

import jax.numpy as jnp
import nlsq
import numpy as np
import pytest
from scipy.optimize import least_squares

from tests.optimization import test_unified_loss_reference as stage1
from tests.optimization import test_unified_loss_stage2 as stage2
from xpcsjax.optimization.nlsq import heterodyne_adapter
from xpcsjax.optimization.nlsq import parallel_accumulator as pa
from xpcsjax.optimization.nlsq.heterodyne_memory import NLSQStrategy
from xpcsjax.optimization.nlsq.robust_loss import host_cost
from xpcsjax.optimization.nlsq.strategies import executors as executors_module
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
    np.testing.assert_allclose(raw["fun"], fit.residual(fit.params), rtol=1e-12)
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


def _run_cmaes_polish(monkeypatch, loss, outliers) -> Fit:
    import nlsq.global_optimization as nlsq_go

    from xpcsjax.optimization.nlsq.cmaes_wrapper import CMAESWrapperConfig, fit_with_cmaes

    x, y = _cma_data(outliers)
    searches: list[dict[str, Any]] = []
    polishes: list[Any] = []
    real_fit, real_curve_fit = nlsq_go.CMAESOptimizer.fit, nlsq.curve_fit

    def search(self: Any, f: Any, xdata: Any, ydata: Any, *args: Any, **kwargs: Any) -> Any:
        searches.append({"f": f, "x": xdata, "y": ydata, "sigma": kwargs.get("sigma")})
        return real_fit(self, f, xdata, ydata, *args, **kwargs)

    def polish(*args: Any, **kwargs: Any) -> Any:
        polishes.append(kwargs.get("loss"))
        return real_curve_fit(*args, **kwargs)

    monkeypatch.setattr(nlsq_go.CMAESOptimizer, "fit", search)
    monkeypatch.setattr(nlsq, "curve_fit", polish)
    config = CMAESWrapperConfig(
        loss=loss,
        seed=11,
        popsize=24,
        max_generations=80,
        restart_strategy="none",
        max_restarts=0,
        refine_with_nlsq=True,
        refinement_workflow="standard",
        auto_memory=False,
        normalize=False,  # the fitness then takes the physical parameters, as the probe does
        sigma=0.3,
    )
    result = fit_with_cmaes(_cma_model, x, y, _CMA_START, _CMA_BOUNDS, config=config)

    def raw(p: np.ndarray) -> np.ndarray:
        return y - np.asarray(_cma_model(x, *p))

    assert result.nlsq_refined and polishes, "the polish did not run"
    assert set(polishes) == {loss}, f"the polish solved {polishes}, not {loss!r}"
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
    return Fit(np.asarray(result.parameters, dtype=float), sigma, raw, _CMA_START, _CMA_BOUNDS)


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
    """Without outliers, ``soft_l1`` moves no parameter by more than 3 sigma of the linear fit."""
    assert linear.sigma is not None, f"{route}: the linear fit reported no uncertainty"
    delta = np.abs(soft.params - linear.params)
    usable = np.isfinite(linear.sigma) & (linear.sigma > 0)
    assert usable.sum() >= delta.size // 2, "too few parameters have an uncertainty to compare"
    worst = float(np.max(delta[usable] / linear.sigma[usable]))
    print(
        f"NOISE-ONLY route={route} max|d|/sigma={worst:.3e} usable={int(usable.sum())}/{delta.size}"
    )
    assert worst <= 3.0, f"{route}: soft_l1 moved a parameter by {worst:.2f} sigma on noise only"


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
        CAPTURE_ROUTES[route](monkeypatch, loss)  # check (a) only, see the module docstring
    else:
        check_reference(route, loss, ROUTES[route](monkeypatch, loss, True))


@pytest.mark.parametrize("route", [_gated(r) for r in ROUTES])
def test_noise_only_soft_l1_stays_within_noise_of_linear(monkeypatch, route):
    soft = ROUTES[route](monkeypatch, "soft_l1", False)
    linear = ROUTES[route](monkeypatch, "linear", False)
    check_noise_only(route, soft, linear)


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
    assert set(ROUTES) | set(CAPTURE_ROUTES) == {
        "out_of_core",
        "streaming_basic",
        "streaming_executor",
        "streaming_adapter_tier",
        "cmaes_polish",
        "laminar_streaming",
        "two_component_streaming",
    }
