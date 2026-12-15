"""Reference check: each route minimizes the configured loss as far as SciPy does.

For every Stage-1 route and each of ``soft_l1`` / ``huber`` / ``cauchy`` / ``arctan``, the route's
public parameters are compared with ``scipy.optimize.least_squares(loss=...)`` started from the
same ``x0`` on the same residual and bounds (replayed from the spied nlsq call), by the robust
cost ``sum(rho(r))`` over the data rows. The two must agree within 1e-3 relative.

Routes that combine independent fits (sequential per-angle, LARGE resolved chunked) are exempt
from that comparison; they assert the loss reached every sub-fit instead (sequential sub-fits are
also compared one by one). Layer-2 routes assert the layer ran and supplied the kept parameters,
and compare its own scalar objective with an independent bounded minimization.

``test_reference_subset`` (one route, one loss) runs in ``make verify``; the route by loss
matrix and the noise-only checks are ``HEAVY_NODES`` (``make test-heavy-serial``).
"""

from __future__ import annotations

import copy
import dataclasses
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares, minimize

from tests.optimization import test_fixed_parameters_integration as base
from tests.optimization import test_unified_loss_routes as routes
from tests.optimization._loss_spy import record_nlsq_calls
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.robust_loss import robust_cost

# The synthetic fits converge to a noise floor; nlsq's stability guard says so.
pytestmark = pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian")

LOSSES = ["soft_l1", "huber", "cauchy", "arctan"]
TOLERANCE = 1e-3
_LOG = logging.getLogger("test_unified_loss_reference")


# --- the SciPy reference -----------------------------------------------------------------------


def _residual(call: dict[str, Any]):
    """The residual an nlsq call minimizes, as a function of the parameter vector."""
    fun, xdata, ydata, mask = call["fun"], call["xdata"], call["ydata"], call["data_mask"]
    if xdata is None:  # direct residual (``fun(x, *args, **kwargs)``)
        args, kwargs = call["args"], call["kwargs"] or {}

        def residual(x):
            out = jnp.atleast_1d(jnp.asarray(fun(x, *args, **kwargs)))
            return out if mask is None else jnp.where(mask, out, 0.0)

        return residual
    assert call["transform"] is None, "a weighted xdata/ydata call is not replayed here"

    def residual(x):  # ``fun`` is the model: residual = model(xdata, *x) - ydata
        out = jnp.asarray(fun(xdata, *x)) - ydata
        return out if mask is None else jnp.where(mask, out, 0.0)

    return residual


def scipy_reference_cost(residual_fn, p0, bounds, loss, at: str | None = None) -> float:
    """Robust cost at the SciPy ``least_squares(loss=loss)`` solution of ``residual_fn``.

    ``at`` names the loss the cost is measured in when it is not the one solved for (the
    sensitivity check measures the plain least-squares solution in a robust loss).
    """
    jacobian = jax.jit(jax.jacfwd(lambda p: jnp.asarray(residual_fn(p))))
    lower, upper = (np.asarray(b, dtype=np.float64) for b in bounds)
    solution = least_squares(
        lambda x: np.asarray(residual_fn(jnp.asarray(x))),
        np.asarray(p0, dtype=np.float64),
        jac=lambda x: np.asarray(jacobian(jnp.asarray(x))),
        bounds=(lower, upper),
        loss=loss,
        ftol=1e-12,
        xtol=1e-12,
        x_scale="jac",  # parameters span 1e-6 .. 1e5
        max_nfev=2000,
    )
    assert solution.status > 0, f"the SciPy reference did not converge: {solution.message}"
    return float(robust_cost(residual_fn(jnp.asarray(solution.x)), at or loss))


def scalar_reference_cost(objective, gradient, p0, bounds) -> float:
    """Minimum of a scalar ``objective`` (bounded L-BFGS-B on scaled variables) from ``p0``."""
    scale = np.maximum(np.abs(np.asarray(p0, dtype=np.float64)), 1e-3)
    lower, upper = (np.asarray(b, dtype=np.float64) for b in bounds)
    solution = minimize(
        lambda u: objective(u * scale),
        np.asarray(p0, dtype=np.float64) / scale,
        jac=lambda u: gradient(u * scale) * scale,
        bounds=list(zip(lower / scale, upper / scale, strict=True)),
        method="L-BFGS-B",
        options={"maxiter": 20000, "maxfun": 200000, "ftol": 1e-15, "gtol": 1e-12},
    )
    return float(objective(solution.x * scale))


# --- the routes --------------------------------------------------------------------------------


@dataclass
class Run:
    """One route fit: its public parameters and uncertainties and the nlsq calls it made."""

    parameters: np.ndarray
    calls: list[dict[str, Any]]
    uncertainties: np.ndarray | None = None
    combined: bool = False  # fits of independent pieces: exempt from the SciPy comparison
    layer2: dict[str, Any] | None = None  # captured layer-2 objective, start and kept vector
    solver_parameters: np.ndarray | None = None  # the public vector in the solver's layout
    notes: dict[str, Any] = field(default_factory=dict)


def _noise_only_data(mode: str):
    return base._synthetic_data(mode, n_t=10, n_phi=3)


def _hom_config(loss: str, *, stratification: dict | None = None, performance: dict | None = None):
    strat = (
        {"enabled": True, "target_chunk_size": 200} if stratification is None else stratification
    )
    top: dict[str, Any] = {
        "optimization": {"max_iterations": 60, "stratification": strat, "nlsq": {"loss": loss}}
    }
    if performance:
        top["performance"] = performance
    return ConfigManager(config_override=base._config("static_isotropic", extra_top=top))


def _hom_fit(data, config) -> tuple[Any, list[dict[str, Any]]]:
    with record_nlsq_calls() as calls:
        result = fit_nlsq_jax(data, config, use_adapter=False)
    assert calls and {c["loss"] for c in calls} == {config.config["optimization"]["nlsq"]["loss"]}
    return result, calls


_UNSCALED_OUTLIER = 3.0  # > f_scale = 1: the unweighted solves must leave the quadratic regime


def _hom_data(outliers: bool, size: float = 0.05):
    return (
        routes._outlier_data("static_isotropic", size=size)
        if outliers
        else _noise_only_data("static_isotropic")
    )


def _run_hom_in_memory(monkeypatch, loss, outliers):
    result, calls = _hom_fit(_hom_data(outliers, _UNSCALED_OUTLIER), _hom_config(loss))
    assert result.recovery_actions == []  # not stratified, not chunked
    assert (
        result.device_info["adapter"] == "NLSQWrapper"
        and not result.device_info["fallback_occurred"]
    )
    assert all(c["xdata"] is not None for c in calls)  # the standard curve_fit solve
    return Run(np.asarray(result.parameters), calls, np.asarray(result.uncertainties))


def _run_hom_stratified(monkeypatch, loss, outliers):
    monkeypatch.setattr(wrapper_module, "STRATIFIED_LS_MIN_POINTS", 1)
    result, calls = _hom_fit(_hom_data(outliers), _hom_config(loss))
    assert result.recovery_actions == ["stratified_least_squares_method"]
    assert type(calls[0]["fun"]).__name__ == "StratifiedResidualFunctionJIT"
    return Run(np.asarray(result.parameters), calls, np.asarray(result.uncertainties))


def _run_hom_sequential(monkeypatch, loss, outliers):
    config = _hom_config(loss, stratification={"force_sequential_fallback": True})
    result, calls = _hom_fit(_hom_data(outliers), config)
    assert result.device_info["strategy"] == "sequential_per_angle"
    assert len(calls) == 3  # one solve per angle
    # Per-angle optima are combined, not one full-data solve: only a non-linear loss says so.
    assert ("sequential_combination_approximation" in result.nlsq_diagnostics) is (loss != "linear")
    return Run(
        np.asarray(result.parameters), calls, np.asarray(result.uncertainties), combined=True
    )


def _large_strategy_spy(monkeypatch, chunk_size: int | None):
    """Force the LARGE tier (``performance.strategy_override``) and record how it resolved."""
    from xpcsjax.optimization.nlsq import fallback_chain, recovery
    from xpcsjax.optimization.nlsq.chunked_gls import chunked_gls_strategy

    branches: list[str] = []

    def forced(**kwargs):
        strategy = chunked_gls_strategy(**kwargs)
        if chunk_size is None:
            return strategy  # below the 1M threshold: one in-memory solve
        return dataclasses.replace(
            strategy,
            size_threshold=10,
            chunked=dataclasses.replace(strategy.chunked, chunk_size=chunk_size),
        )

    real_large = wrapper_module.curve_fit_large

    def large(*args, **kwargs):
        branches.append(type(kwargs["strategy"].resolve(len(args[2]))).__name__)
        return real_large(*args, **kwargs)

    monkeypatch.setattr(fallback_chain, "chunked_gls_strategy", forced)
    monkeypatch.setattr(recovery, "chunked_gls_strategy", forced)
    monkeypatch.setattr(wrapper_module, "curve_fit_large", large)
    return branches


def _run_hom_large(monkeypatch, loss, outliers, *, chunked):
    branches = _large_strategy_spy(monkeypatch, 100 if chunked else None)
    config = _hom_config(loss, performance={"strategy_override": "large"})
    result, calls = _hom_fit(_hom_data(outliers, _UNSCALED_OUTLIER), config)
    assert branches
    if chunked:
        assert set(branches) == {"Chunked"} and len(calls) >= 2  # the loss reached each chunk
        (note,) = result.recovery_actions  # the approximation marker, nothing else
        assert note.startswith("chunked_gls_approximation")
    else:
        assert set(branches) == {"InMemory"} and len(calls) == 1
        assert "chunked_gls_approximation" not in result.nlsq_diagnostics
        assert result.recovery_actions == []
    return Run(
        np.asarray(result.parameters), calls, np.asarray(result.uncertainties), combined=chunked
    )


# two_component: 2% of the off-diagonal pixels moved by 5.0 (the data of ``routes._tc_data``)


def _tc_outliers(c2, seed=11, size=5.0):
    c2 = np.array(c2)
    rng = np.random.default_rng(seed)
    cells = np.argwhere(~np.broadcast_to(np.eye(c2.shape[1], dtype=bool), c2.shape))
    for angle, i, j in cells[rng.choice(len(cells), size=round(0.02 * c2.size), replace=False)]:
        c2[angle, i, j] += size
    return c2


def _tc_cfg_data(outliers: bool):
    from tests.optimization._heterodyne_fixtures import make_cfgmgr_and_data

    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    if outliers:
        data["c2_exp"] = _tc_outliers(data["c2_exp"])
    return cfg, data


def _tc_raw(cfg, loss, **nlsq_settings):
    raw = copy.deepcopy(cfg.config)
    raw["optimization"]["nlsq"].update({"loss": loss, **nlsq_settings})
    return raw


def _tc_public(result, calls, **kwargs):
    return Run(np.asarray(result.parameters), calls, np.asarray(result.uncertainties), **kwargs)


def _run_tc_engine(monkeypatch, loss, outliers):
    from xpcsjax.optimization.nlsq import fit_nlsq, heterodyne_engine_route

    cfg, data = _tc_cfg_data(outliers)
    engine: list = []
    real = heterodyne_engine_route.fit_two_component_via_engine

    def wrapped(*args, **kwargs):
        engine.append(real(*args, **kwargs))  # a decline raises: nothing is recorded
        return engine[-1]

    monkeypatch.setattr(heterodyne_engine_route, "fit_two_component_via_engine", wrapped)
    with record_nlsq_calls() as calls:
        result = fit_nlsq(data, ConfigManager(config_override=_tc_raw(cfg, loss)))
    assert len(engine) == 1, "the in-memory engine route did not produce the fit"
    assert calls and {c["loss"] for c in calls} == {loss}
    return _tc_public(result, calls)


def _run_tc_stratified(monkeypatch, loss, outliers):
    from xpcsjax.optimization.nlsq import fit_nlsq, heterodyne_stratified_ls

    cfg, data = _tc_cfg_data(outliers)
    raw = _tc_raw(cfg, loss)
    raw["optimization"]["stratification"] = {"enabled": True, "target_chunk_size": 150}
    from xpcsjax.optimization import nlsq as nlsq_pkg

    monkeypatch.setattr(nlsq_pkg, "_estimate_heterodyne_points", lambda *_a, **_k: 2_000_000)
    drivers: list = []
    real = heterodyne_stratified_ls.fit_heterodyne_stratified_least_squares

    def driver(**kwargs):
        drivers.append(kwargs["config"].loss)
        return real(**kwargs)

    monkeypatch.setattr(heterodyne_stratified_ls, "fit_heterodyne_stratified_least_squares", driver)
    with record_nlsq_calls() as calls:
        result = fit_nlsq(data, ConfigManager(config_override=raw))
    assert drivers == [loss], "the stratified least-squares driver did not run"
    assert calls and {c["loss"] for c in calls} == {loss}
    return _tc_public(result, calls)


def _run_tc_wrapper(monkeypatch, loss, outliers, *, tier, chunked=False):
    from tests.optimization import _heterodyne_fixtures as fixtures

    real_make = fixtures.make_cfgmgr_and_data

    def make(*args, **kwargs):
        cfg, data = real_make(*args, **kwargs)
        if outliers:
            data["c2_exp"] = _tc_outliers(data["c2_exp"])
        return cfg, data

    monkeypatch.setattr(fixtures, "make_cfgmgr_and_data", make)
    with record_nlsq_calls() as calls:
        run = routes._wrapper_route(monkeypatch, routes._tier(tier), loss, chunked=chunked)
    assert calls and {c["loss"] for c in calls} == {loss}
    assert {configured for _, configured in run.solves} == {loss}
    if tier == "LARGE":  # ``_wrapper_route`` asserted which branch the strategy resolved to
        assert run.large_kwargs
    result = run.result
    if tier == "LARGE":
        from xpcsjax.optimization.nlsq.chunked_gls import CHUNKED_GLS_KEY

        assert (CHUNKED_GLS_KEY in result.nlsq_diagnostics) is bool(chunked)
        assert not chunked or len(calls) >= 2  # the loss reached each chunk
    out = _tc_public(result, calls, combined=bool(chunked))
    # The wrapper solves [physics (14) | contrast, offset] (averaged mode); the public vector
    # leads with the scaling. The mapping is checked against the solver's own final vector.
    out.solver_parameters = np.concatenate([out.parameters[2:], out.parameters[:2]])
    if not chunked:
        np.testing.assert_allclose(out.solver_parameters, calls[-1]["result"]["x"], rtol=1e-6)
    return out


# layer 2: wrap the real ``HierarchicalOptimizer.fit`` and capture its objective and result


@contextmanager
def _capture_layer2():
    from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer

    captured: dict[str, Any] = {}
    real = HierarchicalOptimizer.fit

    def fit(self, loss_fn, grad_fn, p0, bounds, outer_iteration_callback=None):
        captured.update(loss_fn=loss_fn, grad_fn=grad_fn, p0=np.array(p0), bounds=bounds)
        out = real(self, loss_fn, grad_fn, p0, bounds, outer_iteration_callback)
        captured["x"] = np.array(out.x)
        return out

    HierarchicalOptimizer.fit = fit  # type: ignore[method-assign]
    try:
        yield captured
    finally:
        HierarchicalOptimizer.fit = real  # type: ignore[method-assign]


_OUTER = 1
# (physical, per-angle) iteration caps of the laminar layer: the defaults. One outer pass at
# these caps costs ~100 s a fit; smaller caps (20, 10) leave the ``cauchy`` objective 2.3e-3
# above its minimum, which is the layer's budget, not the loss.
_LAYER_ITERATIONS = (100, 50)


def _run_tc_layer2(monkeypatch, loss, outliers, *, regularized=False):
    from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as hsl

    data = routes._tc_data() if outliers else _noise_only_tc()
    gates: list = []
    real_gate = hsl.keeps_candidate

    def gate(candidate_cost, baseline_cost, tol, loss_name):
        kept = real_gate(candidate_cost, baseline_cost, tol, loss_name)
        gates.append((candidate_cost, baseline_cost, loss_name, kept))
        return kept

    monkeypatch.setattr(hsl, "keeps_candidate", gate)
    layers = {**routes._TC_LAYERS, "hierarchical_max_outer_iterations": _OUTER}
    if regularized:
        layers["regularization_mode"] = "adaptive"
    with record_nlsq_calls() as calls, _capture_layer2() as layer:
        result = routes._tc_fit(loss, model_c2_phi=data, **layers)
    assert "x" in layer, "layer 2 did not run"
    if outliers:  # the reference matrix: the layer must have supplied the kept parameters
        ((cand_cost, base_cost, gate_loss, kept),) = gates
        assert gate_loss == loss and np.isfinite(cand_cost) and np.isfinite(base_cost)
        assert result.nlsq_diagnostics["execute_layers_status"] in {
            "executed",
            "executed_not_converged",
        }
        assert kept, f"layer-2 candidate cost {cand_cost} rejected against baseline {base_cost}"
        np.testing.assert_allclose(
            result.parameters, np.clip(layer["x"], *layer["bounds"]), rtol=1e-12
        )
        return _tc_public(result, calls, layer2=layer)
    # Noise-only rule: sigma of the linear fit without layers (a layer fit has no covariance).
    sigma = routes._tc_fit("linear", model_c2_phi=data).uncertainties
    return Run(np.asarray(result.parameters), calls, np.asarray(sigma), layer2=layer)


def _noise_only_tc():
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component

    return make_synthetic_two_component(n_phi=3, n_t=20)


def _run_laminar_layer2(monkeypatch, loss, outliers, *, regularized=False):
    from tests.parity.test_laminar_execute_layers import _NAMES, _build_laminar_stratified_data
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.strategies import stratified_ls
    from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
        fit_with_stratified_least_squares,
    )

    strat, init, bounds, _ = _build_laminar_stratified_data()
    rng = np.random.default_rng(3)
    g2 = np.asarray(strat.g2_flat) + rng.normal(scale=routes._SIGMA, size=len(strat.g2_flat))
    if outliers:
        off_diagonal = np.flatnonzero(strat.t1_flat != strat.t2_flat)
        g2[rng.choice(off_diagonal, size=round(0.02 * g2.size), replace=False)] += 0.5
    strat.g2_flat = strat.g2 = g2
    strat.sigma = np.full_like(strat.sigma, routes._SIGMA)
    gates: list = []
    real_gate = stratified_ls.keeps_candidate

    def gate(candidate_cost, baseline_cost, tol, loss_name):
        kept = real_gate(candidate_cost, baseline_cost, tol, loss_name)
        gates.append((candidate_cost, baseline_cost, loss_name, kept))
        return kept

    monkeypatch.setattr(stratified_ls, "keeps_candidate", gate)
    # A weak penalty: the layer-2 gate judges the data cost only, so a strong penalty is rejected.
    regularization = (
        {"mode": "relative", "lambda": 1e-4, "auto_tune_lambda": False}
        if regularized
        else {"mode": "none"}
    )

    def fit(fit_loss, execute_layers):
        return fit_with_stratified_least_squares(
            strat,
            True,
            _NAMES,
            init,
            bounds,
            _LOG,
            target_chunk_size=2000,
            anti_degeneracy_config={
                "enable": True,
                "per_angle_mode": "individual",
                "execute_layers": execute_layers,
                "hierarchical": {
                    "enable": True,
                    "max_outer_iterations": _OUTER,
                    "physical_max_iterations": _LAYER_ITERATIONS[0],
                    "per_angle_max_iterations": _LAYER_ITERATIONS[1],
                },
                "regularization": regularization,
            },
            nlsq_config_dict={"max_iterations": 100, "loss": fit_loss},
            analysis_mode=AnalysisMode.LAMINAR_FLOW,
        )

    with record_nlsq_calls() as calls, _capture_layer2() as layer:
        popt, _, info = fit(loss, True)
    assert "x" in layer, "layer 2 did not run"
    assert {c["loss"] for c in calls} == {loss}
    if outliers:  # the reference matrix: the layer must have supplied the kept parameters
        ((cand_cost, base_cost, gate_loss, kept),) = gates
        assert gate_loss == loss and np.isfinite(cand_cost) and np.isfinite(base_cost)
        ad = info["anti_degeneracy"]
        assert ad["execute_layers_status"] in {"executed", "executed_not_converged"}, ad
        assert ad["execute_layers_kind"] == "L2_hierarchical" and kept
        np.testing.assert_allclose(popt, np.clip(layer["x"], *layer["bounds"]), rtol=1e-12)
        return Run(np.asarray(popt), calls, layer2=layer)
    # Noise-only rule: sigma of the linear fit without layers (a layer fit has no covariance).
    sigma = np.sqrt(np.abs(np.diag(fit("linear", False)[1])))
    return Run(np.asarray(popt), calls, sigma, layer2=layer)


ROUTES = {
    "homodyne_in_memory": _run_hom_in_memory,
    "homodyne_stratified": _run_hom_stratified,
    "homodyne_sequential": _run_hom_sequential,
    "homodyne_large_in_memory": lambda m, loss, o: _run_hom_large(m, loss, o, chunked=False),
    "homodyne_large_chunked": lambda m, loss, o: _run_hom_large(m, loss, o, chunked=True),
    "two_component_engine": _run_tc_engine,
    "two_component_stratified": _run_tc_stratified,
    "two_component_layer2": _run_tc_layer2,
    "two_component_wrapper_standard": lambda m, loss, o: _run_tc_wrapper(
        m, loss, o, tier="STANDARD"
    ),
    "two_component_wrapper_large": lambda m, loss, o: _run_tc_wrapper(m, loss, o, tier="LARGE"),
    "two_component_wrapper_large_chunked": lambda m, loss, o: _run_tc_wrapper(
        m, loss, o, tier="LARGE", chunked=True
    ),
}
LAYER2_REGULARIZED = {
    "homodyne_laminar_layer2_regularized": lambda m, loss, o: _run_laminar_layer2(
        m, loss, o, regularized=True
    ),
    "two_component_layer2_regularized": lambda m, loss, o: _run_tc_layer2(
        m, loss, o, regularized=True
    ),
}
ALL_ROUTES = {**ROUTES, **LAYER2_REGULARIZED}


# --- the checks --------------------------------------------------------------------------------


def _bounds_of(call):
    return call["bounds"]


def _report(route, loss, ours, reference, what):
    relative = (ours - reference) / reference
    print(
        f"REFERENCE-CHECK route={route} loss={loss} {what} ours={ours:.12g} "
        f"reference={reference:.12g} relative={relative:+.3e}"
    )
    return relative


def check_route(route, loss, run):
    """Compare a route's public parameters with the reference for ``loss``."""
    if run.layer2 is not None:
        layer = run.layer2
        objective, gradient = layer["loss_fn"], layer["grad_fn"]
        ours = objective(run.parameters)
        reference = scalar_reference_cost(objective, gradient, layer["p0"], layer["bounds"])
        relative = _report(route, loss, ours, reference, "layer2-objective")
        assert abs(relative) <= TOLERANCE, f"layer-2 objective off by {relative:+.3e}"
        if route.endswith("_regularized"):
            return  # the penalty is not expressible as a SciPy loss: the scalar objective decides
    if run.combined:
        # Independent fits combined: exempt from the SciPy comparison (the runner asserted that
        # the loss reached every sub-fit). SciPy cannot replay a sequential sub-fit either: 6 of
        # its 9 parameters are inert for one angle and its ``trf`` stalls (2000 evaluations).
        return
    call = run.calls[0]
    residual = _residual(call)
    solver = run.parameters if run.solver_parameters is None else run.solver_parameters
    assert solver.shape == np.shape(call["x0"]), "public vector does not map onto the solver's"
    ours = float(robust_cost(residual(jnp.asarray(solver)), loss))
    reference = scipy_reference_cost(residual, call["x0"], _bounds_of(call), loss)
    relative = _report(route, loss, ours, reference, "data-cost")
    assert abs(relative) <= TOLERANCE, f"{route} {loss}: relative {relative:+.3e} vs SciPy"
    # Sensitivity: plain least squares misses the reference by more than the bound, so a route
    # that ignored the loss could not pass the comparison above.
    plain = scipy_reference_cost(residual, call["x0"], _bounds_of(call), "linear", at=loss)
    gap = (plain - reference) / reference
    print(f"SEPARATION route={route} loss={loss} plain-least-squares gap={gap:+.3e}")
    assert gap > TOLERANCE, f"{route} {loss}: the fixture does not separate the loss ({gap:.2e})"


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("route", list(ALL_ROUTES))
def test_reference_matrix(monkeypatch, route, loss):
    check_route(route, loss, ALL_ROUTES[route](monkeypatch, loss, True))


def test_reference_subset(monkeypatch):
    """One route, one loss: the stratified homodyne fit reaches the SciPy reference."""
    check_route(
        "homodyne_stratified",
        "soft_l1",
        ROUTES["homodyne_stratified"](monkeypatch, "soft_l1", True),
    )


# --- LargeDatasetExecutor (strategies/executors.py) ----------------------------------------------
# ``get_executor`` / ``LargeDatasetExecutor`` are exported but no production code calls them
# (``fit_nlsq_jax`` reaches the LARGE tier through ``fallback_chain`` / ``recovery``, which the
# ``two_component_wrapper_large*`` and ``homodyne_large_*`` routes cover), so this is a direct call.


def _exponential(x, a, b):
    return a * jnp.exp(-b * x)


def _executor_data():
    x = np.arange(400) / 100.0
    rng = np.random.default_rng(0)
    y = 2.0 * np.exp(-1.3 * x) + 1e-3 * rng.normal(size=x.size)
    y[rng.choice(x.size, size=12, replace=False)] += 3.0  # beyond f_scale = 1
    return x, y


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("loss", LOSSES)
def test_large_dataset_executor_reaches_the_loss(monkeypatch, loss, chunked):
    from xpcsjax.optimization.nlsq.chunked_gls import CHUNKED_GLS_KEY, used_chunked_gls
    from xpcsjax.optimization.nlsq.strategies import executors

    seen: list[Any] = []
    real_large, real_strategy = executors.curve_fit_large, executors.chunked_gls_strategy

    def strategy(**kwargs):
        built = real_strategy(**kwargs)
        if not chunked:
            return built
        return dataclasses.replace(
            built, size_threshold=10, chunked=dataclasses.replace(built.chunked, chunk_size=100)
        )

    def large(*args, **kwargs):
        seen.append(kwargs["strategy"])
        return real_large(*args, **kwargs)

    monkeypatch.setattr(executors, "chunked_gls_strategy", strategy)
    monkeypatch.setattr(executors, "curve_fit_large", large)
    x, y = _executor_data()
    p0, bounds = np.array([1.0, 1.0]), (np.array([0.1, 0.1]), np.array([10.0, 10.0]))
    with record_nlsq_calls() as calls:
        result = executors.LargeDatasetExecutor().execute(
            _exponential, x, y, p0, bounds, loss, "jac", _LOG
        )
    (used,) = seen  # branch proof: one curve_fit_large call, resolved to the branch asked for
    assert used.chunked.options["loss"] == loss and used.in_memory.options["loss"] == loss
    assert used_chunked_gls(used, y.size) is chunked
    assert {c["loss"] for c in calls} == {loss}  # the loss reached every solve it made
    if chunked:
        assert len(calls) >= 2 and result.info[CHUNKED_GLS_KEY] is True  # combined: spy only
        return
    assert len(calls) == 1 and CHUNKED_GLS_KEY not in result.info
    residual = _residual(calls[0])
    ours = float(robust_cost(residual(jnp.asarray(result.popt)), loss))
    reference = scipy_reference_cost(residual, p0, bounds, loss)
    relative = _report("large_dataset_executor", loss, ours, reference, "data-cost")
    assert abs(relative) <= TOLERANCE
    plain = scipy_reference_cost(residual, p0, bounds, "linear", at=loss)
    assert (plain - reference) / reference > TOLERANCE  # the fixture separates the loss


_SIGMA_FROM = {"two_component_wrapper_large_chunked": "two_component_wrapper_large"}

# Combined fits are exempt from the reference comparison, and the 3-sigma rule fails on them for
# reasons that are not a loss bias (maintainer: see the Task-7 report for the numbers).
_COMBINED_NOISE_ONLY_XFAIL = {
    "homodyne_sequential": (
        "the linear sequential fit sits in a degenerate valley (D_offset 353-785 sigma off, by environment) while "
        "soft_l1 recovers the true parameters: the linear reference is the outlier, not soft_l1"
    ),
    "two_component_wrapper_large_chunked": (
        "chunk-combined soft_l1 and linear fits differ by 17 sigma of the in-memory fit in one "
        "weakly constrained parameter; the in-memory fits agree to 1e-6"
    ),
}
_NOISE_ONLY_ROUTES = [
    pytest.param(
        route,
        marks=pytest.mark.xfail(strict=True, reason=_COMBINED_NOISE_ONLY_XFAIL[route]),
    )
    if route in _COMBINED_NOISE_ONLY_XFAIL
    else route
    for route in ALL_ROUTES
]


@pytest.mark.parametrize("route", _NOISE_ONLY_ROUTES)
def test_noise_only_soft_l1_stays_within_noise_of_linear(monkeypatch, route):
    """Without outliers, ``soft_l1`` moves no parameter by more than 3 sigma of the linear fit."""
    # Chunk-combined fits have no covariance: take sigma from the same fit solved in memory
    # (first, so the chunk-forcing patches of the combined route are not yet installed).
    sigma_route = _SIGMA_FROM.get(route, route)
    sigma_run = (
        ALL_ROUTES[sigma_route](monkeypatch, "linear", False) if sigma_route != route else None
    )
    soft = ALL_ROUTES[route](monkeypatch, "soft_l1", False)
    linear = ALL_ROUTES[route](monkeypatch, "linear", False)
    sigma = np.asarray((sigma_run or linear).uncertainties)
    delta = np.abs(soft.parameters - linear.parameters)
    assert sigma.shape == delta.shape
    usable = np.isfinite(sigma) & (sigma > 0)
    assert usable.sum() >= delta.size // 2, "too few parameters have an uncertainty to compare"
    worst = float(np.max(delta[usable] / sigma[usable]))
    print(
        f"NOISE-ONLY route={route} max|d|/sigma={worst:.3e} usable={int(usable.sum())}/{delta.size}"
    )
    assert worst <= 3.0
