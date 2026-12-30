"""Reference check: each route minimizes the configured loss as far as SciPy does.

For every Stage-1 route and each of ``soft_l1`` / ``huber`` / ``cauchy`` / ``arctan``, the route's
public parameters are compared with ``scipy.optimize.least_squares(loss=...)`` started from the
same ``x0`` on the same residual and bounds (replayed from the spied nlsq call), by the robust
cost ``sum(rho(r))`` over the data rows. The two must agree within 1e-3 relative.

Routes that combine separate fits (sequential per-angle, LARGE resolved chunked) are exempt
from the full-data comparison and assert the loss reached every sub-fit. The sequential route's
returned per-angle fits are compared with SciPy one by one, each on its own one-angle problem at
the same 1e-3 bound (four of the nine parameters are inert for one angle and held at ``x0``).

Layer-2 routes assert the layer ran and supplied the kept parameters. Their reference objective
is built here, not taken from the layer: the spied baseline residual, ``robust_cost`` and the
per-angle-CV penalty rebuilt from the configured lambda. The layer's own loss closure must equal
it, the kept parameters must reach its bounded L-BFGS-B minimum within 1e-3, and plain-SSR
minimization of the same problem must miss that minimum by more than 1e-3 (so the cell can fail).
The laminar layer-2 cells (with and without the penalty) have no SciPy ``least_squares`` replay:
``trf`` does not converge on that 17-parameter degenerate-shear fixture (``status 0`` after 2000
evaluations), so their reference is the rebuilt scalar objective alone. The two_component
unregularized layer-2 cell is additionally compared with SciPy on the baseline residual.

``test_reference_subset`` (one route, one loss) runs in ``make verify``; the route by loss
matrix and the noise-only checks are ``HEAVY_NODES`` (``make test-heavy-serial``). The laminar
layer-2 cells are CPU-microarchitecture sensitive (see ``_LAMINAR_GATE``).
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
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
    # ``robust_cost`` and the SciPy reference both use the default f_scale = 1
    assert call["f_scale"] == 1.0, f"the replay assumes f_scale = 1, got {call['f_scale']}"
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
    # robust_cost is SciPy's cost definition (sum(rho), SciPy's ``cost`` is half of it), so the
    # reference does not rest on the production helper alone.
    solved = float(robust_cost(residual_fn(jnp.asarray(solution.x)), loss))
    assert solved == pytest.approx(2.0 * solution.cost, rel=1e-9)
    return solved if at is None else float(robust_cost(residual_fn(jnp.asarray(solution.x)), at))


def scalar_minimum(objective, gradient, p0, bounds, *, limit_ok=False) -> np.ndarray:
    """Minimizer of a scalar ``objective`` (bounded L-BFGS-B on scaled variables) from ``p0``.

    Asserts that L-BFGS-B stopped on its own ftol/gtol test (``success``), so an under-resolved
    reference cannot pass or fail a cell silently. ``limit_ok`` also accepts a stop at the iteration
    or evaluation limit (``status`` 1), for a caller that checks the returned point itself.
    """
    scale = np.maximum(np.abs(np.asarray(p0, dtype=np.float64)), 1e-3)
    lower, upper = (np.asarray(b, dtype=np.float64) for b in bounds)
    solution = minimize(
        lambda u: objective(u * scale),
        np.asarray(p0, dtype=np.float64) / scale,
        jac=lambda u: gradient(u * scale) * scale,
        bounds=list(zip(lower / scale, upper / scale, strict=True)),
        method="L-BFGS-B",
        # ftol/gtol far below the 1e-3 comparison (a relative objective change under 1e-13 per
        # step) yet reachable: 1e-15 / 1e-12 ran into maxiter on the noisy cauchy objectives.
        options={"maxiter": 20000, "maxfun": 200000, "ftol": 1e-13, "gtol": 1e-9},
    )
    assert solution.success or (limit_ok and solution.status == 1), (
        f"the L-BFGS-B reference did not converge: {solution.message}"
    )
    return solution.x * scale


def independent_objective(residual_fn, loss, penalty, n_phi):
    """``(value, gradient)`` of the layer-2 scalar objective, rebuilt from its definition.

    ``rho`` cost of the replayed baseline residual (plain sum of squares for ``linear``) times
    ``1 + penalty * (CV(contrast)^2 + CV(offset)^2)``, the per-angle-CV penalty of the
    ``individual`` layout ``[contrast(n_phi) | offset(n_phi) | physics]`` (``penalty`` = 0: none).
    For both layer-2 implementations the penalty is ``lambda * CV^2 * cost`` per group.
    """

    def objective(x):
        r = jnp.asarray(residual_fn(x))
        cost = jnp.sum(r**2) if loss == "linear" else robust_cost(r, loss)
        if penalty:
            contrast, offset = x[:n_phi], x[n_phi : 2 * n_phi]
            cv2 = lambda v: jnp.var(v) / jnp.mean(v) ** 2  # noqa: E731
            cost = cost * (1.0 + penalty * (cv2(contrast) + cv2(offset)))
        return cost

    value, gradient = jax.jit(objective), jax.jit(jax.grad(objective))
    return (
        lambda x: float(value(jnp.asarray(x))),
        lambda x: np.asarray(gradient(jnp.asarray(x)), dtype=np.float64),
    )


# --- the routes --------------------------------------------------------------------------------


@dataclass
class Run:
    """One route fit: its public parameters and uncertainties and the nlsq calls it made."""

    parameters: np.ndarray
    calls: list[dict[str, Any]]
    uncertainties: np.ndarray | None = None
    combined: bool = False  # fits of separate pieces: exempt from the SciPy comparison
    layer2: dict[str, Any] | None = None  # captured layer-2 objective, start and kept vector
    solver_parameters: np.ndarray | None = None  # the public vector in the solver's layout
    per_angle: list[dict[str, Any]] | None = None  # the sequential route's returned sub-fits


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
    returned: list[Any] = []
    real = wrapper_module.optimize_per_angle_sequential

    def sequential(*args, **kwargs):
        returned.append(real(*args, **kwargs))
        return returned[-1]

    monkeypatch.setattr(wrapper_module, "optimize_per_angle_sequential", sequential)
    config = _hom_config(loss, stratification={"force_sequential_fallback": True})
    result, calls = _hom_fit(_hom_data(outliers), config)
    assert result.device_info["strategy"] == "sequential_per_angle"
    assert len(calls) == 3 and len(returned) == 1  # one solve per angle, one sequential run
    # Per-angle optima are combined, not one full-data solve: only a non-linear loss says so.
    assert ("sequential_combination_approximation" in result.nlsq_diagnostics) is (loss != "linear")
    return Run(
        np.asarray(result.parameters),
        calls,
        np.asarray(result.uncertainties),
        combined=True,
        per_angle=list(returned[0].per_angle_results),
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
    # A real chunked solve needs identifiable chunks: on the default fixture every chunk is rank
    # deficient, all are dropped, and the fit returns its start (see ``routes.USABLE_CHUNKS``).
    setup: dict[str, Any] = dict(routes.USABLE_CHUNKS) if chunked else {}
    with record_nlsq_calls() as calls:
        run = routes._wrapper_route(monkeypatch, routes._tier(tier), loss, chunked=chunked, **setup)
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
    # The wrapper solves [varying physics | contrast, offset] (averaged mode); the public vector
    # leads with the scaling. The mapping is checked against the solver's own final vector.
    from xpcsjax.config.heterodyne_parameter_names import ALL_PARAM_NAMES

    held = {name for _, name in setup.get("fixed", ())}
    varying = [k for k, name in enumerate(ALL_PARAM_NAMES) if name not in held]
    out.solver_parameters = np.concatenate([out.parameters[2:][varying], out.parameters[:2]])
    assert out.solver_parameters.shape == np.shape(calls[-1]["x0"])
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
        captured.update(
            loss_fn=loss_fn, grad_fn=grad_fn, p0=np.array(p0), bounds=bounds, n_phi=self.n_phi
        )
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
# Two outer passes: with one, the ``cauchy`` cell ends 1.2e-3 above its minimum on jax 0.12.2, and
# more physical iterations make it worse (2.2e-3 at 200), since the scaling is frozen meanwhile. Two
# passes give 4.8e-4, three 2.9e-4.
_LAMINAR_OUTER = 2
_TC_PENALTY = (
    0.01  # two_component ``group_variance_lambda``: penalty = lambda * (CV_c^2 + CV_o^2) * cost
)
_LAMINAR_PENALTY = 1e-4  # laminar relative-mode lambda (weak: the keep-better gate sees data cost)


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
        layers["group_variance_lambda"] = _TC_PENALTY
    with record_nlsq_calls() as calls, _capture_layer2() as layer:
        result = routes._tc_fit(loss, model_c2_phi=data, **layers)
    assert "x" in layer, "layer 2 did not run"
    layer["penalty"] = _TC_PENALTY if regularized else 0.0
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
        {"mode": "relative", "lambda": _LAMINAR_PENALTY, "auto_tune_lambda": False}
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
                    "max_outer_iterations": _LAMINAR_OUTER,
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
    layer["penalty"] = _LAMINAR_PENALTY if regularized else 0.0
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
LAYER2_VARIANTS = {
    "homodyne_laminar_layer2": lambda m, loss, o: _run_laminar_layer2(m, loss, o),
    "homodyne_laminar_layer2_regularized": lambda m, loss, o: _run_laminar_layer2(
        m, loss, o, regularized=True
    ),
    "two_component_layer2_regularized": lambda m, loss, o: _run_tc_layer2(
        m, loss, o, regularized=True
    ),
}
ALL_ROUTES = {**ROUTES, **LAYER2_VARIANTS}


# --- the checks --------------------------------------------------------------------------------

# The laminar layer-2 cells are CPU-microarchitecture sensitive, like the repo's other strict
# numeric oracles (tests/parity/test_engine_heterodyne_fit_parity.py): L-BFGS-B on the non-convex
# ``cauchy`` objective stops at slightly different points per CPU/XLA build (the minimum moved by
# 4e-5 relative between two environments on this machine), and the measured margin of the laminar
# ``cauchy`` cell to the 1e-3 bound is only ~1e-4. They run locally and self-skip on CI unless
# ``XPCSJAX_RUN_ENGINE_PARITY=1`` (forced by ``make test-full-local``). The bound is not loosened.
_ON_CI = os.environ.get("CI", "").strip().lower() in {"true", "1", "yes", "on"} or bool(
    os.environ.get("GITHUB_ACTIONS") or os.environ.get("GITLAB_CI")
)
_LAMINAR_GATE = pytest.mark.skipif(
    _ON_CI and os.environ.get("XPCSJAX_RUN_ENGINE_PARITY") != "1",
    reason="laminar layer-2 reference cells are CPU-microarchitecture sensitive; set "
    "XPCSJAX_RUN_ENGINE_PARITY=1 to force-run them on CI",
)
_CPU_SENSITIVE = {"homodyne_laminar_layer2", "homodyne_laminar_layer2_regularized"}


def _gated(route):
    return pytest.param(route, marks=_LAMINAR_GATE) if route in _CPU_SENSITIVE else route


def _report(route, loss, ours, reference, what):
    relative = (ours - reference) / reference
    print(
        f"REFERENCE-CHECK route={route} loss={loss} {what} ours={ours:.12g} "
        f"reference={reference:.12g} relative={relative:+.3e}"
    )
    return relative


def _check_layer2(route, loss, run):
    """The kept layer-2 vector reaches the minimum of an independently rebuilt objective."""
    layer = run.layer2
    residual = _residual(run.calls[0])  # the baseline solve's residual: the layer's data term
    objective, gradient = independent_objective(residual, loss, layer["penalty"], layer["n_phi"])
    for x in (layer["p0"], run.parameters):  # the layer's own closure IS that objective
        np.testing.assert_allclose(layer["loss_fn"](x), objective(x), rtol=1e-9)
    reference = objective(scalar_minimum(objective, gradient, layer["p0"], layer["bounds"]))
    relative = _report(route, loss, objective(run.parameters), reference, "layer2-objective")
    assert abs(relative) <= TOLERANCE, f"{route} {loss}: layer-2 objective off by {relative:+.3e}"
    # Sensitivity: minimizing plain SSR (+ the same penalty) misses that minimum by more than the
    # bound, so a layer that ignored the loss could not pass.
    plain, plain_gradient = independent_objective(
        residual, "linear", layer["penalty"], layer["n_phi"]
    )
    # Plain SSR has a flat valley here: 10158 iterations on one CPU, over 20000 on CI runners. Its
    # exact minimum is not needed, only a point that beats our fit on plain SSR.
    plain_x = scalar_minimum(plain, plain_gradient, layer["p0"], layer["bounds"], limit_ok=True)
    assert plain(plain_x) < plain(run.parameters), f"{route} {loss}: plain-SSR solve stalled"
    gap = (objective(plain_x) - reference) / reference
    print(f"SEPARATION route={route} loss={loss} plain-SSR layer-2 gap={gap:+.3e}")
    assert gap > TOLERANCE, f"{route} {loss}: layer 2 does not separate the loss ({gap:.2e})"


def _check_sub_fits(route, loss, run):
    """Each returned sequential sub-fit reaches the SciPy minimum of its own one-angle problem.

    The combined vector is an approximation by design and is not compared. Of a sub-fit's nine
    parameters only five act on its angle (zero Jacobian column at ``x0`` for the other angles'
    contrast/offset); SciPy solves over the active columns with the inert ones held at ``x0``
    (with them free its ``trf`` does not converge in 2000 evaluations).
    """
    assert len(run.per_angle) == len(run.calls)
    for i, (call, fit) in enumerate(zip(run.calls, run.per_angle, strict=True)):
        assert fit["success"], f"{route} {loss}: sub-fit {i} failed"
        x = np.asarray(fit["parameters"], dtype=np.float64)
        np.testing.assert_array_equal(x, np.asarray(call["result"]["x"]))  # this call's solve
        residual = _residual(call)
        x0 = np.asarray(call["x0"], dtype=np.float64)
        jac = np.asarray(jax.jacfwd(lambda p, f=residual: jnp.asarray(f(p)))(jnp.asarray(x0)))
        active = np.flatnonzero(np.any(jac != 0.0, axis=0))
        assert 0 < active.size < x0.size, f"sub-fit {i}: {active.size} active columns"

        def held(z, x0=x0, active=active):
            return jnp.asarray(x0).at[active].set(z)

        # The inert columns are inert at the fit too: resetting them leaves its residual unchanged.
        np.testing.assert_allclose(
            residual(held(jnp.asarray(x[active]))), residual(jnp.asarray(x)), rtol=1e-12, atol=0
        )
        sub = lambda z, f=residual, h=held: f(h(z))  # noqa: E731
        bounds = tuple(np.asarray(b, dtype=np.float64)[active] for b in call["bounds"])
        ours = float(robust_cost(residual(jnp.asarray(x)), loss))
        reference = scipy_reference_cost(sub, x0[active], bounds, loss)
        relative = _report(route, loss, ours, reference, f"sub-fit-{i}-data-cost")
        assert abs(relative) <= TOLERANCE, f"{route} {loss} sub-fit {i}: {relative:+.3e} vs SciPy"
        plain = scipy_reference_cost(sub, x0[active], bounds, "linear", at=loss)
        gap = (plain - reference) / reference
        print(
            f"SEPARATION route={route} loss={loss} sub-fit {i} plain-least-squares gap={gap:+.3e}"
        )
        assert gap > TOLERANCE, f"{route} {loss} sub-fit {i}: no loss separation ({gap:.2e})"


def check_route(route, loss, run):
    """Compare a route's public parameters with the reference for ``loss``."""
    if run.layer2 is not None:
        _check_layer2(route, loss, run)
        if route != "two_component_layer2":
            # A penalty or an unconvergeable SciPy replay: the rebuilt objective decides. For the
            # unregularized laminar cell (soft_l1) SciPy ``trf`` with ftol/xtol 1e-12 ended with
            # status 0 in all three settings tried (max_nfev 2000 and 20000 with x_scale "jac",
            # 20000 with x_scale 1.0), and our cost was lower than SciPy's best by 8.5e-4 to
            # 9.8e-4. A SciPy comparison would rest on the weaker solve, so the L-BFGS-B minimum
            # of the rebuilt objective, required to converge, is the reference.
            return
    if run.per_angle is not None:
        _check_sub_fits(route, loss, run)
        return
    if run.combined:
        # Chunk optima combined: exempt from the full-data SciPy comparison (the runner asserted
        # that the loss reached every chunk solve).
        return
    call = run.calls[0]
    residual = _residual(call)
    solver = run.parameters if run.solver_parameters is None else run.solver_parameters
    assert solver.shape == np.shape(call["x0"]), "public vector does not map onto the solver's"
    ours = float(robust_cost(residual(jnp.asarray(solver)), loss))
    reference = scipy_reference_cost(residual, call["x0"], call["bounds"], loss)
    relative = _report(route, loss, ours, reference, "data-cost")
    assert abs(relative) <= TOLERANCE, f"{route} {loss}: relative {relative:+.3e} vs SciPy"
    # Sensitivity: plain least squares misses the reference by more than the bound, so a route
    # that ignored the loss could not pass the comparison above.
    plain = scipy_reference_cost(residual, call["x0"], call["bounds"], "linear", at=loss)
    gap = (plain - reference) / reference
    print(f"SEPARATION route={route} loss={loss} plain-least-squares gap={gap:+.3e}")
    assert gap > TOLERANCE, f"{route} {loss}: the fixture does not separate the loss ({gap:.2e})"


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("route", [_gated(r) for r in ALL_ROUTES])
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


# Strict xfail: the sequential per-angle fit puts the t1 == t2 diagonal pixels into every sub-fit
# (measured on this fixture: the residual vector of each sub-fit has exactly those 10 of 100
# entries at |r| ~ 1.3e3, the other 90 at |r| <= 3.5; ``data_mask`` is None). The "noise-only"
# premise therefore does not hold for this route: the data carry 10 gross outliers per angle, so
# the robust loss legitimately moves the fit away from plain least squares, and it moves it TO the
# generating parameters: soft_l1 D0 = 7998 (truth 8000), alpha = -1.2001 (-1.2), contrasts/offsets
# within 3e-4 of truth, while the unchanged ``linear`` sequential fit sits at D0 = 13143 (+64%),
# alpha = -1.081 (+10%), contrast 0.346/0.334/0.345 (+11..15%). That is a defect of the
# ``linear`` sequential route (diagonal not excluded; the stratified paths zero it), not a loss
# bias; soft_l1 recovering the truth is asserted below. D_offset is unidentified here by every
# route (truth 50; soft_l1 1992, linear 28866, in-memory fits 1e5 = the bound). ``linear``'s
# reported sigma for D_offset (34) hides that, giving 353-785 sigma depending on the environment.
_NOISE_ONLY_XFAIL = {
    "homodyne_sequential": (
        "pre-existing: the linear sequential fit is dragged by 10 diagonal pixels per angle "
        "(|r| ~ 1.3e3 vs <= 3.5) that soft_l1 down-weights; see the comment above for numbers"
    ),
}
_NOISE_ONLY_ROUTES = [
    pytest.param(
        route,
        marks=pytest.mark.xfail(
            strict=True, raises=AssertionError, reason=_NOISE_ONLY_XFAIL[route]
        ),
    )
    if route in _NOISE_ONLY_XFAIL
    else route
    for route in ALL_ROUTES
]


def _noise_yardstick(soft, linear):
    """``(|soft - linear|, sigma)`` per parameter, the yardstick being the linear fit's.

    A chunk-combined fit (``solver_parameters`` set, ``combined``) has no covariance, and the
    in-memory fit's sigma is the wrong yardstick for it: its solution is a precision-weighted
    combination of one-angle chunk optima (``routes.USABLE_CHUNKS``), which scatter by far more
    than the in-memory sigma. Its yardstick is the standard deviation of the chunk optima of the
    linear fit.
    """
    if linear.combined and linear.solver_parameters is not None:
        chunk_optima = np.array([np.asarray(c["result"]["x"]) for c in linear.calls])
        assert chunk_optima.shape[0] >= 3, "need >= 3 chunks for a spread"
        return (
            np.abs(soft.solver_parameters - linear.solver_parameters),
            chunk_optima.std(axis=0, ddof=1),
        )
    return np.abs(soft.parameters - linear.parameters), np.asarray(linear.uncertainties)


@pytest.mark.parametrize("route", _NOISE_ONLY_ROUTES)
def test_noise_only_soft_l1_stays_within_noise_of_linear(monkeypatch, route):
    """Without outliers, ``soft_l1`` moves no parameter by more than 3 sigma of the linear fit."""
    soft = ALL_ROUTES[route](monkeypatch, "soft_l1", False)
    linear = ALL_ROUTES[route](monkeypatch, "linear", False)
    delta, sigma = _noise_yardstick(soft, linear)
    assert sigma.shape == delta.shape
    usable = np.isfinite(sigma) & (sigma > 0)
    assert usable.sum() >= delta.size // 2, "too few parameters have an uncertainty to compare"
    worst = float(np.max(delta[usable] / sigma[usable]))
    print(
        f"NOISE-ONLY route={route} max|d|/sigma={worst:.3e} usable={int(usable.sum())}/{delta.size}"
    )
    assert worst <= 3.0


def test_sequential_soft_l1_recovers_the_generating_parameters(monkeypatch):
    """The robust sequential fit is at the truth that the linear one misses (see the xfail above).

    Layout ``[contrast x3 | offset x3 | D0, alpha, D_offset]``; ``D_offset`` is unidentified on
    this fixture by every route and is not compared.
    """
    soft = _run_hom_sequential(monkeypatch, "soft_l1", False)
    truth = np.array(
        [base.CONTRAST] * 3
        + [base.OFFSET] * 3
        + [base.TRUE_PHYSICAL_STATIC["D0"], base.TRUE_PHYSICAL_STATIC["alpha"]]
    )
    miss = np.abs(soft.parameters[:8] - truth) / np.asarray(soft.uncertainties)[:8]
    print(f"SEQUENTIAL-TRUTH max|p - truth|/sigma = {miss.max():.3e}")
    assert np.all(miss <= 3.0)
