"""Stratified least-squares paths minimize the configured ``optimization.nlsq.loss``.

Homodyne (``strategies/stratified_ls.py``) and ``two_component``
(``heterodyne_stratified_ls.py``) are driven here on small synthetic data with 2% outliers.
The homodyne route is reached by lowering ``wrapper.STRATIFIED_LS_MIN_POINTS``; ``two_component``
by the ``_estimate_heterodyne_points`` seam.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from tests.optimization._loss_spy import record_nlsq_loss
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax

# The synthetic fits converge to a noise floor; nlsq's stability guard says so.
pytestmark = pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian")

ROBUST_LOSSES = ["soft_l1", "huber", "cauchy", "arctan"]
_LOG = logging.getLogger("test_unified_loss_routes")


# --- homodyne: the stratified route through ``fit_nlsq_jax`` ---------------------------------


def _outlier_data(mode: str, n_phi: int = 3, fraction: float = 0.02, size: float = 0.05):
    """The shared synthetic data with ``fraction`` of the off-diagonal pixels moved by ``size``."""
    data = base._synthetic_data(mode, n_t=10, n_phi=n_phi)
    rng = np.random.default_rng(7)
    g2 = np.array(data["g2"])
    off_diagonal = np.argwhere(~np.eye(g2.shape[1], dtype=bool))
    n_bad = max(1, round(fraction * g2.size))
    for flat in rng.choice(g2.shape[0] * off_diagonal.shape[0], size=n_bad, replace=False):
        angle, cell = divmod(int(flat), off_diagonal.shape[0])
        g2[angle, off_diagonal[cell, 0], off_diagonal[cell, 1]] += size
    data["g2"] = g2
    return data


def _homodyne_config(mode: str, loss: str | None) -> ConfigManager:
    nlsq: dict = {}
    if loss is not None:
        nlsq["loss"] = loss
    top = {
        "optimization": {
            "max_iterations": 60,
            "stratification": {"enabled": True, "target_chunk_size": 200},
            "nlsq": nlsq,
        }
    }
    return ConfigManager(config_override=base._config(mode, extra_top=top))


def _route_fit(monkeypatch, mode: str, loss: str | None):
    """One fit forced onto the stratified least-squares route, with the solve trace."""
    monkeypatch.setattr(wrapper_module, "STRATIFIED_LS_MIN_POINTS", 1)
    with record_nlsq_loss() as losses:
        result = fit_nlsq_jax(_outlier_data(mode), _homodyne_config(mode, loss), use_adapter=False)
    assert result.recovery_actions == ["stratified_least_squares_method"]
    assert losses, "the stratified route ran no nlsq solve"
    return result, losses


@pytest.mark.parametrize("loss", ROBUST_LOSSES)
@pytest.mark.parametrize("mode", ["static_isotropic", "laminar_flow"])
def test_homodyne_stratified_solves_carry_the_configured_loss(monkeypatch, mode, loss):
    _, losses = _route_fit(monkeypatch, mode, loss)
    assert set(losses) == {loss}


@pytest.mark.parametrize("mode", ["static_isotropic", "laminar_flow"])
def test_homodyne_stratified_default_loss_is_soft_l1(monkeypatch, mode):
    _, losses = _route_fit(monkeypatch, mode, None)
    assert set(losses) == {"soft_l1"}


# Parameters of the ``linear`` fit, captured once on 8a6536e (the solver ignored the loss there).
_LINEAR_PARAMETERS = {
    "static_isotropic": [
        0.29889880280887066,
        0.29911422149678557,
        0.30506935727564033,
        0.8019940779982252,
        0.802953695557796,
        0.8003265869980365,
        8084.126513753718,
        -1.1994277823827262,
        52458.48333955097,
    ],
    "laminar_flow": [
        0.2988204962529913,
        0.2988204962529913,
        0.2988204962529913,
        0.8040967026271562,
        0.8040967026271562,
        0.8040967026271562,
        8209.48601466626,
        -1.1976870108849293,
        74598.09420678849,
        1.000000044177634e-06,
        -1.5373365420031824,
        0.003232439636518935,
        -9.999999999999998,
    ],
}


def _fresh_process_parameters(call: str) -> list[float]:
    """Evaluate ``call`` (a ``t.``-qualified expression) in a fresh interpreter; return the list.

    The degenerate fixtures sit in a fragile basin: under pytest the ini ``filterwarnings``
    entry for ``nlsq`` imports nlsq (and so jax) before ``xpcsjax`` sets its XLA environment,
    and the fit then lands elsewhere (base 8a6536e does too: sequential parameters 20% away).
    The literals below were recorded from base in a fresh interpreter, which imports
    ``xpcsjax`` first as every user does, so the comparison runs the same way.
    """
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    code = (
        "import json, xpcsjax\n"  # xpcsjax first: it sets the JAX environment
        "from tests.optimization import test_unified_loss_routes as t\n"
        f"print('PARAMS', json.dumps({call}))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]),
        },
        capture_output=True,
        text=True,
        timeout=900,
        check=True,
    )
    (line,) = [ln for ln in done.stdout.splitlines() if ln.startswith("PARAMS ")]
    return json.loads(line.removeprefix("PARAMS "))


def _linear_stratified_parameters(mode: str) -> list[float]:
    wrapper_module.STRATIFIED_LS_MIN_POINTS = 1  # fresh interpreter only
    result = fit_nlsq_jax(_outlier_data(mode), _homodyne_config(mode, "linear"), use_adapter=False)
    assert result.recovery_actions == ["stratified_least_squares_method"]
    return np.asarray(result.parameters).tolist()


@pytest.mark.parametrize("mode", ["static_isotropic", "laminar_flow"])
def test_homodyne_stratified_linear_loss_keeps_the_pre_change_fit(monkeypatch, mode):
    _, losses = _route_fit(monkeypatch, mode, "linear")
    assert set(losses) == {"linear"}
    parameters = _fresh_process_parameters(f"t._linear_stratified_parameters({mode!r})")
    np.testing.assert_allclose(parameters, _LINEAR_PARAMETERS[mode], rtol=1e-6)


# --- homodyne: direct strategy calls ---------------------------------------------------------

_SIGMA = 0.01


def _direct(
    loss: str | None,
    *,
    execute_layers: bool = False,
    per_angle_mode: str = "individual",
    outlier: float = 0.5,
    extra: dict | None = None,
):
    """``fit_with_stratified_least_squares`` on the 5-angle laminar fixture plus noise and outliers.

    Residuals are in units of ``_SIGMA``: the noise is ~1 and 2% of the rows sit ``outlier`` away.
    """
    from tests.parity.test_laminar_execute_layers import _NAMES, _build_laminar_stratified_data
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
        fit_with_stratified_least_squares,
    )

    strat, init, bounds, _ = _build_laminar_stratified_data()
    rng = np.random.default_rng(3)
    g2 = np.asarray(strat.g2_flat) + rng.normal(scale=_SIGMA, size=len(strat.g2_flat))
    off_diagonal = np.flatnonzero(strat.t1_flat != strat.t2_flat)
    g2[rng.choice(off_diagonal, size=round(0.02 * g2.size), replace=False)] += outlier
    strat.g2_flat = strat.g2 = g2
    strat.sigma = np.full_like(strat.sigma, _SIGMA)
    settings: dict = {"max_iterations": 100, **(extra or {})}
    if loss is not None:
        settings["loss"] = loss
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
            "per_angle_mode": per_angle_mode,
            "execute_layers": execute_layers,
            "hierarchical": {"enable": True, "max_outer_iterations": 2},
            "regularization": {"mode": "none"},
        },
        nlsq_config_dict=settings,
        analysis_mode=AnalysisMode.LAMINAR_FLOW,
    )


@pytest.mark.parametrize("loss", ROBUST_LOSSES)
def test_homodyne_stratified_covariance_uses_the_configured_loss(monkeypatch, loss):
    from xpcsjax.optimization.nlsq.covariance import gauss_newton_covariance as real
    from xpcsjax.optimization.nlsq.strategies import stratified_ls

    calls: list = []

    def spy(f, J, **kwargs):
        pcov = real(f, J, **kwargs)
        calls.append((np.array(f), np.array(J), kwargs, pcov))
        return pcov

    monkeypatch.setattr(stratified_ls, "gauss_newton_covariance", spy)
    _, pcov, info = _direct(loss)
    _, pcov_linear, _ = _direct("linear")

    assert len(calls) == 2
    f, J, kwargs, _ = calls[0]
    assert kwargs["loss"] == loss and calls[1][2]["loss"] == "linear"
    np.testing.assert_allclose(pcov, real(f, J, **kwargs), rtol=1e-12)
    assert not np.allclose(pcov, pcov_linear, rtol=1e-3)
    assert info["covariance_is_placeholder"] is False


def test_homodyne_covariance_adds_no_dense_copy_of_the_jacobian(monkeypatch):
    import tracemalloc

    from xpcsjax.optimization.nlsq import covariance
    from xpcsjax.optimization.nlsq.covariance import gauss_newton_covariance

    # Row blocks of a small fraction of J, as 100 000 rows are of a 1M-row fit.
    monkeypatch.setattr(covariance, "_QR_BLOCK_ROWS", 20_000)
    rng = np.random.default_rng(0)
    n, p = 200_000, 50  # per-row temporaries are small against J; a scaled copy of J is not
    J = rng.normal(size=(n, p))
    f = rng.normal(size=n) * 3.0
    dense = J.nbytes
    tracemalloc.start()
    gauss_newton_covariance(f, J, n_valid=n, n_params=p, loss="soft_l1")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 0.5 * dense, f"peak {peak / dense:.2f} x the Jacobian"


def test_homodyne_stratified_layer2_candidate_is_judged_by_the_loss(monkeypatch):
    """A layer-2 candidate with a higher loss cost but a lower sum of squares is rejected."""
    from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer
    from xpcsjax.optimization.nlsq.strategies import stratified_ls

    soft_popt, _, soft_info = _direct("soft_l1")
    lin_popt, _, lin_info = _direct("linear")
    # The outliers pull the sum-of-squares minimum away from the robust one.
    assert lin_info["final_cost"] < soft_info["final_cost"]

    layer_calls: list = []

    def candidate(self, **kwargs):
        layer_calls.append(kwargs["p0"])
        return SimpleNamespace(x=lin_popt, n_outer_iterations=1, success=True)

    gates: list = []
    real_gate = stratified_ls.keeps_candidate

    def gate(candidate_cost, baseline_cost, tol, loss):
        gates.append((candidate_cost, baseline_cost, loss))
        return real_gate(candidate_cost, baseline_cost, tol, loss)

    monkeypatch.setattr(HierarchicalOptimizer, "fit", candidate)
    monkeypatch.setattr(stratified_ls, "keeps_candidate", gate)
    popt, _, info = _direct("soft_l1", execute_layers=True)

    assert len(layer_calls) == 1, "layer 2 did not produce the candidate"
    ((cand_cost, base_cost, loss),) = gates
    assert loss == "soft_l1" and cand_cost > base_cost * (1.0 + 1e-3)
    assert info["anti_degeneracy"]["execute_layers_status"] == "attempted_but_rejected"
    np.testing.assert_allclose(popt, soft_popt, rtol=1e-12)


@contextmanager
def _alter_native_results(alter):
    """Let ``alter(result, call_index)`` edit each ``least_squares`` result (spy included)."""
    from nlsq.core.least_squares import LeastSquares

    inner = LeastSquares.least_squares
    calls = [0]

    def wrapped(self, *args, **kwargs):
        result = inner(self, *args, **kwargs)
        alter(result, calls[0])
        calls[0] += 1
        return result

    LeastSquares.least_squares = wrapped
    try:
        yield
    finally:
        LeastSquares.least_squares = inner


def test_homodyne_stratified_polish_restart_carries_the_loss():
    def stop_early(result, call):
        if call == 0:
            result["status"] = 3  # a small-step stop: the polish restarts from it

    with record_nlsq_loss() as losses, _alter_native_results(stop_early):
        _direct("cauchy")
    assert len(losses) >= 2 and set(losses) == {"cauchy"}


def _overflowed_cost(result, call):
    result["cost"] = float("inf")  # finite parameters, success flag set, cost overflowed
    result["status"] = 1


@pytest.mark.parametrize("loss", ROBUST_LOSSES)
def test_homodyne_stratified_non_finite_native_cost_is_a_failed_result(loss):
    with _alter_native_results(_overflowed_cost):
        popt, _, info = _direct(loss)
    assert np.all(np.isfinite(popt))
    assert info["success"] is False and "Non-finite native solve" in info["message"]


def test_homodyne_stratified_linear_loss_ignores_the_native_cost_validation():
    _, _, plain = _direct("linear")
    with _alter_native_results(_overflowed_cost):
        _, _, info = _direct("linear")
    assert info["success"] == plain["success"]
    assert info["message"] == plain["message"]


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy"])
def test_homodyne_stratified_1e155_outlier_is_a_failed_result(loss):
    """nlsq squares the residual before the loss, so a 1e155 outlier overflows its native cost."""
    popt, _, info = _direct(loss, outlier=1e155)
    assert info["success"] is False
    assert np.all(np.isfinite(popt))


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
@pytest.mark.parametrize(
    "order", ["finite_incumbent", "nan_incumbent", "nan_challenger", "both_nan"]
)
def test_keeps_candidate_ranks_a_non_finite_cost_last_under_a_robust_loss(loss, order):
    from xpcsjax.optimization.nlsq.robust_loss import keeps_candidate

    nan = float("nan")
    tol = 1e-3
    assert keeps_candidate(1.0, 1.0, tol, loss)  # equal
    assert keeps_candidate(1.0 + 0.5 * tol, 1.0, tol, loss)  # within the tolerance
    assert not keeps_candidate(1.0 + 2 * tol, 1.0, tol, loss)  # worse
    robust = loss != "linear"
    if order == "nan_incumbent":
        # linear keeps today's gate, which cannot beat a NaN incumbent; a robust loss can.
        assert keeps_candidate(1.0, nan, tol, loss) is robust
    elif order == "nan_challenger":
        assert not keeps_candidate(nan, 1.0, tol, loss)
        assert not keeps_candidate(float("inf"), 1.0, tol, loss)
    elif order == "both_nan":
        assert not keeps_candidate(nan, nan, tol, loss)
    else:
        assert keeps_candidate(0.5, 1.0, tol, loss)


# --- two_component: the stratified least-squares driver --------------------------------------


def _tc_data(outlier: float = 5.0):
    """Synthetic two_component data with 2% of the off-diagonal pixels moved by ``outlier``."""
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component

    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    c2 = np.array(c2)
    rng = np.random.default_rng(11)
    cells = np.argwhere(~np.broadcast_to(np.eye(c2.shape[1], dtype=bool), c2.shape))
    for angle, i, j in cells[rng.choice(len(cells), size=round(0.02 * c2.size), replace=False)]:
        c2[angle, i, j] += outlier
    return model, c2, phi


def _tc_fit(loss: str, *, model_c2_phi=None, **settings):
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.heterodyne_stratified_ls import (
        fit_heterodyne_stratified_least_squares,
    )

    model, c2, phi = model_c2_phi or _tc_data()
    config = NLSQConfig.from_dict(
        {"analysis_mode": "two_component", "per_angle_mode": "individual", "loss": loss, **settings}
    )
    return fit_heterodyne_stratified_least_squares(
        model=model, c2=c2, phi=phi, config=config, weights=None, shuffle=False
    )


_TC_LAYERS = {
    "execute_layers": True,
    "enable_hierarchical": True,
    "hierarchical_max_outer_iterations": 2,
}


@pytest.mark.parametrize("loss", ROBUST_LOSSES)
def test_two_component_stratified_solves_carry_the_configured_loss(loss):
    # L3-only layer: its re-solve is a second native solve on the same loss.
    layers = {"execute_layers": True, "regularization_mode": "adaptive"}
    with record_nlsq_loss() as losses:
        result = _tc_fit(loss, **layers)
    assert len(losses) >= 2 and set(losses) == {loss}
    assert result.nlsq_diagnostics["execute_layers_status"] in {
        "executed",
        "executed_not_converged",
        "attempted_but_rejected",
    }


def _two_component_route(monkeypatch, loss: str):
    import copy

    from tests.optimization._heterodyne_fixtures import make_cfgmgr_and_data
    from xpcsjax.optimization import nlsq as nlsq_pkg
    from xpcsjax.optimization.nlsq import fit_nlsq, heterodyne_stratified_ls

    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    raw = copy.deepcopy(cfg.config)
    raw["optimization"]["nlsq"]["loss"] = loss
    raw["optimization"]["stratification"] = {"enabled": True, "target_chunk_size": 150}
    monkeypatch.setattr(nlsq_pkg, "_estimate_heterodyne_points", lambda *_a, **_k: 2_000_000)
    drivers: list = []
    real = heterodyne_stratified_ls.fit_heterodyne_stratified_least_squares

    def driver(**kwargs):
        drivers.append(kwargs["config"].loss)
        return real(**kwargs)

    monkeypatch.setattr(heterodyne_stratified_ls, "fit_heterodyne_stratified_least_squares", driver)
    with record_nlsq_loss() as losses:
        result = fit_nlsq(data, ConfigManager(config_override=raw))
    assert drivers == [loss], "the stratified least-squares driver did not run"
    return result, losses


@pytest.mark.parametrize("loss", ["linear", *ROBUST_LOSSES])
def test_two_component_route_carries_the_configured_loss(monkeypatch, loss):
    _, losses = _two_component_route(monkeypatch, loss)
    assert losses and set(losses) == {loss}


# Parameters of the ``linear`` route fit, captured once on 8a6536e.
_TC_LINEAR_PARAMETERS = [
    0.2996117783136077,
    1.000278776190212,
    19461.881220927,
    0.010366290837104688,
    -9999.997177777335,
    20425.34722714795,
    -0.008345889902234881,
    -9999.998323376145,
    1001.0328003555492,
    0.9996354272873195,
    -2.15038037554511,
    0.41047023516247894,
    0.023761258230562667,
    0.17861219476810947,
    0.09221993902967468,
    0.001428871180616873,
]


def test_two_component_route_linear_loss_keeps_the_pre_change_fit(monkeypatch):
    result, losses = _two_component_route(monkeypatch, "linear")
    assert set(losses) == {"linear"}
    np.testing.assert_allclose(result.parameters, _TC_LINEAR_PARAMETERS, rtol=1e-6)


def _runner_returning_the_start(*, p0_start, **_kwargs):
    return {"popt": np.array(p0_start, dtype=np.float64), "n_outer": 1, "success": True}


@pytest.mark.parametrize("loss", ROBUST_LOSSES)
def test_two_component_layer_covariance_uses_the_configured_loss(monkeypatch, loss):
    from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as hsl

    monkeypatch.setattr(hsl, "_run_hierarchical_layers", _runner_returning_the_start)
    calls: list = []
    real = hsl.gauss_newton_covariance

    def spy(f, J, **kwargs):
        pcov = real(f, J, **kwargs)
        calls.append((np.array(f), np.array(J), kwargs, pcov))
        return pcov

    monkeypatch.setattr(hsl, "gauss_newton_covariance", spy)
    data = _tc_data()
    result = _tc_fit(loss, model_c2_phi=data, **_TC_LAYERS)
    linear = _tc_fit("linear", model_c2_phi=data, **_TC_LAYERS)

    assert result.nlsq_diagnostics["execute_layers_status"] == "executed"
    assert [c[2]["loss"] for c in calls] == [loss, "linear"]
    f, J, kwargs, pcov = calls[0]
    np.testing.assert_allclose(np.asarray(result.covariance), pcov, rtol=1e-12)
    np.testing.assert_allclose(pcov, real(f, J, **kwargs), rtol=1e-12)
    assert not np.allclose(pcov, calls[1][3], rtol=1e-3, equal_nan=True)
    assert linear.nlsq_diagnostics["execute_layers_status"] == "executed"


def test_two_component_layer2_objective_is_the_configured_loss(monkeypatch):
    """The layer-2 scalar objective is the loss cost over the data rows (no penalty rows)."""
    from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as hsl
    from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer
    from xpcsjax.optimization.nlsq.robust_loss import robust_cost

    captured: dict = {}

    def fit(self, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(x=kwargs["p0"], n_outer_iterations=1, success=True)

    monkeypatch.setattr(HierarchicalOptimizer, "fit", fit)
    residuals: list = []
    real = hsl.gauss_newton_covariance

    def spy(f, J, **kwargs):
        residuals.append(np.array(f))
        return real(f, J, **kwargs)

    monkeypatch.setattr(hsl, "gauss_newton_covariance", spy)
    _tc_fit("cauchy", **_TC_LAYERS)

    r = residuals[0]  # data residual at the accepted layer-2 point == the start point
    objective = captured["loss_fn"](captured["p0"])
    assert objective == pytest.approx(float(robust_cost(r, "cauchy")), rel=1e-9)
    assert objective != pytest.approx(float(np.sum(r**2)), rel=1e-3)


def test_two_component_layer2_candidate_is_judged_by_the_loss(monkeypatch):
    """A layer-2 candidate with a higher loss cost but a lower sum of squares is rejected."""
    from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as hsl

    data = _tc_data()
    robust = _tc_fit("soft_l1", model_c2_phi=data, per_angle_mode="individual")
    linear = _tc_fit("linear", model_c2_phi=data, per_angle_mode="individual")
    assert linear.chi_squared < robust.chi_squared  # outliers pull the SSR minimum away

    def runner(*, p0_start, **_kwargs):
        return {"popt": np.array(linear.parameters), "n_outer": 1, "success": True}

    gates: list = []
    real_gate = hsl.keeps_candidate

    def gate(candidate_cost, baseline_cost, tol, loss):
        gates.append((candidate_cost, baseline_cost, loss))
        return real_gate(candidate_cost, baseline_cost, tol, loss)

    monkeypatch.setattr(hsl, "_run_hierarchical_layers", runner)
    monkeypatch.setattr(hsl, "keeps_candidate", gate)
    result = _tc_fit("soft_l1", model_c2_phi=data, **_TC_LAYERS)

    ((cand_cost, base_cost, loss),) = gates
    assert loss == "soft_l1" and cand_cost > base_cost * (1.0 + 1e-3)
    assert result.nlsq_diagnostics["execute_layers_status"] == "attempted_but_rejected"
    np.testing.assert_allclose(result.parameters, robust.parameters, rtol=1e-6)


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_two_component_regularized_layer_covariance_is_unknown_under_a_robust_loss(
    monkeypatch, loss
):
    from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as hsl

    # Layer 2 with the layer-3 penalty: accepted at the start point, a regularized fit.
    monkeypatch.setattr(hsl, "_run_hierarchical_layers", _runner_returning_the_start)
    result = _tc_fit(loss, **_TC_LAYERS, regularization_mode="adaptive")

    assert result.nlsq_diagnostics["execute_layers_status"] == "executed"
    assert result.nlsq_diagnostics["regularization_active"] is True
    unknown = loss != "linear"
    assert bool(np.all(np.isnan(np.asarray(result.covariance)))) == unknown
    assert bool(result.nlsq_diagnostics.get("covariance_is_placeholder", False)) == unknown


# --- homodyne: the sequential per-angle route ------------------------------------------------


def _sequential_fit(loss: str | None, n_phi: int = 3, **nlsq_settings):
    """One fit forced onto the sequential per-angle route (``force_sequential_fallback``)."""
    settings = dict(nlsq_settings)
    if loss is not None:
        settings["loss"] = loss
    top = {
        "optimization": {
            "stratification": {"force_sequential_fallback": True},
            "nlsq": settings,
        }
    }
    config = ConfigManager(config_override=base._config("static_isotropic", extra_top=top))
    result = fit_nlsq_jax(_outlier_data("static_isotropic", n_phi=n_phi), config, use_adapter=False)
    assert result.device_info["strategy"] == "sequential_per_angle"
    return result


@pytest.mark.parametrize("loss", [None, "linear", *ROBUST_LOSSES])
def test_sequential_solves_carry_the_configured_loss(loss):
    with record_nlsq_loss() as losses:
        result = _sequential_fit(loss)
    expected = loss or "soft_l1"
    assert len(losses) == 3 and set(losses) == {expected}
    # Per-angle optima are combined, not one full-data solve: only a non-linear loss says so.
    assert ("sequential_combination_approximation" in result.nlsq_diagnostics) is (
        expected != "linear"
    )
    assert result.nlsq_diagnostics["solver_settings"]["loss"] == expected


def test_sequential_does_not_forward_f_scale():
    from nlsq.core.least_squares import LeastSquares

    seen: list[dict] = []
    inner = LeastSquares.least_squares

    def spy(self, *args, **kwargs):
        seen.append(dict(kwargs))
        return inner(self, *args, **kwargs)

    LeastSquares.least_squares = spy  # type: ignore[method-assign]
    try:
        _sequential_fit("soft_l1", f_scale=7.0)
    finally:
        LeastSquares.least_squares = inner  # type: ignore[method-assign]
    assert seen and all("f_scale" not in kwargs for kwargs in seen)


# Parameters of the ``linear`` sequential fit (3 angles), recorded from base 8a6536e in a fresh
# interpreter (see ``_fresh_process_parameters``).
_SEQUENTIAL_LINEAR_PARAMETERS = [
    0.34567575253312494,
    0.35600183698121335,
    0.34173850320707844,
    0.7637495016962029,
    0.752977592782349,
    0.7737041568962796,
    15228.90939323672,
    -1.0568665584902535,
    23353.351046776123,
]


def _linear_sequential_parameters() -> list[float]:
    return np.asarray(_sequential_fit("linear").parameters).tolist()


def test_sequential_linear_loss_keeps_the_pre_change_fit():
    parameters = _fresh_process_parameters("t._linear_sequential_parameters()")
    np.testing.assert_allclose(parameters, _SEQUENTIAL_LINEAR_PARAMETERS, rtol=1e-6)


def _decay_residual(params, phi, t1, t2, g2, *extra):
    """``g2 - a * exp(-k * t1)``; not finite for ``k > 50`` (so an out-of-domain solve is visible)."""
    import jax.numpy as jnp

    model = params[0] * jnp.exp(-params[1] * t1)
    return jnp.where(params[1] > 50.0, jnp.nan, g2 - model)


def _decay_fit(loss: str, weighting: str = "uniform"):
    """Two angles of ``2 exp(-3 t)`` with noise; angle 0 is the first ``least_squares`` call."""
    from xpcsjax.optimization.nlsq.strategies.sequential import optimize_per_angle_sequential

    rng = np.random.default_rng(5)
    t = np.linspace(0.0, 1.0, 60)
    phi = np.repeat([0.0, 90.0], t.size)
    t1 = np.tile(t, 2)
    g2 = 2.0 * np.exp(-3.0 * t1) + rng.normal(scale=0.01, size=t1.size)
    return optimize_per_angle_sequential(
        phi,
        t1,
        t1,
        g2,
        _decay_residual,
        np.array([1.0, 1.0]),
        (np.array([0.0, 0.0]), np.array([10.0, 100.0])),
        weighting=weighting,
        min_success_rate=0.5,
        loss=loss,
    )


def _invalidate_first_angle(kind: str):
    def alter(result, call):
        if call != 0:
            return
        x = np.array(result["x"])
        if kind == "params":
            result["x"] = np.full_like(x, np.nan)
        elif kind == "cost":
            result["cost"] = float("inf")
        else:  # a finite solution outside the decay model's domain: its data residual is NaN
            x[1] = 60.0
            result["x"] = x

    return alter


@pytest.mark.parametrize("kind", ["params", "cost", "residual"])
@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
def test_sequential_invalid_angle_success_is_not_combined(loss, kind):
    with _alter_native_results(_invalidate_first_angle(kind)):
        result = _decay_fit(loss)
    bad, good = result.per_angle_results
    assert bad["success"] is False and good["success"] is True
    assert result.n_angles_optimized == 1 and result.n_angles_failed == 1
    # Uniform weighting would average the invalid angle in without the eligibility check.
    assert np.all(np.isfinite(result.combined_parameters))
    np.testing.assert_allclose(result.combined_parameters, good["parameters"], rtol=1e-8)


def test_sequential_linear_loss_ignores_the_native_cost_validation():
    with _alter_native_results(_invalidate_first_angle("cost")):
        result = _decay_fit("linear")
    assert result.per_angle_results[0]["success"] is True


@pytest.mark.parametrize("loss", ["linear", *ROBUST_LOSSES])
def test_sequential_covariance_scales_once_by_the_robust_cost(loss):
    """Dead parameter -> NaN; identifiable variance = ``cost / (n - p) / (Js^T Js)`` (one scaling)."""
    import jax
    import jax.numpy as jnp

    from xpcsjax.optimization.nlsq.covariance import robust_scale_residual_jacobian
    from xpcsjax.optimization.nlsq.strategies.sequential import (
        AngleSubset,
        optimize_single_angle,
    )

    rng = np.random.default_rng(2)
    n = 80
    t = np.linspace(0.0, 2.0, n)
    g2 = 1.5 * np.exp(-t) + rng.normal(scale=0.05, size=n)
    g2[::16] += 2.0  # outliers, so the robust cost differs from the sum of squares

    def residual(params, phi, t1, t2, y):
        return y - params[0] * jnp.exp(-t1)  # params[1] does not enter: a zero Jacobian column

    subset = AngleSubset(0.0, np.arange(n), n, np.zeros(n), t, t, g2)
    result = optimize_single_angle(
        subset,
        residual,
        np.array([1.0, 0.5]),
        (np.array([0.0, -1.0]), np.array([5.0, 1.0])),
        loss=loss,
    )
    assert result["success"]

    x = jnp.asarray(result["parameters"])
    f = np.asarray(residual(x, subset.phi, subset.t1, subset.t2, subset.g2_exp))
    jac = np.asarray(jax.jacfwd(lambda p: residual(p, subset.phi, subset.t1, subset.t2, g2))(x))
    _, jac_scaled, cost = robust_scale_residual_jacobian(f, jac, loss=loss)
    expected = cost / (n - 2) / float(jac_scaled[:, 0] @ jac_scaled[:, 0])

    cov = result["covariance"]
    assert np.isfinite(cov[0, 0]) and np.isnan(cov[1]).all() and np.isnan(cov[:, 1]).all()
    assert cov[0, 0] == pytest.approx(expected, rel=1e-6)


def test_sequential_five_angles_one_nan_angle_is_not_published_as_success():
    """4 of 5 angles meet the default 80%; the NaN angle must not enter the combination."""
    with _alter_native_results(_invalidate_first_angle("params")):
        result = _sequential_fit("soft_l1", n_phi=5)
    assert result.convergence_status == "converged"
    assert result.nlsq_diagnostics["failed_angle_indices"] == [0]
    assert np.all(np.isfinite(result.parameters))
    assert np.isfinite(result.chi_squared)


def test_sequential_non_finite_combined_parameters_are_a_failed_result(monkeypatch):
    real = wrapper_module.optimize_per_angle_sequential

    def poisoned(**kwargs):
        sequential = real(**kwargs)
        sequential.combined_parameters = np.full_like(sequential.combined_parameters, np.nan)
        return sequential

    monkeypatch.setattr(wrapper_module, "optimize_per_angle_sequential", poisoned)
    # Every angle converged (success rate 100%), so only the combined check can fail the fit.
    # core.py's result summary averages the all-NaN scaling block: its warning is expected here.
    with pytest.warns(RuntimeWarning, match="Mean of empty slice"):
        result = _sequential_fit("soft_l1")
    assert result.convergence_status == "failed" and result.quality_flag == "poor"
