"""Stratified least-squares paths minimize the configured ``optimization.nlsq.loss``.

Homodyne (``strategies/stratified_ls.py``) and ``two_component``
(``heterodyne_stratified_ls.py``) are driven here on small synthetic data with 2% outliers.
The homodyne route is reached by lowering ``wrapper.STRATIFIED_LS_MIN_POINTS``; ``two_component``
by the ``_estimate_heterodyne_points`` seam.
"""

from __future__ import annotations

import logging
import math
import os
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from tests.optimization._loss_spy import record_nlsq_calls, record_nlsq_loss, record_nlsq_solves
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax

# The synthetic fits converge to a noise floor; nlsq's stability guard says so.
pytestmark = pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian")

ROBUST_LOSSES = ["soft_l1", "huber", "cauchy", "arctan"]
_LOG = logging.getLogger("test_unified_loss_routes")

# The literal-parameter pins below compare fits of fragile-basin fixtures against values recorded
# on one machine, so they are CPU-microarchitecture sensitive like the repo's other strict numeric
# oracles (tests/parity/test_engine_heterodyne_fit_parity.py): they run locally and self-skip on CI
# unless ``XPCSJAX_RUN_ENGINE_PARITY=1`` (forced by ``make test-full-local``). Tolerances are not
# loosened; the cheap "the loss reached the solver" checks stay ungated.
_ON_CI = os.environ.get("CI", "").strip().lower() in {"true", "1", "yes", "on"} or bool(
    os.environ.get("GITHUB_ACTIONS") or os.environ.get("GITLAB_CI")
)
_PIN_GATE = pytest.mark.skipif(
    _ON_CI and os.environ.get("XPCSJAX_RUN_ENGINE_PARITY") != "1",
    reason="literal-parameter pins are CPU-microarchitecture sensitive; set "
    "XPCSJAX_RUN_ENGINE_PARITY=1 to force-run them on CI",
)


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


@pytest.mark.parametrize("loss", ["linear", *ROBUST_LOSSES])
@pytest.mark.parametrize("mode", ["static_isotropic", "laminar_flow"])
def test_homodyne_stratified_solves_carry_the_configured_loss(monkeypatch, mode, loss):
    _, losses = _route_fit(monkeypatch, mode, loss)
    assert set(losses) == {loss}


@pytest.mark.parametrize("mode", ["static_isotropic", "laminar_flow"])
def test_homodyne_stratified_default_loss_is_soft_l1(monkeypatch, mode):
    _, losses = _route_fit(monkeypatch, mode, None)
    assert set(losses) == {"soft_l1"}


@pytest.mark.parametrize("loss", ["linear", "huber", "soft_l1", None])
def test_homodyne_stratified_route_honours_a_plain_dict_configs_loss(monkeypatch, loss):
    """A plain-dict config reaches the route without ``.config``; its loss must still arrive."""
    monkeypatch.setattr(wrapper_module, "STRATIFIED_LS_MIN_POINTS", 1)
    # A dict has no ``.config``, so the stratification verdict falls back to ``auto``: force it.
    monkeypatch.setattr(wrapper_module, "should_use_stratification", lambda **kw: (True, "forced"))
    config = _homodyne_config("laminar_flow", loss).config
    assert isinstance(config, dict)
    with record_nlsq_loss() as losses:
        result = fit_nlsq_jax(_outlier_data("laminar_flow"), config, use_adapter=False)
    assert result.recovery_actions == ["stratified_least_squares_method"]
    assert set(losses) == {loss or "soft_l1"}


# Parameters of the ``linear`` fit, captured on 8a6536e (the solver ignored the loss there). They
# depend on the jax build: ``laminar_flow`` is from jax 0.12.2 (0.12.1 differs by up to 9e-4). After
# a jax upgrade, re-record them by running 8a6536e, never the current code.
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
        0.29882081770497854,
        0.29882081770497854,
        0.29882081770497854,
        0.8040962520062016,
        0.8040962520062016,
        0.8040962520062016,
        8210.08475841925,
        -1.1976755921964928,
        74530.97969793258,
        1.0000000359772545e-06,
        -1.5373386247762262,
        0.003232374299197248,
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
    # The child must size XLA like a lone run: xpcsjax/__init__.py picks the host-device count from
    # the concurrency variables, and the parent (an xdist worker) has already written XLA_FLAGS.
    scrubbed = {
        "PYTEST_XDIST_WORKER_COUNT",
        "PYTEST_XDIST_WORKER",
        "XPCSJAX_FIT_CONCURRENCY",
        "XLA_FLAGS",
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
    }
    code = (
        "import json, xpcsjax\n"  # xpcsjax first: it sets the JAX environment
        "from tests.optimization import test_unified_loss_routes as t\n"
        f"print('PARAMS', json.dumps({call}))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env={
            **{k: v for k, v in os.environ.items() if k not in scrubbed},
            "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]),
        },
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    (line,) = [ln for ln in done.stdout.splitlines() if ln.startswith("PARAMS ")]
    return json.loads(line.removeprefix("PARAMS "))


def _linear_stratified_parameters(mode: str) -> list[float]:
    wrapper_module.STRATIFIED_LS_MIN_POINTS = 1  # fresh interpreter only
    result = fit_nlsq_jax(_outlier_data(mode), _homodyne_config(mode, "linear"), use_adapter=False)
    assert result.recovery_actions == ["stratified_least_squares_method"]
    return np.asarray(result.parameters).tolist()


@_PIN_GATE
@pytest.mark.parametrize("mode", ["static_isotropic", "laminar_flow"])
def test_homodyne_stratified_linear_loss_keeps_the_pre_change_fit(mode):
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
        # Recorded before the estimator runs: this 5-angle fixture is near-singular, and on some
        # platforms the linear fit's covariance raises (the route then reports a NaN placeholder).
        calls.append((np.array(f), np.array(J), kwargs))
        return real(f, J, **kwargs)

    monkeypatch.setattr(stratified_ls, "gauss_newton_covariance", spy)
    _, pcov, info = _direct(loss)
    _direct("linear")

    assert [c[2]["loss"] for c in calls] == [loss, "linear"]
    f, J, kwargs = calls[0]
    assert np.all(np.isfinite(pcov))
    np.testing.assert_allclose(pcov, real(f, J, **kwargs), rtol=1e-12)
    assert info["covariance_is_placeholder"] is False


@pytest.mark.parametrize("loss", ROBUST_LOSSES)
def test_gauss_newton_covariance_of_a_robust_loss_differs_from_linear(loss):
    """On a well-conditioned problem, so the comparison does not hang on a degenerate fit."""
    from xpcsjax.optimization.nlsq.covariance import gauss_newton_covariance

    rng = np.random.default_rng(0)
    n, p = 200, 3
    J = rng.normal(size=(n, p))
    f = rng.normal(size=n)
    f[::10] += 5.0
    robust = gauss_newton_covariance(f, J, n_valid=n, n_params=p, loss=loss)
    linear = gauss_newton_covariance(f, J, n_valid=n, n_params=p, loss="linear")
    assert np.all(np.isfinite(robust)) and np.all(np.isfinite(linear))
    assert not np.allclose(robust, linear, rtol=1e-3)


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


@pytest.mark.parametrize("status", [0, 1])
@pytest.mark.parametrize("loss", ["linear", *ROBUST_LOSSES])
def test_homodyne_stratified_unusable_native_solve_is_published_as_failed(
    monkeypatch, loss, status
):
    """An unusable solve keeps no nlsq status: the public builder cannot grade it ``max_iter``."""

    def overflowed(result, call):
        _overflowed_cost(result, call)
        result["status"] = status  # 0: nlsq's "evaluation budget exhausted"

    with _alter_native_results(overflowed):
        result, _ = _route_fit(monkeypatch, "static_isotropic", loss)
    if loss == "linear":  # linear ignores the native cost: graded as without the alteration
        plain, _ = _route_fit(monkeypatch, "static_isotropic", loss)
        assert result.convergence_status == plain.convergence_status
    else:
        assert result.convergence_status == "failed"


def test_homodyne_stratified_linear_loss_ignores_the_native_cost_validation():
    _, _, plain = _direct("linear")
    with _alter_native_results(_overflowed_cost):
        _, _, info = _direct("linear")
    assert info["success"] == plain["success"]
    assert info["message"] == plain["message"]


def test_homodyne_stratified_native_solve_usable_describes_the_returned_vector(monkeypatch):
    from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer

    soft_popt, _, info = _direct("soft_l1")
    assert info["native_solve_usable"] is True
    with _alter_native_results(_overflowed_cost):
        _, _, rejected = _direct("soft_l1")
    assert rejected["native_solve_usable"] is False

    # an accepted execute_layers candidate replaces the unusable baseline: the returned vector is
    # the candidate's, so it is usable
    def candidate(self, **kwargs):
        return SimpleNamespace(x=soft_popt, n_outer_iterations=1, success=True)

    monkeypatch.setattr(HierarchicalOptimizer, "fit", candidate)
    with _alter_native_results(_overflowed_cost):
        _, _, replaced = _direct("soft_l1", execute_layers=True)
    assert replaced["anti_degeneracy"]["execute_layers_kind"] == "L2_hierarchical"
    assert replaced["native_solve_usable"] is True


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy"])
def test_homodyne_stratified_1e155_outlier_is_a_failed_result(loss):
    """nlsq squares the residual before the loss, so a 1e155 outlier overflows its native cost."""
    popt, _, info = _direct(loss, outlier=1e155)
    assert info["success"] is False
    assert np.all(np.isfinite(popt))


def test_homodyne_stratified_arctan_overflow_is_neither_adopted_nor_converged(monkeypatch):
    """arctan keeps a 1e155 outlier's cost finite, but its chi^2 overflows: ineligible."""
    from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer
    from xpcsjax.optimization.nlsq.strategies import stratified_ls

    def candidate(self, **kwargs):
        return SimpleNamespace(x=kwargs["p0"], n_outer_iterations=1, success=True)

    gates: list = []
    real_gate = stratified_ls.keeps_candidate

    def gate(candidate_cost, baseline_cost, tol, loss):
        gates.append(candidate_cost)
        return real_gate(candidate_cost, baseline_cost, tol, loss)

    monkeypatch.setattr(HierarchicalOptimizer, "fit", candidate)
    monkeypatch.setattr(stratified_ls, "keeps_candidate", gate)
    _, _, info = _direct("arctan", execute_layers=True, outlier=1e155)
    assert gates and all(np.isinf(c) for c in gates), gates
    assert info["anti_degeneracy"]["execute_layers_status"] == "attempted_but_rejected"
    assert info["success"] is False  # the published fit is not converged with chi^2 = inf


def _gate_with_hand_built_residuals(monkeypatch, overflowing: str):
    """Laminar layer-2 gate under arctan with hand-built residuals at the two compared vectors.

    The baseline vector (incumbent) and the layer-2 vector (challenger) evaluate, outside any
    trace, to ``[1e155, 0, ...]`` (``overflowing`` side: SSR overflows, arctan cost pi/2) or to
    all ones (the other side: finite, arctan cost n pi/4). The solves and Jacobians stay real.
    """
    import jax

    from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer
    from xpcsjax.optimization.nlsq.strategies import residual_jit, stratified_ls

    marks: dict[str, list] = {"incumbent": [], "challenger": []}
    hits = {"incumbent": 0, "challenger": 0}

    class HandBuilt(residual_jit.StratifiedResidualFunctionJIT):
        def __call__(self, params):
            real = super().__call__(params)
            if isinstance(params, jax.core.Tracer):
                return real
            p = np.asarray(params)
            for side, seen in marks.items():
                if any(p.shape == m.shape and np.array_equal(p, m) for m in seen):
                    hits[side] += 1
                    if side == overflowing:
                        return np.r_[1e155, np.zeros(real.shape[0] - 1)]
                    return np.ones(real.shape[0])
            return real

    def record_baseline(result, call):
        marks["incumbent"].append(np.asarray(result["x"], dtype=np.float64).copy())

    def candidate(self, **kwargs):
        x = np.asarray(kwargs["p0"], dtype=np.float64) * (1.0 + 1e-9)
        marks["challenger"].append(x)
        return SimpleNamespace(x=x, n_outer_iterations=1, success=True)

    gates: list = []
    real_gate = stratified_ls.keeps_candidate

    def gate(candidate_cost, baseline_cost, tol, loss):
        gates.append((candidate_cost, baseline_cost))
        return real_gate(candidate_cost, baseline_cost, tol, loss)

    monkeypatch.setattr(stratified_ls, "StratifiedResidualFunctionJIT", HandBuilt)
    monkeypatch.setattr(HierarchicalOptimizer, "fit", candidate)
    monkeypatch.setattr(stratified_ls, "keeps_candidate", gate)
    with _alter_native_results(record_baseline):
        popt, _, info = _direct("arctan", execute_layers=True)
    assert hits["incumbent"] and hits["challenger"], hits  # both residuals were hand-built
    return popt, info, gates, marks


def test_homodyne_layer2_gate_replaces_an_incumbent_whose_chi2_overflows(monkeypatch):
    popt, info, gates, marks = _gate_with_hand_built_residuals(monkeypatch, "incumbent")
    ((cand_cost, base_cost),) = gates
    assert np.isinf(base_cost) and np.isfinite(cand_cost)  # data_cost rules on both sides
    assert info["anti_degeneracy"]["execute_layers_kind"] == "L2_hierarchical"
    np.testing.assert_array_equal(popt, marks["challenger"][-1])
    # the published fit is the eligible challenger: not failed, chi^2 finite
    assert info["success"] is True
    assert np.isfinite(info["final_cost"])


def test_homodyne_layer2_gate_keeps_an_incumbent_against_an_overflowing_challenger(monkeypatch):
    popt, info, gates, marks = _gate_with_hand_built_residuals(monkeypatch, "challenger")
    ((cand_cost, base_cost),) = gates
    assert np.isinf(cand_cost) and np.isfinite(base_cost)
    assert info["anti_degeneracy"]["execute_layers_status"] == "attempted_but_rejected"
    assert not np.array_equal(popt, marks["challenger"][-1])


def test_two_component_skipped_baseline_seed_whose_chi2_overflows_is_replaced(monkeypatch):
    """Skipped dense baseline: the quantile seed is the incumbent; data_cost rules score it."""
    import jax

    from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as hsl

    marks: dict[str, list] = {"seed": [], "challenger": []}
    hits = {"seed": 0, "challenger": 0}
    real_build = hsl.build_joint_pointwise_residual

    def build(*a, **k):
        residual_fn, x_data, y_data, p0_full, meta = real_build(*a, **k)
        marks["seed"].append(np.asarray(p0_full, dtype=np.float64).copy())

        def hand_built(params):
            real = residual_fn(params)
            if isinstance(params, jax.core.Tracer):
                return real
            p = np.asarray(params)
            for side, seen in marks.items():
                if any(p.shape == m.shape and np.array_equal(p, m) for m in seen):
                    hits[side] += 1
                    n = real.shape[0]
                    return np.r_[1e155, np.zeros(n - 1)] if side == "seed" else np.ones(n)
            return real

        return hand_built, x_data, y_data, p0_full, meta

    def runner(*, p0_start, **_kwargs):
        x = np.asarray(p0_start, dtype=np.float64) * (1.0 + 1e-9)
        marks["challenger"].append(x)
        return {"popt": x, "n_outer": 1, "success": True}

    gates: list = []
    real_gate = hsl.keeps_candidate

    def gate(candidate_cost, baseline_cost, tol, loss):
        gates.append((candidate_cost, baseline_cost))
        return real_gate(candidate_cost, baseline_cost, tol, loss)

    over_budget = SimpleNamespace(
        strategy=hsl.NLSQStrategy.LARGE, peak_memory_gb=2.0, threshold_gb=1.0
    )
    monkeypatch.setattr(hsl, "build_joint_pointwise_residual", build)
    monkeypatch.setattr(hsl, "select_nlsq_strategy", lambda *a, **k: over_budget)
    monkeypatch.setattr(hsl, "_run_hierarchical_layers", runner)
    monkeypatch.setattr(hsl, "keeps_candidate", gate)
    result = _tc_fit("arctan", **_TC_LAYERS)
    assert hits["seed"] and hits["challenger"], hits
    ((cand_cost, base_cost),) = gates
    assert np.isinf(base_cost) and np.isfinite(cand_cost)
    assert result.nlsq_diagnostics["execute_layers_status"] != "attempted_but_rejected"
    assert np.isfinite(result.chi_squared)


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")  # overflow is the input
def test_two_component_stratified_arctan_overflow_is_neither_adopted_nor_converged(monkeypatch):
    from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as hsl

    gates: list = []
    real_gate = hsl.keeps_candidate

    def gate(candidate_cost, baseline_cost, tol, loss):
        gates.append(candidate_cost)
        return real_gate(candidate_cost, baseline_cost, tol, loss)

    monkeypatch.setattr(hsl, "_run_hierarchical_layers", _runner_returning_the_start)
    monkeypatch.setattr(hsl, "keeps_candidate", gate)
    result = _tc_fit("arctan", model_c2_phi=_tc_data(outlier=1e155), **_TC_LAYERS)
    assert gates and all(np.isinf(c) for c in gates), gates
    assert result.nlsq_diagnostics["execute_layers_status"] == "attempted_but_rejected"
    assert not (result.convergence_status == "converged" and not np.isfinite(result.chi_squared))


def test_sequential_all_fixed_cost_uses_the_f_scale():
    from xpcsjax.optimization.nlsq.strategies.sequential import AngleSubset, optimize_single_angle

    one = np.zeros(1)
    subset = AngleSubset(
        phi_angle=0.0, phi_indices=np.arange(1), n_points=1, phi=one, t1=one, t2=one, g2_exp=one
    )
    empty = np.zeros(0)
    out = optimize_single_angle(
        subset, lambda *_a: np.array([2.0]), empty, (empty, empty), loss="soft_l1", f_scale=2.0
    )
    # 0.5 * f^2 * rho((r / f)^2) with rho(z) = 2 (sqrt(1 + z) - 1)
    assert out["cost"] == pytest.approx(4.0 * (math.sqrt(2.0) - 1.0), rel=1e-12)
    plain = optimize_single_angle(subset, lambda *_a: np.array([2.0]), empty, (empty, empty))
    assert plain["cost"] == 2.0  # linear: 0.5 * r^2, f_scale unused


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_sequential_explicit_f_scale_none_reads_as_unit_scale(loss):
    """A direct caller may pass scipy's own ``f_scale=None`` sentinel: it means 1.0."""
    from xpcsjax.optimization.nlsq.strategies.sequential import AngleSubset, optimize_single_angle

    g2 = np.array([1.0, 2.0])
    two = np.zeros(2)
    subset = AngleSubset(
        phi_angle=0.0, phi_indices=np.arange(2), n_points=2, phi=two, t1=two, t2=two, g2_exp=g2
    )
    empty = np.zeros(0)
    fixed = optimize_single_angle(
        subset, lambda *_a: np.array([0.2]), empty, (empty, empty), loss=loss, f_scale=None
    )
    unit = optimize_single_angle(
        subset, lambda *_a: np.array([0.2]), empty, (empty, empty), loss=loss, f_scale=1.0
    )
    assert fixed["success"] and fixed["cost"] == unit["cost"]
    solved = optimize_single_angle(
        subset,
        lambda p, phi, t1, t2, g: p[0] - g,
        np.array([0.5]),
        (np.array([-10.0]), np.array([10.0])),
        loss=loss,
        f_scale=None,
    )
    assert solved["success"]
    assert solved["parameters"][0] == pytest.approx(1.5, abs=1e-6)


@pytest.mark.parametrize("fixed", [True, False], ids=["all_fixed", "free"])
def test_sequential_linear_ignores_an_array_f_scale(fixed):
    """Under ``linear`` an array ``f_scale`` is not read, as on main (it used to raise TypeError)."""
    import jax.numpy as jnp

    from xpcsjax.optimization.nlsq.strategies.sequential import optimize_per_angle_sequential

    t = np.tile(np.linspace(0.0, 2.0, 20), 2)
    phi = np.repeat([0.0, 45.0], 20)
    g2 = 0.5 * np.exp(-5.0 * t) + 0.01 * np.cos(7.0 * t)

    def residual(p, phi, t1, t2, g2, *extra):
        return p[0] * jnp.exp(-p[1] * t1) - g2

    start = np.array([0.4, 3.0])
    bounds = (start, start) if fixed else (np.array([0.0, 0.0]), np.array([2.0, 20.0]))

    def run(f_scale):
        return optimize_per_angle_sequential(
            phi, t, t, g2, residual, start, bounds, loss="linear", f_scale=f_scale
        )

    plain, array = run(None), run(np.array([2.0, 3.0]))
    assert array.n_angles_failed == 0
    np.testing.assert_array_equal(array.combined_parameters, plain.combined_parameters)
    assert [r["cost"] for r in array.per_angle_results] == [
        r["cost"] for r in plain.per_angle_results
    ]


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


def _two_component_route(monkeypatch, loss: str, **nlsq_settings):
    import copy

    from tests.optimization._heterodyne_fixtures import make_cfgmgr_and_data
    from xpcsjax.optimization import nlsq as nlsq_pkg
    from xpcsjax.optimization.nlsq import fit_nlsq, heterodyne_stratified_ls

    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    raw = copy.deepcopy(cfg.config)
    raw["optimization"]["nlsq"].update({"loss": loss, **nlsq_settings})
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


@_PIN_GATE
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


@pytest.mark.parametrize("loss", ["linear", "cauchy"])
def test_sequential_robust_sub_fits_use_a_tight_xtol(loss):
    """A robust sub-fit stops at xtol 1e-12 (1e-8 left it above its minimum); linear is as on main."""
    with record_nlsq_calls() as calls:
        _sequential_fit(loss)
    assert len(calls) == 3
    assert {c["xtol"] for c in calls} == {1e-8 if loss == "linear" else 1e-12}


@pytest.mark.parametrize("settings", [{}, {"max_iterations": None}], ids=["absent", "null"])
@pytest.mark.parametrize("loss", ["linear", "cauchy"])
def test_sequential_robust_sub_fits_default_to_the_template_budget(loss, settings):
    """Unset or null ``nlsq.max_iterations``: robust sub-fits get 10000; linear is as on main.

    On main an absent budget is 1000 and a null one reaches the solver as ``None``.
    """
    with record_nlsq_calls() as calls:
        _sequential_fit(loss, **settings)
    if loss == "linear":
        assert {c["max_nfev"] for c in calls} == {None if settings else 1000}
    else:
        assert {c["max_nfev"] for c in calls} == {10000}


@pytest.mark.parametrize("loss", ["linear", "cauchy"])
def test_sequential_forwards_a_configured_budget_unchanged(loss):
    with record_nlsq_calls() as calls:
        _sequential_fit(loss, max_iterations=777)
    assert {c["max_nfev"] for c in calls} == {777}


# Parameters of the ``linear`` sequential fit (3 angles), recorded from base 8a6536e in a fresh
# interpreter (see ``_fresh_process_parameters``) with jax 0.12.2 (0.12.1 differs by up to 4e-2).
_SEQUENTIAL_LINEAR_PARAMETERS = [
    0.3433381489805049,
    0.35335469685659393,
    0.3476139508325904,
    0.7657416920116377,
    0.7554806622511562,
    0.7703612720105681,
    15380.457290788225,
    -1.0414452982012121,
    24370.461541485773,
]


def _linear_sequential_parameters() -> list[float]:
    return np.asarray(_sequential_fit("linear").parameters).tolist()


@_PIN_GATE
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


@pytest.mark.parametrize("f_scale", [1.0, 10.0])
@pytest.mark.parametrize("loss", ["linear", *ROBUST_LOSSES])
def test_sequential_covariance_scales_once_by_the_robust_cost(loss, f_scale):
    """Dead parameter -> NaN; identifiable variance = ``cost / (n - p) / (Js^T Js)`` (one scaling).

    A direct caller's ``f_scale`` reaches the solver, so the covariance uses the same scale
    (Huber at r=2, f_scale=10: the solver's rho is 4.0, the unit-scale rho 3.0).
    """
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
        **({} if f_scale == 1.0 else {"f_scale": f_scale}),
    )
    assert result["success"]

    x = jnp.asarray(result["parameters"])
    f = np.asarray(residual(x, subset.phi, subset.t1, subset.t2, subset.g2_exp))
    jac = np.asarray(jax.jacfwd(lambda p: residual(p, subset.phi, subset.t1, subset.t2, g2))(x))
    _, jac_scaled, cost = robust_scale_residual_jacobian(f, jac, loss=loss, f_scale=f_scale)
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


def test_sequential_overflowing_chi_squared_is_neither_converged_nor_scored(monkeypatch):
    """A finite robust cost must not hide a combined fit whose chi-squared overflows."""
    from xpcsjax.optimization.nlsq.robust_loss import take_cost

    real = wrapper_module.optimize_per_angle_sequential

    def overflowing(**kwargs):
        sequential = real(**kwargs)
        params = sequential.combined_parameters.copy()
        params[0] = 1e156  # a scaling slot: the model, so the residual, reaches ~1e156
        sequential.combined_parameters = params
        return sequential

    monkeypatch.setattr(wrapper_module, "optimize_per_angle_sequential", overflowing)
    top = {
        "optimization": {
            "stratification": {"force_sequential_fallback": True},
            "nlsq": {"loss": "cauchy"},
        }
    }
    config = ConfigManager(config_override=base._config("static_isotropic", extra_top=top))
    result = fit_nlsq_jax(
        _outlier_data("static_isotropic", n_phi=3), config, use_adapter=False, _rank_cost=True
    )
    assert result.device_info["strategy"] == "sequential_per_angle"
    assert not np.isfinite(result.chi_squared)
    assert result.convergence_status == "failed"
    cost = take_cost(result)
    assert cost is not None and np.isinf(cost)  # ranks with the ineligible starts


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


# --- two_component: the NLSQWrapper fallback tiers ---------------------------------------------


def _decline_the_better_routes(monkeypatch, tiers):
    """Decline the engine route and the primary adapter, so the wrapper runs ``tiers``."""
    from xpcsjax.optimization.exceptions import EngineRouteDeclined
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad
    from xpcsjax.optimization.nlsq import heterodyne_engine_route

    def declined(*_args, **_kwargs):
        raise EngineRouteDeclined("forced by the test")

    def adapter_declines(*_args, **_kwargs):
        raise RuntimeError("primary adapter declines")

    monkeypatch.setattr(heterodyne_engine_route, "fit_two_component_via_engine", declined)
    monkeypatch.setattr(ad.NLSQAdapter, "fit", adapter_declines)
    monkeypatch.setattr(ad.NLSQWrapper, "_build_tier_list", lambda _self, _strategy: list(tiers))


# The ``_wrapper_route`` fixture is rank 13 of 16 at its start, so every real LARGE chunk has an
# unusable covariance: on this data D0 and D_offset trade off (reference and sample), the fraction
# model identifies only f0*exp(-f1*f2), and within one angle phi0 trades off with v0. With these
# four held at their generating values and one angle per chunk (110 rows), every chunk is full rank.
# The fit starts D0 off its generating value (1e4): started at the generating values, the
# combination of chunk optima is no better than its start and the joint floor returns the start.
USABLE_CHUNKS: dict[str, object] = {
    "fixed": (
        ("reference", "D_offset_ref"),
        ("sample", "D_offset_sample"),
        ("fraction", "f2"),
        ("angle", "phi0"),
    ),
    "chunk_size": 110,
    "start": {("reference", "D0_ref"): 5e4, ("sample", "D0_sample"): 2e3},
}


def _wrapper_route(
    monkeypatch,
    tier,
    loss,
    *,
    mode="averaged",
    chunked=False,
    fixed=(),
    chunk_size=150,
    start=None,
    **nlsq_settings,
):
    """A ``fit_nlsq`` two_component fit that ends in one wrapper tier; returns what ran there.

    ``fixed`` holds ``(group, name)`` physics parameters at their generating values, ``start``
    maps ``(group, name)`` to a start value other than the generating one, and ``chunk_size``
    is the row count of a forced real chunk (``chunked=True``). The data are unchanged.
    """
    import copy
    import dataclasses

    from nlsq.streaming import Chunked, InMemory

    from tests.optimization._heterodyne_fixtures import make_cfgmgr_and_data
    from xpcsjax.optimization.nlsq import fit_nlsq
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad

    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    raw = copy.deepcopy(cfg.config)
    raw["optimization"]["nlsq"].update({"loss": loss, "per_angle_mode": mode, **nlsq_settings})
    for group, name in fixed:  # held at the generating value the data were made with
        raw.setdefault("parameters", {}).setdefault(group, {}).setdefault(name, {})["vary"] = False
    for (group, name), value in (start or {}).items():
        raw.setdefault("parameters", {}).setdefault(group, {}).setdefault(name, {})["value"] = value
    _decline_the_better_routes(monkeypatch, [tier])

    tiers: list = []
    branches: list = []
    large_kwargs: list = []
    real_call_tier = ad.NLSQWrapper._call_tier
    real_large = ad.curve_fit_large
    real_strategy = ad.NLSQWrapper._large_strategy

    def call_tier(self, *, tier, **kwargs):
        tiers.append(tier)
        return real_call_tier(self, tier=tier, **kwargs)

    def large_strategy(self, config, loss="linear"):
        strategy = real_strategy(self, config, loss)
        if not chunked:
            return strategy
        # The real chunked path, forced onto this small fixture (the result flag reads it too).
        return dataclasses.replace(
            strategy,
            size_threshold=10,
            chunked=dataclasses.replace(strategy.chunked, chunk_size=chunk_size),
        )

    def large(**kwargs):
        if chunked == "flag":  # solve in memory; the result is still flagged as chunked
            kwargs["strategy"] = dataclasses.replace(kwargs["strategy"], size_threshold=10**9)
        branches.append(type(kwargs["strategy"].resolve(len(kwargs["ydata"]))))
        large_kwargs.append(kwargs)
        return real_large(**kwargs)

    monkeypatch.setattr(ad.NLSQWrapper, "_call_tier", call_tier)
    monkeypatch.setattr(ad.NLSQWrapper, "_large_strategy", large_strategy)
    monkeypatch.setattr(ad, "curve_fit_large", large)
    with record_nlsq_solves() as solves:
        result = fit_nlsq(data, ConfigManager(config_override=raw))
    assert set(tiers) == {tier}, "the forced wrapper tier did not run alone"
    if tier == ad.NLSQStrategy.LARGE:
        assert set(branches) == {Chunked if chunked is True else InMemory}
    return SimpleNamespace(result=result, solves=solves, large_kwargs=large_kwargs)


def _tier(name):
    from xpcsjax.optimization.nlsq.heterodyne_memory import NLSQStrategy

    return NLSQStrategy[name]


@pytest.mark.parametrize("loss", ["linear", *ROBUST_LOSSES])
def test_wrapper_standard_tier_receives_the_loss(monkeypatch, loss):
    run = _wrapper_route(monkeypatch, _tier("STANDARD"), loss)
    assert run.solves and {configured for _, configured in run.solves} == {loss}


@pytest.mark.parametrize("chunked", [False, True], ids=["in_memory", "chunked"])
@pytest.mark.parametrize("loss", ["linear", "soft_l1", "cauchy"])
def test_wrapper_large_tier_receives_the_loss_through_the_strategy(monkeypatch, loss, chunked):
    run = _wrapper_route(monkeypatch, _tier("LARGE"), loss, chunked=chunked)
    # curve_fit_large raises TypeError for ``loss=`` beside ``strategy=``: only the strategy has it.
    assert run.large_kwargs and all("loss" not in kw for kw in run.large_kwargs)
    for kwargs in run.large_kwargs:
        strategy = kwargs["strategy"]
        for options in (strategy.in_memory.options, strategy.chunked.options):
            assert options.get("loss", "linear") == loss
    assert run.solves and {configured for _, configured in run.solves} == {loss}


@pytest.mark.parametrize("mode", ["averaged", "individual", "constant"])
def test_wrapper_large_tier_marks_the_chunked_fit_on_the_public_result(monkeypatch, mode):
    from xpcsjax.optimization.nlsq.chunked_gls import CHUNKED_GLS_KEY, CHUNKED_GLS_NOTE

    # On this fixture every real chunk has an unusable covariance and is dropped, in every
    # mode. A fit that dropped chunks is ineligible under a robust loss and never supplies the
    # published parameters, so each mode solves in memory under the chunked flag (the mark is
    # what is tested; the real chunked solve is covered above).
    chunked = _wrapper_route(monkeypatch, _tier("LARGE"), "soft_l1", mode=mode, chunked="flag")
    assert chunked.result.nlsq_diagnostics[CHUNKED_GLS_KEY] is True
    assert CHUNKED_GLS_NOTE in chunked.result.recovery_actions


def test_wrapper_large_tier_marks_a_linear_chunked_fit_too(monkeypatch):
    # The marker says how the parameters were produced: it is not tied to the loss.
    from xpcsjax.optimization.nlsq.chunked_gls import CHUNKED_GLS_KEY

    run = _wrapper_route(monkeypatch, _tier("LARGE"), "linear", chunked=True)
    assert run.result.nlsq_diagnostics[CHUNKED_GLS_KEY] is True


def _public_is_the_start(run) -> bool:
    """Whether the public averaged vector ``[contrast, offset | physics]`` is the solver's start."""
    public = np.asarray(run.result.parameters)
    start = np.asarray(run.large_kwargs[0]["p0"])
    return start.size == public.size and np.allclose(
        np.concatenate([public[2:], public[:2]]), start, rtol=0, atol=0
    )


def test_wrapper_large_tier_robust_fit_with_only_unusable_chunks_reverts_unmarked(monkeypatch):
    """Every chunk dropped: the fit is ineligible, the floor returns x0, which no chunk produced."""
    from xpcsjax.optimization.nlsq.chunked_gls import CHUNKED_GLS_KEY, CHUNKED_GLS_NOTE

    run = _wrapper_route(monkeypatch, _tier("LARGE"), "soft_l1", chunked=True)
    assert _public_is_the_start(run)
    assert CHUNKED_GLS_KEY not in run.result.nlsq_diagnostics
    assert CHUNKED_GLS_NOTE not in run.result.recovery_actions


@pytest.mark.parametrize("loss", ["soft_l1", "linear"])
def test_wrapper_large_tier_marks_a_fit_whose_chunks_are_usable(monkeypatch, loss, caplog):
    """Identifiable chunks: the combination is the published fit, and it says so."""
    from xpcsjax.optimization.nlsq.chunked_gls import CHUNKED_GLS_KEY, CHUNKED_GLS_NOTE

    with caplog.at_level(logging.WARNING):
        run = _wrapper_route(monkeypatch, _tier("LARGE"), loss, chunked=True, **USABLE_CHUNKS)
    assert "left out" not in caplog.text and "reverting to" not in caplog.text
    assert not _public_is_the_start(run)
    assert run.result.nlsq_diagnostics[CHUNKED_GLS_KEY] is True
    assert CHUNKED_GLS_NOTE in run.result.recovery_actions


@pytest.mark.parametrize("mode", ["averaged", "individual", "constant"])
def test_wrapper_large_tier_in_memory_fit_carries_no_chunked_marker(monkeypatch, mode):
    from xpcsjax.optimization.nlsq.chunked_gls import CHUNKED_GLS_KEY, CHUNKED_GLS_NOTE

    in_memory = _wrapper_route(monkeypatch, _tier("LARGE"), "soft_l1", mode=mode)
    assert CHUNKED_GLS_KEY not in in_memory.result.nlsq_diagnostics
    assert CHUNKED_GLS_NOTE not in in_memory.result.recovery_actions


# ``lm`` supports only the linear loss (nlsq/core/least_squares.py); the coercion to ``trf`` is
# shared by the primary adapter and the wrapper, like the existing ``dogbox`` one.

_T_LM = np.linspace(0.0, 1.0, 64)


def _line(p):
    return p[0] * _T_LM + p[1] - (2.0 * _T_LM + 1.0)


def _lm_fit(wrapper_or_adapter, loss):
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    return wrapper_or_adapter.fit(
        _line,
        np.array([1.5, 2.0]),
        (np.array([0.0, 0.0]), np.array([3.0, 3.0])),
        NLSQConfig(method="lm", loss=loss, max_nfev=200),
    )


@pytest.mark.parametrize("tier", ["STANDARD", "LARGE"])
@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy", "arctan"])
def test_wrapper_lm_with_a_robust_loss_warns_and_uses_trf(monkeypatch, caplog, tier, loss):
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad

    monkeypatch.setattr(ad.NLSQWrapper, "_build_tier_list", lambda _s, _t: [_tier(tier)])
    wrapper = ad.NLSQWrapper(["a", "b"], enable_recovery=False, max_retries=1)
    with record_nlsq_solves() as solves, caplog.at_level(logging.WARNING):
        result = _lm_fit(wrapper, loss)
    assert result.success, result.message  # the ValueError would otherwise end as a failed fit
    assert {method for method, _ in solves} == {"trf"} and {lo for _, lo in solves} == {loss}
    assert sum("'lm'" in r.getMessage() and "'trf'" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("loss", ["linear"])
def test_streaming_tier_does_not_warn_about_the_loss(monkeypatch, caplog, loss):
    # The tier used to warn that it ignored a robust loss; it minimizes it now (the robust path
    # is exercised in test_unified_loss_stage2). This keeps the linear call untouched.
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad

    class _Streaming:
        def fit(self, **kwargs):
            return "streamed"

    monkeypatch.setattr(ad, "STREAMING_AVAILABLE", True)
    monkeypatch.setattr(ad, "AdaptiveHybridStreamingOptimizer", _Streaming)
    wrapper = ad.NLSQWrapper(["a"], True)
    p = np.zeros(1)
    with caplog.at_level(logging.WARNING):
        out = wrapper._call_tier(
            ad.NLSQStrategy.STREAMING, None, p, p, p, p - 1, p + 1, 1, 1, "trf", loss, None
        )
    assert out == "streamed"
    warned = [r.getMessage() for r in caplog.records if "STREAMING" in r.getMessage()]
    assert warned == []


def test_wrapper_lm_with_the_linear_loss_is_unchanged(monkeypatch, caplog):
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad

    monkeypatch.setattr(ad.NLSQWrapper, "_build_tier_list", lambda _s, _t: [_tier("STANDARD")])
    wrapper = ad.NLSQWrapper(["a", "b"], enable_recovery=False, max_retries=1)
    with record_nlsq_solves() as solves, caplog.at_level(logging.WARNING):
        _lm_fit(wrapper, "linear")
    assert {method for method, _ in solves} == {"lm"}
    assert not [r for r in caplog.records if "'trf'" in r.getMessage()]


@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
def test_primary_adapter_lm_with_a_robust_loss_warns_and_uses_trf(caplog, loss):
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad

    with record_nlsq_solves() as solves, caplog.at_level(logging.WARNING):
        result = _lm_fit(ad.NLSQAdapter(["a", "b"]), loss)
    assert result.success, result.message
    assert {method for method, _ in solves} == {"trf"} and {lo for _, lo in solves} == {loss}
    assert sum("'lm'" in r.getMessage() and "'trf'" in r.getMessage() for r in caplog.records) == 1


def test_primary_adapter_lm_with_the_linear_loss_is_unchanged(caplog):
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad

    with record_nlsq_solves() as solves, caplog.at_level(logging.WARNING):
        _lm_fit(ad.NLSQAdapter(["a", "b"]), "linear")
    assert {method for method, _ in solves} == {"lm"}
    assert not [r for r in caplog.records if "'trf'" in r.getMessage()]


@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
def test_stratified_route_lm_with_a_robust_loss_solves_with_trf(monkeypatch, loss):
    with record_nlsq_solves() as solves:
        result, _ = _two_component_route(monkeypatch, loss, method="lm")
    assert solves and {method for method, _ in solves} == {"trf"}
    assert {lo for _, lo in solves} == {loss}
    assert np.all(np.isfinite(result.parameters))


# Scripted tiers: ``_call_tier`` returns what the test says, so ranking and eligibility are
# judged on known candidates. The vector is ``[a, held, b]``; ``held`` has equal bounds.

_HELD = 0.5
_BOUNDS = (np.array([0.0, _HELD, 0.0]), np.array([3.0, _HELD, 3.0]))
_START = np.array([1.5, _HELD, 1.5])
_POOR = (1.5, 1.5)  # the start itself: "no progress", a complete but poor fit; data cost ~0.47
_BEST = (1.0, 2.0)  # data cost 0, but the penalty row (100 * (a - b)) makes the joint cost ~2e4
_NAN_RESIDUAL = (2.9, 1.0)  # finite parameters; the data residual is not finite there


def _data_rows(p):
    p = np.asarray(p, dtype=np.float64)
    if p[0] > 2.5:
        return np.full(3, np.nan)
    return np.array([p[0] - 1.0, p[2] - 2.0, p[1] - _HELD])


def _joint_rows(p):
    p = np.asarray(p, dtype=np.float64)
    return np.concatenate([_data_rows(p), [100.0 * (p[0] - p[2])]])


def _scripted(monkeypatch, script, loss, *, max_retries=1, base=_data_rows, poor=False):
    """Fit with a wrapper whose ``_call_tier`` hands out ``script`` = [(tier, [attempt, ...])]."""
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    # The held slot makes ``fit`` solve on a child wrapper, so the patches are on the class.
    wrapper = ad.NLSQWrapper(["a", "h", "b"], enable_recovery=True, max_retries=max_retries)
    monkeypatch.setattr(
        ad.NLSQWrapper, "_build_tier_list", lambda _self, _s: [_tier(t) for t, _ in script]
    )
    queues = {_tier(t): list(attempts) for t, attempts in script}
    if poor:  # every candidate is a complete fit that does not pass the quality check
        monkeypatch.setattr(ad, "_assess_convergence", lambda **_: (False, "poor", "poor_fit"))

    def call_tier(_self, *, tier, **_kwargs):
        attempt = queues[tier].pop(0)
        if isinstance(attempt, tuple) and len(attempt) == 2 and np.ndim(attempt[0]) == 0:
            return np.array(attempt, dtype=np.float64), np.eye(2)  # a free-vector (popt, pcov)
        return attempt

    monkeypatch.setattr(ad.NLSQWrapper, "_call_tier", call_tier)
    return wrapper.fit(
        _joint_rows, _START, _BOUNDS, NLSQConfig(loss=loss, max_nfev=50), base_residual_fn=base
    )


def _free(result):
    return tuple(np.asarray(result.parameters)[[0, 2]])


@pytest.mark.parametrize("order", [("LARGE", "STANDARD"), ("STANDARD", "LARGE")])
def test_poor_candidates_across_tiers_rank_by_the_data_only_cost(monkeypatch, order):
    # Counting the penalty row would pick _POOR; the data alone picks _BEST, in either tier.
    script = [(order[0], [_POOR]), (order[1], [_BEST])]
    result = _scripted(monkeypatch, script, "soft_l1", poor=True)
    assert not result.success
    assert _free(result) == pytest.approx(_BEST)
    assert result.parameters[1] == _HELD  # the held slot is restored, not ranked as a free one
    assert result.metadata["strategy"] == order[1].lower()
    assert "_candidate_cost" not in result.metadata


def test_the_best_complete_candidate_wins_whichever_tier_produced_it(monkeypatch):
    script = [("LARGE", [_BEST]), ("STANDARD", [_POOR])]
    result = _scripted(monkeypatch, script, "soft_l1", poor=True)
    assert _free(result) == pytest.approx(_BEST) and result.metadata["strategy"] == "large"


@pytest.mark.parametrize(
    ("loss", "kept", "tier"), [("soft_l1", _BEST, "streaming"), ("linear", _BEST, "streaming")]
)
def test_a_streaming_fit_ranks_by_the_loss_like_any_other_tier(monkeypatch, loss, kept, tier):
    # The STREAMING tier minimizes the configured loss now (Task 10), so its fit is scored and
    # the lower data-only cost of _BEST wins under a robust loss as well as under ``linear``.
    script = [("STREAMING", [_BEST]), ("STANDARD", [_POOR])]
    result = _scripted(monkeypatch, script, loss, poor=True)
    assert _free(result) == pytest.approx(kept) and result.metadata["strategy"] == tier


def _native(free, fun):
    """A raw solver result at the free vector ``free`` whose own residual is ``fun``."""
    fun = np.asarray(fun, dtype=np.float64)
    return {"x": np.array(free), "pcov": np.eye(2), "fun": fun, "cost": 0.5 * float(fun @ fun)}


def test_streaming_retries_rank_among_themselves_by_the_data_only_cost(monkeypatch):
    # STREAMING fits are scored now (Task 10): _BEST has the lower data-only cost (0) although the
    # solver's own residual for it is larger, so the later _BEST attempt is kept, not the first.
    script = [("STREAMING", [_native(_POOR, [0.1, 0.1]), _native(_BEST, [10.0, 10.0])])]
    result = _scripted(monkeypatch, script, "soft_l1", max_retries=2, poor=True)
    assert _free(result) == pytest.approx(_BEST) and result.metadata["strategy"] == "streaming"


def test_without_a_data_only_residual_the_penalty_rows_decide_the_ranking(monkeypatch):
    # The control for the ranking test: ranking the joint residual itself keeps _POOR, so only
    # the data-only residual reverses the order.
    script = [("LARGE", [_POOR]), ("STANDARD", [_BEST])]
    result = _scripted(monkeypatch, script, "soft_l1", poor=True, base=None)
    assert _free(result) == pytest.approx(_POOR)


def test_core_hands_the_wrapper_the_data_only_residual(monkeypatch):
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad

    real_fit = ad.NLSQWrapper.fit
    seen: list = []

    def spy(self, residual_fn, initial_params, bounds, config, base_residual_fn=None):
        seen.append((residual_fn, base_residual_fn))
        return real_fit(self, residual_fn, initial_params, bounds, config, base_residual_fn)

    monkeypatch.setattr(ad.NLSQWrapper, "fit", spy)
    # Layer 3 on: the solve residual carries penalty rows the ranking must not see.
    for mode in ("averaged", "individual"):
        seen.clear()
        _wrapper_route(
            monkeypatch,
            _tier("STANDARD"),
            "soft_l1",
            mode=mode,
            regularization_mode="adaptive",
        )
        assert seen, mode
        for residual_fn, base_residual_fn in seen:
            assert base_residual_fn is not None and base_residual_fn is not residual_fn, mode


def test_linear_loss_keeps_the_first_poor_candidate(monkeypatch):
    script = [("LARGE", [_POOR]), ("STANDARD", [_BEST])]
    result = _scripted(monkeypatch, script, "linear", poor=True)
    assert _free(result) == pytest.approx(_POOR) and result.metadata["strategy"] == "large"


@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
def test_a_complete_candidate_with_a_non_finite_residual_is_not_a_success(monkeypatch, loss):
    # Finite parameters pass the convergence heuristics; the data residual there is NaN.
    script = [("LARGE", [_NAN_RESIDUAL]), ("STANDARD", [_BEST])]
    result = _scripted(monkeypatch, script, loss)
    assert result.success and _free(result) == pytest.approx(_BEST)
    assert result.metadata["strategy"] == "standard"


def test_linear_loss_still_accepts_a_candidate_on_its_parameters_alone(monkeypatch):
    script = [("LARGE", [_NAN_RESIDUAL]), ("STANDARD", [_BEST])]
    result = _scripted(monkeypatch, script, "linear")
    assert result.success and result.metadata["strategy"] == "large"


@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
def test_no_eligible_candidate_is_a_failed_result(monkeypatch, loss):
    script = [("LARGE", [_NAN_RESIDUAL]), ("STANDARD", [_NAN_RESIDUAL])]
    assert not _scripted(monkeypatch, script, loss).success


def test_a_non_finite_native_objective_is_not_a_success(monkeypatch):
    native = SimpleNamespace(x=np.array(_BEST), pcov=np.eye(2), cost=np.inf, fun=None)
    assert not _scripted(monkeypatch, [("STANDARD", [native])], "soft_l1").success
    assert _scripted(monkeypatch, [("STANDARD", [native])], "linear").success


def test_a_non_finite_native_objective_in_a_tuple_info_is_not_a_success(monkeypatch):
    # Hardening: no nlsq backend returns (popt, pcov, info); the info's cost is still read.
    native = (np.array(_BEST), np.eye(2), {"cost": np.inf})
    result = _scripted(monkeypatch, [("STANDARD", [native])], "soft_l1")
    assert not result.success and result.metadata.get("candidate_ineligible")
    assert _scripted(monkeypatch, [("STANDARD", [native])], "linear").success


def _budget_stop(free):
    """A raw solve at ``free`` that ran out of its evaluation budget (status 0)."""
    fun = np.asarray(_data_rows(np.array([free[0], _HELD, free[1]])), dtype=np.float64)
    return {**_native(free, fun), "success": False, "status": 0, "message": "max_nfev"}


@pytest.mark.parametrize(
    ("loss", "kept", "tier"), [("soft_l1", _POOR, "large"), ("linear", (2.4, 0.5), "standard")]
)
def test_a_budget_stop_does_not_displace_a_better_earlier_tier_under_a_robust_loss(
    monkeypatch, loss, kept, tier
):
    # The STANDARD budget stop has the higher data cost; the cascade stops there either way
    # (STREAMING, which would succeed at _BEST, is never reached).
    script = [("LARGE", [_POOR]), ("STANDARD", [_budget_stop((2.4, 0.5))]), ("STREAMING", [_BEST])]
    result = _scripted(monkeypatch, script, loss)
    assert not result.success
    assert _free(result) == pytest.approx(kept) and result.metadata["strategy"] == tier
    assert (result.convergence_reason == "max_iter") is (loss == "linear")


def test_a_valid_retry_replaces_an_invalid_first_attempt_in_the_same_tier(monkeypatch):
    script = [("LARGE", [_NAN_RESIDUAL, _POOR])]
    result = _scripted(monkeypatch, script, "soft_l1", max_retries=2)
    assert not result.success and _free(result) == pytest.approx(_POOR)


@pytest.mark.parametrize("invalid", [_NAN_RESIDUAL, (np.nan, np.nan)], ids=["residual", "params"])
def test_a_complete_poor_fit_survives_a_later_invalid_retry(monkeypatch, invalid):
    script = [("LARGE", [_POOR, invalid])]
    result = _scripted(monkeypatch, script, "soft_l1", max_retries=2)
    assert not result.success and _free(result) == pytest.approx(_POOR)


def test_linear_loss_keeps_the_last_attempt_as_before(monkeypatch):
    script = [("LARGE", [_POOR, (np.nan, np.nan)])]
    result = _scripted(monkeypatch, script, "linear", max_retries=2)
    assert not result.success and np.isnan(_free(result)).all()


@pytest.mark.parametrize(("loss", "kept"), [("soft_l1", _BEST), ("linear", _POOR)])
def test_same_tier_retries_keep_the_lower_data_cost_under_a_robust_loss(monkeypatch, loss, kept):
    # both retries are eligible; the earlier one has the lower data-only cost (0). Under a
    # robust loss it is kept; under linear the last attempt still wins.
    script = [("LARGE", [_BEST, _POOR])]
    result = _scripted(monkeypatch, script, loss, max_retries=2, poor=True)
    assert _free(result) == pytest.approx(kept)


def test_a_dropped_chunk_result_ranks_below_a_complete_poor_fit(monkeypatch):
    """The partial LARGE fit has the lower cost, but is not this problem's solution."""
    from tests.optimization import test_large_tier_dropped_chunks as dropped
    from xpcsjax.optimization.nlsq import heterodyne_adapter as ad

    real_call_tier = ad.NLSQWrapper._call_tier

    def call_tier(self, *, tier, **kwargs):
        if tier == ad.NLSQStrategy.STANDARD:  # no progress: complete, poor, far from the data
            return kwargs["p0"], np.eye(2)
        return real_call_tier(self, tier=tier, **kwargs)

    monkeypatch.setattr(ad.NLSQWrapper, "_call_tier", call_tier)
    result, _ = dropped._wrapper_large_tier(monkeypatch)
    assert not result.success and "dropped_chunks" not in result.metadata
    np.testing.assert_allclose(result.parameters, [1.0, 1.0])
