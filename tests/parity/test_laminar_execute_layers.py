"""Laminar stratified-LS ``execute_layers`` (Phase 3 step 11) — direct-call oracle.

The laminar mirror of the heterodyne gated L2/L3 execution lives in
``strategies/stratified_ls.py::fit_with_stratified_least_squares``. C020-scale
individual fits (53 params, 23 M points) route to the OUT_OF_CORE path on memory
(verified: peak ~59 GB > threshold), so they do NOT exercise the stratified-LS
path. This oracle therefore calls ``fit_with_stratified_least_squares`` DIRECTLY
on a synthetic ``laminar_flow`` dataset — the function the mirror lives in —
bypassing the wrapper's memory router.

It asserts the hardware-robust MECHANISM contract (cross-platform safe — the
executed-path *numerics* are CPU-microarch specific, see
``project_heterodyne-engine-route-platform-fragility``, but whether L2 fires /
keep-better holds / markers are honest is structural):

* **flag OFF (default):** the single ``least_squares`` solve is the result — no
  L2 (no ``"hierarchical"`` key), honest inactive markers, byte-identical path.
* **flag ON:** L2 executes via the controller's hierarchical optimizer
  (``"hierarchical"`` present, ``execute_layers_status == "executed"``) and the
  keep-better guard holds (data-only cost never worse than the flag-OFF baseline
  beyond tol, measured in the configured ``loss``); L3 (``regularization``) rides inside when
  configured.
* **objective separation:** the reported ``final_cost`` is the data-only SSR
  (penalty rows never contaminate it).
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from tests.optimization._loss_spy import configured_cost_of, record_nlsq_calls

# The synthetic data is self-consistent g2 *at truth* (see ``_build_laminar_stratified_data``),
# so a converged fit drives residuals → 0 and the Jacobian becomes rank-deficient. Upstream
# ``nlsq``'s stability guard then correctly reports ``Ill-conditioned Jacobian (condition
# number: inf)``. That warning is an expected consequence of the noise-free perfect-fit
# scenario these mechanism oracles deliberately construct — not an xpcsjax defect — so it is
# filtered here (message-prefix match, decoupled from upstream's exact wording).
pytestmark = pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian")

_NAMES = ["D0", "alpha", "D_offset", "gamma_dot_t0", "beta", "gamma_dot_t_offset", "phi0"]
_LOG = logging.getLogger("test_laminar_execute_layers")


def _build_laminar_stratified_data():
    """Synthetic ≥-chunk laminar dataset: 5 angles, self-consistent g2 at truth."""
    from xpcsjax.config import ConfigManager
    from xpcsjax.core.homodyne_model import HomodyneModel

    phi = np.array([0.0, 36.0, 72.0, 108.0, 144.0], dtype=np.float64)
    n_t = 12
    t = np.linspace(0.0, float(n_t - 1), n_t, dtype=np.float64)
    true = np.array([1000.0, 0.5, 10.0, 0.01, 0.0, 0.0, 0.0], dtype=np.float64)

    cfg = ConfigManager(
        config_override={
            "analysis_mode": "laminar_flow",
            "analyzer_parameters": {
                "dt": 0.1,
                "start_frame": 1,
                "end_frame": n_t,
                "frame_step": 1,
                "time_unit": "seconds",
                "scattering": {"wavevector_q": 0.0237},
                "geometry": {"stator_rotor_gap": 2000000},
            },
            "initial_parameters": {"parameter_names": _NAMES, "values": true.tolist()},
        }
    )
    model = HomodyneModel(cfg.config)
    c2 = np.asarray(model.compute_c2(true, phi, contrast=0.3, offset=1.0), dtype=np.float64)

    pf, t1f, t2f, g2f = [], [], [], []
    for i, p in enumerate(phi):
        for a in range(n_t):
            for b in range(n_t):
                pf.append(p)
                t1f.append(t[a])
                t2f.append(t[b])
                g2f.append(c2[i, a, b])
    pf = np.array(pf)
    t1f = np.array(t1f)
    t2f = np.array(t2f)
    g2f = np.array(g2f)
    strat = SimpleNamespace(
        phi_flat=pf,
        t1_flat=t1f,
        t2_flat=t2f,
        g2_flat=g2f,
        phi=np.unique(pf),
        t1=np.unique(t1f),
        t2=np.unique(t2f),
        g2=g2f,
        sigma=np.ones((len(phi), n_t, n_t)),
        q=0.0237,
        L=2000000.0,
        dt=0.1,
        stratification_diagnostics=None,
        chunk_sizes=None,
    )
    n_phi = len(phi)
    init = np.concatenate([np.full(n_phi, 0.3), np.full(n_phi, 1.0), true])  # [c|o|physics]
    lower = np.concatenate(
        [np.zeros(2 * n_phi), np.array([1e-6, -2.0, -50.0, -1.0, -2.0, -50.0, -180.0])]
    )
    upper = np.concatenate(
        [np.full(2 * n_phi, 5.0), np.array([1e5, 2.0, 50.0, 1.0, 2.0, 50.0, 180.0])]
    )
    return strat, init, (lower, upper), n_phi


def _fit(
    execute_layers: bool,
    *,
    regularization: bool = True,
    nlsq_config: dict | None = None,
    loss: str | None = None,
):
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
        fit_with_stratified_least_squares,
    )

    strat, init, bounds, _n_phi = _build_laminar_stratified_data()
    ad = {
        "enable": True,
        "per_angle_mode": "individual",
        "execute_layers": execute_layers,
        "hierarchical": {
            "enable": True,
            "max_outer_iterations": 2,
            "physical_max_iterations": 30,
            "per_angle_max_iterations": 20,
        },
    }
    # ``regularization_mode`` defaults to "relative" (L3 active); "none" is the
    # explicit opt-out (``regularization.enable: false`` maps onto it).
    ad["regularization"] = (
        {"enable": True, "mode": "relative", "lambda": 1.0} if regularization else {"mode": "none"}
    )
    popt, _pcov, info = fit_with_stratified_least_squares(
        strat,
        True,
        _NAMES,
        init,
        bounds,
        _LOG,
        target_chunk_size=2000,
        anti_degeneracy_config=ad,
        nlsq_config_dict=(
            {"max_iterations": 100, **({} if loss is None else {"loss": loss})}
            if nlsq_config is None
            else nlsq_config
        ),
        analysis_mode=AnalysisMode.LAMINAR_FLOW,
    )
    return popt, info


def test_info_threads_convergence_reason_and_status():
    """R2a: the stratified-LS ``info`` carries the SciPy termination reason + status
    so the wrapper can grade a max_nfev-limited good-chi^2 solve as ``max_iter``
    instead of a blanket ``failed`` (parity with the heterodyne path)."""
    _popt, info = _fit(execute_layers=False)
    assert "convergence_reason" in info
    assert isinstance(info["convergence_reason"], str)
    assert "status" in info  # SciPy/NLSQ termination code (int or None)


def test_flag_off_is_single_solve_no_l2():
    """Flag OFF: no L2 executes; honest inactive markers (byte-identical path)."""
    popt, info = _fit(execute_layers=False)
    ad = info.get("anti_degeneracy", {})
    assert "hierarchical" not in ad  # wrapper derives hierarchical_active from this
    assert "execute_layers_status" not in ad
    assert len(popt) == 17  # 2*5 + 7, individual layout


def _off_and_on(loss: str, *, regularization: bool):
    """Flag-off and flag-on fits plus ``cost(parameters, loss)`` of the data-only baseline residual."""
    with record_nlsq_calls() as calls:
        popt_off, info_off = _fit(False, regularization=regularization, loss=loss)
    cost = configured_cost_of(calls)
    popt_on, info_on = _fit(True, regularization=regularization, loss=loss)
    # The replayed residual is the data-only one: it reproduces the published plain SSR.
    assert cost(popt_off, "linear") == pytest.approx(info_off["final_cost"], rel=1e-6)
    return (popt_off, info_off), (popt_on, info_on), cost


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_flag_on_executes_l2_and_l3_keep_better(loss):
    """Flag ON: L2 executes (+ L3), keep-better holds in the configured loss, objective data-only."""
    (popt_off, _info_off), (popt_on, info_on), cost = _off_and_on(loss, regularization=True)

    ad_on = info_on["anti_degeneracy"]
    # L2 executed via the controller's hierarchical optimizer (the candidate was kept).
    assert "hierarchical" in ad_on
    assert ad_on["execute_layers_status"] in ("executed", "executed_not_converged")
    assert ad_on["execute_layers_kind"] == "L2_hierarchical"
    assert "execute_layers_converged" in ad_on
    # L3 rode inside the L2 scalar loss.
    assert "regularization" in ad_on
    # NaN-placeholder covariance flagged on the accepted L2 branch (no identity).
    assert ad_on.get("covariance_is_placeholder") is True
    # Keep-better: the data-only cost in the configured loss is never worse than baseline.
    assert cost(popt_on, loss) <= cost(popt_off, loss) * (1.0 + 1e-3)
    assert len(popt_on) == 17
    assert np.isfinite(info_on["final_cost"])


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_flag_on_l2_without_l3(loss):
    """L2 alone (no regularization configured) still executes and keeps better."""
    (popt_off, _info_off), (popt_on, info_on), cost = _off_and_on(loss, regularization=False)
    ad_on = info_on["anti_degeneracy"]
    assert "hierarchical" in ad_on
    assert "regularization" not in ad_on  # L3 not configured
    assert cost(popt_on, loss) <= cost(popt_off, loss) * (1.0 + 1e-3)


@pytest.mark.parametrize("baseline_usable", [True, False])
def test_an_unusable_baseline_never_blocks_an_eligible_l2_candidate(monkeypatch, baseline_usable):
    """Under soft_l1 a baseline with a non-finite native cost ranks last at the L2 gate.

    The stub L2 candidate is finite but worse than the baseline on data cost, so a usable
    baseline rejects it and only an unusable one lets it through.
    """
    from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer
    from xpcsjax.optimization.nlsq.strategies import stratified_ls as sls

    real_ls = sls.LeastSquares.least_squares

    def solve(self, **kwargs):
        result = real_ls(self, **kwargs)
        if not baseline_usable:
            result["cost"] = np.inf  # every solve, polish restarts included
        return result

    def worse(self, *, p0, bounds, **_kwargs):
        x = np.clip(np.asarray(p0) * 1.05, bounds[0], bounds[1])
        return SimpleNamespace(x=x, n_outer_iterations=1, success=True)

    monkeypatch.setattr(sls.LeastSquares, "least_squares", solve)
    monkeypatch.setattr(HierarchicalOptimizer, "fit", worse)
    _popt, info = _fit(True, regularization=False, loss="soft_l1")
    ad = info["anti_degeneracy"]
    assert (ad.get("execute_layers_kind") == "L2_hierarchical") is (not baseline_usable)
    if baseline_usable:
        assert ad["execute_layers_status"] == "attempted_but_rejected"


@pytest.mark.parametrize("poisoned", [False, True])
def test_an_l2_candidate_with_a_non_finite_objective_is_never_kept(monkeypatch, poisoned):
    """The L2 layer reports its own objective; a non-finite one makes the candidate ineligible."""
    import dataclasses

    from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer

    real_fit = HierarchicalOptimizer.fit

    def fit(self, *args, **kwargs):
        result = real_fit(self, *args, **kwargs)
        return dataclasses.replace(result, fun=float("inf")) if poisoned else result

    monkeypatch.setattr(HierarchicalOptimizer, "fit", fit)
    _popt, info = _fit(True, regularization=False, loss="soft_l1")
    ad = info["anti_degeneracy"]
    assert (ad.get("execute_layers_kind") == "L2_hierarchical") is (not poisoned)


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 10**400, "oops"])
@pytest.mark.parametrize("key", ["max_iterations", "ftol", "xtol", "gtol", "tolerance"])
def test_unrepresentable_solver_options_use_the_local_defaults(key, bad):
    """Raw YAML numerics must not abort the stratified solve (A51)."""
    popt, info = _fit(
        False,
        nlsq_config={"max_iterations": 100, key: bad} if key != "max_iterations" else {key: bad},
    )
    assert np.all(np.isfinite(popt)) and info is not None
