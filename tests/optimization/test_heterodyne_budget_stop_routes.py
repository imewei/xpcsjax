"""A61 downstream: a finite candidate stopped on the evaluation budget is published as max_iter."""

import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.nlsq import heterodyne_adapter as adapter
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_multi_phi
from xpcsjax.optimization.nlsq.heterodyne_engine_route import fit_two_component_via_engine
from xpcsjax.optimization.nlsq.heterodyne_results import NLSQResult, is_budget_stop
from xpcsjax.optimization.nlsq.heterodyne_stratified_ls import (
    fit_heterodyne_stratified_least_squares,
)


def _result(**kw):
    base = dict(
        parameters=np.ones(2), parameter_names=["a", "b"], success=False, message="m",
        final_cost=0.1, convergence_reason="max_iter",
    )  # fmt: skip
    return NLSQResult(**{**base, **kw})


def test_is_budget_stop_needs_a_finite_unsuccessful_max_iter_candidate():
    assert is_budget_stop(_result())
    assert not is_budget_stop(_result(success=True))
    assert not is_budget_stop(_result(convergence_reason="failed"))
    assert not is_budget_stop(_result(parameters=np.array([1.0, np.nan])))
    assert not is_budget_stop(_result(final_cost=float("inf")))
    assert not is_budget_stop(None)


@pytest.fixture
def seen(monkeypatch):
    calls = []
    actual = adapter._run_curve_fit

    def record(**kwargs):
        result = actual(**kwargs)
        calls.append((result.success, result.status))
        return result

    monkeypatch.setattr(adapter, "_run_curve_fit", record)
    return calls


def _case(mode, n_t=8):
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=n_t)
    return model, c2, phi, NLSQConfig(per_angle_mode=mode, max_nfev=2, loss="linear")


@pytest.mark.parametrize("mode", ["averaged", "individual"])
def test_core_joint_keeps_the_budget_candidate_without_a_second_solve(mode, seen):
    model, c2, phi, cfg = _case(mode)
    result = fit_nlsq_multi_phi(model, c2, phi, cfg)
    assert seen and all(s == (False, 0) for s in seen)
    assert len(seen) == 1, "the wrapper must not repeat the same budget"
    assert result.convergence_status == "max_iter" and np.isfinite(result.chi_squared)


def test_core_constant_keeps_the_budget_candidate(seen):
    model, c2, phi, cfg = _case("constant", n_t=12)
    result = fit_nlsq_multi_phi(model, c2, phi, cfg)
    assert len(seen) == 1
    assert result.convergence_status == "max_iter" and np.isfinite(result.chi_squared)


@pytest.mark.parametrize("mode", ["averaged", "individual"])
def test_engine_route_grades_the_budget_candidate_as_max_iter(mode, seen):
    model, c2, phi, cfg = _case(mode)
    result = fit_two_component_via_engine(model, c2, phi, cfg)
    assert seen and all(s == (False, 0) for s in seen)
    assert result.convergence_status == "max_iter" and np.isfinite(result.chi_squared)


def test_stratified_public_result_is_max_iter(seen):
    model, c2, phi, cfg = _case("averaged")
    result = fit_heterodyne_stratified_least_squares(
        model=model, c2=c2, phi=phi, config=cfg, weights=None, shuffle=False
    )
    assert result.convergence_status == "max_iter" and np.isfinite(result.chi_squared)


def _tier_fit(monkeypatch, max_nfev):
    from types import SimpleNamespace

    import jax.numpy as jnp

    t = jnp.arange(64.0) / 16
    tiers = []
    actual = adapter.NLSQWrapper._call_tier

    def record(self, **kwargs):
        tiers.append(kwargs["tier"].value)
        return actual(self, **kwargs)

    decision = SimpleNamespace(strategy=adapter.NLSQStrategy.LARGE, reason="test starting tier")
    monkeypatch.setattr(adapter.NLSQWrapper, "_call_tier", record)
    monkeypatch.setattr(adapter, "select_nlsq_strategy", lambda *a, **k: decision)
    result = adapter.NLSQWrapper(["slope", "intercept"], max_retries=1).fit(
        lambda p: (2 * t + 1) - (p[0] * t + p[1]),
        np.array([0.2, 0.2]),
        (np.zeros(2), np.full(2, 3.0)),
        NLSQConfig(loss="linear", max_nfev=max_nfev),
    )
    return result, tiers


def test_wrapper_does_not_escalate_tiers_on_a_budget_stop(monkeypatch):
    result, tiers = _tier_fit(monkeypatch, max_nfev=2)
    assert tiers == ["large"]
    assert (result.success, result.convergence_reason) == (False, "max_iter")


def test_wrapper_still_escalates_tiers_on_a_genuine_failure(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(adapter.NLSQWrapper, "_call_tier", boom, raising=True)
    from types import SimpleNamespace

    monkeypatch.setattr(
        adapter,
        "select_nlsq_strategy",
        lambda *a, **k: SimpleNamespace(strategy=adapter.NLSQStrategy.LARGE, reason="t"),
    )
    import jax.numpy as jnp

    res = adapter.NLSQWrapper(["a", "b"], max_retries=1).fit(
        lambda p: jnp.ones(8) - p[0] - p[1],
        np.array([0.2, 0.2]),
        (np.zeros(2), np.full(2, 3.0)),
        NLSQConfig(loss="linear"),
    )
    assert not res.success and res.convergence_reason != "max_iter"


def test_single_angle_budget_stop_logs_max_iter_not_success(caplog):
    import logging

    from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_jax

    model, c2, phi = make_synthetic_two_component(n_phi=1, n_t=8)
    cfg = NLSQConfig(max_nfev=2, loss="linear")
    with caplog.at_level(logging.INFO):
        result = fit_nlsq_jax(model, c2[0], float(phi[0]), cfg, use_nlsq_library=False)
    text = caplog.text
    assert (result.success, result.convergence_reason) == (False, "max_iter")
    assert "optimization succeeded" not in text and "fallback succeeded" not in text
    assert "Status: MAX_ITER" in text and "Status: FAILED" not in text


@pytest.mark.parametrize(
    ("status", "success", "token"),
    [("converged", True, "SUCCESS"), ("max_iter", False, "MAX_ITER"), ("failed", False, "FAILED")],
)
def test_completion_line_keeps_the_public_status(status, success, token, caplog):
    import logging

    from xpcsjax.optimization.nlsq.heterodyne_core import log_heterodyne_completion

    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=8)
    cfg = NLSQConfig(per_angle_mode="averaged", max_nfev=2, loss="linear")
    result = fit_nlsq_multi_phi(model, c2, phi, cfg)
    result.convergence_status = status
    caplog.clear()
    with caplog.at_level(logging.INFO):
        log_heterodyne_completion(result, [], 0, 3)
    assert result.success is success
    status_lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Status:")]
    assert status_lines == [f"Status: {token}"]


@pytest.mark.parametrize("kind", ["cmaes", "multistart"])
@pytest.mark.parametrize("mode", ["averaged", "constant"])
def test_escape_that_keeps_the_budget_candidate_stays_max_iter(mode, kind, monkeypatch):
    from xpcsjax.optimization.nlsq import heterodyne_core as core

    # The global search finds nothing better, so the warm-start budget candidate is kept.
    monkeypatch.setattr(core, "_cmaes_joint_candidate", lambda *a, **k: (None, False))
    monkeypatch.setattr(core, "_multistart_joint_candidate", lambda *a, **k: (None, False, True))
    model, c2, phi, cfg = _case(mode, n_t=12)
    cfg.enable_cmaes = kind == "cmaes"
    cfg.multistart = kind == "multistart"
    result = fit_nlsq_multi_phi(model, c2, phi, cfg)
    assert result.nlsq_diagnostics["global_escape"] == f"{kind}_warmstart_kept"
    assert result.convergence_status == "max_iter" and np.isfinite(result.chi_squared)
