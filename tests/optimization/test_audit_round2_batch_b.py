"""Regressions for the second-round audit findings (multistart, wrapper, core, L3, L-controller)."""

from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import numpy as np

from xpcsjax.optimization.nlsq import multistart as ms


def test_broken_process_pool_triggers_sequential_rerun(monkeypatch):
    """A dead worker breaks every pending future; unfinished starts must be rerun, not failed."""

    class _Pool:
        def __init__(self, *a, **k):
            pass

        def submit(self, fn, idx, start):
            f: Future = Future()
            if idx == 0:
                f.set_result(fn(idx, start))
            else:
                f.set_exception(BrokenProcessPool("A process in the process pool died"))
            return f

        def shutdown(self, *a, **k):
            pass

    monkeypatch.setattr(ms, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(ms, "_kill_stalled_pool", lambda executor: None)

    def opt(idx, start):
        return ms.SingleStartResult(
            start_idx=idx, initial_params=start, final_params=start, chi_squared=1.0, success=True
        )

    class _Progress:
        def update(self, **_k):
            pass

    out = ms._run_parallel_with_progress(opt, np.zeros((3, 2)), 2, _Progress())
    assert [r.start_idx for r in out] == [0, 1, 2]
    assert all(r.success for r in out)


def test_auto_worker_count_follows_cpu_affinity(monkeypatch):
    """Auto mode must not oversubscribe a cpuset: 2 allowed CPUs of a 64-CPU host -> 2 workers."""
    monkeypatch.setattr(ms.os, "cpu_count", lambda: 64)
    monkeypatch.setattr(ms.os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    assert ms.get_n_workers(ms.MultiStartConfig(n_workers=0), 100) == 2


def test_wrapper_null_loss_takes_the_default(monkeypatch):
    """An explicit ``loss: null`` must reach the solver as ``soft_l1``, not None."""
    from tests.optimization import test_fixed_parameters_integration as base
    from xpcsjax.config import ConfigManager
    from xpcsjax.optimization.nlsq import wrapper as wrapper_module
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax

    seen = []
    original = wrapper_module.NLSQWrapper._execute_optimization_with_fallback

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("loss_name"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "_execute_optimization_with_fallback", spy)
    config = ConfigManager(
        config_override=base._config(
            "static_anisotropic", extra_top={"optimization": {"nlsq": {"loss": None}}}
        )
    )
    fit_nlsq_jax(
        base._synthetic_data("static_anisotropic", n_t=10, n_phi=2), config, use_adapter=False
    )
    assert seen == ["soft_l1"]


def test_get_analysis_mode_reads_a_plain_dict_config():
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.core import _get_analysis_mode

    assert _get_analysis_mode({"analysis_mode": "laminar_flow"}) == AnalysisMode.LAMINAR_FLOW
    assert _get_analysis_mode({}) == AnalysisMode.STATIC_ISOTROPIC


def test_sequential_path_downgrades_good_quality_when_chi2_is_not_finite(monkeypatch):
    """Success rate alone says 'good'; a non-finite reduced chi-squared must not raise."""
    import xpcsjax.optimization.nlsq.wrapper as wrapper_mod
    from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
    from xpcsjax.config import ConfigManager
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
    from xpcsjax.optimization.nlsq.strategies.sequential import SequentialResult

    config = _config(
        "laminar_flow",
        extra_top={"optimization": {"stratification": {"force_sequential_fallback": True}}},
    )

    def _fake_sequential(**kwargs):
        p0 = np.array(kwargs["initial_params"], dtype=np.float64)
        return SequentialResult(
            combined_parameters=p0,
            combined_covariance=np.eye(p0.shape[0]) * 5e-3,
            per_angle_results=[{"phi_angle": 0.0, "n_iterations": 3, "success": True}],
            n_angles_optimized=1,
            n_angles_failed=0,
            total_cost=1.0,
            success_rate=1.0,
        )

    monkeypatch.setattr(wrapper_mod, "optimize_per_angle_sequential", _fake_sequential)
    monkeypatch.setattr(wrapper_mod, "_safe_reduced_chi_squared", lambda *a, **k: float("nan"))

    result = fit_nlsq_jax(
        _synthetic_data("laminar_flow"), ConfigManager(config_override=config), use_adapter=False
    )
    assert result.quality_flag == "unknown"


def test_theoretical_fits_solver_scaling_follows_sorted_phi_slots(monkeypatch):
    """Scaling slots are sorted-phi; rows are in data order, so row 0 (phi=45) gets slot 1."""
    from xpcsjax.optimization.nlsq import fit_computation

    class _StopError(Exception):
        pass

    n_t = 4
    t1, t2 = np.meshgrid(np.arange(n_t) * 0.125, np.arange(n_t) * 0.125, indexing="ij")
    data = {
        "phi_angles_list": np.array([45.0, 0.0]),
        "c2_exp": np.ones((2, n_t, n_t)),
        "t1": t1,
        "t2": t2,
    }
    physical = np.array([1.0e3, 0.5, 10.0, 1.0e-3, 0.5, 0.0, 0.0])
    params = np.concatenate([[0.5, 0.9], [1.0, 1.1], physical])  # slot 0 = phi 0, slot 1 = phi 45
    config = {"analyzer_parameters": {"dt": 0.125, "geometry": {"stator_rotor_gap": 2.0e6}}}
    seen: dict = {}

    def spy(**kwargs):
        seen["contrasts"] = np.asarray(kwargs["contrasts"])
        seen["offsets"] = np.asarray(kwargs["offsets"])
        raise _StopError

    monkeypatch.setattr(fit_computation, "compute_g2_batch", lambda **k: np.ones((2, n_t, n_t)))
    monkeypatch.setattr(fit_computation, "compute_g2_batch_with_per_angle_scaling", spy)
    try:
        fit_computation.compute_theoretical_fits(
            SimpleNamespace(parameters=params),
            data,
            {"q": 0.01},
            config=config,
            include_solver_surface=True,
        )
    except _StopError:
        pass
    np.testing.assert_array_equal(seen["contrasts"], [0.9, 0.5])
    np.testing.assert_array_equal(seen["offsets"], [1.1, 1.0])


def test_l3_numpy_gradient_matches_jax_for_near_zero_mean_group():
    import jax
    import jax.numpy as jnp

    from xpcsjax.optimization.nlsq.adaptive_regularization import (
        AdaptiveRegularizationConfig,
        AdaptiveRegularizer,
    )

    reg = AdaptiveRegularizer(
        AdaptiveRegularizationConfig(enable=True, mode="relative", group_indices=[(0, 4)]),
        n_phi=4,
    )
    params = np.array([0.3, -0.1, -0.3, 0.1])  # mean exactly 0, nonzero spread
    mse, n_points = 0.04, 1000
    expected = jax.grad(lambda p: reg.compute_regularization_jax(p, jnp.asarray(mse), n_points))(
        jnp.asarray(params)
    )
    got = reg.compute_regularization_gradient(params, mse, n_points)
    assert np.any(got != 0.0)
    np.testing.assert_allclose(got, np.asarray(expected), rtol=1e-10)


def test_anti_degeneracy_config_null_scalars_take_defaults():
    from xpcsjax.optimization.nlsq.anti_degeneracy_controller import AntiDegeneracyConfig

    nulls = AntiDegeneracyConfig.from_dict(
        {
            "enable": None,
            "per_angle_mode": None,
            "hierarchical": {"enable": None},
            "gradient_monitoring": {"enable": None, "response": None},
            "shear_weighting": {"enable": None, "normalize": None},
        }
    )
    assert nulls == AntiDegeneracyConfig.from_dict({})


def test_sequential_slices_full_length_diff_step_and_f_scale_for_held_slots(monkeypatch):
    from xpcsjax.optimization.nlsq.strategies import sequential as seq

    seen: dict = {}

    def solve(subset, residual_func, initial_params, bounds, **kwargs):
        seen.update(kwargs)
        n = len(initial_params)
        return {
            "parameters": np.asarray(initial_params),
            "covariance": np.eye(n),
            "cost": 1.0,
            "success": True,
            "n_iterations": 1,
            "message": "",
            "n_points": subset.n_points,
            "phi_angle": subset.phi_angle,
            "jac_initial_norms": None,
            "jac_final_norms": None,
        }

    monkeypatch.setattr(seq, "optimize_single_angle", solve)
    t = np.linspace(0.0, 1.0, 12)
    seq.optimize_per_angle_sequential(
        phi=np.zeros(12),
        t1=t,
        t2=t,
        g2_exp=t,
        residual_func=lambda params, *args: t,
        initial_params=np.array([1.0, 2.0, 3.0]),
        bounds=(np.array([0.0, 2.0, 0.0]), np.array([5.0, 2.0, 5.0])),  # slot 1 held
        diff_step=[1e-3, 2e-3, 3e-3],
        f_scale=[1.0, 2.0, 3.0],
    )
    np.testing.assert_array_equal(seen["diff_step"], [1e-3, 3e-3])
    np.testing.assert_array_equal(seen["f_scale"], [1.0, 3.0])
