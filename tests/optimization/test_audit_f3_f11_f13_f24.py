"""Regressions: multistart batch deadline, uncached adapter model, adapter iterations, recovery cost."""

import logging
from concurrent.futures import Future

import numpy as np

from xpcsjax.optimization.nlsq import multistart as ms
from xpcsjax.optimization.nlsq.fallback_chain import OptimizationStrategy
from xpcsjax.optimization.nlsq.recovery import execute_with_recovery


def test_f3_batch_deadline_scales_with_rounds_of_tasks(monkeypatch):
    """_WORKER_TIMEOUT is per round: 5 starts on 2 workers need 3 rounds."""
    seen = {}

    class _Pool:
        def __init__(self, *a, **k):
            pass

        def submit(self, fn, *args):
            f: Future = Future()
            f.set_result(fn(*args))
            return f

        def shutdown(self, *a, **k):
            pass

    real = ms.as_completed

    def spy(fs, timeout=None):
        seen["timeout"] = timeout
        return real(fs, timeout=timeout)

    monkeypatch.setattr(ms, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(ms, "as_completed", spy)

    def opt(idx, start):
        return ms.SingleStartResult(
            start_idx=idx, initial_params=start, final_params=start, chi_squared=1.0, success=True
        )

    class _Progress:
        def update(self, **_k):
            pass

    starts = np.zeros((5, 2))
    out = ms._run_parallel_with_progress(opt, starts, 2, _Progress())
    assert len(out) == 5
    assert seen["timeout"] == ms._WORKER_TIMEOUT * 3


def test_f11_uncached_adapter_model_is_jax_traceable_and_matches_the_cached_one():
    import jax
    import jax.numpy as jnp

    from xpcsjax.optimization.nlsq.adapter import AdapterConfig, NLSQAdapter

    dt = 0.5
    data = {
        "t1": dt * np.arange(3),
        "t2": dt * np.arange(3),
        "phi": np.array([0.0, 90.0]),
        "q": 0.01,
        "dt": dt,
        "L": 1.0,
    }
    # columns: t1, t2, phi index
    xdata = np.array([[0.0, dt, 0.0], [dt, 2 * dt, 1.0], [0.0, 2 * dt, 1.0]])
    # contrast x2, offset x2, D0, alpha, D_offset
    params = jnp.array([0.5, 0.4, 1.0, 1.1, 100.0, 0.5, 1.0])
    outputs = {}
    for cached in (False, True):
        adapter = NLSQAdapter(config=AdapterConfig(enable_cache=cached, enable_jit=False))
        model_func, _, _ = adapter._build_model_function(
            data=data,
            config={"analyzer_parameters": {"dt": dt}},
            analysis_mode="static_isotropic",
            per_angle_scaling=True,
            n_phi=2,
        )
        if cached:
            outputs[cached] = np.asarray(model_func(jnp.asarray(xdata), *params))
        else:
            outputs[cached] = np.asarray(jax.jit(lambda p, f=model_func: f(xdata, *p))(params))

    assert outputs[False].shape == (3,)
    np.testing.assert_allclose(outputs[False], outputs[True], rtol=1e-12)


def test_f13_adapter_reports_solver_iterations_not_nfev():
    from xpcsjax.optimization.nlsq.adapter import AdapterConfig, NLSQAdapter

    adapter = NLSQAdapter(config=AdapterConfig(enable_cache=False, enable_jit=False))
    res = adapter._convert_nlsq_result(
        np.array([1.0, 2.0]),
        np.eye(2),
        {"nit": 5, "nfev": 20, "cost": 1.0, "success": True},
        n_data=10,
        execution_time=0.1,
    )
    assert res.iterations == 5


def test_f24_model_function_branch_initial_cost_is_residual_cost():
    x = np.arange(4.0)
    y = 2.0 + 3.0 * x
    solver = lambda *_a, **_k: (np.array([2.0, 3.0]), np.eye(2))  # noqa: E731
    _, _, info, _, _ = execute_with_recovery(
        lambda x, a, b: a + b * x,
        x,
        y,
        np.array([1.0, 1.0]),
        None,
        OptimizationStrategy.LARGE,
        logging.getLogger("test_f24"),
        "linear",
        "jac",
        lambda result, _s: (*result, {"success": True}),
        solver,
        solver,
    )
    expected = 0.5 * np.sum((1.0 + 1.0 * x - y) ** 2)
    np.testing.assert_allclose(info["initial_cost"], expected, rtol=1e-12)
