"""Audit round 4 (batch B) regression tests."""

from __future__ import annotations

import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

# --- index 0: standard path re-raises per_angle_mode config rejections ------------------


def _patched_fit(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    def _boom(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise exc

    monkeypatch.setattr(NLSQWrapper, "fit", _boom)


def test_standard_path_reraises_unknown_per_angle_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    _patched_fit(
        monkeypatch,
        ValueError("unknown per_angle_mode 'bogus'; valid: constant, averaged, individual, auto"),
    )
    cm = ConfigManager(config_override=_config("laminar_flow"))
    with pytest.raises(ValueError, match="per_angle_mode"):
        fit_nlsq_jax(_synthetic_data("laminar_flow"), cm, use_adapter=False)


def test_standard_path_solver_value_error_is_failed_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patched_fit(monkeypatch, ValueError("singular jacobian"))
    cm = ConfigManager(config_override=_config("laminar_flow"))
    result = fit_nlsq_jax(_synthetic_data("laminar_flow"), cm, use_adapter=False)
    assert result.convergence_status == "failed"


# --- index 5: (popt, None) tuple gets an all-NaN placeholder covariance -----------------


@pytest.mark.parametrize("make", [lambda p: (p, None), lambda p: (p, None, {"success": True})])
def test_normalize_tuple_missing_covariance_is_placeholder(make) -> None:  # type: ignore[no-untyped-def]
    import numpy as np

    from xpcsjax.optimization.nlsq.result_builder import normalize_nlsq_result

    popt, pcov, info = normalize_nlsq_result(make(np.array([1.0, 2.0])))
    assert pcov.shape == (2, 2) and np.isnan(pcov).all()
    assert info["covariance_is_placeholder"] is True


# --- index 13: per-layer from_dict/from_config treat explicit YAML null as the default --


def test_layer_configs_null_values_use_defaults() -> None:
    from xpcsjax.optimization.nlsq.adaptive_regularization import AdaptiveRegularizationConfig
    from xpcsjax.optimization.nlsq.gradient_monitor import GradientMonitorConfig
    from xpcsjax.optimization.nlsq.hierarchical import HierarchicalConfig
    from xpcsjax.optimization.nlsq.shear_weighting import ShearWeightingConfig

    assert HierarchicalConfig.from_dict({"enable": None}).enable is True
    assert HierarchicalConfig.from_dict({"log_stage_transitions": None}).log_stage_transitions
    assert GradientMonitorConfig.from_dict({"enable": None}).enable is True
    assert GradientMonitorConfig.from_dict({"response": None}).response_mode == "hierarchical"
    assert AdaptiveRegularizationConfig.from_dict({"enable": None}).enable is True
    assert AdaptiveRegularizationConfig.from_dict({"mode": None}).mode == "relative"
    assert ShearWeightingConfig.from_config({"shear_weighting": None}).enable is True
    assert ShearWeightingConfig.from_config({"shear_weighting": {"enable": None}}).enable is True
    assert ShearWeightingConfig.from_config({"shear_weighting": {"normalize": None}}).normalize
    # An explicit False is still honoured.
    assert HierarchicalConfig.from_dict({"enable": False}).enable is False


# --- index 14: n_starts=0 with custom starts must not crash screening -------------------


def _ok_fit(data, start):  # type: ignore[no-untyped-def]
    from xpcsjax.optimization.nlsq.multistart import SingleStartResult

    return SingleStartResult(
        start_idx=0, initial_params=start, final_params=start, chi_squared=1.0, success=True
    )


def test_screen_starts_empty_input_returns_empty() -> None:
    import numpy as np

    from xpcsjax.optimization.nlsq.multistart import screen_starts

    kept, costs = screen_starts(lambda p: 1.0, np.empty((0, 3)))
    assert kept.shape == (0, 3) and costs.shape == (0,)


def test_multistart_custom_only_with_screening_runs() -> None:
    import numpy as np

    from xpcsjax.optimization.nlsq.multistart import MultiStartConfig, run_multistart_nlsq

    cfg = MultiStartConfig(n_starts=0, use_screening=True, n_workers=1)
    bounds = np.array([[0.0, 1.0], [0.0, 2.0]])
    res = run_multistart_nlsq(
        {"phi": np.zeros(3)},
        bounds,
        cfg,
        _ok_fit,
        cost_func=lambda p: 1.0,
        custom_starts=[[0.5, 1.0]],
    )
    assert res.best.success


def test_multistart_all_custom_starts_invalid_raises_value_error() -> None:
    import numpy as np

    from xpcsjax.optimization.nlsq.multistart import MultiStartConfig, run_multistart_nlsq

    cfg = MultiStartConfig(n_starts=0, use_screening=False, n_workers=1)
    bounds = np.array([[0.0, 1.0], [0.0, 2.0]])
    with pytest.raises(ValueError, match="starting point"):
        run_multistart_nlsq(
            {"phi": np.zeros(3)}, bounds, cfg, _ok_fit, custom_starts=[[0.5, 1.0, 9.0]]
        )


# --- index 16: pickle/executor-error fallbacks kill running workers ---------------------


@pytest.mark.parametrize("fail_on", ["result", "submit"])
def test_pool_fallbacks_kill_workers_before_sequential_rerun(
    monkeypatch: pytest.MonkeyPatch, fail_on: str
) -> None:
    from concurrent.futures import Future

    import numpy as np

    from xpcsjax.optimization.nlsq import multistart
    from xpcsjax.optimization.nlsq.progress import MultiStartProgressTracker

    killed: list[object] = []

    class _FakeExecutor:
        def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
            pass

        def submit(self, fn, *args):  # type: ignore[no-untyped-def]
            if fail_on == "submit":
                raise RuntimeError("executor broke")
            fut: Future = Future()
            fut.set_exception(RuntimeError("Can't pickle local object"))
            return fut

        def shutdown(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
            pass

    monkeypatch.setattr(multistart, "ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(multistart, "_kill_stalled_pool", killed.append)
    starts = np.array([[0.1, 0.2], [0.3, 0.4]])
    with MultiStartProgressTracker(n_starts=2, enable_progress_bar=False, verbose=False) as prog:
        results = multistart._run_parallel_with_progress(
            lambda idx, s: _ok_fit(None, s), starts, 2, prog
        )
    assert len(results) == 2  # sequential rerun happened
    assert len(killed) == 1  # and the pool was killed first


# --- index 19: create_angle_stratified_data on empty input ------------------------------


def test_create_angle_stratified_data_empty_input() -> None:
    import numpy as np

    from xpcsjax.optimization.nlsq.strategies.chunking import create_angle_stratified_data

    e = np.empty(0)
    phi, t1, t2, g2, sizes = create_angle_stratified_data(e, e, e, e)
    assert len(phi) == len(t1) == len(t2) == len(g2) == 0
    assert sizes == []
