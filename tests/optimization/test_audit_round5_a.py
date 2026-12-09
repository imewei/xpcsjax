"""Regression tests for audit round 5, batch A (indices 1, 2, 3, 4, 6, 8, 9)."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

# --- index 1: negative phi indices are rejected -------------------------------------------


def test_quantile_scaling_rejects_negative_phi_index() -> None:
    from xpcsjax.core.heterodyne_scaling_utils import estimate_per_angle_scaling_from_quantile

    n = 6
    c2 = np.ones(n)
    t = np.arange(n, dtype=float)
    phi_idx = np.array([-1, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError, match="negative"):
        estimate_per_angle_scaling_from_quantile(c2, t, t, phi_idx, n_phi=2)


# --- index 2: the solver's max-nfev message maps to 'max_iter' -----------------------------


def test_convergence_status_recognises_max_function_evaluations() -> None:
    from xpcsjax.optimization.nlsq.result_builder import determine_convergence_status

    info = {"success": False, "message": "The maximum number of function evaluations is exceeded."}
    assert determine_convergence_status(info, None) == "max_iter"  # type: ignore[arg-type]


# --- index 3: the gap validator accepts numpy scalars like the dt validator ---------------


@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_gap_accepts_numpy_scalars(dtype: type) -> None:
    from xpcsjax.optimization.nlsq.core import _resolve_gap_for_local_fit

    cfg = {
        "analysis_mode": "laminar_flow",
        "analyzer_parameters": {"geometry": {"stator_rotor_gap": dtype(2000000)}},
    }
    assert _resolve_gap_for_local_fit(cfg) == 2000000.0


def test_gap_still_rejects_bool() -> None:
    from xpcsjax.config.instrument_settings import InstrumentSettingsError
    from xpcsjax.optimization.nlsq.core import _resolve_gap_for_local_fit

    cfg = {
        "analysis_mode": "laminar_flow",
        "analyzer_parameters": {"geometry": {"stator_rotor_gap": np.True_}},
    }
    with pytest.raises(InstrumentSettingsError):
        _resolve_gap_for_local_fit(cfg)


# --- index 4: stratification.enabled: null means 'auto' -----------------------------------


def test_stratification_enabled_null_is_auto() -> None:
    from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

    data = SimpleNamespace(phi=np.array([0.0, 0.0, 1.0, 1.0]), t1=np.arange(3.0), t2=np.arange(3.0))

    def verdict(enabled: Any) -> tuple[str, str]:
        cfg = SimpleNamespace(config={"optimization": {"stratification": {"enabled": enabled}}})
        return NLSQWrapper._stratification_verdict(data, True, cfg)[:2]

    # The forced branch carries its own reason string, so compare (verdict, reason).
    assert verdict(None) == verdict("auto")


# --- index 6: the throwaway native-order build is released before the solve ---------------


def test_stratified_ls_releases_first_residual_build(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
    from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as hsl
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    real = hsl.build_joint_pointwise_residual
    refs: list[weakref.ref[Any]] = []
    alive_at_second_build: list[bool] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("perm") is None and not refs:
            out = real(*args, **kwargs)
            refs.append(weakref.ref(out[1]))  # x_data0, the largest first-build array
            return out
        if not alive_at_second_build:
            gc.collect()
            alive_at_second_build.append(refs[0]() is not None)
        return real(*args, **kwargs)

    monkeypatch.setattr(hsl, "build_joint_pointwise_residual", spy)
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=20)
    cfg = NLSQConfig.from_dict({"analysis_mode": "two_component", "per_angle_mode": "averaged"})
    hsl.fit_heterodyne_stratified_least_squares(
        model=model, c2=c2, phi=phi, config=cfg, weights=None, shuffle=False
    )
    assert alive_at_second_build == [False]


# --- index 8: a config-error re-raise kills the running workers ---------------------------


def test_config_error_reraise_kills_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import Future

    from xpcsjax.config.instrument_settings import InstrumentSettingsError
    from xpcsjax.optimization.nlsq import multistart
    from xpcsjax.optimization.nlsq.progress import MultiStartProgressTracker

    killed: list[object] = []

    class _FakeExecutor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def submit(self, fn: Any, *args: Any) -> Future[Any]:
            fut: Future[Any] = Future()
            fut.set_exception(InstrumentSettingsError(("analyzer_parameters.dt",), (), ()))
            return fut

        def shutdown(self, *args: Any, **kwargs: Any) -> None:
            pass

    monkeypatch.setattr(multistart, "ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(multistart, "_kill_stalled_pool", killed.append)
    starts = np.array([[0.1, 0.2], [0.3, 0.4]])
    with MultiStartProgressTracker(n_starts=2, enable_progress_bar=False, verbose=False) as prog:
        with pytest.raises(InstrumentSettingsError):
            multistart._run_parallel_with_progress(lambda idx, s: None, starts, 2, prog)  # type: ignore[arg-type,return-value]
    assert len(killed) == 1


# --- index 9: explicit 'averaged' expands DOF at any n_phi --------------------------------


def test_ooc_explicit_averaged_expands_below_threshold() -> None:
    from xpcsjax.optimization.nlsq.strategies.out_of_core import _effective_param_count_for_ooc

    n_phi, n_physical = 2, 7  # below the default constant_scaling_threshold (3)
    kw = dict(per_angle_scaling=True, n_params=n_physical + 2, n_phi=n_phi, n_physical=n_physical)
    averaged = _effective_param_count_for_ooc(
        anti_degeneracy_config={"per_angle_mode": "averaged"}, **kw
    )  # type: ignore[arg-type]
    auto = _effective_param_count_for_ooc(anti_degeneracy_config={"per_angle_mode": "auto"}, **kw)  # type: ignore[arg-type]
    assert averaged == 2 * n_phi + n_physical
    assert auto == n_physical + 2  # auto resolves to individual below the threshold
