"""Audit round 3 (batch A) regression tests."""

from __future__ import annotations

import numpy as np

from xpcsjax.optimization.nlsq.result_builder import ResultBuilder, normalize_nlsq_result


class _FakeCurveFitResult(dict):
    """dict subclass exposing keys as attributes, like nlsq's CurveFitResult."""

    def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


# --- index 2: ResultBuilder on a CurveFitResult --------------------------------------------


def test_normalize_dict_result_keeps_solver_keys() -> None:
    res = _FakeCurveFitResult(
        x=np.array([1.0, 2.0]),
        pcov=np.eye(2),
        fun=np.array([1.0, 2.0, 2.0]),
        cost=4.5,
        nfev=7,
        nit=5,
        status=1,
        success=True,
        message="ok",
    )
    _, _, info = normalize_nlsq_result(res)
    assert info["nfev"] == 7 and info["nit"] == 5 and info["status"] == 1
    out = (
        ResultBuilder()
        .with_parameters(np.array([1.0, 2.0]))
        .with_covariance(np.eye(2))
        .with_data_size(10)
        .with_info(info)
        .build()
    )
    assert out["chi_squared"] == 9.0
    assert out["iterations"] == 5


def test_chi_squared_unknown_without_fun_or_cost() -> None:
    out = (
        ResultBuilder()
        .with_parameters(np.array([1.0, 2.0]))
        .with_covariance(np.eye(2))
        .with_data_size(10)
        .with_info({"success": True})
        .build()
    )
    assert np.isnan(out["chi_squared"])


# --- index 5: missing 'q' in metadata -------------------------------------------------------


def test_theoretical_fits_missing_q_raises_value_error() -> None:
    from types import SimpleNamespace

    import pytest

    from xpcsjax.optimization.nlsq import fit_computation

    n_t = 4
    t1, t2 = np.meshgrid(np.arange(n_t) * 0.125, np.arange(n_t) * 0.125, indexing="ij")
    data = {
        "phi_angles_list": np.array([45.0, 0.0]),
        "c2_exp": np.ones((2, n_t, n_t)),
        "t1": t1,
        "t2": t2,
    }
    physical = np.array([1.0e3, 0.5, 10.0, 1.0e-3, 0.5, 0.0, 0.0])
    params = np.concatenate([[0.5, 0.9], [1.0, 1.1], physical])
    config = {"analyzer_parameters": {"dt": 0.125, "geometry": {"stator_rotor_gap": 2.0e6}}}
    with pytest.raises(ValueError, match="wavevector"):
        fit_computation.compute_theoretical_fits(
            SimpleNamespace(parameters=params), data, {}, config=config
        )


# --- index 7: auto_tune_lambda null ---------------------------------------------------------


def test_auto_tune_lambda_null_means_default_true() -> None:
    from xpcsjax.optimization.nlsq.anti_degeneracy_controller import AntiDegeneracyConfig

    cfg = AntiDegeneracyConfig.from_dict({"regularization": {"auto_tune_lambda": None}})
    assert cfg.regularization_auto_tune_lambda is True
    cfg = AntiDegeneracyConfig.from_dict({"regularization": {"auto_tune_lambda": False}})
    assert cfg.regularization_auto_tune_lambda is False


# --- index 6: jax_residual branch evaluates the full dataset --------------------------------


def test_jacobian_stats_full_batch_not_rescaled() -> None:
    import jax.numpy as jnp

    from xpcsjax.optimization.nlsq.parameter_utils import compute_jacobian_stats

    class _Res:
        def jax_residual(self, p):  # type: ignore[no-untyped-def]
            return jnp.stack([p[0], 2.0 * p[1], p[0] + p[1]])

    jtj, norms = compute_jacobian_stats(_Res(), np.zeros(1), np.array([1.0, 1.0]), 4.0)
    jac = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    assert jtj is not None and norms is not None
    np.testing.assert_allclose(jtj, jac.T @ jac)
    np.testing.assert_allclose(norms, np.linalg.norm(jac, axis=0))


# --- index 9: OOCComputePool kills stalled workers after a batch timeout --------------------


def test_ooc_pool_kills_stalled_workers_after_timeout(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from concurrent.futures import Future

    from xpcsjax.optimization.nlsq import parallel_accumulator as pa

    class _Proc:
        killed = False

        def kill(self) -> None:
            self.killed = True

    class _Exec:
        def __init__(self) -> None:
            self._processes = {1: _Proc(), 2: _Proc()}

        def submit(self, fn, arg):  # type: ignore[no-untyped-def]
            return Future()  # never completes: a hung worker

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            pass

    monkeypatch.setattr(pa, "_batch_timeout", lambda n: 0.05)
    pool = object.__new__(pa.OOCComputePool)
    pool._executor = _Exec()  # type: ignore[assignment]
    pool._n_chunks = 2
    pool._shutdown = False
    procs = list(pool._executor._processes.values())  # type: ignore[attr-defined]
    try:
        pool.compute_chi2(np.zeros(1))
    except TimeoutError:
        pass
    pool.shutdown()
    assert all(p.killed for p in procs)


# --- index 11: n_starts <= 0 with no custom starts ------------------------------------------


def test_multistart_zero_starts_raises_value_error() -> None:
    import pytest

    from xpcsjax.optimization.nlsq.multistart import MultiStartConfig, run_multistart_nlsq

    cfg = MultiStartConfig(n_starts=0, use_screening=False, n_workers=1)
    bounds = np.array([[0.0, 1.0], [0.0, 2.0]])
    with pytest.raises(ValueError, match="n_starts"):
        run_multistart_nlsq({"phi": np.zeros(3)}, bounds, cfg, lambda d, p: None)  # type: ignore[arg-type, return-value]


# --- index 12: post-solve bounds clip on a read-only solver array ---------------------------


def test_stratified_ls_bounds_clip_tolerates_read_only_solution(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import logging

    from tests.parity.test_laminar_execute_layers import _NAMES, _build_laminar_stratified_data
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.strategies import stratified_ls

    strat, init, bounds, _ = _build_laminar_stratified_data()
    lower, upper = np.array(bounds[0]), np.array(bounds[1])
    real = stratified_ls._polish_early_stop

    def read_only_outside(ls, kwargs, result, ftol, log):  # type: ignore[no-untyped-def]
        result = real(ls, kwargs, result, ftol, log)
        x = np.array(result["x"], dtype=np.float64)
        x[-1] = upper[-1] + 1.0  # violate the last upper bound
        x.flags.writeable = False
        result["x"] = x
        return result

    monkeypatch.setattr(stratified_ls, "_polish_early_stop", read_only_outside)
    popt, _pcov, _info = stratified_ls.fit_with_stratified_least_squares(
        strat,
        True,
        _NAMES,
        init,
        (lower, upper),
        logging.getLogger("test"),
        target_chunk_size=2000,
        anti_degeneracy_config={"enable": True, "per_angle_mode": "individual"},
        nlsq_config_dict={"max_iterations": 5},
        analysis_mode=AnalysisMode.LAMINAR_FLOW,
    )
    assert popt[-1] <= upper[-1]
