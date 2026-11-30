"""A ``sigma`` grid shared by all angles weights every angle (issue #94).

A ``(n_t, n_t)`` or ``(1, n_t, n_t)`` grid used to be gathered with a full-grid
index, which JAX clamps to the last element, or dropped for an unweighted fit.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.core import (
    _get_param_names,
    _load_initial_params_from_config,
    _normalize_data_to_object,
    fit_nlsq_cmaes,
    fit_nlsq_jax,
    fit_nlsq_multistart,
)
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.strategies.residual import StratifiedResidualFunction
from xpcsjax.optimization.nlsq.strategies.residual_jit import StratifiedResidualFunctionJIT
from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
    create_stratified_chunks,
    fit_with_stratified_least_squares,
)
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

pytestmark = [pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian:UserWarning")]

_LOG = logging.getLogger(__name__)
_NAMES = ["D0", "alpha", "D_offset", "gamma_dot_t0", "beta", "gamma_dot_t_offset", "phi0"]
_BAD_SHAPES = [(3, 1, 1), (10,), (2, 10, 10), (10, 9), (3, 10, 10, 1)]


def _slab(n_t: int) -> np.ndarray:
    return np.random.default_rng(7).uniform(0.5e-4, 2e-4, (n_t, n_t))


def _fit_data() -> tuple[dict, np.ndarray, np.ndarray]:
    data = _synthetic_data("laminar_flow")
    slab = _slab(data["g2"].shape[1])
    return data, slab, np.broadcast_to(slab, data["g2"].shape).copy()


def _flat_data(sigma: object, mode: str = "laminar_flow") -> SimpleNamespace:
    data = _synthetic_data(mode)
    axes = (data["phi"], data["t1"][:, 0], data["t2"][0, :])
    p, t1, t2 = (a.ravel() for a in np.meshgrid(*axes, indexing="ij"))
    return SimpleNamespace(
        phi_flat=p,
        t1_flat=t1,
        t2_flat=t2,
        g2_flat=data["g2"].ravel(),
        sigma=sigma,
        q=data["q"],
        L=data["L"],
        dt=data["dt"],
    )


@pytest.mark.parametrize("cls", [StratifiedResidualFunction, StratifiedResidualFunctionJIT])
def test_evaluators_apply_a_shared_grid_to_every_angle(cls: type) -> None:
    t = np.arange(1, 7) * 0.1
    phi = np.array([0.0, 45.0, 90.0])
    p, t1, t2 = (a.ravel() for a in np.meshgrid(phi, t, t, indexing="ij"))
    slab = np.random.default_rng(7).uniform(0.005, 0.02, (1, 6, 6))
    full = np.broadcast_to(slab, (3, 6, 6)).copy()
    params = np.array([0.3] * 3 + [0.9] * 3 + [1000.0, 0.5, 10.0, 0.01, 0.1, 0.001, 0.0])
    cost = {}
    for label, sigma in (("2d", slab[0]), ("3d", slab), ("full", full)):
        data = SimpleNamespace(
            phi_flat=p,
            t1_flat=t1,
            t2_flat=t2,
            g2_flat=np.full(p.shape, 1.2),
            sigma=sigma,
            q=0.005,
            L=2e6,
            dt=0.1,
        )
        residual = cls(create_stratified_chunks(data), True, _NAMES)
        cost[label] = float(np.sum(np.asarray(residual(params)) ** 2))
    assert cost["2d"] == pytest.approx(cost["full"], rel=1e-12)
    assert cost["3d"] == pytest.approx(cost["full"], rel=1e-12)


@pytest.mark.parametrize("shape", _BAD_SHAPES)
def test_chunker_rejects_a_misfitting_sigma(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="sigma has shape"):
        create_stratified_chunks(_flat_data(np.ones(shape)))


def test_stratified_least_squares_fit_matches_the_broadcast_grid() -> None:
    slab = _slab(10)
    slab[2, 5] = 0.0  # masked at every angle: also counted per angle in the dof
    x0 = np.array([0.28] * 3 + [0.82] * 3 + [7000.0, -1.1, 40.0])
    lo = np.array([0.0] * 3 + [0.5] * 3 + [100.0, -2.0, -1000.0])
    hi = np.array([1.0] * 3 + [1.5] * 3 + [1e5, 2.0, 1000.0])
    fits = [
        fit_with_stratified_least_squares(
            _flat_data(sigma, "static_isotropic"),
            True,
            _NAMES[:3],
            x0,
            (lo, hi),
            _LOG,
            analysis_mode="static_isotropic",
        )
        for sigma in (slab, np.broadcast_to(slab, (3, 10, 10)).copy())
    ]
    assert np.isfinite(fits[1][1]).all()  # otherwise the comparison proves nothing
    np.testing.assert_allclose(fits[0][0], fits[1][0], rtol=1e-12)
    np.testing.assert_allclose(fits[0][1], fits[1][1], rtol=1e-10)


@pytest.mark.parametrize("form", ["dict", "object"])
def test_normalization_puts_sigma_on_the_data_grid(form: str) -> None:
    # Every solve route behind fit_nlsq_jax reads this grid.
    data, slab, full = _fit_data()
    for sigma, expected in (
        (slab, full),
        (slab[None], full),
        (full, full),
        (full.ravel(), full),
        (2e-4, np.full(full.shape, 2e-4)),
    ):
        raw: object = {**data, "sigma": sigma}
        if form == "object":
            raw = SimpleNamespace(**raw)
        obj = _normalize_data_to_object(raw, object(), _LOG)
        np.testing.assert_array_equal(obj.sigma, expected)


def _force_out_of_core(monkeypatch: pytest.MonkeyPatch) -> None:
    decision = StrategyDecision(NLSQStrategy.OUT_OF_CORE, 1.0, 0.0, 2.0, "forced by test")
    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: decision)


@pytest.mark.parametrize("route", ["standard", "sequential", "out_of_core"])
def test_fit_with_a_shared_grid_matches_the_broadcast_grid(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, slab, full = _fit_data()
    extra = None
    if route == "sequential":
        extra = {"optimization": {"stratification": {"force_sequential_fallback": True}}}
    elif route == "out_of_core":
        _force_out_of_core(monkeypatch)

    def fit(sigma: np.ndarray):
        cfg = ConfigManager(config_override=_config("laminar_flow", extra_top=extra))
        return fit_nlsq_jax({**data, "sigma": sigma}, cfg, use_adapter=False)

    expected = fit(full)
    assert np.isfinite(expected.chi_squared)
    for sigma in (slab, slab[None]):
        result = fit(sigma)
        assert result.convergence_status == expected.convergence_status
        assert result.chi_squared == pytest.approx(expected.chi_squared, rel=1e-10)


def _wrapper_fit(sigma: np.ndarray):
    data, _, _ = _fit_data()
    cfg = ConfigManager(config_override=_config("laminar_flow"))
    initial, _ = _load_initial_params_from_config(cfg, "laminar_flow", data)
    x0 = np.array([initial[n] for n in _get_param_names("laminar_flow")])
    lo = np.array([0.0, 0.5, 100.0, -2.0, -100.0, 1e-6, -2.0, -0.1, -30.0])
    hi = np.array([1.0, 1.5, 1e5, 2.0, 100.0, 0.5, 2.0, 0.1, 30.0])
    obj = SimpleNamespace(**{**data, "sigma": sigma})
    result = NLSQWrapper().fit(obj, cfg, x0, (lo, hi), analysis_mode="laminar_flow")
    assert obj.sigma is sigma  # the caller's object is not modified
    return result


def test_direct_wrapper_fit_weights_a_shared_grid() -> None:
    _, slab, full = _fit_data()
    assert _wrapper_fit(slab).chi_squared == pytest.approx(
        _wrapper_fit(full).chi_squared, rel=1e-10
    )


@pytest.mark.parametrize("shape", _BAD_SHAPES)
def test_direct_wrapper_fit_rejects_a_misfitting_sigma(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="sigma has shape"):
        _wrapper_fit(np.ones(shape))


def _cmaes_config() -> ConfigManager:
    cmaes = {"enable": True, "auto_select": False, "max_generations": 3, "seed": 1}
    return ConfigManager(
        config_override=_config(
            "laminar_flow", extra_top={"optimization": {"nlsq": {"cmaes": cmaes}}}
        )
    )


def test_cmaes_with_a_shared_grid_matches_the_broadcast_grid() -> None:
    data, slab, full = _fit_data()
    expected = fit_nlsq_cmaes({**data, "sigma": full}, _cmaes_config())
    for sigma in (slab, slab[None]):
        result = fit_nlsq_cmaes({**data, "sigma": sigma}, _cmaes_config())
        assert result.chi_squared == pytest.approx(expected.chi_squared, rel=1e-10)


@pytest.mark.parametrize(
    ("entry", "section"),
    [(fit_nlsq_jax, None), (fit_nlsq_cmaes, "cmaes"), (fit_nlsq_multistart, "multi_start")],
)
@pytest.mark.parametrize("shape", _BAD_SHAPES)
def test_every_public_route_rejects_a_misfitting_sigma(
    entry, section: str | None, shape: tuple[int, ...]
) -> None:
    data, _, _ = _fit_data()
    extra = None
    if section:
        extra = {"optimization": {"nlsq": {section: {"enable": True, "auto_select": False}}}}
    cfg = ConfigManager(config_override=_config(extra_top=extra))
    with pytest.raises(ValueError, match="sigma has shape"):
        entry({**data, "sigma": np.ones(shape)}, cfg)
