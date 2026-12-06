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
from xpcsjax.optimization.nlsq.cmaes_wrapper import CMAESWrapper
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

_CFG = SimpleNamespace(config={"analyzer_parameters": {"dt": 0.1}})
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


def _pre_stratified(sigma: object) -> SimpleNamespace:
    obj = _flat_data(sigma)
    obj.g2 = obj.g2_flat
    obj.phi, obj.t1, obj.t2 = map(np.unique, (obj.phi_flat, obj.t1_flat, obj.t2_flat))
    return obj


def _unequal_axes_data(sigma: object, phi_raw: list[float] | None = None) -> SimpleNamespace:
    # 3 angles, 6 t1 times, 5 t2 times, points in ascending-phi grid order.
    phi, t1, t2 = np.array([0.0, 45.0, 90.0]), np.arange(1, 7) * 0.1, np.arange(1, 6) * 0.1
    p, a, b = (x.ravel() for x in np.meshgrid(phi, t1, t2, indexing="ij"))
    return SimpleNamespace(
        phi=phi,
        t1=t1,
        t2=t2,
        phi_raw=None if phi_raw is None else np.array(phi_raw),
        phi_flat=p,
        t1_flat=a,
        t2_flat=b,
        g2_flat=np.full(p.shape, 1.2),
        sigma=sigma,
        q=0.005,
        L=2e6,
        dt=0.1,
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


def test_unequal_time_axes() -> None:
    full = np.random.default_rng(7).uniform(0.5, 2.0, (3, 6, 5))
    slab = full[0]
    broadcast = np.broadcast_to(slab, full.shape)
    for sigma, expected in ((slab, broadcast), (slab[None], broadcast), (full, full)):
        data = _unequal_axes_data(sigma)
        np.testing.assert_array_equal(create_stratified_chunks(data).sigma, expected)
        got = NLSQWrapper()._prepare_sigma_data(data, full.size)
        np.testing.assert_array_equal(got, expected.ravel())
    # Transposed grids hold the right number of values in the wrong layout.
    for sigma in (slab.T, full.transpose(0, 2, 1)):
        data = _unequal_axes_data(sigma)
        with pytest.raises(ValueError, match="sigma has shape"):
            create_stratified_chunks(data)
        with pytest.raises(ValueError, match="sigma has shape"):
            NLSQWrapper()._prepare_sigma_data(data, full.size)


@pytest.mark.parametrize("layout", ["shared", "flat"])
def test_stratified_sigma_follows_a_non_ascending_phi(layout: str) -> None:
    ascending = np.random.default_rng(7).uniform(0.5, 2.0, (3, 6, 5))
    if layout == "shared":
        ascending = np.broadcast_to(ascending[0], ascending.shape)
        sigma = ascending[0]
    else:
        sigma = ascending[::-1].ravel()  # rows in the order of phi_raw
    data = _unequal_axes_data(sigma, phi_raw=[90.0, 45.0, 0.0])
    np.testing.assert_array_equal(create_stratified_chunks(data).sigma, ascending)
    got = NLSQWrapper()._prepare_sigma_data(data, ascending.size)
    np.testing.assert_array_equal(got, ascending.ravel())


def test_chunker_does_not_sort_the_times_of_a_full_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _pre_stratified(np.ones((3, 10, 10)))
    sorted_arrays: list[object] = []
    unique = np.unique

    def spy(array, *args, **kwargs):
        sorted_arrays.append(array)
        return unique(array, *args, **kwargs)

    monkeypatch.setattr(np, "unique", spy)
    create_stratified_chunks(data)
    assert not any(a is data.t1_flat or a is data.t2_flat for a in sorted_arrays)


@pytest.mark.parametrize("shape", _BAD_SHAPES)
def test_prepare_sigma_data_rejects_a_misfitting_sigma(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="sigma has shape"):
        NLSQWrapper()._prepare_sigma_data(_pre_stratified(np.ones(shape)), 300)


def test_prepare_sigma_data_raises_for_a_time_beyond_the_axis() -> None:
    # An unweighted fit used to follow instead.
    data = _pre_stratified(np.ones((3, 10, 10)))
    data.t1_flat = data.t1_flat.copy()
    data.t1_flat[0] = data.t1[-1] + 1.0
    with pytest.raises(IndexError):
        NLSQWrapper()._prepare_sigma_data(data, 300)


def test_fit_nlsq_jax_does_not_fit_a_misfitting_pre_stratified_sigma() -> None:
    cfg = ConfigManager(config_override=_config("laminar_flow"))
    result = fit_nlsq_jax(_pre_stratified(np.ones((3, 1, 1))), cfg, use_adapter=False)
    assert result.convergence_status == "failed"
    assert result.chi_squared == np.inf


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
        obj = _normalize_data_to_object(raw, _CFG, _LOG)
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


def _wrapper_fit(sigma: np.ndarray, pre_stratified: bool = False):
    data, _, _ = _fit_data()
    cfg = ConfigManager(config_override=_config("laminar_flow"))
    initial, _ = _load_initial_params_from_config(cfg, "laminar_flow", data)
    x0 = np.array([initial[n] for n in _get_param_names("laminar_flow")])
    lo = np.array([0.0, 0.5, 100.0, -2.0, -100.0, 1e-6, -2.0, -0.1, -30.0])
    hi = np.array([1.0, 1.5, 1e5, 2.0, 100.0, 0.5, 2.0, 0.1, 30.0])
    if pre_stratified:
        obj = _pre_stratified(sigma)
    else:
        obj = SimpleNamespace(**{**data, "sigma": sigma})
    result = NLSQWrapper().fit(obj, cfg, x0, (lo, hi), analysis_mode="laminar_flow")
    assert obj.sigma is sigma  # the caller's object is not modified
    return result


@pytest.mark.parametrize("pre_stratified", [False, True])
def test_direct_wrapper_fit_weights_a_shared_grid(pre_stratified: bool) -> None:
    _, slab, full = _fit_data()
    assert _wrapper_fit(slab, pre_stratified).chi_squared == pytest.approx(
        _wrapper_fit(full, pre_stratified).chi_squared, rel=1e-10
    )


@pytest.mark.parametrize("pre_stratified", [False, True])
@pytest.mark.parametrize("shape", _BAD_SHAPES)
def test_direct_wrapper_fit_rejects_a_misfitting_sigma(
    shape: tuple[int, ...], pre_stratified: bool
) -> None:
    with pytest.raises(ValueError, match="sigma has shape"):
        _wrapper_fit(np.ones(shape), pre_stratified)


class _Stop(BaseException):
    """Ends a fit at the spy; no ``except Exception`` block can swallow it."""


def test_cmaes_receives_the_broadcast_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    # CMA-ES is not reproducible run to run, so compare its input, not its chi2.
    data, slab, full = _fit_data()
    seen: list[np.ndarray] = []

    def stop(self, *args, **kwargs):
        seen.append(np.asarray(kwargs["sigma"]))
        raise _Stop

    monkeypatch.setattr(CMAESWrapper, "fit", stop)
    cmaes = {"enable": True, "auto_select": False, "nlsq_warmstart": False}
    cfg = ConfigManager(
        config_override=_config(
            "laminar_flow", extra_top={"optimization": {"nlsq": {"cmaes": cmaes}}}
        )
    )
    off_diagonal = full[:, ~np.eye(full.shape[1], dtype=bool)].ravel()
    for sigma in (full, slab, slab[None]):
        with pytest.raises(_Stop):
            fit_nlsq_cmaes({**data, "sigma": sigma}, cfg)
        np.testing.assert_array_equal(seen[-1], off_diagonal)


def test_multistart_accepts_a_shared_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    data, slab, full = _fit_data()
    seen: list[np.ndarray] = []

    def stop(self, *args, **kwargs):
        seen.append(kwargs["data"].sigma)
        raise _Stop

    monkeypatch.setattr(NLSQWrapper, "fit", stop)
    multi_start = {"enable": True, "n_starts": 2, "n_workers": 1, "use_screening": False}
    cfg = ConfigManager(
        config_override=_config(
            "laminar_flow", extra_top={"optimization": {"nlsq": {"multi_start": multi_start}}}
        )
    )
    with pytest.raises(_Stop):
        fit_nlsq_multistart({**data, "sigma": slab}, cfg)
    np.testing.assert_array_equal(seen[0], full)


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
