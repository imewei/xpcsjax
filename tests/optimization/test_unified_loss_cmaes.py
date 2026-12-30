"""CMA-ES search minimizes the configured loss (unified NLSQ loss, Stage 2, Task 12).

nlsq's CMA-ES fitness is a plain sum of squares with no loss hook, so the wrapper hands it
a model whose residual is ``g(r)`` with ``g(r)**2 == rho(r**2)``. These tests pin that the
residual nlsq sees is the transformed one, that the reported ``chi_squared`` stays the plain
sum of squares of the RAW residual, that a real search under ``soft_l1`` lands on a point with
a lower robust cost than the ``linear`` search, and that ``linear`` is left untouched.
"""

from __future__ import annotations

import ast
import inspect
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("evosax")

import nlsq.global_optimization as nlsq_go

from xpcsjax.optimization.nlsq import heterodyne_core
from xpcsjax.optimization.nlsq.cmaes_wrapper import (
    CMAESWrapperConfig,
    fit_with_cmaes,
)
from xpcsjax.optimization.nlsq.config import NLSQConfig as HomodyneNLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.robust_loss import robust_cost, robust_residual

from ._heterodyne_fixtures import make_synthetic_two_component

_TRUTH = np.array([2.0, 1.3])
_BOUNDS = (np.array([0.1, 0.1]), np.array([6.0, 6.0]))
_P0 = np.array([1.0, 0.5])


def _model(x: Any, a: Any, b: Any) -> Any:
    return a * jnp.exp(-b * x)


def _outlier_data(seed: int = 3, n: int = 120) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 3.0, n)
    y = _model(x, *_TRUTH) + 0.01 * rng.standard_normal(n)
    y = np.array(y)
    y[rng.choice(n, size=n // 6, replace=False)] += 4.0  # one-sided outliers pull a plain SSR fit
    return x, y


def _cfg(loss: str, **kw: Any) -> CMAESWrapperConfig:
    base: dict[str, Any] = {
        "loss": loss,
        "seed": 11,
        "popsize": 24,
        "max_generations": 80,
        "restart_strategy": "none",
        "max_restarts": 0,
        "refine_with_nlsq": False,
        "auto_memory": False,
        "sigma": 0.3,
    }
    base.update(kw)
    return CMAESWrapperConfig(**base)


class _SearchSpy:
    """Record the arguments of every ``CMAESOptimizer.fit`` call, then run the real search."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []


@pytest.fixture
def search_spy(monkeypatch: pytest.MonkeyPatch) -> _SearchSpy:
    spy = _SearchSpy()
    original = nlsq_go.CMAESOptimizer.fit

    def recording(self: Any, f: Any, xdata: Any, ydata: Any, *args: Any, **kwargs: Any) -> Any:
        spy.calls.append(
            {
                "f": f,
                "xdata": xdata,
                "ydata": ydata,
                "kwargs": kwargs,
                "args": args,
                "chunk": self.config.data_chunk_size,
            }
        )
        return original(self, f, xdata, ydata, *args, **kwargs)

    monkeypatch.setattr(nlsq_go.CMAESOptimizer, "fit", recording)
    return spy


def _seen_residual(call: dict[str, Any], params: tuple[float, ...]) -> np.ndarray:
    """The residual vector nlsq's fitness squares and sums, for one parameter point."""
    kwargs = call["kwargs"]
    sigma = kwargs.get("sigma")
    pred = np.asarray(call["f"](call["xdata"], *params))
    resid = np.asarray(call["ydata"]) - pred
    return resid if sigma is None else resid / np.asarray(sigma)


# --- the residual nlsq receives ------------------------------------------------------------


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy", "arctan"])
@pytest.mark.parametrize("weighted", [False, True])
def test_fitness_receives_transformed_residual(
    search_spy: _SearchSpy, loss: str, weighted: bool
) -> None:
    x, y = _outlier_data()
    sigma = np.linspace(0.5, 2.0, len(y)) if weighted else None
    fit_with_cmaes(
        _model,
        x,
        y,
        _P0,
        _BOUNDS,
        sigma=sigma,
        config=_cfg(loss, normalize=False, max_generations=3),
    )
    (call,) = search_spy.calls
    for p in [(1.0, 0.5), (2.0, 1.3), (5.5, 0.2)]:
        raw = y - np.asarray(_model(x, *p))
        if weighted:
            raw = raw / sigma
        expected = np.asarray(robust_residual(jnp.asarray(raw), loss))
        np.testing.assert_allclose(_seen_residual(call, p), expected, rtol=1e-12, atol=1e-14)
    # the target stays the data (nlsq scales its start loss by var(y)): never a zero vector
    assert np.ptp(np.asarray(call["ydata"])) > 0.0


def test_fitness_receives_transformed_residual_with_zero_target(search_spy: _SearchSpy) -> None:
    """Heterodyne-style call: the model returns the residual rows, the target is zeros."""
    x_true, y = _outlier_data()
    n = len(y)

    def residual_model(ids: Any, a: Any, b: Any) -> Any:
        full = jnp.asarray(y) - a * jnp.exp(-b * jnp.asarray(x_true))
        return full[jnp.asarray(ids).astype(jnp.result_type(int))]

    fit_with_cmaes(
        residual_model,
        np.arange(n, dtype=np.float64),
        np.zeros(n),
        _P0,
        _BOUNDS,
        sigma=None,
        config=_cfg("soft_l1", normalize=False, max_generations=3),
    )
    (call,) = search_spy.calls
    for p in [(1.0, 0.5), (2.0, 1.3)]:
        raw = np.asarray(residual_model(np.arange(n, dtype=np.float64), *p))
        expected = np.asarray(robust_residual(jnp.asarray(raw), "soft_l1"))
        np.testing.assert_allclose(
            np.abs(_seen_residual(call, p)), np.abs(expected), rtol=1e-12, atol=1e-14
        )
        np.testing.assert_allclose(_seen_residual(call, p), -expected, rtol=1e-12, atol=1e-14)


def test_linear_search_inputs_are_untouched(search_spy: _SearchSpy) -> None:
    x, y = _outlier_data()
    sigma = np.linspace(0.5, 2.0, len(y))
    fit_with_cmaes(
        _model,
        x,
        y,
        _P0,
        _BOUNDS,
        sigma=sigma,
        config=_cfg("linear", normalize=False, max_generations=3),
    )
    (call,) = search_spy.calls
    np.testing.assert_array_equal(np.asarray(call["xdata"]), x)  # no row-id column
    np.testing.assert_array_equal(np.asarray(call["ydata"]), y)
    np.testing.assert_array_equal(np.asarray(call["kwargs"]["sigma"]), sigma)
    np.testing.assert_array_equal(
        np.asarray(call["f"](x, 2.0, 1.3)), np.asarray(_model(x, 2.0, 1.3))
    )


def test_default_config_loss_is_linear() -> None:
    assert CMAESWrapperConfig().loss == "linear"


# --- the reported chi-squared ---------------------------------------------------------------


@pytest.mark.parametrize("weighted", [False, True])
def test_reported_chi_squared_is_plain_ssr_of_the_raw_residual(weighted: bool) -> None:
    x, y = _outlier_data()
    sigma = np.linspace(0.5, 2.0, len(y)) if weighted else None
    res = fit_with_cmaes(_model, x, y, _P0, _BOUNDS, sigma=sigma, config=_cfg("soft_l1"))
    raw = y - np.asarray(_model(x, *res.parameters))
    if weighted:
        raw = raw / sigma
    assert res.chi_squared == pytest.approx(float(np.sum(raw**2)), rel=1e-12)
    assert not res.nlsq_refined


def test_unrefined_covariance_is_not_a_finite_estimate_from_the_transformed_model() -> None:
    x, y = _outlier_data()
    res = fit_with_cmaes(_model, x, y, _P0, _BOUNDS, config=_cfg("soft_l1"))
    assert res.covariance is None or not np.all(np.isfinite(np.diag(res.covariance)))


# --- real searches --------------------------------------------------------------------------


def _robust_cost_of(params: np.ndarray, x: np.ndarray, y: np.ndarray, loss: str) -> float:
    return float(robust_cost(jnp.asarray(y - np.asarray(_model(x, *params))), loss))


@pytest.mark.parametrize("loss", ["soft_l1", "cauchy"])
def test_search_under_robust_loss_beats_the_linear_search_on_the_robust_cost(loss: str) -> None:
    x, y = _outlier_data()
    robust = fit_with_cmaes(_model, x, y, _P0, _BOUNDS, config=_cfg(loss))
    plain = fit_with_cmaes(_model, x, y, _P0, _BOUNDS, config=_cfg("linear"))
    assert _robust_cost_of(robust.parameters, x, y, loss) < _robust_cost_of(
        plain.parameters, x, y, loss
    )
    # and it is nearer the truth the outliers hide
    assert np.linalg.norm(robust.parameters - _TRUTH) < np.linalg.norm(plain.parameters - _TRUTH)


def test_chunked_search_matches_the_unchunked_robust_search(search_spy: _SearchSpy) -> None:
    """``data_chunk_size`` streams the model over row blocks: the target lookup must follow."""
    x, y = _outlier_data(n=2500)  # nlsq's smallest chunk is 1024 rows: three blocks here
    whole = fit_with_cmaes(_model, x, y, _P0, _BOUNDS, config=_cfg("soft_l1"))
    chunked = fit_with_cmaes(
        _model, x, y, _P0, _BOUNDS, config=_cfg("soft_l1", data_chunk_size=1024)
    )
    assert search_spy.calls[-1]["chunk"] == 1024
    np.testing.assert_allclose(chunked.parameters, whole.parameters, rtol=1e-5, atol=1e-6)
    assert _robust_cost_of(chunked.parameters, x, y, "soft_l1") < _robust_cost_of(
        _P0, x, y, "soft_l1"
    )


def test_search_with_a_two_dimensional_covariance_sigma_is_rejected_under_a_robust_loss() -> None:
    x, y = _outlier_data()
    cov = np.eye(len(y))
    with pytest.raises(ValueError, match="sigma"):
        fit_with_cmaes(_model, x, y, _P0, _BOUNDS, sigma=cov, config=_cfg("soft_l1"))


def test_unknown_loss_is_rejected() -> None:
    x, y = _outlier_data()
    with pytest.raises(ValueError, match="loss"):
        fit_with_cmaes(_model, x, y, _P0, _BOUNDS, config=_cfg("l2"))


# --- the loss reaches every CMAESWrapperConfig ----------------------------------------------


def test_from_nlsq_config_carries_the_loss() -> None:
    assert CMAESWrapperConfig.from_nlsq_config(HomodyneNLSQConfig(loss="huber")).loss == "huber"
    assert CMAESWrapperConfig.from_nlsq_config(HomodyneNLSQConfig()).loss == "soft_l1"


def test_every_hand_built_wrapper_config_passes_the_loss() -> None:
    tree = ast.parse(inspect.getsource(heterodyne_core))
    sites = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", getattr(node.func, "attr", None)) == "CMAESWrapperConfig"
    ]
    assert len(sites) >= 3
    missing = [n.lineno for n in sites if "loss" not in {k.arg for k in n.keywords}]
    assert not missing, f"CMAESWrapperConfig literals without loss= at lines {missing}"


class _StopError(Exception):
    pass


@pytest.mark.parametrize("loss", ["linear", "huber"])
def test_per_angle_escape_hands_its_loss_to_the_search(
    monkeypatch: pytest.MonkeyPatch, loss: str
) -> None:
    model, c2, phi = make_synthetic_two_component(n_phi=1, n_t=8)
    config = NLSQConfig(enable_cmaes=True, cmaes_warmstart_auto_skip=False, loss=loss)
    seen: dict[str, Any] = {}

    def spy(**kwargs: Any) -> Any:
        seen["loss"] = kwargs["config"].loss
        raise _StopError

    monkeypatch.setattr(heterodyne_core, "fit_with_cmaes", spy)
    with pytest.raises(_StopError):
        heterodyne_core._fit_cmaes(model, c2[0], float(phi[0]), config, weights=None, angle_idx=0)
    assert seen["loss"] == loss


# --- refinement_loss: None follows `loss`; explicit applies to the polish only (Task 13) -----


class _CurveFitSpy:
    """Record the ``loss`` handed to nlsq's ``curve_fit`` by every refinement solve."""

    def __init__(self) -> None:
        self.losses: list[Any] = []


@pytest.fixture
def curve_fit_spy(monkeypatch: pytest.MonkeyPatch) -> _CurveFitSpy:
    import nlsq

    spy = _CurveFitSpy()
    original = nlsq.curve_fit

    def recording(*args: Any, **kwargs: Any) -> Any:
        spy.losses.append(kwargs.get("loss"))
        return original(*args, **kwargs)

    monkeypatch.setattr(nlsq, "curve_fit", recording)
    return spy


def _refine(config: CMAESWrapperConfig, **kwargs: Any) -> dict[str, Any]:
    from xpcsjax.optimization.nlsq.cmaes_wrapper import CMAESWrapper

    x, y = _outlier_data()
    return CMAESWrapper(config)._run_nlsq_refinement(_model, x, y, _P0, _BOUNDS, **kwargs)


def _refinement_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "WARNING" and "refinement_loss" in r.getMessage()
    ]


def test_default_refinement_loss_is_none() -> None:
    assert CMAESWrapperConfig().refinement_loss is None


def test_unset_refinement_loss_makes_the_polish_follow_the_loss(
    curve_fit_spy: _CurveFitSpy, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        _refine(_cfg("soft_l1", refinement_workflow="standard", refinement_max_nfev=5))
    assert curve_fit_spy.losses == ["soft_l1"]
    assert not _refinement_warnings(caplog)


def test_unset_refinement_loss_makes_the_warm_start_follow_the_loss(
    curve_fit_spy: _CurveFitSpy,
) -> None:
    _refine(
        _cfg("huber", refinement_workflow="standard", refinement_max_nfev=5),
        loss="huber",
    )
    assert curve_fit_spy.losses == ["huber"]


def test_explicit_refinement_loss_applies_to_the_polish_not_the_warm_start(
    curve_fit_spy: _CurveFitSpy, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = _cfg(
        "soft_l1",
        refinement_loss="linear",
        refinement_workflow="standard",
        refinement_max_nfev=5,
    )
    with caplog.at_level("WARNING"):
        _refine(cfg, loss="soft_l1")  # the warm start: always the configured loss
        assert not _refinement_warnings(caplog)
        _refine(cfg)  # the polish: the explicit refinement_loss
    assert curve_fit_spy.losses == ["soft_l1", "linear"]
    assert len(_refinement_warnings(caplog)) == 1


def test_differing_refinement_loss_warns_once_per_wrapper(
    curve_fit_spy: _CurveFitSpy, caplog: pytest.LogCaptureFixture
) -> None:
    from xpcsjax.optimization.nlsq.cmaes_wrapper import CMAESWrapper

    x, y = _outlier_data()
    wrapper = CMAESWrapper(
        _cfg(
            "soft_l1",
            refinement_loss="linear",
            refinement_workflow="standard",
            refinement_max_nfev=5,
        )
    )
    with caplog.at_level("WARNING"):
        wrapper._run_nlsq_refinement(_model, x, y, _P0, _BOUNDS)
        wrapper._run_nlsq_refinement(_model, x, y, _P0, _BOUNDS)
    (message,) = _refinement_warnings(caplog)
    assert "linear" in message and "soft_l1" in message


def test_refinement_loss_equal_to_the_loss_does_not_warn(
    curve_fit_spy: _CurveFitSpy, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        _refine(
            _cfg(
                "soft_l1",
                refinement_loss="soft_l1",
                refinement_workflow="standard",
                refinement_max_nfev=5,
            )
        )
    assert curve_fit_spy.losses == ["soft_l1"]
    assert not _refinement_warnings(caplog)


def test_from_nlsq_config_carries_refinement_loss() -> None:
    assert CMAESWrapperConfig.from_nlsq_config(HomodyneNLSQConfig()).refinement_loss is None
    explicit = HomodyneNLSQConfig(cmaes_refinement_loss="linear")
    assert CMAESWrapperConfig.from_nlsq_config(explicit).refinement_loss == "linear"


@pytest.mark.skipif(not heterodyne_core.HAS_CMAES, reason="cmaes backend not importable")
def test_core_warm_start_follows_the_loss_even_with_an_explicit_refinement_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xpcsjax.optimization.nlsq.cmaes_wrapper import CMAESWrapper

    from .test_ftol_and_equal_bounds import _held_alpha_fit, _search_result

    seen: list[dict[str, Any]] = []

    def record(self: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return {"adoptable": False, "success": False, "chi_squared": None}

    def worse(self: Any, model_func: Any, xdata: Any, ydata: Any, p0: Any, bounds: Any, **kw: Any):
        return _search_result(bounds[1], 1e30, converged=True)

    monkeypatch.setattr(CMAESWrapper, "_run_nlsq_refinement", record)
    monkeypatch.setattr(CMAESWrapper, "fit", worse)
    nlsq = {
        "loss": "huber",
        "cmaes": {
            "enable": True,
            "auto_select": False,
            "nlsq_warmstart": True,
            "refinement_loss": "linear",
        },
    }
    _held_alpha_fit(nlsq, use_adapter=False)
    assert [k.get("loss") for k in seen] == ["huber"]


# --- two_component: refinement_loss is parsed and forwarded (fix R1-B item 1) --------------


def test_heterodyne_refinement_loss_default_is_none() -> None:
    assert NLSQConfig().cmaes_refinement_loss is None
    assert NLSQConfig.from_dict({}).cmaes_refinement_loss is None
    assert NLSQConfig.from_dict({"cmaes": {"refinement_loss": None}}).cmaes_refinement_loss is None


def test_heterodyne_refinement_loss_is_parsed_from_the_nested_block() -> None:
    cfg = NLSQConfig.from_dict({"loss": "cauchy", "cmaes": {"refinement_loss": "linear"}})
    assert (cfg.loss, cfg.cmaes_refinement_loss) == ("cauchy", "linear")
    assert NLSQConfig.from_dict({"cmaes_refinement_loss": "huber"}).cmaes_refinement_loss == "huber"
    assert NLSQConfig.from_dict(cfg.to_dict()).cmaes_refinement_loss == "linear"
    assert NLSQConfig.from_dict(NLSQConfig().to_dict()).cmaes_refinement_loss is None


def test_heterodyne_invalid_refinement_loss_is_rejected() -> None:
    with pytest.raises(ValueError, match="refinement_loss|loss"):
        NLSQConfig.from_dict({"cmaes": {"refinement_loss": "nope"}})
    with pytest.raises(ValueError, match="cmaes_refinement_loss"):
        NLSQConfig(cmaes_refinement_loss="nope")


def _capture_wrapper_config(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from types import SimpleNamespace

    captured: dict[str, Any] = {}

    def spy(**kwargs: Any) -> Any:
        captured["config"] = kwargs["config"]
        return SimpleNamespace(success=False, parameters=None)

    monkeypatch.setattr(heterodyne_core, "fit_with_cmaes", spy)
    return captured


def _heterodyne_escape_configs(
    monkeypatch: pytest.MonkeyPatch, config: NLSQConfig
) -> dict[str, CMAESWrapperConfig]:
    """The ``CMAESWrapperConfig`` each of the three escape sites builds for ``config``."""
    out: dict[str, CMAESWrapperConfig] = {}
    model, c2, phi = make_synthetic_two_component(n_phi=2, n_t=8)

    captured = _capture_wrapper_config(monkeypatch)
    heterodyne_core._fit_cmaes(model, c2[0], float(phi[0]), config, weights=None, angle_idx=0)
    out["per_angle"] = captured.pop("config")

    heterodyne_core._fit_joint_cmaes_multi_phi(model, c2, phi, config, weights=None)
    out["joint_individual"] = captured.pop("config")

    heterodyne_core._cmaes_joint_candidate(
        lambda x: np.asarray(x, dtype=np.float64), np.ones(3), np.zeros(3), np.full(3, 9.0), config
    )
    out["joint_candidate"] = captured.pop("config")
    return out


@pytest.mark.skipif(not heterodyne_core.HAS_CMAES, reason="cmaes backend not importable")
def test_explicit_refinement_loss_reaches_only_the_polish_on_every_escape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = NLSQConfig(
        enable_cmaes=True,
        cmaes_warmstart_auto_skip=False,
        loss="cauchy",
        cmaes_refinement_loss="linear",
    )
    for site, wrapper_config in _heterodyne_escape_configs(monkeypatch, config).items():
        assert (wrapper_config.loss, wrapper_config.refinement_loss) == ("cauchy", "linear"), site


@pytest.mark.skipif(not heterodyne_core.HAS_CMAES, reason="cmaes backend not importable")
def test_unset_refinement_loss_follows_the_loss_on_every_escape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = NLSQConfig(enable_cmaes=True, cmaes_warmstart_auto_skip=False, loss="cauchy")
    for site, wrapper_config in _heterodyne_escape_configs(monkeypatch, config).items():
        assert (wrapper_config.loss, wrapper_config.refinement_loss) == ("cauchy", None), site


def test_every_hand_built_wrapper_config_passes_the_refinement_loss() -> None:
    tree = ast.parse(inspect.getsource(heterodyne_core))
    sites = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", getattr(node.func, "attr", None)) == "CMAESWrapperConfig"
    ]
    assert len(sites) >= 3
    missing = [n.lineno for n in sites if "refinement_loss" not in {k.arg for k in n.keywords}]
    assert not missing, f"CMAESWrapperConfig literals without refinement_loss= at lines {missing}"


def test_fields_keep_their_positions_from_main_and_loss_is_last() -> None:
    import dataclasses

    # Field order on main (c99a24b); refinement_loss sat between refinement_max_nfev and normalize.
    on_main = [
        "preset", "max_generations", "popsize", "seed", "sigma", "sigma_warmstart", "tol_fun",
        "tol_x", "restart_strategy", "max_restarts", "population_batch_size", "data_chunk_size",
        "auto_memory", "memory_limit_gb", "refine_with_nlsq", "refinement_workflow",
        "refinement_ftol", "refinement_xtol", "refinement_gtol", "refinement_max_nfev",
        "refinement_loss", "normalize", "normalization_epsilon",
    ]  # fmt: skip
    assert [f.name for f in dataclasses.fields(CMAESWrapperConfig)] == [*on_main, "loss"]

    # The tail built positionally, as a caller written against main would.
    positional = (
        "cmaes", 50, 12, 3, 0.4, 0.04, 1e-7, 1e-7, "none", 2, 6, 100, False, 4.0, True, "standard",
        1e-9, 1e-9, 1e-9, 77, "huber", False, 1e-12,
    )  # fmt: skip
    config = CMAESWrapperConfig(*positional)
    assert [getattr(config, name) for name in on_main] == list(positional)
    assert config.loss == "linear"


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_a_scipy_layout_predictor_is_fitted_like_its_transpose(loss: str) -> None:
    """xdata ``(k, n_observations)`` (SciPy's layout) reaches the model in that layout and fits
    like the same data laid out ``(n_observations, k)``."""
    n = 20
    x = np.stack([np.linspace(0.0, 1.0, n), np.linspace(1.0, 2.0, n)])
    y = 1.5 * x[0] - 0.5 * x[1] + 0.01 * np.random.default_rng(1).standard_normal(n)
    seen: list[tuple[int, ...]] = []

    def by_rows(xx: Any, a: Any, b: Any) -> Any:
        return a * xx[:, 0] + b * xx[:, 1]

    def by_columns(xx: Any, a: Any, b: Any) -> Any:
        seen.append(tuple(xx.shape))
        return a * xx[0] + b * xx[1]

    args = (y, np.array([1.0, 0.0]), (np.array([-3.0, -3.0]), np.array([3.0, 3.0])))
    cfg = _cfg(loss, max_generations=20, popsize=16)
    columns = fit_with_cmaes(by_columns, x, *args, config=cfg)
    rows = fit_with_cmaes(by_rows, x.T, *args, config=cfg)
    assert all(shape[0] == 2 for shape in seen)
    np.testing.assert_allclose(columns.parameters, rows.parameters, rtol=1e-6, atol=1e-8)


def test_a_robust_search_still_rejects_xdata_without_a_sample_axis() -> None:
    with pytest.raises(ValueError, match="leading or last axis"):
        fit_with_cmaes(
            _model,
            np.zeros((3, 4)),
            np.zeros(20),
            _P0,
            _BOUNDS,
            config=_cfg("soft_l1"),
        )


# Declared field order of the two config dataclasses before the unified loss (commit c99a24b),
# pinned literally so the check needs no git history. A new field must be appended, not inserted.
_HETERODYNE_CONFIG_FIELDS_BEFORE = [
    "max_iterations",
    "tolerance",
    "method",
    "multistart",
    "multistart_n",
    "verbose",
    "use_jac",
    "x_scale",
    "ftol",
    "xtol",
    "gtol",
    "loss",
    "diff_step",
    "max_nfev",
    "chunk_size",
    "workflow",
    "goal",
    "enable_streaming",
    "streaming_chunk_size",
    "enable_stratified",
    "target_chunk_size",
    "enable_recovery",
    "max_recovery_attempts",
    "recovery_config",
    "enable_diagnostics",
    "enable_anti_degeneracy",
    "x_scale_map",
    "loss_weights",
    "loss_scale",
    "tr_solver",
    "step_bound",
    "per_angle_mode",
    "enable_hierarchical",
    "execute_layers",
    "hierarchical_max_outer_iterations",
    "hierarchical_inner_tolerance",
    "hierarchical_outer_tolerance",
    "regularization_mode",
    "group_variance_lambda",
    "regularization_target_cv",
    "enable_gradient_monitoring",
    "gradient_ratio_threshold",
    "gradient_consecutive_triggers",
    "enable_cmaes",
    "cmaes_sigma0",
    "cmaes_max_iterations",
    "cmaes_population_size",
    "cmaes_tolx",
    "cmaes_tolfun",
    "cmaes_diagonal_filtering",
    "cmaes_anti_degeneracy",
    "cmaes_warmstart_auto_skip",
    "cmaes_warmstart_skip_threshold",
    "cmaes_restart_strategy",
    "cmaes_max_restarts",
    "cmaes_n_seeds",
    "hybrid_enable",
    "hybrid_warmup_fraction",
    "hybrid_normalization",
    "hybrid_method",
    "hybrid_lbfgs_memory",
    "hybrid_convergence_window",
    "hybrid_convergence_threshold",
    "hybrid_max_phases",
    "sampling_strategy",
    "screen_keep_fraction",
    "refine_top_k",
    "constant_scaling_threshold",
    "use_nlsq_library",
    "n_params",
    "analysis_mode",
    "nlsq_stability",
    "nlsq_rescale_data",
    "nlsq_x_scale",
    "nlsq_memory_fraction",
    "nlsq_memory_fallback_gb",
    "validation",
]

_HOMODYNE_CONFIG_FIELDS_BEFORE = [
    "workflow",
    "goal",
    "loss",
    "trust_region_scale",
    "max_iterations",
    "ftol",
    "xtol",
    "gtol",
    "x_scale",
    "x_scale_map",
    "enable_diagnostics",
    "enable_streaming",
    "streaming_chunk_size",
    "enable_stratified",
    "target_chunk_size",
    "enable_recovery",
    "max_recovery_attempts",
    "enable_progress_bar",
    "verbose",
    "log_iteration_interval",
    "enable_hybrid_streaming",
    "hybrid_normalize",
    "hybrid_normalization_strategy",
    "hybrid_warmup_iterations",
    "hybrid_max_warmup_iterations",
    "hybrid_warmup_learning_rate",
    "hybrid_gauss_newton_max_iterations",
    "hybrid_gauss_newton_tol",
    "hybrid_chunk_size",
    "hybrid_trust_region_initial",
    "hybrid_regularization_factor",
    "hybrid_enable_checkpoints",
    "hybrid_checkpoint_frequency",
    "hybrid_validate_numerics",
    "hybrid_enable_warm_start_detection",
    "hybrid_warm_start_threshold",
    "hybrid_enable_adaptive_warmup_lr",
    "hybrid_warmup_lr_refinement",
    "hybrid_warmup_lr_careful",
    "hybrid_enable_cost_guard",
    "hybrid_cost_increase_tolerance",
    "hybrid_enable_step_clipping",
    "hybrid_max_warmup_step_size",
    "enable_multi_start",
    "multi_start_n_starts",
    "multi_start_seed",
    "multi_start_sampling_strategy",
    "multi_start_n_workers",
    "multi_start_use_screening",
    "multi_start_screen_keep_fraction",
    "multi_start_refine_top_k",
    "multi_start_refinement_ftol",
    "multi_start_degeneracy_threshold",
    "per_angle_mode",
    "constant_scaling_threshold",
    "enable_hierarchical",
    "execute_layers",
    "hierarchical_max_outer_iterations",
    "hierarchical_outer_tolerance",
    "hierarchical_physical_max_iterations",
    "hierarchical_per_angle_max_iterations",
    "regularization_mode",
    "group_variance_lambda",
    "regularization_target_cv",
    "regularization_target_contribution",
    "regularization_max_cv",
    "regularization_auto_tune_lambda",
    "enable_gradient_monitoring",
    "gradient_ratio_threshold",
    "gradient_consecutive_triggers",
    "gradient_collapse_response",
    "enable_cmaes",
    "cmaes_preset",
    "cmaes_max_generations",
    "cmaes_popsize",
    "cmaes_seed",
    "cmaes_sigma",
    "cmaes_sigma_warmstart",
    "cmaes_warmstart_auto_skip",
    "cmaes_warmstart_skip_threshold",
    "cmaes_tol_fun",
    "cmaes_tol_x",
    "cmaes_restart_strategy",
    "cmaes_max_restarts",
    "cmaes_n_seeds",
    "cmaes_population_batch_size",
    "cmaes_data_chunk_size",
    "cmaes_refine_with_nlsq",
    "cmaes_auto_select",
    "cmaes_scale_threshold",
    "cmaes_memory_limit_gb",
    "cmaes_refinement_workflow",
    "cmaes_refinement_ftol",
    "cmaes_refinement_xtol",
    "cmaes_refinement_gtol",
    "cmaes_refinement_max_nfev",
    "cmaes_refinement_loss",
    "cmaes_normalize",
    "cmaes_normalization_epsilon",
    "enable_quality_validation",
    "quality_reduced_chi_squared_threshold",
    "quality_warn_on_max_restarts",
    "quality_warn_on_bounds_hit",
    "quality_warn_on_convergence_failure",
    "quality_bounds_tolerance",
    "_validation_errors",
]


def test_heterodyne_config_new_fields_are_appended_in_order() -> None:
    import dataclasses

    assert [f.name for f in dataclasses.fields(NLSQConfig)] == [
        *_HETERODYNE_CONFIG_FIELDS_BEFORE,
        "cmaes_refinement_loss",
        "hierarchical_physical_max_iterations",
        "hierarchical_per_angle_max_iterations",
    ]


def test_homodyne_config_field_order_is_unchanged_from_main() -> None:
    import dataclasses

    assert [
        f.name for f in dataclasses.fields(HomodyneNLSQConfig)
    ] == _HOMODYNE_CONFIG_FIELDS_BEFORE
