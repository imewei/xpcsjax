"""#165: an unweighted fit that explains nothing and has no usable covariance is "poor".

#166: so is any fit, weighted or not, whose transport rate is clamped at every frame.
#168: an unweighted fit in a wrong minimum, which leaves a structured misfit, is "marginal".

Without measured errors the reduced chi-squared is a mean squared misfit in c2 units, so
even a flat line scores far below the ``good`` limit.
"""

import logging
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.config import ConfigManager
from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.core.diagonal_correction import apply_diagonal_correction
from xpcsjax.core.jax_backend import compute_g2_scaled
from xpcsjax.core.physics_utils import calculate_diffusion_coefficient, diffusion_term_is_lost
from xpcsjax.optimization.nlsq.core import _SingleFitWorker, fit_nlsq_cmaes, fit_nlsq_jax
from xpcsjax.optimization.nlsq.multistart import (
    MultiStartConfig,
    MultiStartResult,
    SingleStartResult,
)
from xpcsjax.optimization.nlsq.results import (
    OptimizationResult,
    fit_has_structured_misfit,
    fit_lost_diffusion_term,
    flag_unexplained_fit,
)

_DT, _GAP, _Q = 0.1, 2.0e6, 0.01
_STATIC = {"D0": 1000.0, "alpha": 0.5, "D_offset": 10.0}
_MESSAGE = "explains none of the variation"


def _data(n_t, noise=5e-4, angle_offsets=(0.0, 0.0, 0.0, 0.0)):
    t1, t2 = np.meshgrid(np.arange(n_t) * _DT, np.arange(n_t) * _DT, indexing="ij")
    phi = np.array([0.0, 45.0, 90.0, 135.0])
    physics = jnp.array([*_STATIC.values(), 0.0, 0.0, 0.0, 0.0])
    rng = np.random.default_rng(0)
    slabs = []
    for angle, shift in zip(phi, angle_offsets, strict=True):
        clean = compute_g2_scaled(
            physics, jnp.asarray(t1), jnp.asarray(t2), jnp.asarray(angle), _Q, _GAP, 0.3, 1.0, _DT
        )
        noisy = np.asarray(clean)[0] + shift + rng.normal(scale=noise, size=(n_t, n_t))
        slabs.append(np.asarray(apply_diagonal_correction(noisy)))
    return {"phi": phi, "g2": np.stack(slabs), "t1": t1, "t2": t2, "q": _Q, "L": _GAP, "dt": _DT}


def _config(nlsq=None):
    config = {
        "analysis_mode": "static_anisotropic",
        "initial_parameters": {
            "parameter_names": list(_STATIC),
            "values": list(_STATIC.values()),
        },
        "analyzer_parameters": {"dt": _DT, "geometry": {"stator_rotor_gap": _GAP}},
    }
    if nlsq is not None:
        config["optimization"] = {"nlsq": nlsq}
    return ConfigManager(config_override=config)


def _warnings(caplog):
    return [
        r for r in caplog.records if r.levelno == logging.WARNING and _MESSAGE in r.getMessage()
    ]


# --- whole fits ------------------------------------------------------------------


@pytest.fixture
def no_rescue(monkeypatch):
    """Keep the collapsed fit, which the wrapper would otherwise retry and repair."""
    monkeypatch.setattr(
        "xpcsjax.optimization.nlsq.wrapper.build_quantile_rescue_params", lambda *a, **k: None
    )


@pytest.mark.parametrize("uniform_sigma", [None, 5e-4], ids=["no_sigma", "uniform_sigma"])
@pytest.mark.parametrize(
    "angle_offsets", [(0.0, 0.0, 0.0, 0.0), (0.0, 0.02, 0.05, 0.1)], ids=["level", "spread"]
)
def test_flat_fit_is_poor_with_one_warning(caplog, no_rescue, uniform_sigma, angle_offsets):
    data = _data(32, angle_offsets=angle_offsets)
    if uniform_sigma is not None:
        data["sigma"] = np.full_like(data["g2"], uniform_sigma)
    with caplog.at_level(logging.WARNING):
        result = fit_nlsq_jax(data, _config(), use_adapter=False)
    if result.reduced_chi_squared < 1e-5:
        pytest.skip("this CPU's solve reached the noise level; the misfit is not reproduced")
    assert result.quality_flag == "poor"
    assert result.nlsq_diagnostics["explains_data"] is False
    assert len(_warnings(caplog)) == 1


def test_fit_that_reaches_the_noise_stays_good(caplog):
    with caplog.at_level(logging.WARNING):
        result = fit_nlsq_jax(_data(48), _config(), use_adapter=False)
    assert result.quality_flag == "good"
    assert "explains_data" not in result.nlsq_diagnostics
    assert not _warnings(caplog)


def test_a_multistart_start_reports_the_verdict_without_a_warning(caplog, no_rescue):
    worker = _SingleFitWorker(_config(), True, AnalysisMode.STATIC_ANISOTROPIC)
    with caplog.at_level(logging.WARNING):
        start = worker(_data(32), np.array([0.3, 0.8, *_STATIC.values()]))
    if start.reduced_chi_squared < 1e-5:
        pytest.skip("this CPU's solve reached the noise level; the misfit is not reproduced")
    assert start.explains_data is False
    assert not _warnings(caplog)  # the multi-start result warns, once


# --- the rule ----------------------------------------------------------------------


def _result(g2, misfit, *, placeholder=True, basis="none_unweighted", flag="good", **device):
    """Result whose misfit is ``misfit`` times the spread of ``g2`` about each angle's mean."""
    off = ~np.eye(g2.shape[1], dtype=bool)
    spread = sum(float(np.sum((s[off] - s[off].mean()) ** 2)) for s in g2)
    ssr = misfit**2 * spread
    chi2 = ssr * (1e4 if basis == "default_constant_0.01" else 1.0)
    return OptimizationResult(
        parameters=np.ones(3),
        uncertainties=np.full(3, np.nan),
        covariance=np.full((3, 3), np.nan),
        chi_squared=chi2,
        reduced_chi_squared=chi2 / g2.size,
        convergence_status="converged",
        iterations=1,
        execution_time=0.0,
        device_info={"sigma_basis": basis, **device},
        quality_flag=flag,
        nlsq_diagnostics={"covariance_is_placeholder": placeholder},
    )


@pytest.fixture
def g2():
    return _data(16, noise=0.02)["g2"]


@pytest.mark.parametrize(
    "basis", ["none_unweighted", "data_uniform_dropped", "data_dropped", "default_constant_0.01"]
)
@pytest.mark.parametrize("flag", ["good", "marginal"])
def test_both_conditions_downgrade(g2, basis, flag):
    result = _result(g2, 1.0, basis=basis, flag=flag)
    flag_unexplained_fit(result, g2)
    assert result.quality_flag == "poor"


@pytest.mark.parametrize(
    ("misfit", "kwargs"),
    [
        (1.0, {"placeholder": False}),  # good fit to very noisy data
        (0.04, {}),  # rank-deficient, but it describes the data
        (0.95, {}),  # rank-deficient, noisy, and it still explains a tenth
        (1.0, {"basis": "data"}),  # weighted: reduced chi-squared has a scale
        (1.0, {"nlsq_refined": False}),  # CMA-ES without a refinement has no covariance
        (1.0, {"flag": "unknown"}),
        (np.nan, {}),
    ],
    ids=["noisy", "described", "partly", "weighted", "unrefined_cmaes", "unknown", "nan"],
)
def test_otherwise_the_label_is_kept(g2, caplog, misfit, kwargs):
    result = _result(g2, misfit, **kwargs) if np.isfinite(misfit) else _result(g2, 1.0)
    if not np.isfinite(misfit):
        g2 = np.where(np.eye(g2.shape[1], k=1, dtype=bool), np.nan, g2)
    before = result.quality_flag
    with caplog.at_level(logging.WARNING):
        flag_unexplained_fit(result, g2)
    assert result.quality_flag == before
    assert not _warnings(caplog)


def test_constant_data_keeps_the_label():
    flat = np.full((2, 8, 8), 1.1)
    result = _result(flat, 1.0)
    result.chi_squared = 1e-20
    flag_unexplained_fit(result, flat)
    assert result.quality_flag == "good"


# --- the other places that set a label -----------------------------------------------


def test_cmaes_label_uses_the_rule(monkeypatch):
    seen = []
    monkeypatch.setattr(
        "xpcsjax.optimization.nlsq.results.flag_unexplained_fit",
        lambda result, g2, **_: seen.append((result.device_info["method"], np.shape(g2))),
    )
    data = _data(10)
    nlsq = {
        "cmaes": {
            "enable": True,
            "auto_select": False,
            "max_generations": 5,
            "population_size": 8,
            "restart_strategy": "none",
        }
    }
    fit_nlsq_cmaes(data, _config(nlsq))
    assert seen == [("cmaes", data["g2"].shape)]


@pytest.mark.parametrize(("explains", "expected"), [(True, "good"), (False, "poor")])
def test_multistart_label_follows_the_winning_start(caplog, explains, expected):
    best = SingleStartResult(
        start_idx=0,
        initial_params=np.ones(3),
        final_params=np.ones(3),
        chi_squared=1.0,
        reduced_chi_squared=0.01,
        success=True,
        explains_data=explains,
    )
    multistart = MultiStartResult(
        best=best, all_results=[best], config=MultiStartConfig(), strategy_used="full"
    )
    with caplog.at_level(logging.WARNING):
        result = multistart.to_optimization_result()
    # No covariance here by construction: that alone must not change the label.
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    assert result.quality_flag == expected
    assert len(_warnings(caplog)) == (0 if explains else 1)


# --- a lost diffusion term (#166) ------------------------------------------------------

_LOST_MESSAGE = "lost its diffusion term"
_TIMES = np.arange(32) * _DT
_LAMINAR = {
    **_STATIC,
    "gamma_dot_t0": 1e-3,
    "beta": 0.0,
    "gamma_dot_t_offset": 0.0,
    "phi0": 0.0,
}


def _lost_warnings(caplog):
    return [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and _LOST_MESSAGE in r.getMessage()
    ]


def _laminar_case(sigma=None, *, n_t=32, seed=1, phi=(0.0, 30.0, 60.0, 90.0), start=None):
    """The issue's 32-frame ``individual`` case: about 0.2 of the spread stays unexplained."""
    t1, t2 = np.meshgrid(np.arange(n_t) * _DT, np.arange(n_t) * _DT, indexing="ij")
    phi = np.array(phi)
    clean = compute_g2_scaled(
        jnp.array(list(_LAMINAR.values())),
        jnp.asarray(t1),
        jnp.asarray(t2),
        jnp.asarray(phi),
        0.0237,
        _GAP,
        0.3,
        1.0,
        _DT,
    )
    rng = np.random.default_rng(seed)
    g2 = np.asarray(clean) + rng.normal(scale=5e-4, size=np.shape(clean))
    g2 = np.stack([np.asarray(apply_diagonal_correction(slab)) for slab in g2])
    data = {"phi": phi, "g2": g2, "t1": t1, "t2": t2, "q": 0.0237, "L": _GAP, "dt": _DT}
    if sigma is not None:
        data["sigma"] = sigma * (1.0 + 0.5 * rng.random(g2.shape))
    config = _config({"loss": "linear", "anti_degeneracy": {"per_angle_mode": "individual"}})
    config.config["analysis_mode"] = "laminar_flow"
    config.config["initial_parameters"] = {
        "parameter_names": list(_LAMINAR),
        "values": list(_LAMINAR.values()) if start is None else start,
    }
    return data, ConfigManager(config_override=config.config)


@pytest.fixture
def no_lost_rescue(monkeypatch):
    """Keep the partly collapsed fit: the retry does not see it, the label does."""
    monkeypatch.setattr(
        "xpcsjax.optimization.nlsq.wrapper.diffusion_term_is_lost", lambda *a: False
    )


# A sigma of 0.05 gives reduced chi-squared far below 1, so its bands alone say "good".
@pytest.mark.parametrize("sigma", [None, 0.05], ids=["unweighted", "weighted"])
def test_partly_collapsed_fit_is_poor_with_one_warning(caplog, no_lost_rescue, sigma):
    data, config = _laminar_case(sigma)
    with caplog.at_level(logging.WARNING):
        result = fit_nlsq_jax(data, config, use_adapter=False)
    if np.all(np.isfinite(result.uncertainties)):
        pytest.skip("this CPU's solve did not collapse")
    assert result.reduced_chi_squared < 1.5
    assert result.quality_flag == "poor"
    assert result.nlsq_diagnostics["diffusion_term_lost"] is True
    assert "explains_data" not in result.nlsq_diagnostics
    assert len(_lost_warnings(caplog)) == 1
    assert not _warnings(caplog)


def test_a_start_that_lost_its_diffusion_term_reports_it(caplog, no_lost_rescue):
    data, config = _laminar_case()
    worker = _SingleFitWorker(config, True, AnalysisMode.LAMINAR_FLOW)
    with caplog.at_level(logging.WARNING):
        start = worker(data, np.array([0.3, 0.8, *_LAMINAR.values()]))
    if np.all(np.isfinite(start.covariance)):
        pytest.skip("this CPU's solve did not collapse")
    assert start.diffusion_term_lost is True
    assert not _lost_warnings(caplog)  # the multi-start result warns, once

    multistart = MultiStartResult(
        best=start, all_results=[start], config=MultiStartConfig(), strategy_used="full"
    )
    with caplog.at_level(logging.WARNING):
        result = multistart.to_optimization_result()
    assert result.quality_flag == "poor"
    assert result.nlsq_diagnostics["diffusion_term_lost"] is True
    assert len(_lost_warnings(caplog)) == 1


@pytest.mark.parametrize(
    ("d_offset", "lost"),
    [
        (10.0, False),
        (-400.0, False),  # the first two frames are at the floor: a real negative offset
        (-1755.0, False),  # one frame is left: D0, alpha and D_offset still have a gradient
        (-1761.0, True),
        (np.nan, False),
    ],
)
def test_diffusion_term_is_lost_only_when_every_frame_is_clamped(d_offset, lost):
    physical = [1000.0, 0.5, d_offset, 1e-3, 0.0, 0.0, 0.0]
    assert diffusion_term_is_lost(_TIMES, physical, _DT) is lost
    if np.isfinite(d_offset):
        rate = calculate_diffusion_coefficient(jnp.asarray(_TIMES), *physical[:3], _DT)
        assert bool(np.all(np.asarray(rate) == 1e-10)) is lost


@pytest.mark.parametrize("head", [2, 8], ids=["compact", "per_angle"])
def test_the_detector_reads_every_scaling_layout(g2, head):
    result = _result(g2, 0.3)
    result.parameters = np.array([*[1.0] * head, 1000.0, 0.5, -5000.0, 1e-3, 0.0, 0.0, 0.0])
    assert fit_lost_diffusion_term(result, 7, _TIMES, _DT)
    result.nlsq_diagnostics["covariance_is_placeholder"] = False  # diffusion was held there
    assert not fit_lost_diffusion_term(result, 7, _TIMES, _DT)


@pytest.mark.parametrize("flag", ["good", "marginal", "poor", "unknown"])
def test_lost_diffusion_label(g2, caplog, flag):
    result = _result(g2, 0.3, basis="data", flag=flag)
    with caplog.at_level(logging.WARNING):
        flag_unexplained_fit(result, g2, diffusion_lost=True)
    assert result.quality_flag == ("unknown" if flag == "unknown" else "poor")
    assert result.nlsq_diagnostics["diffusion_term_lost"] is True
    assert len(_lost_warnings(caplog)) == (0 if flag == "unknown" else 1)


def test_a_flat_fit_that_lost_diffusion_logs_one_warning_with_both_reasons(g2, caplog):
    result = _result(g2, 1.0)
    with caplog.at_level(logging.WARNING):
        flag_unexplained_fit(result, g2, diffusion_lost=True)
    assert _warnings(caplog) == _lost_warnings(caplog)
    assert len(_warnings(caplog)) == 1


# --- a wrong minimum (#168) --------------------------------------------------------------

_STRUCTURED = "structured misfit"
# Contrast, offset and physics that real solves of two of the issue's cases stopped at
# (28 frames, seed 24 and 24 frames, seed 92; the true physics is `_LAMINAR`).
_WRONG_AVERAGED = [
    *[0.28819] * 4,
    *[1.0104] * 4,
    *[2388.4, 0.2195, -1342.2, 0.07072, 0.0010742, -0.005745, 0.0088825],
]
_WRONG_INDIVIDUAL = [
    *[0.86875, 0.99999, 1.0, 0.34604],
    *[1.0032, 1.0057, 1.0182, 0.94769],
    *[1178.7, 0.30494, -424.61, 0.024888, 0.02798, -0.021329, 0.13183],
]
_TRUE = [*[0.3] * 4, *[1.0] * 4, *_LAMINAR.values()]


def _structured_warnings(caplog):
    return [
        r for r in caplog.records if r.levelno == logging.WARNING and _STRUCTURED in r.getMessage()
    ]


def _model(parameters, data):
    """The model on the data's grid; per-angle scaling is stored in ascending angle order."""
    p, phi = np.asarray(parameters), data["phi"]
    slot = np.searchsorted(np.sort(phi), phi)
    t = jnp.asarray(data["t1"])[:, 0]
    return np.stack(
        [
            np.asarray(
                compute_g2_scaled(
                    jnp.asarray(p[8:]), t, t, jnp.asarray(a), 0.0237, _GAP, p[j], p[4 + j], _DT
                )
            )[0]
            for a, j in zip(phi, slot, strict=True)
        ]
    )


def _stopped_at(parameters, data, *, basis="none_unweighted", flag="good"):
    """What a route returns for a converged solve that stopped at ``parameters``."""
    residual = (data["g2"] - _model(parameters, data))[:, ~np.eye(len(data["t1"]), dtype=bool)]
    chi2 = float(np.sum(residual**2)) * (1e4 if basis == "default_constant_0.01" else 1.0)
    return OptimizationResult(
        parameters=np.array(parameters),
        uncertainties=np.full(15, 0.1),
        covariance=np.eye(15) * 0.01,
        chi_squared=chi2,
        reduced_chi_squared=chi2 / (residual.size - 15),
        convergence_status="converged",
        iterations=16,
        execution_time=0.0,
        device_info={"sigma_basis": basis},
        quality_flag=flag,
        nlsq_diagnostics={"covariance_is_placeholder": False},
    )


@pytest.fixture
def solve_stops_at(monkeypatch):
    """Replace the solve of a route by one that stops at the given parameters."""

    def patch(parameters, data, route="NLSQWrapper", **kwargs):
        calls = []

        def fit(self, **_):
            calls.append(route)
            return _stopped_at(parameters, data, **kwargs)

        monkeypatch.setattr(f"xpcsjax.optimization.nlsq.core.{route}.fit", fit)
        return calls

    return patch


@pytest.mark.parametrize("wrong", [_WRONG_AVERAGED, _WRONG_INDIVIDUAL], ids=["averaged", "indiv"])
def test_fit_in_a_wrong_minimum_is_marginal_with_one_warning(caplog, solve_stops_at, wrong):
    data, config = _laminar_case()
    calls = solve_stops_at(wrong, data)
    with caplog.at_level(logging.WARNING):
        result = fit_nlsq_jax(data, config, use_adapter=False)
    assert result.reduced_chi_squared < 1e-3  # far inside the "good" band
    assert result.quality_flag == "marginal"
    assert result.nlsq_diagnostics["structured_misfit"] is True
    assert len(_structured_warnings(caplog)) == 1
    assert len(calls) == 1  # no retry


def test_a_wrong_minimum_does_not_trigger_the_adapter_fallback(caplog, solve_stops_at):
    data, config = _laminar_case()
    solve_stops_at(_WRONG_AVERAGED, data, route="NLSQAdapter")
    wrapper_calls = solve_stops_at(_TRUE, data)
    with caplog.at_level(logging.WARNING):
        result = fit_nlsq_jax(data, config, use_adapter=True)
    assert not wrapper_calls
    assert result.device_info["fallback_occurred"] is False
    assert result.quality_flag == "marginal"
    assert len(_structured_warnings(caplog)) == 1


def test_a_start_in_a_wrong_minimum_reports_it_and_the_winner_warns(caplog, solve_stops_at):
    data, config = _laminar_case()
    solve_stops_at(_WRONG_AVERAGED, data)
    worker = _SingleFitWorker(config, True, AnalysisMode.LAMINAR_FLOW)
    with caplog.at_level(logging.WARNING):
        start = worker(data, np.array([0.3, 0.8, *_LAMINAR.values()]))
    assert start.structured_misfit is True
    assert not _structured_warnings(caplog)

    multistart = MultiStartResult(
        best=start, all_results=[start], config=MultiStartConfig(), strategy_used="full"
    )
    with caplog.at_level(logging.WARNING):
        result = multistart.to_optimization_result()
    assert result.quality_flag == "marginal"
    assert result.nlsq_diagnostics["structured_misfit"] is True
    assert len(_structured_warnings(caplog)) == 1


def test_cmaes_label_uses_the_structured_misfit_rule(caplog, monkeypatch):
    seen = []

    def verdict(result, n_physical, data):
        seen.append((n_physical, data.phi.shape, data.g2.shape, data.t1.shape, data.q, data.dt))
        return True

    monkeypatch.setattr("xpcsjax.optimization.nlsq.results.fit_has_structured_misfit", verdict)
    data = _data(10)
    cmaes = {"enable": True, "auto_select": False, "max_generations": 5, "population_size": 8}
    with caplog.at_level(logging.WARNING):
        result = fit_nlsq_cmaes(data, _config({"cmaes": {**cmaes, "restart_strategy": "none"}}))
    assert seen == [(3, (4,), (4, 10, 10), (10,), _Q, _DT)]
    if result.quality_flag != "poor":
        assert result.nlsq_diagnostics["structured_misfit"] is True
        assert len(_structured_warnings(caplog)) == 1


def test_a_real_solve_in_a_wrong_minimum_is_marginal(caplog):
    """The issue's first case, solved for real."""
    data, config = _laminar_case(n_t=28, seed=24, start=[3000.0, 0.5, 10.0, 3e-3, 0.0, 0.0, 0.0])
    config.config["optimization"]["nlsq"]["anti_degeneracy"]["per_angle_mode"] = "auto"
    with caplog.at_level(logging.WARNING):
        result = fit_nlsq_jax(data, config, use_adapter=False)
    if not np.allclose(result.parameters[8:11], _WRONG_AVERAGED[8:11], rtol=0.05):
        pytest.skip("this CPU's solve did not stop in the recorded wrong minimum")
    assert result.quality_flag == "marginal"
    assert len(_structured_warnings(caplog)) == 1


def _verdict(parameters, data, **kwargs):
    grid = SimpleNamespace(**{**data, "t1": data["t1"][:, 0], "t2": data["t2"][0]})
    return fit_has_structured_misfit(_stopped_at(parameters, data, **kwargs), 7, grid)


@pytest.mark.parametrize(
    ("basis", "flag", "expected"),
    [
        ("none_unweighted", "good", True),
        ("none_unweighted", "marginal", True),
        ("default_constant_0.01", "good", True),
        ("default_constant_0.01+shear_weights", "good", True),  # laminar_flow CMA-ES
        ("data", "good", False),  # measured errors: chi-squared has a scale
        ("none_unweighted", "poor", False),
        ("none_unweighted", "unknown", False),
    ],
)
def test_which_fits_are_judged_for_structure(basis, flag, expected):
    data, _ = _laminar_case()
    assert _verdict(_WRONG_AVERAGED, data, basis=basis, flag=flag) is expected


def _frame_noise(clean, rng):
    frames = rng.normal(0, 5e-3, clean.shape[:2])
    return clean + frames[:, :, None] + frames[:, None, :] + rng.normal(0, 5e-4, clean.shape)


def _outlier_frames(clean, rng):
    noisy = clean + rng.normal(0, 5e-4, clean.shape)
    noisy[:, 7, :] += 0.05
    noisy[:, :, 7] += 0.05
    return noisy


def _angle_contrast(clean, rng):
    contrast = np.array([0.85, 0.95, 1.05, 1.15])[:, None, None]
    return 1.0 + contrast * (clean - 1.0) + rng.normal(0, 1e-4, clean.shape)


@pytest.mark.parametrize(
    "disturb",
    [
        lambda clean, rng: clean + rng.normal(0, 1e-5, clean.shape),
        lambda clean, rng: 1.0 + 1.05 * (clean - 1.0) + rng.normal(0, 1e-5, clean.shape),
        _frame_noise,
        _outlier_frames,
        _angle_contrast,
    ],
    ids=["clean", "model_error", "frame_noise", "outlier_frames", "angle_contrast"],
)
def test_only_the_wrong_minimum_is_structured(disturb):
    data, _ = _laminar_case()
    data["g2"] = disturb(_model(_TRUE, data), np.random.default_rng(3))
    assert not _verdict(_TRUE, data)
    assert _verdict(_WRONG_AVERAGED, data)


def test_a_good_fit_to_very_noisy_data_is_not_structured():
    data, _ = _laminar_case()
    data["g2"] = _model(_TRUE, data) + np.random.default_rng(3).normal(0, 3e-2, data["g2"].shape)
    assert not _verdict(_TRUE, data)


def test_per_angle_scaling_is_read_in_ascending_angle_order():
    scaling = [0.2, 0.25, 0.3, 0.35, 1.0, 1.05, 1.1, 1.15]
    data, _ = _laminar_case(phi=(90.0, 0.0, 60.0, 30.0))
    truth = [*scaling, *_LAMINAR.values()]
    noise = np.random.default_rng(3).normal(0, 5e-4, data["g2"].shape)
    data["g2"] = _model(truth, data) + noise
    assert not _verdict(truth, data)
    data["g2"] = data["g2"][::-1]  # each angle now has another angle's scaling
    assert _verdict(truth, data)


@pytest.mark.parametrize("case", ["nan", "flat_rows", "layout"])
def test_a_fit_without_a_usable_grid_is_not_judged(case):
    data, _ = _laminar_case()
    result = _stopped_at(_WRONG_AVERAGED, data)
    grid = SimpleNamespace(**{**data, "t1": data["t1"][:, 0], "t2": data["t2"][0]})
    if case == "nan":
        grid.g2 = np.where(np.eye(32, k=3, dtype=bool), np.nan, grid.g2)
    elif case == "flat_rows":
        grid.g2 = grid.g2.ravel()
    else:
        result.parameters = result.parameters[1:]
    assert fit_has_structured_misfit(result, 7, grid) is False
