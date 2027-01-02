"""``multi_start.sampling_strategy: mixed_latin_hypercube`` (#170).

Half of the generated starts stay evenly spread over the bounds; the other half is drawn near the
configured initial values.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from xpcsjax import ConfigManager, HomodyneModel, fit_nlsq
from xpcsjax.optimization.nlsq import multistart as ms
from xpcsjax.optimization.nlsq.config import NLSQConfig
from xpcsjax.optimization.nlsq.core import fit_nlsq_multistart

MIXED = "mixed_latin_hypercube"
NAMES = ["D0", "alpha", "D_offset", "gamma_dot_t0", "beta", "gamma_dot_t_offset", "phi0"]
FULL_NAMES = ["contrast", "offset", *NAMES]
BOUNDS = np.array(
    [
        [0.0, 1.0],
        [0.5, 1.5],
        [100.0, 1e5],
        [-2.0, 2.0],
        [-1e5, 1e5],
        [1e-6, 0.5],
        [-2.0, 2.0],
        [-0.1, 0.1],
        [-10.0, 10.0],
    ]
)
CENTER = np.array([0.3, 1.0, 3000.0, 0.5, 10.0, 3e-3, 0.0, 0.0, 0.0])
# registry prior_std * log10(3) of the parameters that are not drawn on a log scale
ADDITIVE = {
    "alpha": 0.5,
    "D_offset": 200.0,
    "beta": 0.5,
    "gamma_dot_t_offset": 0.02,
    "phi0": 5.0,
}


def _column(starts: np.ndarray, name: str) -> np.ndarray:
    return starts[:, FULL_NAMES.index(name)]


@pytest.mark.parametrize(("n_starts", "n_even"), [(8, 4), (9, 5), (2, 1), (1, 1)])
def test_first_half_is_the_even_sample_unchanged(n_starts: int, n_even: int) -> None:
    mixed = ms.generate_mixed_starts(BOUNDS, n_starts, 7, CENTER, FULL_NAMES)
    even = ms.generate_lhs_starts(BOUNDS, n_starts, 7)
    assert mixed.shape == even.shape
    np.testing.assert_array_equal(mixed[:n_even], even[:n_even])
    assert not np.any(np.all(mixed[n_even:] == even[n_even:], axis=1))


def test_local_half_is_near_the_configured_values() -> None:
    local = ms.generate_mixed_starts(BOUNDS, 400, 7, CENTER, FULL_NAMES)[200:]
    for name in ("D0", "gamma_dot_t0"):
        u = np.log(_column(local, name) / CENTER[FULL_NAMES.index(name)]) / np.log(3.0)
        assert -1 <= u.min() < -0.95
        assert 0.95 < u.max() <= 1
        assert abs(np.median(u)) < 0.05  # even on a log scale, not on a linear one
    for name, prior_std in ADDITIVE.items():
        u = (_column(local, name) - CENTER[FULL_NAMES.index(name)]) / (prior_std * np.log10(3.0))
        assert -1 <= u.min() < -0.95
        assert 0.95 < u.max() <= 1


def test_local_half_still_spreads_contrast_and_offset_over_their_bounds() -> None:
    local = ms.generate_mixed_starts(BOUNDS, 400, 7, CENTER, FULL_NAMES)[200:]
    for name, (low, high) in (("contrast", (0.0, 1.0)), ("offset", (0.5, 1.5))):
        column = _column(local, name)
        assert low <= column.min() < low + 0.05
        assert high - 0.05 < column.max() <= high


def test_same_seed_repeats_and_another_seed_differs() -> None:
    first = ms.generate_mixed_starts(BOUNDS, 8, 7, CENTER, FULL_NAMES)
    np.testing.assert_array_equal(first, ms.generate_mixed_starts(BOUNDS, 8, 7, CENTER, FULL_NAMES))
    other = ms.generate_mixed_starts(BOUNDS, 8, 8, CENTER, FULL_NAMES)
    assert not np.any(first[4:] == other[4:])


def test_narrow_bounds_cut_the_local_range_without_piling_starts_on_the_bound() -> None:
    bounds = BOUNDS.copy()
    bounds[FULL_NAMES.index("D0")] = [2900.0, 3100.0]
    bounds[FULL_NAMES.index("phi0")] = [0.0, 10.0]  # the configured value is on the bound
    local = ms.generate_mixed_starts(bounds, 100, 7, CENTER, FULL_NAMES)[50:]
    assert np.all((local >= bounds[:, 0]) & (local <= bounds[:, 1]))
    assert np.unique(_column(local, "D0")).size == 50
    assert np.unique(_column(local, "phi0")).size == 50


def test_fixed_parameter_keeps_its_exact_value() -> None:
    bounds = BOUNDS.copy()
    bounds[FULL_NAMES.index("D0")] = 3000.0
    bounds[FULL_NAMES.index("beta")] = 0.0
    mixed = ms.generate_mixed_starts(bounds, 8, 7, CENTER, FULL_NAMES)
    assert set(_column(mixed, "D0")) == {3000.0}
    assert set(_column(mixed, "beta")) == {0.0}


def test_zero_start_of_a_log_scale_parameter_gives_finite_starts_in_bounds() -> None:
    bounds, center = BOUNDS.copy(), CENTER.copy()
    i = FULL_NAMES.index("gamma_dot_t0")
    bounds[i, 0] = center[i] = 0.0
    local = ms.generate_mixed_starts(bounds, 100, 7, center, FULL_NAMES)[50:]
    assert np.all(np.isfinite(local))
    column = _column(local, "gamma_dot_t0")
    assert np.unique(column).size == 50
    assert 0.0 <= column.min()
    assert column.max() <= 0.1 * np.log10(3.0)


# ---------------------------------------------------------------------------
# run_multistart_nlsq
# ---------------------------------------------------------------------------


def _run(strategy: str = MIXED, n_starts: int = 8, **kwargs: Any) -> np.ndarray:
    """Return the starts that were really fitted, in order."""

    def fit(data: dict[str, Any], start: np.ndarray) -> ms.SingleStartResult:
        return ms.SingleStartResult(0, start, start, float(np.sum(start**2)), success=True)

    options = {k: kwargs.pop(k) for k in ("use_screening",) if k in kwargs}
    config = ms.MultiStartConfig(
        enable=True, n_starts=n_starts, seed=7, n_workers=1, sampling_strategy=strategy, **options
    )
    result = ms.run_multistart_nlsq({"c2_exp": np.ones(4)}, BOUNDS, config, fit, **kwargs)
    return np.array([r.initial_params for r in result.all_results])


def test_run_fits_the_configured_start_and_the_mixed_starts() -> None:
    starts = _run(custom_starts=[CENTER], param_names=FULL_NAMES)
    np.testing.assert_array_equal(starts[0], CENTER)
    np.testing.assert_array_equal(
        starts[1:], ms.generate_mixed_starts(BOUNDS, 8, 7, CENTER, FULL_NAMES)
    )


@pytest.mark.parametrize("outside", [None, 1e9, float("nan")])
def test_without_a_usable_start_it_warns_and_spreads_all_starts(caplog, outside) -> None:
    center = None
    if outside is not None:
        bad = CENTER.copy()
        bad[2] = outside
        center = [bad]
    with caplog.at_level("WARNING"):
        starts = _run(custom_starts=center, param_names=FULL_NAMES)
    np.testing.assert_array_equal(starts, ms.generate_lhs_starts(BOUNDS, 8, 7))
    assert [r for r in caplog.records if MIXED in r.getMessage() and r.levelname == "WARNING"]


def test_it_needs_the_parameter_names() -> None:
    with pytest.raises(ValueError, match="param_names"):
        _run(custom_starts=[CENTER])


def test_no_generated_starts_still_fits_the_configured_one() -> None:
    starts = _run(n_starts=0, custom_starts=[CENTER], param_names=FULL_NAMES)
    np.testing.assert_array_equal(starts, [CENTER])


@pytest.mark.parametrize("strategy", [MIXED, "latin_hypercube"])
def test_screening_warns_that_it_drops_the_local_starts(caplog, strategy: str) -> None:
    with caplog.at_level("WARNING"):
        _run(
            strategy,
            use_screening=True,
            cost_func=lambda p: float(p[2]),
            custom_starts=[CENTER],
            param_names=FULL_NAMES,
        )
    warned = [r for r in caplog.records if "use_screening" in r.getMessage()]
    assert bool(warned) is (strategy == MIXED)


# ---------------------------------------------------------------------------
# Configuration and the public entry points
# ---------------------------------------------------------------------------


def test_the_configuration_accepts_it(caplog) -> None:
    with caplog.at_level("WARNING"):
        parsed = NLSQConfig.from_dict({"multi_start": {"enable": True, "sampling_strategy": MIXED}})
    assert parsed.multi_start_sampling_strategy == MIXED
    assert not parsed.validate()
    assert not [r for r in caplog.records if "sampling_strategy" in r.getMessage()]


def _problem(mode: str, **parameters: Any) -> tuple[dict[str, Any], ConfigManager]:
    k = 7 if mode == "laminar_flow" else 3
    config = {
        "analysis_mode": mode,
        "analyzer_parameters": {
            "dt": 0.1,
            "start_frame": 1,
            "end_frame": 12,
            "frame_step": 1,
            "time_unit": "seconds",
            "scattering": {"wavevector_q": 0.0237},
            "geometry": {"stator_rotor_gap": 2e6},
        },
        "initial_parameters": {
            "parameter_names": NAMES[:k],
            "values": CENTER[2 : 2 + k].tolist(),
            **parameters,
        },
        "optimization": {
            "nlsq": {
                "max_iterations": 5,
                "multi_start": {
                    "enable": True,
                    "n_starts": 4,
                    "seed": 7,
                    "n_workers": 1,
                    "sampling_strategy": MIXED,
                },
            }
        },
    }
    model = HomodyneModel(config)
    phi, t = np.linspace(0.0, 90.0, 4), np.asarray(model.time_array)
    c2 = np.asarray(model.compute_c2(CENTER[2 : 2 + k], phi, contrast=0.3, offset=1.0))
    data = {
        "phi_angles_list": phi,
        "c2_exp": c2,
        "t1": t,
        "t2": t,
        "wavevector_q_list": np.array([0.0237]),
    }
    return data, ConfigManager(config_override=config)


def test_laminar_flow_draws_local_starts_for_the_free_parameters() -> None:
    """A fixed parameter in the middle must not shift the names against the columns."""
    data, config = _problem("laminar_flow", fixed_parameters={"alpha": 0.5})
    result = fit_nlsq_multistart(data, config)
    starts = np.array([r.initial_params for r in result.all_results])
    assert starts.shape == (5, len(FULL_NAMES))
    assert set(_column(starts, "alpha")) == {0.5}
    local = starts[3:]
    for name in ("D0", "gamma_dot_t0"):
        ratio = _column(local, name) / CENTER[FULL_NAMES.index(name)]
        assert np.all((ratio >= 1 / 3) & (ratio <= 3))
    assert np.all(np.abs(_column(local, "D_offset") - 10.0) <= 200 * np.log10(3.0))


@pytest.mark.parametrize("mode", ["static_anisotropic", "static_isotropic"])
def test_static_modes_reject_it(mode: str) -> None:
    data, config = _problem(mode)
    with pytest.raises(ValueError, match=f"{MIXED}.*laminar_flow"):
        fit_nlsq(data, config)


def test_two_component_rejects_it() -> None:
    data, config = _problem("static_isotropic")
    raw = {**config.config, "analysis_mode": "two_component"}
    del raw["initial_parameters"]
    with pytest.raises(ValueError, match=f"{MIXED}.*laminar_flow"):
        fit_nlsq(data, ConfigManager(config_override=raw))
