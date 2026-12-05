"""Unrepresentable or non-finite numbers in user config must not raise or leak (audit A13, A14)."""

from __future__ import annotations

import pytest

from xpcsjax.config.physics_validation_base import (
    ConstraintSeverity,
    PhysicsViolation,
    is_non_finite,
)
from xpcsjax.config.physics_validators import validate_single_parameter
from xpcsjax.optimization.nlsq import config as hom
from xpcsjax.optimization.nlsq import heterodyne_config as het
from xpcsjax.optimization.nlsq.config import NLSQConfig
from xpcsjax.optimization.nlsq.transforms import normalize_x_scale_map

HUGE = 10**400


@pytest.mark.parametrize("mod", [hom, het])
def test_safe_float_returns_default_for_integer_beyond_float_range(mod):
    assert mod.safe_float(HUGE, 1.5) == 1.5
    assert mod.safe_float(-HUGE, 1.5) == 1.5


@pytest.mark.parametrize("mod", [hom, het])
def test_safe_int_returns_default_for_float_infinity(mod):
    assert mod.safe_int(float("inf"), 1000) == 1000
    assert mod.safe_int(float("-inf"), 1000) == 1000


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_homodyne_safe_float_rejects_non_finite_like_the_heterodyne_twin(bad):
    assert hom.safe_float(bad, 1e-8) == 1e-8


def test_nan_ftol_cannot_reach_a_validated_config():
    cfg = NLSQConfig.from_dict({"ftol": float("nan")})
    assert cfg.ftol == 1e-8
    assert cfg.validate() == []


def test_x_scale_override_beyond_float_range_is_ignored_not_raised():
    assert normalize_x_scale_map({"D0": HUGE, "alpha": 2.0}) == {"alpha": 2.0}


def test_physics_validator_reports_integer_beyond_float_range():
    assert is_non_finite(HUGE) is True
    violations = validate_single_parameter("D0", HUGE)
    assert [v.severity for v in violations] == [ConstraintSeverity.ERROR]
    line = violations[0].format()  # the scientific format of the huge int overflows too
    assert "D0" in line and "non-finite" in line


def test_violation_format_keeps_scientific_notation_for_ordinary_values():
    v = PhysicsViolation("D0", 1234.5, "msg", ConstraintSeverity.WARNING)
    assert v.format() == "D0 = 1.234e+03: msg [warning]"


def test_multistart_quiet_settings_disable_the_progress_bar_a15():
    """A15: NLSQConfig progress.enable=False / verbose=0 must reach the multistart solver."""
    from contextlib import redirect_stderr
    from io import StringIO

    import numpy as np

    from xpcsjax.optimization.nlsq.config import NLSQConfig
    from xpcsjax.optimization.nlsq.multistart import (
        MultiStartConfig,
        SingleStartResult,
        run_multistart_nlsq,
    )

    settings = NLSQConfig.from_dict(
        {
            "progress": {"enable": False, "verbose": 0},
            "multi_start": {"enable": True, "n_starts": 2, "n_workers": 1},
        }
    )
    config = MultiStartConfig.from_nlsq_config(settings)
    assert (config.enable_progress_bar, config.verbose) == (False, 0)
    assert MultiStartConfig().enable_progress_bar is True  # default unchanged

    def fit(data, initial):
        return SingleStartResult(0, initial, initial, 1.0, success=True)

    stderr = StringIO()
    with redirect_stderr(stderr):
        run_multistart_nlsq({"c2_exp": np.ones((1, 4, 4))}, np.array([[0.0, 1.0]]), config, fit)
    assert "Multi-start NLSQ:" not in stderr.getvalue()


def test_sorted_angle_inputs_rejects_count_mismatch_a31():
    import numpy as np
    import pytest

    from xpcsjax.optimization.nlsq.heterodyne_result_builder import sorted_angle_inputs

    c2 = np.ones((3, 4, 4))
    with pytest.raises(ValueError, match="one-to-one"):
        sorted_angle_inputs(c2, np.array([30.0, 10.0]), None)
    with pytest.raises(ValueError, match="one-to-one"):  # ascending phi must not bypass the guard
        sorted_angle_inputs(c2, np.array([10.0, 30.0]), None)
    # valid unsorted input still reorders; a 2-D single-angle matrix still passes through
    order, c2s, phis, _ = sorted_angle_inputs(c2, np.array([30.0, 10.0, 20.0]), None)
    assert list(order) == [1, 2, 0] and list(phis) == [10.0, 20.0, 30.0]
    assert sorted_angle_inputs(np.ones((4, 4)), np.array([10.0]), None) is None


# --- A41: L4 gate, sequential kwargs, and per-angle initial scaling ---------------------------


def _l4_cfg(**gm):
    from types import SimpleNamespace

    block = {"enable": True, **gm}
    return SimpleNamespace(
        config={"optimization": {"nlsq": {"anti_degeneracy": {"gradient_monitoring": block}}}}
    )


@pytest.mark.parametrize(
    "gm",
    [
        {"ratio_threshold": 10**400},
        {"ratio_threshold": float("nan")},
        {"ratio_threshold": float("inf")},
        {"consecutive_triggers": float("inf")},
        {"consecutive_triggers": float("nan")},
    ],
)
def test_l4_gate_keeps_defaults_for_unusable_values(gm, caplog):
    from xpcsjax.optimization.nlsq.wrapper import _homodyne_l4_monitoring_enabled

    with caplog.at_level("WARNING"):
        assert _homodyne_l4_monitoring_enabled(_l4_cfg(**gm)) == (True, 0.01, 5)
    assert "is not a finite number" in caplog.text


def test_l4_gate_accepts_numeric_strings_and_ints():
    from xpcsjax.optimization.nlsq.wrapper import _homodyne_l4_monitoring_enabled

    out = _homodyne_l4_monitoring_enabled(_l4_cfg(ratio_threshold="0.05", consecutive_triggers=7))
    assert out == (True, 0.05, 7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ftol": 10**400},
        {"ftol": float("nan")},
        {"xtol": float("inf")},
        {"max_nfev": float("inf")},
        {"x_scale": 10**400},
        {"f_scale": float("nan")},
        {"diff_step": 10**400},
    ],
)
def test_sequential_kwargs_drop_unusable_values_instead_of_raising(kwargs):
    from xpcsjax.optimization.nlsq.strategies.sequential import _normalize_least_squares_kwargs

    assert _normalize_least_squares_kwargs(dict(kwargs), 3, None) == {}


def test_sequential_kwargs_keep_valid_values_strings_and_none():
    from xpcsjax.optimization.nlsq.strategies.sequential import _normalize_least_squares_kwargs

    out = _normalize_least_squares_kwargs(
        {"ftol": "1e-8", "max_nfev": "50", "diff_step": None, "f_scale": 2}, 3, None
    )
    assert out == {"ftol": 1e-8, "max_nfev": 50, "diff_step": None, "f_scale": 2.0}


@pytest.mark.parametrize("bad", [10**400, float("inf"), float("nan")])
def test_per_angle_initial_scaling_ignores_unusable_entries(bad):
    from types import SimpleNamespace

    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.core import _load_initial_params_from_config

    scaling = {"contrast": [bad, 0.3], "offset": [0.9, 1.0]}
    cfg = SimpleNamespace(
        config={
            "initial_parameters": {
                "parameter_names": [],
                "values": [],
                "per_angle_scaling": scaling,
            }
        }
    )
    assert _load_initial_params_from_config(cfg, AnalysisMode.STATIC_ISOTROPIC)[1] is None


def test_per_angle_initial_scaling_accepts_numeric_strings():
    from types import SimpleNamespace

    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.core import _load_initial_params_from_config

    scaling = {"contrast": ["0.3", 0.4], "offset": [0.9, 1.0]}
    cfg = SimpleNamespace(
        config={
            "initial_parameters": {
                "parameter_names": [],
                "values": [],
                "per_angle_scaling": scaling,
            }
        }
    )
    got = _load_initial_params_from_config(cfg, AnalysisMode.STATIC_ISOTROPIC)[1]
    assert got == {"contrast": [0.3, 0.4], "offset": [0.9, 1.0]}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x_scale": {"D0": "nan"}},
        {"diff_step": {"D0": float("inf")}},
        {"x_scale": {"D0": 10**400}},
    ],
)
def test_sequential_mapping_values_must_be_finite(kwargs):
    from xpcsjax.optimization.nlsq.strategies.sequential import _normalize_least_squares_kwargs

    assert _normalize_least_squares_kwargs(dict(kwargs), 2, ["D0", "alpha"]) == {}


def test_sequential_mapping_accepts_finite_values_and_strings():
    from xpcsjax.optimization.nlsq.strategies.sequential import _normalize_least_squares_kwargs

    out = _normalize_least_squares_kwargs(
        {"x_scale": {"D0": "2.5", "alpha": 3}}, 2, ["D0", "alpha"]
    )
    assert out["x_scale"].tolist() == [2.5, 3.0]


@pytest.mark.parametrize("key", ["gtol", "ftol", "xtol", "max_nfev", "max_iterations"])
@pytest.mark.parametrize("bad", [HUGE, float("nan"), float("inf"), "oops"])
def test_recovery_convergence_drops_unrepresentable_values(key, bad):
    from xpcsjax.optimization.nlsq.wrapper import _resolve_recovery_convergence

    assert _resolve_recovery_convergence({key: bad}) == {}


def test_recovery_convergence_keeps_valid_values_and_defaults_when_absent():
    from xpcsjax.optimization.nlsq.wrapper import _resolve_recovery_convergence

    assert _resolve_recovery_convergence({}) == {}
    got = _resolve_recovery_convergence(
        {"gtol": "1e-7", "tolerance": 1e-9, "xtol": 1e-8, "max_iterations": 250}
    )
    assert got == {"gtol": 1e-7, "ftol": 1e-9, "xtol": 1e-8, "max_nfev": 250}
    assert isinstance(got["max_nfev"], int)


def test_public_fit_with_unrepresentable_gtol_does_not_raise():
    from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
    from xpcsjax.config import ConfigManager
    from xpcsjax.optimization.nlsq.core import fit_nlsq_jax

    data = _synthetic_data("static_isotropic", n_t=10, n_phi=1)
    cfg = ConfigManager(
        config_override=_config(
            "static_isotropic", extra_top={"optimization": {"nlsq": {"gtol": HUGE}}}
        )
    )
    assert fit_nlsq_jax(data, cfg, use_adapter=False) is not None


@pytest.mark.parametrize("bad", [HUGE, -HUGE, float("nan"), float("inf")])
def test_config_memory_fraction_ignores_unrepresentable_values(monkeypatch, bad):
    from xpcsjax.optimization.nlsq.memory import MEMORY_FRACTION_ENV_VAR, config_memory_fraction

    monkeypatch.delenv(MEMORY_FRACTION_ENV_VAR, raising=False)
    cfg = {"optimization": {"nlsq": {"memory_fraction": bad}}}
    assert config_memory_fraction(cfg) is None
    assert config_memory_fraction({"optimization": {"nlsq": {"memory_fraction": 0.4}}}) == 0.4
    monkeypatch.setenv(MEMORY_FRACTION_ENV_VAR, "0.5")
    assert config_memory_fraction(cfg) is None  # env var precedence unchanged


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 0.0, -2.0, "-inf"])
def test_x_scale_map_drops_non_positive_or_non_finite_scales(bad):
    from xpcsjax.optimization.nlsq.transforms import build_per_parameter_x_scale

    scales = normalize_x_scale_map({"D0": bad, "contrast": bad, "alpha": 2.0})
    assert scales == {"alpha": 2.0}
    built = build_per_parameter_x_scale(
        True, 2, ["D0", "alpha", "D_offset"], "static_isotropic", scales
    )
    assert built is not None and (built > 0).all() and (built < float("inf")).all()


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), "oops"])
def test_out_of_core_dof_helper_ignores_unusable_threshold(bad):
    from xpcsjax.optimization.nlsq.strategies.out_of_core import _effective_param_count_for_ooc

    default = _effective_param_count_for_ooc(True, 9, 4, 7, {})
    assert (
        _effective_param_count_for_ooc(True, 9, 4, 7, {"constant_scaling_threshold": bad})
        == default
    )


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), "oops", None])
def test_resolve_per_angle_mode_defaults_for_unusable_threshold(bad):
    from xpcsjax.optimization.nlsq.per_angle_mode import resolve_per_angle_mode

    assert resolve_per_angle_mode("auto", 4, bad) == "averaged"  # default threshold 3
    assert resolve_per_angle_mode("auto", 2, bad) == "individual"


def test_resolve_per_angle_mode_keeps_exact_ints_and_numeric_strings():
    from xpcsjax.optimization.nlsq.per_angle_mode import resolve_per_angle_mode

    assert resolve_per_angle_mode("auto", 4, 5) == "individual"
    assert resolve_per_angle_mode("auto", 4, "4") == "averaged"
    assert resolve_per_angle_mode("auto", 4, HUGE) == "individual"


@pytest.mark.parametrize(
    "bad",
    [
        [HUGE, 0.4],
        [float("nan"), 0.4],
        [float("inf"), 0.4],
        [[0.3, 0.4], [0.3, 0.4]],
        "oops",
        [None, 1],
    ],
)
@pytest.mark.parametrize("key", ["contrast", "offset"])
def test_direct_per_angle_overrides_unusable_are_warned_and_ignored(key, bad):
    import logging

    from xpcsjax.optimization.nlsq.parameter_utils import parse_per_angle_scaling_overrides

    c, o = parse_per_angle_scaling_overrides({key: bad}, 2, logging.getLogger("t"))
    assert c is None and o is None


def test_direct_per_angle_overrides_valid_and_wrong_length_unchanged():
    import logging

    from xpcsjax.optimization.nlsq.parameter_utils import parse_per_angle_scaling_overrides

    log = logging.getLogger("t")
    c, o = parse_per_angle_scaling_overrides({"contrast": [0.3, 0.4], "offset": [1, 1.1]}, 2, log)
    assert c.tolist() == [0.3, 0.4] and o.tolist() == [1.0, 1.1]
    c, o = parse_per_angle_scaling_overrides({"contrast": [0.3], "offset": [1, 1.1]}, 2, log)
    assert c is None and o.tolist() == [1.0, 1.1]
