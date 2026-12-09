"""Audit round 6 (batch A) regression tests."""

from __future__ import annotations

import dataclasses
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from xpcsjax.optimization.nlsq import adapter as adapter_mod
from xpcsjax.optimization.nlsq.config import NLSQConfig
from xpcsjax.optimization.nlsq.data_prep import validate_bounds, validate_initial_params
from xpcsjax.optimization.nlsq.fallback_chain import OptimizationStrategy
from xpcsjax.optimization.nlsq.parameter_utils import compute_quantile_per_angle_scaling
from xpcsjax.optimization.nlsq.recovery import execute_with_recovery
from xpcsjax.optimization.nlsq.result_builder import normalize_nlsq_result
from xpcsjax.optimization.nlsq.validation import FitQualityConfig

# --- index 1: null thresholds take the defaults -----------------------------------------


def test_fit_quality_config_null_thresholds_use_defaults():
    cfg = FitQualityConfig.from_validation_config(
        {
            "chi2_good_threshold": None,
            "chi2_acceptable_threshold": None,
            "min_parameter_significance": None,
            "max_condition_number": None,
        }
    )
    assert cfg == FitQualityConfig()


# --- index 2: object result without pcov carries the placeholder flag --------------------


def test_object_result_without_pcov_is_flagged_placeholder():
    result = SimpleNamespace(x=np.array([1.0, 2.0]), success=True)
    _, pcov, info = normalize_nlsq_result(result)
    assert np.all(np.isnan(pcov))
    assert info["covariance_is_placeholder"] is True


# --- index 4: dropped callback kwargs are warned, not claimed as injected ----------------


def test_unsupported_callback_kwargs_warn_instead_of_claiming_injection(monkeypatch):
    fake_logger = MagicMock()
    monkeypatch.setattr(adapter_mod, "logger", fake_logger)

    def curve_fit(f, xdata, ydata, p0=None, **kwargs):  # no named callback params
        return None

    adapter_mod._log_injected_callbacks(curve_fit, {"loss_augmentation": 1, "p0": 2})
    assert fake_logger.warning.called
    warned = str(fake_logger.warning.call_args)
    assert "loss_augmentation" in warned
    assert "p0" not in warned  # a named parameter is accepted
    assert all("loss_augmentation" not in str(c) for c in fake_logger.debug.call_args_list)


# --- index 5: chunk flattening without Python-list round-trips ----------------------------


class _NoToList(np.ndarray):
    def tolist(self):  # pragma: no cover - failure path
        raise AssertionError("tolist round-trip")


def _chunk(g2, t1, t2, phi, *, guard):
    wrap = (lambda a: a.view(_NoToList)) if guard else (lambda a: a)
    return SimpleNamespace(g2=wrap(g2), t1=wrap(t1), t2=wrap(t2), phi=phi)


def test_quantile_scaling_chunked_has_no_list_roundtrip_and_matches_flat():
    rng = np.random.default_rng(0)
    n = 600
    t1 = rng.uniform(0, 10, n)
    t2 = rng.uniform(0, 10, n)
    phi = np.where(np.arange(n) % 2 == 0, 0.0, 45.0)
    g2 = 1.0 + 0.4 * np.exp(-np.abs(t1 - t2)) + 0.01 * rng.standard_normal(n)
    flat = SimpleNamespace(g2_flat=g2, t1_flat=t1, t2_flat=t2, phi_flat=phi)
    half = n // 2
    chunks = SimpleNamespace(
        chunks=[
            _chunk(g2[:half], t1[:half], t2[:half], phi[:half], guard=True),
            _chunk(g2[half:], t1[half:], t2[half:], phi[half:], guard=True),
        ]
    )
    expected = compute_quantile_per_angle_scaling(flat)
    got = compute_quantile_per_angle_scaling(chunks)
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_array_equal(got[1], expected[1])


# --- index 6: bounds=None is normalised before the solver calls --------------------------


@pytest.mark.parametrize("strategy", [OptimizationStrategy.STANDARD, OptimizationStrategy.LARGE])
def test_recovery_unbounded_forwards_infinite_bounds(strategy):
    seen: list = []

    def solver(*args, bounds=None, **kwargs):
        seen.append(bounds)
        if bounds is None:
            raise TypeError("bounds must not be None")
        return np.array([2.0, 1.3]), np.diag([1e-4, 2e-4])

    x = np.arange(20) / 10.0
    execute_with_recovery(
        residual_fn=lambda xd, a, b: a * np.exp(-b * xd),
        xdata=x,
        ydata=2.0 * np.exp(-1.3 * x),
        initial_params=np.array([1.0, 1.0]),
        bounds=None,
        strategy=strategy,
        log=logging.getLogger("test_audit_round6_a"),
        loss_name="linear",
        x_scale_value="jac",
        handle_nlsq_result_fn=lambda r, s: (r[0], r[1], {}),
        curve_fit_fn=solver,
        curve_fit_large_fn=solver,
    )
    assert seen
    assert all(b is not None and b[0] == -np.inf and b[1] == np.inf for b in seen)


# --- index 8: NaN bounds / initial params are rejected -----------------------------------


def test_validate_bounds_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        validate_bounds((np.array([0.0, np.nan]), np.array([1.0, 1.0])), 2)
    with pytest.raises(ValueError, match="NaN"):
        validate_bounds((np.array([0.0, 0.0]), np.array([1.0, np.nan])), 2)


def test_validate_initial_params_rejects_nan():
    with pytest.raises(ValueError, match="finite"):
        validate_initial_params(np.array([0.5, np.nan]), (np.zeros(2), np.ones(2)))


# --- index 9: null boolean flags take the field defaults ---------------------------------


def test_nlsq_config_null_flags_use_defaults():
    nulls = {
        "streaming": {"enable": None},
        "stratified": {"enable": None},
        "recovery": {"enable": None},
        "progress": {"enable": None},
        "hybrid_streaming": {
            "enable": None,
            "normalize": None,
            "enable_checkpoints": None,
            "validate_numerics": None,
            "enable_warm_start_detection": None,
            "enable_adaptive_warmup_lr": None,
            "enable_cost_guard": None,
            "enable_step_clipping": None,
        },
        "multi_start": {"enable": None, "use_screening": None},
        "anti_degeneracy": {
            "execute_layers": None,
            "hierarchical": {"enable": None},
            "regularization": {"auto_tune_lambda": None},
            "gradient_monitoring": {"enable": None},
        },
        "cmaes": {
            "enable": None,
            "warmstart_auto_skip": None,
            "refine_with_nlsq": None,
            "auto_select": None,
            "normalize": None,
        },
        "quality_validation": {
            "enable": None,
            "warn_on_max_restarts": None,
            "warn_on_bounds_hit": None,
            "warn_on_convergence_failure": None,
        },
    }
    assert dataclasses.asdict(NLSQConfig.from_dict(nulls)) == dataclasses.asdict(
        NLSQConfig.from_dict({})
    )
