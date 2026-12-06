"""A66 (NaN seed scores) and A67 (warm-start log filter is thread-scoped)."""

import logging
import threading
from types import SimpleNamespace

import numpy as np

from xpcsjax.optimization.nlsq.heterodyne_core import (
    _cmaes_keep_best_over_seeds,
    _quiet_warm_start_probe_logging,
)


def _run(seeds, ssr_by_seed):
    results = {s: SimpleNamespace(success=True, parameters=np.array([float(s)])) for s in seeds}
    return _cmaes_keep_best_over_seeds(
        run_one_seed=lambda s: results[s],
        seeds=seeds,
        data_ssr=lambda p: ssr_by_seed[int(p[0])],
    ), results


def test_nan_scored_first_seed_does_not_beat_a_finite_later_seed():
    (best, ssr, seed), results = _run([42, 43], {42: float("nan"), 43: 0.2})
    assert seed == 43 and ssr == 0.2 and best is results[43]


def test_single_seed_keeps_identity_and_earliest_finite_tie_wins():
    (best, _ssr, seed), results = _run([7], {7: float("nan")})
    assert best is results[7] and seed == 7
    (best, ssr, seed), _ = _run([1, 2], {1: 0.5, 2: 0.5})
    assert seed == 1 and ssr == 0.5


def test_probe_filter_drops_only_the_owner_threads_matching_records():
    logger = logging.getLogger("nlsq.test_probe_thread_scope")
    logger.setLevel(logging.WARNING)
    seen: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    handler = _Capture()
    logger.addHandler(handler)
    try:
        with _quiet_warm_start_probe_logging():
            logger.warning("Optimization failed: own thread")  # dropped
            other = threading.Thread(target=lambda: logger.warning("Optimization failed: other"))
            other.start()
            other.join()
            logger.warning("unexpected own-thread message")  # kept
        logger.warning("Optimization failed: after the probe")  # kept
    finally:
        logger.removeHandler(handler)
    assert seen == [
        "Optimization failed: other",
        "unexpected own-thread message",
        "Optimization failed: after the probe",
    ]


# ---- A68: L4 thresholds agree between the callback and the post-solve fallback ----


def _l4(cov, metadata=None, **cfg):
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
    from xpcsjax.optimization.nlsq.heterodyne_core import _post_solve_covariance_l4

    joint = SimpleNamespace(covariance=cov, metadata=metadata or {})
    return _post_solve_covariance_l4(joint, NLSQConfig(enable_gradient_monitoring=True, **cfg))


def test_default_ratio_threshold_is_the_documented_fraction():
    from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig

    assert NLSQConfig().gradient_ratio_threshold == 0.01


def test_identity_covariance_is_not_collapse_under_the_default_threshold():
    block = _l4(np.eye(3))
    assert block["collapse_detected"] is False and block["max_gradient_ratio"] == 1.0
    assert block["threshold_used"] == 100.0  # 1 / 0.01 as a condition-number threshold


def test_ill_conditioned_and_singular_covariances_are_collapse():
    assert _l4(np.diag([1.0, 1.0, 1e-4]))["collapse_detected"] is True
    assert _l4(np.diag([1.0, 1.0, 0.0]))["collapse_detected"] is True


def test_legacy_condition_number_threshold_keeps_its_meaning():
    block = _l4(np.diag([1.0, 1.0, 1e-3]), gradient_ratio_threshold=100.0)
    assert block["threshold_used"] == 100.0 and block["collapse_detected"] is True


def test_unavailable_covariance_is_unknown_not_collapse():
    for cov, meta in (
        (None, {}),
        (np.full((3, 3), np.nan), {}),
        (np.eye(3), {"covariance_is_placeholder": True}),
    ):
        block = _l4(cov, meta)
        assert block["collapse_detected"] is False and np.isnan(block["max_gradient_ratio"])


# ---- A64: sequential fit with the default singleton scaling pair ----


def test_sequential_public_fit_shares_the_default_scalar_scaling_across_angles():
    from tests.optimization.test_heterodyne_hybrid_streaming import _make_synthetic_heterodyne
    from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_multi_phi

    model, c2, phi = _make_synthetic_heterodyne(n_phi=2, n_t=5)
    contrast0 = np.array(model.scaling.contrast, copy=True)
    assert np.size(model.scaling.contrast) == 1  # the default singleton pair
    result = fit_nlsq_multi_phi(model, c2, phi, config=None)
    assert np.all(np.isfinite(result.parameters))
    assert result.nlsq_diagnostics["covariance_structure"] == "block_diagonal_sequential"
    np.testing.assert_array_equal(model.scaling.contrast, contrast0)  # not mutated


def test_sequential_fit_rejects_ambiguous_scaling_length_before_solving():
    import pytest

    from tests.optimization.test_heterodyne_hybrid_streaming import _make_synthetic_heterodyne
    from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_multi_phi

    model, c2, phi = _make_synthetic_heterodyne(n_phi=3, n_t=5)
    model.scaling.contrast = np.array([1.0, 0.9])  # neither 1 nor n_phi=3
    with pytest.raises(ValueError, match="one shared value or one per angle"):
        fit_nlsq_multi_phi(model, c2, phi, config=None)
