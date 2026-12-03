"""The far-lag scatter block attached by ``compute_fit_quality`` (service/fit_quality.py).

The block is advisory. These tests pin what it reports (against a separate
brute-force oracle) and, above all, that it can never change anything the metric
reported before it existed.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import xpcsjax.service.fit_quality as fq
import xpcsjax.service.noise_scale as ns
import xpcsjax.viz.nlsq_plots as viz
from xpcsjax.optimization.nlsq.results import OptimizationResult

N = 64  # far-lag cutoff L = 32: 496 tail cells (>= 30) per angle
SCALES = np.array([0.02, 0.05, 0.08])  # distinct per-angle noise scale
PHI3 = np.array([0.0, 45.0, 90.0])
NS_MODULE = "xpcsjax.service.noise_scale"
LOGGER = "xpcsjax.service.fit_quality"


def _result() -> OptimizationResult:
    return OptimizationResult(
        parameters=np.array([1.0, 2.0]),
        uncertainties=np.array([0.1, 0.1]),
        covariance=np.eye(2) * 0.01,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        convergence_status="converged",
        iterations=1,
        execution_time=0.0,
        device_info={},
        sigma_is_default=False,
    )


def _cm(mode: str) -> SimpleNamespace:
    return SimpleNamespace(
        get_config=lambda: {"analysis_mode": mode},
        get_model=lambda: object(),
        config={"analysis_mode": mode},
    )


@pytest.fixture
def stub_heterodyne_model(monkeypatch):
    """Stand in for the stateful heterodyne model ``compute_fit_quality`` builds."""
    import xpcsjax.core.heterodyne_model_stateful as hm

    class _Stub:
        @classmethod
        def from_config(cls, cfg):
            return cls()

        def sync_time_axis(self, t, n_tail_clamped=0):
            return None

    monkeypatch.setattr(hm, "HeterodyneModel", _Stub)


def _synthetic(n_phi: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(c2, fit)`` with per-angle noise scales; residual = c2 - fit differs from c2."""
    rng = np.random.default_rng(seed)
    scale = SCALES[:n_phi, None, None]
    c2 = 1.0 + rng.normal(0.0, 1.0, size=(n_phi, N, N)) * scale
    fit = c2 - rng.normal(0.0, 1.0, size=(n_phi, N, N)) * 0.3 * scale
    return c2, fit


def _patch_eval(monkeypatch, fit, fail=()):
    def _eval(model, result, data, cfg, phi, phi_index=None, **kwargs):
        if phi_index in fail:
            raise RuntimeError("boom")
        return fit[phi_index]

    monkeypatch.setattr(viz, "_evaluate_c2_per_angle", _eval)


def _compute(c2, phi, mode="laminar_flow"):
    return fq.compute_fit_quality(_result(), {"c2_exp": c2, "phi_angles_list": phi}, _cm(mode))


def _brute(x: np.ndarray, valid_with: np.ndarray | None = None) -> tuple[float, float, int]:
    """Independent oracle: (scatter, median, n_cells) over far-lag strict-upper cells, frame 0 out."""
    n = x.shape[0]
    i, j = np.triu_indices(n, k=max(1, n // 2))
    keep = i >= 1
    v = x[i[keep], j[keep]]
    ok = np.isfinite(v)
    if valid_with is not None:
        ok &= np.isfinite(valid_with[i[keep], j[keep]])
    v = v[ok]
    med = float(np.median(v))
    return 1.4826 * float(np.median(np.abs(v - med))), med, int(v.size)


def _non_noise(block: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in block.items() if k != "noise_scale"}


def _same(a: Any, b: Any) -> bool:
    """Equality where NaN equals NaN."""
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    return a == b


def _assert_same_blocks(a: dict[str, Any], b: dict[str, Any]) -> None:
    assert a.keys() == b.keys()
    for key in a:
        assert _same(a[key], b[key]), (key, a[key], b[key])


def _nan_to_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _nan_to_none(v) for k, v in value.items()}
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _lists_in(value: Any) -> list[Any]:
    if isinstance(value, dict):
        return [x for v in value.values() for x in _lists_in(v)]
    if isinstance(value, (list, tuple, np.ndarray)):
        return [value]
    return []


@pytest.mark.parametrize("mode", ["laminar_flow", "two_component"])
def test_block_present_for_homodyne_and_two_component(monkeypatch, stub_heterodyne_model, mode):
    c2, fit = _synthetic()
    _patch_eval(monkeypatch, fit)
    block = _compute(c2, PHI3, mode)

    noise = block["noise_scale"]
    assert noise["basis"] == "far_lag_mad"
    assert noise["triangle"] == "strict_upper"
    assert noise["frame0_excluded"] is True
    assert noise["min_lag_rule"] == "lag>=max(1,N//2)"
    assert set(noise["angles"]) == {"0", "1", "2"}
    for i, phi in enumerate(PHI3):
        rec = noise["angles"][str(i)]
        assert set(rec) == {"phi_deg", "support", "data", "residual", "residual_to_data_ratio"}
        assert rec["phi_deg"] == phi
        assert rec["support"] == "common_finite"
        assert rec["data"]["status"] == "ok"
        assert rec["residual"]["status"] == "ok"
        assert np.isfinite(rec["residual_to_data_ratio"])
    assert np.isfinite(noise["summary"]["data_scatter_median"])
    assert np.isfinite(noise["summary"]["residual_scatter_median"])


def test_residual_matches_independent_scatter(monkeypatch):
    c2, fit = _synthetic()
    _patch_eval(monkeypatch, fit)
    angles = _compute(c2, PHI3)["noise_scale"]["angles"]

    for i in range(3):
        rec = angles[str(i)]
        d_scatter, d_median, d_cells = _brute(c2[i])
        r_scatter, r_median, r_cells = _brute(c2[i] - fit[i])
        assert d_cells == r_cells == rec["data"]["n_cells"] == rec["residual"]["n_cells"] == 496
        np.testing.assert_allclose(rec["data"]["scatter"], d_scatter, rtol=1e-12)
        np.testing.assert_allclose(rec["data"]["median"], d_median, rtol=1e-12)
        np.testing.assert_allclose(rec["residual"]["scatter"], r_scatter, rtol=1e-12)
        np.testing.assert_allclose(rec["residual"]["median"], r_median, rtol=1e-12)
        np.testing.assert_allclose(rec["residual_to_data_ratio"], r_scatter / d_scatter, rtol=1e-12)
        # Per angle, not pooled: each angle recovers its own noise scale.
        assert rec["data"]["scatter"] == pytest.approx(SCALES[i], rel=0.25)


def _run_baseline_and_variant(monkeypatch, caplog, c2, fit, fail=(), phi=PHI3):
    """Run once with the noise import broken (baseline) and once normally."""
    _patch_eval(monkeypatch, fit, fail)
    outcomes = []
    for broken in (True, False):
        with monkeypatch.context() as mp, caplog.at_level(logging.DEBUG, logger=LOGGER):
            if broken:
                mp.setitem(sys.modules, NS_MODULE, None)
            caplog.clear()
            block = _compute(c2, phi)
            warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        outcomes.append((block, warnings))
    return outcomes


def test_failed_middle_angle_keeps_data_scatter_and_neighbours(monkeypatch, caplog):
    c2, fit = _synthetic()
    (baseline, base_warnings), (block, warnings) = _run_baseline_and_variant(
        monkeypatch, caplog, c2, fit, fail={1}
    )

    assert "noise_scale" not in baseline
    assert block["n_angles_failed"] == 1
    assert block["n_angles_evaluated"] == 2
    assert len(warnings) == 1
    assert "angle 1" in warnings[0]
    assert "boom" in warnings[0]
    assert warnings == base_warnings
    _assert_same_blocks(_non_noise(block), baseline)

    angles = block["noise_scale"]["angles"]
    failed = angles["1"]
    assert failed["support"] == "data_finite"
    assert failed["data"]["status"] == "ok"
    np.testing.assert_allclose(failed["data"]["scatter"], _brute(c2[1])[0], rtol=1e-12)
    assert failed["residual"] == ns.unavailable("evaluation_failed")
    assert math.isnan(failed["residual_to_data_ratio"])
    for i in (0, 2):
        assert angles[str(i)]["support"] == "common_finite"
        assert angles[str(i)]["residual"]["status"] == "ok"
        np.testing.assert_allclose(
            angles[str(i)]["residual"]["scatter"], _brute(c2[i] - fit[i])[0], rtol=1e-12
        )


def test_shape_mismatch_keeps_data_scatter(monkeypatch):
    c2, _ = _synthetic(1)
    wrong = np.ones((N - 4, N - 4))
    _patch_eval(monkeypatch, [wrong])
    block = _compute(c2, PHI3[:1])

    assert block["n_angles_failed"] == 1
    rec = block["noise_scale"]["angles"]["0"]
    assert rec["support"] == "data_finite"
    assert rec["data"]["status"] == "ok"
    np.testing.assert_allclose(rec["data"]["scatter"], _brute(c2[0])[0], rtol=1e-12)
    assert rec["residual"] == ns.unavailable("shape_mismatch")


def test_non_square_observed_matrix_is_unavailable_for_both_series(monkeypatch):
    c2 = np.random.default_rng(1).normal(1.0, 0.05, size=(1, N, N - 2))
    _patch_eval(monkeypatch, [np.ones((N, N - 2))])
    block = _compute(c2, PHI3[:1])

    assert block["n_angles_failed"] == 1
    rec = block["noise_scale"]["angles"]["0"]
    assert rec["data"] == ns.unavailable("shape_mismatch")
    assert rec["residual"] == ns.unavailable("shape_mismatch")
    assert math.isnan(rec["residual_to_data_ratio"])


def test_all_nonfinite_fit_surface_empty_mask(monkeypatch):
    c2, _ = _synthetic(1)
    _patch_eval(monkeypatch, [np.full((N, N), np.nan)])
    block = _compute(c2, PHI3[:1])

    assert block["n_valid"] == 0
    assert math.isnan(block["nrmse"])
    assert block["n_angles_failed"] == 0
    rec = block["noise_scale"]["angles"]["0"]
    assert rec["support"] == "data_finite"
    assert rec["data"]["status"] == "ok"
    np.testing.assert_allclose(rec["data"]["scatter"], _brute(c2[0])[0], rtol=1e-12)
    assert rec["residual"] == ns.unavailable("no_finite_residual")
    assert math.isnan(rec["residual_to_data_ratio"])


@pytest.mark.parametrize(
    "phi",
    [[90.0, 0.0], [0.0, 0.0], [0.0, float("nan")]],
    ids=["unsorted", "duplicate", "nonfinite"],
)
def test_two_component_unsorted_duplicate_nonfinite_phi_declines_residual(
    monkeypatch, stub_heterodyne_model, phi
):
    c2, fit = _synthetic(2)
    _patch_eval(monkeypatch, fit)
    block = _compute(c2, np.array(phi), "two_component")

    assert block["n_angles_evaluated"] == 2  # the NRMSE itself is untouched
    for i in range(2):
        rec = block["noise_scale"]["angles"][str(i)]
        assert rec["residual"] == ns.unavailable("pairing_unverified")
        assert rec["support"] == "data_finite"
        assert rec["data"]["status"] == "ok"
        np.testing.assert_allclose(rec["data"]["scatter"], _brute(c2[i])[0], rtol=1e-12)
        assert math.isnan(rec["residual_to_data_ratio"])


def test_two_component_increasing_phi_pairs_normally(monkeypatch, stub_heterodyne_model):
    c2, fit = _synthetic()
    _patch_eval(monkeypatch, fit)
    angles = _compute(c2, PHI3, "two_component")["noise_scale"]["angles"]
    for i in range(3):
        np.testing.assert_allclose(
            angles[str(i)]["residual"]["scatter"], _brute(c2[i] - fit[i])[0], rtol=1e-12
        )


def test_homodyne_unsorted_phi_still_pairs(monkeypatch):
    c2, fit = _synthetic(2)
    _patch_eval(monkeypatch, fit)  # the evaluator maps rows to angle slots itself
    angles = _compute(c2, np.array([90.0, 0.0]))["noise_scale"]["angles"]
    for i in range(2):
        assert angles[str(i)]["residual"]["status"] == "ok"
        np.testing.assert_allclose(
            angles[str(i)]["residual"]["scatter"], _brute(c2[i] - fit[i])[0], rtol=1e-12
        )
    assert angles["0"]["phi_deg"] == 90.0


def _boom(*args, **kwargs):
    raise RuntimeError("noise boom")


class _SpyHandler(logging.Handler):
    """Keep every record; with ``raising`` also fail for messages that mention ``noise_scale``."""

    def __init__(self, raising: bool) -> None:
        super().__init__(level=logging.DEBUG)
        self.raising = raising
        self.seen: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.seen.append(record)
        if self.raising and "noise_scale" in record.getMessage():
            raise RuntimeError("handler boom")


@contextlib.contextmanager
def _spy_log_handler(name: str, *, raising: bool):
    """Install a spy handler (DEBUG level) on the named logger."""
    target = logging.getLogger(name)
    handler = _SpyHandler(raising)
    level = target.level
    target.addHandler(handler)
    target.setLevel(logging.DEBUG)
    try:
        yield handler
    finally:
        target.removeHandler(handler)
        target.setLevel(level)


# A log handler that raises on the fallback debug line must not change the outcome either.
@pytest.mark.parametrize("raising_log", [False, True], ids=["plain_log", "raising_log"])
@pytest.mark.parametrize("where", ["import", "setup", "pair", "build", "log", "outer"])
def test_noise_failures_never_touch_existing_keys(monkeypatch, caplog, where, raising_log):
    c2, fit = _synthetic()
    (baseline, base_warnings), (clean, _) = _run_baseline_and_variant(
        monkeypatch, caplog, c2, fit, fail={1}
    )
    assert "noise_scale" in clean  # the unbroken run carries the block

    _patch_eval(monkeypatch, fit, {1})
    with (
        monkeypatch.context() as mp,
        caplog.at_level(logging.DEBUG, logger=LOGGER),
        contextlib.ExitStack() as stack,
    ):
        handlers = [
            stack.enter_context(_spy_log_handler(n, raising=raising_log))
            for n in (LOGGER, NS_MODULE)
        ]
        if where == "import":
            mp.setitem(sys.modules, NS_MODULE, None)
        elif where == "setup":
            mp.setattr(fq, "_phi_pairing_verified", _boom)
        elif where == "pair":
            mp.setattr(ns, "far_lag_pair", _boom)
        elif where == "build":
            mp.setattr(ns, "build_noise_scale_block", _boom)
        elif where == "outer":
            mp.setattr(ns, "far_lag_pair", lambda *args, **kwargs: 42)  # record cannot be stored
        else:
            mp.setattr(fq, "_log_noise_summary", _boom)
        caplog.clear()
        block = _compute(c2, PHI3)
        records = list(caplog.records)
        seen = [r for handler in handlers for r in handler.seen]

    warnings = [r.getMessage() for r in records if r.levelno >= logging.WARNING]
    _assert_same_blocks(_non_noise(block), baseline)
    assert block["n_angles_evaluated"] == 2
    assert block["n_angles_failed"] == 1
    assert warnings == base_warnings
    # The failure is logged below warning level, with its traceback (the handlers see it even
    # when they then fail on it and the record never reaches the capture handler).
    assert any(
        r.levelno == logging.DEBUG and r.exc_info for r in (seen if raising_log else records)
    )

    if where == "pair":
        angles = block["noise_scale"]["angles"]
        assert set(angles) == {"0", "1", "2"}
        for i, rec in angles.items():
            assert rec["data"] == ns.unavailable("computation_failed")
            assert rec["residual"] == ns.unavailable("computation_failed")
            assert rec["phi_deg"] == PHI3[int(i)]
    elif where == "log":
        # A failing summary log line has its own boundary: the assembled block stays.
        assert _nan_to_none(block["noise_scale"]) == _nan_to_none(clean["noise_scale"])
    else:
        assert "noise_scale" not in block


def test_memory_guard_reason_reaches_block(monkeypatch):
    c2, fit = _synthetic()
    _patch_eval(monkeypatch, fit)
    monkeypatch.setattr(ns, "MEMORY_GUARD_BYTES", 1)
    block = _compute(c2, PHI3)

    assert block["n_angles_failed"] == 0
    for rec in block["noise_scale"]["angles"].values():
        assert rec["data"] == ns.unavailable("memory_guard")
        assert rec["residual"] == ns.unavailable("memory_guard")


def test_persistence_round_trip_with_nan(monkeypatch, tmp_path):
    from xpcsjax.service.persist import save_results_json, save_results_npz

    c2, fit = _synthetic()
    _patch_eval(monkeypatch, fit, fail={1})  # angle 1: residual unavailable, ratio NaN
    result = _result()
    fq.attach_fit_quality(result, {"c2_exp": c2, "phi_angles_list": PHI3}, _cm("laminar_flow"))
    noise = result.nlsq_diagnostics["fit_quality"]["noise_scale"]
    assert math.isnan(noise["angles"]["1"]["residual_to_data_ratio"])
    expected = _nan_to_none(noise)  # NaN is written as null

    json_path = save_results_json(result, tmp_path)
    saved = json.loads(json_path.read_text())["metadata"]["nlsq_diagnostics"]["fit_quality"]
    assert saved["noise_scale"] == expected
    assert saved["noise_scale"]["angles"]["1"]["residual_to_data_ratio"] is None

    npz_path = save_results_npz(result, tmp_path)
    with np.load(npz_path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["metadata_json"]))
    assert meta["nlsq_diagnostics"]["fit_quality"]["noise_scale"] == expected


def test_block_has_no_lists_at_23_and_200_angles(monkeypatch):
    from xpcsjax.service.persist import _json_safe

    n_phi = 23
    rng = np.random.default_rng(5)
    c2 = 1.0 + rng.normal(0.0, 0.05, size=(n_phi, N, N))
    fit = c2 - rng.normal(0.0, 0.01, size=c2.shape)
    _patch_eval(monkeypatch, fit)
    block23 = _compute(c2, np.linspace(0.0, 180.0, n_phi))["noise_scale"]
    assert len(block23["angles"]) == n_phi

    pair = ns.far_lag_pair(c2[0], c2[0] - fit[0])
    block200 = ns.build_noise_scale_block(
        {str(i): {**pair, "phi_deg": float(i)} for i in range(200)}
    )
    for block in (block23, block200):
        assert _lists_in(block) == []
        json.dumps(_json_safe(block))  # the persistence path accepts it


def test_fit_results_unchanged_by_the_feature(monkeypatch):
    c2, fit = _synthetic()
    c2_before, fit_before = c2.copy(), fit.copy()
    data = {"c2_exp": c2, "phi_angles_list": PHI3}
    _patch_eval(monkeypatch, fit)

    enabled, disabled = _result(), _result()
    fq.attach_fit_quality(enabled, data, _cm("laminar_flow"))
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, NS_MODULE, None)
        fq.attach_fit_quality(disabled, data, _cm("laminar_flow"))

    on, off = enabled.nlsq_diagnostics["fit_quality"], disabled.nlsq_diagnostics["fit_quality"]
    assert "noise_scale" in on
    assert "noise_scale" not in off
    _assert_same_blocks(_non_noise(on), off)
    assert np.isfinite(on["nrmse"])
    assert on["sigma_source"] == off["sigma_source"]
    assert enabled.chi_squared == disabled.chi_squared == 1.0
    np.testing.assert_array_equal(enabled.parameters, disabled.parameters)
    assert set(enabled.nlsq_diagnostics) == set(disabled.nlsq_diagnostics) == {"fit_quality"}
    # The hook reads the matrices; it never writes them.
    np.testing.assert_array_equal(c2, c2_before)
    np.testing.assert_array_equal(fit, fit_before)
