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


def _strict_json(text: str) -> Any:
    """Parse JSON, refusing the non-standard NaN / Infinity tokens."""

    def _reject(token: str) -> None:
        raise AssertionError(f"non-standard JSON constant {token!r} was written")

    return json.loads(text, parse_constant=_reject)


def _written_noise_scale(result: OptimizationResult, directory) -> tuple[Any, Any]:
    """Write ``result`` through the real JSON and NPZ writers; read the noise block back."""
    from xpcsjax.service.persist import save_results_json, save_results_npz

    json_path = save_results_json(result, directory)
    from_json = _strict_json(json_path.read_text())["metadata"]["nlsq_diagnostics"]["fit_quality"]
    npz_path = save_results_npz(result, directory)
    with np.load(npz_path, allow_pickle=False) as npz:
        from_npz = _strict_json(str(npz["metadata_json"]))["nlsq_diagnostics"]["fit_quality"]
    return from_json["noise_scale"], from_npz["noise_scale"]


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


# --- Pairing through the REAL evaluator (spec section 4, test 8) -------------------------
# The tests above stub ``_evaluate_c2_per_angle``; these run it. The result is built by hand
# (no solve), the reference surfaces are built row by row with a separate route, and the
# block must match ``far_lag_scatter`` of the per-angle reference residual.

N_REAL = 40  # N = 40 has 190 far-lag cells, so every series reaches status "ok"
CLAMPED_FRAMES = 5  # frames the loader cut off the end of the configured window
Q_REAL = 0.0237  # wavevector of the laminar_flow test config
LAMINAR_TRUE = np.array([1000.0, 0.5, 10.0, 0.05, 0.0, 0.0, 0.0])
# (contrast, offset) of each angle value; distinct, so a slot swapped between angles moves the
# median and the scatter of the residual.
SCALING = {0.0: (0.25, 0.90), 45.0: (0.40, 1.00), 90.0: (0.55, 1.10)}
FILLER_SCALING = (0.30, 1.00)  # rows the angle filter drops are never fitted


def _real_result(parameters: np.ndarray) -> OptimizationResult:
    n = parameters.size
    return OptimizationResult(
        parameters=parameters,
        uncertainties=np.full(n, 0.1),
        covariance=np.eye(n) * 0.01,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        convergence_status="converged",
        iterations=1,
        execution_time=0.0,
        device_info={},
        sigma_is_default=False,
    )


def _roll_scaling(phi_rows: np.ndarray) -> dict[float, tuple[float, float]]:
    """Map each angle value to the scaling of the NEXT angle value (a swapped slot)."""
    values = sorted({float(p) for p in phi_rows})
    return {v: SCALING[values[(k + 1) % len(values)]] for k, v in enumerate(values)}


def _assert_pairs_with_reference(
    block: dict[str, Any], phi_rows: np.ndarray, obs: np.ndarray, expected: np.ndarray, swapped
) -> None:
    """Every row's record equals ``far_lag_scatter`` of its own reference (and not a swapped one)."""
    assert block["n_angles_failed"] == 0
    angles = block["noise_scale"]["angles"]
    assert set(angles) == {str(i) for i in range(len(phi_rows))}
    for i in range(len(phi_rows)):
        rec = angles[str(i)]
        want = {
            "data": ns.far_lag_scatter(obs[i]),
            "residual": ns.far_lag_scatter(obs[i] - expected[i]),
        }
        assert rec["phi_deg"] == phi_rows[i]
        assert rec["support"] == "common_finite"
        for series, ref in want.items():
            assert rec[series]["status"] == ref["status"] == "ok"
            assert rec[series]["n_cells"] == ref["n_cells"] == ns.far_lag_support_size(N_REAL)
            for key in ("scatter", "median"):
                np.testing.assert_allclose(rec[series][key], ref[key], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(
            rec["residual_to_data_ratio"],
            want["residual"]["scatter"] / want["data"]["scatter"],
            rtol=1e-12,
        )
        # The fixture can tell a swapped slot apart (the residual median moves by ~ the offset gap).
        swapped_median = ns.far_lag_scatter(obs[i] - swapped[i])["median"]
        assert abs(swapped_median - want["residual"]["median"]) > 0.01


def _laminar_pairing(raw_phi, *, extra_frames: int = 0, phi_range=None, first_q: float = Q_REAL):
    """Run ``compute_fit_quality`` on laminar_flow data with the real evaluator.

    ``raw_phi`` are the rows the loader delivered; ``phi_range`` (min, max) runs the real
    optimization angle filter first, so the fit sees only the kept rows. ``extra_frames`` makes
    the configured window longer than the data, as when the loader clamped the end of the window.
    The expected surfaces use a model whose window equals the data length and each angle's own
    (contrast, offset); the fit's scaling slots are in sorted-unique angle order.
    """
    from tests.optimization.test_phase5_standard_resolver import _laminar_cfg
    from xpcsjax.core.homodyne_model import HomodyneModel
    from xpcsjax.data.angle_filtering import apply_angle_filtering_for_optimization

    cfg = _laminar_cfg("auto", N_REAL + extra_frames)
    reference = HomodyneModel(_laminar_cfg("auto", N_REAL).config)

    def surfaces(phi_rows, scaling_of) -> np.ndarray:
        return np.stack(
            [
                reference.compute_c2(LAMINAR_TRUE, np.array([p]), contrast=c, offset=o)[0]
                for p in phi_rows
                for c, o in [scaling_of(float(p))]
            ]
        )

    raw_phi = np.asarray(raw_phi, dtype=np.float64)
    rng = np.random.default_rng(11)
    scale = (0.02 + 0.015 * np.arange(raw_phi.size))[:, None, None]
    raw_c2 = surfaces(raw_phi, lambda p: SCALING.get(p, FILLER_SCALING))
    raw_c2 = raw_c2 + rng.normal(0.0, 1.0, size=raw_c2.shape) * scale
    dt = float(cfg.config["analyzer_parameters"]["dt"])
    t = np.linspace(0.0, dt * (N_REAL - 1), N_REAL)
    q_rows = np.full(raw_phi.size, Q_REAL)
    q_rows[0] = first_q
    data: dict[str, Any] = {
        "phi_angles_list": raw_phi,
        "c2_exp": raw_c2,
        "t1": t,
        "t2": t.copy(),
        "wavevector_q_list": q_rows,
    }
    if extra_frames:
        data["frames_clamped_at_end"] = extra_frames
    if phi_range is not None:
        cfg.config["phi_filtering"] = {
            "enabled": True,
            "target_ranges": [{"min_angle": phi_range[0], "max_angle": phi_range[1]}],
        }
        data = apply_angle_filtering_for_optimization(data, cfg)
        assert len(data["phi_angles_list"]) < raw_phi.size  # the filter really dropped rows
        assert data["wavevector_q_list"][0] == Q_REAL  # and the q list followed the kept rows

    phi_rows, obs = np.asarray(data["phi_angles_list"]), np.asarray(data["c2_exp"])
    slots = np.unique(phi_rows)  # the fit stores scaling per sorted-unique angle
    parameters = np.concatenate(
        [[SCALING[float(p)][0] for p in slots], [SCALING[float(p)][1] for p in slots], LAMINAR_TRUE]
    )
    block = fq.compute_fit_quality(_real_result(parameters), data, cfg)
    expected = surfaces(phi_rows, lambda p: SCALING[p])
    swapped = surfaces(phi_rows, _roll_scaling(phi_rows).__getitem__)
    return block, phi_rows, obs, expected, swapped


def test_homodyne_unsorted_angles_pair_through_the_real_evaluator():
    block, phi_rows, obs, expected, swapped = _laminar_pairing([90.0, 0.0, 45.0])
    assert list(phi_rows) != sorted(phi_rows)
    _assert_pairs_with_reference(block, phi_rows, obs, expected, swapped)


def test_homodyne_repeated_angle_pairs_through_the_real_evaluator():
    block, phi_rows, obs, expected, swapped = _laminar_pairing([90.0, 0.0, 90.0])
    # Rows 0 and 2 share one scaling slot and one reference; their data differ.
    np.testing.assert_array_equal(expected[0], expected[2])
    assert not np.array_equal(obs[0], obs[2])
    _assert_pairs_with_reference(block, phi_rows, obs, expected, swapped)


def test_homodyne_filtered_rows_pair_through_the_real_evaluator():
    # Five rows loaded; the filter keeps [90, 0, 45] (rows 1, 3, 4) and the q list follows them.
    block, phi_rows, obs, expected, swapped = _laminar_pairing(
        [150.0, 90.0, 120.0, 0.0, 45.0], phi_range=(-10.0, 100.0), first_q=0.05
    )
    np.testing.assert_array_equal(phi_rows, [90.0, 0.0, 45.0])
    _assert_pairs_with_reference(block, phi_rows, obs, expected, swapped)


def test_homodyne_clamped_window_pairs_through_the_real_evaluator():
    # The configured window is CLAMPED_FRAMES longer than the data; the surface lives on the
    # data's own time axis, so it still matches the data shape and the per-angle reference.
    block, phi_rows, obs, expected, swapped = _laminar_pairing(
        [90.0, 0.0, 45.0], extra_frames=CLAMPED_FRAMES
    )
    _assert_pairs_with_reference(block, phi_rows, obs, expected, swapped)


def test_two_component_increasing_phi_pairs_through_the_real_evaluator():
    from tests.optimization._heterodyne_fixtures import make_cfgmgr_and_data
    from xpcsjax.core.heterodyne_model_stateful import HeterodyneModel

    phi_rows = np.array([0.0, 45.0, 90.0])
    # The configured window is CLAMPED_FRAMES longer than the data (the loader cut them off the
    # end); the reference model's window equals the data length, so it needs no time-axis sync.
    cfg, _ = make_cfgmgr_and_data(n_phi=3, n_t=N_REAL + CLAMPED_FRAMES)
    exact_cfg, _ = make_cfgmgr_and_data(n_phi=3, n_t=N_REAL)
    reference = HeterodyneModel.from_config(exact_cfg.config)
    physics = reference.get_params()
    scaling = np.array([SCALING[float(p)] for p in phi_rows])  # (contrast, offset) per row

    def surfaces(model, scaling_rows) -> np.ndarray:
        return np.stack(
            [
                np.asarray(
                    model.compute_correlation(
                        phi_angle=float(p), params=physics, contrast=c, offset=o, angle_idx=i
                    )
                )
                for i, (p, (c, o)) in enumerate(zip(phi_rows, scaling_rows, strict=True))
            ]
        )

    expected = surfaces(reference, scaling)
    swapped = surfaces(reference, np.roll(scaling, -1, axis=0))
    rng = np.random.default_rng(12)
    obs = (
        expected
        + rng.normal(0.0, 1.0, size=expected.shape) * (0.02 + 0.03 * np.arange(3))[:, None, None]
    )
    # Individual layout [contrasts | offsets | physics]: one (contrast, offset) pair per row.
    result = _real_result(np.concatenate([scaling[:, 0], scaling[:, 1], physics]))
    data = {"c2_exp": obs, "phi_angles_list": phi_rows, "frames_clamped_at_end": CLAMPED_FRAMES}
    block = fq.compute_fit_quality(result, data, cfg)
    _assert_pairs_with_reference(block, phi_rows, obs, expected, swapped)

    # The tail clamp is read: without it the model trims LEADING frames, which shifts every
    # surface, and the real path then reports exactly the leading-trim reference instead.
    leading = HeterodyneModel.from_config(cfg.config)
    leading.sync_time_axis(np.arange(N_REAL, dtype=np.float64))
    shifted = surfaces(leading, scaling)
    assert np.abs(shifted - expected).max() > 1e-2
    unclamped = fq.compute_fit_quality(result, {**data, "frames_clamped_at_end": 0}, cfg)
    for i in range(3):
        got = unclamped["noise_scale"]["angles"][str(i)]["residual"]
        want = ns.far_lag_scatter(obs[i] - shifted[i])
        clamped = block["noise_scale"]["angles"][str(i)]["residual"]
        np.testing.assert_allclose(got["scatter"], want["scatter"], rtol=1e-12)
        np.testing.assert_allclose(got["median"], want["median"], rtol=1e-12, atol=1e-14)
        assert abs(got["scatter"] / clamped["scatter"] - 1.0) > 1e-5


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
def test_noise_failures_never_touch_existing_keys(
    monkeypatch, caplog, tmp_path, where, raising_log
):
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
        # ...and that block (NaN ratio of the failed angle included) still goes through the
        # real JSON and NPZ writers unchanged.
        result = _result()
        result.nlsq_diagnostics = {"fit_quality": block}
        for saved in _written_noise_scale(result, tmp_path):
            assert saved == _nan_to_none(block["noise_scale"])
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
    c2, fit = _synthetic()
    _patch_eval(monkeypatch, fit, fail={1})  # angle 1: residual unavailable, ratio NaN
    result = _result()
    fq.attach_fit_quality(result, {"c2_exp": c2, "phi_angles_list": PHI3}, _cm("laminar_flow"))
    noise = result.nlsq_diagnostics["fit_quality"]["noise_scale"]
    assert math.isnan(noise["angles"]["1"]["residual_to_data_ratio"])
    expected = _nan_to_none(noise)  # NaN is written as null

    from_json, from_npz = _written_noise_scale(result, tmp_path)
    assert from_json == expected
    assert from_json["angles"]["1"]["residual_to_data_ratio"] is None
    assert from_npz == expected


def _scalar_block(n_angles: int) -> dict[str, Any]:
    """A noise block of hand-written scalar records: finite numbers, NaN, None, unavailable."""

    def ok(scatter: float) -> dict[str, Any]:
        return {
            "status": "ok",
            "scatter": scatter,
            "median": -scatter / 7.0,
            "n_cells": 190,
            "n_excluded_nonfinite": 0,
            "block_mad_ratio": 1.0 + scatter,
            "block_median_drift_over_scatter": 0.25,
        }

    angles: dict[str, dict[str, Any]] = {}
    for i in range(n_angles):
        data, residual = ok(0.01 * (i + 1)), ok(0.004 * (i + 1))
        ratio, support = 0.4, "common_finite"
        if i % 4 == 1:  # evaluation failed: no residual, the ratio is undefined
            residual, ratio, support = ns.unavailable("evaluation_failed"), math.nan, "data_finite"
        elif i % 4 == 2:  # undefined band statistics: NaN and None
            data["block_mad_ratio"] = math.nan
            data["block_median_drift_over_scatter"] = None
        elif i % 4 == 3:  # not a square matrix: nothing computable
            data, residual = ns.unavailable("shape_mismatch"), ns.unavailable("shape_mismatch")
            ratio, support = math.nan, "data_finite"
        angles[str(i)] = {
            "phi_deg": 180.0 * i / n_angles,
            "support": support,
            "data": data,
            "residual": residual,
            "residual_to_data_ratio": ratio,
        }
    return ns.build_noise_scale_block(angles)


@pytest.mark.parametrize("n_angles", [3, 23, 200])
def test_scalar_block_round_trips_through_real_writers(tmp_path, n_angles):
    block = _scalar_block(n_angles)
    assert _lists_in(block) == []
    result = _result()
    result.nlsq_diagnostics = {
        "fit_quality": {"nrmse": 0.1, "sigma_source": "data", "noise_scale": block}
    }
    expected = _nan_to_none(block)  # NaN is written as null, None stays null

    from_json, from_npz = _written_noise_scale(result, tmp_path)
    for saved in (from_json, from_npz):
        assert saved == expected  # finite numbers come back exactly
        assert list(saved["angles"]) == [str(i) for i in range(n_angles)]  # string keys, in order
        # No list at all, so none anywhere near json_safe's 1000-entry limit.
        assert _lists_in(saved) == []
        rows = saved["angles"]
        assert rows["1"]["residual_to_data_ratio"] is None
        assert rows["1"]["residual"] == {"status": "unavailable", "reason": "evaluation_failed"}
        assert rows["2"]["data"]["block_mad_ratio"] is None
        assert rows["2"]["data"]["block_median_drift_over_scatter"] is None
        assert rows["0"]["data"]["scatter"] == block["angles"]["0"]["data"]["scatter"]
        assert rows["0"]["residual_to_data_ratio"] == 0.4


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
