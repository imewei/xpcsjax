"""Tests for the far-lag scatter core (``xpcsjax.service.noise_scale``).

Every oracle here enumerates the support with explicit ``(i, j)`` loops and uses
plain ``np.median`` / MAD, independently of the module's row-slice gather.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest

from xpcsjax.io.json_utils import json_safe
from xpcsjax.service import noise_scale
from xpcsjax.service.noise_scale import (
    build_noise_scale_block,
    far_lag_pair,
    far_lag_scatter,
    far_lag_support_size,
    unavailable,
)

MAD_TO_SIGMA = 1.4826


# --- brute-force oracles -------------------------------------------------------------


def _support_cells(n: int) -> list[tuple[int, int]]:
    """Explicit support: i >= 1, j - i >= max(1, n // 2), j <= n - 1."""
    lag = max(1, n // 2)
    return [(i, j) for i in range(1, n) for j in range(i + lag, n)]


def _band_of_cells(n: int) -> dict[tuple[int, int], int]:
    """Band index per cell via the ceil(k*M/5) rule, cut anti-diagonal in the lower band."""
    cells = _support_cells(n)
    total = len(cells)
    if total == 0:
        return {}
    waiting = sorted(i + j for i, j in cells)
    cuts = [waiting[math.ceil(k * total / 5) - 1] for k in range(1, 5)]
    return {(i, j): sum(i + j > c for c in cuts) for i, j in cells}


def _brute_band_counts(n: int) -> list[int]:
    counts = [0] * 5
    for band in _band_of_cells(n).values():
        counts[band] += 1
    return counts


def _mad_scatter(values) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    med = float(np.median(x))
    return MAD_TO_SIGMA * float(np.median(np.abs(x - med))), med


def _symmetric_noise(n: int, sigma: float, rng, mean: float = 1.0) -> np.ndarray:
    upper = np.triu(rng.normal(mean, sigma, (n, n)), 1)
    return upper + upper.T + np.eye(n) * mean


def _is_nan(value) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _has_inf(value) -> bool:
    """Whether a (nested) record holds an infinite number anywhere."""
    if isinstance(value, dict):
        return any(_has_inf(v) for v in value.values())
    return isinstance(value, float) and math.isinf(value)


class _RaisingHandler(logging.Handler):
    """Keep every record, then fail for messages that mention ``noise_scale``."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.seen: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.seen.append(record)
        if "noise_scale" in record.getMessage():
            raise RuntimeError("handler boom")


@contextlib.contextmanager
def _raising_log_handler(name: str):
    """Install a log handler whose ``emit`` raises on the named logger (DEBUG level)."""
    target = logging.getLogger(name)
    handler = _RaisingHandler()
    level = target.level
    target.addHandler(handler)
    target.setLevel(logging.DEBUG)
    try:
        yield handler
    finally:
        target.removeHandler(handler)
        target.setLevel(level)


def _fail_on_calls(real, failing: set[int], exc: type[Exception] = MemoryError):
    """Wrap ``far_lag_scatter`` so the numbered calls (1-based) raise ``exc``."""
    calls = {"n": 0}

    def wrapper(matrix, **kwargs):
        calls["n"] += 1
        if calls["n"] in failing:
            raise exc("simulated")
        return real(matrix, **kwargs)

    return wrapper


# --- geometry ------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 12, 40, 41, 100])
def test_support_size_matches_brute_force(n):
    assert far_lag_support_size(n) == len(_support_cells(n))


def test_support_size_production_sizes():
    assert far_lag_support_size(8000) == 7_998_000
    assert far_lag_support_size(10000) == 12_497_500


@pytest.mark.parametrize("n", [0, 3, 12, 40, 41, 100])
def test_band_cuts_match_brute_force(n):
    counts = noise_scale._band_cell_counts(n)
    assert counts == _brute_band_counts(n)
    assert sum(counts) == far_lag_support_size(n)


def test_band_counts_tiny_and_balanced_cases():
    assert noise_scale._band_cell_counts(3) == [1, 0, 0, 0, 0]
    assert noise_scale._band_cell_counts(0) == [0, 0, 0, 0, 0]
    assert min(noise_scale._band_cell_counts(40)) >= 36


# --- scatter values ------------------------------------------------------------------


@pytest.mark.parametrize(("n", "sigma", "seed"), [(101, 0.05, 11), (100, 0.2, 12)])
def test_gaussian_scatter_recovered_per_angle(n, sigma, seed):
    m = _symmetric_noise(n, sigma, np.random.default_rng(seed))
    result = far_lag_scatter(m)
    assert result["status"] == "ok"
    assert result["scatter"] == pytest.approx(sigma, rel=0.05)
    assert result["median"] == pytest.approx(1.0, abs=3 * sigma / math.sqrt(result["n_cells"]) * 2)
    assert result["n_cells"] == far_lag_support_size(n)
    assert result["n_excluded_nonfinite"] == 0


def test_scatter_matches_independent_median_mad():
    n = 41
    rng = np.random.default_rng(3)
    m = rng.normal(1.0, 0.1, (n, n)) + 0.05 * rng.standard_normal((n, n)) ** 3
    cells = _support_cells(n)
    values = [m[i, j] for i, j in cells]
    expected_scatter, expected_median = _mad_scatter(values)

    result = far_lag_scatter(m)

    assert result["status"] == "ok"
    assert result["n_cells"] == len(cells)
    assert result["scatter"] == pytest.approx(expected_scatter, rel=1e-12)
    assert result["median"] == pytest.approx(expected_median, rel=1e-12)

    # Block metrics against the separate per-band enumeration.
    bands = _band_of_cells(n)
    per_band = [_mad_scatter([m[c] for c, b in bands.items() if b == k]) for k in range(5)]
    band_scatter = [s for s, _ in per_band]
    band_median = [md for _, md in per_band]
    assert result["block_mad_ratio"] == pytest.approx(max(band_scatter) / min(band_scatter))
    assert result["block_median_drift_over_scatter"] == pytest.approx(
        (max(band_median) - min(band_median)) / expected_scatter
    )


def test_spikes_move_scatter_less_than_ten_percent():
    n, sigma = 101, 0.05
    rng = np.random.default_rng(5)
    clean = _symmetric_noise(n, sigma, rng)
    cells = _support_cells(n)
    picks = rng.choice(len(cells), size=len(cells) // 100, replace=False)
    spiked = clean.copy()
    for k in picks:
        i, j = cells[k]
        spiked[i, j] = 1.0 + 10 * sigma
    base = far_lag_scatter(clean)["scatter"]
    assert abs(far_lag_scatter(spiked)["scatter"] - base) / base < 0.10


def test_excluded_cells_are_bit_identical():
    n = 41
    lag = max(1, n // 2)
    rng = np.random.default_rng(7)
    m = _symmetric_noise(n, 0.1, rng)
    baseline = far_lag_scatter(m)
    assert baseline["status"] == "ok"

    frame0 = m.copy()
    frame0[0, :] = rng.normal(5.0, 3.0, n)
    frame0[:, 0] = rng.normal(-5.0, 3.0, n)
    assert far_lag_scatter(frame0) == baseline

    diag_band = m.copy()
    for i in range(n):
        for j in range(n):
            if abs(i - j) < lag and i >= 1 and j >= 1:
                diag_band[i, j] = np.nan if (i + j) % 2 else 1e12
    assert far_lag_scatter(diag_band) == baseline

    lower = m.copy()
    lower[np.tril_indices(n, -1)] = np.nan
    assert far_lag_scatter(lower) == baseline
    lower[np.tril_indices(n, -1)] = -1e12
    assert far_lag_scatter(lower) == baseline


def test_ar1_noise_scatter_near_marginal_sigma():
    n, sigma, phi = 200, 0.1, 0.5
    rng = np.random.default_rng(9)
    innov = rng.normal(0.0, sigma * math.sqrt(1 - phi**2), (n, n))
    m = np.zeros((n, n))
    m[:, 0] = rng.normal(0.0, sigma, n)
    for j in range(1, n):
        m[:, j] = phi * m[:, j - 1] + innov[:, j]
    result = far_lag_scatter(m + 1.0)
    assert result["status"] == "ok"
    assert result["scatter"] == pytest.approx(sigma, rel=0.15)


def test_signal_plus_noise_expected_values():
    n = 60
    rng = np.random.default_rng(13)
    data = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            signal = 0.3 * math.cos(0.21 * (i + j)) + 0.002 * (j - i)
            data[i, j] = 1.0 + signal
    data += rng.normal(0.0, 0.02, (n, n))
    residual = rng.normal(0.0, 0.5, (n, n))

    cells = _support_cells(n)
    data_scatter, _ = _mad_scatter([data[c] for c in cells])
    resid_scatter, _ = _mad_scatter([residual[c] for c in cells])

    pair = far_lag_pair(data, residual)

    assert pair["support"] == "common_finite"
    assert pair["data"]["scatter"] == pytest.approx(data_scatter, rel=1e-12)
    assert pair["residual"]["scatter"] == pytest.approx(resid_scatter, rel=1e-12)
    assert pair["residual_to_data_ratio"] == pytest.approx(resid_scatter / data_scatter)
    assert pair["residual_to_data_ratio"] > 1.0


# --- non-finite and degenerate inputs --------------------------------------------------


def test_valid_with_uses_common_finite_cells():
    n = 41
    rng = np.random.default_rng(21)
    m = rng.normal(1.0, 0.1, (n, n))
    other = rng.normal(0.0, 0.1, (n, n))
    cells = _support_cells(n)
    for k in range(0, len(cells), 7):  # NaN in matrix only
        m[cells[k]] = np.nan
    for k in range(3, len(cells), 11):  # NaN in valid_with only (some overlap by chance)
        other[cells[k]] = np.nan
    m[0, 5] = np.nan  # excluded geometry: must not be counted anywhere
    other[7, 7] = np.nan

    common = [c for c in cells if np.isfinite(m[c]) and np.isfinite(other[c])]
    result = far_lag_scatter(m, valid_with=other)

    assert result["n_cells"] == len(common)
    assert result["n_excluded_nonfinite"] == len(cells) - len(common)
    expected_scatter, expected_median = _mad_scatter([m[c] for c in common])
    assert result["scatter"] == pytest.approx(expected_scatter, rel=1e-12)
    assert result["median"] == pytest.approx(expected_median, rel=1e-12)


@pytest.mark.parametrize(
    ("n", "fill", "n_cells"),
    [(0, "empty", 0), (12, "random", 15), (100, "nan", 0)],
)
def test_small_or_all_nan_is_insufficient_not_error(n, fill, n_cells):
    rng = np.random.default_rng(31)
    if fill == "nan":
        m = np.full((n, n), np.nan)
    else:
        m = rng.normal(1.0, 0.1, (n, n))
    result = far_lag_scatter(m)
    assert result["status"] == "insufficient"
    assert result["n_cells"] == n_cells
    assert result["n_excluded_nonfinite"] == far_lag_support_size(n) - n_cells
    assert _is_nan(result["scatter"])
    assert _is_nan(result["median"])
    assert _is_nan(result["block_mad_ratio"])
    assert _is_nan(result["block_median_drift_over_scatter"])


def test_constant_and_quantized_tails_have_no_warnings():
    n = 100
    rng = np.random.default_rng(41)
    constant = np.full((n, n), 1.25)
    quantized = np.where(rng.random((n, n)) < 0.7, 1.0, rng.normal(1.0, 0.3, (n, n)))
    tiny_constant = np.full((12, 12), 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        const = far_lag_scatter(constant)
        quant = far_lag_scatter(quantized)
        tiny = far_lag_scatter(tiny_constant)
        pair = far_lag_pair(constant, quantized)

    assert const["status"] == "constant"
    assert const["scatter"] == 0.0
    assert const["median"] == 1.25
    assert _is_nan(const["block_mad_ratio"])
    assert _is_nan(const["block_median_drift_over_scatter"])

    assert quant["status"] == "degenerate"
    assert quant["scatter"] == 0.0
    assert _is_nan(quant["block_mad_ratio"])
    assert _is_nan(quant["block_median_drift_over_scatter"])

    assert tiny["status"] == "insufficient"  # < 30 cells beats constant
    assert pair["data"]["status"] == "constant"
    assert pair["residual"]["status"] == "degenerate"
    assert _is_nan(pair["residual_to_data_ratio"])


def test_fewer_than_min_cells_beats_degenerate():
    n = 20
    m = np.full((n, n), np.nan)
    cells = _support_cells(n)[:20]  # 20 retained cells < MIN_CELLS
    assert len(cells) < noise_scale.MIN_CELLS
    for k, cell in enumerate(cells):
        m[cell] = 1.0 if k < 13 else 1.0 + 0.1 * k  # 65 % equal: the MAD would be zero
    result = far_lag_scatter(m)
    assert result["status"] == "insufficient"
    assert result["n_cells"] == len(cells)
    assert _is_nan(result["scatter"])
    assert _is_nan(result["median"])


def test_zero_mad_band_makes_only_ratio_undefined():
    n = 100
    m = _symmetric_noise(n, 0.1, np.random.default_rng(51))
    for cell, band in _band_of_cells(n).items():
        if band == 2:
            m[cell] = 1.0
    result = far_lag_scatter(m)
    assert result["status"] == "ok"
    assert _is_nan(result["block_mad_ratio"])
    assert math.isfinite(result["block_median_drift_over_scatter"])


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        far_lag_scatter(np.zeros(10))
    with pytest.raises(ValueError):
        far_lag_scatter(np.zeros((4, 5)))
    with pytest.raises(ValueError):
        far_lag_scatter(np.zeros((6, 6)), valid_with=np.zeros((5, 5)))


def test_complex_and_non_numeric_dtypes_are_rejected_with_value_error():
    m = _symmetric_noise(41, 0.1, np.random.default_rng(131))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no ComplexWarning from a discarded imaginary part
        with pytest.raises(ValueError, match="dtype"):
            far_lag_scatter(m + 1j * m)
        with pytest.raises(ValueError, match="dtype"):
            far_lag_scatter(m, valid_with=m + 1j * m)
        with pytest.raises(ValueError, match="dtype"):
            far_lag_scatter(np.full((41, 41), "a"))
        with pytest.raises(ValueError, match="dtype"):
            far_lag_scatter(m, valid_with=np.full((41, 41), "a"))
        with pytest.raises(ValueError, match="dtype"):
            far_lag_scatter(m.astype(object))
        # bool, int and float stay accepted.
        for ok in (m > 1.0, np.round(m * 100).astype(np.int64), m.astype(np.float32)):
            assert far_lag_scatter(ok)["status"] in {"ok", "constant", "degenerate"}
            assert far_lag_scatter(m, valid_with=ok)["status"] == "ok"


def test_overflowing_tails_are_unavailable_never_inf():
    n = 40
    cells = _support_cells(n)
    constant = np.full((n, n), 1.2e308)  # the middle pair's midpoint overflows
    mixed = np.full((n, n), 1e308)  # 60 % at +1e308: the middle pair overflows again
    for i, j in cells:
        if (i + j) % 5 < 2:
            mixed[i, j] = -1e308
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        records = [far_lag_scatter(constant), far_lag_scatter(mixed)]
        pair = far_lag_pair(constant, mixed)

    for record in records:
        assert record == unavailable("computation_failed")
    assert pair["data"] == unavailable("computation_failed")
    assert pair["residual"] == unavailable("computation_failed")
    assert _is_nan(pair["residual_to_data_ratio"])
    assert not _has_inf(pair)


def test_nonfinite_band_statistics_make_the_band_metrics_nan_not_inf():
    n = 40
    m = np.random.default_rng(141).normal(0.0, 0.1, (n, n))
    bands = _band_of_cells(n)
    last = max(bands.values())
    assert _brute_band_counts(n)[last] % 2 == 0  # an even count: the midpoint overflows
    for cell, band in bands.items():
        if band == last:
            m[cell] = 1.2e308
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = far_lag_scatter(m)

    assert result["status"] == "ok"  # the overall median and MAD are finite
    assert math.isfinite(result["scatter"])
    assert _is_nan(result["block_mad_ratio"])
    assert _is_nan(result["block_median_drift_over_scatter"])
    assert not _has_inf(result)


def test_memory_guard_records_unavailable(monkeypatch):
    m = _symmetric_noise(41, 0.1, np.random.default_rng(61))
    monkeypatch.setattr(noise_scale, "MEMORY_GUARD_BYTES", 1)
    assert far_lag_scatter(m) == {"status": "unavailable", "reason": "memory_guard"}
    pair = far_lag_pair(m, m * 0.5)
    assert pair["data"] == unavailable("memory_guard")
    assert pair["residual"] == unavailable("memory_guard")
    assert _is_nan(pair["residual_to_data_ratio"])


# --- pairing -------------------------------------------------------------------------


def test_pair_empty_intersection_keeps_data_scatter():
    n = 40
    observed = _symmetric_noise(n, 0.1, np.random.default_rng(71))
    pair = far_lag_pair(observed, np.full((n, n), np.nan))
    assert pair["residual"] == {"status": "unavailable", "reason": "no_finite_residual"}
    assert pair["support"] == "data_finite"
    assert pair["data"]["status"] == "ok"
    assert pair["data"] == far_lag_scatter(observed)
    assert _is_nan(pair["residual_to_data_ratio"])


def test_pair_shape_mismatch_and_residual_none():
    bad = far_lag_pair(np.zeros((5, 6)), np.zeros((5, 6)))
    assert bad["data"] == unavailable("shape_mismatch")
    assert bad["residual"] == unavailable("shape_mismatch")
    assert _is_nan(bad["residual_to_data_ratio"])
    assert far_lag_pair(np.zeros(9), None)["data"] == unavailable("shape_mismatch")

    observed = _symmetric_noise(41, 0.1, np.random.default_rng(81))
    no_residual = far_lag_pair(observed, None, residual_reason="pairing_unverified")
    assert no_residual["residual"] == unavailable("pairing_unverified")
    assert no_residual["support"] == "data_finite"
    assert no_residual["data"] == far_lag_scatter(observed)
    assert math.isfinite(no_residual["data"]["scatter"])
    assert _is_nan(no_residual["residual_to_data_ratio"])

    wrong = far_lag_pair(observed, np.zeros((40, 40)))
    assert wrong["residual"] == unavailable("shape_mismatch")
    assert wrong["data"] == far_lag_scatter(observed)


def test_pair_common_finite_support_uses_both_masks():
    n = 41
    rng = np.random.default_rng(91)
    observed = rng.normal(1.0, 0.1, (n, n))
    residual = rng.normal(0.0, 0.05, (n, n))
    cells = _support_cells(n)
    observed[cells[0]] = np.nan
    residual[cells[1]] = np.nan
    pair = far_lag_pair(observed, residual)
    assert pair["support"] == "common_finite"
    assert pair["data"]["n_cells"] == pair["residual"]["n_cells"] == len(cells) - 2
    assert pair["data"]["n_excluded_nonfinite"] == 2


def test_pair_scatter_failure_is_marked_unavailable_and_traced_at_debug(monkeypatch, caplog):
    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(noise_scale, "far_lag_scatter", boom)
    n = 41
    observed = _symmetric_noise(n, 0.1, np.random.default_rng(95))
    fitted = _symmetric_noise(n, 0.02, np.random.default_rng(96), 1.0)
    with caplog.at_level(logging.DEBUG, logger="xpcsjax.service.noise_scale"):
        pair = far_lag_pair(observed, observed - fitted)

    assert pair["data"] == unavailable("computation_failed")
    assert pair["residual"] == unavailable("computation_failed")
    traced = [
        r
        for r in caplog.records
        if r.name == "xpcsjax.service.noise_scale"
        and r.levelno == logging.DEBUG
        and r.exc_info is not None
        and isinstance(r.exc_info[1], RuntimeError)
        and str(r.exc_info[1]) == "boom"
    ]
    assert traced
    assert not [r for r in caplog.records if r.levelno > logging.DEBUG]


def test_pair_never_raises_when_the_log_handler_itself_raises(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(noise_scale, "far_lag_scatter", boom)
    n = 41
    observed = _symmetric_noise(n, 0.1, np.random.default_rng(97))
    with _raising_log_handler("xpcsjax.service.noise_scale") as handler:
        pair = far_lag_pair(observed, observed * 0.5)

    assert pair["data"] == unavailable("computation_failed")
    assert pair["residual"] == unavailable("computation_failed")
    # The handler did see the debug trace (and failed on it); nothing escaped.
    assert any(r.levelno == logging.DEBUG and r.exc_info for r in handler.seen)


def _paired_pass_fixture(n: int = 40):
    """Fully finite observed matrix plus a residual with one non-finite tail cell."""
    observed = _symmetric_noise(n, 0.1, np.random.default_rng(111))
    residual = _symmetric_noise(n, 0.02, np.random.default_rng(112), 0.0)
    cells = _support_cells(n)
    residual[cells[0]] = np.nan  # common support: M - 1 cells; the data's own support: M
    return observed, residual, cells


@pytest.mark.parametrize("failing_call", [1, 2], ids=["paired_data_pass", "residual_pass"])
def test_pair_pass_failure_falls_back_to_the_data_own_cells(monkeypatch, failing_call):
    observed, residual, cells = _paired_pass_fixture()
    assert len(cells) == 190
    real = noise_scale.far_lag_scatter
    monkeypatch.setattr(noise_scale, "far_lag_scatter", _fail_on_calls(real, {failing_call}))

    pair = far_lag_pair(observed, residual)

    expected_scatter, expected_median = _mad_scatter([observed[c] for c in cells])
    assert pair["support"] == "data_finite"
    assert pair["data"]["status"] == "ok"
    assert pair["data"]["n_cells"] == len(cells)  # not the 189 common cells
    assert pair["data"]["scatter"] == pytest.approx(expected_scatter, rel=1e-12)
    assert pair["data"]["median"] == pytest.approx(expected_median, rel=1e-12)
    assert pair["residual"] == unavailable("computation_failed")
    assert _is_nan(pair["residual_to_data_ratio"])


def test_pair_memory_guard_on_the_paired_call_keeps_the_common_label(monkeypatch):
    observed, residual, _ = _paired_pass_fixture()
    monkeypatch.setattr(noise_scale, "MEMORY_GUARD_BYTES", 1)
    pair = far_lag_pair(observed, residual)
    assert pair["support"] == "common_finite"
    assert pair["data"] == unavailable("memory_guard")
    assert pair["residual"] == unavailable("memory_guard")


def test_pair_complex_residual_leaves_the_data_series_on_its_own_cells():
    observed, _, cells = _paired_pass_fixture()
    residual = 0.1 * observed + 1j * observed
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pair = far_lag_pair(observed, residual)

    assert pair["support"] == "data_finite"
    assert pair["data"]["status"] == "ok"
    assert pair["data"]["n_cells"] == len(cells)
    assert pair["data"] == far_lag_scatter(observed)
    assert pair["residual"] == unavailable("computation_failed")
    assert _is_nan(pair["residual_to_data_ratio"])


def test_pair_complex_observed_fails_both_series_without_raising():
    observed, residual, _ = _paired_pass_fixture()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")  # a discarded imaginary part would warn, not raise
        pair = far_lag_pair(observed + 1j * observed, residual)
    assert not caught
    assert pair["data"] == unavailable("computation_failed")
    assert pair["residual"] == unavailable("computation_failed")
    assert _is_nan(pair["residual_to_data_ratio"])


def test_pair_ratio_overflow_is_nan_not_inf():
    n = 40
    quiet = 1e-300 * _symmetric_noise(n, 0.1, np.random.default_rng(121), 0.0)
    loud = 1e300 * _symmetric_noise(n, 0.1, np.random.default_rng(122), 0.0)
    pair = far_lag_pair(quiet, loud)
    assert pair["data"]["status"] == pair["residual"]["status"] == "ok"
    assert _is_nan(pair["residual_to_data_ratio"])
    assert not _has_inf(pair)


# --- block assembly and persistence ---------------------------------------------------


def _angle_record(pair, phi_deg):
    return {"phi_deg": float(phi_deg), **pair}


def test_build_block_labels_and_summary_use_ok_angles_only():
    rng = np.random.default_rng(101)
    ok_a = far_lag_pair(_symmetric_noise(41, 0.05, rng), _symmetric_noise(41, 0.02, rng, 0.0))
    ok_b = far_lag_pair(_symmetric_noise(41, 0.20, rng), _symmetric_noise(41, 0.10, rng, 0.0))
    const = far_lag_pair(np.full((41, 41), 1.0), np.full((41, 41), 0.0))
    tiny = far_lag_pair(np.ones((5, 5)), None, residual_reason="evaluation_failed")
    bad = far_lag_pair(np.zeros((3, 4)), None)

    angles = {
        str(k): _angle_record(p, 10.0 * k) for k, p in enumerate([ok_a, ok_b, const, tiny, bad])
    }
    block = build_noise_scale_block(angles)

    assert block["basis"] == "far_lag_mad"
    assert block["triangle"] == "strict_upper"
    assert block["frame0_excluded"] is True
    assert block["min_lag_rule"] == "lag>=max(1,N//2)"
    assert block["angles"] is angles
    summary = block["summary"]
    expected_data = float(np.median([ok_a["data"]["scatter"], ok_b["data"]["scatter"]]))
    expected_resid = float(np.median([ok_a["residual"]["scatter"], ok_b["residual"]["scatter"]]))
    assert summary["data_scatter_median"] == pytest.approx(expected_data)
    assert summary["residual_scatter_median"] == pytest.approx(expected_resid)
    assert type(summary["data_scatter_median"]) is float
    assert type(summary["residual_scatter_median"]) is float

    none_ok = build_noise_scale_block(
        {"0": _angle_record(const, 0.0), "1": _angle_record(bad, 1.0)}
    )
    assert _is_nan(none_ok["summary"]["data_scatter_median"])
    assert _is_nan(none_ok["summary"]["residual_scatter_median"])
    assert _is_nan(build_noise_scale_block({})["summary"]["data_scatter_median"])

    for series in (ok_a["data"], ok_a["residual"], ok_b["data"]):
        assert type(series["n_cells"]) is int
        assert type(series["n_excluded_nonfinite"]) is int
        for key in ("scatter", "median", "block_mad_ratio", "block_median_drift_over_scatter"):
            assert type(series[key]) is float
    assert type(ok_a["residual_to_data_ratio"]) is float


def test_unavailable_dict_shape():
    assert unavailable("memory_guard") == {"status": "unavailable", "reason": "memory_guard"}


def _probe_import(module: str) -> int:
    code = textwrap.dedent(
        f"""
        import importlib
        import sys

        try:
            importlib.import_module({module!r})
        except BaseException:
            sys.exit(2)
        sys.exit(1 if "jax" in sys.modules else 0)
        """
    )
    return subprocess.run([sys.executable, "-c", code], check=False).returncode


def test_module_is_jax_free_and_block_is_json_safe():
    assert _probe_import("xpcsjax.service.noise_scale") == 0

    rng = np.random.default_rng(111)
    pair = far_lag_pair(_symmetric_noise(40, 0.1, rng), _symmetric_noise(40, 0.05, rng, 0.0))
    flat = far_lag_pair(np.full((40, 40), 1.0), np.full((40, 40), 0.0))  # NaN ratios
    for n_angles in (23, 200):
        angles = {
            str(k): _angle_record(flat if k % 5 == 0 else pair, 180.0 * k / n_angles)
            for k in range(n_angles)
        }
        block = build_noise_scale_block(angles)
        text = json.dumps(json_safe(block))
        restored = json.loads(text)
        assert len(restored["angles"]) == n_angles
        assert restored["angles"]["0"]["data"]["block_mad_ratio"] is None
        assert restored["angles"]["1"]["data"]["status"] == "ok"
        assert restored["basis"] == "far_lag_mad"
