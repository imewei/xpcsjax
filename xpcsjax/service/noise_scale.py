"""Far-lag scatter of a two-time matrix: a read-only noise-scale diagnostic.

For an ``N x N`` correlation matrix (as loaded: after phi filtering, frame
trimming, symmetrization and diagonal correction) the diagnostic measures how
scattered the matrix is far from the diagonal, where little signal is expected.

Definition (fixed, no tunable parameter):

* cutoff ``L = max(1, N // 2)``;
* support ``S``: the strict upper triangle cells ``(i, j)`` with ``i >= 1``,
  ``j - i >= L`` and ``j <= N - 1``. Frame 0 (index 0 of the loaded window) and
  the diagonal band are excluded; the lower triangle is never read. ``S`` has
  ``M = m (m + 1) / 2`` cells with ``m = max(0, N - 1 - L)``;
* ``scatter = 1.4826 * median(|x - median(x)|)`` over the finite cells of ``S``
  (raw values, no detrending);
* five bands over the waiting time ``s = i + j`` give the descriptive
  ``block_mad_ratio`` and ``block_median_drift_over_scatter``.

This is a descriptive tail-scatter number. It is not a calibrated noise
estimate, not the sigma the fit divides by, and must not be used to normalize
chi-squared. The module is NumPy-only (no JAX) so the GUI process may import it.
"""

from __future__ import annotations

import contextlib
import logging
import math
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MIN_CELLS: int = 30
# Upper bound on working memory the scatter computation may need (bytes). Read at
# call time so a test (or a caller) can lower it by assigning the module attribute.
MEMORY_GUARD_BYTES: int = 1 << 30

_MAD_TO_SIGMA = 1.4826
_N_BANDS = 5
_NAN = float("nan")
_FAILED = "computation_failed"
# Kinds of array dtype the diagnostic reads: bool, signed/unsigned int, float.
_REAL_KINDS = "biuf"
# O(N) bookkeeping (anti-diagonal histogram and per-row temporaries) budgeted per row.
_SCRATCH_BYTES_PER_ROW = 64


def far_lag_support_size(n: int) -> int:
    """Return the number of far-lag cells ``M`` of an ``n x n`` matrix.

    Parameters
    ----------
    n : int
        Matrix side length.

    Returns
    -------
    int
        ``m (m + 1) / 2`` with ``m = max(0, n - 1 - max(1, n // 2))``; ``0`` for
        ``n < 3``.
    """
    m = max(0, n - 1 - max(1, n // 2))
    return m * (m + 1) // 2


def unavailable(reason: str) -> dict[str, Any]:
    """Return the record of a series that could not be computed.

    Parameters
    ----------
    reason : str
        Short machine-readable reason (for example ``"memory_guard"``).

    Returns
    -------
    dict
        ``{"status": "unavailable", "reason": reason}``.
    """
    return {"status": "unavailable", "reason": reason}


def _band_geometry(n: int) -> tuple[list[int], list[int]]:
    """Return per-band geometric cell counts and the four cut anti-diagonals.

    Cell counts per anti-diagonal ``s = i + j`` come from an O(n) histogram. The
    cut ``k`` (``k = 1..4``) is the first ``s`` whose cumulative count reaches
    ``ceil(k * M / 5)``; the cut anti-diagonal belongs to the lower band, and
    repeated cuts leave empty bands. ``cuts`` is empty when ``M == 0``.
    """
    total = far_lag_support_size(n)
    if total == 0:
        return [0] * _N_BANDS, []
    lag = max(1, n // 2)
    s = np.arange(lag + 2, 2 * n - 1 - lag)
    first = np.maximum(1, s - n + 1)
    last = np.minimum(n - 1, (s - lag) // 2)
    cumulative = np.cumsum(np.maximum(0, last - first + 1))
    at = [
        int(np.searchsorted(cumulative, (k * total + _N_BANDS - 1) // _N_BANDS))
        for k in range(1, _N_BANDS)
    ]
    cuts = [int(s[i]) for i in at]
    edges = [0, *(int(cumulative[i]) for i in at), total]
    return [hi - lo for lo, hi in zip(edges[:-1], edges[1:], strict=True)], cuts


def _band_cell_counts(n: int) -> list[int]:
    """Return the number of geometric cells in each of the five bands."""
    return _band_geometry(n)[0]


def _gather(
    matrix: np.ndarray,
    valid_with: np.ndarray | None,
    counts: list[int],
    cuts: list[int],
) -> tuple[np.ndarray, list[int], list[int]]:
    """Pack the finite support cells band by band.

    A row's cells inside one band are one contiguous ``j`` interval, so the
    support is gathered with row slices only (no index grids). Returns the packed
    buffer, each band's start offset and each band's retained (finite) count; the
    unused tail of a band's region is left uninitialized.
    """
    n = matrix.shape[0]
    lag = max(1, n // 2)
    starts = [sum(counts[:b]) for b in range(_N_BANDS)]
    packed = np.empty(sum(counts), dtype=np.float64)
    write = list(starts)
    for i in range(1, n - lag):
        for b in range(_N_BANDS):
            lo = i + lag if b == 0 else max(i + lag, cuts[b - 1] - i + 1)
            if lo >= n:
                break
            hi = n if b == _N_BANDS - 1 else min(n, cuts[b] - i + 1)
            if hi <= lo:
                continue
            row = matrix[i, lo:hi]
            finite = np.isfinite(row)
            if valid_with is not None:
                finite &= np.isfinite(valid_with[i, lo:hi])
            values = row[finite]
            packed[write[b] : write[b] + values.size] = values
            write[b] += values.size
    return packed, starts, [w - s for w, s in zip(write, starts, strict=True)]


def _median_mad(x: np.ndarray) -> tuple[float, float]:
    """Return ``(median, raw MAD)`` of a 1-D array, reordering it in place.

    On return ``x`` holds the absolute deviations from the median (permuted).
    Values near the float64 limit can overflow the median's midpoint or a
    deviation; that is silent here and surfaces as an infinite result, which the
    caller turns into ``unavailable``.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        median = float(np.median(x, overwrite_input=True))
        np.subtract(x, median, out=x)
        np.abs(x, out=x)
        return median, float(np.median(x, overwrite_input=True))


def _finite_or_nan(value: float) -> float:
    """Return ``value`` unless it is infinite or NaN, in which case return NaN."""
    return value if math.isfinite(value) else _NAN


def _check_real_numeric(array: np.ndarray, name: str) -> None:
    """Raise ``ValueError`` unless ``array`` holds bool, integer or float values."""
    if array.dtype.kind not in _REAL_KINDS:
        raise ValueError(
            f"{name} must have a real numeric dtype (bool, int or float), got {array.dtype}"
        )


def _series(
    status: str,
    n_cells: int,
    n_excluded: int,
    *,
    scatter: float = _NAN,
    median: float = _NAN,
    block_mad_ratio: float = _NAN,
    block_median_drift_over_scatter: float = _NAN,
) -> dict[str, Any]:
    """Build one series record of plain Python numbers."""
    return {
        "status": status,
        "scatter": scatter,
        "median": median,
        "n_cells": n_cells,
        "n_excluded_nonfinite": n_excluded,
        "block_mad_ratio": block_mad_ratio,
        "block_median_drift_over_scatter": block_median_drift_over_scatter,
    }


def far_lag_scatter(matrix: np.ndarray, *, valid_with: np.ndarray | None = None) -> dict[str, Any]:
    """Compute the far-lag scatter of one square matrix.

    Parameters
    ----------
    matrix : numpy.ndarray
        Square 2-D matrix; only the far-lag strict upper triangle (see the module
        docstring) is read.
    valid_with : numpy.ndarray, optional
        Second matrix of the same shape. A cell is used only when it is finite in
        both arrays (checked row slice by row slice, no full-size mask).

    Returns
    -------
    dict
        ``status`` (``ok``, ``insufficient``, ``constant``, ``degenerate`` or
        ``unavailable``), ``scatter``, ``median``, ``n_cells`` (finite cells
        used), ``n_excluded_nonfinite`` (support cells dropped),
        ``block_mad_ratio`` and ``block_median_drift_over_scatter``. Undefined
        numbers are NaN. ``unavailable`` (reason ``memory_guard``) carries only
        ``status`` and ``reason``.

        ``insufficient`` means fewer than ``MIN_CELLS`` finite cells and takes
        precedence over ``constant`` (all cells equal) and ``degenerate`` (MAD
        zero but not all equal). Both band metrics need ``MIN_CELLS`` finite
        cells in every band; the ratio also needs a positive smallest band
        scatter.

        A result whose overall median or scatter is not finite (values near the
        float64 limit) is ``unavailable`` with reason ``computation_failed``. A
        non-finite band statistic leaves both band metrics NaN.

    Raises
    ------
    ValueError
        If ``matrix`` is not a square 2-D array, ``valid_with`` has a different
        shape, or either has a complex or non-numeric dtype (only bool, int and
        float are read).

    Notes
    -----
    Working memory is one packed float64 buffer of ``M`` cells plus a band-sized
    scratch; the guard conservatively budgets ``3 * M * 8`` bytes plus O(N).
    """
    arr = np.asarray(matrix)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"matrix must be a square 2-D array, got shape {arr.shape}")
    _check_real_numeric(arr, "matrix")
    other = None if valid_with is None else np.asarray(valid_with)
    if other is not None:
        if other.shape != arr.shape:
            raise ValueError(
                f"valid_with shape {other.shape} differs from matrix shape {arr.shape}"
            )
        _check_real_numeric(other, "valid_with")

    n = arr.shape[0]
    total = far_lag_support_size(n)
    if total == 0:
        return _series("insufficient", 0, 0)
    if 3 * total * 8 + _SCRATCH_BYTES_PER_ROW * n > MEMORY_GUARD_BYTES:
        return unavailable("memory_guard")

    counts, cuts = _band_geometry(n)
    packed, starts, kept = _gather(arr, other, counts, cuts)
    retained = sum(kept)
    excluded = total - retained
    if retained < MIN_CELLS:
        return _series("insufficient", retained, excluded)

    scratch = np.empty(max(kept), dtype=np.float64)
    band_stats: list[tuple[float, float]] | None = None
    if min(kept) >= MIN_CELLS:
        band_stats = []
        for start, k in zip(starts, kept, strict=True):
            band = scratch[:k]
            band[:] = packed[start : start + k]
            median, mad = _median_mad(band)
            band_stats.append((_MAD_TO_SIGMA * mad, median))

    # Compact the band slices in place (staged through scratch: regions may overlap).
    write = 0
    for start, k in zip(starts, kept, strict=True):
        if start != write and k:
            scratch[:k] = packed[start : start + k]
            packed[write : write + k] = scratch[:k]
        write += k

    x = packed[:retained]
    median, mad = _median_mad(x)
    if not (math.isfinite(median) and math.isfinite(mad)):
        return unavailable(_FAILED)
    if mad == 0.0:
        status = "degenerate" if x.any() else "constant"
        return _series(status, retained, excluded, scatter=0.0, median=median)

    scatter = _MAD_TO_SIGMA * mad
    if not math.isfinite(scatter):
        return unavailable(_FAILED)
    ratio = drift = _NAN
    if band_stats is not None and all(math.isfinite(v) for stat in band_stats for v in stat):
        band_scatter = [s for s, _ in band_stats]
        band_median = [m for _, m in band_stats]
        if min(band_scatter) > 0.0:
            ratio = _finite_or_nan(max(band_scatter) / min(band_scatter))
        drift = _finite_or_nan((max(band_median) - min(band_median)) / scatter)
    return _series(
        "ok",
        retained,
        excluded,
        scatter=scatter,
        median=median,
        block_mad_ratio=ratio,
        block_median_drift_over_scatter=drift,
    )


def _safe_scatter(matrix: np.ndarray, valid_with: np.ndarray | None = None) -> dict[str, Any]:
    """Run ``far_lag_scatter`` and turn any failure into an unavailable series."""
    try:
        return far_lag_scatter(matrix, valid_with=valid_with)
    except Exception:
        # Best effort: a failing log handler must not escape the never-raises contract.
        with contextlib.suppress(Exception):
            logger.debug(
                "noise_scale: far-lag scatter failed; series marked unavailable", exc_info=True
            )
        return unavailable(_FAILED)


def _pair(support: str, data: dict[str, Any], residual: dict[str, Any]) -> dict[str, Any]:
    """Assemble a pair record with the residual-to-data scatter ratio."""
    ratio = _NAN
    if data["status"] == "ok" and residual["status"] == "ok":
        d, r = data["scatter"], residual["scatter"]
        if math.isfinite(d) and math.isfinite(r) and d > 0.0:
            ratio = _finite_or_nan(r / d)
    return {
        "support": support,
        "data": data,
        "residual": residual,
        "residual_to_data_ratio": ratio,
    }


def far_lag_pair(
    observed: np.ndarray,
    residual: np.ndarray | None,
    *,
    residual_reason: str | None = None,
) -> dict[str, Any]:
    """Compute the far-lag scatter of a data matrix and its fit residual.

    Never raises. When the residual is available both series use the cells finite
    in both arrays (``support == "common_finite"``); otherwise the data series
    uses its own finite cells (``"data_finite"``).

    Parameters
    ----------
    observed : numpy.ndarray
        Observed two-time matrix.
    residual : numpy.ndarray or None
        ``observed - fitted`` on the same grid, or ``None`` when no residual is
        available.
    residual_reason : str, optional
        Reason recorded for the residual series when ``residual`` is ``None``
        (``"computation_failed"`` if omitted).

    Returns
    -------
    dict
        ``support``, ``data`` and ``residual`` series records and
        ``residual_to_data_ratio`` (``residual.scatter / data.scatter`` only when
        both series are ``ok`` and the quotient is finite, else NaN). A
        non-square ``observed`` makes both series ``unavailable("shape_mismatch")``,
        as does a differently shaped ``residual`` for the residual series. An empty
        common-finite intersection makes the residual
        ``unavailable("no_finite_residual")``. Whenever the residual series ends
        up unavailable (including a failed paired or residual pass) the data
        series is recomputed on its own finite cells and ``support`` is
        ``"data_finite"``; a ``memory_guard`` on the paired call is the exception
        and keeps both series ``unavailable("memory_guard")`` under
        ``"common_finite"``.
    """
    try:
        obs = np.asarray(observed)
        res = None if residual is None else np.asarray(residual)
    except Exception:
        return _pair("data_finite", unavailable(_FAILED), unavailable(_FAILED))
    if obs.ndim != 2 or obs.shape[0] != obs.shape[1]:
        return _pair("data_finite", unavailable("shape_mismatch"), unavailable("shape_mismatch"))
    if res is not None and res.shape != obs.shape:
        res, residual_reason = None, "shape_mismatch"
    if res is None:
        return _pair("data_finite", _safe_scatter(obs), unavailable(residual_reason or _FAILED))

    data = _safe_scatter(obs, res)
    if data["status"] == "unavailable":
        if data["reason"] == "memory_guard":
            return _pair("common_finite", data, dict(data))
        return _pair("data_finite", _safe_scatter(obs), unavailable(_FAILED))
    if data["n_cells"] == 0 and far_lag_support_size(obs.shape[0]) > 0:
        return _pair("data_finite", _safe_scatter(obs), unavailable("no_finite_residual"))
    residual_series = _safe_scatter(res, obs)
    if residual_series["status"] == "unavailable":
        return _pair("data_finite", _safe_scatter(obs), residual_series)
    return _pair("common_finite", data, residual_series)


def build_noise_scale_block(angles: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Assemble the ``noise_scale`` block from per-angle pair records.

    Parameters
    ----------
    angles : dict
        Mapping from angle key to its record (``phi_deg`` plus the output of
        :func:`far_lag_pair`).

    Returns
    -------
    dict
        Fixed labels (``basis``, ``triangle``, ``frame0_excluded``,
        ``min_lag_rule``), ``angles`` and ``summary`` with the median data and
        residual scatter over the angles whose series status is ``ok`` (NaN when
        none). The summary is for log lines only.
    """

    def median_scatter(series: str) -> float:
        values = [a[series]["scatter"] for a in angles.values() if a[series]["status"] == "ok"]
        return float(np.median(values)) if values else _NAN

    return {
        "basis": "far_lag_mad",
        "triangle": "strict_upper",
        "frame0_excluded": True,
        "min_lag_rule": "lag>=max(1,N//2)",
        "angles": angles,
        "summary": {
            "data_scatter_median": median_scatter("data"),
            "residual_scatter_median": median_scatter("residual"),
        },
    }
