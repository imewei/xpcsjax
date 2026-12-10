"""Data Preparation Utilities for NLSQ Optimization.

This module provides data preparation functions extracted from wrapper.py
to improve code organization and reduce complexity.

Extracted from wrapper.py as part of refactoring (Dec 2025).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PreparedData:
    """Container for prepared optimization data.

    Attributes
    ----------
    xdata : np.ndarray
        Flattened predictor-variable data.
    ydata : np.ndarray
        Flattened dependent-variable data (observations).
    n_data : int
        Total number of data points.
    n_phi : int
        Number of unique phi angles.
    phi_unique : np.ndarray
        Unique phi angle values.
    """

    xdata: np.ndarray
    ydata: np.ndarray
    n_data: int
    n_phi: int
    phi_unique: np.ndarray


@dataclass
class ExpandedParameters:
    """Container for expanded per-angle parameters.

    Attributes
    ----------
    params : np.ndarray
        Expanded parameter array.
    bounds : tuple[np.ndarray, np.ndarray] | None
        Expanded bounds tuple ``(lower, upper)``, or None.
    n_params : int
        Total number of parameters.
    n_physical : int
        Number of physical parameters.
    n_angles : int
        Number of angles.
    """

    params: np.ndarray
    bounds: tuple[np.ndarray, np.ndarray] | None
    n_params: int
    n_physical: int
    n_angles: int


def rows_to_sorted_phi_index(phi: Any) -> np.ndarray:
    """Map each data row to its slot in sorted-unique phi order.

    Per-angle parameters and grid theory are stored by sorted-unique phi, while
    data rows keep the caller's order. The identity for ascending, unique phi.
    """
    phi_arr = np.atleast_1d(np.asarray(phi))
    return np.searchsorted(np.unique(phi_arr), phi_arr)


def sigma_in_sorted_phi_order(sigma: np.ndarray, phi_raw: Any) -> np.ndarray:
    """Return ``sigma`` with its angle axis reordered from raw to ascending phi.

    A sigma grid's axis 0 follows the loader's phi order, while per-angle indices
    are built against sorted-unique phi; gathering one with the other assigns
    sigma to the wrong angle whenever the raw order is not ascending.

    Returns the same object (no copy) when phi is already ascending, or when
    ``phi_raw`` is missing, mismatched in length, or contains duplicates.
    """
    if phi_raw is None:
        return sigma
    phi_raw = np.asarray(phi_raw, dtype=np.float64).ravel()
    if sigma.ndim < 1 or len(phi_raw) != sigma.shape[0]:
        if sigma.ndim >= 1 and sigma.shape[0] != 1:  # a shared slab is fine
            logger.warning(
                "sigma has %d angle rows but phi_raw has %d angles; sigma is used "
                "as given, which is only correct if phi is already ascending.",
                sigma.shape[0],
                len(phi_raw),
            )
        return sigma
    if len(np.unique(phi_raw)) != len(phi_raw):
        return sigma
    order = np.argsort(phi_raw, kind="stable")
    if np.array_equal(order, np.arange(len(order))):
        return sigma
    return sigma[order]


# A row is not observed if its sigma is at or below this floor, or not finite.
SIGMA_FLOOR = 1e-10


def observed_sigma_mask(sigma: Any) -> np.ndarray:
    """Return True where ``sigma`` marks an observation: finite and above the floor."""
    sigma = np.asarray(sigma)
    # An infinite sigma gives a row no weight, so it is not an observation either.
    return np.isfinite(sigma) & (sigma > SIGMA_FLOOR)


# Rows per block for the row counts, so they add no full-length temporary arrays.
COUNT_BLOCK_ROWS = 1_000_000


def row_blocks(n_rows: int) -> list[slice]:
    """Return the slices that cover ``n_rows`` in blocks of :data:`COUNT_BLOCK_ROWS`."""
    return [slice(i, i + COUNT_BLOCK_ROWS) for i in range(0, n_rows, COUNT_BLOCK_ROWS)]


def count_residual_rows(t1: Any, t2: Any, sigma: Any = None, *, diagonal_tol: float) -> int:
    """Count the rows that carry a residual: off the diagonal, sigma not ``+inf``.

    For the objectives that zero-mask only those rows (out-of-core, and the
    wrapper's per-point stratified branch). They keep a row with a sigma at or
    below :data:`SIGMA_FLOOR`, so it is counted here.

    Parameters
    ----------
    t1, t2 : array_like
        Flat time values, one per row.
    sigma : array_like or None, optional
        Flat sigma, one per row.
    diagonal_tol : float
        The objective masks the rows with ``|t1 - t2| <= diagonal_tol``.
    """
    t1, t2 = np.asarray(t1), np.asarray(t2)
    sigma = None if sigma is None else np.asarray(sigma)
    count = 0
    for block in row_blocks(t1.size):
        carried = np.abs(t1[block] - t2[block]) > diagonal_tol
        if sigma is not None:
            carried &= ~np.isposinf(sigma[block])
        count += int(np.count_nonzero(carried))
    return count


def full_sigma_grid(
    sigma: Any, phi_raw: Any, *, n_phi: int, n_t: int, n_t2: int | None = None
) -> np.ndarray | None:
    """Return sigma on the ``(n_phi, n_t, n_t2)`` grid in sorted-angle order.

    Parameters
    ----------
    sigma : array_like or None
        A grid with one slab per angle in the order of ``phi_raw``, the same
        grid flattened, a single ``(n_t, n_t2)`` or ``(1, n_t, n_t2)`` slab
        shared by all angles, or a single value.
    phi_raw : array_like or None
        Angles in the order of the sigma slabs; ``None`` keeps that order.
    n_phi : int
        Number of angles.
    n_t : int
        Number of ``t1`` times.
    n_t2 : int, optional
        Number of ``t2`` times; ``n_t`` if omitted.

    Returns
    -------
    np.ndarray or None
        The grid, possibly a read-only view; ``None`` if ``sigma`` is ``None``.

    Raises
    ------
    ValueError
        If sigma does not fit the grid.
    """
    if sigma is None:
        return None
    grid = np.asarray(sigma, dtype=np.float64)
    shape = (n_phi, n_t, n_t if n_t2 is None else n_t2)
    if grid.size == 1:
        return np.broadcast_to(grid.reshape(()), shape)
    if grid.shape in (shape[1:], (1, *shape[1:])):
        return np.broadcast_to(grid, shape)
    if grid.shape == (math.prod(shape),):
        grid = grid.reshape(shape)
    if grid.ndim == 3:
        grid = sigma_in_sorted_phi_order(grid, phi_raw)
    if grid.shape != shape:
        raise ValueError(f"sigma has shape {grid.shape}, which does not fit the {shape} grid")
    return grid


def same_time_axis(t1: Any, t2: Any, dt: Any = None) -> bool:
    """Whether two time vectors are one axis to round-off.

    The cache's rule: ``rtol=1e-12``, ``atol=1e-12 * dt`` (the largest ``|t1|`` when
    ``dt`` is not a positive number). Vectors of different length are different axes.
    """
    t1, t2 = np.asarray(t1, dtype=np.float64), np.asarray(t2, dtype=np.float64)
    if t1.shape != t2.shape:
        return False
    scale = float(dt) if isinstance(dt, int | float) and dt > 0 else float(np.max(np.abs(t1)))
    return bool(np.allclose(t1, t2, rtol=1e-12, atol=1e-12 * scale))


def require_single_time_axis(data: Any, *, pointwise: bool = False) -> None:
    """Reject gridded input whose ``t1`` and ``t2`` are not one time axis.

    ``laminar_flow`` and the static modes model a single time axis. The entries read
    a grid's axes as ``t1[:, 0]`` and ``t2[0, :]`` and then use one of them for both,
    so another ``t2`` has no effect and an ``indexing="xy"`` grid (``numpy.meshgrid``'s
    default) is read as a constant axis. Input is read row by row, one ``(t1, t2)`` per
    observation, only by ``NLSQAdapter``, which ravels ``t1``, ``t2`` and ``g2`` together:
    with ``pointwise=True`` and the same number of elements in all three, nothing is
    checked. Core and the wrapper read 1-D times as marginals and collapse a 2-D grid to
    its marginals, so for them anything else, including a flattened ``g2`` beside marginal
    axes or rows without ``phi_flat``, is a grid and is checked. Pre-stratified rows
    (``phi_flat``) pass. The ``t1_2d``/``t2_2d`` aliases the adapter accepts are read too.

    Axes count as equal to round-off (``rtol=1e-12``, ``atol=1e-12 * dt``, as the cache
    compares them), so ``arange * dt`` and ``linspace`` axes pass.

    Parameters
    ----------
    data : dict or object
        Fit input with ``t1``, ``t2`` and ``g2`` (or ``c2_exp``); anything else passes.
    pointwise : bool, optional
        The consumer ravels 2-D coordinates and observations together.

    Raises
    ------
    NLSQTimeAxisError
        If ``t1`` and ``t2`` hold different times, or a 2-D time grid is not
        ``indexing="ij"``. Not a ``ValueError``, so no fallback turns it into a result.
    """
    from xpcsjax.optimization.exceptions import NLSQTimeAxisError

    def get(*names: str) -> Any:
        for name in names:
            value = data.get(name) if isinstance(data, dict) else getattr(data, name, None)
            if value is not None:
                return value
        return None

    if get("phi_flat") is not None:
        return
    t1, t2, g2 = get("t1", "t1_2d"), get("t2", "t2_2d"), get("g2", "c2_exp")
    if t1 is None or t2 is None or g2 is None:
        return
    t1, t2, g2 = np.asarray(t1), np.asarray(t2), np.asarray(g2)
    if g2.size == 0 or t1.size == 0 or t2.size == 0 or not {t1.ndim, t2.ndim} <= {1, 2}:
        return
    if pointwise and t1.size == t2.size == g2.size:
        return

    if t1.ndim == 2:
        if not np.array_equal(t1, np.broadcast_to(t1[:, :1], t1.shape)):
            raise NLSQTimeAxisError(
                "t1 is a 2-D time grid that is not indexing='ij' (t1 must be constant along "
                "its columns); numpy.meshgrid's default is indexing='xy'. Pass 1-D times or "
                "numpy.meshgrid(t, t, indexing='ij')."
            )
        t1 = t1[:, 0]
    if t2.ndim == 2:
        if not np.array_equal(t2, np.broadcast_to(t2[:1, :], t2.shape)):
            raise NLSQTimeAxisError(
                "t2 is a 2-D time grid that is not indexing='ij' (t2 must be constant along "
                "its rows); numpy.meshgrid's default is indexing='xy'. Pass 1-D times or "
                "numpy.meshgrid(t, t, indexing='ij')."
            )
        t2 = t2[0, :]
    # The tolerance scales with the axes, never with a data-carried dt.
    if not same_time_axis(t1, t2):
        raise NLSQTimeAxisError(
            "laminar_flow and static fits model one time axis: t1 and t2 hold different "
            "times, and the fit would ignore the difference."
        )


def sigma_per_row(sigma: Any, phi: Any, *, n_t: int, n_t2: int) -> np.ndarray | None:
    """Return one sigma per ``(phi, t1, t2)`` meshgrid row when an angle repeats.

    A row carries only its angle's value, so it cannot find its own measurement's
    slab in a grid indexed by sorted-unique angle. Sigma is taken per measurement
    instead. ``None`` for unique angles (gather from the grid) or without sigma.

    Raises
    ------
    ValueError
        If sigma does not fit the grid.
    """
    phi = np.asarray(phi).ravel()
    if sigma is None or np.unique(phi).size == phi.size:
        return None
    return np.ravel(
        cast(np.ndarray, full_sigma_grid(sigma, None, n_phi=phi.size, n_t=n_t, n_t2=n_t2))
    )


def sigma_on_data_grid(sigma: Any, data_shape: tuple[int, ...]) -> np.ndarray:
    """Return sigma with the data's shape, keeping the caller's angle order.

    Parameters
    ----------
    sigma : array_like
        Any grid :func:`full_sigma_grid` takes, or one of shape ``data_shape``.
    data_shape : tuple of int
        Shape of ``g2``: ``(n_phi, n_t1, n_t2)``, or ``(n_t1, n_t2)`` for one angle.

    Returns
    -------
    np.ndarray
        Sigma of shape ``data_shape``, possibly a read-only view.

    Raises
    ------
    ValueError
        If sigma does not fit the data.
    """
    grid = np.asarray(sigma, dtype=np.float64)
    if grid.shape == data_shape:
        return grid
    if grid.size == 1:
        return np.broadcast_to(grid.reshape(()), data_shape)
    if len(data_shape) not in (2, 3):
        raise ValueError(f"sigma has shape {grid.shape}, which does not fit data {data_shape}")
    n_phi, n_t1, n_t2 = (1, *data_shape)[-3:]
    full = full_sigma_grid(grid, None, n_phi=n_phi, n_t=n_t1, n_t2=n_t2)
    return cast(np.ndarray, full).reshape(data_shape)


def observed_equal_sigma_rows(sigma: np.ndarray) -> np.ndarray:
    """Return the observed rows, for a solver that cannot take ``sigma``.

    nlsq's streaming optimizer rejects ``sigma``. When every observed row has
    the same sigma, plain least squares over those rows is the weighted fit, so
    the caller keeps only them and passes no sigma at all.

    Parameters
    ----------
    sigma : np.ndarray
        Per-row uncertainty. A non-finite or non-positive value marks a masked
        row.

    Returns
    -------
    np.ndarray
        Boolean mask of the observed rows.

    Raises
    ------
    ValueError
        If every row is masked.
    NotImplementedError
        If the observed rows do not all have exactly the same sigma.
    """
    sigma = np.asarray(sigma)
    observed = np.isfinite(sigma) & (sigma > 0)
    if not observed.any():
        raise ValueError("no observations: every pixel is masked")
    values = sigma[observed]
    if np.any(values != values[0]):
        raise NotImplementedError(
            "the streaming solver cannot fit uneven sigma "
            f"(observed values from {values.min():.3g} to {values.max():.3g})"
        )
    return observed


def expand_per_angle_parameters(
    compact_params: np.ndarray,
    compact_bounds: tuple[np.ndarray, np.ndarray] | None,
    n_angles: int,
    n_physical: int,
    logger: Any = None,
) -> ExpandedParameters:
    """Expand compact parameters to per-angle format.

    When per_angle_scaling=True with N angles, parameters are structured as:
    - N contrast parameters (one per angle)
    - N offset parameters (one per angle)
    - n_physical physical parameters

    Input (compact): ``[contrast, offset, physical_params...]``
    Output (expanded):
    ``[c0, c1, ..., cN-1, o0, o1, ..., oN-1, physical_params...]``

    Parameters
    ----------
    compact_params : np.ndarray
        Compact parameter array (``n_physical + 2`` elements).
    compact_bounds : tuple[np.ndarray, np.ndarray] | None
        Compact bounds tuple, or None.
    n_angles : int
        Number of phi angles.
    n_physical : int
        Number of physical parameters.
    logger : Any, optional
        Optional logger for diagnostics.

    Returns
    -------
    ExpandedParameters
        Per-angle parameters and bounds.

    Raises
    ------
    ValueError
        If the parameter count does not match the expected
        ``n_physical + 2``.
    """
    expected_compact = n_physical + 2
    if len(compact_params) != expected_compact:
        raise ValueError(
            f"Parameter count mismatch for per-angle scaling: "
            f"got {len(compact_params)}, expected {expected_compact} "
            f"({n_physical} physical + 2 scaling). "
            f"For {n_angles} angles, will expand to {n_physical + 2 * n_angles} parameters."
        )

    # Extract base scaling and physical parameters
    # compact_params ordering: [contrast, offset, physical_params...]
    base_contrast = compact_params[0]
    base_offset = compact_params[1]
    physical_params = compact_params[2:]

    if logger:
        logger.info("Expanding scaling parameters for per-angle scaling:")
        logger.info(f"  Angles: {n_angles}")
        logger.info(f"  Physical parameters: {n_physical}")
        logger.info(f"  Base scaling: contrast={base_contrast:.4f}, offset={base_offset:.4f}")

    # Expand to per-angle
    contrast_per_angle = np.full(n_angles, base_contrast)
    offset_per_angle = np.full(n_angles, base_offset)

    # Concatenate: [contrast_per_angle, offset_per_angle, physical_params]
    expanded_params = np.concatenate([contrast_per_angle, offset_per_angle, physical_params])

    # Expand bounds if provided
    expanded_bounds = None
    if compact_bounds is not None:
        lower, upper = compact_bounds
        lower_contrast = lower[0]
        upper_contrast = upper[0]
        lower_offset = lower[1]
        upper_offset = upper[1]
        lower_physical = lower[2:]
        upper_physical = upper[2:]

        expanded_lower = np.concatenate(
            [
                np.full(n_angles, lower_contrast),
                np.full(n_angles, lower_offset),
                lower_physical,
            ]
        )
        expanded_upper = np.concatenate(
            [
                np.full(n_angles, upper_contrast),
                np.full(n_angles, upper_offset),
                upper_physical,
            ]
        )
        expanded_bounds = (expanded_lower, expanded_upper)

        if logger:
            logger.info(f"  Bounds expanded to {len(expanded_lower)} parameters")

    if logger:
        logger.info(f"  Expanded to {len(expanded_params)} parameters:")
        logger.info(f"    - Contrast per angle: {n_angles} (indices 0 to {n_angles - 1})")
        logger.info(
            f"    - Offset per angle: {n_angles} (indices {n_angles} to {2 * n_angles - 1})"
        )
        logger.info(
            f"    - Physical: {n_physical} (indices {2 * n_angles} to {2 * n_angles + n_physical - 1})"
        )

    return ExpandedParameters(
        params=expanded_params,
        bounds=expanded_bounds,
        n_params=len(expanded_params),
        n_physical=n_physical,
        n_angles=n_angles,
    )


def validate_bounds(
    bounds: tuple[np.ndarray, np.ndarray] | None,
    n_params: int,
    logger: Any = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate parameter bounds.

    Parameters
    ----------
    bounds : tuple[np.ndarray, np.ndarray] | None
        Bounds tuple ``(lower, upper)``, or None.
    n_params : int
        Expected number of parameters.
    logger : Any, optional
        Optional logger for diagnostics.

    Returns
    -------
    tuple[np.ndarray, np.ndarray] | None
        Validated bounds (as float64 arrays), or None.

    Raises
    ------
    ValueError
        If the bounds dimensions mismatch ``n_params`` or if any
        ``lower > upper``. Equal bounds (fixed parameters) are allowed.
    """
    if bounds is None:
        return None

    # Convert first: list inputs would otherwise compare lexicographically below.
    lower = np.asarray(bounds[0], dtype=float)
    upper = np.asarray(bounds[1], dtype=float)

    if len(lower) != n_params or len(upper) != n_params:
        raise ValueError(
            f"Bounds dimension mismatch: expected {n_params}, "
            f"got lower={len(lower)}, upper={len(upper)}"
        )

    # NaN passes every ordering comparison below, so reject it explicitly.
    if np.isnan(lower).any() or np.isnan(upper).any():
        raise ValueError("Bounds contain NaN")

    # Check for invalid bounds (lower > upper); equal bounds are allowed
    # for parameters that are fixed (lower == upper == fixed_value).
    invalid_mask = lower > upper
    if np.any(invalid_mask):
        invalid_indices = np.where(invalid_mask)[0]
        raise ValueError(
            f"Invalid bounds at indices {invalid_indices}: "
            f"lower > upper. Lower: {lower[invalid_indices]}, Upper: {upper[invalid_indices]}"
        )

    return (lower, upper)


def validate_initial_params(
    params: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    logger: Any = None,
) -> np.ndarray:
    """Validate and clip initial parameters to bounds.

    Parameters
    ----------
    params : np.ndarray
        Initial parameter guess.
    bounds : tuple[np.ndarray, np.ndarray] | None
        Parameter bounds, or None.
    logger : Any, optional
        Optional logger for diagnostics.

    Returns
    -------
    np.ndarray
        Validated parameters, clipped to bounds if needed.
    """
    params = np.asarray(params, dtype=float)
    if not np.all(np.isfinite(params)):
        raise ValueError("Initial parameters must be finite (got NaN or inf)")

    if bounds is None:
        return params

    lower, upper = bounds
    clipped: np.ndarray = np.clip(params, lower, upper)

    if not np.allclose(params, clipped):
        n_clipped = np.sum(~np.isclose(params, clipped))
        if logger:
            logger.warning(f"Clipped {n_clipped} initial parameters to bounds")

    return clipped


def convert_bounds_to_nlsq_format(
    bounds: tuple[np.ndarray, np.ndarray] | tuple[list, list] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Convert bounds to NLSQ-compatible format.

    NLSQ expects bounds as ``(lower_array, upper_array)`` with float64 dtype.

    Parameters
    ----------
    bounds : tuple[np.ndarray, np.ndarray] | tuple[list, list] | None
        Input bounds in various formats.

    Returns
    -------
    tuple[np.ndarray, np.ndarray] | None
        Bounds as ``(lower, upper)`` float64 numpy arrays, or None.
    """
    if bounds is None:
        return None

    lower, upper = bounds

    # Convert to numpy arrays with float64 dtype
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)

    return (lower, upper)


def build_parameter_labels(
    per_angle_scaling: bool,
    n_phi: int,
    physical_param_names: list[str],
) -> list[str]:
    """Build human-readable parameter labels.

    Parameters
    ----------
    per_angle_scaling : bool
        Whether per-angle scaling is enabled.
    n_phi : int
        Number of phi angles.
    physical_param_names : list[str]
        Names of physical parameters.

    Returns
    -------
    list[str]
        List of parameter labels.

    See Also
    --------
    xpcsjax.optimization.nlsq.parameter_utils.build_parameter_labels
        The single canonical implementation this function delegates to.
    """
    # Delegate to the single canonical implementation in parameter_utils. The two
    # copies previously diverged on the non-per-angle case (this one emitted
    # contrast/offset; parameter_utils omitted them), silently mislabeling
    # diagnostics depending on which copy a caller reached. Lazy import avoids a
    # module-load cycle.
    from xpcsjax.optimization.nlsq.parameter_utils import (
        build_parameter_labels as _canonical,
    )

    return _canonical(per_angle_scaling, n_phi, physical_param_names)


def classify_parameter_status(
    values: np.ndarray,
    lower: np.ndarray | None,
    upper: np.ndarray | None,
    atol: float = 1e-9,
) -> list[str]:
    """Classify parameter status relative to bounds.

    Parameters
    ----------
    values : np.ndarray
        Parameter values.
    lower : np.ndarray | None
        Lower bounds, or None.
    upper : np.ndarray | None
        Upper bounds, or None.
    atol : float, optional
        Absolute tolerance for bound comparison.

    Returns
    -------
    list[str]
        Status for each parameter: ``"active"``, ``"at_lower_bound"``, or
        ``"at_upper_bound"``. All ``"active"`` when bounds are None.
    """
    if lower is None or upper is None:
        return ["active"] * len(values)

    statuses: list[str] = []
    for value, lo, hi in zip(values, lower, upper, strict=False):
        if np.isclose(value, lo, atol=atol * (1.0 + abs(lo)), rtol=0.0):
            statuses.append("at_lower_bound")
        elif np.isclose(value, hi, atol=atol * (1.0 + abs(hi)), rtol=0.0):
            statuses.append("at_upper_bound")
        else:
            statuses.append("active")
    return statuses
