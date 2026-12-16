"""Stratified least-squares strategy for NLSQ optimization.

Extracted from wrapper.py to reduce file size and improve maintainability.

This module provides:
- Stratified chunk creation from angle-stratified data
- Stratified least-squares fitting with anti-degeneracy support
- Supports constant, averaged, and individual modes
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from nlsq import LeastSquares

from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.exceptions import NLSQOptimizationError
from xpcsjax.optimization.nlsq.anti_degeneracy_controller import (
    AntiDegeneracyController,
)
from xpcsjax.optimization.nlsq.config import resolve_loss_name, safe_float, safe_int
from xpcsjax.optimization.nlsq.covariance import finalize_covariance, gauss_newton_covariance
from xpcsjax.optimization.nlsq.data_prep import (
    full_sigma_grid,
    observed_sigma_mask,
    row_blocks,
)
from xpcsjax.optimization.nlsq.parameter_utils import (
    ResolvedPhysicalParameters,
    held_dense_head,
    restore_by_mask_jax,
    restore_by_mask_numpy,
    shared_head_hold,
    strip_by_mask,
    zero_held_covariance,
)
from xpcsjax.optimization.nlsq.robust_loss import (
    data_cost,
    host_cost,
    keeps_candidate,
    layer_candidate_cost,
    robust_cost,
)
from xpcsjax.optimization.nlsq.strategies.residual_jit import (
    StratifiedResidualFunctionJIT,
)
from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """One stratified chunk of flat (phi, t1, t2, g2) arrays plus shared metadata."""

    phi: Any
    t1: Any
    t2: Any
    g2: Any
    q: Any
    L: Any
    dt: Any


@dataclass
class StratifiedChunkedData:
    """Container exposing chunked data via ``.chunks`` plus parent-level ``sigma``."""

    chunks: list[Any]
    sigma: Any
    # One sigma per row in chunk order (repeated angles only); replaces ``sigma``.
    sigma_rows: Any = None


def create_stratified_chunks(
    stratified_data: Any,
    target_chunk_size: int = 100_000,
) -> Any:
    """Convert stratified flat arrays into chunks for StratifiedResidualFunction.

    Parameters
    ----------
    stratified_data : Any
        StratifiedData object with flat stratified arrays (``phi_flat``,
        ``t1_flat``, ``t2_flat``, ``g2_flat``) plus shared ``sigma``, ``q``,
        ``L``, and optional ``dt`` / ``chunk_sizes`` metadata.
    target_chunk_size : int, optional
        Target size for each chunk (default: 100,000). Used only on the
        sequential fallback when ``chunk_sizes`` is absent.

    Returns
    -------
    StratifiedChunkedData
        Container exposing the chunk list via ``.chunks`` plus the shared
        ``.sigma``.

    Notes
    -----
    When ``stratified_data.chunk_sizes`` is present, the original
    stratification boundaries are reused so every chunk keeps all phi angles.
    The sequential-slicing fallback (no ``chunk_sizes``) may leave a chunk with
    incomplete angle coverage.
    """
    # Get flat stratified arrays
    phi_flat = stratified_data.phi_flat
    t1_flat = stratified_data.t1_flat
    t2_flat = stratified_data.t2_flat
    g2_flat = stratified_data.g2_flat

    # Get metadata (not chunked - shared across all chunks)
    sigma = (
        stratified_data.sigma
    )  # 3D array (n_phi, n_t1, n_t2), or None (unweighted unit-sigma sentinel)
    if sigma is not None:
        # The residual engines gather a full grid by sorted-phi index, and JAX
        # clamps an out-of-range index instead of raising.
        phi_raw = getattr(stratified_data, "phi_raw", None)
        n_phi = np.size(phi_raw) if phi_raw is not None else np.unique(phi_flat).size
        shape = (
            n_phi,
            np.size(getattr(stratified_data, "t1", ())),
            np.size(getattr(stratified_data, "t2", ())),
        )
        # A full grid on the object's own time axes needs no sort of every flat row.
        if np.shape(sigma) == shape and np.size(sigma) == len(g2_flat):
            n_t1, n_t2 = shape[1:]
        else:
            n_t1, n_t2 = np.unique(t1_flat).size, np.unique(t2_flat).size
        sigma = full_sigma_grid(sigma, phi_raw, n_phi=n_phi, n_t=n_t1, n_t2=n_t2)
    q = stratified_data.q
    L = stratified_data.L
    dt = getattr(stratified_data, "dt", None)

    # CRITICAL FIX (Nov 10, 2025): Use original stratification boundaries
    # instead of naive sequential slicing to preserve angle completeness
    chunk_sizes_attr = getattr(stratified_data, "chunk_sizes", None)

    if chunk_sizes_attr is not None:
        # Use original chunk boundaries from stratification
        # This ensures each chunk contains all phi angles
        n_chunks = len(chunk_sizes_attr)
        chunks = []
        current_idx = 0

        for _, chunk_size in enumerate(chunk_sizes_attr):
            start_idx = current_idx
            end_idx = current_idx + chunk_size

            chunk = Chunk(
                phi=phi_flat[start_idx:end_idx],
                t1=t1_flat[start_idx:end_idx],
                t2=t2_flat[start_idx:end_idx],
                g2=g2_flat[start_idx:end_idx],
                q=q,
                L=L,
                dt=dt,
            )
            chunks.append(chunk)
            current_idx = end_idx
    else:
        # Fallback: Sequential chunking (for index-based stratification)
        # WARNING: This may still have angle incompleteness issues!
        n_total = len(g2_flat)
        n_chunks = max(1, (n_total + target_chunk_size - 1) // target_chunk_size)

        chunks = []
        for i in range(n_chunks):
            start_idx = i * target_chunk_size
            end_idx = min(start_idx + target_chunk_size, n_total)

            chunk = Chunk(
                phi=phi_flat[start_idx:end_idx],
                t1=t1_flat[start_idx:end_idx],
                t2=t2_flat[start_idx:end_idx],
                g2=g2_flat[start_idx:end_idx],
                q=q,
                L=L,
                dt=dt,
            )
            chunks.append(chunk)

    return StratifiedChunkedData(chunks, sigma, getattr(stratified_data, "sigma_rows", None))


def _n_contributing_rows(stratified_data: Any, sigma: Any = None) -> int:
    """Count the observed rows: off the diagonal, with a finite sigma above the floor.

    The residual engine zero-masks every other row, so it carries no degree of
    freedom. Rows are counted, not grid cells: a repeated cell counts every time.

    Parameters
    ----------
    stratified_data : Any
        Object with flat ``t1_flat``, ``t2_flat`` and ``phi_flat`` rows. Without
        ``phi_flat`` the rows are taken to be the cells of ``sigma`` in order.
    sigma : array-like, optional
        The ``(n_phi, n_t1, n_t2)`` grid in sorted-angle order that the engine
        gathers from, or one ``(n_t1, n_t2)`` grid shared by all angles. Defaults
        to ``stratified_data.sigma``; ``None`` means unit sigma. Ignored when
        ``stratified_data.sigma_rows`` holds one sigma per row.

    Returns
    -------
    int
        Number of observed rows.
    """
    t1 = np.asarray(stratified_data.t1_flat)
    t2 = np.asarray(stratified_data.t2_flat)
    blocks = row_blocks(t1.size)
    rows = getattr(stratified_data, "sigma_rows", None)
    if rows is not None:
        sigma = rows  # repeated angles: one per row, nothing to gather
    elif sigma is None:
        sigma = getattr(stratified_data, "sigma", None)
    axes: tuple[np.ndarray, ...] = ()  # row values that index the sigma grid
    grids: list[np.ndarray] = []  # their sorted unique values
    if sigma is not None:
        sigma = np.asarray(sigma)
        phi = None if rows is not None else getattr(stratified_data, "phi_flat", None)
        if phi is None:
            sigma = np.broadcast_to(sigma.reshape(-1), t1.shape)
        else:
            axes = (t1, t2) if sigma.ndim == 2 else (np.asarray(phi), t1, t2)
        for axis in axes:
            grid = axis[:0]
            for block in blocks:
                grid = np.union1d(grid, axis[block])
            grids.append(grid)
    count = 0
    for block in blocks:
        observed = np.abs(t1[block] - t2[block]) > 1e-15
        if sigma is not None:
            if axes:
                cells = tuple(
                    np.searchsorted(grid, axis[block])
                    for grid, axis in zip(grids, axes, strict=True)
                )
                observed &= observed_sigma_mask(sigma[cells])
            else:
                observed &= observed_sigma_mask(sigma[block])
        count += int(np.count_nonzero(observed))
    return count


_MAX_POLISH_RESTARTS = 5


def _native_solve_usable(result: Any, loss: str) -> bool:
    """Whether a native solve may be used.

    Always under ``linear``; under a robust loss only with finite parameters, a finite native
    cost (a huge residual can make nlsq's cost infinite) and a finite sum of squared residuals.
    """
    if loss == "linear":
        return True
    cost = result.get("cost")
    if not (
        cost is not None
        and np.isfinite(cost)
        and np.all(np.isfinite(np.asarray(result["x"], dtype=np.float64)))
    ):
        return False
    # A bounded rho keeps the native cost finite while the residuals' sum of squares overflows;
    # the data cost taken on that vector later would reject the solve.
    fun = result.get("fun")
    if fun is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            return bool(np.isfinite(np.sum(np.square(np.asarray(fun, dtype=np.float64)))))
    return True


def _polish_early_stop(ls: Any, kwargs: dict, result: Any, ftol: float, log: Any) -> Any:
    """Restart from a status 2, 3 or 4 stop until a restart stops gaining.

    Those statuses stop on a small step or cost change, which a collapsed trust radius also
    produces away from a minimum (#117). A restart is kept only when it succeeded and its
    cost is lower by more than ``ftol * cost``. A kept restart that again ends on status 2, 3
    or 4 is restarted in turn, at most ``_MAX_POLISH_RESTARTS`` times in all (a single
    restart was not enough on a 1.2 M-row fit, #117). The first result is returned unchanged
    when no restart is kept. An ordinary error in a restart keeps the best result so far;
    typed optimization failures and ``MemoryError`` propagate. A solve that a kept restart
    replaces loses its ``fun`` and ``jac`` entries in place; the caller never sees it again.

    Under a non-linear ``kwargs["loss"]`` a restart with non-finite parameters or native cost
    is never kept, and a usable restart replaces a solve that is not usable.
    """
    loss = kwargs.get("loss", "linear")
    best = result
    for _ in range(_MAX_POLISH_RESTARTS):
        if best.get("status") not in (2, 3, 4):
            break
        try:
            polish = ls.least_squares(**{**kwargs, "x0": np.asarray(best["x"])})
        except (NLSQOptimizationError, MemoryError):
            raise
        except Exception as exc:
            log.warning(
                f"Polish restart failed ({type(exc).__name__}: {exc}); keeping the best solve so far"
            )
            break
        if not polish.get("success") or not _native_solve_usable(polish, loss):
            break
        if _native_solve_usable(best, loss) and not polish["cost"] < best["cost"] * (1.0 - ftol):
            break
        log.info(
            f"Polish restart lowered the cost {best['cost']:.8e} -> {polish['cost']:.8e} "
            f"(status {best['status']} stop was early)"
        )
        # The superseded solve is never returned. Its residual and Jacobian are dense
        # (rows x parameters), so release them before the next restart builds its own.
        for dense in ("fun", "jac"):
            best.pop(dense, None)
        best = polish
    return best


def fit_with_stratified_least_squares(
    stratified_data: Any,
    per_angle_scaling: bool,
    physical_param_names: list[str],
    initial_params: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    target_chunk_size: int = 100_000,
    anti_degeneracy_config: dict | None = None,
    nlsq_config_dict: dict | None = None,
    analysis_mode: AnalysisMode | None = None,
    resolved_physical: ResolvedPhysicalParameters | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit using NLSQ's least_squares() with stratified residual function.

    This method solves the double-chunking problem by using NLSQ's least_squares()
    function directly with a StratifiedResidualFunction. This gives us full control
    over chunking, ensuring angle completeness in each chunk for proper per-angle
    parameter gradients.

    Parameters
    ----------
    stratified_data : Any
        StratifiedData object with flat stratified arrays.
    per_angle_scaling : bool
        Whether per-angle parameters are enabled.
    physical_param_names : list[str]
        Names of the physical parameters.
    initial_params : np.ndarray
        Initial parameter guess.
    bounds : tuple of np.ndarray or None
        Parameter bounds ``(lower, upper)`` or ``None`` for unbounded.
    log : logging.Logger or logging.LoggerAdapter
        Logger instance.
    target_chunk_size : int, optional
        Target size for each chunk (default: 100,000 points).
    anti_degeneracy_config : dict, optional
        Config dict for the Anti-Degeneracy Defense System. When provided (with
        per-angle scaling and ``laminar_flow``), an :class:`AntiDegeneracyController`
        is instantiated; this path therefore runs L2/L3 according to the resolved
        per-angle mode (``constant`` / ``averaged`` / ``individual``).
    nlsq_config_dict : dict, optional
        NLSQ convergence config dict (``ftol``, ``xtol``, ``gtol``,
        ``max_iterations``).
    analysis_mode : AnalysisMode, optional
        Analysis mode passed through to the controller for layer gating.

    Returns
    -------
    popt : np.ndarray
        Optimized parameters (expanded back to the per-angle layout when the
        controller used a reduced parameterization).
    pcov : np.ndarray
        Parameter covariance matrix.
    info : dict
        Optimization information, including an ``anti_degeneracy`` block when
        the controller was active.

    Notes
    -----
    The L4 gradient-collapse monitor wired via the debug callback is strictly
    diagnostic (monitor-on vs monitor-off is bit-identical). L5 shear weighting
    applies to ``laminar_flow`` only.
    """
    log.info("=" * 80)
    log.info("STRATIFIED LEAST-SQUARES OPTIMIZATION")
    log.info("Using NLSQ's least_squares() with angle-stratified chunks")
    log.info("=" * 80)

    # =====================================================================
    # Anti-Degeneracy Defense System
    # =====================================================================
    is_laminar_flow = "gamma_dot_t0" in physical_param_names
    n_phi = len(np.unique(stratified_data.phi_flat))
    n_physical = len(physical_param_names)
    # Equal contrast/offset bounds hold that scaling slot. Read from the dense bounds as given,
    # before any per-angle-mode transform rewrites them.
    _dense_head_hold = (
        held_dense_head(bounds, n_phi, n_physical, resolved_physical) if per_angle_scaling else None
    )

    # Initialize anti-degeneracy controller
    ad_controller = None
    if anti_degeneracy_config is not None and per_angle_scaling and is_laminar_flow:
        phi_unique_rad = np.deg2rad(np.unique(stratified_data.phi_flat))
        ad_controller = AntiDegeneracyController.from_config(
            config_dict=anti_degeneracy_config,
            n_phi=n_phi,
            phi_angles=phi_unique_rad,
            n_physical=n_physical,
            per_angle_scaling=per_angle_scaling,
            is_laminar_flow=is_laminar_flow,
            analysis_mode=analysis_mode,
        )

        if ad_controller.is_enabled:
            from xpcsjax.optimization.nlsq.anti_degeneracy_logging import (
                log_effective_mode_from_controller,
            )

            log_effective_mode_from_controller(log, ad_controller)
            log.info("=" * 60)
            log.info("ANTI-DEGENERACY DEFENSE: Enabled for Stratified LS")
            log.info(f"  per_angle_mode: {ad_controller.per_angle_mode_actual}")
            log.info(f"  use_constant: {ad_controller.use_constant}")
            log.info(f"  use_fixed_scaling: {ad_controller.use_fixed_scaling}")
            log.info(f"  use_averaged_scaling: {ad_controller.use_averaged_scaling}")
            log.info(f"  use_shear_weighting: {ad_controller.use_shear_weighting}")
            log.info("=" * 60)

            # CONSTANT MODE: Parameter transformation is handled later
            # when computing fixed per-angle scaling from quantiles
            if ad_controller.use_fixed_scaling:
                log.info(
                    "Fixed constant mode: parameter transformation deferred to "
                    "quantile-based fixed scaling computation"
                )

            elif ad_controller.use_averaged_scaling:
                log.info(
                    "Auto averaged mode: parameter transformation deferred to "
                    "quantile-based averaged scaling computation"
                )

    # Convert stratified flat arrays into chunks
    log.info(f"Creating chunks from stratified data (target size: {target_chunk_size:,})...")
    chunked_data = create_stratified_chunks(stratified_data, target_chunk_size)
    log.info(f"Created {len(chunked_data.chunks)} chunks")

    # Start timing
    start_time = time.perf_counter()

    # Create JIT-compatible stratified residual function
    # CRITICAL UPDATE: Constant mode now uses fixed per-angle scaling
    # from quantile estimation. The parameters contain ONLY physical parameters.
    # This replaces the old approach of using mean contrast/offset.
    effective_per_angle_scaling = per_angle_scaling
    fixed_contrast = None
    fixed_offset = None

    if ad_controller is not None and ad_controller.use_fixed_scaling:
        # FIXED_CONSTANT MODE: Compute fixed per-angle scaling
        # from quantiles. Per-angle values are FIXED (not optimized).
        # Result: 7 physical params only.
        log.info("=" * 60)
        log.info("Computing fixed per-angle scaling from quantiles")
        log.info("=" * 60)

        # Get contrast/offset bounds from initial bounds
        if bounds is not None:
            contrast_bounds = (
                float(np.min(bounds[0][:n_phi])),
                float(np.max(bounds[1][:n_phi])),
            )
            offset_bounds = (
                float(np.min(bounds[0][n_phi : 2 * n_phi])),
                float(np.max(bounds[1][n_phi : 2 * n_phi])),
            )
        else:
            contrast_bounds = (0.0, 1.0)
            offset_bounds = (0.5, 1.5)

        # Compute fixed per-angle scaling from quantiles
        ad_controller.compute_fixed_per_angle_scaling(
            stratified_data=stratified_data,
            contrast_bounds=contrast_bounds,
            offset_bounds=offset_bounds,
        )

        # Get the fixed scaling values
        fixed_scaling = ad_controller.get_fixed_per_angle_scaling()
        if fixed_scaling is not None:
            fixed_contrast, fixed_offset = fixed_scaling

            # Update initial_params to contain ONLY physical parameters
            # Original format was [contrast(n_phi), offset(n_phi), physical(n_physical)]
            # New format is [physical(n_physical)]
            initial_params = initial_params[2 * n_phi :]
            log.info(f"Reduced initial parameters to physical only: {len(initial_params)} params")

            # Update bounds to contain ONLY physical parameter bounds
            if bounds is not None:
                lower, upper = bounds
                bounds = (lower[2 * n_phi :], upper[2 * n_phi :])
                log.info(f"Reduced bounds to physical only: {len(bounds[0])} params")

            # Mark that we're using fixed scaling (not per_angle_scaling from params)
            effective_per_angle_scaling = False
            log.info(
                f"Fixed per-angle scaling will be used:\n"
                f"  Contrast: mean={np.nanmean(fixed_contrast):.4f}, "
                f"range=[{np.nanmin(fixed_contrast):.4f}, {np.nanmax(fixed_contrast):.4f}]\n"
                f"  Offset: mean={np.nanmean(fixed_offset):.4f}, "
                f"range=[{np.nanmin(fixed_offset):.4f}, {np.nanmax(fixed_offset):.4f}]"
            )
        else:
            log.warning("Failed to compute fixed per-angle scaling, falling back to standard mode")
            effective_per_angle_scaling = False

    elif ad_controller is not None and ad_controller.use_averaged_scaling:
        # AUTO_AVERAGED MODE: Estimate per-angle scaling from
        # quantiles, AVERAGE to single values, then OPTIMIZE them.
        # Result: 9 params (7 physical + 1 contrast_avg + 1 offset_avg).
        log.info("=" * 60)
        log.info("Computing averaged scaling initial values")
        log.info("=" * 60)

        # Get contrast/offset bounds from initial bounds
        if bounds is not None:
            contrast_bounds = (
                float(np.min(bounds[0][:n_phi])),
                float(np.max(bounds[1][:n_phi])),
            )
            offset_bounds = (
                float(np.min(bounds[0][n_phi : 2 * n_phi])),
                float(np.max(bounds[1][n_phi : 2 * n_phi])),
            )
        else:
            contrast_bounds = (0.0, 1.0)
            offset_bounds = (0.5, 1.5)

        # Compute per-angle scaling from quantiles for initial estimates
        ad_controller.compute_fixed_per_angle_scaling(
            stratified_data=stratified_data,
            contrast_bounds=contrast_bounds,
            offset_bounds=offset_bounds,
        )

        # Get per-angle estimates and AVERAGE them for optimization start
        fixed_scaling = ad_controller.get_fixed_per_angle_scaling()
        if fixed_scaling is not None:
            contrast_per_angle, offset_per_angle = fixed_scaling
            avg_contrast = float(np.nanmean(contrast_per_angle))
            avg_offset = float(np.nanmean(offset_per_angle))

            # Build 9-param initial_params: [contrast_avg, offset_avg, physical(7)]
            physical_params_init = initial_params[2 * n_phi :]
            initial_params = np.concatenate([[avg_contrast, avg_offset], physical_params_init])
            log.info(
                f"Averaged initial parameters: {len(initial_params)} params "
                f"(contrast={avg_contrast:.4f}, offset={avg_offset:.4f})"
            )

            # Update bounds: [contrast_bounds, offset_bounds, physical_bounds]
            if bounds is not None:
                lower, upper = bounds
                bounds = (
                    np.concatenate([[contrast_bounds[0], offset_bounds[0]], lower[2 * n_phi :]]),
                    np.concatenate([[contrast_bounds[1], offset_bounds[1]], upper[2 * n_phi :]]),
                )
                log.info(f"Updated bounds for averaged mode: {len(bounds[0])} params")

            # Scalar contrast/offset will be OPTIMIZED (not fixed)
            # per_angle_scaling=False + no fixed arrays -> residual mode 3
            effective_per_angle_scaling = False
            # Do NOT set fixed_contrast/fixed_offset -- they are optimized
            log.info(
                f"Averaged scaling will be OPTIMIZED (not fixed):\n"
                f"  Initial contrast: {avg_contrast:.4f} "
                f"(from per-angle range [{np.nanmin(contrast_per_angle):.4f}, "
                f"{np.nanmax(contrast_per_angle):.4f}])\n"
                f"  Initial offset: {avg_offset:.4f} "
                f"(from per-angle range [{np.nanmin(offset_per_angle):.4f}, "
                f"{np.nanmax(offset_per_angle):.4f}])"
            )
        else:
            log.warning(
                "Failed to compute per-angle scaling estimates, "
                "falling back to mean of initial per-angle values"
            )
            # Fallback: average the initial per-angle values (NaN-safe)
            avg_contrast = float(np.nanmean(initial_params[:n_phi]))
            avg_offset = float(np.nanmean(initial_params[n_phi : 2 * n_phi]))
            physical_params_init = initial_params[2 * n_phi :]
            initial_params = np.concatenate([[avg_contrast, avg_offset], physical_params_init])
            if bounds is not None:
                lower, upper = bounds
                bounds = (
                    np.concatenate([[contrast_bounds[0], offset_bounds[0]], lower[2 * n_phi :]]),
                    np.concatenate([[contrast_bounds[1], offset_bounds[1]], upper[2 * n_phi :]]),
                )
            effective_per_angle_scaling = False

    # =====================================================================
    # Fixed/active physical parameters: strip the fixed physical slots out
    # of the optimizer-facing vector/bounds. Physical params are ALWAYS the
    # trailing ``n_physical`` slice of ``initial_params`` regardless of
    # scaling mode (individual: [contrast, offset, physical]; averaged:
    # [contrast_avg, offset_avg, physical]; constant: [physical] alone) --
    # confirmed by tracing all three branches above, so a single tail-strip
    # applied AFTER the scaling-mode transform resolves is correct for
    # every mode. ``resolved_physical=None`` (or an all-free mask) is a
    # complete no-op.
    _phys_free_mask: np.ndarray | None = None
    _fixed_physical_full: np.ndarray | None = None

    # Held scaling slots (equal bounds), per resolved per-angle mode:
    #   individual -> strip the slot from the optimizer vector (like a held physical slot);
    #   averaged   -> the shared pair is held only if every angle holds it at one value;
    #   constant   -> the frozen quantile value is overwritten (no vector change).
    _head_free_mask: np.ndarray | None = None  # over the head slots of the optimizer vector
    _head_values: np.ndarray | None = None
    _constant_hold: tuple[np.ndarray, np.ndarray] | None = None
    if _dense_head_hold is not None:
        _held, _held_values = _dense_head_hold
        if effective_per_angle_scaling:
            _head_free_mask, _head_values = ~_held, _held_values
        elif ad_controller is not None and ad_controller.use_fixed_scaling:
            if fixed_contrast is not None and fixed_offset is not None:
                fixed_contrast = np.where(_held[:n_phi], _held_values[:n_phi], fixed_contrast)
                fixed_offset = np.where(_held[n_phi:], _held_values[n_phi:], fixed_offset)
                _constant_hold = (fixed_contrast, fixed_offset)
        elif ad_controller is not None and ad_controller.use_averaged_scaling:
            _head_free_mask, _head_values = shared_head_hold(_held, _held_values, n_phi)
            _head_values = np.where(_head_free_mask, 0.0, _head_values)
    if _head_free_mask is not None and _head_values is not None:
        initial_params = np.array(initial_params, dtype=np.float64)
        _n_stripped_head = int((~_head_free_mask).sum())
        initial_params[: _head_free_mask.size][~_head_free_mask] = _head_values[~_head_free_mask]
    else:
        _n_stripped_head = 0
    # Full-length pre-strip initial vector, saved for post-solve diagnostics
    # (`initial_cost`/`params_changed`) that must compare against a
    # same-shape vector -- comparing the stripped and later-restored popt
    # directly would be a shape mismatch.
    _initial_params_full = initial_params
    if (
        resolved_physical is not None and not resolved_physical.free_mask.all()
    ) or _n_stripped_head:
        _phys_free_mask = (
            resolved_physical.free_mask
            if resolved_physical is not None
            else np.ones(n_physical, dtype=bool)
        )
        _fixed_physical_full = (
            resolved_physical.values_full
            if resolved_physical is not None
            else np.asarray(initial_params[-n_physical:], dtype=np.float64)
        )
        _head_keep = (
            np.ones(len(initial_params) - n_physical, dtype=bool)
            if _head_free_mask is None
            else _head_free_mask
        )
        phys_slice = initial_params[-n_physical:]
        initial_params = np.concatenate(
            [
                strip_by_mask(initial_params[:-n_physical], _head_keep),
                strip_by_mask(phys_slice, _phys_free_mask),
            ]
        )
        if bounds is not None:
            lower, upper = bounds
            bounds = (
                np.concatenate(
                    [
                        strip_by_mask(lower[:-n_physical], _head_keep),
                        strip_by_mask(lower[-n_physical:], _phys_free_mask),
                    ]
                ),
                np.concatenate(
                    [
                        strip_by_mask(upper[:-n_physical], _head_keep),
                        strip_by_mask(upper[-n_physical:], _phys_free_mask),
                    ]
                ),
            )
        log.info(
            f"Fixed physical parameters active: {n_physical - int(_phys_free_mask.sum())} "
            f"of {n_physical} physical params fixed; "
            f"{_n_stripped_head} held scaling slot(s) stripped; optimizer vector reduced to "
            f"{len(initial_params)} params"
        )

    log.info("Creating JIT-compatible stratified residual function...")
    residual_fn = StratifiedResidualFunctionJIT(
        stratified_data=chunked_data,  # Use chunked_data with .chunks attribute
        per_angle_scaling=effective_per_angle_scaling,
        physical_param_names=physical_param_names,
        logger=log,  # type: ignore[arg-type]
        fixed_contrast_per_angle=fixed_contrast,
        fixed_offset_per_angle=fixed_offset,
    )

    # Validate chunk structure
    log.info("Validating chunk structure...")
    residual_fn.validate_chunk_structure()

    # Log diagnostics
    residual_fn.log_diagnostics()

    # Solver-facing residual: when fixed physical parameters are active, the
    # optimizer only sees the reduced (free-only) vector. This wrapper
    # restores the full physical tail via `restore_by_mask_jax` (JAX
    # ``.at[].set()`` -- safe under NLSQ's internal jacfwd trace of `fun`)
    # before delegating to the original `residual_fn` instance. When no
    # physical parameters are fixed this is exactly `residual_fn` itself, so
    # every call site below is byte-identical to the pre-fix behavior.
    _solver_residual_fn: Callable[[Any], Any]
    if _phys_free_mask is not None:
        assert _fixed_physical_full is not None
        _n_phys_free = int(_phys_free_mask.sum())
        _base_residual_fn = residual_fn
        _fixed_physical_tail = _fixed_physical_full

        def _solver_residual_fn(free_params: Any) -> Any:
            n_prefix = free_params.shape[0] - _n_phys_free
            full_physical = restore_by_mask_jax(
                free_params[n_prefix:], _fixed_physical_tail, _phys_free_mask
            )
            head = free_params[:n_prefix]
            if _head_free_mask is not None and _head_values is not None:
                head = restore_by_mask_jax(head, _head_values, _head_free_mask)
            full_params = jnp.concatenate([head, full_physical])
            return _base_residual_fn(full_params)
    else:
        _solver_residual_fn = residual_fn

    # Gradient sanity check (CRITICAL)
    # Verify that gradients are non-zero before starting optimization
    # This catches parameter initialization issues early
    log.info("=" * 80)
    log.info("GRADIENT SANITY CHECK")
    log.info("=" * 80)

    try:
        # Compute residuals at initial parameters
        residuals_0 = _solver_residual_fn(initial_params)
        log.info(
            f"Initial residuals: shape={residuals_0.shape}, "
            f"min={float(np.min(residuals_0)):.6e}, "
            f"max={float(np.max(residuals_0)):.6e}, "
            f"mean={float(np.mean(residuals_0)):.6e}"
        )

        # Perturb the first physical parameter (D0) by 1%.
        # BUG-5: In averaged mode, effective_per_angle_scaling=False but
        # params = [contrast_avg, offset_avg, D0, ...], so D0 is at index 2.
        # In individual mode, D0 is at index 2*n_phi. In constant, D0
        # is at index 0 (no scaling params in vector).
        # Discriminate on the controller state, NOT on len(initial_params): a
        # constant vector is physical-only and also has length > 2, so the
        # length test alone would mis-pick phys_idx=2 (a scaling slot) for it.
        if effective_per_angle_scaling:
            phys_idx = 2 * residual_fn.n_phi  # individual: [c_0..,o_0.., physics]
        elif ad_controller is not None and ad_controller.use_fixed_scaling:
            phys_idx = 0  # constant: physical-only vector, no scaling head
        elif len(initial_params) > 2:
            phys_idx = 2  # averaged: [contrast_avg, offset_avg, D0, ...]
        else:
            phys_idx = 0  # constant: [D0, alpha, ...]
        # Clamp: a fixed physical parameter can shrink the vector below the
        # nominal phys_idx computed above (e.g. all-physical-fixed constant
        # mode leaves an empty optimizer vector on that branch).
        phys_idx = max(min(phys_idx - _n_stripped_head, len(initial_params) - 1), 0)
        params_test = np.array(initial_params, copy=True)
        params_test[phys_idx] *= 1.01  # 1% perturbation
        residuals_1 = _solver_residual_fn(params_test)

        # Estimate gradient magnitude
        gradient_estimate = float(np.abs(np.sum(residuals_1 - residuals_0)))
        log.info(
            f"Gradient estimate (1% perturbation of param[{phys_idx}]): {gradient_estimate:.6e}"
        )

        if gradient_estimate < 1e-10:
            # D0 alone can be insensitive at a legal start (e.g. every contrast on
            # its 0.0 lower bound). Only a start where NO parameter moves the
            # residuals is unfittable, so probe the rest before failing.
            for idx in range(len(initial_params)):
                params_test = np.array(initial_params, copy=True)
                params_test[idx] = params_test[idx] * 1.01 + 1e-6
                gradient_estimate = float(
                    np.abs(np.sum(_solver_residual_fn(params_test) - residuals_0))
                )
                if gradient_estimate >= 1e-10:
                    log.info(f"Gradient found via param[{idx}]: {gradient_estimate:.6e}")
                    break

        # Check if gradient is suspiciously small
        if gradient_estimate < 1e-10:
            log.error("=" * 80)
            log.error("GRADIENT SANITY CHECK FAILED")
            log.error("=" * 80)
            log.error(f"Gradient estimate: {gradient_estimate:.6e} (expected > 1e-10)")
            log.error("This indicates:")
            log.error("  - Parameter initialization issue (likely wrong parameter count)")
            log.error("  - Residual function not sensitive to parameter changes")
            log.error("  - Optimization will fail with 0 iterations")
            log.error("")
            log.error("Diagnostic information:")
            log.error(f"  Initial parameters count: {len(initial_params)}")
            if effective_per_angle_scaling:
                expected_count = len(physical_param_names) + 2 * residual_fn.n_phi
                log.error(
                    f"  Expected for per-angle scaling: {len(physical_param_names)} physical + 2*{residual_fn.n_phi} scaling = {expected_count}"
                )
            elif ad_controller is not None and ad_controller.use_fixed_scaling:
                # constant freezes scaling out of the optimizer vector.
                expected_count = len(physical_param_names)
                log.error(
                    f"  Expected for constant scaling: {len(physical_param_names)} physical + 0 scaling = {expected_count}"
                )
            else:
                expected_count = len(physical_param_names) + 2
                log.error(
                    f"  Expected for averaged scaling: {len(physical_param_names)} physical + 2 scaling = {expected_count}"
                )
            log.error(
                f"  Residual function expects: per_angle_scaling={effective_per_angle_scaling}, n_phi={residual_fn.n_phi}"
            )
            log.error("=" * 80)
            raise ValueError(
                f"Gradient sanity check FAILED: gradient ~{gradient_estimate:.2e} "
                f"(expected > 1e-10). Optimization cannot proceed with zero gradients."
            )

        log.info(f"Gradient sanity check passed (gradient magnitude: {gradient_estimate:.6e})")

    except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
        if "Gradient sanity check FAILED" in str(e):
            raise  # Re-raise our custom error
        log.warning(f"Gradient sanity check encountered error: {e}")
        log.warning("Proceeding with optimization, but this may fail")

    log.info("=" * 80)

    # Prepare for optimization
    log.info("Starting NLSQ least_squares() optimization...")
    log.info(f"  Initial parameters: {len(initial_params)} parameters")
    log.info(f"  Bounds: {'provided' if bounds is not None else 'unbounded'}")
    log.info(f"  Residual chunks: {residual_fn.n_chunks}")
    log.info(f"  Real data points: {residual_fn.n_real_points:,}")

    # Call NLSQ's least_squares() - NO xdata/ydata needed!
    # Data is encapsulated in residual_fn
    optimization_start = time.perf_counter()

    # Extract convergence tolerances from NLSQConfig (BUG-14 fix)
    cfg = nlsq_config_dict or {}
    opt_ftol = safe_float(cfg.get("ftol", cfg.get("tolerance")), 1e-8)
    opt_xtol = safe_float(cfg.get("xtol"), 1e-8)
    opt_gtol = safe_float(cfg.get("gtol"), 1e-8)
    opt_max_nfev = safe_int(cfg.get("max_iterations"), 1000)
    # Every solve below minimizes this loss (f_scale 1); an absent setting is soft_l1.
    loss = resolve_loss_name(cfg.get("loss"))

    ls = LeastSquares(enable_stability=True, enable_diagnostics=True)

    from xpcsjax.optimization.nlsq.gradient_monitor import _get_debug_curvefit_callback

    _ls_kwargs: dict = dict(
        fun=_solver_residual_fn,
        x0=initial_params,
        jac=None,  # Use JAX autodiff for Jacobian
        # NLSQ's least_squares has no bounds=None: unbounded is explicit infinities.
        bounds=bounds
        if bounds is not None
        else (np.full(len(initial_params), -np.inf), np.full(len(initial_params), np.inf)),
        method="trf",  # Trust Region Reflective
        loss=loss,
        ftol=opt_ftol,
        xtol=opt_xtol,
        gtol=opt_gtol,
        max_nfev=opt_max_nfev,
        verbose=0,
    )
    _dbg_cb = _get_debug_curvefit_callback()
    if _dbg_cb is not None and "callback" not in _ls_kwargs:
        _ls_kwargs["callback"] = _dbg_cb

    result = ls.least_squares(**_ls_kwargs)

    result = _polish_early_stop(ls, _ls_kwargs, result, opt_ftol, log)
    _solve_usable = _native_solve_usable(result, loss)

    optimization_time = time.perf_counter() - optimization_start
    log.info(f"Optimization completed in {optimization_time:.2f}s")

    # Extract results from NLSQ result object
    popt = np.array(result["x"], dtype=np.float64)  # owned copy: the solver array can be read-only

    # CRITICAL: Enforce parameter bounds (post-optimization clipping)
    log.info(
        f"POST-OPTIMIZATION BOUNDS CHECK: bounds={'provided' if bounds is not None else 'None'}, popt shape={popt.shape}"
    )
    if bounds is not None:
        lower_bounds, upper_bounds = bounds
        bounds_violated = False

        log.info(
            f"Debug: lower_bounds type={type(lower_bounds)}, shape={getattr(lower_bounds, 'shape', 'N/A')}"
        )
        log.info(
            f"Debug: First 3 lower bounds: {lower_bounds[:3] if hasattr(lower_bounds, '__getitem__') else 'N/A'}"
        )
        log.info(
            f"Debug: Last 3 lower bounds: {lower_bounds[-3:] if hasattr(lower_bounds, '__getitem__') else 'N/A'}"
        )
        log.info(f"Debug: First 3 popt: {popt[:3]}")
        log.info(f"Debug: Last 3 popt: {popt[-3:]}")

        for i in range(len(popt)):
            original_value = popt[i]

            if original_value < lower_bounds[i] or original_value > upper_bounds[i]:
                popt[i] = np.clip(popt[i], lower_bounds[i], upper_bounds[i])
                bounds_violated = True

                # BUG-6: Use effective_per_angle_scaling (post anti-degeneracy)
                # not per_angle_scaling (original config), to match actual param layout.
                # When fixed physical params are active, `popt`/`bounds` here are
                # still in the reduced (free-only) physical space -- use the
                # free-only name list so the log label matches the actual index.
                _bounds_log_physical_names = (
                    [
                        name
                        for name, free in zip(physical_param_names, _phys_free_mask, strict=True)
                        if free
                    ]
                    if _phys_free_mask is not None
                    else physical_param_names
                )
                if effective_per_angle_scaling:
                    n_angles = residual_fn.n_phi
                    n_scaling = 2 * n_angles
                    # Held head slots are not in the vector: map back to the full head index.
                    _kept_head = (
                        np.flatnonzero(_head_free_mask)
                        if _head_free_mask is not None
                        else np.arange(n_scaling)
                    )
                    if i < _kept_head.size:
                        full_i = int(_kept_head[i])
                        param_name = (
                            f"contrast_angle_{full_i}"
                            if full_i < n_angles
                            else f"offset_angle_{full_i - n_angles}"
                        )
                    else:
                        param_idx = i - _kept_head.size
                        param_name = (
                            _bounds_log_physical_names[param_idx]
                            if param_idx < len(_bounds_log_physical_names)
                            else f"param_{i}"
                        )
                else:
                    param_name = (
                        _bounds_log_physical_names[i]
                        if i < len(_bounds_log_physical_names)
                        else f"param_{i}"
                    )

                log.warning(
                    f"Parameter '{param_name}' violated bounds: "
                    f"{original_value:.6e} not in [{lower_bounds[i]:.6e}, {upper_bounds[i]:.6e}]"
                )
                log.warning(f"    Clipped to: {popt[i]:.6e} (bounds enforced)")

        if bounds_violated:
            log.warning("=" * 80)
            log.warning("BOUNDS VIOLATION DETECTED")
            log.warning("=" * 80)
            log.warning("One or more parameters violated physical bounds.")
            log.warning("Parameters have been clipped to valid ranges.")
            log.warning("This may indicate:")
            log.warning("  - Poor initial conditions (check config initial_parameters.values)")
            log.warning("  - Insufficient constraints (consider constrained optimizer)")
            log.warning("  - Optimizer exploring unphysical parameter space")
            log.warning("=" * 80)

    # =====================================================================
    # Gated L2/L3 numeric execution (Phase 3 step 11 — laminar mirror).
    # =====================================================================
    # Default OFF: the single ``least_squares`` solve above IS the result and the
    # honest ``hierarchical_active`` / ``regularization_active`` markers stay False
    # (byte-identical to the pre-Phase-3 path — the rtol=1e-10 homodyne-equivalence
    # oracle is preserved). When ``execute_layers`` is True AND L2 is applicable
    # (individual, i.e. the controller built a HierarchicalOptimizer and
    # the mode is not a constant-like one), the controller's OWN layout-aware
    # ``.hierarchical`` (+ ``.regularizer`` for L3) refines/escapes from the
    # baseline; the candidate is kept only under the keep-better guard (data-only
    # SSR no worse than baseline by more than ``tol``). Penalty rows shape the
    # optimizer search only — chi^2 below is recomputed from the data-only
    # residual, so the objective is never contaminated. Mirrors the heterodyne
    # stratified-LS path (heterodyne_stratified_ls.py).
    _lam_hier_active = False
    _lam_reg_active = False
    _lam_cov_placeholder = False
    _lam_exec_status = "off"
    _lam_layer_outcome: dict[str, Any] | None = None
    if ad_controller is not None and ad_controller.is_enabled and ad_controller.execute_layers:
        _keep_tol = 1e-3
        # The configured loss's cost over the data rows (plain SSR under ``linear``).
        # An unusable solve (never under ``linear``) ranks last: any eligible candidate replaces it.
        # Under a robust loss the incumbent follows data_cost's rules, like the challenger below.
        ssr_baseline = (
            np.inf
            if not _solve_usable
            else host_cost(_solver_residual_fn(popt), loss)
            if loss == "linear"
            else data_cost(popt, None, lambda p: np.asarray(_solver_residual_fn(p)), loss)
        )
        _reg_mode = str(getattr(ad_controller.config, "regularization_mode", "none"))
        _l3_active = (_reg_mode != "none") and (ad_controller.regularizer is not None)
        _l2_applicable = (
            ad_controller.l2_applicable
            and bounds is not None  # HierarchicalOptimizer.fit requires finite bounds
        )
        if _n_stripped_head and (_l2_applicable or _l3_active):
            # L2 alternates over the full per-angle head and L3 penalises it; a held slot is not
            # in the vector they would address. Keep the baseline solve and say so.
            _l2_applicable = False
            _l3_active = False
            _lam_exec_status = "skipped_held_scaling"
            log.warning(
                "execute_layers: laminar L2/L3 skipped because %d scaling slot(s) are held; "
                "keeping the baseline solve.",
                _n_stripped_head,
            )
        if _l2_applicable:
            try:
                _reg = ad_controller.regularizer if _l3_active else None

                def _lam_loss_jax(p: jnp.ndarray) -> jnp.ndarray:
                    r = jnp.asarray(_solver_residual_fn(p))
                    ssr = jnp.sum(r**2) if loss == "linear" else robust_cost(r, loss)
                    if _reg is not None:
                        nd = r.shape[0]
                        ssr = ssr + _reg.compute_regularization_jax(p, ssr / nd, nd)
                    return ssr

                # JIT both so HierarchicalOptimizer's many inner evals do not
                # re-trace the (large) stratified residual graph eagerly.
                _lam_loss_jit = jax.jit(_lam_loss_jax)
                _lam_vag = jax.jit(jax.value_and_grad(_lam_loss_jax))

                def _lam_loss(pn: np.ndarray) -> float:
                    return float(_lam_loss_jit(jnp.asarray(pn)))

                def _lam_grad(pn: np.ndarray) -> np.ndarray:
                    _v, g = _lam_vag(jnp.asarray(pn))
                    return np.asarray(g, dtype=np.float64)

                _outer_cb = None
                if ad_controller.use_shear_weighting:
                    # L5 shear-weight update at each outer iteration (laminar-only).
                    def _outer_cb(cur: np.ndarray, it: int) -> None:
                        ad_controller.update_shear_phi0(cur, it)

                # Narrowing: guaranteed by ``_l2_applicable`` above.
                assert ad_controller.hierarchical is not None
                assert bounds is not None
                _hres = ad_controller.hierarchical.fit(
                    loss_fn=_lam_loss,
                    grad_fn=_lam_grad,
                    p0=np.asarray(popt, dtype=np.float64),  # refine/escape from baseline
                    bounds=bounds,
                    outer_iteration_callback=_outer_cb,
                )
                _cand = np.asarray(_hres.x, dtype=np.float64)
                if bounds is not None:
                    _cand = np.clip(_cand, bounds[0], bounds[1])
                _cand_ssr = layer_candidate_cost(
                    host_cost(_solver_residual_fn(_cand), loss)
                    if loss == "linear"
                    else data_cost(  # chi^2 overflow: inf
                        _cand, None, lambda p: np.asarray(_solver_residual_fn(p)), loss
                    ),
                    _hres.x,
                    getattr(_hres, "fun", None),
                    loss,
                )
                if keeps_candidate(_cand_ssr, ssr_baseline, _keep_tol, loss):
                    popt = _cand
                    _lam_hier_active = True
                    _lam_reg_active = bool(_l3_active)
                    _lam_cov_placeholder = True
                    _lam_layer_outcome = {
                        "kind": "L2_hierarchical",
                        "n_outer": int(_hres.n_outer_iterations),
                        "success": bool(_hres.success),
                    }
                    _lam_exec_status = "executed" if _hres.success else "executed_not_converged"
                    log.info(
                        "execute_layers: laminar L2 ACCEPTED (SSR %.6e <= baseline %.6e "
                        "* (1 + %.0e), converged=%s, n_outer=%d).",
                        _cand_ssr,
                        ssr_baseline,
                        _keep_tol,
                        bool(_hres.success),
                        int(_hres.n_outer_iterations),
                    )
                else:
                    _lam_exec_status = "attempted_but_rejected"
                    log.warning(
                        "execute_layers: laminar L2 REJECTED (SSR %.6e > baseline %.6e "
                        "* (1 + %.0e)); keeping baseline.",
                        _cand_ssr,
                        ssr_baseline,
                        _keep_tol,
                    )
            except Exception as _exc:  # best-effort: a layer failure must never break the fit
                _lam_exec_status = "attempted_but_rejected"
                log.warning(
                    "execute_layers: laminar L2 raised (%s: %s); keeping baseline.",
                    type(_exc).__name__,
                    _exc,
                )
        elif _l3_active:
            # Constant-like modes (fixed / averaged): the reduced scaling has no
            # per-angle DoF for L2 alternation and L3 group-variance is degenerate;
            # flag it honestly without a wasteful re-solve (objective unchanged).
            _lam_reg_active = True
            _lam_exec_status = "executed"
        elif _lam_exec_status == "off":
            _lam_exec_status = "no_layers_configured"

    # Compute final residuals first (needed for both cost and covariance scaling)
    final_residuals = _solver_residual_fn(popt)
    final_cost = float(np.sum(final_residuals**2))
    n_params = len(popt)

    # Effective parameter count for DOF in s^2 computation.
    if (
        ad_controller is not None
        and ad_controller.is_enabled
        and ad_controller.use_averaged_scaling
    ):
        # A fixed physical parameter does not consume a degree of freedom --
        # use the free physical count when masking is active (matches the
        # `else` branch below, which already reflects this via `len(popt)`).
        _n_physical_dof = int(_phys_free_mask.sum()) if _phys_free_mask is not None else n_physical
        # The averaged DOF counts the expanded per-angle model, so a held shared slot
        # removes one parameter per angle.
        n_params_effective = 2 * n_phi + _n_physical_dof - n_phi * _n_stripped_head
    else:
        n_params_effective = n_params

    # Compute covariance matrix from Jacobian.
    #
    # ONE rule, shared with every heterodyne path (covariance.py): a covariance
    # is real only when finite everywhere with a strictly positive diagonal;
    # anything else (accepted-L2 popt with no Gauss-Newton solve, singular
    # JᵀJ — no pseudo-inverse: pinv reports the unidentified null-space
    # directions as EXACTLY 0.0 variance — or a parameter-space mismatch) is
    # all-NaN + ``info["covariance_is_placeholder"] = True``, which the wrapper
    # honours as NaN uncertainties. The check runs on the REDUCED solver
    # covariance, before the fixed-slot / scaling-mode expansion below injects
    # its structural zero rows.
    _cov_is_placeholder = False
    # Observations only: the engine zero-masks every other row (covariance.py
    # module docstring), so it carries no DOF.
    n_observed = _n_contributing_rows(stratified_data, chunked_data.sigma)
    if _lam_cov_placeholder:
        # Accepted L2 hierarchical branch: the alternating solve produces no
        # Gauss-Newton covariance and the baseline ``result["pcov"]`` is stale
        # (popt moved).
        pcov = np.full((len(popt), len(popt)), np.nan)
        _cov_is_placeholder = True
        log.warning(
            "No covariance on the accepted execute_layers L2 branch; reporting "
            "NaN uncertainties (covariance_is_placeholder=True)."
        )
    elif not _solve_usable:
        # The solve is a failed result (non-finite native cost): no estimator applies to it.
        pcov = np.full((len(popt), len(popt)), np.nan)
        _cov_is_placeholder = True
        log.warning(
            "Non-finite native solve under loss=%r; reporting NaN uncertainties "
            "(covariance_is_placeholder=True).",
            loss,
        )
    elif n_observed <= n_params_effective:
        pcov = np.full((len(popt), len(popt)), np.nan)
        _cov_is_placeholder = True
        log.warning(
            "No observed degrees of freedom (%d observed rows, %d parameters); "
            "reporting NaN uncertainties (covariance_is_placeholder=True).",
            n_observed,
            n_params_effective,
        )
    elif "pcov" in result and result["pcov"] is not None:
        pcov, _, _cov_is_placeholder = finalize_covariance(np.asarray(result["pcov"]), len(popt))
        log.info("Using covariance matrix from NLSQ result")
    else:
        log.info("Computing covariance matrix from Jacobian...")

        # Jacobian space consistency check
        if hasattr(residual_fn, "n_params") and residual_fn.n_params != len(popt):
            log.warning(
                f"Parameter space mismatch: residual_fn expects {residual_fn.n_params} "
                f"params but popt has {len(popt)}. Skipping Jacobian-based covariance."
            )
            pcov = np.full((len(popt), len(popt)), np.nan)
            _cov_is_placeholder = True
        else:
            # Column-blocked (not jax.jacfwd directly): >=1M points x tens of
            # params otherwise spikes the live tangent width to n_params,
            # a several-GB post-solve memory peak (see covariance.py's
            # _chunked_jacfwd_dense docstring; ULP-identical to jax.jacfwd).
            from xpcsjax.optimization.nlsq.covariance import (
                _chunked_jacfwd_dense,
            )

            J = _chunked_jacfwd_dense(_solver_residual_fn, popt)
            try:
                # The solver minimized ``loss``, so the matching estimator is
                # ``cost/(n_real - p_eff) · (J_sᵀJ_s)⁻¹`` on the robust-scaled
                # residual/Jacobian (plain SSR/(n - p) · (JᵀJ)⁻¹ for ``linear``).
                pcov = gauss_newton_covariance(
                    np.asarray(final_residuals),
                    J,
                    n_valid=n_observed,
                    n_params=int(n_params_effective),
                    loss=loss,
                )
            except (np.linalg.LinAlgError, ValueError) as _exc:
                log.warning(
                    "Gauss-Newton covariance unavailable (%s); reporting NaN "
                    "uncertainties (covariance_is_placeholder=True).",
                    _exc,
                )
                pcov = np.full((len(popt), len(popt)), np.nan)
                _cov_is_placeholder = True
            del J

        log.info(
            f"Covariance scaling: s^2={final_cost / (n_observed - n_params_effective):.6e} "
            f"(n_observed={n_observed}, n_params_effective={n_params_effective})"
        )

    # Restore fixed physical parameters into the full-length popt/pcov BEFORE
    # any of the downstream scaling-mode expansion/diagnostic code (which
    # assumes ``len(popt)`` spans the full ``n_physical`` physical block).
    # Fixed slots get a zero row/column in pcov (exact-zero uncertainty
    # invariant), not an approximated small variance.
    if _phys_free_mask is not None:
        assert _fixed_physical_full is not None
        n_prefix = len(popt) - int(_phys_free_mask.sum())
        full_physical = restore_by_mask_numpy(
            popt[n_prefix:], _fixed_physical_full, _phys_free_mask
        )
        _head_popt = popt[:n_prefix]
        _head_free_idx = list(range(n_prefix))
        if _head_free_mask is not None and _head_values is not None:
            # Held scaling slots come back at their held value, with zero covariance.
            _head_popt = restore_by_mask_numpy(_head_popt, _head_values, _head_free_mask)
            _head_free_idx = [i for i, free in enumerate(_head_free_mask) if free]
        n_head_full = len(_head_popt)
        popt = np.concatenate([_head_popt, full_physical])
        if pcov is not None:
            n_full = n_head_full + n_physical
            full_cov = np.zeros((n_full, n_full))
            free_idx = _head_free_idx + [
                n_head_full + i for i, free in enumerate(_phys_free_mask) if free
            ]
            full_cov[np.ix_(free_idx, free_idx)] = pcov
            pcov = full_cov

    # Extract convergence information
    success = result.get("success", False)
    message = result.get("message", "Optimization completed")
    if not _solve_usable:
        # Validated where the solve was produced: nlsq can flag success on a solve whose cost
        # overflowed. Only an accepted execute_layers candidate (below) can supersede it.
        success = False
        message = (
            f"Non-finite native solve under loss={loss!r} (cost={result.get('cost')}); "
            "the result is not usable"
        )
    nfev = result.get("nfev", 0)
    nit = result.get("nit", 0)
    # R2a (status-grading parity): expose the SciPy/NLSQ termination code + reason
    # so the wrapper can grade a max_nfev-limited good-chi^2 solve as ``max_iter``
    # rather than a blanket ``failed`` (the heterodyne path already threads this).
    # An unusable native solve keeps no status, so it cannot be graded ``max_iter``.
    status = result.get("status") if (_solve_usable or _lam_layer_outcome is not None) else None
    # When an execute_layers candidate replaced popt, the reported outcome must
    # describe the LAYER that produced it, not the stale baseline solve.
    if _lam_layer_outcome is not None:
        success = bool(_lam_layer_outcome["success"])
        nit = int(_lam_layer_outcome["n_outer"])
        message = (
            f"{_lam_layer_outcome['kind']} accepted by keep-better guard "
            f"(converged={_lam_layer_outcome['success']})"
        )

    # Determine if optimization actually improved. Compare against the
    # full-length `_initial_params_full` (saved before the physical strip),
    # not the reduced `initial_params` -- `popt` was restored to full
    # length above, so comparing it to the still-reduced `initial_params`
    # would be a shape mismatch.
    initial_residuals = residual_fn(_initial_params_full)
    initial_cost = float(np.sum(initial_residuals**2))
    # ``initial_cost`` / ``final_cost`` stay plain SSR; the progress check compares the
    # solved objective on both sides (the same numbers under ``linear``).
    if loss == "linear":
        _progress_initial, _progress_final = initial_cost, final_cost
    else:
        _progress_initial = host_cost(initial_residuals, loss)
        _progress_final = host_cost(final_residuals, loss)
        # data_cost's rules: finite parameters, residual, cost and chi^2 (no overflow)
        if not np.isfinite(data_cost(popt, None, lambda _p: np.asarray(final_residuals), loss)):
            success = False
            message = f"Non-finite parameters or cost at the solution under loss={loss!r}"
    cost_reduction = (
        (_progress_initial - _progress_final) / _progress_initial if _progress_initial > 0 else 0
    )
    params_changed = not np.allclose(popt, _initial_params_full, rtol=1e-8)

    # Log results
    log.info("=" * 80)
    log.info("OPTIMIZATION RESULTS")
    log.info(f"  Status: {'SUCCESS' if success else 'FAILED'}")
    log.info(f"  Message: {message}")
    log.info(f"  Function evaluations: {nfev}")
    log.info(f"  Iterations: {nit}")
    log.info(f"  Initial cost: {initial_cost:.6e}")
    log.info(f"  Final cost: {final_cost:.6e}")
    log.info(f"  Cost reduction: {cost_reduction * 100:+.2f}%")
    log.info(f"  Parameters changed: {params_changed}")
    log.info(f"  Total time: {time.perf_counter() - start_time:.2f}s")
    log.info("=" * 80)

    # Check for optimization failure
    if not params_changed and cost_reduction < 0.001:
        log.warning(
            "Optimization may have failed: parameters unchanged and cost unchanged\n"
            f"  Cost reduction: {cost_reduction * 100:.2f}%\n"
            "This may indicate a problem with gradient computation"
        )
    elif cost_reduction < 0.01:
        log.debug(
            f"Cost reduction < 1% ({cost_reduction * 100:.2f}%): "
            "initial parameters may already be near-optimal"
        )

    # =====================================================================
    # Anti-Degeneracy: Inverse Transformation
    # =====================================================================
    anti_degeneracy_info: dict[str, Any] = {}
    if ad_controller is not None and ad_controller.is_enabled:
        if ad_controller.use_fixed_scaling:
            if ad_controller.has_fixed_per_angle_scaling():
                fixed_scaling = ad_controller.get_fixed_per_angle_scaling()
                assert fixed_scaling is not None
                fixed_contrast, fixed_offset = fixed_scaling
                if _constant_hold is not None:  # held slots keep their held value
                    fixed_contrast, fixed_offset = _constant_hold

                log.info(
                    f"Expanding parameters from constant mode:\n"
                    f"  Physical params: {len(popt)}\n"
                    f"  Fixed contrast: mean={np.nanmean(fixed_contrast):.4f}\n"
                    f"  Fixed offset: mean={np.nanmean(fixed_offset):.4f}\n"
                    f"  Expanded: {2 * n_phi + n_physical}"
                )

                popt_expanded = np.concatenate(
                    [
                        fixed_contrast,
                        fixed_offset,
                        popt,
                    ]
                )

                pcov_expanded = np.zeros((len(popt_expanded), len(popt_expanded)))
                pcov_expanded[2 * n_phi :, 2 * n_phi :] = pcov

                popt = popt_expanded
                pcov = pcov_expanded
                log.info(f"Expanded to {len(popt)} parameters with fixed per-angle scaling")
                anti_degeneracy_info["mode"] = "fixed_constant_quantile"
                anti_degeneracy_info["original_n_params"] = n_physical
                anti_degeneracy_info["expanded_n_params"] = len(popt)
                anti_degeneracy_info["fixed_contrast_mean"] = float(np.nanmean(fixed_contrast))
                anti_degeneracy_info["fixed_offset_mean"] = float(np.nanmean(fixed_offset))
            else:
                log.warning(
                    "Fixed constant mode but no fixed scaling available. "
                    "Unexpected state - results may be unreliable."
                )
                anti_degeneracy_info["mode"] = "fixed_constant_fallback"

        elif ad_controller.use_averaged_scaling:
            log.info(
                f"Expanding parameters from averaged mode ({len(popt)} -> {2 * n_phi + n_physical})"
            )
            popt_expanded = ad_controller.transform_params_from_constant(popt)

            # Broadcast Jacobian transform (mirrors hybrid_streaming.py's inverse
            # averaged-mode covariance expansion): every per-angle contrast is a
            # literal broadcast copy of the single fitted contrast (and likewise
            # for offset), so J[:n_phi, 0] = 1, J[n_phi:2*n_phi, 1] = 1, and
            # physical params pass through via identity. The prior manual
            # assignment approximated this with an identity-scaled diagonal
            # (dropping the cross-angle correlation, which equals pcov[0, 0]/
            # pcov[1, 1], and the contrast-offset cross block entirely).
            n_constant_total = 2 + n_physical
            J_full = np.zeros((len(popt_expanded), n_constant_total))
            J_full[:n_phi, 0] = 1.0
            J_full[n_phi : 2 * n_phi, 1] = 1.0
            J_full[2 * n_phi :, 2:] = np.eye(n_physical)
            pcov_expanded = J_full @ pcov @ J_full.T

            popt = popt_expanded
            pcov = pcov_expanded
            log.info(f"Expanded to {len(popt)} per-angle parameters")
            anti_degeneracy_info["mode"] = "averaged"
            anti_degeneracy_info["original_n_params"] = 2 + n_physical
            anti_degeneracy_info["expanded_n_params"] = len(popt)

        # Add diagnostics to info
        anti_degeneracy_info["controller_diagnostics"] = ad_controller.get_diagnostics()

        # Phase 3 step 11: presence-based active markers (wrapper.py derives the
        # public ``hierarchical_active`` / ``regularization_active`` from
        # ``"hierarchical" in ad`` / ``"regularization" in ad``). These keys are
        # added ONLY when an execute_layers layer actually executed, so the
        # flag-off path adds nothing and stays byte-identical (the rtol=1e-10
        # homodyne-equivalence oracle is preserved).
        if _lam_exec_status != "off":
            anti_degeneracy_info["execute_layers_status"] = _lam_exec_status
            if _lam_layer_outcome is not None:
                anti_degeneracy_info["execute_layers_kind"] = _lam_layer_outcome["kind"]
                anti_degeneracy_info["execute_layers_n_outer"] = int(_lam_layer_outcome["n_outer"])
                anti_degeneracy_info["execute_layers_converged"] = bool(
                    _lam_layer_outcome["success"]
                )
            if _cov_is_placeholder:
                anti_degeneracy_info["covariance_is_placeholder"] = True
            if _lam_hier_active and ad_controller.hierarchical is not None:
                anti_degeneracy_info["hierarchical"] = ad_controller.hierarchical.get_diagnostics()
            if _lam_reg_active and ad_controller.regularizer is not None:
                anti_degeneracy_info["regularization"] = ad_controller.regularizer.get_diagnostics()

    # Prepare info dict
    info = {
        "covariance_is_placeholder": bool(_cov_is_placeholder),
        "success": success,
        "message": message,
        "convergence_reason": message,
        "status": status,
        "nfev": nfev,
        "nit": nit,
        "initial_cost": initial_cost,
        "final_cost": final_cost,
        "cost_reduction": cost_reduction,
        "optimization_time": optimization_time,
        "method": "stratified_least_squares",
        # The covariance's parameter count; the wrapper's reduced chi-squared uses it.
        "n_params_effective": int(n_params_effective),
        "n_observed": n_observed,
        # Whether the RETURNED vector came from a usable solve: an accepted execute_layers
        # candidate supersedes an unusable baseline.
        "native_solve_usable": bool(_solve_usable or _lam_layer_outcome is not None),
    }
    if anti_degeneracy_info:
        info["anti_degeneracy"] = anti_degeneracy_info
    if _dense_head_hold is not None:
        info["held_scaling_slots"] = _dense_head_hold[0]  # exact zeros in the result

    # Check for shear collapse in laminar_flow mode
    is_laminar_flow = "gamma_dot_t0" in physical_param_names
    if is_laminar_flow:
        # n_phi is the unique phi count of stratified_data (set above); no recount over the
        # full flat array.
        if len(popt) > 2 * n_phi + 3:
            gamma_dot_t0_idx = 2 * n_phi + 3
            gamma_dot_t0_value = popt[gamma_dot_t0_idx]
            if abs(gamma_dot_t0_value) < 1e-5:
                log.warning("=" * 80)
                log.warning("SHEAR COLLAPSE WARNING")
                log.warning(f"gamma_dot_t0 = {gamma_dot_t0_value:.2e} s^-1 is effectively zero")
                log.warning("The model has effectively collapsed to static_isotropic mode.")
                log.warning("RECOMMENDED: Use phi_filtering for angles near 0 and 90 deg")
                log.warning("=" * 80)
                info["shear_collapse_warning"] = {
                    "gamma_dot_t0": float(gamma_dot_t0_value),
                    "threshold": 1e-5,
                    "message": "Shear contribution effectively zero",
                }

    if _dense_head_hold is not None:
        pcov = zero_held_covariance(pcov, _dense_head_hold[0])
    return popt, pcov, info
