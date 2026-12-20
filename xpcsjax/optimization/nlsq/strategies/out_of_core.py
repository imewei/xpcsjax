"""Out-of-Core Global Accumulation strategy for NLSQ optimization.

Extracted from wrapper.py to reduce file size and improve maintainability.

This module provides:
- Out-of-core J^T J / J^T r accumulation for massive datasets
- Levenberg-Marquardt iteration with chunk-wise gradient accumulation
- Parallel chunk computation with shared memory pools
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import numpy as np

from xpcsjax.config.types import dict_section
from xpcsjax.optimization.nlsq.config import safe_float, safe_int
from xpcsjax.optimization.nlsq.covariance import _inverse_normal_matrix, finalize_covariance
from xpcsjax.optimization.nlsq.data_prep import count_residual_rows
from xpcsjax.optimization.nlsq.parameter_utils import ResolvedPhysicalParameters
from xpcsjax.optimization.nlsq.strategies.chunking import (
    calculate_adaptive_chunk_size,
    get_stratified_chunk_iterator,
)
from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)

# Largest cosine between the residual and a Jacobian column that still counts as
# first-order stationary (the same limit nlsq's streaming solver applies).
_STATIONARY_COSINE = 1e-6


def _n_fixed_for_dof(
    n_params: int, n_free: int, n_held_head: int, n_phi: int, *, expanded: bool
) -> int:
    """Count the fixed parameters the covariance's degrees of freedom exclude.

    One held contrast / offset slot of the expanded (averaged) basis stands for ``n_phi`` held
    angles; on every other basis each represented slot counts once.
    """
    return n_params - n_free + n_held_head * ((n_phi - 1) if expanded else 0)


def _effective_param_count_for_ooc(
    per_angle_scaling: bool,
    n_params: int,
    n_phi: int,
    n_physical: int,
    anti_degeneracy_config: dict | None = None,
) -> int:
    """Return the parameter count used for out-of-core covariance scaling."""
    if not per_angle_scaling:
        return n_params

    ad_config = anti_degeneracy_config or {}
    per_angle_mode = ad_config.get("per_angle_mode", "auto")
    threshold = safe_int(ad_config.get("constant_scaling_threshold"), 3)

    # Only treat "constant" as frozen-scaling when the caller actually passed
    # a reduced (physics-only) parameter vector. The OOC L-M loop has no
    # per-angle-mode reduction mechanism of its own (unlike stratified_ls.py's
    # fixed-scaling path or hybrid_streaming's "constant" mode) -- it always
    # optimizes the full vector it was given -- so collapsing to n_physical
    # here when n_params is still the full length would understate DOF.
    if per_angle_mode == "constant" and n_params == n_physical:
        return n_physical
    # Explicit "averaged" is a first-class token equivalent to resolved-auto-
    # averaged (mirrors anti_degeneracy_controller / hybrid_streaming).
    # Explicit "averaged" is not threshold-gated (only "auto" resolves via the threshold).
    if n_params == n_physical + 2 and (
        per_angle_mode == "averaged" or (per_angle_mode == "auto" and n_phi >= threshold)
    ):
        return 2 * n_phi + n_physical

    return n_params


def fit_with_out_of_core_accumulation(
    stratified_data: Any,
    data: Any,
    per_angle_scaling: bool,
    physical_param_names: list[str],
    initial_params: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    config: Any,
    fast_chi2_mode: bool = False,
    anti_degeneracy_config: dict | None = None,
    resolved_physical: ResolvedPhysicalParameters | None = None,
    analysis_mode: Any = None,
    loss: str = "linear",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit using Out-of-Core Global Accumulation for massive datasets.

    This strategy virtually chunks the dataset using Index-Based Stratification,
    accumulates the full Hessian and Gradient (J^T J, J^T r) by iterating
    over chunks, and takes a global Levenberg-Marquardt step.

    Guarantees identical convergence to standard NLSQ but with minimal memory.

    Parameters
    ----------
    stratified_data : Any
        Stratified data object (unused, kept for API compatibility).
    data : Any
        Original XPCS data object exposing ``.phi``, ``.t1``, ``.t2``, ``.g2``,
        ``.q``, ``.L``.
    per_angle_scaling : bool
        Whether per-angle scaling is enabled.
    physical_param_names : list[str]
        Names of the physical parameters.
    initial_params : np.ndarray
        Initial parameter guess.
    bounds : tuple of np.ndarray or None
        Parameter bounds ``(lower, upper)`` or ``None`` for unbounded.
    log : logging.Logger or logging.LoggerAdapter
        Logger instance.
    config : Any
        Configuration object or dict (read for ``dt`` and ``max_iterations``).
    fast_chi2_mode : bool, optional
        If ``True``, trial steps are pre-screened on the cost of every 10th chunk (stride 10,
        rescaled). The sample never decides: a step is accepted on the full-data cost, a
        stall is declared only after the same search on the full-data cost has also failed,
        and a step damped by the sample never declares convergence, so the result costs no
        more than the start under the configured loss. The reported ``chi_squared``, ``cost``
        and covariance come from the full data. The sample adds evaluations, so the mode is
        slower than the default (default: ``False``).
    anti_degeneracy_config : dict, optional
        Anti-degeneracy configuration. Only its ``per_angle_mode`` /
        ``constant_scaling_threshold`` keys are consulted, to pick the effective
        parameter count used for covariance DOF; the anti-degeneracy *layers*
        are not run on this path.
    resolved_physical : ResolvedPhysicalParameters, optional
        Free/fixed split for the trailing physical-parameter slice. A fixed
        physical slot is pinned to its configured value and masked out of
        every Levenberg-Marquardt step and the covariance solve (Task 7c);
        ``None`` (or an all-free mask) is a complete no-op.
    loss : str, optional
        Robust loss (``f_scale`` 1). ``"linear"`` (default) is plain least squares, run
        unchanged. Otherwise every chunk's residual and Jacobian are scaled as nlsq does, the
        step is accepted and the fit stopped on the cost ``sum(rho)``, and the covariance uses
        the scaled ``J^T J`` with the cost-based variance. ``chi_squared`` stays the plain sum
        of squares.

    Returns
    -------
    popt : np.ndarray
        Optimized parameters.
    pcov : np.ndarray
        Parameter covariance matrix ``s^2 (J^T J)^{-1}``, falling back to the
        pseudo-inverse when ``J^T J`` is singular.
    info : dict
        Optimization information (``chi_squared``, ``iterations``,
        ``convergence_status``, ``message``, ``fast_chi2_mode``,
        ``n_observed``, and ``n_params_effective``: the parameter count the
        covariance used; ``cost`` and ``loss`` under a non-linear loss).

    Notes
    -----
    This method uses the full homodyne physics via
    ``compute_g2_scaled()``, identical to stratified least-squares. The
    Anti-Degeneracy Defense System layers are not yet wired on this path.
    """
    import jax.numpy as jnp

    _start_time = time.perf_counter()
    log.info("Initializing Out-of-Core Global Stratified Optimization (Full Physics)...")

    chi2_stride = 10 if fast_chi2_mode else 1
    if fast_chi2_mode:
        log.warning(
            "fast_chi2_mode enabled: trial steps are pre-screened on the %s of every %dth chunk "
            "(subsampled, rescaled); a step is accepted, and a stall declared, only on the "
            "full-data cost, and the final chi2/pcov are NOT subsampled",
            "chi2" if loss == "linear" else f"{loss} cost",
            chi2_stride,
        )

    # 1. Setup Chunking
    # Use StratifiedIndices if available (Zero-Copy)
    _use_index_based = False
    # We operate on the ORIGINAL flattened data to avoid pre-materializing
    # a giant stratified copy (which causes OOM).
    # We assume `data` object has .phi, .t1, .t2, .g2
    # We need to flatten them carefully (using ravel/reshape to avoid copies if possible)

    # Helper to flatten dimensions
    def _get_flat_arrays(
        d: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        # Same logic as _prepare_data but trying to be lazy/view-based
        phi_arr = np.asarray(d.phi)
        t1_arr = np.asarray(d.t1)
        t2_arr = np.asarray(d.t2)
        g2_arr = np.asarray(d.g2)
        sigma_arr = getattr(d, "sigma", None)

        # Extract 1D from meshgrids if needed (borrowed from _prepare_data)
        if t1_arr.ndim == 2 and t1_arr.size > 0:
            t1_arr = t1_arr[:, 0]
        if t2_arr.ndim == 2 and t2_arr.size > 0:
            t2_arr = t2_arr[0, :]

        phi_grid, t1_grid, t2_grid = np.meshgrid(phi_arr, t1_arr, t2_arr, indexing="ij")

        # Flatten sigma if available
        if sigma_arr is not None:
            sigma_arr = np.asarray(sigma_arr)
            sigma_flat = sigma_arr.ravel()
        else:
            sigma_flat = None

        # These flattens create copies usually, but for 25M points (200MB) it's acceptable ONCE
        # The OOM comes from creating SECOND and THIRD copies during stratification.
        return (
            phi_grid.ravel(),
            t1_grid.ravel(),
            t2_grid.ravel(),
            g2_arr.ravel(),
            sigma_flat,
        )

    phi_flat, t1_flat, t2_flat, g2_flat, sigma_flat = _get_flat_arrays(data)

    # Calculate optimal chunk size
    n_points = len(phi_flat)
    n_params = len(initial_params)
    n_angles = len(np.unique(phi_flat))

    # Fixed physical parameters (Task 7c). `compute_chunk_accumulators`
    # computes its Jacobian via `jax.jacfwd(r_fn)(p)` INSIDE its own
    # `@jax.jit` boundary, w.r.t. its own bound argument `p` -- wrapping the
    # *call* with a restore closure (the pattern the plain NLSQ tail uses)
    # cannot change what that Jacobian is differentiated against, since no
    # external autodiff call chains through it. Instead: keep `params_curr`
    # full-length everywhere (so the physics kernels always see a correctly
    # laid-out vector), and mask the returned (J^T J, J^T r) down to the free
    # submatrix before every LM step / covariance solve. This is exact --
    # `jax.jacfwd` builds each Jacobian column independently, so
    # `(J^T J)[free, free] == J[:, free]^T @ J[:, free]` and dropping a
    # column is identical to never differentiating along it.
    free_idx: np.ndarray | None = None
    n_held_head = 0  # held contrast / offset slots of the scaling head
    if resolved_physical is not None and not resolved_physical.is_noop:
        n_physical_names = len(resolved_physical.physical_names)
        head = np.asarray(initial_params[:-n_physical_names], dtype=np.float64).copy()
        full_free_mask = np.ones(n_params, dtype=bool)
        # Each held contrast / offset slot of the scaling head
        # ([contrast x n | offset x n]; empty in ``constant`` mode) keeps its bound value.
        hold = resolved_physical.head_hold(head.size) if head.size else None
        if hold is not None:
            head = np.where(hold[0], head, hold[1])
            full_free_mask[: head.size] = hold[0]
            n_held_head = int((~hold[0]).sum())
        # Pin every fixed physical slot to its configured value before the
        # optimizer (or the physics kernels) ever see it.
        initial_params = np.concatenate([head, resolved_physical.values_full])
        full_free_mask[-n_physical_names:] = resolved_physical.free_mask
        free_idx = np.where(full_free_mask)[0]

    chunk_size = calculate_adaptive_chunk_size(
        total_points=n_points,
        n_params=n_params,
        n_angles=n_angles,
        safety_factor=5.0,
    )

    # Get iterator that yields INDICES for stratified chunks
    # This allows us to pull stratified data from the flat arrays on demand
    iterator = get_stratified_chunk_iterator(phi_flat, chunk_size)
    log.info(
        f"Out-of-Core Strategy: {len(iterator)} chunks of size ~{chunk_size}\n"
        f"  Pipeline: Chunk(Indices) -> Load -> JIT(Acc) -> Global Step"
    )

    # Pre-compute unique phi for JAX mapping
    phi_unique = jnp.sort(jnp.unique(phi_flat))

    # 2. Setup Optimization State
    params_curr = jnp.array(initial_params)

    cfg_dict = (
        config.config if hasattr(config, "config") else (config if isinstance(config, dict) else {})
    )

    # Extract physics constants from data (full homodyne physics)
    q_val = float(data.q)
    # dt and the gap L come from the configuration only; a data value is checked, never used.
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.optimization.nlsq.core import (
        _get_physical_param_names,
        _resolve_dt_for_local_fit,
        _resolve_gap_for_local_fit,
    )

    # A direct call may omit the mode. The shear kernel keys on the SIZE of the physical slice
    # (>= the laminar count means shear), not on the labels, so the same count decides whether
    # the gap is needed; the config default must not switch it off (L = 0).
    if analysis_mode is None and len(physical_param_names) >= len(
        _get_physical_param_names(AnalysisMode.LAMINAR_FLOW)
    ):
        analysis_mode = AnalysisMode.LAMINAR_FLOW
    L_val = _resolve_gap_for_local_fit(config, getattr(data, "L", None), analysis_mode)
    dt_val = _resolve_dt_for_local_fit(config, getattr(data, "dt", None))

    # Extract global unique time arrays for meshgrid construction.
    # IMPORTANT: t1 and t2 must remain separate -- merging them into a single
    # union array creates a padded square grid (n_t x n_t) which is wrong
    # for non-symmetric XPCS data where n_t1 != n_t2.  All flat-index
    # arithmetic downstream uses (n_t1, n_t2) as the grid shape.
    t1_unique_global = jnp.sort(jnp.unique(jnp.asarray(t1_flat)))
    t2_unique_global = jnp.sort(jnp.unique(jnp.asarray(t2_flat)))
    n_phi = len(phi_unique)
    n_t1 = len(t1_unique_global)
    n_t2 = len(t2_unique_global)
    n_physical = len(physical_param_names)

    # Effective parameter count for DOF in s^2 computation.
    # averaged uses a compressed vector (contrast_avg, offset_avg, physical)
    # but consumes expanded DOF; constant mode keeps scaling fixed and must not
    # be expanded or covariance is over-inflated.
    n_params_effective = _effective_param_count_for_ooc(
        per_angle_scaling,
        n_params,
        n_phi,
        n_physical,
        anti_degeneracy_config,
    )

    log.info(
        f"Full Physics Setup: n_phi={n_phi}, n_t1={n_t1}, n_t2={n_t2}, "
        f"q={q_val:.4e}, L={L_val:.4e}, dt={dt_val:.4e}"
    )
    max_iter = safe_int(dict_section(cfg_dict, "optimization").get("max_iterations"), 50)

    # Convergence tolerances (multi-criteria, matching standard NLSQ). Read
    # from the same optimization.nlsq block the sibling stratified_ls.py path
    # uses, so a user-configured xtol/ftol isn't silently discarded whenever
    # a fit routes to OUT_OF_CORE instead of STANDARD/CHUNKED.
    nlsq_cfg = dict_section(dict_section(cfg_dict, "optimization"), "nlsq")
    # Relative parameter change (per-component max, not norm). `.get(key,
    # default)` substitutes only when the key is absent; `safe_float` also maps an
    # explicit YAML `null` to the default.
    xtol = safe_float(nlsq_cfg.get("xtol"), 1e-8)
    # Relative cost function change
    ftol = safe_float(nlsq_cfg.get("ftol", nlsq_cfg.get("tolerance")), 1e-8)
    lm_lambda = 0.01  # Initial damping
    rel_change = float("inf")  # Initialize to prevent NameError at loop exit
    cost_change = float("inf")  # Initialize for multi-criteria convergence

    # ====================================================================
    # JIT-compiled Chunk Kernels via factory (single source of truth)
    # ====================================================================
    from xpcsjax.optimization.nlsq.parallel_accumulator import (
        create_ooc_kernels,
    )

    compute_chunk_accumulators, compute_chunk_chi2 = create_ooc_kernels(
        per_angle_scaling=per_angle_scaling,
        n_phi=n_phi,
        phi_unique=phi_unique,
        t1_unique_global=t1_unique_global,
        t2_unique_global=t2_unique_global,
        n_t1=n_t1,
        n_t2=n_t2,
        q_val=q_val,
        L_val=L_val,
        dt_val=dt_val,
        loss=loss,
    )

    # Pure setup (can raise) is computed BEFORE the pool / shared-memory segments
    # are acquired, so nothing leaks if it fails.
    # A fixed parameter is not estimated (same rule as stratified_ls.py). The route
    # reads this from ``info`` so reduced chi-squared uses the covariance's count.
    n_fixed = 0
    if free_idx is not None:
        # One held slot of the expanded (averaged) basis stands for n_phi held angles;
        # otherwise every represented slot counts once.
        n_fixed = _n_fixed_for_dof(
            n_params, len(free_idx), n_held_head, n_phi, expanded=n_params_effective > n_params
        )
    n_params_estimated = n_params_effective - n_fixed

    # The kernel zero-masks the diagonal and gives a +inf sigma no weight.
    n_observed = count_residual_rows(t1_flat, t2_flat, sigma_flat, diagonal_tol=1e-15)

    # Lazy import for parallel chunk accumulation
    from xpcsjax.optimization.nlsq.parallel_accumulator import (
        OOCComputePool,
        OOCSharedArrays,
        accumulate_chunks_parallel,
        accumulate_chunks_sequential,
        should_use_parallel_accumulation,
        should_use_parallel_compute,
    )

    # Create parallel compute pool if beneficial
    ooc_pool: OOCComputePool | None = None
    ooc_shared: OOCSharedArrays | None = None
    n_total_chunks = len(iterator)

    if should_use_parallel_compute(n_total_chunks):
        try:
            # Build chunk boundaries from the stratified iterator
            chunk_boundaries: list[tuple[int, int]] = []
            # Flatten all indices in iterator order into a single array
            all_indices = []
            offset = 0
            for indices_chunk in iterator:
                all_indices.append(indices_chunk)
                chunk_boundaries.append((offset, offset + len(indices_chunk)))
                offset += len(indices_chunk)
            all_indices_arr = np.concatenate(all_indices)

            # Reorder flat arrays to match iterator order (contiguous chunks)
            phi_ordered = np.asarray(phi_flat)[all_indices_arr]
            t1_ordered = np.asarray(t1_flat)[all_indices_arr]
            t2_ordered = np.asarray(t2_flat)[all_indices_arr]
            g2_ordered = np.asarray(g2_flat)[all_indices_arr]
            sigma_ordered = (
                np.asarray(sigma_flat)[all_indices_arr] if sigma_flat is not None else None
            )

            ooc_shared = OOCSharedArrays(
                phi_ordered,
                t1_ordered,
                t2_ordered,
                g2_ordered,
                sigma_ordered,
                chunk_boundaries,
            )

            physics_config = {
                "per_angle_scaling": per_angle_scaling,
                "n_phi": n_phi,
                "phi_unique": np.asarray(phi_unique),
                "t1_unique": np.asarray(t1_unique_global),
                "t2_unique": np.asarray(t2_unique_global),
                "n_t1": n_t1,
                "n_t2": n_t2,
                "q": q_val,
                "L": L_val,
                "dt": dt_val,
                "loss": loss,
            }

            n_ooc_workers = max(1, min(4, os.cpu_count() or 1))
            ooc_pool = OOCComputePool(
                n_workers=n_ooc_workers,
                shared_arrays=ooc_shared,
                physics_config=physics_config,
                chunk_boundaries=chunk_boundaries,
                threads_per_worker=max(1, (os.cpu_count() or 4) // n_ooc_workers),
            )
            log.info(
                "Parallel OOC compute: %d chunks across %d workers",
                n_total_chunks,
                n_ooc_workers,
            )
        except (OSError, RuntimeError, MemoryError) as exc:
            log.warning(
                "Parallel OOC pool creation failed (%s), using sequential",
                exc,
            )
            if ooc_shared is not None:
                ooc_shared.cleanup()
                ooc_shared = None
            ooc_pool = None
        except BaseException:
            # Any other setup failure must not leak /dev/shm segments.
            if ooc_shared is not None:
                ooc_shared.cleanup()
            raise

    def evaluate_total_chi2(params_eval: Any, stride: int = chi2_stride) -> float:

        # Use parallel pool for chi2 evaluation when available
        if ooc_pool is not None:
            return ooc_pool.compute_chi2(np.asarray(params_eval), stride=stride)

        # Sequential fallback
        total_c2 = 0.0
        eval_count = 0
        for i, ind_c in enumerate(iterator):
            if i % stride != 0:
                continue

            p_c = phi_flat[ind_c]
            t1_c = t1_flat[ind_c]
            t2_c = t2_flat[ind_c]
            g2_c = g2_flat[ind_c]
            sigma_c = sigma_flat[ind_c] if sigma_flat is not None else 1.0
            c2_chunk = compute_chunk_chi2(params_eval, p_c, t1_c, t2_c, g2_c, sigma_c)
            total_c2 += c2_chunk
            eval_count += 1

        total_chunks = len(iterator)
        if eval_count > 0:
            scale = total_chunks / eval_count
            return total_c2 * scale
        return 0.0

    # Use per-point sigma if available from data, otherwise unit weighting
    if sigma_flat is None:
        log.info("No per-point sigma available - using unit weighting for OOC")

    def _accumulate_at(params: Any) -> tuple[Any, Any, float, int, float, float, Any]:
        """Accumulate (J^T J, J^T r, cost, count, ssr, stationary_sq, metric) at ``params``.

        Single source of truth for the per-chunk accumulate+reduce step, used
        both inside the L-M loop and to refresh the accumulators at whatever
        point is actually being returned (post-step params), so the reported
        covariance never mixes a pre-step Hessian with a post-step point.

        ``cost`` is ``sum(rho)`` under a robust ``loss`` (the plain sum of squares under
        ``linear``, where all three scalars are one value). ``J^T J`` and ``J^T r`` are the
        loss-scaled normal equations; ``ssr`` is the plain sum of squares that ``chi_squared``
        reports. ``metric`` (robust loss only, else ``None``) is the per-parameter damping metric
        of ``chunk_normal_equations``; the stationarity test bounds the gradient scaled by
        ``sqrt(metric)`` (by ``sqrt(diag(J^T J))`` under ``linear``) with ``sqrt(stationary_sq)``.
        """
        if ooc_pool is not None:
            chunk_results = ooc_pool.compute_accumulators(np.asarray(params))
            acc_count = sum(end - start for start, end in chunk_boundaries)
        else:
            chunk_results_local: list[tuple[np.ndarray, np.ndarray, float | np.ndarray]] = []
            acc_count = 0
            for indices_chunk in iterator:
                phi_c = phi_flat[indices_chunk]
                t1_c = t1_flat[indices_chunk]
                t2_c = t2_flat[indices_chunk]
                g2_c = g2_flat[indices_chunk]
                sigma_c = sigma_flat[indices_chunk] if sigma_flat is not None else 1.0
                JtJ_c, Jtr_c, chi2_c = compute_chunk_accumulators(
                    params, phi_c, t1_c, t2_c, g2_c, sigma_c
                )
                chi2_np = np.asarray(chi2_c)
                chunk_results_local.append(
                    (
                        np.asarray(JtJ_c),
                        np.asarray(Jtr_c),
                        chi2_np if chi2_np.ndim else float(chi2_np),
                    )
                )
                acc_count += len(indices_chunk)
            chunk_results = chunk_results_local

        acc_n_chunks = len(chunk_results)
        if acc_n_chunks == 0:
            empty_metric = None if loss == "linear" else jnp.zeros(n_params)
            return (
                jnp.zeros((n_params, n_params)),
                jnp.zeros(n_params),
                0.0,
                acc_count,
                0.0,
                0.0,
                empty_metric,
            )
        if should_use_parallel_accumulation(acc_n_chunks):
            jtj_np, jtr_np, chi2_total, _ = accumulate_chunks_parallel(
                chunk_results, n_workers=max(1, min(4, acc_n_chunks // 4))
            )
        else:
            jtj_np, jtr_np, chi2_total, _ = accumulate_chunks_sequential(chunk_results)
        metric = None
        if isinstance(chi2_total, np.ndarray):  # [cost, stationary_sq, ssr, *metric]
            cost_total, stationary_sq, ssr_total = (float(v) for v in chi2_total[:3])
            metric = jnp.asarray(chi2_total[3:])
        else:
            cost_total = stationary_sq = ssr_total = float(chi2_total)
        return (
            jnp.asarray(jtj_np),
            jnp.asarray(jtr_np),
            cost_total,
            acc_count,
            ssr_total,
            stationary_sq,
            metric,
        )

    def _loss_info(cost: float) -> dict[str, Any]:
        """``cost`` and ``loss`` for ``info`` under a robust loss (nothing under ``linear``)."""
        return {} if loss == "linear" else {"cost": float(cost), "loss": loss}

    def _active_jtj_jtr(full_JtJ: Any, full_Jtr: Any) -> tuple[Any, Any]:
        """Slice (J^T J, J^T r) down to the free-parameter submatrix.

        A no-op (returns the inputs unchanged) when no physical parameter is
        fixed. Exact per the Task 7c note above `free_idx`.
        """
        if free_idx is None:
            return full_JtJ, full_Jtr
        free_idx_jnp = jnp.asarray(free_idx)
        return full_JtJ[free_idx_jnp][:, free_idx_jnp], full_Jtr[free_idx_jnp]

    def _embed_step(active_step: Any) -> Any:
        """Embed a free-only LM step into a full-length step.

        Zeros elsewhere so a fixed physical slot never moves.
        """
        if free_idx is None:
            return active_step
        return jnp.zeros(n_params).at[jnp.asarray(free_idx)].set(active_step)

    def _pcov_from_active_jtj(active_JtJ: Any, chi2: float, count: int) -> tuple[np.ndarray, bool]:
        """Invert the free-submatrix Hessian into a full-length covariance.

        Zeros on every fixed row/column -- exactly 0 uncertainty, matching
        the plain NLSQ tail's contract. ONE rule shared with every other path
        (covariance.finalize_covariance): the free-block covariance is real
        only when finite with a strictly positive diagonal; a singular JᵀJ is
        NOT pseudo-inverted (that reports the unidentified null-space
        directions as exactly 0.0 variance) but returned as all-NaN with
        ``is_placeholder=True``.
        """
        # s² DOF: only the rows with a residual are observations.
        dof = n_observed - n_params_estimated
        matrix = np.array(active_JtJ)
        n_active = matrix.shape[0]
        inverse = _inverse_normal_matrix(matrix, count) if dof > 0 else None
        active_pcov = None if inverse is None else float(chi2) / dof * inverse
        active_pcov, _, is_placeholder = finalize_covariance(active_pcov, n_active)
        if is_placeholder:
            log.warning(
                "%s in OOC; reporting NaN uncertainties (covariance_is_placeholder=True).",
                "Singular or non-positive J^T J" if dof > 0 else "No observed degrees of freedom",
            )
        if free_idx is None:
            return active_pcov, is_placeholder
        full_pcov = np.zeros((n_params, n_params))
        full_pcov[np.ix_(free_idx, free_idx)] = active_pcov
        return full_pcov, is_placeholder

    def _converged_status(active_JtJ: Any) -> str:
        """``converged``, unless a free parameter no longer changes the residual."""
        n_dead = int(np.count_nonzero(np.diag(np.asarray(active_JtJ)) == 0.0))
        if not n_dead:
            return "converged"
        log.warning(
            f"{n_dead} free parameter(s) have no effect on the residual where the "
            "fit stopped; not reporting convergence."
        )
        return "failed"

    def _nonfinite_reason(cost: float, ssr: float) -> str | None:
        """Why a fit at this cost and sum of squares cannot be called converged, if it cannot."""
        if loss == "linear" or (np.isfinite(cost) and np.isfinite(ssr)):  # linear: as before
            return None
        reason = f"non-finite cost or sum of squares (cost={float(cost)}, ssr={float(ssr)})"
        log.warning(f"{reason}; not reporting convergence.")
        return reason

    # Optimization Loop
    log.info(f"Starting Out-of-Core Loop (Max iter: {max_iter})...")

    exact_only = False  # fast_chi2_mode: the next iteration searches on the full-data cost only

    # Track early convergence result for return after cleanup
    _early_result: tuple[np.ndarray, np.ndarray, dict] | None = None
    # Refreshed (J^T J, J^T r, chi2, count) at the final params_curr, computed
    # inside the try (before the finally's ooc_pool.shutdown()) so the
    # post-loop covariance build never calls back into an already-shut-down
    # pool.
    _final_accum: tuple[Any, Any, float, int, float, float, Any] | None = None

    # Seed loop-carried accumulators so the post-loop summary stays well-defined
    # even when max_iter <= 0 (loop body never runs).
    i = -1
    count = 0
    # total_chi2/total_JtJ need no pre-loop seed: the post-loop `_final_accum`
    # recompute (below) always runs before either name is read, whether or
    # not the loop body executes for max_iter <= 0.
    # Tracks WHY the loop exited early (as opposed to normal max_iter
    # exhaustion), so the post-loop status report doesn't mislabel a
    # numerical-instability abort or a stalled line search as "max_iter".
    break_reason: str | None = None

    try:
        for i in range(max_iter):
            _iter_start = time.perf_counter()

            # total_chi2 is the cost the loss defines (the plain sum of squares under "linear"):
            # it drives acceptance and the ftol ratio. stationary_sq bounds the gradient for the
            # stationarity test (Cauchy-Schwarz, see chunk_normal_equations).
            total_JtJ, total_Jtr, total_chi2, count, _ssr, stationary_sq, metric = _accumulate_at(
                params_curr
            )

            # Robust Levenberg-Marquardt Step Loop
            step_accepted = False

            # Reduce to the free-parameter submatrix (Task 7c; a no-op when
            # no physical parameter is fixed) BEFORE the finite check, so a
            # fixed slot's (irrelevant, never-stepped) Jacobian column can't
            # spuriously abort a fit that's actually fine on the free
            # directions.
            active_JtJ, active_Jtr = _active_jtj_jtr(total_JtJ, total_Jtr)

            # Check for invalid Jacobian/Residuals: reject any non-finite value
            # (NaN OR Inf) in EITHER the gradient vector or the Hessian. The
            # prior asymmetric check (NaN-only on Jtr, Inf-only on JtJ) let a
            # NaN Hessian / Inf gradient slip past the i==0 hard-stop and
            # silently poison the covariance solve below.
            if not (jnp.all(jnp.isfinite(active_Jtr)) and jnp.all(jnp.isfinite(active_JtJ))):
                log.warning("Gradient/Hessian contains NaNs/Infs. Checking params.")
                if i == 0:
                    raise RuntimeError("Initial parameters produced invalid gradients.")
                break_reason = "non_finite_gradient"
                break

            # A parameter at a bound whose downhill direction leaves the box
            # cannot move; solving for it would distort the clipped step.
            movable = jnp.ones(active_Jtr.shape, dtype=bool)
            if bounds is not None:
                position, low, high = (
                    jnp.asarray(v) if free_idx is None else jnp.asarray(v)[free_idx]
                    for v in (params_curr, *bounds)
                )
                movable = ~(
                    ((position <= low) & (active_Jtr > 0)) | ((position >= high) & (active_Jtr < 0))
                )
            gradient = jnp.where(movable, active_Jtr, 0.0)

            if not bool(jnp.any(gradient != 0)):
                # Exactly zero gradient: already stationary. No damped step can
                # lower chi2, which would otherwise be reported as a stalled
                # line search (a failure) instead of convergence.
                rel_change, cost_change = 0.0, 0.0
                break

            diag_idx = jnp.diag_indices_from(active_JtJ)

            # fast_chi2_mode: the first pass of the damping search pre-screens a trial on the
            # strided+scaled cost, against a like-for-like estimate of the current point, and
            # accepts it only if the full-data cost agrees. If the sample rejects every damping, a
            # second pass repeats the search on the full-data cost (the search without the mode),
            # so a stall is never declared on a sample. A step the sample damped (accepted after
            # a sampled rejection) may be small because of the sample, so it never declares
            # convergence and does not keep the damping: the next iteration searches on the
            # full-data cost only, and decides.
            # With the mode off there is one pass and no extra evaluation: behavior unchanged.
            sampled_ref = (
                evaluate_total_chi2(params_curr)
                if fast_chi2_mode and not exact_only
                else total_chi2
            )
            lm_lambda_at_start = lm_lambda
            n_passes = 2 if fast_chi2_mode and not exact_only else 1

            # Parameter units differ by many orders of magnitude, so solve in
            # unit-diagonal coordinates: a cutoff on the raw matrix drops D0.
            col_scale = jnp.sqrt(jnp.diag(active_JtJ))
            col_scale = jnp.where(col_scale > 0, col_scale, 1.0)
            if loss != "linear":
                # A robust loss floors a large residual's curvature to eps, so where most rows
                # are floored the scaled diagonal collapses and even the most damped step is huge.
                # Scale and damp in the metric of damping_weights instead (rho' on floored rows):
                # the model stays the scaled J^T J, the damping is a trust region that does not
                # collapse with it. The stationarity test reads the gradient in the same metric.
                active_metric = metric if free_idx is None else metric[jnp.asarray(free_idx)]
                col_scale = jnp.sqrt(active_metric)
                col_scale = jnp.where(col_scale > 0, col_scale, 1.0)
            unit_gradient = gradient / col_scale
            unit_JtJ = jnp.where(
                jnp.outer(movable, movable),
                active_JtJ / jnp.outer(col_scale, col_scale),
                jnp.diag(jnp.where(movable, 0.0, 1.0)),
            )
            # Marquardt damping on the unit diagonal (linear); identity in the metric (robust).
            damping = jnp.diag(unit_JtJ) if loss == "linear" else jnp.ones_like(unit_gradient)

            for _lm_iter in range(10 * n_passes):  # Max dampings per iter and pass
                sampled = n_passes == 2 and _lm_iter < 10
                if n_passes == 2 and _lm_iter == 10:
                    lm_lambda = lm_lambda_at_start
                solver_matrix = unit_JtJ.at[diag_idx].add(lm_lambda * damping)

                try:
                    # use lstsq for robustness against singular matrices
                    unit_step = jnp.linalg.lstsq(solver_matrix, -unit_gradient)[0]
                    step = _embed_step(unit_step / col_scale)
                except (ValueError, RuntimeError, FloatingPointError):
                    step = jnp.full(n_params, jnp.nan)  # Signal fail

                # Check step validity
                if jnp.any(jnp.isnan(step)):
                    log.warning(
                        f"Bad step (NaN). Increasing damping ({lm_lambda:.1e} -> {lm_lambda * 10:.1e})"
                    )
                    lm_lambda *= 10
                    continue

                # Proposed parameters
                params_new = params_curr + step
                # Clip
                if bounds is not None:
                    lower, upper = bounds
                    clipped = jnp.clip(params_new, jnp.asarray(lower), jnp.asarray(upper))
                    if free_idx is None:
                        params_new = clipped
                    else:
                        # Pinned slots keep their configured value even outside bounds.
                        free_mask = (
                            jnp.zeros(n_params, dtype=bool).at[jnp.asarray(free_idx)].set(True)
                        )
                        params_new = jnp.where(free_mask, clipped, params_new)

                # Evaluate New Cost
                chi2_ref = sampled_ref if sampled else total_chi2
                try:
                    chi2_new = evaluate_total_chi2(params_new, chi2_stride if sampled else 1)
                    if sampled and chi2_new < chi2_ref:
                        # The sample only pre-screens: confirm on the full data.
                        chi2_ref = total_chi2
                        chi2_new = evaluate_total_chi2(params_new, 1)
                except (ValueError, RuntimeError, FloatingPointError) as e:
                    log.warning(f"Eval failed: {e}")
                    chi2_new = jnp.inf

                # Acceptance check (against the like-for-like baseline)
                if chi2_new < chi2_ref:
                    # Accept
                    ratio = (chi2_ref - chi2_new) / chi2_ref
                    log.info(
                        f"Iter {i + 1}: chi2={float(chi2_new):.4e} (dec {ratio:.1%}), "
                        f"lambda={lm_lambda:.1e}"
                    )
                    params_curr = params_new
                    lm_lambda *= 0.1  # Decrease damping (trust more)
                    if lm_lambda < 1e-7:
                        lm_lambda = 1e-7
                    step_accepted = True

                    # Multi-criteria convergence
                    # 1. Per-component relative parameter change (scale-invariant)
                    param_scale = jnp.maximum(jnp.abs(params_curr), 1e-10)
                    rel_change = float(jnp.max(jnp.abs(step) / param_scale))
                    # 2. Relative cost function change
                    cost_change = float(ratio)

                    log.debug(
                        f"  Convergence: xtol={rel_change:.2e} "
                        f"(thresh={xtol:.0e}), "
                        f"ftol={cost_change:.2e} "
                        f"(thresh={ftol:.0e})"
                    )

                    sample_damped = sampled and _lm_iter > 0
                    exact_only = sample_damped
                    if sample_damped:
                        # Not decided on this step, nor with the damping the sample chose.
                        lm_lambda = lm_lambda_at_start
                    elif rel_change < xtol and cost_change < ftol:
                        log.info(
                            f"Out-of-Core converged: xtol={rel_change:.2e}<{xtol:.0e}, "
                            f"ftol={cost_change:.2e}<{ftol:.0e}"
                        )
                        # Refresh the accumulators at the ACCEPTED (post-step)
                        # params_curr before building pcov: total_JtJ above is
                        # still the pre-step Hessian from this iteration's
                        # top-of-loop accumulation, so pairing it with the
                        # post-step chi2_new/params_curr would report a
                        # covariance for a point it wasn't computed at.
                        conv_JtJ, _conv_Jtr, conv_chi2, conv_count, conv_ssr, _, _ = _accumulate_at(
                            params_curr
                        )
                        conv_active_JtJ, _ = _active_jtj_jtr(conv_JtJ, _conv_Jtr)
                        pcov, _cov_ph = _pcov_from_active_jtj(
                            conv_active_JtJ, conv_chi2, conv_count
                        )
                        status = _converged_status(conv_active_JtJ)
                        _failure = _nonfinite_reason(conv_chi2, conv_ssr)
                        if _failure is not None:
                            status = "failed"
                        _early_result = (
                            np.array(params_curr),
                            pcov,
                            {
                                "covariance_is_placeholder": bool(_cov_ph),
                                "chi_squared": float(conv_ssr),
                                **_loss_info(conv_chi2),
                                "n_observed": n_observed,
                                "n_params_effective": n_params_estimated,
                                "iterations": i + 1,
                                "convergence_status": status,
                                "message": f"Out-of-Core {status} (xtol+ftol)",
                                "fast_chi2_mode": fast_chi2_mode,
                                **({} if _failure is None else {"failure_reason": _failure}),
                            },
                        )
                        break
                    break  # Break inner LM loop, proceed to next accumulation
                # Reject
                log.debug(
                    f"Reject step (chi2 {float(chi2_new):.4e} >= {float(chi2_ref):.4e}). Damping up."
                )
                lm_lambda *= 10

            if _early_result is not None:
                break
            if not step_accepted and float(
                jnp.max(jnp.abs(unit_gradient))
            ) <= _STATIONARY_COSINE * float(jnp.sqrt(stationary_sq)):
                # No step lowers chi2 because there is nothing left to lower.
                rel_change, cost_change = 0.0, 0.0
                break
            if not step_accepted:
                log.warning("Could not find better step. Stopping.")
                break_reason = "line_search_stalled"
                break

        if _early_result is None:
            # Refresh the accumulators at whatever point params_curr actually
            # holds before building the final pcov: total_JtJ/total_chi2 above
            # are from the top of the LAST loop iteration, evaluated at the
            # pre-step params of that iteration -- not necessarily the
            # params_curr being returned below (e.g. a step was accepted this
            # iteration, or the loop exited via a mid-iteration break).
            # Recomputing here keeps pcov's Hessian/DOF paired with the actual
            # returned point instead of a stale pre-step one. MUST run before
            # the `finally` below shuts down ooc_pool -- _accumulate_at uses
            # it when set, so calling this after shutdown raises.
            _final_accum = _accumulate_at(params_curr)
    finally:
        # Clean up parallel compute pool and shared memory
        try:
            if ooc_pool is not None:
                ooc_pool.shutdown()
        finally:
            # Unlink /dev/shm segments even if the pool shutdown raised.
            if ooc_shared is not None:
                ooc_shared.cleanup()

    if _early_result is not None:
        return _early_result

    assert _final_accum is not None
    total_JtJ, _total_Jtr, total_chi2, count, final_ssr, _, _ = _final_accum

    # Determine final status (rel_change initialized to inf before loop).
    # A break_reason set above means the loop exited via a numerical-
    # instability or stalled-line-search abort, NOT ordinary max_iter
    # exhaustion -- report that distinctly so a caller branching on
    # convergence_status doesn't mistake one for the other.
    converged = rel_change < xtol and cost_change < ftol
    final_active_JtJ, _ = _active_jtj_jtr(total_JtJ, _total_Jtr)
    # The refreshed cost and sum of squares decide first, whatever way the loop ended (robust only;
    # ``linear`` has no reason and keeps its status).
    failure_reason = _nonfinite_reason(total_chi2, final_ssr)
    if failure_reason is not None:
        convergence_status = "failed"
    elif break_reason is not None:
        convergence_status = break_reason
    elif converged:
        convergence_status = _converged_status(final_active_JtJ)
    else:
        convergence_status = "max_iter"
    info = {
        "chi_squared": float(final_ssr),
        **_loss_info(total_chi2),
        "n_observed": n_observed,
        "n_params_effective": n_params_estimated,
        "iterations": i + 1,
        "convergence_status": convergence_status,
        "message": "Out-of-Core accumulation completed",
        "fast_chi2_mode": fast_chi2_mode,
    }
    if failure_reason is not None:
        info["failure_reason"] = failure_reason
    # pcov = s^2 * (J^T J)^{-1} with s^2 = cost / (n_observed - n_params_estimated) (cost is the
    # RSS under "linear"; under a robust loss it pairs with the loss-scaled J^T J, as nlsq's does):
    # the effective parameter count (compact modes included) less fixed ones.
    pcov, _cov_ph = _pcov_from_active_jtj(final_active_JtJ, total_chi2, count)
    info["covariance_is_placeholder"] = bool(_cov_ph)
    return np.array(params_curr), pcov, info
