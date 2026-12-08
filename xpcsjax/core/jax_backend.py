"""JAX computational backend for homodyne XPCS analysis.

==========================================

High-performance JAX-based implementation of the core mathematical operations
for xpcsjax scattering analysis. Provides JIT-compiled functions with automatic
differentiation capabilities for optimization.

This module provides JAX-based computational kernels
that offer superior performance and automatic differentiation
for gradient-based optimization methods.

Key Features:
- JIT compilation for optimal performance
- Automatic differentiation (grad, hessian) for optimization
- Vectorized operations with vmap for parallelization
- CPU-only: optimized for multi-core NUMA architectures (no GPU/TPU)
- Memory-efficient operations for large correlation matrices
- Numerical stability enhancements

Physical Model Implementation:
g₂(φ,t₁,t₂) = offset + contrast × [g₁(φ,t₁,t₂)]²

Where g₁ = g₁_diffusion × g₁_shear captures:
- Anomalous diffusion: g₁_diff = exp[-q²/2 ∫ D(t')dt']
- Time-dependent shear: g₁_shear = |sinc(Φ)|, sinc(Φ) = sin(πΦ)/(πΦ)

Relationship to ``xpcsjax.core.physics_nlsq``:
    Two g1/g2 kernel families coexist by design and are NOT interchangeable:
    this module provides the dual element-wise/meshgrid kernels used by
    ``core/models.py``, ``optimization/nlsq/fit_computation.py``, and
    ``optimization/nlsq/core.py``, while ``physics_nlsq.py`` provides the
    meshgrid-only engine path (via ``model_adapter.py`` / ``residual.py``)
    that is rtol=1e-10 golden-pinned. Both export a public
    ``compute_g2_scaled`` with the same 9-arg signature but different
    degenerate-point handling — do not merge them.
"""

import threading
from collections import OrderedDict
from functools import partial
from typing import Any

# jax>=0.8.2 is an unconditional hard dependency (pyproject.toml) imported
# before this module by xpcsjax/__init__.py, so the ImportError fallback this
# try/except once guarded (a pure-NumPy grad/hessian/jacobian/jit/vmap shim,
# plus an import of a xpcsjax.core.numpy_gradients module that was never
# actually shipped) was unreachable dead code. Removed; JAX is unconditional.
import jax
import jax.numpy as jnp
import numpy as np
from jax import grad, hessian, jacobian, jit, vmap

from xpcsjax.core.physics_utils import (
    PI,
    safe_sinc,
)
from xpcsjax.core.physics_utils import (
    calculate_diffusion_coefficient as _calculate_diffusion_coefficient_impl_jax,
)
from xpcsjax.core.physics_utils import (
    calculate_shear_rate as _calculate_shear_rate_impl_jax,
)
from xpcsjax.core.physics_utils import (
    create_time_integral_matrix as _create_time_integral_matrix_impl_jax,
)
from xpcsjax.core.physics_utils import (
    trapezoid_cumsum as _trapezoid_cumsum,
)
from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)

# Meshgrid cache for repeated computations with same time arrays
# Key: (t1_key, t2_key), each with shape, dtype and exact coordinate bytes.
# Value: (t1_grid, t2_grid) JAX arrays
# Performance Optimization (Spec 001 - FR-002): LRU eviction for better cache utilization
_meshgrid_cache: OrderedDict[tuple, tuple] = OrderedDict()
_MESHGRID_CACHE_MAX_SIZE = 64  # Increased for 23-angle datasets
# Entry count alone is not a memory bound (64 grids of 2000x2000 float64 pairs ~ 4 GB), so
# the cache is also capped by the total size of the cached grids.
_MESHGRID_CACHE_MAX_BYTES = 256 * 1024 * 1024
# Points in the dt-spaced grid the g1 kernels fall back to when the caller passes
# no ``time_grid``. Times beyond ``(FALLBACK_TIME_GRID_SIZE - 1) * dt`` clamp to its
# last point, so callers without a grid must reject such data (see NLSQAdapter).
FALLBACK_TIME_GRID_SIZE = 10001
# Guards every mutation of _meshgrid_cache (move_to_end, popitem, insert, clear)
# and _cache_stats — the cache is a process-global shared by all threads.
_cache_lock = threading.Lock()

# Performance Optimization (Spec 006 - FR-010, T040-T042): Cache statistics
_cache_stats: dict[str, int] = {
    "hits": 0,
    "misses": 0,
    "evictions": 0,
    "skipped_large": 0,
    "skipped_traced": 0,
}


def _get_array_hash_key(arr: "jnp.ndarray") -> tuple | None:
    """Key eager time axes by every coordinate, and bypass the cache under JIT."""
    if isinstance(arr, jax.core.Tracer) or arr.size == 0:
        return None
    values = np.asarray(arr)
    return values.shape, values.dtype, values.tobytes()


def get_cached_meshgrid(t1: "jnp.ndarray", t2: "jnp.ndarray") -> tuple:
    """Get or create cached meshgrid for time arrays.

    For repeated calls with the same time arrays (common in optimization loops),
    this avoids recreating the same meshgrid ~23 times per iteration (once per phi).

    When called inside a JIT context (traced arrays), caching is skipped and
    meshgrid is created directly (the JIT will handle caching via tracing).

    Performance Optimization (Spec 006 - FR-010, T041):
    Increments hit/miss counters for cache monitoring.

    Parameters
    ----------
    t1 : jnp.ndarray
        First time array (1D).
    t2 : jnp.ndarray
        Second time array (1D).

    Returns
    -------
    tuple of jnp.ndarray
        ``(t1_grid, t2_grid)`` built with ``indexing="ij"``. When ``t1``/``t2``
        are not 1D, or are too large to cache, or are traced inside JIT, the
        inputs (or a freshly built meshgrid) are returned without caching.
    """
    global _meshgrid_cache, _cache_stats

    # Only cache 1D arrays that need meshgrid expansion
    if t1.ndim != 1 or t2.ndim != 1:
        return t1, t2

    # Don't cache large pooled data (element-wise matched, shouldn't mesh)
    # Use safe len check for JAX tracing compatibility
    try:
        if len(t1) > 2000:
            with _cache_lock:
                _cache_stats["skipped_large"] += 1  # T041: Track skipped large arrays
            return t1, t2
    except TypeError:
        # len() itself only fails for array-likes without a static shape
        # (traced arrays under jit still report shape[0], so len() succeeds
        # for them too — a >2000 traced array is counted above as
        # skipped_large, not here). Fall through to the hash-key attempt
        # below, which is what actually detects and counts JIT tracing via
        # t1_key/t2_key coming back None.
        pass

    # Try to create cache key - may fail inside JIT context
    t1_key = _get_array_hash_key(t1)
    t2_key = t1_key if t2 is t1 else _get_array_hash_key(t2)

    # If inside JIT context, skip caching and create meshgrid directly
    if t1_key is None or t2_key is None:
        with _cache_lock:
            _cache_stats["skipped_traced"] += 1
        t1_grid, t2_grid = jnp.meshgrid(t1, t2, indexing="ij")
        return t1_grid, t2_grid

    key = (t1_key, t2_key)

    with _cache_lock:
        if key in _meshgrid_cache:
            # Performance Optimization (Spec 001 - FR-002, T019): LRU - mark recent
            _meshgrid_cache.move_to_end(key)
            _cache_stats["hits"] += 1  # T041: Increment hit counter
            return _meshgrid_cache[key]
        _cache_stats["misses"] += 1  # T041: Increment miss counter

    # Create meshgrid outside the lock (pure XLA work — don't serialize it).
    t1_grid, t2_grid = jnp.meshgrid(t1, t2, indexing="ij")

    entry_bytes = int(t1_grid.nbytes) + int(t2_grid.nbytes)
    with _cache_lock:
        if entry_bytes > _MESHGRID_CACHE_MAX_BYTES:
            _cache_stats["skipped_large"] += 1
            return t1_grid, t2_grid
        # Performance Optimization (Spec 001 - FR-002, T020): LRU eviction, bounded by both
        # entry count and total cached bytes.
        if key not in _meshgrid_cache:
            cached_bytes = sum(int(a.nbytes) + int(b.nbytes) for a, b in _meshgrid_cache.values())
            while _meshgrid_cache and (
                len(_meshgrid_cache) >= _MESHGRID_CACHE_MAX_SIZE
                or cached_bytes + entry_bytes > _MESHGRID_CACHE_MAX_BYTES
            ):
                # Remove least recently used entry (first in OrderedDict)
                old1, old2 = _meshgrid_cache.popitem(last=False)[1]
                cached_bytes -= int(old1.nbytes) + int(old2.nbytes)
                _cache_stats["evictions"] += 1  # T041: Track evictions
        _meshgrid_cache[key] = (t1_grid, t2_grid)
    return t1_grid, t2_grid


def clear_meshgrid_cache() -> None:
    """Clear the meshgrid cache.

    Call this when switching between datasets or when memory is constrained.
    """
    global _meshgrid_cache
    with _cache_lock:
        _meshgrid_cache.clear()


# Performance Optimization (Spec 006 - FR-010, T042): Cache stats utility
def get_cache_stats() -> dict[str, int | float]:
    """Get meshgrid cache statistics.

    Performance Optimization (Spec 006 - FR-010, T042):
    Returns cache hit/miss statistics for monitoring and optimization.

    Returns
    -------
    dict
        Cache statistics with keys:

        - ``hits``: Number of cache hits.
        - ``misses``: Number of cache misses.
        - ``evictions``: Number of cache evictions.
        - ``skipped_large``: Arrays too large for caching.
        - ``skipped_traced``: Skipped due to JIT tracing.
        - ``hit_rate``: Cache hit rate (``hits / total lookups``).
        - ``cache_size``: Current number of cached entries.
        - ``max_cache_size``: Maximum number of entries the cache holds.
    """
    # Snapshot under the lock so the reported stats are a consistent view
    # (the documented lock guards every mutation of _cache_stats /
    # _meshgrid_cache; the read side must honor the same discipline).
    with _cache_lock:
        stats_snapshot = dict(_cache_stats)
        cache_size = len(_meshgrid_cache)

    total_lookups = stats_snapshot["hits"] + stats_snapshot["misses"]
    hit_rate = stats_snapshot["hits"] / total_lookups if total_lookups > 0 else 0.0

    return {
        **stats_snapshot,
        "hit_rate": hit_rate,
        "cache_size": cache_size,
        "max_cache_size": _MESHGRID_CACHE_MAX_SIZE,
    }


def reset_cache_stats() -> None:
    """Reset cache statistics counters.

    Performance Optimization (Spec 006 - FR-010):
    Call before benchmarking to get clean statistics.
    """
    global _cache_stats
    with _cache_lock:
        _cache_stats = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "skipped_large": 0,
            "skipped_traced": 0,
        }


# jax is an unconditional hard dependency (pyproject.toml); this flag is kept as
# a compat shim for readers such as xpcsjax.data.* rather than a constant
# computed from removed JAX_AVAILABLE internals.
jax_available = True


def _nearest_grid_index(time_grid: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
    """Index of the grid point nearest to each ``t`` (clamped to the grid).

    ``searchsorted(side="left")`` alone maps a time one ulp above ``k*dt`` to
    ``k + 1`` (a one-step integral error), so pick the closer of the two
    bracketing points. Valid for any monotonic grid; no division by ``dt``.
    """
    hi = jnp.clip(jnp.searchsorted(time_grid, t, side="left"), 0, time_grid.shape[0] - 1)
    lo = jnp.maximum(hi - 1, 0)
    return jnp.where(jnp.abs(t - time_grid[lo]) < jnp.abs(time_grid[hi] - t), lo, hi)


# Core physics computations with discrete numerical integration
# Note: _calculate_diffusion_coefficient_impl_jax, _calculate_shear_rate_impl_jax,
# and _create_time_integral_matrix_impl_jax are now imported from physics_utils.py
@jit
def _compute_g1_diffusion_core(
    params: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
    wavevector_q_squared_half_dt: float,
    dt: float,
    time_grid: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute diffusion contribution to g1 using reference implementation approach.

    Algorithm (following reference v1 exactly):
    1. Extract time array (t1 = t2 = t, same time points)
    2. Calculate D(t) = D₀ t^α + D_offset at each time point
    3. Create integral matrix using cumulative sums: matrix[i,j] = |∫D(t)dt from i to j|
    4. Compute g1[i,j] = exp(-wavevector_q_squared_half_dt * matrix[i,j])

    Physical model: g₁_diff[i,j] = exp[-q²/2 * dt * ∫|tᵢ-tⱼ| D(t')dt']
    Where: D(t) = D₀ t^α + D_offset
    And: wavevector_q_squared_half_dt = 0.5 * q² * dt (from configuration)

    FORMULA VERIFICATION (matches reference exactly):
    Reference: self.wavevector_q_squared_half_dt = 0.5 * self.wavevector_q_squared * self.dt
    Which is: wavevector_q_squared_half_dt = 0.5 * (q²) * dt

    Parameters
    ----------
    params : jnp.ndarray
        Physical parameters ``[D0, alpha, D_offset, ...]``.
    t1, t2 : jnp.ndarray
        Time grids (should be identical: ``t1 = t2 = t``). A 1D ``t1`` selects
        element-wise mode; a 2D ``t1`` selects matrix (meshgrid) mode.
    wavevector_q_squared_half_dt : float
        Pre-computed factor ``0.5 * q² * dt`` from configuration.
    dt : float
        Time step from experimental configuration (time per frame).
    time_grid : jnp.ndarray, optional
        Caller-provided time grid for cumulative trapezoid integration. When
        provided, used directly instead of building an internal grid. Required
        for element-wise mode to cover the full data time range.

    Returns
    -------
    jnp.ndarray
        Diffusion contribution to the g1 correlation function.
    """
    D0, alpha, D_offset = params[0], params[1], params[2]

    # P0-2: Dispatch element-wise mode based on dimensionality only (not size threshold).
    # 1D t1 = element-wise paired data; 2D t1 = meshgrid (NLSQ matrix mode).
    # The old `safe_len(t1) > 2000` heuristic caused small shards (<= 2000 pts)
    # to fall into matrix mode, producing wrong shapes.
    is_elementwise = t1.ndim == 1

    if is_elementwise:
        # ELEMENT-WISE MODE: Use cumulative trapezoid for accurate integration
        t1_arr = jnp.atleast_1d(t1)
        t2_arr = jnp.atleast_1d(t2)

        # P0-1: Use caller-provided time_grid instead of fixed 10001-point grid.
        # The old hardcoded MAX_GRID_SIZE=10001 truncated integrals for datasets
        # with t_max > 10000*dt, silently biasing g1 values.
        # Element-wise callers on the default paths provide time_grid. NLSQAdapter
        # reaches the fallback below with 1-D times and no time_grid; it rejects
        # data beyond (FALLBACK_TIME_GRID_SIZE - 1) * dt up front
        # (``_reject_times_outside_fallback_grid``).
        if time_grid is not None:
            time_grid_used = time_grid
        else:
            # Legacy fallback for direct calls: use static max size for JIT compat
            # T3-1: Use jnp.result_type(dt) to infer dtype from context instead of
            # hardcoding float64, which silently downcasts to float32 without X64.
            # NOTE: the eager try/except diagnostic that used to live here to
            # warn on silent truncation was dead code — this function is
            # always @jit, so t1_arr/t2_arr are abstract tracers at trace
            # time and float() unconditionally raises, landing in the
            # except branch on every call. Removed rather than kept as
            # theatre; callers should pass an explicit time_grid instead
            # (see model_for_cmaes in optimization/nlsq/core.py for real
            # callers threading one).
            grid_indices = jnp.arange(FALLBACK_TIME_GRID_SIZE, dtype=jnp.result_type(dt))
            time_grid_used = grid_indices * dt

        # Compute D(t) on grid and build cumulative trapezoid
        D_grid = _calculate_diffusion_coefficient_impl_jax(time_grid_used, D0, alpha, D_offset, dt)
        D_cumsum = _trapezoid_cumsum(D_grid)

        # Map times to the nearest grid index (FR-007: clamped to valid range)
        idx1 = _nearest_grid_index(time_grid_used, t1_arr)
        idx2 = _nearest_grid_index(time_grid_used, t2_arr)

        # Lookup integrals with smooth abs for gradient stability (FR-008).
        # P0-2: epsilon_abs=1e-12 (was 1e-20, below float32 precision).
        epsilon_abs = 1e-12
        D_integral = jnp.sqrt((D_cumsum[idx2] - D_cumsum[idx1]) ** 2 + epsilon_abs)

    else:
        # MATRIX MODE: Standard approach for small datasets or meshgrids
        # Step 1: Extract time array (t1 and t2 should be identical)
        # Handle all dimensionality cases: 0D (scalar), 1D arrays, and 2D meshgrids
        if t1.ndim == 2:
            # For meshgrid with indexing="ij": t1 varies along rows (axis 0), constant along columns
            # So extract first COLUMN to get unique t1 values
            time_array = t1[:, 0]  # Extract first column for unique t1 values
        else:
            # Handle 0-D (scalar), 1D, and other cases identically
            time_array = jnp.atleast_1d(t1)

        # Step 2: Calculate D(t) at each time point
        D_t = _calculate_diffusion_coefficient_impl_jax(time_array, D0, alpha, D_offset, dt)

        # Step 3: Create diffusion integral matrix using cumulative sums
        # This gives matrix[i,j] = |cumsum[i] - cumsum[j]| ≈ |∫D(t)dt from i to j|
        D_integral = _create_time_integral_matrix_impl_jax(D_t)

    # Step 4: Compute g1 correlation using log-space for numerical stability
    # This matches reference: g1 = exp(-wavevector_q_squared_half_dt * D_integral)
    #
    # LOG-SPACE CALCULATION FIX (Oct 2025):
    # Computing in log-space preserves precision across full dynamic range.
    # Old approach: clip(g1, 1e-10, 1.0) caused artificial plateaus (~16% of data)
    # New approach: clip in log-space, then exp() - no artificial plateaus
    log_g1 = -wavevector_q_squared_half_dt * D_integral

    # Clip in log-space to prevent numerical overflow/underflow
    # -700 → exp(-700) ≈ 1e-304 (near machine precision)
    # 0 → exp(0) = 1.0 (maximum physical value)
    log_g1_bounded = jnp.clip(log_g1, -700.0, 0.0)

    # Compute exponential — log_g1_bounded is already clipped to [-700, 0],
    # so jnp.exp is safe (no overflow risk).
    g1_result: jnp.ndarray = jnp.exp(log_g1_bounded)

    # P1-2: Removed jnp.minimum(g1_result, 1.0) — the log-space clip above
    # (jnp.clip(log_g1, -700, 0)) already guarantees g1 = exp(log_g1) ≤ 1.0.
    # The hard min killed gradients at g1=1.0 (diagonal elements), harming NUTS.
    return g1_result


@jit
def _compute_g1_shear_core(
    params: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
    phi: jnp.ndarray,
    sinc_prefactor: float,
    dt: float,
    time_grid: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute shear contribution to g1 using reference implementation approach.

    Algorithm (following reference v1 exactly):
    1. Extract time array (t1 = t2 = t, same time points)
    2. Calculate γ̇(t) = γ̇₀ t^β + γ̇_offset at each time point
    3. Create integral matrix using cumulative sums: matrix[i,j] = |∫γ̇(t)dt from i to j|
    4. Compute |sinc[i,j]| for each phi angle

    Physical model: g₁_shear = |sinc(Φ)| with sinc(Φ) = sin(πΦ)/(πΦ); c2 squares it
    Where: Φ = sinc_prefactor * cos(φ₀-φ) * ∫|tᵢ-tⱼ| γ̇(t') dt'
    And: γ̇(t) = γ̇₀ t^β + γ̇_offset
    And: sinc_prefactor = 0.5/π * q * L * dt (from configuration)

    FORMULA VERIFICATION (matches reference exactly):
    Reference: self.sinc_prefactor = 0.5 / np.pi * self.wavevector_q * self.stator_rotor_gap * self.dt
    Which is: sinc_prefactor = 0.5/π * q * L * dt
    Where L = stator_rotor_gap (sample-detector distance)

    Parameters
    ----------
    params : jnp.ndarray
        Physical parameters
        ``[D0, alpha, D_offset, gamma_dot_t0, beta, gamma_dot_t_offset, phi0]``.
        When fewer than 7 entries are present the static (no-shear) branch
        returns ones.
    t1, t2 : jnp.ndarray
        Time grids (should be identical: ``t1 = t2 = t``).
    phi : jnp.ndarray
        Scattering angles [degrees].
    sinc_prefactor : float
        Pre-computed factor ``0.5/π * q * L * dt`` from configuration.
    dt : float
        Time step from experimental configuration (time per frame).
    time_grid : jnp.ndarray, optional
        Caller-provided time grid for element-wise cumulative trapezoid
        integration; built internally when omitted.

    Returns
    -------
    jnp.ndarray
        Shear contribution to the g1 correlation function, ``|sinc(Φ)|``.
        Shape ``(n,)`` in element-wise mode, ``(n_phi, n_times, n_times)`` in
        matrix mode.
    """
    # Check params length - if < 7, we're in static mode (no shear)
    if params.shape[0] < 7:
        # Return ones matching input dimensionality (g1_shear = 1)
        if t1.ndim == 1:
            # Element-wise mode (flat arrays for heatmap generation):
            # return 1D ones to match g1_diff shape in _compute_g1_total_core
            return jnp.ones_like(t1)
        # Matrix mode: return (n_phi, n_times, n_times) to broadcast with g1_diff.
        # atleast_1d handles a 0-d scalar t1 the same way the general
        # (shear-active) branch below already does.
        t1_matrix = jnp.atleast_1d(t1)
        phi_array = jnp.atleast_1d(phi)
        n_phi = phi_array.shape[0]
        n_times = t1_matrix.shape[0]
        return jnp.ones((n_phi, n_times, n_times))

    gamma_dot_0, beta, gamma_dot_offset, phi0 = (
        params[3],
        params[4],
        params[5],
        params[6],
    )

    # P0-2: Dispatch element-wise mode based on dimensionality only (not size threshold).
    # Same rationale as _compute_g1_diffusion_core.
    is_elementwise = t1.ndim == 1

    if is_elementwise:
        # ELEMENT-WISE MODE: Use cumulative trapezoid for accurate integration
        t1_arr = jnp.atleast_1d(t1)
        t2_arr = jnp.atleast_1d(t2)

        # P0-1: Use caller-provided time_grid instead of fixed 10001-point grid.
        if time_grid is not None:
            time_grid_used = time_grid
        else:
            # T3-1: Use jnp.result_type(dt) instead of hardcoding float64.
            # NOTE: the eager try/except diagnostic that used to live here to
            # warn on silent truncation was dead code — this function is
            # always @jit, so t1_arr/t2_arr are abstract tracers at trace
            # time and float() unconditionally raises, landing in the
            # except branch on every call. Removed rather than kept as
            # theatre; callers should pass an explicit time_grid instead
            # (see model_for_cmaes in optimization/nlsq/core.py for real
            # callers threading one).
            grid_indices = jnp.arange(FALLBACK_TIME_GRID_SIZE, dtype=jnp.result_type(dt))
            time_grid_used = grid_indices * dt

        # Compute γ̇(t) on grid and build cumulative trapezoid
        gamma_grid = _calculate_shear_rate_impl_jax(
            time_grid_used, gamma_dot_0, beta, gamma_dot_offset, dt
        )
        gamma_cumsum = _trapezoid_cumsum(gamma_grid)

        # Map times to the nearest grid index (FR-007: clamped to valid range)
        idx1 = _nearest_grid_index(time_grid_used, t1_arr)
        idx2 = _nearest_grid_index(time_grid_used, t2_arr)

        # Lookup integrals with smooth abs for gradient stability (FR-008).
        # P0-2: epsilon_abs=1e-12 (was 1e-20, below float32 precision).
        epsilon_abs = 1e-12
        gamma_integral = jnp.sqrt((gamma_cumsum[idx2] - gamma_cumsum[idx1]) ** 2 + epsilon_abs)
        n_times = t1_arr.shape[0]

    else:
        # MATRIX MODE: Standard approach for small datasets or meshgrids
        # Step 1: Extract time array (t1 and t2 should be identical)
        # Handle all dimensionality cases: 0D (scalar), 1D arrays, and 2D meshgrids
        if t1.ndim == 2:
            # For meshgrid with indexing="ij": t1 varies along rows (axis 0), constant along columns
            # So extract first COLUMN to get unique t1 values
            time_array = t1[:, 0]  # Extract first column for unique t1 values
        else:
            # Handle 0-D (scalar), 1D, and other cases identically
            time_array = jnp.atleast_1d(t1)

        # Step 2: Calculate γ̇(t) at each time point
        gamma_t = _calculate_shear_rate_impl_jax(
            time_array,
            gamma_dot_0,
            beta,
            gamma_dot_offset,
            dt,
        )

        # Step 3: Create shear integral matrix using cumulative sums
        # This gives matrix[i,j] = |cumsum[i] - cumsum[j]| ≈ |∫γ̇(t)dt from i to j|
        # Create shear integral matrix using cumulative sums
        gamma_integral = _create_time_integral_matrix_impl_jax(gamma_t)
        n_times = time_array.shape[0]

    # Ensure phi is a 1D array regardless of input shape.
    # Handles (1, 1, 1, 23), (23,), scalar, etc. uniformly.
    # reshape(-1) avoids a Python while loop that would cause JIT retracing.
    phi_array = jnp.asarray(phi, dtype=jnp.result_type(phi)).reshape(-1)
    n_phi = phi_array.shape[0]

    if is_elementwise:
        # ELEMENT-WISE MODE: phi, gamma_integral are all 1D arrays (n,)
        # Each element i has its own phi[i] value (per-angle scaling)
        # Compute phase: Φ[i] = sinc_prefactor × cos(φ₀-phi[i]) × gamma_integral[i]

        # Element-wise computation (no broadcasting needed!)
        angle_diff = jnp.deg2rad(phi0 - phi_array)  # shape: (n,)
        cos_term = jnp.cos(angle_diff)  # shape: (n,)
        prefactor = sinc_prefactor * cos_term  # shape: (n,)
        phase = prefactor * gamma_integral  # shape: (n,)

        # |g1_shear|: only g1**2 enters c2, so the modulus keeps g1 in [0, 1]
        shear_result: jnp.ndarray = jnp.abs(safe_sinc(phase))  # shape: (n,)

    else:
        # MATRIX MODE: Use vmap over phi to avoid O(n_phi × N²) peak memory.
        # Broadcasting would create a (n_phi, n_times, n_times) 3D tensor in one
        # shot — for n_phi=23, N=1001 that is 23 × 10^6 = 23M elements (~185 MB).
        # vmap applies the single-phi kernel sequentially-but-fused by XLA, keeping
        # peak working memory at O(N²) while returning the stacked (n_phi, N, N) result.

        # Ensure gamma_integral has the expected 2D shape
        if gamma_integral.ndim != 2:
            raise ValueError(
                f"gamma_integral should be 2D, got shape {gamma_integral.shape}",
            )

        def _shear_for_one_phi(phi_scalar: jnp.ndarray) -> jnp.ndarray:
            """Compute |sinc(Φ)| for a single phi angle. Shape: (n_times, n_times)."""
            angle_diff = jnp.deg2rad(phi0 - phi_scalar)
            prefactor = sinc_prefactor * jnp.cos(angle_diff)
            phase = prefactor * gamma_integral  # (n_times, n_times)
            result: jnp.ndarray = jnp.abs(safe_sinc(phase))
            return result

        # vmap over the phi array axis — each call gets a scalar phi element
        shear_result = vmap(_shear_for_one_phi)(phi_array)  # (n_phi, n_times, n_times)

    return shear_result


@jit
def _compute_g1_total_core(
    params: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
    phi: jnp.ndarray,
    wavevector_q_squared_half_dt: float,
    sinc_prefactor: float,
    dt: float,
    time_grid: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute total g1 correlation function as product of diffusion and shear.

    Following reference implementation:
    g₁_total[phi, i, j] = g₁_diffusion[i, j] × g₁_shear[phi, i, j]

    Physical constraint: 0 < g₁(t) ≤ 1

    Parameters
    ----------
    params : jnp.ndarray
        Physical parameters
        ``[D0, alpha, D_offset, gamma_dot_t0, beta, gamma_dot_t_offset, phi0]``.
    t1, t2 : jnp.ndarray
        Time grids (should be identical: ``t1 = t2 = t``).
    phi : jnp.ndarray
        Scattering angles [degrees].
    wavevector_q_squared_half_dt : float
        Pre-computed factor ``0.5 * q² * dt`` from configuration.
    sinc_prefactor : float
        Pre-computed factor ``0.5/π * q * L * dt`` from configuration.
    dt : float
        Time step from experimental configuration (time per frame).
    time_grid : jnp.ndarray, optional
        Caller-provided time grid for element-wise cumulative trapezoid;
        threaded through to the diffusion/shear core functions.

    Returns
    -------
    jnp.ndarray
        Total g1 correlation function with shape ``(n_phi, n_times, n_times)``
        in matrix mode or ``(n_total,)`` in element-wise mode, with a lower
        floor of ``1e-10`` applied for log-safety.
    """
    # Compute diffusion contribution
    g1_diff = _compute_g1_diffusion_core(
        params, t1, t2, wavevector_q_squared_half_dt, dt, time_grid=time_grid
    )

    # Compute shear contribution
    g1_shear = _compute_g1_shear_core(params, t1, t2, phi, sinc_prefactor, dt, time_grid=time_grid)

    # CRITICAL FIX (Nov 2025): Handle element-wise vs matrix mode
    # Element-wise mode: both g1_diff and g1_shear are 1D (shape (n,))
    # Matrix mode: g1_diff is 2D (n_times, n_times), g1_shear is 3D (n_phi, n_times, n_times)
    # Note: the element-wise branch supports multi-angle batches too — each
    # element carries its own phi[i] (see _compute_g1_shear_core's
    # per-element angle_diff), it is not restricted to a single angle.
    is_elementwise = g1_diff.ndim == 1 and g1_shear.ndim == 1

    if is_elementwise:
        # ELEMENT-WISE MODE: Simple element-wise multiplication
        # g1_diff: (n,), g1_shear: (n,) → g1_total: (n,)
        g1_total = g1_diff * g1_shear
    else:
        # MATRIX MODE: Broadcast diffusion term to match shear dimensions
        # g1_diff: (n_times, n_times) → (n_phi, n_times, n_times) via broadcast
        n_phi = g1_shear.shape[0]
        g1_diff_broadcasted = jnp.broadcast_to(
            g1_diff[None, :, :],
            (n_phi, g1_diff.shape[0], g1_diff.shape[1]),
        )
        # g₁_total[phi, i, j] = g₁_diffusion[i, j] × g₁_shear[phi, i, j]
        g1_total = g1_diff_broadcasted * g1_shear

    # P1-2: Keep only gradient-safe lower floor (prevents log(0)).
    # Upper clip removed — g1_diff is already bounded ≤ 1.0 from log-space clip,
    # and g1_shear (|sinc|) is naturally bounded ≤ 1.0. Hard upper clips kill
    # gradients at the boundary, harming NUTS exploration.
    # jnp.maximum applies the gradient-safe floor; the outer jnp.where keeps
    # NaN un-floored so it propagates instead of being silently replaced by
    # epsilon (NaN > epsilon is False under IEEE-754, which would otherwise
    # mask a divergent trial as a plausible finite value).
    epsilon = 1e-10
    g1_bounded: jnp.ndarray = jnp.where(
        jnp.isnan(g1_total), g1_total, jnp.maximum(g1_total, epsilon)
    )

    return g1_bounded


@jit
def _compute_g2_scaled_core(
    params: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
    phi: jnp.ndarray,
    wavevector_q_squared_half_dt: float,
    sinc_prefactor: float,
    contrast: float,
    offset: float,
    dt: float,
) -> jnp.ndarray:
    r"""Evaluate the core homodyne equation g₂ = offset + contrast × [g₁]².

    The homodyne scattering equation is g₂ = 1 + β×g₁², where the baseline "1"
    is the constant background. In our implementation, this baseline is included
    in the offset parameter (offset ≈ 1.0 for physical measurements).

    For theoretical fits: Use offset=1.0, contrast=1.0 to get g₂ = 1 + g₁².
    For experimental fits: offset and contrast are free parameters centered around 1.0 and 0.5.

    Physical constraint: 0.5 < g2 ≤ 2.5 (enforced via parameter bounds, not by
    clipping g2 here — a hard clip would kill gradients at the boundaries).

    Parameters
    ----------
    params : jnp.ndarray
        Physical parameters
        ``[D0, alpha, D_offset, gamma_dot_t0, beta, gamma_dot_t_offset, phi0]``.
    t1, t2 : jnp.ndarray
        Time points for correlation calculation.
    phi : jnp.ndarray
        Scattering angles [degrees].
    wavevector_q_squared_half_dt : float
        Pre-computed factor ``0.5 * q² * dt`` from configuration.
    sinc_prefactor : float
        Pre-computed factor ``0.5/π * q * L * dt`` from configuration.
    contrast : float
        Contrast parameter (β in literature), typically in ``[0, 1]``.
    offset : float
        Baseline level (includes the "1" from physics), typically ~1.0.
    dt : float
        Time step from experimental configuration (time per frame) [seconds].

    Returns
    -------
    jnp.ndarray
        g2 correlation function with the per-angle scaling applied.
    """
    g1 = _compute_g1_total_core(
        params,
        t1,
        t2,
        phi,
        wavevector_q_squared_half_dt,
        sinc_prefactor,
        dt,
    )

    # Homodyne physics: g₂ = offset + contrast × [g₁]²
    # The baseline "1" is included in the offset parameter (offset ≈ 1.0 for physical data)
    return offset + contrast * g1**2

    # P0-3: Removed hard jnp.clip(g2, 0.5, 2.5) — it kills gradients at boundaries.
    # For NLSQ (TRF optimizer), the bounds are enforced via parameter bounds, not g2 clipping.
    # For NUTS/MCMC, hard clips create zero-gradient plateaus that stall the sampler.
    # Physical range (0.5-2.5) is enforced through parameter priors instead.


# =============================================================================
# COMPATIBILITY WRAPPER FUNCTIONS
# =============================================================================
# Re-export diagonal correction from unified module for backward compatibility.
# See xpcsjax/core/diagonal_correction.py for the canonical implementation.
from xpcsjax.core.diagonal_correction import (  # noqa: F401, E402
    apply_diagonal_correction,
    apply_diagonal_correction_batch,
)


def compute_g1_diffusion(
    params: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
    q: float,
    dt: float | None = None,
    time_grid: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute the g1 diffusion contribution using a configuration ``dt``.

    Wraps :func:`_compute_g1_diffusion_core`, building (and caching) the time
    meshgrid and the ``0.5 * q² * dt`` factor before delegating.

    IMPORTANT: The ``dt`` parameter MUST come from configuration. There is no
    fallback estimation — explicit ``dt`` is required for correct physics
    (mirrors ``compute_g1_shear``/``compute_g1_total``/``compute_g2_scaled``).

    Parameters
    ----------
    params : jnp.ndarray
        Physical parameters ``[D0, alpha, D_offset, ...]``.
    t1, t2 : jnp.ndarray
        Time grids (should be identical: ``t1 = t2 = t``).
    q : float
        Scattering wave vector magnitude [Å⁻¹].
    dt : float, optional
        Time step from configuration [s] (required; None raises).
    time_grid : jnp.ndarray, optional
        Full 1D time grid covering the real data range, forwarded to
        :func:`_compute_g1_diffusion_core` for element-wise (large ``t1``)
        callers. Without it, element-wise mode falls back to a hardcoded
        10001-point grid that silently truncates the integral for datasets
        spanning more than 10000 lag steps. Ignored in matrix mode.

    Returns
    -------
    jnp.ndarray
        Diffusion contribution to the g1 correlation function.

    Raises
    ------
    ValueError
        If ``dt`` is None — the ``0.5 * q² * dt`` factor is dt-dependent and
        there is no safe default frame rate.

    Notes
    -----
    Output layout depends on the time-axis shapes (see :func:`get_cached_meshgrid`):

    * 1-D ``t1``/``t2`` with at most 2000 points are expanded to an ``indexing="ij"``
      meshgrid, so the result is the matrix ``g1[t1_i, t2_j]``.
    * 1-D ``t1``/``t2`` with MORE than 2000 points are NOT expanded: they are read as
      paired element-wise samples (one g1 value per ``(t1[i], t2[i])``), and the
      result has one entry per pair. Pass ``time_grid`` with the full time axis
      for such inputs.
    * 2-D ``t1``/``t2`` are used as given (an explicit meshgrid); callers needing
      matrix output for more than 2000 times must pass 2-D grids.

    The 2000-point cutoff is a heuristic on the length of the 1-D inputs, not a
    flag; ``compute_g2_scaled`` additionally rebuilds the meshgrid itself.
    """
    # Handle 1D time arrays by creating meshgrids (cached for performance)
    # The cache avoids recreating the same meshgrid ~23 times per iteration (once per phi)
    t1, t2 = get_cached_meshgrid(t1, t2)

    # dt is REQUIRED — mirrors compute_g1_shear/compute_g1_total/compute_g2_scaled's
    # policy. Raise explicitly on a Python-level None (before tracing) rather than
    # silently estimating from time-array spacing, which would produce physically
    # wrong fits without warning.
    if dt is None:
        raise ValueError(
            "compute_g1_diffusion: dt must be provided explicitly (seconds). "
            "The 0.5*q^2*dt factor is dt-dependent; there is no safe default frame rate."
        )
    dt_value = dt

    # Compute the pre-computed factor using configuration dt
    wavevector_q_squared_half_dt = 0.5 * (q**2) * dt_value

    return jnp.asarray(
        _compute_g1_diffusion_core(
            params, t1, t2, wavevector_q_squared_half_dt, dt_value, time_grid=time_grid
        )
    )


def compute_g1_shear(
    params: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
    phi: jnp.ndarray,
    q: float,
    L: float,
    dt: float | None,
    time_grid: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute the g1 shear contribution using a configuration ``dt``.

    Wraps :func:`_compute_g1_shear_core`, building (and caching) the time
    meshgrid and the ``0.5/π * q * L * dt`` sinc prefactor before delegating.

    IMPORTANT: The ``dt`` parameter MUST come from configuration. There is no
    fallback estimation — explicit ``dt`` is required for correct physics.

    Parameters
    ----------
    params : jnp.ndarray
        Physical parameters
        ``[D0, alpha, D_offset, gamma_dot_t0, beta, gamma_dot_t_offset, phi0]``.
    t1, t2 : jnp.ndarray
        Time grids (should be identical: ``t1 = t2 = t``).
    phi : jnp.ndarray
        Scattering angles [degrees].
    q : float
        Scattering wave vector magnitude [Å⁻¹].
    L : float
        Sample-detector distance (stator_rotor_gap) [Å].
    dt : float
        Time step from configuration [s] (required).
    time_grid : jnp.ndarray, optional
        Full 1D time grid covering the real data range, forwarded to
        :func:`_compute_g1_shear_core` for element-wise (large ``t1``)
        callers. Without it, element-wise mode falls back to a hardcoded
        10001-point grid that silently truncates the integral for datasets
        spanning more than 10000 lag steps. Ignored in matrix mode.

    Returns
    -------
    jnp.ndarray
        Shear contribution to the g1 correlation function, ``|sinc(Φ)|``.

    Raises
    ------
    TypeError
        If ``dt`` is None (no longer accepted).
    ValueError
        If ``dt <= 0`` or not finite.

    Notes
    -----
    ``dt`` validation is performed by the caller (the residual function)
    before JIT compilation to avoid JAX tracing issues.

    Output layout depends on the time-axis shapes (see :func:`get_cached_meshgrid`):
    1-D ``t1``/``t2`` with at most 2000 points are expanded to an ``indexing="ij"``
    meshgrid (matrix output); 1-D inputs with MORE than 2000 points are NOT expanded
    and are read as paired element-wise samples, one value per ``(t1[i], t2[i])``
    (pass ``time_grid`` with the full time axis); 2-D inputs are used as given, so
    callers needing matrix output above 2000 times must pass an explicit 2-D
    meshgrid. The cutoff is a heuristic on the 1-D length, not a flag.
    """
    # Note: dt validation moved to caller to avoid JAX tracing issues.
    # The residual function validates dt before JIT compilation.
    # If dt validation is needed here, it must be done before the function is traced.

    # dt is REQUIRED — the sinc prefactor (0.5/π * q * L * dt) is dt-dependent and
    # there is no safe default frame rate (mirrors compute_g1_total's policy). Raise
    # explicitly on a Python-level None (before tracing) instead of letting the
    # arithmetic below fail with a cryptic "float * NoneType" deep in the kernel.
    if dt is None:
        raise TypeError(
            "compute_g1_shear: dt must be provided explicitly (seconds). "
            "The sinc prefactor is dt-dependent; there is no safe default frame rate."
        )

    # Handle 1D time arrays by creating meshgrids (cached for performance)
    t1, t2 = get_cached_meshgrid(t1, t2)

    # Compute the physics factor using configuration dt
    sinc_prefactor = 0.5 / PI * q * L * dt

    return jnp.asarray(
        _compute_g1_shear_core(params, t1, t2, phi, sinc_prefactor, dt, time_grid=time_grid)
    )


def compute_g1_total(
    params: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
    phi: jnp.ndarray,
    q: float,
    L: float,
    dt: float | None,
    time_grid: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute the total g1 (diffusion × shear) using a configuration ``dt``.

    Wraps :func:`_compute_g1_total_core`, building (and caching) the time
    meshgrid and both physics factors before delegating.

    IMPORTANT: The ``dt`` parameter MUST come from configuration. There is no
    fallback estimation — explicit ``dt`` is required for correct physics.

    Parameters
    ----------
    params : jnp.ndarray
        Physical parameters
        ``[D0, alpha, D_offset, gamma_dot_t0, beta, gamma_dot_t_offset, phi0]``.
    t1, t2 : jnp.ndarray
        Time grids (should be identical: ``t1 = t2 = t``).
    phi : jnp.ndarray
        Scattering angles [degrees].
    q : float
        Scattering wave vector magnitude [Å⁻¹].
    L : float
        Sample-detector distance (stator_rotor_gap) [Å].
    dt : float or None
        Time step from configuration [s] (required; None raises).
    time_grid : jnp.ndarray, optional
        Full 1D time grid covering the real data range, forwarded to
        :func:`_compute_g1_total_core` for element-wise (large ``t1``)
        callers. Without it, element-wise mode falls back to a hardcoded
        10001-point grid that silently truncates the integral for datasets
        spanning more than 10000 lag steps. Ignored in matrix mode.

    Returns
    -------
    jnp.ndarray
        Total g1 correlation function. Matrix mode (1-D inputs of at most 2000
        points, or explicit 2-D grids) gives ``(n_phi, n_times, n_times)``;
        element-wise mode (1-D inputs of more than 2000 points) gives one value per
        paired ``(t1[i], t2[i])`` sample. See Notes.

    Raises
    ------
    ValueError
        If ``dt`` is None — physics factors are dt-dependent and there is no
        safe default frame rate.

    Notes
    -----
    Output layout depends on the time-axis shapes (see :func:`get_cached_meshgrid`):

    * 1-D ``t1``/``t2`` with at most 2000 points are expanded to an ``indexing="ij"``
      meshgrid, so the result is the matrix ``g1[t1_i, t2_j]``.
    * 1-D ``t1``/``t2`` with MORE than 2000 points are NOT expanded: they are read as
      paired element-wise samples (one g1 value per ``(t1[i], t2[i])``), and the
      result has one entry per pair. Pass ``time_grid`` with the full time axis
      for such inputs.
    * 2-D ``t1``/``t2`` are used as given (an explicit meshgrid); callers needing
      matrix output for more than 2000 times must pass 2-D grids.

    The 2000-point cutoff is a heuristic on the length of the 1-D inputs, not a
    flag; ``compute_g2_scaled`` additionally rebuilds the meshgrid itself.
    """
    # Note: dt validation moved to caller to avoid JAX tracing issues.
    # The residual function validates dt before JIT compilation.
    # If dt validation is needed here, it must be done before the function is traced.

    # Handle 1D time arrays by creating meshgrids (cached for performance)
    t1, t2 = get_cached_meshgrid(t1, t2)

    # Compute physics factors using configuration dt.
    # P2-R6-03: dt is REQUIRED — physics factors (sinc prefactor, q^2*dt) are
    # dt-dependent and there is no safe default frame rate across beamlines.
    # Raising here (on a Python-level None, before tracing) rather than silently
    # substituting a value prevents physically wrong fits from passing unnoticed.
    if dt is None:
        raise ValueError(
            "compute_g1_total: dt must be provided explicitly (seconds). "
            "Physics factors are dt-dependent; there is no safe default frame rate."
        )
    dt_value = dt
    wavevector_q_squared_half_dt = 0.5 * (q**2) * dt_value
    sinc_prefactor = 0.5 / PI * q * L * dt_value

    return jnp.asarray(
        _compute_g1_total_core(
            params,
            t1,
            t2,
            phi,
            wavevector_q_squared_half_dt,
            sinc_prefactor,
            dt_value,
            time_grid=time_grid,
        )
    )


def validate_public_time_inputs(t1: Any, t2: Any, dt: Any) -> None:
    """Reject ``dt`` and ``(t1, t2)`` that the g2 kernel would silently misread.

    Only concrete (non-traced) values are checked, so jitted/vmapped callers are
    unaffected; the low-level kernels keep their documented preconditions. ``dt`` must be
    a positive finite number (``dt <= 0`` gives a flat 1.5 correlation, NaN gives all
    NaN). ``t1`` and ``t2`` must be one time axis (the kernel reads the axis from ``t1``
    only), by the same rule as the NLSQ entries
    (:func:`xpcsjax.optimization.nlsq.data_prep.require_single_time_axis`). Unlike the
    NLSQ kernel in ``physics_nlsq`` (which evaluates a single ``t1 != t2`` point and is
    fed element-wise pooled rows, so it is left alone), this kernel ignores ``t2``
    for any axis length, including one point, so every mismatch is rejected.

    Raises
    ------
    ValueError
        If ``dt`` is not a positive finite number.
    NLSQTimeAxisError
        If ``t1`` and ``t2`` hold different times, or a 2-D grid is not ``indexing="ij"``.
    """
    if not isinstance(dt, jax.core.Tracer):
        try:
            dt_value = float(dt)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"dt must be a positive finite number, got {dt!r}") from exc
        if not (np.isfinite(dt_value) and dt_value > 0.0):
            raise ValueError(f"dt must be a positive finite number, got {dt!r}")
    if isinstance(t1, jax.core.Tracer) or isinstance(t2, jax.core.Tracer):
        return
    a, b = np.asarray(t1), np.asarray(t2)
    if a.size and b.size:
        # Local import: optimization depends on core, not the reverse, at import time.
        from xpcsjax.optimization.nlsq.data_prep import require_single_time_axis

        require_single_time_axis(
            {"t1": a, "t2": b, "g2": a, "dt": None if isinstance(dt, jax.core.Tracer) else dt}
        )


def compute_g2_scaled(
    params: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
    phi: jnp.ndarray,
    q: float,
    L: float,
    contrast: float,
    offset: float,
    dt: float | None,
) -> jnp.ndarray:
    """Compute the scaled g2 correlation using a configuration ``dt``.

    Wraps :func:`_compute_g2_scaled_core`, building (and caching) the time
    meshgrid and both physics factors before delegating. This is the public
    homodyne forward model entry point.

    IMPORTANT: The ``dt`` parameter MUST come from configuration. There is no
    fallback estimation — explicit ``dt`` is required for correct physics.

    Parameters
    ----------
    params : jnp.ndarray
        Physical parameters
        ``[D0, alpha, D_offset, gamma_dot_t0, beta, gamma_dot_t_offset, phi0]``.
    t1, t2 : jnp.ndarray
        Time points for correlation calculation.
    phi : jnp.ndarray
        Scattering angles [degrees].
    q : float
        Scattering wave vector magnitude [Å⁻¹].
    L : float
        Sample-detector distance (stator_rotor_gap) [Å].
    contrast : float
        Contrast parameter (β in literature).
    offset : float
        Baseline offset.
    dt : float or None
        Time step from configuration [s] (required; None raises).

    Returns
    -------
    jnp.ndarray
        g2 correlation function with the per-angle scaling applied.

    Raises
    ------
    ValueError
        If ``dt`` is None — physics factors are dt-dependent and there is no
        safe default frame rate.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> params = jnp.array([100.0, 0.0, 10.0])  # static diffusion
    >>> t = jnp.array([0.0, 0.1, 0.2])
    >>> phi = jnp.array([0.0])
    >>> g2 = compute_g2_scaled(params, t, t, phi, q=0.01, L=2e6,
    ...                        contrast=0.5, offset=1.0, dt=0.1)
    >>> g2.shape
    (1, 3, 3)
    """
    # Concrete dt / time axes are validated here; traced values skip the check (see
    # validate_public_time_inputs), and the residual function still validates dt before JIT.
    if dt is not None:
        validate_public_time_inputs(t1, t2, dt)

    # Handle 1D time arrays by creating meshgrids (cached for performance).
    # get_cached_meshgrid may skip meshgrid for large 1D arrays (>2000 elements,
    # assumed to be element-wise matched pooled data). For the public API we
    # always need 2D matrix output, so fall back to explicit meshgrid.
    t1, t2 = get_cached_meshgrid(t1, t2)
    if t1.ndim == 1 and t2.ndim == 1:
        t1, t2 = jnp.meshgrid(t1, t2, indexing="ij")

    # Compute physics factors using configuration dt.
    # P2-R6-03: dt is REQUIRED — physics factors are dt-dependent and there is no
    # safe default frame rate. Raise (on a Python-level None, before tracing) rather
    # than silently substituting a value that yields physically wrong fits.
    if dt is None:
        raise ValueError(
            "compute_g2_scaled: dt must be provided explicitly (seconds). "
            "Physics factors are dt-dependent; there is no safe default frame rate."
        )
    dt_value = dt
    wavevector_q_squared_half_dt = 0.5 * (q**2) * dt_value
    sinc_prefactor = 0.5 / PI * q * L * dt_value

    return jnp.asarray(
        _compute_g2_scaled_core(
            params,
            t1,
            t2,
            phi,
            wavevector_q_squared_half_dt,
            sinc_prefactor,
            contrast,
            offset,
            dt_value,
        )
    )


@partial(jit, static_argnums=(4, 5, 8))
def compute_g2_scaled_with_factors(
    params: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
    phi: jnp.ndarray,
    wavevector_q_squared_half_dt: float,
    sinc_prefactor: float,
    contrast: float,
    offset: float,
    dt: float,
) -> jnp.ndarray:
    """JIT-optimized g2 computation using pre-computed physics factors.

    This is the hybrid architecture functional core - accepts pre-computed
    factors directly, avoiding runtime computation. Suitable for use with
    HomodyneModel where factors are computed once at initialization.

    Parameters
    ----------
    params : jnp.ndarray
        Physical parameters
        ``[D0, alpha, D_offset, gamma_dot_t0, beta, gamma_dot_t_offset, phi0]``.
    t1, t2 : jnp.ndarray
        Time grids for correlation calculation.
    phi : jnp.ndarray
        Scattering angles [degrees].
    wavevector_q_squared_half_dt : float
        Pre-computed factor ``0.5 * q² * dt``.
    sinc_prefactor : float
        Pre-computed factor ``q * L * dt / 2π``.
    contrast : float
        Contrast parameter (β in literature).
    offset : float
        Baseline offset.
    dt : float
        Time step from experimental configuration (time per frame) [seconds].

    Returns
    -------
    jnp.ndarray
        g2 correlation function with the per-angle scaling applied.

    Notes
    -----
    This function is JIT-compiled for maximum performance. Use with
    HomodyneModel for best results.
    """
    # Handle 1D time arrays by creating meshgrids.
    # This function is only called from the NLSQ path (HomodyneModel), which
    # always passes 2D grids. The 1D branch is a safety net for external
    # callers passing 1D time vectors.
    if t1.ndim == 1 and t2.ndim == 1:
        t1, t2 = jnp.meshgrid(t1, t2, indexing="ij")

    # Call core computation with pre-computed factors
    return jnp.asarray(
        _compute_g2_scaled_core(
            params,
            t1,
            t2,
            phi,
            wavevector_q_squared_half_dt,
            sinc_prefactor,
            contrast,
            offset,
            dt,
        )
    )


@partial(jit, static_argnums=(6, 7, 10))
def _compute_chi_squared_jit(
    params: jnp.ndarray,
    data: jnp.ndarray,
    sigma: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
    phi: jnp.ndarray,
    q: float,
    L: float,
    contrast: float,
    offset: float,
    dt: float,
) -> jnp.ndarray:
    """Compute chi-squared goodness of fit.

    χ² = Σᵢ [(data_i - theory_i) / σᵢ]²

    Parameters
    ----------
    params : jnp.ndarray
        Physical parameters.
    data : jnp.ndarray
        Experimental correlation data.
    sigma : jnp.ndarray
        Measurement uncertainties. Non-positive entries are treated as masked
        (replaced with ``inf``) so they contribute zero to the sum.
    t1, t2 : jnp.ndarray
        Time grids.
    phi : jnp.ndarray
        Angle grid [degrees].
    q : float
        Wave vector magnitude [Å⁻¹].
    L : float
        Sample-detector distance [Å].
    contrast : float
        Contrast scaling parameter.
    offset : float
        Baseline offset scaling parameter.
    dt : float
        Time step from configuration [s].

    Returns
    -------
    jnp.ndarray
        Scalar chi-squared value.
    """
    theory = compute_g2_scaled(params, t1, t2, phi, q, L, contrast, offset, dt)
    # Guard against zero sigma: replace with inf so residual becomes 0 for masked pixels
    # (finite / inf = 0, so zero-sigma points contribute nothing to chi-squared).
    safe_sigma = jnp.where(sigma > 0, sigma, jnp.inf)
    # Select (not multiply) so NaN data under a masked sigma stays masked (NaN / inf is NaN).
    residuals = jnp.where(jnp.isfinite(sigma) & (sigma > 0), (data - theory) / safe_sigma, 0.0)
    return jnp.sum(residuals**2)


def compute_chi_squared(
    params: jnp.ndarray,
    data: jnp.ndarray,
    sigma: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
    phi: jnp.ndarray,
    q: float,
    L: float,
    contrast: float,
    offset: float,
    dt: float,
) -> jnp.ndarray:
    """Compute chi-squared goodness of fit (public entry).

    Checks the concrete ``dt`` and ``(t1, t2)`` with
    :func:`validate_public_time_inputs`, then evaluates the jitted
    ``_compute_chi_squared_jit`` (which ``gradient_chi2`` / ``hessian_chi2`` differentiate
    directly, so tracing and autodiff are unaffected). Parameters and return value are
    those of :func:`_compute_chi_squared_jit`.

    Raises
    ------
    ValueError
        If ``dt`` is not a positive finite number.
    NLSQTimeAxisError
        If ``t1`` and ``t2`` hold different times.
    """
    validate_public_time_inputs(t1, t2, dt)
    return _compute_chi_squared_jit(params, data, sigma, t1, t2, phi, q, L, contrast, offset, dt)


# Automatic differentiation functions with intelligent fallback
# These will work with either JAX or NumPy fallbacks
# Pre-JIT compiled for 50-100x faster first call (avoids compilation overhead)
gradient_g2 = jit(
    jacobian(compute_g2_scaled, argnums=0)
)  # Jacobian w.r.t. params (g2 is array-valued)
hessian_g2 = jit(hessian(compute_g2_scaled, argnums=0))  # Hessian w.r.t. params

# _compute_chi_squared_jit pins args (6, 7, 10) = q, L, dt as static; the outer jit
# must declare the SAME static_argnums or it would forward them as tracers into
# the inner static-arg jit (raising "Non-hashable static arguments").
gradient_chi2 = jit(
    grad(_compute_chi_squared_jit, argnums=0), static_argnums=(6, 7, 10)
)  # Gradient of chi-squared
hessian_chi2 = jit(
    hessian(_compute_chi_squared_jit, argnums=0), static_argnums=(6, 7, 10)
)  # Hessian of chi-squared


# Export main functions
__all__ = [
    "jax_available",
    "compute_g1_diffusion",
    "compute_g1_shear",
    "compute_g1_total",
    "compute_g2_scaled",
    "compute_chi_squared",
    "gradient_g2",
    "hessian_g2",
    "gradient_chi2",
    "hessian_chi2",
]
