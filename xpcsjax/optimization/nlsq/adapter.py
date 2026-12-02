"""NLSQ Adapter using CurveFit class for homodyne optimization.

Role and When to Use
--------------------

**NLSQAdapter** (this module) is the **recommended adapter** for:
- Standard optimizations (static_isotropic mode)
- Small to medium datasets (< 10M points)
- Multi-start optimization (model caching provides 3-5× speedup)
- Performance-critical workflows requiring JIT compilation

Use **NLSQWrapper** instead for:
- Complex optimizations requiring full anti-degeneracy integration
- laminar_flow mode with many phi angles (> 6)
- Large datasets (> 100M points) requiring streaming/chunking strategies
- Custom transforms or advanced recovery mechanisms

**Key Differences:**

* Model caching: NLSQAdapter=Built-in, NLSQWrapper=None
* JIT compilation: NLSQAdapter=Auto, NLSQWrapper=Manual
* Anti-degeneracy layers: NLSQAdapter=Via the injected AntiDegeneracyController, NLSQWrapper=Full
* Recovery system: NLSQAdapter=NLSQ native, NLSQWrapper=3-attempt
* Streaming support: NLSQAdapter=Via NLSQ, NLSQWrapper=Full custom

**Decision Guide:**

1. If you need maximum speed for multi-start optimization: Use NLSQAdapter
2. If you need robust streaming for 100M+ points: Use NLSQWrapper
3. If you need full anti-degeneracy control: Use NLSQWrapper
4. Default recommendation for new code: Use NLSQAdapter (via use_adapter=True)

This module provides a modern adapter layer between homodyne's optimization API
and the NLSQ package's CurveFit class, leveraging:
- CurveFit class for JIT compilation caching
- Model instance caching (WeakValueDictionary) for multi-start speedup
- xpcsjax's own memory-aware strategy selection
- Built-in stability and recovery systems
- Runtime fallback to NLSQWrapper on failure

This is the recommended integration path for NLSQ.

Key Features:
- Model caching: 3-5× speedup for multi-start optimization
- JIT compilation: 2-3× speedup for single fits
- Automatic workflow selection based on dataset size and memory
- Native NLSQ stability and recovery systems
- Integration with homodyne's anti-degeneracy defense system
- Backward-compatible interface with NLSQWrapper.fit()
- Automatic fallback to NLSQWrapper when adapter fails

Migration Guide:
- Replace NLSQWrapper with NLSQAdapter
- Set use_adapter=True in fit_nlsq_jax() (default)
- Anti-degeneracy layers work unchanged

References
----------
- NLSQ Package: https://github.com/imewei/NLSQ
- Architecture: See CLAUDE.md for NLSQ integration details
"""

from __future__ import annotations

import time
import weakref
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import RLock
from typing import TYPE_CHECKING, Any

import numpy as np

from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.nlsq.adapter_base import (
    PER_ANGLE_SCALING_REMOVED_MSG,
    NLSQAdapterBase,
)
from xpcsjax.optimization.nlsq.covariance import finalize_covariance
from xpcsjax.optimization.nlsq.parameter_utils import (
    ResolvedPhysicalParameters,
    failed_fit_vector,
    reject_held_scaling,
    resolve_physical_for_direct_call,
    restore_by_mask_jax,
    restore_by_mask_numpy,
    strip_by_mask,
    zero_fixed_uncertainties,
)
from xpcsjax.optimization.nlsq.results import OptimizationResult
from xpcsjax.utils.logging import get_logger

# Import NLSQ components with graceful fallback
try:
    from nlsq import CurveFit

    NLSQ_CURVEFIT_AVAILABLE = True
except ImportError:
    CurveFit = None  # type: ignore[assignment, misc]
    NLSQ_CURVEFIT_AVAILABLE = False


try:
    from nlsq.streaming import HybridStreamingConfig

    NLSQ_STREAMING_AVAILABLE = True
except ImportError:
    HybridStreamingConfig = None  # type: ignore[assignment, misc]
    NLSQ_STREAMING_AVAILABLE = False

logger = get_logger(__name__)


# =============================================================================
# T001: ModelCacheKey frozen dataclass
# =============================================================================
@dataclass(frozen=True)
class ModelCacheKey:
    """Immutable key for model cache lookup.

    A hashable tuple of ``(analysis_mode, phi_angles, q, per_angle_scaling, dt, L)``.
    NumPy arrays are converted to tuples for hashability.

    Attributes
    ----------
    analysis_mode : AnalysisMode
        Analysis mode, e.g. ``"static_isotropic"`` or ``"laminar_flow"``.
    phi_angles : tuple of float
        Unique phi angles, sorted, as a tuple.
    q : float
        Scattering wavevector magnitude.
    per_angle_scaling : bool
        Whether per-angle contrast/offset is used.
    dt : float or None
        Time step baked into the closure's ``compute_g1_batch`` call. Must be
        part of the key: two calls with the same mode/phi/q but different
        ``dt`` must NOT hit each other's cached (dt-specific) closure.
    L : float
        Stator-rotor gap baked into the closure (it multiplies the shear
        prefactor); closures built for different gaps must not be shared.
    """

    analysis_mode: AnalysisMode
    phi_angles: tuple[float, ...]
    q: float
    per_angle_scaling: bool
    dt: float | None = None
    # Stator-rotor gap baked into the closure (multiplies the shear prefactor).
    L: float = 1.0


# =============================================================================
# T002: CachedModel dataclass
# =============================================================================
@dataclass
class CachedModel:
    """Cached model instance with its prediction function.

    Stored in an insertion-ordered cache. Cache hits move the entry to the
    most-recently-used position; the least-recently-used entry is evicted when
    the cache reaches its size limit.

    Attributes
    ----------
    model : Any
        Model instance (``CombinedModel`` or ``HeterodynePhysicsAdapter``) for computing
        g1/g2 values.
    model_func : Callable
        Model prediction function (NumPy-compatible wrapper for NLSQ curve_fit).
    created_at : float
        Creation timestamp (``time.time()``), retained for diagnostics.
    n_hits : int
        Cache-hit counter for monitoring.
    """

    model: Any  # CombinedModel or other model type
    model_func: Callable[[np.ndarray, Any], np.ndarray]
    created_at: float = field(default_factory=time.time)
    n_hits: int = 0


# =============================================================================
# T003: Module-level _model_cache dict with LRU eviction
# T004: _cache_stats dict for hit/miss tracking
# =============================================================================
# Module-level cache (per-process in ProcessPoolExecutor spawn context).
# The lock protects compound lookup/evict/insert operations. The GIL only
# protects individual dict operations, not this cache transaction.
# Using regular dict instead of WeakValueDictionary because we return (model, model_func)
# directly, not CachedModel - so the wrapper would be garbage collected immediately.
_model_cache: OrderedDict[ModelCacheKey, CachedModel] = OrderedDict()
_cache_stats: dict[str, int] = {"hits": 0, "misses": 0}
_CACHE_MAX_SIZE: int = 64  # LRU eviction threshold
_model_cache_lock = RLock()


# =============================================================================
# T006: _make_cache_key() helper function
# =============================================================================
def _make_cache_key(
    analysis_mode: AnalysisMode,
    phi_angles: np.ndarray,
    q: float,
    per_angle_scaling: bool,
    dt: float | None = None,
    L: float = 1.0,
) -> ModelCacheKey:
    """Create a hashable cache key from the experimental setup.

    Parameters
    ----------
    analysis_mode : AnalysisMode
        Analysis mode, e.g. ``"static_isotropic"`` or ``"laminar_flow"``.
    phi_angles : np.ndarray
        Unique phi angles in radians.
    q : float
        Scattering wavevector magnitude.
    per_angle_scaling : bool
        Whether per-angle contrast/offset is used.
    dt : float or None, optional
        Time step baked into the cached closure; must be part of the key
        (see :class:`ModelCacheKey`).
    L : float, optional
        Stator-rotor gap baked into the cached closure (it multiplies the shear
        prefactor), so it is part of the key as well.

    Returns
    -------
    ModelCacheKey
        Hashable, immutable key for cache lookup. ``q``/``dt`` are rounded to
        10 decimal places to avoid floating-point precision mismatches.
    """
    return ModelCacheKey(
        analysis_mode=analysis_mode,
        phi_angles=tuple(np.sort(np.unique(phi_angles))),
        q=round(q, 10),  # Avoid floating-point precision issues
        per_angle_scaling=per_angle_scaling,
        dt=round(dt, 10) if dt is not None else None,
        L=float(L),
    )


# =============================================================================
# Task 30: heterodyne (two_component) routing helper
# =============================================================================
def _get_or_create_heterodyne_model(
    phi_angles: np.ndarray,
    q: float,
    t: np.ndarray,
    dt: float,
    per_angle_scaling: bool = True,
    enable_jit: bool = True,
) -> tuple[Any, Callable[[np.ndarray, Any], np.ndarray], bool]:
    """Construct a :class:`HeterodynePhysicsAdapter` + ``model_func`` for NLSQ curve_fit.

    Separate path from the homodyne :func:`get_or_create_model` so the existing
    per-angle scaling expansion / lineage gating machinery is unaffected. The
    returned ``model_func`` follows the per-angle convention used by
    heterodyne's ``NLSQAdapter.fit_jax``: a dummy ``xdata`` of shape
    ``(N*N,)`` and parameter vector ``[contrast, offset, *physics_14]`` (or
    ``[*physics_14]`` when ``per_angle_scaling=False``) — it returns the
    flattened predicted c2 matrix.

    Notes
    -----
    - Single-angle only. Multi-angle heterodyne fits go through the source
      heterodyne CLI (see scripts/extract_heterodyne_baseline.py).
    - Time grid is fixed at construction (curve_fit closure); ``xdata`` is
      a dummy index array; the model evaluates ``compute_c2_heterodyne(t, ...)``
      with the stored ``t`` regardless.

    Parameters
    ----------
    phi_angles : np.ndarray
        1-element array with the phi angle (degrees) for this fit.
    q : float
        Scattering wavevector magnitude.
    t : np.ndarray
        1-D time array (frames or seconds — must be consistent with ``dt``).
    dt : float
        Time step.
    per_angle_scaling : bool
        If True, ``model_func`` consumes a leading ``(contrast, offset)`` pair
        from ``*params`` before the 14 physics parameters.
    enable_jit : bool
        Forwarded as a hint; the underlying kernel is already JAX-compiled.

    Returns
    -------
    tuple
        ``(model, model_func, cache_hit)``. ``cache_hit`` is always ``False``
        (heterodyne path is uncached for now; small fixture size makes this
        cheap).
    """
    from xpcsjax.core.heterodyne_jax_backend import compute_c2_heterodyne
    from xpcsjax.core.heterodyne_model import HeterodynePhysicsAdapter

    if len(phi_angles) != 1:
        raise ValueError(
            "Heterodyne routing in NLSQAdapter currently supports single-angle "
            f"fits only; got {len(phi_angles)} phi angles. For multi-angle "
            "heterodyne fits use the source heterodyne CLI / fit_nlsq_multi_phi."
        )

    if q <= 0:
        raise ValueError(f"q must be positive, got {q}")

    model = HeterodynePhysicsAdapter()

    import jax.numpy as jnp

    phi_scalar = float(phi_angles[0])
    t_jax = jnp.asarray(t, dtype=jnp.float64)
    q_val = float(q)
    dt_val = float(dt)

    def model_func(xdata: np.ndarray, *params: float) -> np.ndarray:
        """Evaluate c2 model at the configured phi angle.

        ``xdata`` is ignored — the heterodyne kernel evaluates on the closed-over
        ``t`` grid. Parameter layout:

        - ``per_angle_scaling=True``:  ``[contrast, offset, *physics_14]``
        - ``per_angle_scaling=False``: ``[*physics_14]``
        """
        params_jax = jnp.stack(params)
        n_params_val = len(params)

        if per_angle_scaling and n_params_val >= 16:
            contrast = params_jax[0]
            offset = params_jax[1]
            physics = params_jax[2:16]
        else:
            contrast = jnp.float64(1.0)
            offset = jnp.float64(0.0)
            physics = params_jax[:14]

        c2_pred = compute_c2_heterodyne(
            params=physics,
            t=t_jax,
            q=q_val,
            dt=dt_val,
            phi_angle=phi_scalar,
            contrast=contrast,
            offset=offset,
        )
        # Return as JAX array so NLSQ can trace through curve_fit's JIT. The
        # NLSQ runtime converts to numpy for the final result after tracing.
        return c2_pred.ravel()

    if enable_jit:
        # The kernel is already JAX-compiled; the closure dispatches through it.
        logger.debug("Heterodyne model_func uses pre-JIT-compiled kernel")

    return model, model_func, False


# =============================================================================
# T007: get_or_create_model() function per contracts/model-caching.md
# =============================================================================
def get_or_create_model(
    analysis_mode: AnalysisMode,
    phi_angles: np.ndarray,
    q: float,
    per_angle_scaling: bool = True,
    config: dict[str, Any] | None = None,
    enable_jit: bool = True,
    t: np.ndarray | None = None,
    dt: float | None = None,
    L: float = 1.0,
) -> tuple[Any, Callable[[np.ndarray, Any], np.ndarray], bool]:
    """Get cached model or create new one.

    This function provides model instance caching to avoid redundant model
    creation during multi-start optimization. Expected 3-5× speedup.

    Uses CombinedModel (not HomodyneModel) for simpler initialization.
    The model function closure captures the model and experimental setup.

    For ``analysis_mode='two_component'`` (heterodyne) the call is routed to
    :func:`_get_or_create_heterodyne_model` — see that function's docstring
    for the parameter-layout convention and the ``t``/``dt`` requirement.

    Parameters
    ----------
    analysis_mode : AnalysisMode
        One of ``"static_anisotropic"``, ``"static_isotropic"``,
        ``"laminar_flow"``, or ``"two_component"``.
    phi_angles : np.ndarray
        Unique phi angles in radians (homodyne) or degrees (heterodyne —
        convention matches the source heterodyne kernel).
    q : float
        Scattering wavevector magnitude.
    per_angle_scaling : bool, optional
        Whether per-angle contrast/offset is used.
    config : dict[str, Any] | None, optional
        Optional config dict for model initialization.
    enable_jit : bool, optional
        Whether to JIT-compile the model function.
    t : np.ndarray | None, optional
        Time array. Required when ``analysis_mode='two_component'``; ignored
        for homodyne modes, which read ``t1``/``t2`` from the data dict at
        fit time.
    dt : float | None, optional
        Time step. Required when ``analysis_mode='two_component'``.
    L : float, optional
        Stator-rotor gap for the homodyne modes; it multiplies the shear
        prefactor and is part of the cache key. Ignored for ``two_component``.

    Returns
    -------
    tuple
        ``(model, model_func, cache_hit)`` where ``model`` is a
        ``CombinedModel`` or ``HeterodynePhysicsAdapter`` instance, ``model_func`` is
        the prediction function (JIT-compiled if ``enable_jit=True``), and
        ``cache_hit`` is ``True`` if the model was retrieved from cache.

    Raises
    ------
    ValueError
        If ``analysis_mode`` is invalid, ``phi_angles`` is empty, or
        ``q <= 0``.

    Examples
    --------
    >>> model, model_func, hit = get_or_create_model(
    ...     "laminar_flow",
    ...     np.array([0.0, 0.5, 1.0]),
    ...     0.001,
    ... )
    >>> if hit:
    ...     logger.debug("Model cache hit")
    """
    global _cache_stats

    # Heterodyne route (Task 30): two_component does not share scaling /
    # caching plumbing with homodyne — dispatch before homodyne validation.
    if analysis_mode == "two_component" or analysis_mode == "heterodyne":
        if t is None or dt is None:
            raise ValueError(
                f"Heterodyne (two_component) routing requires `t` and `dt`; got t={t!r}, dt={dt!r}"
            )
        return _get_or_create_heterodyne_model(
            phi_angles=phi_angles,
            q=q,
            t=t,
            dt=dt,
            per_angle_scaling=per_angle_scaling,
            enable_jit=enable_jit,
        )

    # Validate inputs
    if analysis_mode not in {"static_anisotropic", "static_isotropic", "laminar_flow"}:
        raise ValueError(
            f"Invalid analysis_mode: '{analysis_mode}'. "
            f"Expected 'static_anisotropic', 'static_isotropic', 'laminar_flow', "
            f"or 'two_component'"
        )
    if len(phi_angles) == 0:
        raise ValueError("phi_angles cannot be empty")
    if q <= 0:
        raise ValueError(f"q must be positive, got {q}")

    normalized_mode = analysis_mode

    # dt must be part of the cache key: compute_g1_shear (laminar_flow) and
    # compute_g1_diffusion (static modes) both raise on dt=None (no safe
    # default frame rate). It is baked into the returned closure below, so
    # two calls with the same mode/phi/q but different dt must not hit
    # each other's cached closure.
    dt_val = float(dt) if dt is not None else None

    # Create cache key
    L_val = float(L)
    cache_key = _make_cache_key(normalized_mode, phi_angles, q, per_angle_scaling, dt_val, L_val)

    # Check cache. A hit must update recency, otherwise insertion order turns
    # the advertised LRU policy into FIFO eviction.
    with _model_cache_lock:
        cached = _model_cache.get(cache_key)
        if cached is not None:
            _model_cache.move_to_end(cache_key)
            _cache_stats["hits"] += 1
            cached.n_hits += 1
            logger.debug(
                "Model cache hit: mode=%s, n_phi=%d, q=%.6g, hits=%d",
                normalized_mode,
                len(phi_angles),
                q,
                cached.n_hits,
            )
            return cached.model, cached.model_func, True

    # Build outside the lock because model construction may initialize JAX.
    # A concurrent caller can build the same key, but the locked re-check at
    # insertion prevents duplicate eviction or replacement of its cache entry.
    logger.debug(
        "Model cache miss: mode=%s, n_phi=%d, q=%.6g",
        normalized_mode,
        len(phi_angles),
        q,
    )

    # Import here to avoid circular imports
    from xpcsjax.core.models import CombinedModel

    start_time = time.time()

    # Use CombinedModel which has simpler init (just analysis_mode).
    # Preserve isotropic/anisotropic distinction for the model; the physics
    # parameter count is identical so the rest of the closure only cares
    # whether this is a static-family mode or laminar_flow.
    model_mode = normalized_mode if "static" in normalized_mode else "laminar_flow"
    model = CombinedModel(analysis_mode=model_mode)

    # Store experimental parameters for model function closure
    phi_unique = np.unique(phi_angles)
    q_val = float(q)
    n_phi = len(phi_unique)

    # Create model function compatible with NLSQ curve_fit
    # This closure captures model configuration
    # IMPORTANT: This function must be JAX-traceable for CMA-ES JIT compilation
    import jax.numpy as jnp

    # Pre-convert phi_unique to JAX array for use in closure
    phi_unique_jax = jnp.array(phi_unique)

    # Cache for xdata JAX conversion — avoids redundant jnp.array() on every call.
    # NLSQ passes the same xdata repeatedly during optimization; only params change.
    # Keyed by id(xdata); size-limited to 4 entries for streaming mode safety.
    # Cache xdata->JAX conversion keyed on id(xdata). CPython recycles object
    # ids after an array is freed, so a bare id key can return a STALE conversion
    # for a different array that happens to reuse the id (this closure persists in
    # the module-level _model_cache, so the window spans fits). Guard it by storing
    # a weakref to the source array in the value and verifying identity on a hit;
    # an eviction callback drops the entry (releasing its device arrays) the moment
    # the source array is GC'd, so a recycled id can never resolve to stale data.
    _xdata_cache: dict[int, tuple[weakref.ref, jnp.ndarray, jnp.ndarray, jnp.ndarray]] = {}

    def model_func(xdata: np.ndarray, *params: float) -> np.ndarray:
        """Compute predicted g2 values for NLSQ curve_fit.

        Designed to be JAX-traceable for CMA-ES JIT compilation: all operations
        use JAX primitives to preserve tracers during tracing.

        Parameters
        ----------
        xdata : np.ndarray
            Independent variables of shape ``[n_points, 3]`` with columns
            ``[t1, t2, phi_idx]``, where ``phi_idx`` is the precomputed phi
            angle index.
        *params : float
            Parameter values (may be JAX tracers during JIT).

        Returns
        -------
        np.ndarray
            Predicted g2 values, shape ``[n_points]``.

        Notes
        -----
        ``xdata[:, 2]`` holds precomputed phi indices (integers
        stored as float64) to avoid expensive argmin/gather operations inside
        the JIT-compiled function. This eliminates XLA ``slow_operation_alarm``
        warnings for large datasets (23M+ points).
        """
        # Use jnp.stack to preserve JAX tracers during JIT tracing
        params_array = jnp.stack(params)
        n_params_val = len(params)  # Use Python len on tuple, not traced array

        # Extract per-angle scaling parameters if present
        n_physical = 3 if "static" in model_mode else 7
        if per_angle_scaling and n_params_val >= n_physical + 2 * n_phi:
            contrast_vals = params_array[:n_phi]
            offset_vals = params_array[n_phi : 2 * n_phi]
            physical_params = params_array[2 * n_phi :]
        else:
            # Legacy scalar mode (for backward compatibility)
            c0 = params_array[0] if n_params_val > 0 else 0.5
            o0 = params_array[1] if n_params_val > 1 else 1.0
            contrast_vals = jnp.full(n_phi, c0)
            offset_vals = jnp.full(n_phi, o0)
            default_phys = jnp.array([1000.0, 0.5, 10.0])
            physical_params = params_array[2:] if n_params_val > 2 else default_phys

        # Compute g2 for each point using vectorized computation
        # xdata columns: [t1, t2, phi_idx] where phi_idx is precomputed
        # Performance Optimization (Spec 001 - FR-006, T042): Use batched vmap
        # computation instead of Python loop for better performance.

        # Extract time arrays from xdata with caching (xdata is always concrete
        # numpy). jnp.array() copies, so re-converting the SAME array object every
        # optimizer iteration is pure waste — but keying on id(xdata) alone is
        # unsafe because CPython recycles ids. Verify the cached entry's weakref
        # still points to THIS array before trusting it; on a stale/dead entry,
        # recompute. The eviction callback keeps the table free of dead entries.
        xdata_id = id(xdata)
        _cached = _xdata_cache.get(xdata_id)
        if _cached is not None and _cached[0]() is xdata:
            _, t1_batch, t2_batch, phi_indices = _cached
        else:
            t1_batch = jnp.array(xdata[:, 0])
            t2_batch = jnp.array(xdata[:, 1])
            # phi_idx is precomputed in _flatten_xpcs_data
            phi_indices = jnp.array(xdata[:, 2]).astype(jnp.int32)
            if len(_xdata_cache) < 4:  # Limit cache for streaming mode

                def _evict(_r: Any, _k: int = xdata_id) -> None:
                    _xdata_cache.pop(_k, None)

                try:
                    _ref: weakref.ref | None = weakref.ref(xdata, _evict)
                except TypeError:
                    _ref = None  # unweakreferenceable source: skip caching
                if _ref is not None:
                    _xdata_cache[xdata_id] = (_ref, t1_batch, t2_batch, phi_indices)

        # Look up phi values from precomputed indices (simple indexing, no gather)
        phi_batch = phi_unique_jax[phi_indices]

        # Use batched g1 computation via vmap
        g1_batch = model.compute_g1_batch(
            physical_params,  # Already a JAX array
            t1_batch,
            t2_batch,
            phi_batch,
            q_val,
            L_val,  # stator-rotor gap (multiplies the shear prefactor)
            dt_val,
        )

        # Compute g2 = offset + contrast * g1^2 (all JAX operations)
        # Get per-point contrast and offset based on phi indices
        contrast_per_point = contrast_vals[phi_indices]
        offset_per_point = offset_vals[phi_indices]

        return offset_per_point + contrast_per_point * g1_batch**2

        # Return as JAX array so NLSQ can trace through curve_fit's/CMA-ES's
        # JIT (np.asarray() on a Tracer raises during tracing — mirrors the
        # heterodyne model_func above). NLSQ converts to numpy after tracing.

    # JIT compilation: The model_func now uses JAX vmap for vectorized computation
    # (FR-006, T042). The underlying CombinedModel.compute_g1_batch() uses JAX vmap.
    # We track jit_applied=False here; actual JIT is applied by NLSQ if configured.
    jit_applied = False
    if enable_jit:
        # Note: Direct JAX JIT of model_func not feasible due to NumPy/loop usage.
        # The JIT benefit comes from CombinedModel's internal JAX operations.
        logger.debug("JIT flag enabled; actual JIT applied by underlying model or NLSQ")
        jit_applied = True  # Signal intent even if direct JIT not applied

    creation_time = time.time() - start_time
    logger.debug("Model created in %.3fs (JIT=%s)", creation_time, jit_applied)

    cached_model = CachedModel(
        model=model,
        model_func=model_func,
        created_at=time.time(),
        n_hits=0,
    )

    with _model_cache_lock:
        # Another caller may have finished the same build while this caller was
        # outside the lock. Reuse its model rather than replacing it or evicting
        # an unrelated entry.
        cached = _model_cache.get(cache_key)
        if cached is not None:
            _model_cache.move_to_end(cache_key)
            _cache_stats["hits"] += 1
            cached.n_hits += 1
            return cached.model, cached.model_func, True

        # OrderedDict keeps LRU at the front and MRU at the end.
        if len(_model_cache) >= _CACHE_MAX_SIZE:
            _model_cache.popitem(last=False)
            logger.debug("LRU eviction: removed least-recently-used cached model")

        _model_cache[cache_key] = cached_model
        _cache_stats["misses"] += 1

    return model, model_func, False


# =============================================================================
# T008: clear_model_cache() function
# =============================================================================
def clear_model_cache() -> int:
    """Clear all cached models.

    Returns
    -------
    int
        Number of models removed from the cache.

    Notes
    -----
    Useful for testing or when configuration changes require fresh models.
    """
    global _cache_stats
    with _model_cache_lock:
        n_cleared = len(_model_cache)
        _model_cache.clear()
    logger.info("Cleared model cache: %d models removed", n_cleared)
    return n_cleared


# =============================================================================
# T009: get_cache_stats() function
# =============================================================================
def get_cache_stats() -> dict[str, int]:
    """Get cache statistics.

    Returns
    -------
    dict[str, int]
        Dictionary with keys ``"hits"`` (cache-hit count), ``"misses"``
        (cache-miss count), and ``"size"`` (current cache size).
    """
    with _model_cache_lock:
        return {
            "hits": _cache_stats["hits"],
            "misses": _cache_stats["misses"],
            "size": len(_model_cache),
        }


@dataclass
class AdapterConfig:
    """Configuration for :class:`NLSQAdapter`.

    Attributes
    ----------
    enable_cache : bool
        Enable model instance caching.
    enable_jit : bool
        Enable JIT compilation of model functions.
    enable_recovery : bool
        Enable NLSQ's built-in recovery system.
    enable_stability : bool
        Enable NLSQ's numerical stability guard.
    goal : str
        Optimization goal: ``"fast"``, ``"robust"``, ``"quality"``, or
        ``"memory_efficient"``.
    workflow : str
        Workflow tier override: ``"auto"``, ``"standard"``, or ``"streaming"``.
    """

    # T005: New fields for model caching and JIT
    enable_cache: bool = True  # Model instance caching
    enable_jit: bool = True  # JIT compilation of model functions
    enable_recovery: bool = True
    enable_stability: bool = True
    goal: str = "quality"  # XPCS requires precision
    workflow: str = "auto"


class NLSQAdapter(NLSQAdapterBase):
    """Adapter for NLSQ package using CurveFit class.

    Uses NLSQ's ``CurveFit`` for JIT compilation caching and xpcsjax's own
    memory-aware strategy selection. This is the modern integration path for
    NLSQ with improved performance and reliability.

    Compared to ``NLSQWrapper`` this adapter uses the ``CurveFit`` class for
    JIT compilation caching, delegates recovery to NLSQ's built-in systems,
    and keeps a simpler codebase with less custom logic.

    Notes
    -----
    Anti-degeneracy layers (hierarchical, shear-weighting, etc.) remain in
    xpcsjax as they are physics-specific to XPCS analysis.

    Examples
    --------
    >>> adapter = NLSQAdapter()
    >>> result = adapter.fit(data, config, initial_params, bounds, analysis_mode)
    """

    def __init__(
        self,
        config: AdapterConfig | None = None,
    ) -> None:
        """Initialize the adapter and its NLSQ ``CurveFit`` backend.

        Parameters
        ----------
        config : AdapterConfig | None, optional
            Adapter configuration. If None, defaults are used.

        Raises
        ------
        ImportError
            If the NLSQ ``CurveFit`` class is not available.
        """
        if not NLSQ_CURVEFIT_AVAILABLE:
            raise ImportError(
                "NLSQ CurveFit class not available. "
                "Please install NLSQ >= 0.8.1: pip install nlsq>=0.8.1"
            )

        self.config = config or AdapterConfig()

        # Initialize CurveFit with caching
        self._fitter = CurveFit(
            enable_recovery=self.config.enable_recovery,
            enable_stability=self.config.enable_stability,
        )

        logger.debug(
            "NLSQAdapter initialized: cache=%s, recovery=%s, stability=%s, goal=%s",
            self.config.enable_cache,
            self.config.enable_recovery,
            self.config.enable_stability,
            self.config.goal,
        )

    @staticmethod
    def _get_physical_param_names(analysis_mode: AnalysisMode) -> list[str]:
        """Get physical parameter names for a given analysis mode."""
        from xpcsjax.optimization.nlsq.nlsq_settings import (
            get_physical_param_names,
        )

        return get_physical_param_names(analysis_mode)

    @staticmethod
    def _extract_nlsq_settings(config: Any) -> dict[str, Any]:
        """Extract NLSQ-specific settings from config."""
        from xpcsjax.optimization.nlsq.nlsq_settings import (
            extract_nlsq_settings,
        )

        return extract_nlsq_settings(config)

    def _select_workflow(
        self,
        n_points: int,
        n_params: int,
    ) -> dict[str, Any]:
        """Select an internal memory strategy based on dataset size.

        Since xpcsjax calls ``CurveFit`` directly (never NLSQ's higher-level
        ``fit()`` unified API), the returned names are xpcsjax-internal
        strategy labels for logging/diagnostics, not NLSQ workflow presets.

        Parameters
        ----------
        n_points : int
            Number of data points.
        n_params : int
            Number of parameters.

        Returns
        -------
        dict[str, Any]
            Dict with internal strategy info (not passed to NLSQ).

        Notes
        -----
        NLSQ simplified its own workflows to three presets
        (``"auto"``, ``"auto_global"``, ``"hpc"``); the old presets
        (``"streaming"``, ``"standard"``, etc.) were removed. xpcsjax keeps
        its own strategy selection via ``select_nlsq_strategy()``.
        """
        # These are xpcsjax-internal strategy names for logging/diagnostics
        if n_points > 10_000_000:
            strategy = "hybrid_streaming"  # Maps to NLSQ's streaming mode
        elif n_points > 1_000_000:
            strategy = "chunked"  # Maps to NLSQ's chunked mode
        else:
            strategy = "in_memory"  # Maps to NLSQ's standard curve_fit

        return {
            "strategy": strategy,  # Internal homodyne strategy name
            "goal": self.config.goal,
        }

    def _build_model_function(
        self,
        data: dict[str, Any],
        config: Any,
        analysis_mode: AnalysisMode,
        per_angle_scaling: bool,
        n_phi: int,
    ) -> tuple[Callable[[np.ndarray, Any], np.ndarray], bool, bool]:
        """Build the model function for NLSQ optimization.

        Creates a callable that computes g2 predictions given parameters,
        using model caching and JIT compilation for performance.

        Parameters
        ----------
        data : dict[str, Any]
            XPCS experimental data.
        config : Any
            Configuration manager.
        analysis_mode : AnalysisMode
            One of ``"static_anisotropic"``, ``"static_isotropic"``, or
            ``"laminar_flow"``.
        per_angle_scaling : bool
            Whether per-angle contrast/offset is used.
        n_phi : int
            Number of phi angles.

        Returns
        -------
        tuple
            ``(model_func, cache_hit, jit_compiled)`` where ``model_func`` is
            the callable for ``curve_fit``, ``cache_hit`` is ``True`` if the
            model was retrieved from cache, and ``jit_compiled`` is ``True`` if
            JIT compilation was applied.
        """
        # Extract wavevector q
        q = self._get_attr(data, "q")
        if q is None:
            q = self._get_attr(data, "wavevector_q_list", [1.0])
        if isinstance(q, (list, np.ndarray)):
            q = q[0]
        if not np.isfinite(float(q)):
            raise ValueError(
                "wavevector_q_list[0] is not finite (NaN/inf); a bad-pixel "
                "q-value must not silently reach the fit"
            )

        # Get unique phi angles
        phi = self._get_attr(data, "phi")
        if phi is None:
            phi = self._get_attr(data, "phi_angles_list")
        if phi is None:
            raise ValueError("Data must contain 'phi' or 'phi_angles_list'")
        phi_unique = np.unique(phi)

        # dt is required for laminar_flow's compute_g1_shear (no safe default
        # frame rate); the static modes tolerate None via a spacing estimate.
        # Prefer an explicit value on `data`, else fall back to config
        # (mirrors the `analyzer_parameters.dt` convention used elsewhere).
        dt = self._get_attr(data, "dt")
        if dt is None:
            config_dict = getattr(config, "config", config)
            if isinstance(config_dict, dict):
                dt = config_dict.get("analyzer_parameters", {}).get("dt")
        dt_val = float(dt) if dt is not None else None
        self._reject_times_outside_fallback_grid(data, dt_val)
        # Stator-rotor gap: the kernel's shear prefactor scales with it, so the
        # data's L must reach the closure (1.0 only when the data carries none).
        gap = self._get_attr(data, "L")
        L_val = float(gap) if gap is not None else 1.0

        # T011: Use get_or_create_model for caching and JIT
        if self.config.enable_cache:
            model, model_func, cache_hit = get_or_create_model(
                analysis_mode=analysis_mode,
                phi_angles=phi_unique,
                q=float(q),
                per_angle_scaling=per_angle_scaling,
                config=None,
                enable_jit=self.config.enable_jit,
                dt=dt_val,
                L=L_val,
            )
            # T013: Cache statistics logging (DEBUG level)
            stats = get_cache_stats()
            logger.debug(
                "Model cache stats: hits=%d, misses=%d, size=%d",
                stats["hits"],
                stats["misses"],
                stats["size"],
            )
            # Determine if JIT was applied (check if function is traced)
            jit_compiled = self.config.enable_jit
            return model_func, cache_hit, jit_compiled
        # Caching disabled - create model directly using CombinedModel
        from xpcsjax.core.models import CombinedModel

        # Use same logic as get_or_create_model for consistency
        normalized_mode = analysis_mode
        model_mode = normalized_mode if "static" in normalized_mode else "laminar_flow"
        model = CombinedModel(analysis_mode=model_mode)

        # Store experimental parameters for closure
        q_val = float(q)

        def model_func(xdata: np.ndarray, *params: float) -> np.ndarray:
            """Model function compatible with NLSQ curve_fit."""
            params_array = np.array(params)
            n_params = len(params_array)

            # Extract per-angle scaling parameters if present
            n_physical = 3 if "static" in model_mode else 7
            if per_angle_scaling and n_params >= n_physical + 2 * n_phi:
                contrast_vals = params_array[:n_phi]
                offset_vals = params_array[n_phi : 2 * n_phi]
                physical_params = params_array[2 * n_phi :]
            else:
                # Legacy scalar mode (for backward compatibility)
                c0 = params_array[0] if len(params_array) > 0 else 0.5
                o0 = params_array[1] if len(params_array) > 1 else 1.0
                contrast_vals = np.full(n_phi, c0)
                offset_vals = np.full(n_phi, o0)
                default_phys = np.array([1000.0, 0.5, 10.0])
                physical_params = params_array[2:] if len(params_array) > 2 else default_phys

            # Vectorized g2 computation (single JAX dispatch)
            import jax.numpy as jnp

            params_jax = jnp.asarray(physical_params, dtype=jnp.float64)
            t1_all = xdata[:, 0]
            t2_all = xdata[:, 1]
            phi_all = xdata[:, 2]

            # xdata[:, 2] holds precomputed phi INDICES (see
            # _flatten_xpcs_data), exactly as the cached branch consumes them
            # (``xdata[:, 2].astype(int32)``). Treat them as integer indices,
            # not raw angle values — running searchsorted on an index column
            # maps an index into an index and mis-associates points with
            # angles.
            phi_idx_all = phi_all.astype(np.int64)
            n_phi_oob = int(np.sum((phi_idx_all < 0) | (phi_idx_all >= len(phi_unique))))
            if n_phi_oob > 0:
                logger.warning(
                    "%d phi index/indices lie outside the fitted angle grid; "
                    "clipped to the valid range. Check data/config alignment.",
                    n_phi_oob,
                )
            phi_idx_all = np.clip(phi_idx_all, 0, len(phi_unique) - 1)

            # Point-wise g1 via vmap (mirrors the cached branch). compute_g1
            # meshgrids t1/t2 into an (n,n) grid, so feeding per-point arrays
            # to it returns a time x time grid — NOT the (n_points,) per-point
            # g1 this path needs. compute_g1_batch evaluates each point with
            # its OWN phi angle (phi_unique[phi_idx_all]).
            phi_per_point = jnp.asarray(phi_unique, dtype=jnp.float64)[phi_idx_all]
            g1_per_point = np.asarray(
                model.compute_g1_batch(
                    params_jax,
                    jnp.asarray(t1_all, dtype=jnp.float64),
                    jnp.asarray(t2_all, dtype=jnp.float64),
                    phi_per_point,
                    q_val,
                    L_val,
                    dt_val,
                )
            )

            return offset_vals[phi_idx_all] + contrast_vals[phi_idx_all] * g1_per_point**2

        return model_func, False, False

    @staticmethod
    def _get_attr(data: Any, key: str, default: Any = None) -> Any:
        """Get attribute from dict or object."""
        if isinstance(data, dict):
            return data.get(key, default)
        return getattr(data, key, default)

    def _reject_times_outside_fallback_grid(self, data: Any, dt: float | None) -> None:
        """Raise when the kernel's fallback time grid would clamp this data.

        This path passes no ``time_grid`` to ``compute_g1_batch``, so the kernel
        integrates on ``arange(FALLBACK_TIME_GRID_SIZE) * dt`` and evaluates any
        time outside it at the nearest end point -- a silently wrong model.
        """
        if dt is None:  # the kernel itself rejects a missing dt
            return
        from xpcsjax.core.jax_backend import FALLBACK_TIME_GRID_SIZE

        t_end = (FALLBACK_TIME_GRID_SIZE - 1) * dt
        tol = 1e-9 * abs(dt)
        for name in ("t1", "t2"):
            t = self._get_attr(data, name)
            if t is None:
                t = self._get_attr(data, name + "_2d")
            if t is None or np.size(t) == 0:
                continue
            t_min, t_max = float(np.min(t)), float(np.max(t))
            if t_max > t_end + tol or t_min < -tol:
                raise ValueError(
                    f"NLSQAdapter cannot fit this time axis: {name} spans "
                    f"[{t_min:.6g}, {t_max:.6g}] but the adapter's fixed time grid covers "
                    f"[0, {t_end:.6g}] ({FALLBACK_TIME_GRID_SIZE} points at dt={dt:.6g}); times "
                    "outside it would be evaluated at the grid edge. Use use_adapter=False."
                )

    def _flatten_xpcs_data(
        self,
        data: Any,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Flatten XPCS data for NLSQ optimization.

        Parameters
        ----------
        data : Any
            XPCS experimental data (dict or object) with ``t1``/``t2`` time
            coordinates (1-D or 2-D), ``phi`` angles, and ``g2`` (or
            ``c2_exp``) experimental values.

        Returns
        -------
        tuple
            ``(xdata, ydata, n_phi)`` where ``xdata`` holds the flattened
            predictor variables ``[t1, t2, phi_idx]`` (``phi_idx`` is the
            precomputed phi angle index), ``ydata`` holds the flattened g2
            observations, and ``n_phi`` is the number of unique phi angles.

        Notes
        -----
        ``phi_idx`` is precomputed here to avoid expensive
        gather operations inside JIT-compiled functions (which trigger XLA
        ``slow_operation_alarm``).
        """
        # Get time coordinates (works with both dict and object)
        t1 = self._get_attr(data, "t1")
        if t1 is None:
            t1 = self._get_attr(data, "t1_2d")
        t2 = self._get_attr(data, "t2")
        if t2 is None:
            t2 = self._get_attr(data, "t2_2d")

        if t1 is None or t2 is None:
            raise ValueError("Data must contain 't1'/'t1_2d' and 't2'/'t2_2d'")

        # Handle 2D meshgrid format
        if t1.ndim == 2:
            t1 = t1.ravel()
        if t2.ndim == 2:
            t2 = t2.ravel()

        # Get phi angles
        phi = self._get_attr(data, "phi")
        if phi is None:
            phi = self._get_attr(data, "phi_angles_list")
        if phi is None:
            raise ValueError("Data must contain 'phi' or 'phi_angles_list'")

        phi_unique = np.unique(phi)
        n_phi = len(phi_unique)

        # Get g2 observations
        g2 = self._get_attr(data, "g2")
        if g2 is None:
            g2 = self._get_attr(data, "c2_exp")
        if g2 is None:
            raise ValueError("Data must contain 'g2' or 'c2_exp'")

        # Flatten if needed
        if g2.ndim > 1:
            g2 = g2.ravel()

        # Build xdata array [t1, t2, phi_idx]
        # Broadcast phi if needed
        if len(phi) != len(t1):
            # phi has one entry per angle BLOCK; broadcast to match the flattened
            # t1/t2/g2, which are angle-major in the INCOMING phi order (g2's angle
            # axis lines up with the phi array, not with a sorted set). Repeat the
            # incoming phi — NOT np.unique(phi) (sorted) — so an unsorted phi does
            # not mis-pair each time-block with the wrong scattering angle. For
            # already-sorted phi this is identical to the previous behavior.
            #
            # Count blocks by len(phi), NOT n_phi (unique count): g2 carries one
            # block per phi ENTRY, so a phi with duplicate angles still has
            # len(phi) blocks. Keying the divisor on n_phi over-repeated the phi
            # column when len(phi) > n_phi and raised a column-stack ValueError;
            # duplicate angles instead collapse to a shared unique index below.
            n_angles = len(phi)
            n_points = len(g2)
            # len(t1) == n_points: t1 is already flattened per point. Shared 1D
            # marginals can also divide by n_angles and belong to the next branch.
            if len(t1) == n_points and len(t1) % n_angles == 0:
                n_time_per_angle = len(t1) // n_angles
                phi_broadcast = np.repeat(np.asarray(phi), n_time_per_angle)
            elif len(t1) == len(t2) and n_points == n_angles * len(t1) * len(t2):
                # t1/t2 are the shared marginal time vectors of a SINGLE
                # (n_t1, n_t2) meshgrid reused across every angle -- the raw
                # loader/CLI data shape after `_normalize_data_to_object`
                # collapses a 2D t1/t2 meshgrid to these 1D marginals. Neither
                # is angle-tiled yet, so the len(t1) % n_angles rectangular
                # check above can't apply to them. Reconstruct the full grid
                # and tile it once per angle block; phi repeats per point
                # within a block, matching g2's angle-major ravel order.
                t1_grid, t2_grid = np.meshgrid(t1, t2, indexing="ij")
                block_size = t1_grid.size
                t1 = np.tile(t1_grid.ravel(), n_angles)
                t2 = np.tile(t2_grid.ravel(), n_angles)
                phi_broadcast = np.repeat(np.asarray(phi), block_size)
            else:
                raise ValueError(
                    f"Cannot broadcast {n_angles} phi angles over {len(t1)} flattened "
                    "time points: not an integer number of points per angle. "
                    "Expected an angle-major rectangular layout."
                )
        else:
            phi_broadcast = phi

        # Precompute phi indices to avoid expensive argmin inside JIT
        # This prevents XLA slow_operation_alarm from gather operations
        # during constant folding of large arrays (23M+ points)
        phi_indices = np.argmin(
            np.abs(phi_broadcast[:, np.newaxis] - phi_unique[np.newaxis, :]),
            axis=1,
        ).astype(np.float64)  # Use float for consistent xdata dtype

        xdata = np.column_stack([t1, t2, phi_indices])

        return xdata, g2, n_phi

    def _convert_nlsq_result(
        self,
        popt: np.ndarray,
        pcov: np.ndarray,
        info: dict[str, Any],
        n_data: int,
        execution_time: float,
        cache_hit: bool = False,
        jit_compiled: bool = False,
    ) -> OptimizationResult:
        """Convert an NLSQ result into an :class:`OptimizationResult`.

        Parameters
        ----------
        popt : np.ndarray
            Optimized parameters.
        pcov : np.ndarray
            Covariance matrix.
        info : dict[str, Any]
            Additional info returned by NLSQ.
        n_data : int
            Number of data points.
        execution_time : float
            Optimization time in seconds.
        cache_hit : bool, optional
            Whether the model was retrieved from cache.
        jit_compiled : bool, optional
            Whether the model function is JIT-compiled.

        Returns
        -------
        OptimizationResult
            Converted result with chi-squared, quality flag, and diagnostics.
            A missing objective surfaces as a non-finite chi-squared rather
            than masquerading as a perfect fit.
        """
        n_params = len(popt)

        # ONE covariance rule: the caller (fit) already finalized the REDUCED
        # solver covariance and threaded the verdict in ``info``; here the pcov
        # may carry structural zero rows (restored fixed slots), so use the
        # per-entry rule: placeholder -> all-NaN, else sqrt(diag) with NaN for
        # non-finite / negative variances and 0.0 for structural zeros.
        _ph_flag = bool(info.get("covariance_is_placeholder", False)) or pcov is None
        if _ph_flag or np.asarray(pcov).shape != (n_params, n_params):
            pcov = np.full((n_params, n_params), np.nan)
            uncertainties = np.full(n_params, np.nan)
            _ph_flag = True
        else:
            pcov = np.asarray(pcov, dtype=np.float64)
            _d = np.diag(pcov)
            uncertainties = np.where(
                np.isfinite(_d) & (_d >= 0.0), np.sqrt(np.clip(_d, 0.0, None)), np.nan
            )
        info = {**info, "covariance_is_placeholder": _ph_flag}

        # Compute chi-squared from info.
        # NLSQ/scipy cost = 0.5 * sum(rho(r²)), so chi² = 2 * cost for linear loss.
        # If "fun" (raw residuals) is available, prefer computing from those directly.
        raw_fun = info.get("fun", None)
        # Duck-typed (not isinstance(np.ndarray)): "fun" may be a JAX array,
        # which fails an np.ndarray isinstance check and would silently fall
        # through to the cost*2 formula below -- only exact for linear loss,
        # but this adapter defaults to loss="soft_l1" (robust), where
        # cost = 0.5*sum(rho(r^2)) != 0.5*sum(r^2). Mirrors
        # result_builder.py::_chi_squared_from_info.
        if raw_fun is not None and np.ndim(raw_fun) > 0:
            chi_squared = float(np.sum(np.asarray(raw_fun) ** 2))
        else:
            # Default to NaN, not 0.0: a missing objective means the solve
            # reported no cost, which must surface as a non-finite chi-squared
            # (→ a non-"good" quality flag) rather than masquerade as a perfect
            # fit. Defaulting to 0.0 minted "good" results from failed solves.
            cost = info.get("cost", float("nan"))
            chi_squared = float(cost) * 2.0  # cost = 0.5 * sum(r²)

        # Reduced chi-squared. An underdetermined fit (n_params >= n_data) has
        # no meaningful dof; flooring it to 1 would let a trivially-small SSR
        # mint a confidently "good" quality_flag for a statistically
        # meaningless fit. Mirrors wrapper.py's _safe_reduced_chi_squared.
        # Restored fixed slots were never estimated: no degree of freedom.
        dof = n_data - (n_params - int(info.get("n_fixed_params", 0)))
        reduced_chi_squared = chi_squared / dof if dof > 0 else float("inf")

        # Convergence status
        success = info.get("success", False)
        convergence_status = "converged" if success else "failed"
        # `.get("status", 0)` would treat a MISSING status key (the 2-tuple
        # curve_fit return path, where `info` is `{}`) the same as a real
        # status=0 — mislabeling every such solve as "max_iter". Compare
        # against the raw (possibly-None) value instead.
        if info.get("status") == 0:  # max function evaluations reached
            convergence_status = "max_iter"

        # Iterations
        iterations = info.get("nfev", info.get("iterations", 0))

        # Quality flag based on reduced chi-squared. Use the same 1.5/3.0 bands as
        # the homodyne wrapper path (wrapper.py:895/1187/3838) so the adapter and
        # wrapper agree on good/marginal/poor; the adapter previously used a looser
        # 2.0/5.0 split, mislabeling marginal fits as good.
        if reduced_chi_squared < 1.5:
            quality_flag = "good"
        elif reduced_chi_squared < 3.0:
            quality_flag = "marginal"
        else:
            quality_flag = "poor"

        # Device info (T012: cache_hit, T017: jit_compiled)
        device_info = {
            "device": "cpu",
            "adapter": "NLSQAdapter",
            "cache_hit": cache_hit,
            "jit_compiled": jit_compiled,
        }

        # Streaming diagnostics if available
        streaming_diagnostics = info.get("streaming_diagnostics")

        return OptimizationResult(
            parameters=popt,
            uncertainties=uncertainties,
            covariance=pcov,
            chi_squared=chi_squared,
            reduced_chi_squared=reduced_chi_squared,
            convergence_status=convergence_status,
            iterations=iterations,
            execution_time=execution_time,
            device_info=device_info,
            recovery_actions=[],
            quality_flag=quality_flag,
            streaming_diagnostics=streaming_diagnostics,
            stratification_diagnostics=None,
            nlsq_diagnostics=info,
        )

    if TYPE_CHECKING:
        from xpcsjax.config.manager import ConfigManager

    def fit(
        self,
        data: Any,
        config: ConfigManager | dict[str, Any],
        initial_params: np.ndarray | None = None,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        analysis_mode: AnalysisMode = AnalysisMode.STATIC_ISOTROPIC,
        per_angle_scaling: bool = True,
        diagnostics_enabled: bool = False,
        shear_transforms: dict[str, Any] | None = None,
        per_angle_scaling_initial: dict[str, list[float]] | None = None,
        anti_degeneracy_controller: Any | None = None,
        resolved_physical: ResolvedPhysicalParameters | None = None,
    ) -> OptimizationResult:
        """Execute NLSQ optimization using the ``CurveFit`` class.

        Provides the same interface as ``NLSQWrapper.fit()`` for backward
        compatibility while using NLSQ's ``CurveFit`` class directly.

        Parameters
        ----------
        data : Any
            XPCS experimental data.
        config : Any
            Configuration manager with optimization settings.
        initial_params : np.ndarray | None, optional
            Initial parameter guess (required — None raises ``ValueError``).
        bounds : tuple[np.ndarray, np.ndarray] | None, optional
            Parameter bounds as a ``(lower, upper)`` tuple.
        analysis_mode : AnalysisMode, optional
            One of ``"static_anisotropic"``, ``"static_isotropic"``, or
            ``"laminar_flow"``.
        per_angle_scaling : bool, optional
            Must be ``True`` (per-angle scaling is physically correct);
            ``False`` raises ``ValueError``.
        diagnostics_enabled : bool, optional
            Enable extended diagnostics.
        shear_transforms : dict[str, Any] | None, optional
            Shear parameter transformations.
        per_angle_scaling_initial : dict[str, list[float]] | None, optional
            Initial per-angle contrast/offset.
        anti_degeneracy_controller : Any | None, optional
            Anti-degeneracy controller (physics-specific). When it exposes
            ``create_nlsq_callbacks()``, the returned callbacks are injected
            into the solve.
        resolved_physical : ResolvedPhysicalParameters | None, optional
            Pre-resolved free/fixed physical-parameter split (see
            :func:`~xpcsjax.optimization.nlsq.parameter_utils.resolve_optimized_physical_parameters`).
            When ``resolved_physical.free_mask`` is not all-``True``, the
            optimizer-facing vector/bounds are narrowed to the free physical
            subset and the returned ``popt``/``pcov`` are restored to full
            length, with fixed positions pinned at their configured value and
            a zero covariance row/column. ``None`` is a no-op (every physical
            parameter is free).

        Returns
        -------
        OptimizationResult
            Result with converged parameters and diagnostics. On a caught
            solver failure, a failed result (infinite chi-squared) is returned
            rather than raised.

        Raises
        ------
        ValueError
            If ``initial_params`` is None or ``per_angle_scaling`` is ``False``.
        ImportError
            If NLSQ ``CurveFit`` is not available.
        """
        start_time = time.time()

        # Validate per-angle scaling
        if not per_angle_scaling:
            raise ValueError(PER_ANGLE_SCALING_REMOVED_MSG)

        # Validate initial params
        if initial_params is None:
            raise ValueError("initial_params must be provided for NLSQAdapter.fit()")

        if resolved_physical is None:  # a direct call: hold what fit_nlsq_jax would hold
            resolved_physical = resolve_physical_for_direct_call(
                config, analysis_mode, initial_params, bounds
            )
        # fit_nlsq_jax falls back to NLSQWrapper, which holds a contrast/offset value.
        reject_held_scaling(resolved_physical, "NLSQAdapter (use NLSQWrapper)")

        # Extract NLSQ settings from config
        nlsq_settings = self._extract_nlsq_settings(config)

        # Flatten XPCS data
        xdata, ydata, n_phi = self._flatten_xpcs_data(data)
        n_data = len(ydata)
        n_params = len(initial_params)

        logger.info(
            "NLSQAdapter.fit: n_data=%d, n_params=%d, n_phi=%d, mode=%s",
            n_data,
            n_params,
            n_phi,
            analysis_mode,
        )

        # Build model function (T011: returns tuple with cache metadata)
        model_func, cache_hit, jit_compiled = self._build_model_function(
            data=data,
            config=config,
            analysis_mode=analysis_mode,
            per_angle_scaling=per_angle_scaling,
            n_phi=n_phi,
        )

        # Fixed/active physical parameters: strip the fixed physical slots out
        # of the optimizer-facing vector/bounds, and re-wrap the model
        # function so the solver-facing closure keeps operating on a
        # full-length physical vector underneath. `resolved_physical=None`
        # (every caller not yet updated by this plan) is a complete no-op.
        _phys_free_mask: np.ndarray | None = None
        if resolved_physical is not None and not resolved_physical.free_mask.all():
            import jax.numpy as jnp

            n_physical = len(resolved_physical.physical_names)
            _phys_free_mask = resolved_physical.free_mask
            initial_params = np.concatenate(
                [
                    np.asarray(initial_params)[:-n_physical],
                    strip_by_mask(np.asarray(initial_params)[-n_physical:], _phys_free_mask),
                ]
            )
            # `n_params` (computed above from the pre-narrowing initial_params)
            # follows the narrowed vector; the except block below rebuilds the
            # full vector with `failed_fit_vector`.
            n_params = len(initial_params)
            bounds = (
                np.concatenate(
                    [
                        np.asarray(bounds[0])[:-n_physical],
                        strip_by_mask(np.asarray(bounds[0])[-n_physical:], _phys_free_mask),
                    ]
                ),
                np.concatenate(
                    [
                        np.asarray(bounds[1])[:-n_physical],
                        strip_by_mask(np.asarray(bounds[1])[-n_physical:], _phys_free_mask),
                    ]
                ),
            )
            _fixed_physical_full = resolved_physical.values_full
            _base_model_func = model_func

            def _stripped_model_func(x, *params):
                n_prefix = len(params) - int(_phys_free_mask.sum())
                full_physical = restore_by_mask_jax(
                    jnp.asarray(params[n_prefix:]), _fixed_physical_full, _phys_free_mask
                )
                full_params = (*params[:n_prefix], *[full_physical[i] for i in range(n_physical)])
                return _base_model_func(x, *full_params)

            model_func = _stripped_model_func

        # Select workflow
        workflow_config = self._select_workflow(n_data, n_params)
        logger.debug("Selected workflow: %s", workflow_config)

        # Extract optimizer settings. `.get(key, default)` only substitutes
        # the default for a MISSING key -- an explicit YAML `null` still
        # yields None here, so guard each before it reaches curve_fit()
        # (mirrors the max_nfev guard below).
        loss = nlsq_settings.get("loss")
        loss = "soft_l1" if loss is None else loss
        ftol = nlsq_settings.get("ftol")
        ftol = 1e-8 if ftol is None else ftol
        gtol = nlsq_settings.get("gtol")
        gtol = 1e-8 if gtol is None else gtol
        xtol = nlsq_settings.get("xtol")
        xtol = 1e-8 if xtol is None else xtol
        max_nfev = nlsq_settings.get("max_iterations", nlsq_settings.get("max_nfev"))

        # Prepare kwargs for curve_fit
        fit_kwargs: dict[str, Any] = {
            "p0": initial_params,
            "bounds": bounds,
            "method": "trf",
            "loss": loss,
            "ftol": ftol,
            "gtol": gtol,
            "xtol": xtol,
        }

        if max_nfev is not None:
            fit_kwargs["max_nfev"] = max_nfev

        # Apply anti-degeneracy callbacks if controller is provided
        if anti_degeneracy_controller is not None:
            # Check if controller has NLSQ callback adapter
            if hasattr(anti_degeneracy_controller, "create_nlsq_callbacks"):
                callbacks = anti_degeneracy_controller.create_nlsq_callbacks()
                if callbacks:
                    fit_kwargs.update(callbacks)
                    logger.debug("Injected anti-degeneracy callbacks: %s", list(callbacks.keys()))

        # Run optimization via CurveFit.
        # nlsq's own input validators disagree on 2-D xdata orientation: the
        # stability validator (`enable_stability=True`, on by default here)
        # wants shape (M_points, k_predictors), while `_validate_data_lengths`
        # a few steps later wants (k_predictors, M_points) -- no single 2-D
        # ndarray satisfies both. A tuple of 1-D column arrays sidesteps this:
        # `_validate_and_convert_arrays`'s tuple branch checks each array's
        # length directly (satisfying the stability validator), and
        # `_convert_and_validate_arrays` converts a tuple via
        # ``np.asarray(tuple_of_1D_arrays)`` -- which stacks rows, landing on
        # exactly the (k, M) shape `_validate_data_lengths` wants. By the time
        # the model callback below runs -- inside a JIT trace, so `xd` is a
        # JAX tracer, not a concrete array; ``np.asarray()`` would force a
        # ``TracerArrayConversionError`` -- nlsq has that (k, M) array;
        # ``.T`` (supported natively by both plain ndarrays and JAX tracers)
        # transposes it back to the (M, k) layout `_flatten_xpcs_data`/
        # `_build_model_function` use everywhere else in this adapter.
        _curve_fit_xdata = xdata
        _curve_fit_model_func = model_func
        if xdata.ndim == 2:
            _curve_fit_xdata = tuple(xdata.T)
            _inner_model_func = model_func

            def _curve_fit_model_func(xd: np.ndarray, *params: float) -> np.ndarray:
                return _inner_model_func(xd.T, *params)

        try:
            result = self._fitter.curve_fit(
                f=_curve_fit_model_func,
                xdata=_curve_fit_xdata,
                ydata=ydata,
                **fit_kwargs,
            )

            # Handle different result formats
            if isinstance(result, tuple):
                if len(result) == 2:
                    popt, pcov = result
                    info: dict[str, Any] = {}
                elif len(result) == 3:
                    popt, pcov, info = result
                else:
                    raise TypeError(f"Unexpected tuple length: {len(result)}")
            elif hasattr(result, "popt"):
                # CurveFitResult object. CurveFitResult subclasses
                # OptimizeResult (a dict) with success/cost/fun/nfev/status/
                # message etc. as TOP-LEVEL keys -- there is no nested
                # `.info` attribute, so `getattr(result, "info", {})` was
                # always `{}`. dict(result) copies those top-level keys.
                popt = result.popt
                pcov = result.pcov
                info = dict(result) if isinstance(result, dict) else {}
            else:
                raise TypeError(f"Unexpected result type: {type(result)}")

            # ONE covariance rule (covariance.finalize_covariance) on the
            # REDUCED solver covariance, before the fixed-slot restore below
            # injects its structural zero rows: real only when finite everywhere
            # with a strictly positive diagonal, else all-NaN + flag.
            _reduced_ph = bool((info or {}).get("covariance_is_placeholder", False))
            if pcov is not None:
                pcov, _, _fin_ph = finalize_covariance(
                    np.asarray(pcov, dtype=np.float64), int(np.asarray(popt).size)
                )
                _reduced_ph = _reduced_ph or bool(_fin_ph)
            else:
                _reduced_ph = True
            if isinstance(info, dict):
                info["covariance_is_placeholder"] = _reduced_ph
            else:
                info = {"covariance_is_placeholder": _reduced_ph}

            # Restore fixed physical parameters into the full-length popt/pcov
            # before any downstream code (which expects the full-length
            # vector) runs. Operates on the local popt/pcov only -- `result`
            # itself is never mutated.
            if (
                resolved_physical is not None
                and _phys_free_mask is not None
                and not _phys_free_mask.all()
            ):
                n_physical = len(resolved_physical.physical_names)
                n_prefix = len(popt) - int(_phys_free_mask.sum())
                info["n_fixed_params"] = int((~_phys_free_mask).sum())
                popt = np.concatenate(
                    [
                        popt[:n_prefix],
                        restore_by_mask_numpy(
                            popt[n_prefix:], resolved_physical.values_full, _phys_free_mask
                        ),
                    ]
                )
                if pcov is not None:
                    n_full = n_prefix + n_physical
                    full_cov = np.zeros((n_full, n_full))
                    free_idx = list(range(n_prefix)) + [
                        n_prefix + i for i, free in enumerate(_phys_free_mask) if free
                    ]
                    full_cov[np.ix_(free_idx, free_idx)] = pcov
                    pcov = full_cov

        except (ValueError, RuntimeError, TypeError, OSError, MemoryError) as e:
            logger.error("NLSQ optimization failed: %s", e)
            # Return failed result (T012, T017: include cache metadata)
            execution_time = time.time() - start_time
            failed_params, failed_unc = failed_fit_vector(
                initial_params, resolved_physical, stripped=_phys_free_mask is not None
            )
            n_params = failed_params.size
            return OptimizationResult(
                parameters=failed_params,
                # No solve: free uncertainties unknown and flagged, held ones zero.
                uncertainties=failed_unc,
                covariance=np.full((n_params, n_params), np.nan),
                chi_squared=float("inf"),
                reduced_chi_squared=float("inf"),
                convergence_status="failed",
                iterations=0,
                execution_time=execution_time,
                device_info={
                    "device": "cpu",
                    "adapter": "NLSQAdapter",
                    "cache_hit": cache_hit,
                    "jit_compiled": jit_compiled,
                    "error": str(e),
                },
                recovery_actions=[],
                quality_flag="poor",
                nlsq_diagnostics={"covariance_is_placeholder": True},
            )

        execution_time = time.time() - start_time

        # Convert to OptimizationResult (T012, T017: pass cache metadata)
        opt_result = self._convert_nlsq_result(
            popt=np.asarray(popt),
            pcov=np.asarray(pcov) if pcov is not None else None,
            info=info if isinstance(info, dict) else {},
            n_data=n_data,
            execution_time=execution_time,
            cache_hit=cache_hit,
            jit_compiled=jit_compiled,
        )
        opt_result.uncertainties = zero_fixed_uncertainties(
            opt_result.uncertainties, resolved_physical
        )

        logger.info(
            "NLSQAdapter.fit completed: chi2=%.6g, reduced_chi2=%.6g, status=%s, time=%.2fs",
            opt_result.chi_squared,
            opt_result.reduced_chi_squared,
            opt_result.convergence_status,
            execution_time,
        )

        return opt_result

    def is_available(self) -> bool:
        """Check if NLSQ CurveFit is available."""
        return NLSQ_CURVEFIT_AVAILABLE


def get_adapter(config: AdapterConfig | None = None) -> NLSQAdapter:
    """Construct an :class:`NLSQAdapter` instance.

    Parameters
    ----------
    config : AdapterConfig | None, optional
        Adapter configuration.

    Returns
    -------
    NLSQAdapter
        A new adapter instance.

    Raises
    ------
    ImportError
        If NLSQ ``CurveFit`` is not available.
    """
    return NLSQAdapter(config=config)


def is_adapter_available() -> bool:
    """Check whether :class:`NLSQAdapter` can be used.

    Returns
    -------
    bool
        ``True`` if the NLSQ ``CurveFit`` class is available.
    """
    return NLSQ_CURVEFIT_AVAILABLE
