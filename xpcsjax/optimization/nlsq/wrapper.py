"""NLSQ Wrapper for Homodyne Optimization.

Role and When to Use
--------------------

**NLSQWrapper** (this module) is the **stable fallback adapter** for:
- Complex optimizations requiring full anti-degeneracy integration
- laminar_flow mode with many phi angles (> 6)
- Large datasets (> 100M points) requiring streaming/chunking strategies
- Custom transforms or advanced recovery mechanisms
- Production stability where reliability is critical

Use **NLSQAdapter** instead for:
- Standard optimizations (static_isotropic mode)
- Small to medium datasets (< 10M points)
- Multi-start optimization (model caching provides 3-5× speedup)
- Performance-critical workflows requiring JIT compilation

**Key Differences:**

* Model caching: NLSQWrapper=None, NLSQAdapter=Built-in
* JIT compilation: NLSQWrapper=Manual, NLSQAdapter=Auto
* Anti-degeneracy layers: NLSQWrapper=Full, NLSQAdapter=Via the injected AntiDegeneracyController
* Recovery system: NLSQWrapper=3-attempt, NLSQAdapter=NLSQ native
* Streaming support: NLSQWrapper=Full custom, NLSQAdapter=Via NLSQ

**Decision Guide:**

1. If you need robust streaming for 100M+ points: Use NLSQWrapper
2. If you need full anti-degeneracy control: Use NLSQWrapper
3. If you need maximum speed for multi-start optimization: Use NLSQAdapter
4. Default recommendation: NLSQAdapter with automatic fallback to NLSQWrapper

This module provides an adapter layer between homodyne's optimization API
and the NLSQ package's trust-region nonlinear least squares interface.

The NLSQWrapper class implements the Adapter pattern to translate:
- Homodyne's multi-dimensional XPCS data → NLSQ's flattened array format
- Homodyne's parameter bounds tuple → NLSQ's (lower, upper) format
- NLSQ's (popt, pcov) output → Homodyne's OptimizationResult dataclass

Key Features:
- Automatic dataset size detection and strategy selection
- Angle-stratified chunking for per-angle parameter compatibility
- Intelligent error recovery with 3-attempt retry strategy (T022-T024)
- Actionable error diagnostics with 5 error categories
- CPU-optimized execution through JAX
- Progress logging and convergence diagnostics
- Scientifically validated (7/7 validation tests passed, T036-T041)
- Serves as fallback when NLSQAdapter fails

Per-Angle Scaling Fix:
- Fixes silent optimization failures with per-angle parameters on large datasets
- Applies angle-stratified chunking when: per_angle_scaling=True AND n_points>100k
- Ensures every NLSQ chunk contains all phi angles → gradients always well-defined
- <1% performance overhead (0.15s for 3M points)
- Reference: ultra-think-20251106-012247

Reduced-chi2 / covariance DOF semantics (Phase 5, spec §5):
- The laminar standard in-memory path resolves the per-angle scaling mode via the
  single ``resolve_per_angle_mode`` owner and slices the optimizer vector via the
  canonical ``ParameterIndexMapper``.
- ``averaged`` solves a COMPRESSED optimizer vector (``n_physics + 2``) but the s²
  / reduced-chi2 DOF use the EXPANDED constrained-model count ``2*n_phi + n_physics``
  (``reduced_chi2_dof_basis == "expanded_constrained_model"``). Using the compressed
  count would underestimate s² and yield artificially tight pcov.
- ``individual`` optimizer DOF == expanded DOF (identical).
- ``constant`` freezes scaling (zero scaling DOF) -> ``n_physics``
  (``reduced_chi2_dof_basis == "physics_only"``).
- ``n_dof_effective`` / ``reduced_chi2_dof_basis`` / ``n_optimized`` /
  ``per_angle_mode`` are stamped onto ``nlsq_diagnostics`` for auditability.

Production Status:
- Production-ready with comprehensive error recovery
- Scientifically validated (100% test pass rate)
- Parameter recovery accuracy: 2-14% on core parameters
- Sub-linear performance scaling with dataset size
- Per-angle scaling compatible with large datasets

References
----------
- NLSQ Package: https://github.com/imewei/NLSQ
- Validation: See tests/validation/test_scientific_validation.py (T036-T041)
- Documentation: See CHANGELOG.md and CLAUDE.md for detailed status
"""

import contextlib
import copy
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np

# ruff: noqa: I001
# Import order is INTENTIONAL: nlsq must be imported BEFORE JAX
# This enables automatic x64 (double precision) configuration per NLSQ best practices
# Reference: https://nlsq.readthedocs.io/en/latest/guides/advanced_features.html
from nlsq import curve_fit, curve_fit_large

# Try importing AdaptiveHybridStreamingOptimizer (available in recent NLSQ releases)
# This is the preferred streaming optimizer - the old StreamingOptimizer was removed in a recent NLSQ release
# Fixes: 1) Shear-term weak gradients, 2) Slow convergence, 3) Crude covariance
try:
    from nlsq import AdaptiveHybridStreamingOptimizer, HybridStreamingConfig

    STREAMING_AVAILABLE = True  # For backwards compatibility
    HYBRID_STREAMING_AVAILABLE = True
except ImportError:
    STREAMING_AVAILABLE = False
    HYBRID_STREAMING_AVAILABLE = False
    AdaptiveHybridStreamingOptimizer = None
    HybridStreamingConfig = None

import logging

from xpcsjax.utils.logging import get_logger

from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.config.types import coerce_finite_float, dict_section
from xpcsjax.optimization.nlsq.nlsq_settings import diagnostics_flag, extract_nlsq_settings
from xpcsjax.optimization.nlsq.covariance import finalize_covariance
from xpcsjax.optimization.nlsq.adapter_base import (
    PER_ANGLE_SCALING_REMOVED_MSG,
    NLSQAdapterBase,
)
from xpcsjax.optimization.nlsq.result_helpers import (
    _LAMINAR_L5_INACTIVE,
    _info_cov_placeholder,
    _laminar_anti_degeneracy_block,
    _uncertainties_from_pcov,
)
from xpcsjax.optimization.nlsq.results import (
    FunctionEvaluationCounter,
    OptimizationResult,
    UseSequentialOptimization,
    UNEXPLAINED_NRMSE,
    sigma_basis_of,
)
from xpcsjax.optimization.nlsq.strategies.chunking import (
    StratificationDiagnostics,
    analyze_angle_distribution,
    compute_stratification_diagnostics,
    create_angle_stratified_data,
    create_angle_stratified_indices,
    estimate_stratification_memory,
    format_diagnostics_report,
    should_use_stratification,
)
from xpcsjax.optimization.nlsq.strategies.residual import (
    StratifiedResidualFunction,
)
from xpcsjax.optimization.nlsq.strategies.residual_jit import (
    StratifiedResidualFunctionJIT,
)

from xpcsjax.optimization.nlsq.chunked_gls import (
    SEQUENTIAL_COMBINATION_KEY,
    SEQUENTIAL_COMBINATION_NOTE,
    surface_chunked_gls,
)

# Fallback chain logic (extracted to fallback_chain.py)
from xpcsjax.optimization.nlsq.fallback_chain import (
    OptimizationStrategy,
    data_residuals_at,
    execute_optimization_with_fallback,
    handle_nlsq_result,
)
from xpcsjax.optimization.nlsq.recovery import (
    DROPPED_CHUNKS_NOTE,
    build_least_squares_rescue_params,
    build_quantile_rescue_params,
    collapsed_fit_nrmse,
    execute_with_recovery,
    raise_d_offset_bound,
)
from xpcsjax.optimization.nlsq.strategies.stratified_ls import (
    create_stratified_chunks,
    fit_with_stratified_least_squares,
)
from xpcsjax.optimization.nlsq.strategies.hybrid_streaming_layers import apply_master_switch
from xpcsjax.optimization.nlsq.strategies.hybrid_streaming import (
    fit_with_hybrid_streaming_optimizer,
    fit_with_stratified_hybrid_streaming,
)


from xpcsjax.optimization.nlsq.strategies.sequential import (
    JAC_SAMPLE_SIZE,
    optimize_per_angle_sequential,
)
from xpcsjax.core.physics_nlsq import compute_g2_scaled
from xpcsjax.core.physics_utils import diffusion_term_is_lost
from xpcsjax.core.diagonal_correction import (
    apply_diagonal_correction,
    apply_diagonal_correction_batch,
)
from xpcsjax.optimization.nlsq.transforms import (
    adjust_covariance_for_transforms,
    apply_forward_shear_transforms_to_bounds,
    apply_forward_shear_transforms_to_vector,
    apply_inverse_shear_transforms_to_vector,
    apply_inverse_shear_transforms_to_vector_jax,
    build_per_parameter_x_scale,
    build_physical_index_map,
    format_x_scale_for_log,
    normalize_x_scale_map,
    parse_shear_transform_config,
    wrap_model_function_with_transforms,
    wrap_stratified_function_with_transforms,
)

# Anti-Degeneracy Defense System

# Memory management utilities (extracted to memory.py for reduced complexity)
from xpcsjax.optimization.nlsq.data_prep import (
    count_residual_rows,
    full_sigma_grid,
    require_single_time_axis,
    rows_to_sorted_phi_index,
    sigma_in_sorted_phi_order,
    sigma_per_row,
    sigma_on_data_grid,
)
from xpcsjax.optimization.nlsq.memory import (
    NLSQStrategy,
    config_memory_fraction,
    select_nlsq_strategy,
)

# Parameter utilities (extracted to parameter_utils.py for reduced complexity)
from xpcsjax.optimization.nlsq.parameter_utils import (
    ResolvedPhysicalParameters,
    resolve_physical_for_direct_call,
    build_parameter_labels as _build_parameter_labels,
    classify_parameter_status as _classify_parameter_status,
    restore_by_mask_jax,
    restore_by_mask_numpy,
    sample_xdata as _sample_xdata,
    strip_by_mask,
    compute_jacobian_stats as _compute_jacobian_stats,
    compute_consistent_per_angle_init as _compute_consistent_per_angle_init,
)
from xpcsjax.optimization.nlsq.anti_degeneracy_diagnostics import (
    assemble_anti_degeneracy_diagnostics,
)
from xpcsjax.optimization.nlsq.config import (
    resolve_loss_name,
    safe_float,
    safe_int,
    safe_positive_int,
)
from xpcsjax.optimization.nlsq.robust_loss import data_cost, stamp_cost
from xpcsjax.optimization.nlsq.heterodyne_config import safe_bool

# Module-level logger
_memory_logger = get_logger(__name__)

# Stratified data of at least this many points takes the stratified least-squares route
# (a module constant so a test can reach the route on a small dataset).
STRATIFIED_LS_MIN_POINTS = 1_000_000


def memory_decision_to_strategy(decision: NLSQStrategy) -> OptimizationStrategy:
    """Map the memory-based decision onto the fallback chain's strategy.

    When the dense solve fits in memory (``STANDARD``) it is solved in full with NLSQ's
    ``trf`` at every size. The ``OptimizationStrategy.LARGE`` and ``CHUNKED`` tiers (the latter from an ``OUT_OF_CORE``
    decision) go
    through ``curve_fit_large``, which at 1M points or more fits chunks separately and
    combines them: not full-batch equivalent for nonlinear, robust-loss or bounded fits.
    ``LARGE`` stays reachable through ``performance.strategy_override`` and as a fallback,
    where the result is flagged as approximate.
    """
    if decision == NLSQStrategy.HYBRID_STREAMING:
        return OptimizationStrategy.STREAMING
    if decision == NLSQStrategy.OUT_OF_CORE:
        return OptimizationStrategy.CHUNKED
    if decision == NLSQStrategy.STANDARD:
        return OptimizationStrategy.STANDARD
    raise ValueError(f"unhandled memory strategy decision: {decision!r}")


def _resolve_recovery_convergence(nlsq_settings: Mapping[str, Any]) -> dict[str, float]:
    """Pick the solver tolerances ``execute_with_recovery`` should honour from raw config.

    A key that is absent keeps the recovery path's own default. A raw YAML value that is
    non-finite, beyond float range or non-numeric is dropped with a warning (never raised),
    so one bad entry cannot abort the fit at setup.
    """
    resolved: dict[str, float] = {}
    for key, raw, as_int in (
        ("gtol", nlsq_settings.get("gtol"), False),
        ("ftol", nlsq_settings.get("ftol", nlsq_settings.get("tolerance")), False),
        ("xtol", nlsq_settings.get("xtol"), False),
        ("max_nfev", nlsq_settings.get("max_iterations", nlsq_settings.get("max_nfev")), True),
    ):
        if raw is None:
            continue
        try:
            value = coerce_finite_float(raw, context=f"nlsq.{key}")
            resolved[key] = int(value) if as_int else value  # type: ignore[assignment]
        except (TypeError, ValueError, OverflowError) as exc:
            _memory_logger.warning("Ignoring invalid nlsq.%s=%r for recovery (%s)", key, raw, exc)
    return resolved


def _resolve_recovery_max_attempts(nlsq_settings: Mapping[str, Any]) -> int | None:
    """Return ``recovery.max_attempts`` from raw config, or ``None`` when unset or invalid.

    An invalid value (non-numeric, non-finite) is dropped with a warning, never raised.
    """
    recovery = nlsq_settings.get("recovery")
    raw = recovery.get("max_attempts") if isinstance(recovery, Mapping) else None
    if raw is None:
        return None
    try:
        return int(coerce_finite_float(raw, context="nlsq.recovery.max_attempts"))
    except (TypeError, ValueError, OverflowError) as exc:
        _memory_logger.warning("Ignoring invalid nlsq.recovery.max_attempts=%r (%s)", raw, exc)
        return None


def _homodyne_l4_monitoring_enabled(config: Any) -> tuple[bool, float, int]:
    """Read the homodyne L4 gradient-monitoring gate from the config.

    The flag lives at ``optimization.nlsq.anti_degeneracy.gradient_monitoring``
    (mirroring ``AntiDegeneracyConfig`` / the mode YAML templates). When that
    block is absent the gate defaults to **disabled** so behavior is unchanged
    for configs that never opted into L4 — the live solve path must be a no-op
    unless monitoring is explicitly requested.

    Returns ``(enabled, ratio_threshold, consecutive_triggers)``.
    """
    ratio_threshold = 0.01
    consecutive_triggers = 5
    if config is None or not hasattr(config, "config"):
        return False, ratio_threshold, consecutive_triggers
    try:
        gm = apply_master_switch(
            dict_section(
                extract_nlsq_settings(config.config),
                "anti_degeneracy",
            )
        ).get("gradient_monitoring", {})
    except AttributeError:
        return False, ratio_threshold, consecutive_triggers
    if not isinstance(gm, dict):
        return False, ratio_threshold, consecutive_triggers
    enabled = bool(gm.get("enable", False))
    # A bad value (non-numeric, NaN/inf, out of float range) keeps the default.
    try:
        ratio_threshold = coerce_finite_float(
            gm.get("ratio_threshold", ratio_threshold),
            context="gradient_monitoring.ratio_threshold",
        )
    except (TypeError, ValueError):
        _memory_logger.warning(
            "gradient_monitoring.ratio_threshold=%r is not a finite number; using %r",
            gm.get("ratio_threshold"),
            ratio_threshold,
        )
    try:
        raw_triggers = gm.get("consecutive_triggers", consecutive_triggers)
        consecutive_triggers = int(
            coerce_finite_float(raw_triggers, context="consecutive_triggers")
        )
    except (TypeError, ValueError):
        _memory_logger.warning(
            "gradient_monitoring.consecutive_triggers=%r is not a finite number; using %r",
            gm.get("consecutive_triggers"),
            consecutive_triggers,
        )
    return enabled, ratio_threshold, consecutive_triggers


def _build_homodyne_l4_callback(
    config: Any,
    solver_residual_fn: Callable[..., np.ndarray],
    xdata: np.ndarray,
    ydata: np.ndarray,
    validated_params: np.ndarray,
    per_angle_scaling: bool,
    n_phi: int,
    n_physical: int,
    *,
    on_iteration: "Callable[[int, float], None] | None" = None,
) -> tuple[Any, Any]:
    """Build the L4 per-iteration gradient-collapse monitor + curve_fit callback.

    Returns ``(None, None)`` when monitoring is disabled (so the caller passes
    no callback and the fit is unchanged). When enabled, returns
    ``(monitor, callback)`` where the monitor watches the HOMODYNE per-angle-FIRST
    layout ``[per_angle (2*n_phi) | physical (n_physical)]`` and the callback is
    strictly observational — Phase-0 proved NLSQ's curve_fit callback fires
    per-iteration and never perturbs the solve.

    ``solver_residual_fn`` is the NLSQ MODEL function ``f(xdata, *params) -> y``
    (NLSQ forms residuals internally), so the monitored loss reconstructs the
    least-squares objective ``0.5 * sum((model(xdata, *p) - ydata) ** 2)``.

    Parameters
    ----------
    on_iteration : callable or None, default None
        Optional observer ``(iteration: int, cost: float) -> None`` called after
        the existing L4 work on every solver iteration.  When ``None`` (default),
        this function returns the existing callback object **unchanged** so the
        call chain is byte-identical to today.  A raising observer is silently
        swallowed so it cannot abort the fit.
    """
    if on_iteration is not None:
        # A recovery retry restarts the solver's iteration count at 1; keep the
        # index the observer sees non-decreasing across restarts.
        _observer, _seen = on_iteration, [0, 0]  # [offset, last raw index]

        def on_iteration(iteration: int, cost: float) -> None:
            if iteration < _seen[1]:
                _seen[0] += _seen[1]
            _seen[1] = iteration
            _observer(_seen[0] + iteration, cost)

    enabled, ratio_threshold, consecutive_triggers = _homodyne_l4_monitoring_enabled(config)
    if enabled and per_angle_scaling and len(validated_params) == n_physical:
        # `constant` per-angle mode freezes the scaling out of the optimizer
        # vector entirely (head length 0), so the physics/per-angle gradient
        # ratio L4 watches is undefined. Without this the fallback split below
        # would monitor the first two PHYSICS params as the "per-angle" block
        # and report an arbitrary ratio / spurious collapse.
        _memory_logger.debug(
            "L4 gradient monitor disabled: per-angle scaling is frozen (constant mode), "
            "so the physical/per-angle gradient ratio is undefined."
        )
        enabled = False
    if not enabled:
        # L4 disabled: return (None, None) when no observer, or an observer-only
        # callback when on_iteration is set (so the observer fires even without L4).
        if on_iteration is None:
            return None, None

        def _observer_only(
            iteration: Any, cost: Any, params: Any, info: Any = None, **kw: Any
        ) -> None:
            with contextlib.suppress(Exception):
                on_iteration(int(iteration), float(cost))

        return None, _observer_only

    from xpcsjax.optimization.nlsq.gradient_monitor import (
        GradientCollapseMonitor,
        GradientMonitorConfig,
        build_gradient_collapse_callback,
    )

    total = len(validated_params)
    if per_angle_scaling and total >= (2 * n_phi + n_physical):
        # Per-angle-FIRST: [per_angle (2*n_phi) | physical (n_physical)].
        per_angle_indices = list(range(0, 2 * n_phi))
        physical_indices = list(range(2 * n_phi, 2 * n_phi + n_physical))
    else:
        # Scalar layout: [contrast, offset | physical]. Two scaling slots.
        per_angle_indices = [0, 1]
        physical_indices = list(range(2, total))

    gm_cfg = GradientMonitorConfig(
        ratio_threshold=ratio_threshold,
        consecutive_triggers=consecutive_triggers,
        check_interval=1,
    )
    monitor = GradientCollapseMonitor(
        gm_cfg,
        physical_indices=physical_indices,
        per_angle_indices=per_angle_indices,
    )

    _xdata = jnp.asarray(xdata)
    _ydata = jnp.asarray(ydata)

    def _loss(p: Any) -> Any:
        model = solver_residual_fn(_xdata, *p)
        return 0.5 * jnp.sum((model - _ydata) ** 2)

    grad_fn = jax.jit(jax.grad(_loss))
    _l4_callback = build_gradient_collapse_callback(monitor, grad_fn)

    # None branch: return the existing callback UNCHANGED — byte-identical to today.
    if on_iteration is None:
        return monitor, _l4_callback

    # Observer branch: wrap L4 callback + observer.  L4 work runs first,
    # then the observer is called.  A raising observer is silently swallowed.
    def _l4_plus_observer(
        iteration: Any, cost: Any, params: Any, info: Any = None, **kw: Any
    ) -> None:
        _l4_callback(iteration, cost, params, info, **kw)  # existing L4 work, unchanged
        with contextlib.suppress(Exception):
            on_iteration(int(iteration), float(cost))  # cost == SSR

    return monitor, _l4_plus_observer


def _safe_reduced_chi_squared(chi_squared: float, n_data: int, n_params: int) -> float:
    """Reduced chi-squared, guarded against n_data <= n_params.

    A degenerate/underdetermined fit (too few points per angle) would
    otherwise raise ``ZeroDivisionError`` (dof == 0) or silently return a
    negative reduced chi-squared (dof < 0) — neither of which is caught by
    the exception tuples wrapping the solve.
    """
    dof = n_data - n_params
    return chi_squared / dof if dof > 0 else float("inf")


def _resolve_time_step(data: Any) -> float:
    """Return ``data.dt`` (loaded from the configuration); it is never derived.

    The time spacing is only a check: when the smallest ``t1`` spacing differs from ``dt``, a
    warning names both values so a wrong ``dt`` (or time axis) is visible.
    """
    dt = getattr(data, "dt", None)
    if dt is None:
        raise ValueError(
            "data.dt is missing: dt must be loaded from analyzer_parameters.dt, "
            "it is not derived from the time spacing"
        )
    dt = float(dt)
    if not np.isfinite(dt):
        raise ValueError(f"dt must be finite, got {dt}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    try:
        t1_unique = np.unique(np.asarray(getattr(data, "t1", None), dtype=np.float64))
    except (TypeError, ValueError):
        return dt  # no usable numeric t1: nothing to compare against
    t1_unique = t1_unique[np.isfinite(t1_unique)]
    if len(t1_unique) > 1:
        spacing = float(np.min(np.diff(t1_unique)))
        if not np.isclose(spacing, dt, rtol=1e-6, atol=0.0):
            _memory_logger.warning(
                "configured dt=%.6g differs from the t1 spacing %.6g; using the configured dt",
                dt,
                spacing,
            )
    return dt


def _extract_n_points(data: Any) -> int:
    """Extract number of data points from various data formats.

    Handles XPCSData objects, numpy arrays, lists, and other iterables.

    Parameters
    ----------
    data : Any
        Data object with g2 attribute or array-like

    Returns
    -------
    int
        Number of data points (0 if cannot determine)
    """
    # Try g2 attribute (XPCSData)
    if hasattr(data, "g2"):
        g2 = data.g2
        if hasattr(g2, "size"):
            return int(g2.size)
        if hasattr(g2, "__len__"):
            return len(g2)
    # Try direct array-like
    if hasattr(data, "size"):
        return int(data.size)
    if hasattr(data, "__len__"):
        return len(data)
    return 0


def create_multistart_warmup_func(
    model_func: Callable[..., np.ndarray],
    xdata: np.ndarray,
    ydata: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    warmup_learning_rate: float = 0.001,
    normalize: bool = True,
    chunk_size: int = 50_000,
) -> Callable[[dict[str, Any], np.ndarray, int], Any]:
    """Create a warmup-only fit function for multi-start Phase 1 strategy.

    This function creates a warmup_fit_func compatible with the multi-start
    optimization module Phase 1 strategy. It uses the L-BFGS warmup phase
    from the NLSQ AdaptiveHybridStreamingOptimizer to quickly explore the
    parameter space without full Gauss-Newton refinement.

    Parameters
    ----------
    model_func : Callable
        Model function with signature: ``func(x, *params) -> predictions``
    xdata : np.ndarray
        Independent variable data
    ydata : np.ndarray
        Dependent variable data (observations)
    bounds : tuple[np.ndarray, np.ndarray] | None, optional
        Parameter bounds as (lower, upper)
    warmup_learning_rate : float, default=0.001
        L-BFGS line search scale for warmup phase
    normalize : bool, default=True
        Whether to use parameter normalization (recommended for scale imbalance)
    chunk_size : int, default=50000
        Points per chunk for streaming computation

    Returns
    -------
    warmup_fit_func : Callable
        Function with signature: (data, initial_params, n_iterations) -> SingleStartResult
        Compatible with run_multistart_nlsq() warmup_fit_func parameter.

    Raises
    ------
    RuntimeError
        If AdaptiveHybridStreamingOptimizer is not available

    Examples
    --------
    >>> from xpcsjax.optimization.nlsq.wrapper import create_multistart_warmup_func
    >>> from xpcsjax.optimization.nlsq.multistart import run_multistart_nlsq
    >>>
    >>> # Create warmup function
    >>> warmup_func = create_multistart_warmup_func(
    ...     model_func=my_model,
    ...     xdata=x_data,
    ...     ydata=y_data,
    ...     bounds=(lower, upper),
    ... )
    >>>
    >>> # Use with multi-start
    >>> result = run_multistart_nlsq(
    ...     data=my_data,
    ...     bounds=bounds,
    ...     config=config,
    ...     single_fit_func=full_fit_func,
    ...     warmup_fit_func=warmup_func,  # For Phase 1 strategy
    ... )

    Notes
    -----
    This function integrates with the Phase 1 multi-start strategy which:
    1. Runs parallel L-BFGS warmup from multiple starting points
    2. Selects the best warmup result
    3. Performs full Gauss-Newton refinement from the best starting point

    This approach is memory-efficient for very large datasets (>100M points)
    and provides good exploration of the parameter space.

    See Also
    --------
    xpcsjax.optimization.nlsq.multistart.run_multistart_nlsq : Main multi-start function
    xpcsjax.optimization.nlsq.multistart._run_phase1_strategy : Phase 1 strategy implementation
    """
    from xpcsjax.optimization.nlsq.multistart import SingleStartResult

    if not HYBRID_STREAMING_AVAILABLE:
        raise RuntimeError(
            "AdaptiveHybridStreamingOptimizer not available. "
            "Please upgrade NLSQ: pip install --upgrade nlsq"
        )

    def warmup_fit_func(
        data: dict[str, Any],
        initial_params: np.ndarray,
        n_iterations: int,
    ) -> SingleStartResult:
        """Run warmup-only optimization from a starting point.

        Parameters
        ----------
        data : dict
            Data dictionary (not used directly; uses captured xdata/ydata)
        initial_params : np.ndarray
            Initial parameter values
        n_iterations : int
            Number of L-BFGS warmup iterations

        Returns
        -------
        SingleStartResult
            Optimization result with warmup parameters and cost
        """
        import time

        start_time = time.perf_counter()

        try:
            # Configure for warmup-only: skip Gauss-Newton phase
            config = HybridStreamingConfig(
                normalize=normalize,
                normalization_strategy="bounds",
                warmup_iterations=n_iterations,
                max_warmup_iterations=n_iterations,  # Force stop at n_iterations
                warmup_learning_rate=warmup_learning_rate,
                gauss_newton_max_iterations=0,  # Skip GN phase
                gauss_newton_tol=1e-8,
                chunk_size=chunk_size,
                validate_numerics=True,
            )

            optimizer = AdaptiveHybridStreamingOptimizer(config)

            # Run warmup-only optimization
            result = optimizer.fit(
                data_source=(xdata, ydata),
                func=model_func,
                p0=initial_params,
                bounds=bounds,
                verbose=0,  # Quiet mode
            )

            # Extract results
            final_params = np.asarray(result["x"])

            # Compute chi-squared from final cost
            # The optimizer returns cost as 0.5 * sum(residuals^2)
            diagnostics = result.get("streaming_diagnostics", {})
            warmup_diag = diagnostics.get("warmup_diagnostics", {})
            final_loss = warmup_diag.get("final_loss", float("inf"))

            # Convert loss to chi-squared (loss = 0.5 * chi_sq for LSQ)
            chi_squared = 2.0 * final_loss if final_loss != float("inf") else float("inf")

            wall_time = time.perf_counter() - start_time

            return SingleStartResult(
                start_idx=0,
                initial_params=initial_params,
                final_params=final_params,
                chi_squared=chi_squared,
                success=result.get("success", False),
                n_iterations=n_iterations,
                wall_time=wall_time,
                message="L-BFGS warmup completed",
            )

        except (ValueError, RuntimeError, OSError) as e:
            wall_time = time.perf_counter() - start_time
            return SingleStartResult(
                start_idx=0,
                initial_params=initial_params,
                final_params=initial_params,
                chi_squared=float("inf"),
                success=False,
                n_iterations=0,
                wall_time=wall_time,
                message=f"Warmup failed: {str(e)}",
            )

    return warmup_fit_func


def _routing_effective_n_params(
    analysis_mode: AnalysisMode,
    ad_cfg: dict[str, Any],
    *,
    n_phi: int,
    n_physical: int,
    actual_n_params: int,
) -> int:
    """Effective optimizer parameter count for memory-strategy routing.

    The pre-check that decides in-memory vs out-of-core sizing must use the SAME
    per-angle param count the optimizer will actually build. Resolves the
    requested per-angle mode through the static pin
    (:func:`resolve_per_angle_mode_static_pinned`) so static fits — always the
    dense ``individual`` layout — route on ``2*n_phi + n_physical`` and never
    under-estimate Jacobian memory from a reduced averaged/constant count (which
    would mis-route a large static dataset away from out-of-core handling and
    fail late with avoidable OOM). Laminar routing is unchanged: the pin is a
    no-op for ``laminar_flow``, so averaged -> ``n_physical + 2`` and constant ->
    ``n_physical`` exactly as before.
    """
    from xpcsjax.optimization.nlsq.per_angle_mode import (
        resolve_per_angle_mode_static_pinned,
    )

    resolved = resolve_per_angle_mode_static_pinned(
        ad_cfg.get("per_angle_mode", "auto"),
        n_phi,
        ad_cfg.get("constant_scaling_threshold", 3),
        is_laminar_flow=(analysis_mode == AnalysisMode.LAMINAR_FLOW),
    )
    if resolved == "averaged":
        return n_physical + 2
    if resolved == "constant":
        return n_physical
    return actual_n_params


class NLSQWrapper(NLSQAdapterBase):
    """Adapter for NLSQ-package integration with homodyne optimization.

    Translates between homodyne's optimization API and the NLSQ package's
    ``curve_fit`` interface. This is xpcsjax's standard (inline) optimization
    path: it calls NLSQ's ``CurveFit`` directly and owns the surrounding
    strategy (memory-aware routing via
    :func:`~xpcsjax.optimization.nlsq.strategies.select_nlsq_strategy`, bounds
    and transforms, chunking, error recovery). It does NOT instantiate the
    :class:`~xpcsjax.optimization.nlsq.anti_degeneracy_controller.AntiDegeneracyController`
    — that controller is path-specific to the CMA-ES and stratified-LS paths —
    and the in-memory path runs no L2/L3 layers. Responsibilities handled here:

    - Data format transformations.
    - Parameter validation and bounds checking.
    - Automatic strategy selection for large datasets.
    - Hybrid error handling and recovery.

    Examples
    --------
    >>> wrapper = NLSQWrapper(enable_large_dataset=True)
    >>> result = wrapper.fit(data, config, initial_params, bounds, analysis_mode)
    """

    def __init__(
        self,
        enable_large_dataset: bool = True,
        enable_recovery: bool = True,
        max_retries: int = 2,
        fast_mode: bool = False,
    ) -> None:
        """Initialize NLSQWrapper.

        Parameters
        ----------
        enable_large_dataset : bool, default True
            Permit the ``curve_fit_large`` tier (chunked GLS at 1M points or more, flagged
            approximate). Fits that fit in memory use ``trf`` at any size.
        enable_recovery : bool, default True
            Enable automatic error-recovery strategies.
        max_retries : int, default 2
            Maximum retry attempts per batch.
        fast_mode : bool, default False
            Disable non-essential checks for <1% overhead (Task 5.5).
        """
        self.enable_large_dataset = enable_large_dataset
        self.enable_recovery = enable_recovery
        self.max_retries = max_retries
        self.fast_mode = fast_mode

        # Best parameter tracking
        self.best_params = None
        self.best_loss = float("inf")
        self.best_batch_idx = -1

    @staticmethod
    def _get_physical_param_names(analysis_mode: AnalysisMode) -> list[str]:
        """Get physical parameter names for a given analysis mode.

        Parameters
        ----------
        analysis_mode : AnalysisMode
            One of ``static_anisotropic``, ``static_isotropic``, or
            ``laminar_flow``.

        Returns
        -------
        list of str
            Physical parameter names (excludes scaling parameters).

        Raises
        ------
        ValueError
            If ``analysis_mode`` is not recognized.
        """
        from xpcsjax.optimization.nlsq.nlsq_settings import (
            get_physical_param_names,
        )

        return get_physical_param_names(analysis_mode)

    @staticmethod
    def _extract_nlsq_settings(config: Any) -> dict[str, Any]:
        """Return NLSQ-specific settings from the config tree (if present)."""
        from xpcsjax.optimization.nlsq.nlsq_settings import (
            extract_nlsq_settings,
        )

        return extract_nlsq_settings(config)

    @staticmethod
    def _handle_nlsq_result(
        result: Any,
        strategy: OptimizationStrategy,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Normalize NLSQ return values to consistent format.

        Delegates to fallback_chain.handle_nlsq_result().
        """
        return handle_nlsq_result(result, strategy)

    if TYPE_CHECKING:
        from xpcsjax.config.manager import ConfigManager

    def fit(
        self,
        data: Any,
        config: "ConfigManager | dict[str, Any]",
        initial_params: np.ndarray | None = None,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        analysis_mode: AnalysisMode = AnalysisMode.STATIC_ISOTROPIC,
        per_angle_scaling: bool = True,  # REQUIRED: per-angle is physically correct
        diagnostics_enabled: bool = False,
        shear_transforms: dict[str, Any] | None = None,
        per_angle_scaling_initial: dict[str, list[float]] | None = None,
        *,
        on_iteration: "Callable[[int, float], None] | None" = None,
        resolved_physical: ResolvedPhysicalParameters | None = None,
        rank_cost: bool = False,
    ) -> OptimizationResult:
        """Execute NLSQ optimization with automatic strategy selection.

        ``rank_cost`` (internal; multistart workers): under a non-linear loss, attach the
        configured-loss cost of the data-only residual to the result privately
        (``robust_loss.take_cost``); routes without a data residual attach none.

        Primary public entry point of :class:`NLSQWrapper`. Selects a
        memory-aware strategy, prepares bounds and transforms, runs the NLSQ
        trust-region solve (with error recovery), and assembles an
        :class:`~xpcsjax.optimization.nlsq.results.OptimizationResult`. When
        ``enable_recovery`` is True and a single-start solve collapses onto a
        flat baseline (misfit at least ``results.UNEXPLAINED_NRMSE`` of the data spread)
        or loses its diffusion term (D(t) at its floor at every frame), at most two
        additional solves run from other starts (honouring bounds and held parameters)
        and the lowest configured-loss result is kept. Out-of-core, stratified least
        squares and hybrid streaming allow only one extra solve, on the same route.

        Parameters
        ----------
        data : Any
            XPCS experimental data.
        config : Any
            Configuration manager with optimization settings.
        initial_params : np.ndarray, optional
            Initial parameter guess (auto-loaded if ``None``).
        bounds : tuple of np.ndarray, optional
            Parameter bounds as a ``(lower, upper)`` tuple.
        analysis_mode : AnalysisMode, default ``AnalysisMode.STATIC_ISOTROPIC``
            Analysis mode (e.g. ``static_isotropic`` or ``laminar_flow``).
        per_angle_scaling : bool, default True
            MUST be ``True``. Per-angle contrast/offset parameters are
            physically correct because each scattering angle has different
            optical properties and detector responses. Legacy scalar mode
            (``False``) is no longer supported and raises.
        diagnostics_enabled : bool, default False
            Emit the ``nlsq_diagnostics`` block when ``True`` (or when enabled
            in config).
        shear_transforms : dict, optional
            Shear-transform configuration (laminar flow).
        per_angle_scaling_initial : dict, optional
            Initial per-angle scaling values keyed by parameter name.
        resolved_physical : ResolvedPhysicalParameters | None, optional
            Pre-resolved free/fixed physical-parameter split (see
            :func:`~xpcsjax.optimization.nlsq.parameter_utils.resolve_optimized_physical_parameters`).
            Threaded into every dispatched tier (sequential, out-of-core,
            hybrid-streaming, stratified-LS); fixed positions are restored
            into the returned ``result.parameters`` at their configured
            value with a zero covariance row/column. ``None`` is a no-op.

        Returns
        -------
        OptimizationResult
            Converged parameters and diagnostics.

        Raises
        ------
        ValueError
            If bounds are invalid (lower > upper) or if ``per_angle_scaling`` is
            ``False``.

        Examples
        --------
        >>> wrapper = NLSQWrapper()
        >>> result = wrapper.fit(data, config, initial_params, bounds,
        ...                      analysis_mode=AnalysisMode.LAMINAR_FLOW)
        """
        import time

        # nlsq imported at module level (line 36) for automatic x64 configuration

        logger = get_logger(__name__)

        # BREAKING CHANGE (Nov 2025): Validate per-angle scaling is enabled
        # Legacy scalar contrast/offset mode is not physically meaningful
        if not per_angle_scaling:
            logger.error(
                "Legacy scalar contrast/offset mode (per_angle_scaling=False) is no longer supported. "
                "Single contrast/offset parameters are not physically meaningful as each scattering "
                "angle has different optical properties and detector responses. "
                "Per-angle scaling is required for physically correct NLSQ optimization."
            )
            raise ValueError(PER_ANGLE_SCALING_REMOVED_MSG)

        # Start timing
        start_time = time.time()

        # Direct callers skip fit_nlsq_jax's own check.
        require_single_time_axis(data)

        # Direct callers skip core's normalization, and the standard path would
        # fit a sigma it cannot gather as unweighted.
        sigma, g2 = getattr(data, "sigma", None), getattr(data, "g2", None)
        if sigma is not None and g2 is not None and not hasattr(data, "phi_flat"):
            if np.shape(sigma) != np.shape(g2):
                data = copy.copy(data)
                data.sigma = sigma_on_data_grid(sigma, np.shape(g2))

        # A direct call also skips core's dt / gap resolution. Both are instrument settings
        # loaded from the configuration; a value carried by the data is only checked against it.
        from xpcsjax.optimization.nlsq.core import (
            _resolve_dt_for_local_fit,
            _resolve_gap_for_local_fit,
        )

        data = copy.copy(data)
        data.L = _resolve_gap_for_local_fit(config, getattr(data, "L", None), analysis_mode)
        data.dt = _resolve_dt_for_local_fit(config, getattr(data, "dt", None))

        physical_param_names = self._get_physical_param_names(analysis_mode)

        nlsq_settings = self._extract_nlsq_settings(config)
        loss_name = nlsq_settings.get("loss") or "soft_l1"
        self._rank_loss = loss_name if rank_cost and loss_name != "linear" else None
        # Resolve recovery-path solver tolerances from the config so the
        # error-recovery executor honors user ftol/gtol/xtol/max_iterations instead
        # of its hard-coded 1e-6 / 5000 defaults. Keys left unset fall back inside
        # execute_with_recovery, so an absent config leaves the recovery solve
        # byte-identical to before.
        _recovery_convergence = _resolve_recovery_convergence(nlsq_settings)
        self._recovery_convergence = _recovery_convergence
        self._recovery_max_attempts = _resolve_recovery_max_attempts(nlsq_settings)
        self._recovery_progress = nlsq_settings.get("progress")
        trust_region_scale = safe_float(nlsq_settings.get("trust_region_scale"), 1.0)
        if trust_region_scale <= 0:
            trust_region_scale = 1.0
        x_scale_override = nlsq_settings.get("x_scale")
        x_scale_value = x_scale_override if x_scale_override is not None else "jac"
        x_scale_map_config = normalize_x_scale_map(nlsq_settings.get("x_scale_map"))
        diagnostics_cfg = nlsq_settings.get("diagnostics") or {}
        diagnostics_enabled = diagnostics_enabled or diagnostics_flag(diagnostics_cfg, False)
        diagnostics_sample_size = safe_int(diagnostics_cfg.get("sample_size"), 2048)
        diagnostics_payload = (
            {"solver_settings": {"loss": loss_name}} if diagnostics_enabled else None
        )
        transform_cfg = parse_shear_transform_config(shear_transforms)
        if resolved_physical is None:  # a direct call: hold what fit_nlsq_jax would hold
            resolved_physical = resolve_physical_for_direct_call(
                config, analysis_mode, initial_params, bounds
            )
        if (
            bounds is None
            and resolved_physical is not None
            and not resolved_physical.is_noop
            and resolved_physical.head_lower is not None
            and resolved_physical.head_upper is not None
            and np.asarray(initial_params).size
            == resolved_physical.head_lower.size + len(resolved_physical.physical_names)
        ):
            # Something is held and the caller gave no bounds: the solvers would load the
            # config's nominal ones (or run unbounded), which know nothing of
            # fixed_parameters / active_parameters. Materialise the resolved bounds.
            _rp = resolved_physical
            bounds = (
                np.concatenate(
                    [_rp.head_lower, np.where(_rp.free_mask, _rp.lower_full, _rp.values_full)]
                ),
                np.concatenate(
                    [_rp.head_upper, np.where(_rp.free_mask, _rp.upper_full, _rp.values_full)]
                ),
            )
        if resolved_physical is not None:
            # A held value is never reparameterised: the round trip rounds it,
            # and the solve would then run on the rounded value.
            names, free = resolved_physical.physical_names, resolved_physical.free_mask
            held = {name for name, is_free in zip(names, free, strict=True) if not is_free}
            if held & {"gamma_dot_t0", "gamma_dot_0"}:
                transform_cfg["enable_gamma_dot_log"] = False
            if "beta" in held:
                transform_cfg["enable_beta_centering"] = False

        # Step 0.5: Unified Memory-Based Strategy Selection
        # Uses pure memory estimation - no legacy point thresholds.
        n_est_points = _extract_n_points(data)
        n_params = len(initial_params) if initial_params is not None else 0

        strategy_decision = select_nlsq_strategy(
            n_est_points, n_params, config_memory_fraction(config)
        )
        logger.info(
            f"Strategy selection: {strategy_decision.strategy.value} ({strategy_decision.reason})"
        )

        recovery_loss = loss_name if self.enable_recovery and loss_name != "linear" else None

        def large_fit(
            solve: Callable[..., OptimizationResult | None],
            start: np.ndarray | None,
            limits: tuple[np.ndarray, np.ndarray] | None,
            *,
            stratified: bool = False,
        ) -> OptimizationResult | None:
            """Retry only the route that produced the collapsed result, without rerouting."""
            from xpcsjax.optimization.nlsq.results import _explains_nothing, fit_lost_diffusion_term
            from xpcsjax.optimization.nlsq.recovery import large_route_start
            from xpcsjax.optimization.nlsq.robust_loss import COST_ATTR, cost_tier, take_cost

            def score(fit: OptimizationResult) -> float | None:
                # Robust producers stamp the final data-only cost, including the
                # unstrided out-of-core refresh. Never reconstruct a full residual.
                # Only multistart needs the private cost after this decision.
                cost = getattr(fit, COST_ATTR, None) if rank_cost else take_cost(fit)
                if (
                    fit.convergence_status not in ("converged", "max_iter")
                    or not np.all(np.isfinite(fit.parameters))
                    or not math.isfinite(fit.chi_squared)
                ):
                    return math.inf
                return fit.chi_squared if loss_name == "linear" else cost

            first = solve(initial_params=start, bounds=limits)
            if first is None or not self.enable_recovery or start is None:
                return first
            old = score(first)
            n_phys = len(physical_param_names)
            lost = fit_lost_diffusion_term(first, n_phys, data.t1, data.dt)
            if not lost and not _explains_nothing(first, g2):
                return first
            if (
                first.recovery_actions[0] == "hybrid_streaming_optimizer_method"
                and first.convergence_status != "converged"
            ):
                return first  # out of iterations, not stuck: another slow solve would be too
            tag = "lost_diffusion_rescue" if lost else "collapsed_fit_scaling_rescue"

            try:
                seed, box = large_route_start(
                    data, start, limits, n_phys, resolved_physical, per_angle_scaling_initial
                )
                options = {"retry_method": first.recovery_actions[0]} if stratified else {}
                retry = solve(initial_params=seed, bounds=box, **options)
                if retry is not None:
                    new = score(retry)
                    if new is not None and cost_tier(new) == 0 and (old is None or new < old):
                        retry.recovery_actions.append(tag)
                        return retry
            except (ArithmeticError, ValueError, RuntimeError, MemoryError, OSError) as exc:
                logger.warning("Large-data retry failed, keeping original fit: %s", exc)
            first.recovery_actions.append(tag + "_kept_original")
            return first

        # Handle HYBRID_STREAMING (extreme scale - index array > 75% RAM)
        if strategy_decision.strategy == NLSQStrategy.HYBRID_STREAMING:
            if not HYBRID_STREAMING_AVAILABLE:
                logger.critical(
                    "AdaptiveHybridStreamingOptimizer required for extreme-scale "
                    f"dataset ({n_est_points:,} points) but not available."
                )
                raise MemoryError(
                    f"Dataset too large for RAM (index={strategy_decision.index_memory_gb:.1f} GB > "
                    f"threshold={strategy_decision.threshold_gb:.1f} GB) and Streaming unavailable."
                )
            # Streaming path continues below (handled by existing streaming logic)
            logger.warning(
                f"Extreme-scale dataset: {strategy_decision.reason}. "
                "Proceeding with Adaptive Hybrid Streaming."
            )

        # Handle OUT_OF_CORE (large scale - peak memory > 75% RAM)
        elif strategy_decision.strategy == NLSQStrategy.OUT_OF_CORE:
            if initial_params is None:
                raise ValueError("initial_params required for out-of-core optimization")

            validated_params = self._validate_initial_params(initial_params, bounds)
            nlsq_bounds = self._convert_bounds(bounds)

            # The out-of-core kernel always fits the DENSE per-angle vector
            # ``[contrast x n_phi | offset x n_phi | physics]`` (it slices
            # ``curr_p[:n_phi]`` as contrast). The config x0 is the COMPACT
            # ``[contrast, offset | physics]``; handing it over unexpanded made
            # the kernel read physics slots as scaling (chi2 ~ 1e13, negative
            # covariance diagonal). Expand exactly as the >=1 M recheck branch
            # does before it reaches the same kernel.
            if per_angle_scaling:
                _ooc_n_physical = len(physical_param_names)
                _ooc_n_angles = int(np.unique(np.asarray(data.phi)).size)
                if len(validated_params) == _ooc_n_physical + 2:
                    from xpcsjax.optimization.nlsq.data_prep import (
                        expand_per_angle_parameters,
                    )

                    _ooc_expanded = expand_per_angle_parameters(
                        validated_params,
                        nlsq_bounds,
                        _ooc_n_angles,
                        _ooc_n_physical,
                        logger=logger,
                    )
                    validated_params = _ooc_expanded.params
                    nlsq_bounds = _ooc_expanded.bounds
                elif len(validated_params) != _ooc_n_physical + 2 * _ooc_n_angles:
                    raise ValueError(
                        "Out-of-core parameter count mismatch: got "
                        f"{len(validated_params)}, expected {_ooc_n_physical + 2} (compact) "
                        f"or {_ooc_n_physical + 2 * _ooc_n_angles} (per-angle) for "
                        f"{_ooc_n_angles} angles."
                    )

            from xpcsjax.optimization.nlsq.wrapper_out_of_core_route import (
                run_out_of_core_route,
            )

            def ooc_solve(**start: Any) -> OptimizationResult | None:
                return run_out_of_core_route(
                    stratified_data=None,
                    data=data,
                    per_angle_scaling=per_angle_scaling,
                    physical_param_names=physical_param_names,
                    logger=logger,
                    config=config,
                    analysis_mode=analysis_mode,
                    n_points=n_est_points,
                    n_phi=int(np.unique(np.asarray(data.phi)).size),
                    resolved_physical=resolved_physical,
                    start_time=start_time,
                    strategy_reason=strategy_decision.reason,
                    recovery_tag="out_of_core_delegation",
                    fast_mode_override=self.fast_mode,
                    loss_name=loss_name,
                    rank_loss=self._rank_loss or recovery_loss,
                    **start,
                )

            ooc_result = large_fit(ooc_solve, validated_params, nlsq_bounds)
            assert ooc_result is not None
            return ooc_result

        # STANDARD strategy falls through to existing optimization path

        # Step 1: Apply angle-stratified chunking if needed (BEFORE data preparation)
        # This fixes per-angle parameter incompatibility with NLSQ chunking (ultra-think-20251106-012247)
        stratified_data = self._apply_stratification_if_needed(
            data, per_angle_scaling, config, logger
        )

        # Extract stratification diagnostics if available
        stratification_diagnostics = None
        if hasattr(stratified_data, "stratification_diagnostics"):
            stratification_diagnostics = stratified_data.stratification_diagnostics

        # Check if sequential optimization is required
        transform_state: dict[str, Any] | None = None

        if isinstance(stratified_data, UseSequentialOptimization):
            logger.info(f"Using sequential per-angle optimization: {stratified_data.reason}")
            seq_initial_params = initial_params
            seq_bounds = bounds
            if resolved_physical is not None and not resolved_physical.is_noop:
                # A held contrast / offset takes its half of the scaling head; its bounds are
                # already equal, so the solve strips it.
                if resolved_physical.has_held_scaling and seq_initial_params is not None:
                    seq_initial_params = np.array(seq_initial_params, dtype=np.float64)
                    _n_head = seq_initial_params.size - len(resolved_physical.physical_names)
                    _hold = resolved_physical.head_hold(_n_head)
                    if _hold is not None:
                        seq_initial_params[:_n_head] = np.where(
                            _hold[0], seq_initial_params[:_n_head], _hold[1]
                        )
                # Sequential's own strip_fixed_parameters/restore_fixed_parameters
                # (strategies/sequential.py) derives its free/fixed mask from
                # bounds equality (lower == upper), so narrowing bounds is enough
                # to strip the fixed physical slots out of its solve. But its
                # restore step re-inserts values FROM `initial_params` at the
                # fixed positions, not from the bounds -- and this method's raw
                # `initial_params` was never patched with the configured fixed
                # value (only `resolved_physical.values_full` was, in
                # `resolve_optimized_physical_parameters`). Patch both so the
                # restored fixed value is the configured one, not whatever
                # placeholder initial guess the fixed slot happened to carry.
                n_physical = len(resolved_physical.physical_names)
                if seq_initial_params is not None:
                    seq_initial_params = np.array(seq_initial_params, dtype=np.float64)
                # Single `is not None` narrowing for seq_lower/seq_upper's
                # whole lifetime (assign, mutate in the loop, reassemble) --
                # the original two-separate-checks-on-the-same-variable
                # pattern is runtime-safe (seq_bounds is never reassigned
                # in between) but CodeQL's static analyzer can't correlate
                # them, flagging both as "may be used before initialized"
                # (py/uninitialized-local-variable, CI CodeQL gate on PR #57).
                if seq_bounds is not None:
                    seq_lower = np.array(seq_bounds[0], dtype=np.float64)
                    seq_upper = np.array(seq_bounds[1], dtype=np.float64)
                    for i, free in enumerate(resolved_physical.free_mask):
                        if not free:
                            fixed_val = resolved_physical.values_full[i]
                            if seq_initial_params is not None:
                                seq_initial_params[-n_physical + i] = fixed_val
                            seq_lower[-n_physical + i] = fixed_val
                            seq_upper[-n_physical + i] = fixed_val
                    seq_bounds = (seq_lower, seq_upper)
                else:
                    for i, free in enumerate(resolved_physical.free_mask):
                        if not free and seq_initial_params is not None:
                            seq_initial_params[-n_physical + i] = resolved_physical.values_full[i]
            seq_result = self._run_sequential_optimization(
                stratified_data.data,
                config,
                seq_initial_params,
                seq_bounds,
                analysis_mode,
                per_angle_scaling,
                logger,
                start_time,
                x_scale_value=x_scale_override,  # unset keeps the backend default
                transform_cfg=transform_cfg,
                physical_param_names=physical_param_names,
                per_angle_scaling_initial=per_angle_scaling_initial,
            )
            if resolved_physical is not None and not resolved_physical.is_noop:
                # combine_angle_results (sequential.py) inverse-variance-weights
                # per-angle covariances; a fixed slot's per-angle variance is
                # exactly 0 everywhere, which makes it a "dead" column (no
                # usable positive variance) that falls back to a per-angle
                # SCALAR weight instead of reporting exactly-zero combined
                # variance. Force the reported uncertainty back to exactly 0.0
                # at every FIXED physical position, mirroring the equivalent
                # re-zero for the plain and out-of-core tiers above.
                from xpcsjax.optimization.nlsq.parameter_utils import (
                    zero_fixed_uncertainties,
                )

                seq_result.uncertainties = zero_fixed_uncertainties(
                    seq_result.uncertainties, resolved_physical
                )
            return seq_result

        # NEW: Check if stratified least_squares should be used (double-chunking fix)
        # Conditions:
        # 1. Stratified data was created (has phi_flat attribute)
        # 2. Per-angle scaling is enabled
        # 3. Dataset is large enough to benefit (>1M points)
        #
        # FIXED (Nov 13, 2025): Use JIT-compatible StratifiedResidualFunctionJIT
        # Solution: Padded vmap implementation with static shapes
        # - Pads chunks to uniform size (enables JIT compilation)
        # - Uses jax.vmap for parallel chunk processing (no Python loops)
        # - Masks padded values in final residuals
        # Performance: ~1% memory overhead, 10-100x speedup from vectorization
        use_stratified_least_squares = (
            hasattr(stratified_data, "phi_flat")
            and per_angle_scaling
            and hasattr(stratified_data, "g2_flat")
            and len(stratified_data.g2_flat) >= STRATIFIED_LS_MIN_POINTS
        )
        if use_stratified_least_squares:
            from xpcsjax.optimization.nlsq.wrapper_stratified_route import (
                run_stratified_ls_route,
            )

            def stratified_solve(**start: Any) -> OptimizationResult | None:
                return run_stratified_ls_route(
                    self,
                    recovery_loss=recovery_loss,
                    stratified_data=stratified_data,
                    data=data,
                    per_angle_scaling=per_angle_scaling,
                    analysis_mode=analysis_mode,
                    config=config,
                    resolved_physical=resolved_physical,
                    logger=logger,
                    start_time=start_time,
                    stratification_diagnostics=stratification_diagnostics,
                    **start,
                )

            stratified_result = large_fit(stratified_solve, initial_params, bounds, stratified=True)
            if stratified_result is not None:
                return stratified_result
            # else: fall through to Step 2 (standard in-memory path) below

        # Step 2: Prepare data
        logger.info(f"Preparing data for {analysis_mode} optimization...")
        xdata, ydata = self._prepare_xy_data(stratified_data)
        n_data = len(ydata)
        logger.info(f"Data prepared: {n_data} points")

        # Sigma weighting: only pass a per-point sigma to the solver when it is
        # genuinely heteroscedastic. Uniform sigma (e.g. the default-sigma
        # sentinel) is a no-op under linear loss but NOT under the default
        # soft_l1 loss (rescaling all residuals by a constant changes which
        # residuals get robust-compressed), so gating here keeps every existing
        # default (uniform-sigma) fit byte-identical while fixing the real
        # defect: heteroscedastic sigma silently being dropped.
        sigma_for_solver = self._prepare_sigma_data(stratified_data, n_data)
        if sigma_for_solver is not None:
            _sigma_min, _sigma_max = float(sigma_for_solver.min()), float(sigma_for_solver.max())
            # Relative only: the default atol (1e-8) calls any tiny sigma uniform.
            if np.isclose(_sigma_min, _sigma_max, atol=0.0):
                sigma_for_solver = None
            else:
                logger.info(
                    "Heteroscedastic sigma detected (min=%.4g, max=%.4g); "
                    "weighting standard/large/recovery curve_fit calls",
                    _sigma_min,
                    _sigma_max,
                )

        # Note: Memory estimation is deferred to NLSQ's estimate_memory_requirements()
        # which provides accurate Jacobian sizing based on actual parameter count.
        if n_data > 10_000_000:
            logger.warning(
                f"Very large dataset: {n_data:,} points. "
                f"NLSQ will use memory-efficient strategies automatically."
            )
        elif n_data > 1_000_000:
            logger.info(f"Large dataset: {n_data:,} points. Memory managed automatically.")

        # Step 3: Validate initial parameters
        if initial_params is None:
            raise ValueError(
                "initial_params must be provided (auto-loading not yet implemented)",
            )

        validated_params = self._validate_initial_params(initial_params, bounds)

        # Step 4: Convert bounds
        nlsq_bounds = self._convert_bounds(bounds)

        # Step 5: Validate bounds consistency (FR-006)
        if nlsq_bounds is not None:
            lower, upper = nlsq_bounds
            if np.any(lower > upper):
                invalid_indices = np.where(lower > upper)[0]
                raise ValueError(
                    f"Invalid bounds at indices {invalid_indices}: "
                    f"lower > upper. Bounds must satisfy lower <= upper elementwise. "
                    f"Lower: {lower[invalid_indices]}, Upper: {upper[invalid_indices]}",
                )

        # Step 6: Prepare per-angle metadata BEFORE building the residual function.
        # The residual closure (Phase 5) slices the optimizer vector per the resolved
        # per-angle mode, so the resolver block below must run first.
        physical_param_names = self._get_physical_param_names(analysis_mode)
        phi_values = np.asarray(stratified_data.phi)
        n_phi_unique = len(np.unique(phi_values)) if phi_values.size else 0

        from xpcsjax.optimization.nlsq.parameter_utils import (
            parse_per_angle_scaling_overrides,
        )

        per_angle_contrast_override, per_angle_offset_override = parse_per_angle_scaling_overrides(
            per_angle_scaling_initial, n_phi_unique, logger
        )

        # Step 6.5: Resolve the per-angle mode (laminar_flow only; static modes keep
        # the legacy individual hard-wire below). The resolved enum + mapper drive
        # the vector build, bounds, residual slicing, labels, and DOF.
        from xpcsjax.optimization.nlsq.per_angle_mode import (
            DEFAULT_CONSTANT_SCALING_THRESHOLD,
            resolve_per_angle_mode,
        )
        from xpcsjax.optimization.nlsq.parameter_index_mapper import ParameterIndexMapper

        resolved_per_angle_mode: str | None = None
        scaling_mapper: Any = None
        scaling_plan: Any = None
        if per_angle_scaling and analysis_mode == AnalysisMode.LAMINAR_FLOW and n_phi_unique >= 1:
            _ad_cfg6 = apply_master_switch(
                dict_section(nlsq_settings, "anti_degeneracy") if hasattr(config, "config") else {},
                logger,
            )
            _mode_token = _ad_cfg6.get("per_angle_mode", "auto")
            _thresh = _ad_cfg6.get("constant_scaling_threshold", DEFAULT_CONSTANT_SCALING_THRESHOLD)
            resolved_per_angle_mode = resolve_per_angle_mode(_mode_token, n_phi_unique, _thresh)
            scaling_mapper = ParameterIndexMapper.canonical(
                mode=resolved_per_angle_mode,
                n_phi=n_phi_unique,
                n_physics=len(physical_param_names),
            )
            logger.info(
                "Standard in-memory per-angle mode: token=%r -> resolved=%r "
                "(n_phi=%d, threshold=%r, vector_length=%d)",
                _mode_token,
                resolved_per_angle_mode,
                n_phi_unique,
                _thresh,
                scaling_mapper.vector_length,
            )

        # For constant mode the scaling is FROZEN from the quantile estimate and
        # closed over the residual (the optimizer vector carries physics only).
        # Compute it ONCE here so the vector build (Step 6.6) and the residual share
        # the same frozen estimate.
        frozen_scaling_for_residual: tuple[np.ndarray, np.ndarray] | None = None
        if resolved_per_angle_mode == "constant":
            from xpcsjax.optimization.nlsq.parameter_utils import (
                compute_quantile_per_angle_scaling,
            )

            _fc, _fo = compute_quantile_per_angle_scaling(stratified_data, logger=logger)
            _fc, _fo = np.asarray(_fc), np.asarray(_fo)
            if resolved_physical is not None:  # equal bounds hold a scaling value
                _hold = resolved_physical.head_hold(_fc.size + _fo.size)
                if _hold is not None:
                    _fc = np.where(_hold[0][: _fc.size], _fc, _hold[1][: _fc.size])
                    _fo = np.where(_hold[0][_fc.size :], _fo, _hold[1][_fc.size :])
            frozen_scaling_for_residual = (_fc, _fo)

        # Step 6: Build the residual function now that the per-angle mode is resolved.
        logger.info(f"Creating residual function (per_angle_scaling={per_angle_scaling})...")
        residual_fn = self._create_residual_function(
            stratified_data,
            analysis_mode,
            per_angle_scaling,
            resolved_per_angle_mode=resolved_per_angle_mode,
            fixed_scaling=frozen_scaling_for_residual,
        )
        base_residual_fn = residual_fn

        # Step 6.6: Expand parameters for per-angle scaling if needed
        # This is CRITICAL: the residual function expects per-angle parameters,
        # but validated_params is still in compact form [contrast, offset, *physical]
        if per_angle_scaling:
            n_phi = n_phi_unique

            # A dense seed [contrast x n_phi | offset x n_phi | *physical] (its bounds likewise)
            # is already per-angle: take it as given instead of reading it as compact. It wins
            # over per_angle_scaling_initial, which only seeds a compact vector. Compact seeds
            # (what fit_nlsq / fit_nlsq_jax build) never have this length for n_phi > 1.
            _compact_len = 2 + len(physical_param_names)
            _dense_len = 2 * n_phi + len(physical_param_names)
            dense_seed = n_phi > 1 and len(validated_params) == _dense_len
            if (
                resolved_physical is not None
                and not resolved_physical.is_noop
                and len(validated_params) not in (_compact_len, _dense_len)
            ):
                # With a hold, any other length would be read as compact and mis-slotted. For
                # one angle compact == dense, so every other length is wrong too.
                raise ValueError(
                    f"A held parameter needs a seed of exactly {_compact_len} slots (compact "
                    f"[contrast, offset, *physical]) or {_dense_len} slots (dense "
                    f"[contrast x {n_phi} | offset x {n_phi} | *physical] for {n_phi} angles); "
                    f"got {len(validated_params)}."
                )
            if (
                dense_seed
                and resolved_per_angle_mode == "averaged"
                and resolved_physical is not None
                and resolved_physical.has_held_scaling
            ):
                # One shared contrast/offset pair cannot honour a per-angle hold; the head_hold
                # lookup would silently drop it.
                raise ValueError(
                    "A held (equal-bounds) contrast or offset slot cannot be combined with a "
                    "dense per-angle seed in 'averaged' per-angle mode: the angles share one "
                    "contrast/offset pair. Pass a compact [contrast, offset, *physical] seed "
                    "and bounds, or set per_angle_mode to 'individual' or 'constant'."
                )

            # Expand parameters from compact to per-angle form
            # Input:  [contrast, offset, *physical] (e.g., 5 params)
            # Output: [contrast_0, ..., contrast_{n-1}, offset_0, ..., offset_{n-1}, *physical]
            #         (e.g., 2*n_phi + 3 params for static_isotropic with n_phi angles)

            if dense_seed:
                contrast_single = float(np.mean(validated_params[:n_phi]))
                offset_single = float(np.mean(validated_params[n_phi : 2 * n_phi]))
                physical_params = validated_params[2 * n_phi :]
            else:
                contrast_single = validated_params[0]
                offset_single = validated_params[1]
                physical_params = validated_params[2:]

            # Replicate contrast and offset for each angle
            # CRITICAL FIX: For laminar_flow mode, use consistent initialization
            # to prevent per-angle params from absorbing the shear signal
            is_laminar_flow = "gamma_dot_t0" in physical_param_names
            use_consistent_init = (
                not dense_seed
                and is_laminar_flow
                and per_angle_contrast_override is None
                and per_angle_offset_override is None
                and n_phi > 3  # Only for many angles where absorption is a problem
                # the helper needs chunk-backed or flat stratified data; plain grid data
                # would only hit its AttributeError fallback (same uniform replication)
                and (hasattr(stratified_data, "chunks") or hasattr(stratified_data, "phi_flat"))
            )

            if use_consistent_init:
                logger.info(
                    "Computing consistent per-angle initialization for laminar_flow mode..."
                )
                try:
                    contrast_per_angle, offset_per_angle = _compute_consistent_per_angle_init(
                        stratified_data=stratified_data,
                        physical_params=physical_params,
                        physical_param_names=physical_param_names,
                        default_contrast=contrast_single,
                        default_offset=offset_single,
                        logger=logger,
                    )
                except (
                    ValueError,
                    RuntimeError,
                    TypeError,
                    AttributeError,
                    np.linalg.LinAlgError,
                ) as e:
                    logger.warning(
                        f"Failed to compute consistent per-angle init: {e}\n"
                        "Falling back to uniform replication."
                    )
                    contrast_per_angle = np.full(n_phi, contrast_single)
                    offset_per_angle = np.full(n_phi, offset_single)
            elif dense_seed:
                contrast_per_angle = np.array(validated_params[:n_phi], dtype=np.float64)
                offset_per_angle = np.array(validated_params[n_phi : 2 * n_phi], dtype=np.float64)
            else:
                if per_angle_contrast_override is not None:
                    contrast_per_angle = per_angle_contrast_override
                else:
                    contrast_per_angle = np.full(n_phi, contrast_single)
                if per_angle_offset_override is not None:
                    offset_per_angle = per_angle_offset_override
                else:
                    offset_per_angle = np.full(n_phi, offset_single)

            # Build the optimizer scaling head per the resolved mode. For laminar
            # the plan owns the head; for static (resolved_per_angle_mode is None)
            # keep the legacy dense individual head verbatim.
            if resolved_per_angle_mode is not None:
                from xpcsjax.optimization.nlsq.per_angle_mode import PerAngleScalingPlan

                # FROZEN Phase-0 ctor: PerAngleScalingPlan(mode, n_phi, n_physics,
                # quantile_scaling) where quantile_scaling=(contrast[n_phi], offset[n_phi]).
                # quantile_scaling is REQUIRED (shape-checked, never None). For constant we
                # freeze from the quantile estimate; for averaged/individual we pass the
                # per-angle arrays built above (the plan's seed_tail collapses averaged to
                # the mean and uses the arrays verbatim for individual).
                if resolved_per_angle_mode == "constant":
                    # Reuse the ONE frozen estimate computed above for the residual
                    # (shared so the seed and the residual agree exactly).
                    assert frozen_scaling_for_residual is not None
                    _quantile_scaling = frozen_scaling_for_residual
                else:
                    _quantile_scaling = (
                        np.asarray(contrast_per_angle),
                        np.asarray(offset_per_angle),
                    )

                scaling_plan = PerAngleScalingPlan(
                    mode=resolved_per_angle_mode,
                    n_phi=n_phi,
                    n_physics=len(physical_params),
                    quantile_scaling=_quantile_scaling,
                )
                scaling_head = scaling_plan.seed_tail()  # head in scaling-first layout
                validated_params = np.concatenate([scaling_head, physical_params])
            else:
                # Static modes: legacy dense individual head (unchanged behavior).
                validated_params = np.concatenate(
                    [contrast_per_angle, offset_per_angle, physical_params]
                )

            logger.info(
                f"Expanded parameters for per-angle scaling:\n"
                f"  {n_phi} phi angles detected\n"
                f"  Parameters: compact {2 + len(physical_params)} -> per-angle {len(validated_params)}\n"
                f"  Structure: [{n_phi} contrasts, {n_phi} offsets, {len(physical_params)} physical]"
            )

            # Also expand bounds if they exist
            if nlsq_bounds is not None:
                lower, upper = nlsq_bounds

                if dense_seed:
                    contrast_lower, offset_lower = lower[:n_phi], lower[n_phi : 2 * n_phi]
                    contrast_upper, offset_upper = upper[:n_phi], upper[n_phi : 2 * n_phi]
                    physical_lower = lower[2 * n_phi :]
                    physical_upper = upper[2 * n_phi :]
                    if resolved_per_angle_mode == "averaged":
                        # one shared pair: the intersection of the per-angle bounds
                        contrast_lower, offset_lower = contrast_lower.max(), offset_lower.max()
                        contrast_upper, offset_upper = contrast_upper.min(), offset_upper.min()
                        for _name, _lo, _hi in (
                            ("contrast", contrast_lower, contrast_upper),
                            ("offset", offset_lower, offset_upper),
                        ):
                            if _lo >= _hi:
                                # Empty is invalid; one point would leave a fixed scalar in the
                                # solve although no slot is held.
                                raise ValueError(
                                    f"The per-angle {_name} bounds have no common range for the "
                                    f"shared 'averaged' pair (intersection [{_lo}, {_hi}]). Give "
                                    "the angles overlapping ranges or use 'individual' mode."
                                )
                        # The mean of per-angle seeds can fall outside the intersection.
                        validated_params[0] = np.clip(
                            validated_params[0], contrast_lower, contrast_upper
                        )
                        validated_params[1] = np.clip(
                            validated_params[1], offset_lower, offset_upper
                        )
                else:
                    # Extract compact bounds
                    contrast_lower, offset_lower = lower[0], lower[1]
                    contrast_upper, offset_upper = upper[0], upper[1]
                    physical_lower = lower[2:]
                    physical_upper = upper[2:]

                # Size the scaling-head bounds per the resolved mode.
                # individual -> 2*n_phi ; averaged -> 2 ; constant -> 0 (frozen).
                if resolved_per_angle_mode == "constant":
                    head_lower = np.empty(0, dtype=np.float64)
                    head_upper = np.empty(0, dtype=np.float64)
                elif resolved_per_angle_mode == "averaged":
                    head_lower = np.array([contrast_lower, offset_lower])
                    head_upper = np.array([contrast_upper, offset_upper])
                else:  # individual (and static fall-through)
                    head_lower = np.concatenate(
                        [np.full(n_phi, contrast_lower), np.full(n_phi, offset_lower)]
                    )
                    head_upper = np.concatenate(
                        [np.full(n_phi, contrast_upper), np.full(n_phi, offset_upper)]
                    )

                expanded_lower = np.concatenate([head_lower, physical_lower])
                expanded_upper = np.concatenate([head_upper, physical_upper])

                nlsq_bounds = (expanded_lower, expanded_upper)

                logger.info(
                    f"Expanded bounds for per-angle scaling:\n"
                    f"  Bounds: compact {2 + len(physical_lower)} -> per-angle {len(expanded_lower)}"
                )

        n_angles_for_map = n_phi_unique if per_angle_scaling else 1
        # Physics is the (scaling-first) optimizer vector's tail, so its start index
        # is the scaling-head length. For the compressed canonical modes this is
        # < 2*n_phi (averaged -> 2, constant -> 0); derive it from the actual vector
        # so the shear-transform index map stays in-bounds for the compressed vector
        # (Codex Finding 1). For individual / static (dense head = 2*n_phi) this is
        # byte-identical to the legacy default, preserving the rtol=1e-10 goldens.
        _scaling_head_size = len(validated_params) - len(physical_param_names)
        physical_index_map = build_physical_index_map(
            per_angle_scaling,
            n_angles_for_map,
            physical_param_names,
            scaling_head_size=_scaling_head_size,
        )
        validated_params, transform_state = apply_forward_shear_transforms_to_vector(
            validated_params,
            physical_index_map,
            transform_cfg,
        )
        if transform_state:
            nlsq_bounds = apply_forward_shear_transforms_to_bounds(
                nlsq_bounds,
                transform_state,
            )

        solver_residual_fn = base_residual_fn
        if transform_state:
            if isinstance(base_residual_fn, StratifiedResidualFunction):
                solver_residual_fn = wrap_stratified_function_with_transforms(
                    base_residual_fn,
                    transform_state,
                )
            else:
                solver_residual_fn = wrap_model_function_with_transforms(
                    base_residual_fn,
                    transform_state,
                )

        # Labels must match the OPTIMIZER vector, which is compressed for the
        # averaged / constant resolved modes. `_build_parameter_labels` always
        # emits the DENSE 2*n_phi head, and every consumer zips it with
        # `strict=False`, so a dense label list silently paired `offset_avg` with
        # "contrast[1]", D0 with "contrast[2]", ... in the diagnostics.
        if per_angle_scaling and resolved_per_angle_mode == "averaged":
            param_labels = ["contrast", "offset", *physical_param_names]
        elif per_angle_scaling and resolved_per_angle_mode == "constant":
            param_labels = list(physical_param_names)
        else:
            param_labels = _build_parameter_labels(
                per_angle_scaling,
                n_phi_unique if per_angle_scaling else 0,
                physical_param_names,
            )

        per_param_x_scale = build_per_parameter_x_scale(
            per_angle_scaling,
            n_phi_unique if per_angle_scaling else 0,
            physical_param_names,
            analysis_mode,
            x_scale_map_config,
            scaling_head_size=_scaling_head_size,
        )
        if per_param_x_scale is not None:
            if len(per_param_x_scale) != len(validated_params):
                raise ValueError(
                    f"x_scale length {len(per_param_x_scale)} does not match "
                    f"optimizer vector length {len(validated_params)}"
                )
            x_scale_value = per_param_x_scale

        # trust_region_scale (config knob, previously computed and never used):
        # apply as a multiplier on the resolved numeric x_scale, which is what
        # sets the LM/TRF trust-region geometry. A no-op at the 1.0 default, so
        # this does not disturb the rtol=1e-10 goldens. Left as a no-op for the
        # "jac" auto-scale sentinel (a bare string has no numeric base to scale).
        if trust_region_scale != 1.0 and not (
            isinstance(x_scale_value, str) and x_scale_value == "jac"
        ):
            x_scale_value = np.asarray(x_scale_value, dtype=np.float64) * trust_region_scale

        if diagnostics_enabled:
            diagnostics_payload = diagnostics_payload or {"solver_settings": {"loss": loss_name}}
            solver_settings = diagnostics_payload.setdefault("solver_settings", {"loss": loss_name})
            solver_settings["x_scale"] = (
                x_scale_value.tolist() if isinstance(x_scale_value, np.ndarray) else x_scale_value
            )
            logger.info(
                "Diagnostics enabled: loss=%s, x_scale=%s, sample_size=%d",
                loss_name,
                format_x_scale_for_log(x_scale_value),
                diagnostics_sample_size,
            )

        diagnostics_sample_x: np.ndarray | None = None
        sample_scaling = 1.0
        if diagnostics_enabled:
            diagnostics_payload = diagnostics_payload or {}
            diagnostics_sample_x = _sample_xdata(xdata, diagnostics_sample_size)
            if diagnostics_sample_x.size == 0:
                diagnostics_sample_x = xdata
            sample_scaling = max(1.0, xdata.size / max(diagnostics_sample_x.size, 1))
            initial_jtj, initial_norms = _compute_jacobian_stats(
                solver_residual_fn,
                diagnostics_sample_x,
                validated_params,
                sample_scaling,
            )
            if initial_norms is not None:
                diagnostics_payload.setdefault("initial_jacobian_norms", {})
                diagnostics_payload["initial_jacobian_norms"] = dict(
                    zip(param_labels, initial_norms.tolist(), strict=False),
                )
                logger.info(
                    "Initial Jacobian column norms: %s",
                    ", ".join(
                        f"{label}={norm:.3e}"
                        for label, norm in diagnostics_payload["initial_jacobian_norms"].items()
                    ),
                )

        residual_counter: FunctionEvaluationCounter | None = None
        wrapped_residual_fn: StratifiedResidualFunction | FunctionEvaluationCounter
        if diagnostics_enabled:
            residual_counter = FunctionEvaluationCounter(solver_residual_fn)
            wrapped_residual_fn = residual_counter
        else:
            wrapped_residual_fn = solver_residual_fn

        # Fixed/active physical parameters (Task 3): strip the fixed physical
        # slots out of the optimizer-facing vector/bounds/labels/x_scale, and
        # re-wrap the residual so the solver-facing closure keeps operating on
        # a full-length physical vector underneath. `resolved_physical=None`
        # (every caller not yet updated by this plan) is a complete no-op.
        _phys_free_mask: np.ndarray | None = None
        # Equal contrast/offset bounds hold a scaling value: strip those slots of the
        # scaling head, as the held physical slots are stripped below. The head is
        # [contrast x n | offset x n] (n = n_phi, or 1 in ``averaged``), or empty in
        # ``constant``, where the held value was frozen above instead.
        _n_phys_all = len(physical_param_names)
        _head_len = len(validated_params) - _n_phys_all
        _head_free = np.ones(_head_len, dtype=bool)
        _head_values = np.array(validated_params[:_head_len], dtype=np.float64)
        if resolved_physical is not None and _head_len > 0:
            _hold = resolved_physical.head_hold(_head_len)
            if _hold is not None:
                _head_free = _hold[0]
                _head_values = np.where(_head_free, _head_values, _hold[1])
        _hold_head = not bool(_head_free.all())
        # Full-length labels/bounds for the post-solve diagnostics: popt is restored to full
        # length before they are paired with it, while the rebinding below strips them.
        _full_param_labels = param_labels
        _full_nlsq_bounds = nlsq_bounds
        if resolved_physical is not None and (not resolved_physical.free_mask.all() or _hold_head):
            n_physical = len(resolved_physical.physical_names)
            _phys_free_mask = resolved_physical.free_mask
            phys_slice = validated_params[-n_physical:]
            validated_params = np.concatenate(
                [
                    strip_by_mask(validated_params[:_head_len], _head_free),
                    strip_by_mask(phys_slice, _phys_free_mask),
                ]
            )
            nlsq_bounds = (
                np.concatenate(
                    [
                        strip_by_mask(nlsq_bounds[0][:_head_len], _head_free),
                        strip_by_mask(nlsq_bounds[0][-n_physical:], _phys_free_mask),
                    ]
                ),
                np.concatenate(
                    [
                        strip_by_mask(nlsq_bounds[1][:_head_len], _head_free),
                        strip_by_mask(nlsq_bounds[1][-n_physical:], _phys_free_mask),
                    ]
                ),
            )
            param_labels = [
                label
                for label, free in zip(param_labels[:_head_len], _head_free, strict=True)
                if free
            ] + [
                name
                for name, free in zip(
                    resolved_physical.physical_names, _phys_free_mask, strict=True
                )
                if free
            ]
            # x_scale_value defaults to the STRING "jac" -- only a numeric
            # sequence (array or a manual list/tuple from config x_scale) needs
            # reducing.
            if isinstance(x_scale_value, (np.ndarray, list, tuple)):
                x_scale_value = np.asarray(x_scale_value, dtype=np.float64)
                x_scale_value = np.concatenate(
                    [
                        strip_by_mask(x_scale_value[:_head_len], _head_free),
                        strip_by_mask(x_scale_value[-n_physical:], _phys_free_mask),
                    ]
                )
            _base_wrapped_residual_fn = wrapped_residual_fn

            # The solver-facing closure signature is f(xdata, *params) -- xdata
            # FIRST, physical params UNPACKED as individual scalar args (see
            # `_create_residual_function`'s docstring and the call site at
            # `base_residual_fn(xdata, *popt)` in `_post_process_results`).
            def _stripped_wrapped_residual_fn(xdata, *params):
                n_head_free = int(_head_free.sum())
                if _hold_head:
                    head_full = restore_by_mask_jax(
                        jnp.asarray(params[:n_head_free]), _head_values, _head_free
                    )
                    head = tuple(head_full[i] for i in range(_head_len))
                else:
                    head = tuple(params[:n_head_free])
                params_array = jnp.stack(params[n_head_free:])
                full_physical = restore_by_mask_jax(
                    params_array,
                    resolved_physical.values_full,
                    _phys_free_mask,
                )
                full_params = (*head, *[full_physical[i] for i in range(n_physical)])
                return _base_wrapped_residual_fn(xdata, *full_params)

            wrapped_residual_fn = _stripped_wrapped_residual_fn

        # Step 7: Select optimization strategy using memory-based selection
        # Uses unified select_nlsq_strategy() instead of deprecated DatasetSizeStrategy
        n_parameters = len(validated_params)

        # Map NLSQStrategy to local OptimizationStrategy for fallback chain
        from xpcsjax.optimization.nlsq.strategies.chunking import (
            estimate_nlsq_optimization_memory,
        )

        memory_stats = estimate_nlsq_optimization_memory(n_data, n_parameters)
        logger.info(
            f"Memory estimate: {memory_stats['peak_gb']:.2f} GB peak, "
            f"{memory_stats.get('available_gb', 0):.2f} GB available"
        )

        if not memory_stats.get("is_safe", True):
            logger.warning(
                f"Memory usage may be high ({memory_stats['peak_gb']:.2f} GB). "
                f"Using memory-efficient strategy."
            )

        # Check for strategy override in config
        strategy_override = None
        if config is not None and hasattr(config, "config"):
            perf_config = dict_section(config.config, "performance")
            strategy_override = perf_config.get("strategy_override")

        # Select strategy: use override if provided, else use memory-based selection
        if strategy_override:
            try:
                strategy = OptimizationStrategy(strategy_override)
                logger.info(f"Using overridden strategy: {strategy.value}")
            except ValueError:
                logger.warning(f"Invalid strategy override '{strategy_override}', using auto")
                strategy_override = None

        if not strategy_override:
            # Map memory-based decision to OptimizationStrategy for fallback chain
            decision = select_nlsq_strategy(n_data, n_parameters, config_memory_fraction(config))
            strategy = memory_decision_to_strategy(decision.strategy)

        logger.info(
            f"Selected {strategy.value} strategy for {n_data:,} points "
            f"(peak memory: {memory_stats['peak_gb']:.2f} GB)"
        )

        # Step 7b: L4 per-iteration gradient-collapse monitor (strictly
        # observational). Returns (None, None) when the gradient_monitoring gate
        # is disabled, leaving the solve unchanged. The monitor watches the
        # homodyne per-angle-FIRST layout and feeds NLSQ's curve_fit callback.
        _n_physical_free = (
            int(_phys_free_mask.sum()) if _phys_free_mask is not None else len(physical_param_names)
        )
        _l4_monitor, _l4_callback = _build_homodyne_l4_callback(
            # The monitor reads the full [per-angle | physical] layout; a stripped head breaks it.
            config=None if _hold_head else config,
            solver_residual_fn=wrapped_residual_fn,
            xdata=xdata,
            ydata=ydata,
            validated_params=validated_params,
            per_angle_scaling=per_angle_scaling,
            n_phi=n_phi_unique,
            n_physical=_n_physical_free,
            on_iteration=on_iteration,
        )

        # Step 8: Execute optimization with strategy fallback
        popt, pcov, info, recovery_actions, convergence_status = (
            self._execute_optimization_with_fallback(
                strategy=strategy,
                wrapped_residual_fn=wrapped_residual_fn,
                xdata=xdata,
                ydata=ydata,
                validated_params=validated_params,
                nlsq_bounds=nlsq_bounds,
                loss_name=loss_name,
                x_scale_value=x_scale_value,
                config=config,
                start_time=start_time,
                logger=logger,
                callback=_l4_callback,
                sigma=sigma_for_solver,
            )
        )

        # ONE covariance rule, shared with every other path
        # (covariance.finalize_covariance), applied to the REDUCED solver
        # covariance before the fixed-slot restore / scaling expansion below
        # injects structural zero rows: real only when finite everywhere with a
        # strictly positive diagonal. nlsq's all-``inf`` singular marker and its
        # truncated-SVD null-space (exact-zero variance) both become all-NaN +
        # ``covariance_is_placeholder`` instead of a floored 1e-5 sigma.
        _std_cov_placeholder = _info_cov_placeholder(info)
        if pcov is not None:
            pcov, _, _std_ph = finalize_covariance(
                np.asarray(pcov, dtype=np.float64), int(np.asarray(popt).size)
            )
            _std_cov_placeholder = _std_cov_placeholder or bool(_std_ph)
        else:
            _std_cov_placeholder = True
        if _std_cov_placeholder:
            logger.warning(
                "Solver covariance is singular, non-positive or absent; reporting NaN "
                "uncertainties (covariance_is_placeholder=True)."
            )
        # Thread to _post_process_results via ``info`` (already passed through).
        info = dict(info or {})
        info["covariance_is_placeholder"] = bool(_std_cov_placeholder)

        # Collapsed-fit retries. A converged single-start solve without a usable covariance
        # is run again when it explains nothing (#165), or when D(t) is at its floor at every
        # frame, where D0, alpha and D_offset have no gradient (#166):
        #   * explains nothing -> retry from a quantile-estimated scaling start; if that is
        #     adopted but lost the diffusion term, retry from least-squares scaling;
        #   * diffusion lost -> retry from least-squares scaling with D_offset kept from
        #     going below zero, then release that bound.
        # At most two extra solves; the lowest configured-loss cost is kept. All other fits
        # skip this block (bit-identical, no extra solve).
        if (
            self.enable_recovery
            and convergence_status == "converged"
            and _std_cov_placeholder
            and _head_len > 0
            and _head_free.any()
        ):

            def _eval_residuals_uncounted(
                params_vec: np.ndarray, sigma_arr: np.ndarray | None
            ) -> np.ndarray:
                saved = residual_counter.count if residual_counter is not None else None
                try:
                    return data_residuals_at(
                        wrapped_residual_fn, xdata, ydata, sigma_arr, params_vec
                    )
                finally:
                    if residual_counter is not None and saved is not None:
                        residual_counter.count = saved

            n_scaling_free = int(_head_free.sum())
            phys_free = (
                np.ones(_n_phys_all, dtype=bool) if _phys_free_mask is None else _phys_free_mask
            )

            def _diffusion_lost(params_vec: np.ndarray) -> bool:
                physical = np.asarray(params_vec, dtype=np.float64)[n_scaling_free:]
                if resolved_physical is not None:
                    physical = restore_by_mask_numpy(
                        physical, resolved_physical.values_full, phys_free
                    )
                # The shear transforms leave D0, alpha and D_offset in physical units.
                return diffusion_term_is_lost(data.t1, physical, data.dt)

            def _least_squares_start(start: np.ndarray) -> np.ndarray:
                return build_least_squares_rescue_params(
                    start,
                    lambda p: _eval_residuals_uncounted(p, sigma_for_solver),
                    n_scaling_free,
                    nlsq_bounds,
                )

            raw_res = _eval_residuals_uncounted(popt, None)
            collapse_nrmse = collapsed_fit_nrmse(raw_res, ydata, stratified_data)
            retry_tag = ""
            retry_params: np.ndarray | None = None
            retry_bounds = nlsq_bounds
            if collapse_nrmse >= UNEXPLAINED_NRMSE:  # False for NaN
                retry_tag = "collapsed_fit_scaling_rescue"
                retry_params = build_quantile_rescue_params(
                    validated_params,
                    stratified_data,
                    head_len=_head_len,
                    head_free=_head_free,
                    resolved_per_angle_mode=resolved_per_angle_mode,
                    nlsq_bounds=nlsq_bounds,
                    full_nlsq_bounds=_full_nlsq_bounds,
                    log=logger,
                )
            elif _diffusion_lost(popt):
                retry_tag = "lost_diffusion_rescue"
                retry_params = validated_params
                if nlsq_bounds is not None and phys_free[2]:
                    retry_params, retry_bounds = raise_d_offset_bound(
                        validated_params,
                        nlsq_bounds,
                        n_scaling_free + int(phys_free[:2].sum()),
                        start_is_lost=_diffusion_lost(validated_params),
                    )
                retry_params = _least_squares_start(retry_params)

            if retry_params is not None:
                kept_cost = data_cost(
                    popt,
                    None,
                    lambda p: _eval_residuals_uncounted(p, sigma_for_solver),
                    loss_name,
                )
                logger.warning(
                    "Collapsed fit detected (nrmse=%.4f, no usable covariance); retrying (%s).",
                    collapse_nrmse,
                    retry_tag,
                )
            for _ in range(2):
                if retry_params is None:
                    break
                adopted = False
                try:
                    r_popt, r_pcov, r_info, r_actions, r_status = (
                        self._execute_optimization_with_fallback(
                            strategy=strategy,
                            wrapped_residual_fn=wrapped_residual_fn,
                            xdata=xdata,
                            ydata=ydata,
                            validated_params=retry_params,
                            nlsq_bounds=retry_bounds,
                            loss_name=loss_name,
                            x_scale_value=x_scale_value,
                            config=config,
                            start_time=start_time,
                            logger=logger,
                            callback=_l4_callback,
                            sigma=sigma_for_solver,
                        )
                    )
                except (ValueError, RuntimeError, TypeError, AttributeError, OSError) as exc:
                    logger.warning("%s failed (%s); keeping the earlier fit.", retry_tag, exc)
                else:
                    rescue_cost = (
                        math.inf
                        # A retry that left data out is not comparable.
                        if r_status == "failed" or (r_info or {}).get("dropped_chunks")
                        else data_cost(
                            r_popt,
                            None,
                            lambda p: _eval_residuals_uncounted(p, sigma_for_solver),
                            loss_name,
                        )
                    )
                    adopted = math.isfinite(rescue_cost) and rescue_cost < kept_cost
                    logger.warning(
                        "%s: %s cost %.4g -> %.4g; %s.",
                        retry_tag,
                        loss_name,
                        kept_cost,
                        rescue_cost,
                        "adopting the retry" if adopted else "keeping the earlier fit",
                    )
                if not adopted:
                    # The release solve of an adopted retry often has nothing left to gain.
                    if retry_tag not in recovery_actions:
                        recovery_actions = [*recovery_actions, f"{retry_tag}_kept_original"]
                    break
                popt = r_popt
                kept_cost = rescue_cost
                info = dict(r_info or {})
                convergence_status = r_status
                _r_cov_ph = _info_cov_placeholder(info)
                if r_pcov is not None:
                    pcov, _, _r_ph = finalize_covariance(
                        np.asarray(r_pcov, dtype=np.float64), int(np.asarray(popt).size)
                    )
                    _r_cov_ph = _r_cov_ph or bool(_r_ph)
                else:
                    pcov = None
                    _r_cov_ph = True
                _std_cov_placeholder = _r_cov_ph
                info["covariance_is_placeholder"] = bool(_std_cov_placeholder)
                recovery_actions = [*recovery_actions, *r_actions]
                if retry_tag not in recovery_actions:
                    recovery_actions.append(retry_tag)

                bound_was_raised = retry_bounds is not nlsq_bounds
                retry_params, retry_bounds = None, nlsq_bounds
                if _std_cov_placeholder and _diffusion_lost(popt):
                    retry_tag = "lost_diffusion_rescue"
                    retry_params = _least_squares_start(validated_params)
                elif bound_was_raised:
                    retry_params = np.asarray(popt, dtype=np.float64)

        # Restore fixed physical parameters into the full-length popt/pcov
        # BEFORE any inverse-transform / residual code (which expects the
        # full-length vector) runs.
        if (
            resolved_physical is not None
            and _phys_free_mask is not None
            and (not _phys_free_mask.all() or _hold_head)
        ):
            _n_physical_full = len(resolved_physical.physical_names)
            n_prefix = len(popt) - int(_phys_free_mask.sum())
            full_physical = restore_by_mask_numpy(
                popt[n_prefix:], resolved_physical.values_full, _phys_free_mask
            )
            head_full = restore_by_mask_numpy(popt[:n_prefix], _head_values, _head_free)
            popt = np.concatenate([head_full, full_physical])
            if pcov is not None:
                n_full = _head_len + _n_physical_full
                full_cov = np.zeros((n_full, n_full))
                free_idx = [i for i in range(_head_len) if _head_free[i]] + [
                    _head_len + i for i, free in enumerate(_phys_free_mask) if free
                ]
                full_cov[np.ix_(free_idx, free_idx)] = pcov
                pcov = full_cov

        # L4: assemble the gradient_monitor diagnostics block from the monitor.
        # Strictly diagnostic — attached under the same ``gradient_monitor`` key
        # heterodyne uses, regardless of the diagnostics_enabled gate.
        _l4_extras = self._assemble_homodyne_l4_extras(_l4_monitor)

        # DOF semantics for reduced-chi2 / covariance s² scaling (DECISION, spec §5):
        #   * averaged  -> EXPANDED constrained-model DOF (2*n_phi + n_physics). The
        #     optimizer solves n_physics+2, but the physics model consumes 2*n_phi
        #     scaling DOF constrained to one shared pair; using the compressed count
        #     would underestimate s² and give artificially tight pcov.
        #   * individual -> optimizer DOF == expanded DOF (identical here).
        #   * constant  -> n_physics (scaling frozen, zero scaling DOF).
        # Single source of truth = the resolved enum + mapper (no inline token re-read).
        n_physical = len(physical_param_names)
        # A fixed physical parameter must not consume a DOF (same rule as the
        # stratified route): popt is restored to full length by this point.
        n_fixed_physical = (
            0 if resolved_physical is None else n_physical - int(resolved_physical.free_mask.sum())
        )
        n_free_physical = n_physical - n_fixed_physical
        # A held contrast or offset slot is not a degree of freedom either. In ``averaged``
        # mode one solver slot stands for n_phi slots of the expanded constrained model.
        n_held_slots = int((~_head_free).sum())
        n_held_expanded = n_held_slots * (
            n_phi_unique if resolved_per_angle_mode == "averaged" else 1
        )
        n_dof_effective: int | None = None
        dof_basis: str | None = None
        if scaling_mapper is not None:
            if resolved_per_angle_mode in ("averaged", "individual"):
                n_dof_effective = 2 * n_phi_unique - n_held_expanded + n_free_physical
                dof_basis = "expanded_constrained_model"
            elif resolved_per_angle_mode == "constant":
                n_dof_effective = n_free_physical
                dof_basis = "physics_only"
        if n_dof_effective is None and (n_fixed_physical > 0 or n_held_slots > 0):
            n_dof_effective = len(popt) - n_fixed_physical - n_held_slots

        # laminar_flow, per-point branch (also the stratified-LS fall-through):
        # count the rows that carry a residual. A sigma at or below 1e-10 is not
        # masked here, so those rows count.
        n_data_observed: int | None = None
        if analysis_mode == AnalysisMode.LAMINAR_FLOW and hasattr(stratified_data, "phi_flat"):
            n_data_observed = count_residual_rows(
                stratified_data.t1_flat,
                stratified_data.t2_flat,
                sigma_for_solver,
                diagonal_tol=1e-6 * _resolve_time_step(stratified_data),
            )

        result = self._post_process_results(
            popt=popt,
            pcov=pcov,
            info=info,
            transform_state=transform_state,
            validated_params=validated_params,
            resolved_physical=resolved_physical,
            residual_counter=residual_counter,
            base_residual_fn=base_residual_fn,
            xdata=xdata,
            ydata=ydata,
            n_data=n_data,
            start_time=start_time,
            nlsq_bounds=_full_nlsq_bounds,
            convergence_status=convergence_status,
            recovery_actions=recovery_actions,
            stratification_diagnostics=stratification_diagnostics,
            diagnostics_state={
                "enabled": diagnostics_enabled,
                "payload": diagnostics_payload,
                "sample_x": diagnostics_sample_x,
                "solver_residual_fn": solver_residual_fn,
                "sample_scaling": sample_scaling,
                "param_labels": _full_param_labels,
                "l4_extras": _l4_extras,
            },
            logger=logger,
            n_dof_effective=n_dof_effective,
            # What the solver itself fitted: popt is back at full length here, so
            # take the restored fixed slots off again.
            n_solver_params=len(popt) - n_fixed_physical - int((~_head_free).sum()),
            per_angle_mode=resolved_per_angle_mode,
            scaling_plan=scaling_plan,
            scaling_mapper=scaling_mapper,
            dof_basis=dof_basis,
            sigma_for_solver=sigma_for_solver,
            n_data_observed=n_data_observed,
        )
        result.device_info["sigma_basis"] = sigma_basis_of(
            getattr(stratified_data, "sigma", None),
            getattr(data, "sigma_is_default", False),
            dropped_uniform=sigma_for_solver is None,
        )
        return result

    def _execute_optimization_with_fallback(
        self,
        strategy: OptimizationStrategy,
        wrapped_residual_fn: Callable[..., np.ndarray],
        xdata: np.ndarray,
        ydata: np.ndarray,
        validated_params: np.ndarray,
        nlsq_bounds: tuple[np.ndarray, np.ndarray] | None,
        loss_name: str,
        x_scale_value: float | str,
        config: Any,
        start_time: float,
        logger: logging.Logger | logging.LoggerAdapter[logging.Logger],
        callback: Callable[..., Any] | None = None,
        sigma: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any], list[str], str]:
        """Execute optimization with strategy fallback.

        Delegates to fallback_chain.execute_optimization_with_fallback().
        """
        return execute_optimization_with_fallback(
            strategy=strategy,
            wrapped_residual_fn=wrapped_residual_fn,
            xdata=xdata,
            ydata=ydata,
            validated_params=validated_params,
            nlsq_bounds=nlsq_bounds,
            loss_name=loss_name,
            x_scale_value=x_scale_value,
            config=config,
            start_time=start_time,
            log=logger,
            enable_recovery=self.enable_recovery,
            execute_with_recovery_fn=self._execute_with_recovery,
            fit_with_hybrid_streaming_fn=self._fit_with_hybrid_streaming_optimizer,
            streaming_available=STREAMING_AVAILABLE,
            curve_fit_fn=curve_fit,
            curve_fit_large_fn=curve_fit_large,
            fast_mode=self.fast_mode,
            callback=callback,
            sigma=sigma,
            convergence=getattr(self, "_recovery_convergence", None),
        )

    @staticmethod
    def _assemble_homodyne_l4_extras(monitor: Any) -> dict[str, Any]:
        """Build the L4 ``gradient_monitor`` diagnostics block from a monitor.

        Returns ``{}`` when ``monitor`` is ``None`` (monitoring disabled). When
        the per-iteration callback recorded zero observations the canonical
        builder tags the block ``mechanism="post_solve_fallback"`` — homodyne
        emits that block as-is (the post-solve covariance-condition variant is a
        heterodyne extension and is left out of scope here per Task 3).
        """
        if monitor is None:
            return {}
        from xpcsjax.optimization.nlsq.gradient_monitor import (
            gradient_monitor_diagnostics,
        )

        gm_block = gradient_monitor_diagnostics(monitor)
        _memory_logger.info(
            "L4 gradient collapse monitor enabled (laminar_flow): "
            "mechanism=%s, n_observations=%s, max_gradient_ratio=%.3g, "
            "collapse_detected=%s.",
            gm_block["mechanism"],
            gm_block.get("n_observations"),
            gm_block["max_gradient_ratio"],
            gm_block["collapse_detected"],
        )
        return {"gradient_monitor": gm_block}

    def _post_process_results(
        self,
        popt: np.ndarray,
        pcov: np.ndarray | None,
        info: dict[str, Any],
        transform_state: Any,
        validated_params: np.ndarray,
        resolved_physical: ResolvedPhysicalParameters | None,
        residual_counter: Any,
        base_residual_fn: Callable[..., np.ndarray],
        xdata: np.ndarray,
        ydata: np.ndarray,
        n_data: int,
        start_time: float,
        nlsq_bounds: tuple[np.ndarray, np.ndarray] | None,
        convergence_status: str,
        recovery_actions: list[str],
        stratification_diagnostics: Any,
        diagnostics_state: dict[str, Any],
        logger: logging.Logger | logging.LoggerAdapter[logging.Logger],
        n_dof_effective: int | None = None,
        n_solver_params: int | None = None,
        per_angle_mode: str | None = None,
        scaling_plan: Any = None,
        scaling_mapper: Any = None,
        dof_basis: str | None = None,
        sigma_for_solver: np.ndarray | None = None,
        n_data_observed: int | None = None,
    ) -> OptimizationResult:
        """Post-process optimization outputs into final result.

        Applies inverse transforms, computes final residuals and costs,
        runs optional diagnostics, determines success, and creates result.
        """
        import time

        # Unpack diagnostics state
        diagnostics_enabled = diagnostics_state.get("enabled", False)
        diagnostics_payload = diagnostics_state.get("payload")
        diagnostics_sample_x = diagnostics_state.get("sample_x")
        solver_residual_fn = diagnostics_state.get("solver_residual_fn")
        sample_scaling = diagnostics_state.get("sample_scaling")
        param_labels = diagnostics_state.get("param_labels")

        # Apply inverse shear transforms
        solver_params = np.asarray(popt, dtype=float)
        if transform_state:
            physical_params = apply_inverse_shear_transforms_to_vector(
                solver_params,
                transform_state,
            )
            popt = physical_params
            if pcov is not None:
                pcov = adjust_covariance_for_transforms(
                    np.asarray(pcov, dtype=float),
                    physical_params,
                    transform_state,
                )
        else:
            popt = np.asarray(popt, dtype=float)

        # Count function evaluations
        reported_nfev: int = cast(int, info.get("nfev", -1))
        corrected_nfev = residual_counter.count if residual_counter is not None else reported_nfev
        if diagnostics_enabled:
            diagnostics_payload = diagnostics_payload or {}
            diagnostics_payload["nfev_reported"] = reported_nfev
            diagnostics_payload["nfev_actual"] = corrected_nfev
            logger.info(
                "Diagnostics: nfev reported=%s actual=%s",
                reported_nfev,
                corrected_nfev,
            )

        # Compute final residuals using the base function (avoid counter side-effects).
        # StratifiedResidualFunction/JIT takes (params) and already returns TRUE
        # (weighted) residuals: (data - model) / sigma. The plain path's
        # base_residual_fn is a MODEL function f(xdata, *params) -> y_theory (see
        # _create_residual_function's docstring), so it must be turned into a true
        # residual here — NLSQ's own solve optimizes (ydata - model)/sigma, and
        # chi_squared/reduced_chi_squared/quality_flag downstream assume
        # sum(final_residuals**2) is that same quantity, not raw model output.
        if isinstance(
            base_residual_fn,
            (StratifiedResidualFunction, StratifiedResidualFunctionJIT),
        ):
            final_residuals = base_residual_fn(popt)
        else:
            model_prediction = base_residual_fn(xdata, *popt)
            final_residuals = np.asarray(ydata, dtype=float) - np.asarray(
                model_prediction, dtype=float
            )
            if sigma_for_solver is not None:
                final_residuals = final_residuals / np.asarray(sigma_for_solver, dtype=float)

        reported_iterations = -1
        if isinstance(info, dict):
            reported_iterations = info.get("nit", info.get("nfev", -1))
        # OptimizationResult.iterations is documented as the optimizer
        # iteration count (nit), NOT nfev -- result_builder.py's convention,
        # which names wrapper.py as a caller that must follow it (nfev >> nit
        # for a trust-region solve). Prefer nit-first `reported_iterations`;
        # only fall back to the nfev-derived `corrected_nfev` when NLSQ's
        # `info` dict didn't report nit/nfev at all.
        iterations = (
            max(0, reported_iterations) if reported_iterations != -1 else max(0, corrected_nfev)
        )

        if reported_iterations == -1:
            logger.debug(
                "Iteration count not available from NLSQ (curve_fit_large does not return this info)"
            )

        execution_time = time.time() - start_time

        # Optional diagnostics: Jacobian stats, parameter status, covariance refinement
        if diagnostics_enabled and diagnostics_sample_x is not None:
            assert diagnostics_payload is not None
            final_jtj, final_norms = _compute_jacobian_stats(
                solver_residual_fn,
                diagnostics_sample_x,
                solver_params,
                sample_scaling,
            )
            if final_norms is not None:
                diagnostics_payload["final_jacobian_norms"] = dict(
                    zip(param_labels, final_norms.tolist(), strict=False),
                )
                logger.info(
                    "Final Jacobian column norms: %s",
                    ", ".join(
                        f"{label}={norm:.3e}"
                        for label, norm in diagnostics_payload["final_jacobian_norms"].items()
                    ),
                )
            if nlsq_bounds is not None:
                statuses = _classify_parameter_status(
                    # `nlsq_bounds` lives in SOLVER space (shear-transformed);
                    # `popt` was already inverse-transformed back to physical
                    # space, so comparing the two mis-classified genuinely pinned
                    # parameters. Use the solver-space vector, like the Jacobian
                    # stats immediately above.
                    solver_params,
                    nlsq_bounds[0],
                    nlsq_bounds[1],
                )
                diagnostics_payload["parameter_status"] = dict(
                    zip(param_labels, statuses, strict=False),
                )
                clips = [
                    label
                    for label, st in diagnostics_payload["parameter_status"].items()
                    if st != "active"
                ]
                if clips:
                    logger.warning(
                        "Diagnostics: parameters at bounds -> %s",
                        ", ".join(clips),
                    )
            if final_jtj is not None:
                n_diag_data = len(final_residuals)
                # Use n_dof_effective when provided (e.g. averaged mode where
                # the compressed optimizer vector has fewer entries than the true
                # model DOF: 2*n_phi + n_physical >> len(popt)).  Falling back to
                # len(popt) would underestimate s² and produce artificially tight
                # diagnostic covariances.
                n_diag_params = n_dof_effective if n_dof_effective is not None else len(popt)
                s2_diag = float(np.sum(final_residuals**2)) / max(n_diag_data - n_diag_params, 1)
                # Diagnostics-only: store under a distinct key rather than
                # reassigning `pcov` — this is a Jacobian sampled at only
                # `diagnostics_sample_size` points, not the real solver covariance,
                # and must never overwrite OptimizationResult.covariance/.uncertainties
                # (see the "Diagnostics-only: never reads or writes popt/pcov/chi2"
                # contract stated elsewhere in this file).
                diagnostics_payload["diagnostic_covariance"] = s2_diag * np.linalg.pinv(
                    final_jtj, rcond=1e-10
                )
                diagnostics_payload["jtj_condition"] = (
                    float(np.linalg.cond(final_jtj)) if final_jtj.size > 0 else None
                )

        # The status line reports the solve's own outcome. It is not inferred from a cost
        # comparison: the solver's initial cost and the final residual cost are different
        # quantities on some paths, and the final chi-squared is logged below.
        status_indicator = {"converged": "SUCCESS", "max_iter": "MAX_ITER"}.get(
            convergence_status, "FAILED"
        )
        n_iters = info.get("nit") if isinstance(info, dict) else None
        n_evals = info.get("nfev") if isinstance(info, dict) else None
        logger.info(
            f"{status_indicator}: optimization {convergence_status} in {execution_time:.2f}s\n"
            f"  Iterations: {n_iters if n_iters is not None else 'not reported'}"
            f"; function evaluations: {n_evals if n_evals is not None else 'not reported'}"
        )
        recovery_actions = surface_chunked_gls(info, recovery_actions)
        if recovery_actions:
            logger.info(f"Recovery actions applied: {len(recovery_actions)}")

        # Extract streaming diagnostics
        streaming_diagnostics = None
        if "streaming_diagnostics" in info:
            streaming_diagnostics = info["streaming_diagnostics"]

        # Phase 5: averaged/constant solve a compressed optimizer vector; expand it
        # back to the DENSE scaling-first per-angle layout so results.py / viz see one
        # uniform [c_0..c_{n-1}, o_0..o_{n-1}, physics] contract. individual + static
        # are identity (plan is None). Done AFTER final_residuals + params_changed
        # (which need the compressed popt/validated_params) and AFTER the diagnostics
        # pcov s² recompute (which builds the compressed-shape pcov via n_dof_effective).
        # The solver scaled pcov by cost / (n_data - p_solver) (nlsq rejects a
        # non-finite sigma here, so it counts every row). Re-express it on the
        # rows and parameters reduced chi2 uses: the observed rows when given, and
        # in ``averaged`` mode the EXPANDED constrained-model DOF (module
        # docstring); the compressed count gives an artificially tight covariance.
        if pcov is not None and n_solver_params is not None:
            n_rows = n_data if n_data_observed is None else n_data_observed
            n_dof_params = n_solver_params if n_dof_effective is None else n_dof_effective
            solver_dof, dof = n_data - n_solver_params, n_rows - n_dof_params
            if solver_dof != dof and solver_dof > 0 and dof > 0:
                pcov = np.asarray(pcov) * (solver_dof / dof)

        if scaling_plan is not None and scaling_plan.mode in ("averaged", "constant"):
            # expand_back -> dense params (3-tuple); concatenate to the dense scaling-first
            # vector. expand_covariance -> dense (D,D) covariance (None passes through).
            # These are SEPARATE calls; expand_back does NOT take pcov.
            c_dense, o_dense, phys = scaling_plan.expand_back(popt)
            popt = np.concatenate([c_dense, o_dense, phys])
            pcov = scaling_plan.expand_covariance(pcov)

        # Create result
        result = self._create_fit_result(
            popt=popt,
            pcov=pcov,
            residuals=final_residuals,
            n_data=n_data,
            iterations=iterations,
            execution_time=execution_time,
            convergence_status=convergence_status,
            recovery_actions=recovery_actions,
            streaming_diagnostics=streaming_diagnostics,
            stratification_diagnostics=stratification_diagnostics,
            diagnostics_payload=diagnostics_payload if diagnostics_enabled else None,
            n_params_effective=n_dof_effective,
            covariance_is_placeholder=_info_cov_placeholder(info),
            n_data_observed=n_data_observed,
            dropped_chunks=info.get("dropped_chunks"),
        )
        if getattr(self, "_rank_loss", None) is not None:
            # The fallback chain's STREAMING tier ignores the loss: that fit stays unscored.
            stamp_cost(
                result, final_residuals, self._rank_loss, loss_aware=bool(info["loss_aware"])
            )

        # A fixed physical parameter's true covariance diagonal is exactly 0 --
        # `result.covariance` already reflects that (the restore block above never
        # writes a nonzero value into a fixed slot's diagonal). But
        # `_safe_uncertainties_from_pcov` (recovery.py) floors ANY near-zero
        # diagonal entry to sqrt(1e-10) as a numerical-safety net for genuinely
        # singular/ill-conditioned solves -- it can't distinguish "singular" from
        # "deliberately fixed" because it isn't given that information. Force the
        # reported uncertainty back to exactly 0.0 at every FIXED physical
        # position (physics is always the tail, per the layout contract above);
        # every other position keeps whatever the floor produced.
        from xpcsjax.optimization.nlsq.parameter_utils import (
            zero_fixed_uncertainties,
        )

        result.uncertainties = zero_fixed_uncertainties(result.uncertainties, resolved_physical)

        # Anti-degeneracy: emit the SYMMETRIC top-level activation key set so the
        # laminar in-memory result mirrors heterodyne's contract
        # (hierarchical_active / regularization_active / shear_weighting), plus the
        # shared L4 gradient_monitor block. The in-memory laminar path runs no L2
        # (hierarchical) or L3 (regularization) and exposes no shear-weighter
        # diagnostics at this point, so it reports L2/L3 inactive and the laminar
        # L5 marker (NOT the heterodyne sentinel). Strictly diagnostic — never
        # mutates popt/pcov/chi2.
        l4_extras = diagnostics_state.get("l4_extras") or {}
        ad_block = assemble_anti_degeneracy_diagnostics(
            hierarchical_active=False,
            regularization_active=False,
            shear_weighting=_LAMINAR_L5_INACTIVE,
            gradient_monitor=l4_extras.get("gradient_monitor"),
        )
        existing = getattr(result, "nlsq_diagnostics", None)
        if not isinstance(existing, dict):
            existing = {}
        existing.update(ad_block)
        # Phase 5: stamp the resolved per-angle scaling mode (laminar standard path).
        # Static modes pass None -> the legacy individual layout, reported as
        # "individual" so the diagnostics contract is uniform across modes.
        existing["per_angle_mode"] = per_angle_mode if per_angle_mode is not None else "individual"
        # Optimizer scaling-head length (constant -> 0, averaged -> 2,
        # individual -> 2*n_phi). None mapper (static) is omitted.
        if scaling_mapper is not None:
            existing["n_optimized"] = int(scaling_mapper.n_optimized)
        # Effective DOF + its basis for reduced-chi2 / covariance s² (spec §5).
        if n_dof_effective is not None:
            existing["n_dof_effective"] = int(n_dof_effective)
        if dof_basis is not None:
            existing["reduced_chi2_dof_basis"] = dof_basis
        result.nlsq_diagnostics = existing

        logger.info(
            f"Final chi-squared: {result.chi_squared:.4e}, "
            f"reduced chi-squared: {result.reduced_chi_squared:.4f}",
        )

        return result

    def _execute_with_recovery(
        self,
        residual_fn: Callable[[np.ndarray], np.ndarray],
        xdata: np.ndarray,
        ydata: np.ndarray,
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        strategy: OptimizationStrategy,
        logger: logging.Logger | logging.LoggerAdapter[logging.Logger],
        loss_name: str,
        x_scale_value: float | str,
        callback: Callable[..., Any] | None = None,
        sigma: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict, list[str], str]:
        """Execute optimization with automatic error recovery (T022-T024)."""
        return execute_with_recovery(
            residual_fn=residual_fn,
            xdata=xdata,
            ydata=ydata,
            initial_params=initial_params,
            bounds=bounds,
            strategy=strategy,
            log=logger,
            loss_name=loss_name,
            x_scale_value=x_scale_value,
            handle_nlsq_result_fn=self._handle_nlsq_result,
            curve_fit_fn=curve_fit,
            curve_fit_large_fn=curve_fit_large,
            callback=callback,
            convergence=getattr(self, "_recovery_convergence", None),
            progress=getattr(self, "_recovery_progress", None),
            sigma=sigma,
            max_attempts=getattr(self, "_recovery_max_attempts", None),
        )

    def _prepare_xy_data(self, data: Any) -> tuple[np.ndarray, np.ndarray]:
        """Transform multi-dimensional XPCS data to flattened 1D arrays.

        Named distinctly from ``_prepare_data``-style helpers elsewhere in
        the codebase: this wrapper variant takes a single data object and
        returns flattened ``(xdata, ydata)``, a different operation.

        Parameters
        ----------
        data : Any
            ``XPCSData`` with shape ``(n_phi, n_t1, n_t2)``, or
            ``StratifiedData`` (already flattened).

        Returns
        -------
        tuple of np.ndarray
            ``(xdata, ydata)`` — flattened predictor variables and
            observations. Unmarked square grids receive basic diagonal correction.
        """
        # Validate data has required attributes
        if (
            not hasattr(data, "phi")
            or not hasattr(data, "t1")
            or not hasattr(data, "t2")
            or not hasattr(data, "g2")
        ):
            raise ValueError("Data must have 'phi', 't1', 't2', and 'g2' attributes")

        # Check if this is already stratified data (has phi_flat attribute)
        if hasattr(data, "phi_flat"):
            # Stratified data is already flattened - use directly
            g2_flat = np.asarray(data.g2_flat, dtype=np.float64)
            # Use int64 to avoid int32 overflow for large datasets
            # (n_phi * n_t1 * n_t2 can exceed 2.147B for 100+ angles × 5000+ time points).
            xdata = np.arange(len(g2_flat), dtype=np.int64)
            ydata = g2_flat
            return xdata, ydata

        # Original data path: needs meshgrid and flattening
        # Get dimensions
        phi = np.asarray(data.phi)
        t1 = np.asarray(data.t1)
        t2 = np.asarray(data.t2)
        g2 = np.asarray(data.g2)

        # CRITICAL FIX (Nov 14, 2025): Extract 1D arrays from 2D meshgrids if needed
        # Same issue as in _apply_stratification_if_needed - cache loader returns 2D
        # but meshgrid expects 1D inputs
        if t1.ndim == 2:
            t1 = t1[:, 0] if t1.size > 0 else np.array([])
        if t2.ndim == 2:
            t2 = t2[0, :] if t2.size > 0 else np.array([])

        # Validate non-empty arrays
        if phi.size == 0 or t1.size == 0 or t2.size == 0:
            raise ValueError("Data arrays cannot be empty")

        # NOTE: xdata/ydata only need g2's flat size and values (NLSQ receives
        # index-based xdata; the model function re-derives phi/t1/t2 from
        # `data` directly). A phi/t1/t2 meshgrid was built here previously but
        # never used — removed to avoid tripling peak memory for nothing.
        # Use int64 to avoid int32 overflow for large datasets
        # (n_phi * n_t1 * n_t2 can exceed 2.147B for 100+ angles × 5000+ time points).
        xdata = np.arange(g2.size, dtype=np.int64)

        # Match the grid model's index-based interpolation, even on a
        # nonuniform shared time axis. Keep sigma as supplied for each row.
        if (
            not getattr(data, "_diagonal_corrected", False)
            and t1.size == t2.size > 1
            and g2.shape == (phi.size, t1.size, t2.size)
        ):
            corrected = apply_diagonal_correction_batch(g2)
            if not np.array_equal(
                corrected.diagonal(axis1=1, axis2=2), g2.diagonal(axis1=1, axis2=2)
            ):
                get_logger(__name__).info(
                    "Corrected the experimental c2 diagonal to match the grid model"
                )
            # The batch correction already allocated a private float64 stack.
            ydata = corrected.ravel()
        else:
            ydata = g2.flatten().astype(np.float64, copy=False)

        return xdata, ydata

    def _prepare_sigma_data(self, data: Any, n_data: int) -> np.ndarray | None:
        """Build a per-point sigma array matching ``_prepare_xy_data``'s order.

        Root-cause fix for the standard/large/streaming curve_fit paths never
        weighting by ``data.sigma`` (only the sequential fallback did). Returns
        ``None`` when sigma is unavailable or its flattened size does not
        match ``n_data`` (defensive: falls back to unweighted rather than
        mis-aligning weights to points).

        Parameters
        ----------
        data : Any
            Same object passed to ``_prepare_xy_data`` (stratified or plain).
        n_data : int
            Expected flattened point count (``len(ydata)``).

        Returns
        -------
        np.ndarray or None
            Per-point sigma, same order as ``ydata``, or ``None``.

        Raises
        ------
        ValueError
            If the data are stratified and sigma does not fit their grid.
        """
        sigma_raw = getattr(data, "sigma", None)
        if sigma_raw is None:
            return None

        if getattr(data, "sigma_rows", None) is not None:
            sigma_flat = data.sigma_rows  # repeated angles: already one per row
        elif hasattr(data, "phi_flat"):
            # Stratified data: `sigma` is the full (n_phi, n_t1, n_t2) grid on
            # the ORIGINAL unique phi/t1/t2 axes (copied verbatim from the
            # source data — see StratifiedData.__init__), while phi_flat /
            # t1_flat / t2_flat carry the reordered, interleaved per-point
            # VALUES. Map each point back onto the sigma grid the same way
            # the sequential fallback's residual_func does.
            phi_unique = np.asarray(data.phi)
            t1_unique = np.asarray(data.t1)
            t2_unique = np.asarray(data.t2)
            # sigma rows follow data.phi_raw; the indices below are sorted-phi.
            phi_raw = getattr(data, "phi_raw", None)
            sigma_3d = cast(
                np.ndarray,
                full_sigma_grid(
                    sigma_raw,
                    phi_raw,
                    n_phi=np.size(phi_unique if phi_raw is None else phi_raw),
                    n_t=t1_unique.size,
                    n_t2=t2_unique.size,
                ),
            )
            # Exact lookup: phi_unique and phi_flat come from the same data, and every
            # other stage (data_prep, persist, viz) uses exact np.unique. Rounding would
            # merge angles closer than 1e-6 into one slot here only.
            phi_idx = np.searchsorted(phi_unique, np.asarray(data.phi_flat))
            t1_idx = np.searchsorted(t1_unique, np.asarray(data.t1_flat))
            t2_idx = np.searchsorted(t2_unique, np.asarray(data.t2_flat))
            sigma_flat = sigma_3d[phi_idx, t1_idx, t2_idx]
        else:
            # Non-stratified: sigma has the same (n_phi, n_t1, n_t2) shape as
            # g2 (see core.py's default-sigma construction), so flattening it
            # directly matches ydata's flatten order.
            sigma_flat = np.asarray(sigma_raw, dtype=np.float64).flatten()

        if sigma_flat.size != n_data:
            return None
        return sigma_flat

    @staticmethod
    def _stratification_verdict(
        data: Any, per_angle_scaling: bool, config: Any
    ) -> tuple[str, str, Any, int]:
        """Decide how the data is routed, without building anything.

        Returns ``(verdict, reason, stats, n_points)``; ``verdict`` is ``"disabled"``,
        ``"sequential"`` (forced or imbalance), ``"skip"`` or ``"apply"``. The single
        source of the routing rule: :meth:`_apply_stratification_if_needed` acts on it,
        and the held-scaling precheck asks it which route a fit will take.
        """
        strat_config: dict[str, Any] = {}
        if config is not None and hasattr(config, "config"):
            opt_config = dict_section(config.config, "optimization")
            strat_config = dict_section(opt_config, "stratification")
        enabled = strat_config.get("enabled")
        if enabled is None:  # a missing key and an explicit YAML null both mean auto
            enabled = "auto"
        max_imbalance_ratio = safe_float(strat_config.get("max_imbalance_ratio"), 5.0)
        if enabled is False or (isinstance(enabled, str) and enabled.lower() == "false"):
            return "disabled", "", None, 0
        if safe_bool(strat_config.get("force_sequential_fallback"), False):
            return "sequential", "force_sequential_fallback=true in configuration", None, 0

        phi = np.asarray(data.phi)
        t1 = np.asarray(data.t1)
        t2 = np.asarray(data.t2)
        n_t1 = 0 if t1.size == 0 else (t1.shape[0] if t1.ndim == 2 else len(t1))
        n_t2 = 0 if t2.size == 0 else (t2.shape[1] if t2.ndim == 2 else len(t2))
        n_points = len(phi) * n_t1 * n_t2
        stats = analyze_angle_distribution(phi)
        should_stratify_auto, reason = should_use_stratification(
            n_points=n_points,
            n_angles=stats.n_angles,
            per_angle_scaling=per_angle_scaling,
            imbalance_ratio=stats.imbalance_ratio,
        )
        if stats.imbalance_ratio > max_imbalance_ratio:
            return (
                "sequential",
                f"Angle imbalance ratio ({stats.imbalance_ratio:.1f}) exceeds threshold "
                f"({max_imbalance_ratio:.1f})",
                stats,
                n_points,
            )
        if enabled == "auto" or (isinstance(enabled, str) and enabled.lower() == "auto"):
            should_stratify = should_stratify_auto
        else:
            should_stratify = True
            reason = "Stratification forced via configuration (enabled=true)"
        return ("apply" if should_stratify else "skip"), reason, stats, n_points

    def _apply_stratification_if_needed(
        self,
        data: Any,
        per_angle_scaling: bool,
        config: Any,
        logger: Any,
    ) -> Any:
        """Apply angle-stratified chunking if conditions require it.

        This method fixes the per-angle scaling + NLSQ chunking incompatibility
        identified in ultra-think-20251106-012247. When per-angle parameters are
        used (contrast[i], offset[i] for each phi angle), NLSQ's arbitrary chunking
        can create chunks without certain angles, resulting in zero gradients and
        silent optimization failures.

        Solution: Reorganize data so every chunk contains all phi angles, ensuring
        gradients are always well-defined.

        Parameters
        ----------
        data : Any
            ``XPCSData`` object with ``phi``, ``t1``, ``t2``, ``g2`` attributes.
        per_angle_scaling : bool
            Whether per-angle parameters are enabled.
        config : Any
            Configuration manager with stratification settings.
        logger : Any
            Logger instance for diagnostics.

        Returns
        -------
        Any
            Data object (original or stratified copy) ready for optimization.

        Notes
        -----
        - No-op if conditions don't require stratification.
        - Creates temporary 2x memory overhead during reorganization.
        - <1% performance overhead (0.15 s for 3M points).
        - Respects configuration overrides in ``optimization.stratification``.
        """
        # Extract stratification configuration with defaults
        strat_config = {}
        if config is not None and hasattr(config, "config"):
            opt_config = dict_section(config.config, "optimization")
            strat_config = dict_section(opt_config, "stratification")

        # Configuration defaults (matching YAML template)
        target_chunk_size = safe_positive_int(strat_config.get("target_chunk_size"), 100_000)
        check_memory = safe_bool(strat_config.get("check_memory_safety"), True)
        use_index_based = safe_bool(strat_config.get("use_index_based"), False)
        collect_diagnostics = safe_bool(strat_config.get("collect_diagnostics"), False)
        log_diagnostics = safe_bool(strat_config.get("log_diagnostics"), False)

        verdict, reason, stats, n_points = self._stratification_verdict(
            data, per_angle_scaling, config
        )
        if verdict == "disabled":
            logger.info("Stratification disabled via configuration")
            return data
        if verdict == "sequential":
            if stats is None:
                logger.info("Sequential per-angle fallback forced via configuration")
            else:
                logger.info(f"Extreme angle imbalance detected: {reason}")
            return UseSequentialOptimization(data=data, reason=reason)

        phi = np.asarray(data.phi)
        t1 = np.asarray(data.t1)
        t2 = np.asarray(data.t2)
        g2 = np.asarray(data.g2)

        # CRITICAL FIX (Nov 14, 2025): Extract 1D arrays from 2D meshgrids if needed
        # ROOT CAUSE: After commit e5ac926, cache loader returns 2D meshgrids (600, 600)
        # but np.meshgrid() below expects 1D input arrays (600,)
        # Calling meshgrid on already-meshgridded data produces wrong structure!
        # This was breaking alpha parameter gradient computation.
        if t1.ndim == 2:
            # t1_2d[i, j] = time[i] (constant along j), extract first column
            if t1.size > 0:
                t1 = t1[:, 0]
                logger.debug(f"Extracted 1D t1 array from 2D meshgrid: shape {t1.shape}")
            else:
                t1 = np.array([])
                logger.debug("Empty 2D t1 array converted to empty 1D array")
        if t2.ndim == 2:
            # t2_2d[i, j] = time[j] (constant along i), extract first row
            if t2.size > 0:
                t2 = t2[0, :]
                logger.debug(f"Extracted 1D t2 array from 2D meshgrid: shape {t2.shape}")
            else:
                t2 = np.array([])
                logger.debug("Empty 2D t2 array converted to empty 1D array")

        if verdict != "apply":
            logger.info(f"Stratification skipped: {reason}")
            return data

        # Apply stratification
        logger.info(
            f"Applying angle-stratified chunking: {reason}\n"
            f"  Angles: {stats.n_angles}, Imbalance ratio: {stats.imbalance_ratio:.2f}\n"
            f"  Total points: {n_points:,}\n"
            f"  Target chunk size: {target_chunk_size:,}\n"
            f"  Use index-based: {use_index_based}"
        )

        # Check memory safety (if enabled in config)
        if check_memory:
            mem_stats = estimate_stratification_memory(n_points, use_index_based=use_index_based)
            if not mem_stats["is_safe"]:
                logger.warning(
                    f"Stratification may use significant memory: "
                    f"{mem_stats['peak_memory_mb']:.1f} MB peak. "
                    f"Consider: (1) setting use_index_based=true, or "
                    f"(2) setting force_sequential_fallback=true"
                )

        # Reorganize data arrays
        # Need to expand to full meshgrid first, then stratify
        phi_grid, t1_grid, t2_grid = np.meshgrid(phi, t1, t2, indexing="ij")
        phi_flat = phi_grid.flatten()
        t1_flat = t1_grid.flatten()
        t2_flat = t2_grid.flatten()
        g2_flat = g2.flatten()

        # Measure stratification execution time
        import time

        stratification_start = time.perf_counter()

        # Apply stratification based on mode
        indices = None
        if use_index_based:
            # Index-based stratification (zero-copy, ~1% memory overhead)
            logger.info("Using index-based stratification (zero-copy)")
            indices, chunk_sizes = create_angle_stratified_indices(
                phi_flat, target_chunk_size=target_chunk_size
            )

            # Apply indices to get stratified data
            phi_stratified = phi_flat[indices]
            t1_stratified = t1_flat[indices]
            t2_stratified = t2_flat[indices]
            g2_stratified = g2_flat[indices]

            # CRITICAL FIX (Jan 2026): For index-based stratification,
            # chunk_sizes are now explicitly returned.
        else:
            # Full copy stratification (2x memory overhead)
            logger.info("Using full-copy stratification")
            # Convert to JAX arrays for stratification
            phi_jax = jnp.array(phi_flat)
            t1_jax = jnp.array(t1_flat)
            t2_jax = jnp.array(t2_flat)
            g2_jax = jnp.array(g2_flat)

            # Apply stratification (use configured target_chunk_size)
            # CRITICAL FIX (Nov 10, 2025): Now returns chunk_sizes as 5th value
            # to preserve stratification boundaries during re-chunking
            (
                phi_stratified,
                t1_stratified,
                t2_stratified,
                g2_stratified,
                chunk_sizes,
            ) = create_angle_stratified_data(
                phi_jax, t1_jax, t2_jax, g2_jax, target_chunk_size=target_chunk_size
            )

            # Convert back to numpy
            phi_stratified = np.array(phi_stratified)
            t1_stratified = np.array(t1_stratified)
            t2_stratified = np.array(t2_stratified)
            g2_stratified = np.array(g2_stratified)

        # Measure execution time
        stratification_time_ms = (time.perf_counter() - stratification_start) * 1000.0

        # Compute diagnostics if requested
        diagnostics = None
        if collect_diagnostics:
            diagnostics = compute_stratification_diagnostics(
                phi_original=phi_flat,
                phi_stratified=phi_stratified,
                execution_time_ms=stratification_time_ms,
                use_index_based=use_index_based,
                target_chunk_size=target_chunk_size,
                chunk_sizes=chunk_sizes,  # Pass actual chunk boundaries
            )

            # Optionally log diagnostic report
            if log_diagnostics and diagnostics is not None:
                report = format_diagnostics_report(diagnostics)
                logger.info(f"\n{report}")

        # Create stratified data object (modify in-place or create copy)
        # We need to "unflatten" back to original shape for _prepare_xy_data to work
        # Actually, we can't easily unflatten to 3D grid, so instead we'll create
        # a modified data object that stores the flattened stratified arrays

        # Create a simple namespace object to hold stratified data
        class StratifiedData:
            def __init__(
                self,
                phi: np.ndarray,
                t1: np.ndarray,
                t2: np.ndarray,
                g2: np.ndarray,
                original_data: Any,
                diagnostics: Any = None,
                chunk_sizes: Any = None,
                sigma_rows: np.ndarray | None = None,
            ) -> None:
                # Store flattened stratified arrays
                self.phi_flat = phi
                self.t1_flat = t1
                self.t2_flat = t2
                self.g2_flat = g2

                # Also store unique values for backwards compatibility
                self.phi = np.unique(phi)
                self.t1 = np.unique(t1)
                self.t2 = np.unique(t2)

                # Store as 1D array (already flattened and stratified)
                self.g2 = g2

                # Copy critical metadata attributes from original data
                # These are required for residual function computation
                self.sigma = original_data.sigma  # Uncertainty/error bars (CRITICAL)
                # One sigma per flat row when an angle repeats, else None. It
                # replaces a gather from ``sigma`` wherever it is set.
                self.sigma_rows = sigma_rows
                self.q = original_data.q  # Wavevector magnitude (CRITICAL)
                self.L = original_data.L  # Sample-detector distance (CRITICAL)

                # Raw (loader-order, NOT sorted) per-angle phi array — sigma's
                # axis-0 order follows THIS order, not the sorted-unique `self.phi`
                # above. Consumers that gather sigma by a sorted-phi-derived index
                # (e.g. hybrid_streaming.py's _bin_to_grid against a sorted
                # phi_unique) need this to build a sorted-index -> raw-row mapping;
                # without it they'd silently misassign sigma to the wrong angle
                # whenever the raw phi order isn't already ascending.
                self.phi_raw = (
                    np.asarray(original_data.phi) if hasattr(original_data, "phi") else None
                )

                # Copy optional dt if present (time step)
                if hasattr(original_data, "dt"):
                    self.dt = original_data.dt

                # Store diagnostics if available
                self.stratification_diagnostics = diagnostics

                # CRITICAL FIX (Nov 10, 2025): Store original chunk sizes
                # to preserve stratification boundaries during re-chunking
                self.chunk_sizes = chunk_sizes

        # CRITICAL FIX (Dec 2025): Pre-shuffle stratified data before returning
        # This prevents the hybrid streaming optimizer from seeing angle-sequential data
        # during L-BFGS warmup, which would cause local minimum traps (gamma_dot_t0 -> 0)
        # The shuffle must happen HERE, not in _fit_with_stratified_hybrid_streaming,
        # because other code paths may also use the stratified data.
        # Fixed seed for reproducible stratified shuffling.
        # Not user-configurable — this ensures deterministic data ordering
        # for consistent NLSQ convergence across runs.
        shuffle_seed = 42
        rng = np.random.RandomState(shuffle_seed)
        # Shuffle WITHIN each stratification chunk boundary, not globally.
        # `chunk_sizes` (below, passed into StratifiedData unchanged) describes
        # contiguous [start, end) ranges that create_angle_stratified_data
        # guarantees contain every phi angle. A global permutation scrambles
        # those ranges, so downstream re-slicing by the stale chunk_sizes
        # (strategies/stratified_ls.py's create_stratified_chunks, which reuses
        # these exact boundaries) would yield arbitrary chunks with no angle
        # coverage guarantee — reintroducing the zero-gradient degeneracy this
        # stratification mechanism exists to prevent. Per-chunk shuffling still
        # removes the angle-sequential ordering the L-BFGS warmup was sensitive
        # to, while preserving the per-chunk angle-coverage invariant.
        _n_points = len(phi_stratified)
        if sum(chunk_sizes) != _n_points:
            # Defensive: a chunk_sizes/array-length mismatch would make the
            # per-chunk permutation below either raise (truncated slice vs.
            # full-length RHS) or silently misalign points. Skip the shuffle
            # entirely rather than risk either — the data stays correctly
            # ordered (just angle-sequential within chunks), which is safe,
            # just not what the L-BFGS-warmup shuffle intends.
            logger.warning(
                "Stratification chunk_sizes sum (%d) != data length (%d); "
                "skipping pre-shuffle (data order unchanged, still correct).",
                sum(chunk_sizes),
                _n_points,
            )
            perm = np.arange(_n_points)
        else:
            perm = np.arange(_n_points)
            _offset = 0
            for _chunk_size in chunk_sizes:
                _end = _offset + _chunk_size
                perm[_offset:_end] = _offset + rng.permutation(_chunk_size)
                _offset = _end
        # Repeated angles only: carry sigma through the same reordering as the rows.
        sigma_rows = sigma_per_row(data.sigma, phi, n_t=t1.size, n_t2=t2.size)
        if sigma_rows is not None:
            if indices is None:  # full-copy branch: same row order as the indices
                indices, _ = create_angle_stratified_indices(
                    phi_flat, target_chunk_size=target_chunk_size
                )
            sigma_rows = sigma_rows[indices][perm]
        phi_stratified = phi_stratified[perm]
        t1_stratified = t1_stratified[perm]
        t2_stratified = t2_stratified[perm]
        g2_stratified = g2_stratified[perm]
        logger.info(
            f"Pre-shuffled stratified data within chunk boundaries (seed={shuffle_seed}) "
            "to prevent local minimum traps"
        )

        stratified_data = StratifiedData(
            phi_stratified,
            t1_stratified,
            t2_stratified,
            g2_stratified,
            data,  # Pass original data to copy metadata attributes
            diagnostics,
            chunk_sizes,  # CRITICAL FIX: Pass chunk sizes for boundary-aware re-chunking
            sigma_rows,
        )

        logger.info(f"Stratification complete: {len(g2_stratified):,} points reorganized")

        return stratified_data

    def _run_sequential_optimization(
        self,
        data: Any,
        config: Any,
        initial_params: np.ndarray | None,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        analysis_mode: AnalysisMode,
        per_angle_scaling: bool,
        logger: Any,
        start_time: float,
        x_scale_value: Any,
        transform_cfg: dict[str, Any],
        physical_param_names: list[str],
        per_angle_scaling_initial: dict[str, list[float]] | None = None,
    ) -> OptimizationResult:
        """Run sequential per-angle optimization as a fallback strategy.

        This method optimizes each phi angle independently and combines results
        using inverse variance weighting. It's used when:
        - Angle imbalance ratio exceeds threshold (>5.0 by default)
        - force_sequential_fallback=true in configuration
        - Stratification cannot be applied

        Parameters
        ----------
        data : Any
            Original XPCS data object.
        config : Any
            Configuration manager.
        initial_params : np.ndarray or None
            Initial parameter guess.
        bounds : tuple of np.ndarray or None
            Parameter bounds ``(lower, upper)``.
        analysis_mode : AnalysisMode
            Analysis mode (e.g. ``static_isotropic`` or ``laminar_flow``).
        per_angle_scaling : bool
            Whether per-angle parameters are enabled.
        logger : Any
            Logger instance.
        start_time : float
            Start time for execution timing.
        x_scale_value : Any
            ``x_scale`` value forwarded to the NLSQ solver.
        transform_cfg : dict
            Parsed shear-transform configuration.
        physical_param_names : list of str
            Physical parameter names.
        per_angle_scaling_initial : dict, optional
            Initial per-angle scaling values keyed by parameter name.

        Returns
        -------
        OptimizationResult
            Combined parameters from all angles.

        Raises
        ------
        RuntimeError
            If too few angles converge (<50% by default).
        """
        import time

        logger.info("=" * 80)
        logger.info("SEQUENTIAL PER-ANGLE OPTIMIZATION")
        logger.info("=" * 80)

        # Prepare data arrays
        phi = np.asarray(data.phi)
        t1 = np.asarray(data.t1)
        t2 = np.asarray(data.t2)
        g2 = np.asarray(data.g2)

        # CRITICAL FIX (Nov 14, 2025 pattern, applied here): extract 1D arrays
        # from 2D meshgrids if needed. Same cache-loader issue guarded in
        # _prepare_xy_data / _apply_stratification_if_needed — the cache loader
        # can return 2D meshgrids (n_t1, n_t1) / (n_t2, n_t2) and calling
        # np.meshgrid() on already-meshgridded data corrupts the grid shape.
        if t1.ndim == 2:
            t1 = t1[:, 0] if t1.size > 0 else np.array([])
        if t2.ndim == 2:
            t2 = t2[0, :] if t2.size > 0 else np.array([])

        # Create full meshgrid
        phi_grid, t1_grid, t2_grid = np.meshgrid(phi, t1, t2, indexing="ij")
        phi_flat = phi_grid.flatten()
        t1_flat = t1_grid.flatten()
        t2_flat = t2_grid.flatten()
        g2_flat = g2.flatten()

        from xpcsjax.config.parameter_manager import ParameterManager

        param_manager = ParameterManager(config.config, analysis_mode)
        # Canonical solver layout, NOT param_manager.get_all_parameter_names():
        # that follows the config's active list, which may omit or reorder
        # physical names and then misaligns bounds/labels with the solver vector.
        base_param_names = ["contrast", "offset", *physical_param_names]
        config_lower_bounds, config_upper_bounds = param_manager.get_bounds_as_arrays(
            base_param_names
        )
        config_lower_bounds = np.asarray(config_lower_bounds, dtype=float)
        config_upper_bounds = np.asarray(config_upper_bounds, dtype=float)

        # Load initial parameters if not provided. `param_manager` here is the
        # homodyne xpcsjax.config.parameter_manager.ParameterManager, which has
        # no get_initial_values() (that method exists only on the unrelated
        # heterodyne ParameterManager of the same name) -- fall back to the
        # bounds midpoint, already ordered by base_param_names like
        # config_lower_bounds/config_upper_bounds above, mirroring
        # ConfigManager.get_initial_parameters's own missing-value strategy.
        if initial_params is None:
            initial_params = (config_lower_bounds + config_upper_bounds) / 2.0
            logger.info(
                f"No initial parameters provided; using bounds midpoint for "
                f"{len(initial_params)} parameters"
            )

        # Load bounds if not provided
        if bounds is None:
            bounds = (config_lower_bounds, config_upper_bounds)
            logger.info("Loaded parameter bounds from config")

        if initial_params is not None:
            initial_params = np.asarray(initial_params, dtype=np.float64)

        if bounds is not None:
            bounds = (
                np.asarray(bounds[0], dtype=np.float64),
                np.asarray(bounds[1], dtype=np.float64),
            )
            try:
                logger.debug(
                    "Sequential bounds dtype: lower=%s upper=%s",
                    getattr(bounds[0], "dtype", type(bounds[0])),
                    getattr(bounds[1], "dtype", type(bounds[1])),
                )
                logger.debug(
                    "Sequential bounds values: lower=%s upper=%s",
                    np.array2string(bounds[0], precision=3),
                    np.array2string(bounds[1], precision=3),
                )
            except (
                ValueError,
                TypeError,
                AttributeError,
            ) as exc:  # pragma: no cover - logging safeguard
                logger.debug(f"Sequential bounds dtype logging failed: {exc}")

        # Create residual function using physics kernels
        # (apply_diagonal_correction and compute_g2_scaled imported at module level)

        phi_unique_all = np.unique(np.asarray(phi_flat))
        t1_unique_all = np.unique(np.asarray(t1))
        t2_unique_all = np.unique(np.asarray(t2))
        n_phi_total = len(phi_unique_all)

        from xpcsjax.optimization.nlsq.parameter_utils import (
            parse_per_angle_scaling_overrides,
        )

        per_angle_contrast_override, per_angle_offset_override = parse_per_angle_scaling_overrides(
            per_angle_scaling_initial,
            n_phi_total,
            logger,
            mismatch_scope="Sequential per-angle",
            invalid_prefix="sequential ",
        )

        scalar_layout_len = len(physical_param_names) + 2
        expected_per_angle_len = 2 * n_phi_total + len(physical_param_names)

        def _expand_compact_layout(vector: np.ndarray) -> np.ndarray:
            """Replicate scalar contrast/offset entries across all angles."""
            arr = np.asarray(vector, dtype=np.float64)
            if expected_per_angle_len == scalar_layout_len or arr.size == expected_per_angle_len:
                return arr
            if n_phi_total == 0 or arr.size != scalar_layout_len:
                return arr
            contrast_val = arr[0]
            offset_val = arr[1]
            physical_vals = arr[2:]
            contrast_block = np.full(n_phi_total, contrast_val, dtype=np.float64)
            offset_block = np.full(n_phi_total, offset_val, dtype=np.float64)
            return np.concatenate([contrast_block, offset_block, physical_vals])

        solver_initial_params = initial_params.copy()
        solver_per_angle_scaling = False
        solver_per_angle_expanded = False

        if per_angle_scaling:
            if solver_initial_params.size == expected_per_angle_len:
                solver_per_angle_scaling = True
            elif (
                expected_per_angle_len > scalar_layout_len
                and solver_initial_params.size == scalar_layout_len
            ):
                solver_initial_params = _expand_compact_layout(solver_initial_params)
                solver_per_angle_scaling = True
                solver_per_angle_expanded = True
                logger.info(
                    "Expanded scalar contrast/offset to per-angle layout for sequential solver (%d angles)",
                    n_phi_total,
                )
                if bounds is not None and bounds[0].size == scalar_layout_len:
                    bounds = (
                        _expand_compact_layout(bounds[0]),
                        _expand_compact_layout(bounds[1]),
                    )
            else:
                logger.warning(
                    "Per-angle scaling requested but parameter vector has %d entries (expected %d); "
                    "sequential solver will operate with scalar scaling",
                    solver_initial_params.size,
                    expected_per_angle_len,
                )

        if solver_per_angle_scaling and solver_initial_params.size == expected_per_angle_len:
            if per_angle_contrast_override is not None:
                solver_initial_params[:n_phi_total] = per_angle_contrast_override
            if per_angle_offset_override is not None:
                solver_initial_params[n_phi_total : 2 * n_phi_total] = per_angle_offset_override
            # A held slot keeps its bound value, whatever a per-angle initial says.
            if bounds is not None and bounds[0].size == solver_initial_params.size:
                solver_initial_params = np.where(
                    bounds[0] == bounds[1], bounds[0], solver_initial_params
                )

        param_lower_bounds = config_lower_bounds.copy()
        param_upper_bounds = config_upper_bounds.copy()
        if solver_per_angle_scaling and expected_per_angle_len > scalar_layout_len:
            param_lower_bounds = _expand_compact_layout(param_lower_bounds)
            param_upper_bounds = _expand_compact_layout(param_upper_bounds)

        if solver_per_angle_scaling:
            param_names = _build_parameter_labels(
                True,
                n_phi_total,
                physical_param_names,
            )
        else:
            param_names = base_param_names

        def _maybe_expand_x_scale(value: Any) -> Any:
            if value is None or not solver_per_angle_scaling:
                return value
            if isinstance(value, (str, bytes, dict)):
                return value
            try:
                array = np.asarray(value, dtype=np.float64)
            except (TypeError, ValueError):
                return value
            if array.ndim == 0:
                if expected_per_angle_len > 0:
                    return np.full(
                        expected_per_angle_len,
                        float(array),
                        dtype=np.float64,
                    )
                return float(array)
            if array.size == expected_per_angle_len:
                return array
            if expected_per_angle_len > scalar_layout_len and array.size == scalar_layout_len:
                return _expand_compact_layout(array)
            return value

        x_scale_value = _maybe_expand_x_scale(x_scale_value)
        sigma_source = getattr(data, "sigma", None)
        if sigma_source is None:
            sigma_array = np.ones(
                (n_phi_total, len(t1_unique_all), len(t2_unique_all)),
                dtype=np.float64,
            )
        else:
            # Rows follow the raw phi order; phi_indices below are sorted-unique.
            sigma_array = sigma_in_sorted_phi_order(
                np.asarray(sigma_source, dtype=np.float64), getattr(data, "phi_raw", phi)
            )
            if not np.all(np.isfinite(sigma_array)):
                raise ValueError("sigma values must be finite; received NaN/inf entries")
            if np.any(sigma_array <= 0):
                non_positive = float(np.count_nonzero(sigma_array <= 0))
                raise ValueError(
                    "sigma values must be strictly positive for least-squares "
                    "weighting; found "
                    f"{non_positive:.0f} non-positive entries"
                )

        # Rows are the raw meshgrid; when an angle repeats each keeps its own sigma.
        sigma_rows = (
            None
            if sigma_source is None
            else sigma_per_row(sigma_source, phi, n_t=t1.size, n_t2=t2.size)
        )

        # Instrument settings are never invented: the dense route rejects a missing q, the
        # local fit requires a calibrated gap for laminar_flow (none for static modes), and
        # dt is read or derived and validated like every other route.
        from xpcsjax.optimization.nlsq.core import _resolve_gap_for_local_fit

        q_raw = getattr(data, "q", None)
        if q_raw is None:
            raise ValueError("data.q (wavevector) is required for sequential fits")
        q_value = coerce_finite_float(q_raw, context="data.q")
        L_value = _resolve_gap_for_local_fit(config, getattr(data, "L", None), analysis_mode)
        dt_value = _resolve_time_step(data)

        t1_unique_jnp = jnp.asarray(t1_unique_all)
        t2_unique_jnp = jnp.asarray(t2_unique_all)

        physical_index_map = build_physical_index_map(
            solver_per_angle_scaling,
            n_phi_total if solver_per_angle_scaling else 0,
            physical_param_names,
        )

        transform_state: dict[str, Any] = {}
        if transform_cfg:
            solver_initial_params, transform_state = apply_forward_shear_transforms_to_vector(
                solver_initial_params,
                physical_index_map,
                transform_cfg,
            )
            if bounds is not None:
                bounds = apply_forward_shear_transforms_to_bounds(
                    bounds,
                    transform_state,
                )

        def _compute_g2_grid_for_phi(
            phi_index: int,
            physical_params: np.ndarray,
            contrast_params: np.ndarray | float,
            offset_params: np.ndarray | float,
        ) -> jnp.ndarray:
            # JIT-safe: this residual is traced by NLSQ's internal jax.jacfwd
            # (via optimize_single_angle's residuals() closure, and by this
            # module's own _jax_jacobian via _estimate_initial_jacobian_norms),
            # so contrast_params/offset_params/physical_params may be JAX
            # tracers -- float()/np.asarray() on a tracer raises
            # TracerArrayConversionError. compute_g2_scaled and
            # apply_diagonal_correction both already accept traced jnp values
            # (see their own type contracts), so this stays pure-jnp
            # throughout, no float()/np.asarray() casts on param-derived
            # values -- mirroring wrap_model_function_with_transforms's
            # established pattern for the other NLSQ tiers.
            #
            # phi_index/phi_unique_all are data-derived (never params-derived,
            # phi_index comes from np.unique() over static index arrays in the
            # caller), so this stays a concrete Python float.
            phi_val = float(phi_unique_all[phi_index])
            if solver_per_angle_scaling:
                contrast_val = contrast_params[phi_index]
                offset_val = offset_params[phi_index]
            else:
                contrast_val = contrast_params
                offset_val = offset_params

            g2_grid = compute_g2_scaled(
                params=jnp.asarray(physical_params),
                t1=t1_unique_jnp,
                t2=t2_unique_jnp,
                phi=phi_val,
                q=q_value,
                L=L_value,
                contrast=contrast_val,
                offset=offset_val,
                dt=dt_value,
            )
            g2_grid = jnp.squeeze(g2_grid, axis=0)
            return apply_diagonal_correction(g2_grid)

        residual_debug_logged = False

        def residual_func(
            params: np.ndarray,
            phi_vals: np.ndarray,
            t1_vals: np.ndarray,
            t2_vals: np.ndarray,
            g2_vals: np.ndarray,
            row_sigma: np.ndarray | None = None,
        ) -> jnp.ndarray:
            """Residual function compatible with sequential optimization.

            JIT-safe: `params` is a JAX tracer whenever this closure runs
            inside optimize_single_angle's JIT-traced `residuals()` closure
            (NLSQ's engine.least_squares differentiates it via jax.jacfwd
            internally) or inside this module's own _jax_jacobian (used by
            _estimate_initial_jacobian_norms for pre-solve diagnostics).
            `params` is a concrete numpy array only for the post-solve
            diagnostic call in `_run_sequential_optimization` (computing
            `final_residuals`). Both cases are handled uniformly by staying
            pure-jnp throughout -- jnp.asarray is a no-op on an
            already-concrete array and a valid conversion under trace,
            whereas np.asarray()/float() on a tracer raises
            TracerArrayConversionError.
            """
            params_np = jnp.asarray(params, dtype=jnp.float64)
            if transform_state:
                params_np = apply_inverse_shear_transforms_to_vector_jax(
                    params_np,
                    transform_state,
                )
            phi_section = np.asarray(phi_vals, dtype=np.float64)
            t1_section = np.asarray(t1_vals, dtype=np.float64)
            t2_section = np.asarray(t2_vals, dtype=np.float64)
            g2_section = np.asarray(g2_vals, dtype=np.float64)

            if solver_per_angle_scaling:
                contrast_params = params_np[:n_phi_total]
                offset_params = params_np[n_phi_total : 2 * n_phi_total]
                physical_params = params_np[2 * n_phi_total :]
            else:
                contrast_params = params_np[0]
                offset_params = params_np[1]
                physical_params = params_np[2:]

            # Note: clip removed - sequential residual data comes from same source as
            # unique arrays (phi_flat, t1, t2), so all values are guaranteed to be in range.
            # The clip was causing optimization to converge to wrong local minima.
            # See: stratified LS fix in residual.py (D0=91342 vs 19253 issue).
            phi_indices = np.searchsorted(phi_unique_all, phi_section)
            t1_indices = np.searchsorted(t1_unique_all, t1_section)
            t2_indices = np.searchsorted(t2_unique_all, t2_section)

            # g2_model depends on the (possibly-traced) physical/contrast/
            # offset params, so it must be built as a JAX array via
            # .at[].set() rather than mutated in place like a NumPy array
            # (assigning a tracer into a concrete np.ndarray raises
            # TracerArrayConversionError). sigma_vals never depends on
            # params -- it is purely data-derived from sigma_array -- so it
            # stays a plain, in-place-mutated NumPy array as before.
            g2_model = jnp.zeros_like(g2_section)
            sigma_vals = np.empty_like(g2_section, dtype=np.float64)

            nonlocal residual_debug_logged
            if not residual_debug_logged:
                logger.debug(
                    "Sequential residual call: params_shape=%s, phi_unique=%d",
                    params_np.shape,
                    len(np.unique(phi_section)),
                )
                residual_debug_logged = True

            for phi_idx in np.unique(phi_indices):
                mask = phi_indices == phi_idx
                mask_idx = np.where(mask)[0]
                g2_grid = _compute_g2_grid_for_phi(
                    phi_idx, physical_params, contrast_params, offset_params
                )
                g2_model = g2_model.at[mask_idx].set(g2_grid[t1_indices[mask], t2_indices[mask]])
                if row_sigma is None:
                    sigma_slice = sigma_array[phi_idx]
                    sigma_vals[mask] = sigma_slice[t1_indices[mask], t2_indices[mask]]

            if row_sigma is not None:
                sigma_vals = row_sigma

            return (g2_section - g2_model) / (sigma_vals + 1e-10)

        # Get optimizer configuration
        opt_config = dict_section(config.config, "optimization")
        nlsq_config = opt_config.get("nlsq") or {}

        # Sequential-specific config. Default raised 0.5 -> 0.8 (CR-6): at 0.5,
        # up to half the angles could be unconverged while the overall result was
        # still stamped "converged". 0.8 requires a clear majority to converge.
        seq_config = dict_section(opt_config, "sequential")
        min_success_rate = safe_float(seq_config.get("min_success_rate"), 0.8)
        weighting = seq_config.get("weighting", "inverse_variance")

        # Run sequential optimization
        logger.info(f"Starting per-angle optimization with {len(np.unique(phi_flat))} angles...")

        # Every angle minimizes the configured loss; f_scale is fixed at 1.0, so it is not forwarded.
        loss = resolve_loss_name(nlsq_config.get("loss"))
        # An unset budget is 10000 (the templates' nlsq.max_iterations) for a robust loss: at
        # xtol=1e-12 an ill-conditioned sub-fit can need ~1600 evaluations. Linear keeps 1000.
        max_nfev = nlsq_config.get("max_iterations", 1000 if loss == "linear" else 10000)
        if max_nfev is None and loss != "linear":
            # A bare YAML ``max_iterations:`` is unset; linear passes None through unchanged.
            max_nfev = 10000
        least_squares_kwargs: dict[str, Any] = {
            "max_nfev": max_nfev,
            "ftol": nlsq_config.get("tolerance", 1e-8),
            "loss": loss,
        }
        if loss != "linear":
            # The default xtol=1e-8 with unit x_scale stops a robust sub-fit after 2-3 steps,
            # above its minimum (D0 ~ 1e4); linear keeps its stopping rule.
            least_squares_kwargs["xtol"] = 1e-12
        if "diff_step" in nlsq_config:
            least_squares_kwargs["diff_step"] = nlsq_config["diff_step"]
        if x_scale_value is not None:
            least_squares_kwargs["x_scale"] = x_scale_value

        sequential_result = optimize_per_angle_sequential(
            phi=phi_flat,
            t1=t1_flat,
            t2=t2_flat,
            g2_exp=g2_flat,
            residual_func=residual_func,
            initial_params=solver_initial_params,
            bounds=bounds,
            weighting=weighting,
            min_success_rate=min_success_rate,
            parameter_names=param_names,
            sigma_rows=sigma_rows,
            **least_squares_kwargs,
        )

        # Convert SequentialResult to OptimizationResult
        execution_time = time.time() - start_time

        # Get device info
        device_info = {
            "type": "CPU",  # Sequential strategy runs on CPU via nlsq.CurveFit
            "backend": "nlsq.CurveFit",
            "strategy": "sequential_per_angle",
            "sigma_basis": sigma_basis_of(
                getattr(data, "sigma", None), getattr(data, "sigma_is_default", False)
            ),
            # The rating counts solved angles; it does not read chi-squared.
            "quality_flag_basis": "angle_success_rate",
        }

        # Compute chi-squared
        combined_solver = sequential_result.combined_parameters.copy()
        combined_physical = combined_solver.copy()
        if transform_state:
            combined_physical = apply_inverse_shear_transforms_to_vector(
                combined_physical,
                transform_state,
            )

        # residual_func expects SOLVER-space params (it applies its own inverse
        # shear transform internally, matching optimize_per_angle_sequential's
        # contract) — passing combined_physical (already inverse-transformed
        # above) here would double-apply the transform (e.g. exp(exp(x))).
        final_residuals = residual_func(
            combined_solver, phi_flat, t1_flat, t2_flat, g2_flat, sigma_rows
        )
        chi_squared = float(np.sum(final_residuals**2))
        # Under a robust loss the combined vector must itself be a valid fit before success is
        # published: complete, finite parameters, a finite full-data residual, objective and
        # chi-squared (data_cost's rules: a robust cost can stay finite where chi^2 overflows).
        combined_is_valid = loss == "linear" or bool(
            np.all(np.isfinite(combined_physical))
            and np.isfinite(
                data_cost(combined_solver, None, lambda _p: np.asarray(final_residuals), loss)
            )
        )
        n_data = len(phi_flat)
        # A fixed slot (lower == upper) is restored into the vector but was never
        # estimated, so it must not consume a degree of freedom.
        _n_fixed_seq = (
            int(np.sum(np.asarray(bounds[0]) == np.asarray(bounds[1]))) if bounds is not None else 0
        )
        n_params = len(sequential_result.combined_parameters) - _n_fixed_seq
        reduced_chi_squared = _safe_reduced_chi_squared(chi_squared, n_data, n_params)

        # Diagnostics payload
        param_status = {}
        for idx, name in enumerate(param_names):
            value = combined_physical[idx]
            if np.isclose(value, param_lower_bounds[idx]):
                status = "at_lower_bound"
            elif np.isclose(value, param_upper_bounds[idx]):
                status = "at_upper_bound"
            else:
                status = "active"
            param_status[name] = status

        # jac_initial_norms/jac_final_norms are computed inside
        # optimize_single_angle on the FREE-only parameter vector (sequential.py
        # strips fixed physical slots via strip_fixed_parameters before ever
        # calling _estimate_initial_jacobian_norms/the solver), so they are
        # shorter than `param_names` (full length) whenever a physical
        # parameter is fixed. Derive the same free mask sequential.py's own
        # strip_fixed_parameters uses (lower < upper) from `bounds` -- the
        # narrowed bounds already threaded through this function -- to map a
        # reduced-length norms array onto the correct subset of names. A
        # fixed parameter has no Jacobian column here at all (it was never
        # differentiated), so it is correctly omitted from the dict rather
        # than reported as a misleading 0.0.
        _bounds_lower_diag = np.asarray(bounds[0]) if bounds is not None else None
        _bounds_upper_diag = np.asarray(bounds[1]) if bounds is not None else None
        if (
            _bounds_lower_diag is not None
            and _bounds_upper_diag is not None
            and len(_bounds_lower_diag) == len(param_names)
        ):
            free_mask_diag = _bounds_lower_diag < _bounds_upper_diag
        else:
            free_mask_diag = np.ones(len(param_names), dtype=bool)
        free_param_names_diag = [n for n, m in zip(param_names, free_mask_diag, strict=False) if m]

        def _norm_array_to_dict(array: np.ndarray | None) -> dict[str, float] | None:
            if array is None:
                return None
            if len(array) == len(param_names):
                names_for_array = param_names
            elif len(array) == len(free_param_names_diag):
                names_for_array = free_param_names_diag
            else:
                logger.debug(
                    "Sequential jac-norm diagnostics: array length %d matches "
                    "neither full (%d) nor free (%d) parameter-name count; "
                    "skipping this diagnostic entry",
                    len(array),
                    len(param_names),
                    len(free_param_names_diag),
                )
                return None
            return {name: float(array[idx]) for idx, name in enumerate(names_for_array)}

        per_angle_jac = {}
        for angle_result in sequential_result.per_angle_results:
            angle_label = f"phi_{angle_result['phi_angle']:.2f}"
            per_angle_jac[angle_label] = {
                "initial": _norm_array_to_dict(angle_result.get("jac_initial_norms")),
                "final": _norm_array_to_dict(angle_result.get("jac_final_norms")),
            }

        total_nfev = sum(r.get("n_iterations", 0) for r in sequential_result.per_angle_results)

        diagnostics_payload = {
            "solver_settings": {
                "loss": loss,
                "x_scale": nlsq_config.get("x_scale", "jac"),
                "strategy": "sequential_per_angle",
                "jac_sample_size": JAC_SAMPLE_SIZE,
            },
            "nfev_reported": total_nfev,
            "nfev_actual": total_nfev,
            "parameter_status": param_status,
            "initial_jacobian_norms": _norm_array_to_dict(sequential_result.initial_jacobian_norms),
            "final_jacobian_norms": _norm_array_to_dict(sequential_result.final_jacobian_norms),
            "per_angle_jacobian_norms": per_angle_jac,
            "solver_per_angle_expanded": solver_per_angle_expanded,
            "chi_squared": chi_squared,
            "reduced_chi_squared": reduced_chi_squared,
        }

        # CR-6: enumerate which angles failed so a partially-converged result is
        # not opaque. A caller checking only convergence_status must still be able
        # to discover that some per-angle parameters are unconverged.
        failed_angle_indices = [
            i
            for i, r in enumerate(sequential_result.per_angle_results)
            if not r.get("success", False)
        ]
        diagnostics_payload["n_angles_failed"] = sequential_result.n_angles_failed
        diagnostics_payload["failed_angle_indices"] = failed_angle_indices
        diagnostics_payload["min_success_rate"] = min_success_rate

        # Anti-degeneracy: emit the SYMMETRIC top-level activation key set. The
        # sequential per-angle path runs no anti-degeneracy layers, so it honestly
        # reports inactive markers (None -> markers). Strictly diagnostic.
        diagnostics_payload.update(_laminar_anti_degeneracy_block(None))

        # Per-angle optima are combined, so a non-linear loss is not minimized over all angles.
        recovery_actions = [
            f"Sequential per-angle optimization: {sequential_result.n_angles_optimized} angles converged"
        ]
        if loss != "linear":
            diagnostics_payload[SEQUENTIAL_COMBINATION_KEY] = True
            logger.warning(SEQUENTIAL_COMBINATION_NOTE)
            recovery_actions.append(SEQUENTIAL_COMBINATION_NOTE)

        # Determine convergence status
        if not combined_is_valid:
            logger.warning(
                "Sequential combined result is not finite under loss %r (parameters, residual "
                "or objective); reporting the fit as failed.",
                loss,
            )
            convergence_status = "failed"
            quality_flag = "poor"
        elif sequential_result.success_rate >= min_success_rate:
            convergence_status = "converged"
            quality_flag = "good" if sequential_result.success_rate > 0.8 else "marginal"
            if quality_flag == "good" and not np.isfinite(reduced_chi_squared):
                quality_flag = "unknown"  # 'good' requires a finite objective (results.py)
            if failed_angle_indices:
                logger.warning(
                    "Sequential fit marked converged at %.0f%% success, but %d "
                    "angle(s) failed; their parameters in the result are "
                    "unconverged. Failed angle indices: %s",
                    sequential_result.success_rate * 100,
                    sequential_result.n_angles_failed,
                    failed_angle_indices,
                )
        else:
            convergence_status = "failed"
            quality_flag = "poor"

        # Rescale covariance from solver (transform) space to physical space —
        # mirrors the standard in-memory path's adjust_covariance_for_transforms
        # call. Without this, a log-transformed shear parameter's reported
        # uncertainty is on the wrong scale relative to its physical-space value.
        combined_covariance = sequential_result.combined_covariance
        if transform_state:
            combined_covariance = adjust_covariance_for_transforms(
                combined_covariance,
                combined_physical,
                transform_state,
            )

        # Compute uncertainties from covariance. Guard against negative diagonal
        # entries (possible from a near-singular Hessian or numerical noise):
        # an unguarded np.sqrt would silently emit NaN uncertainties indistinguishable
        # from a valid zero. Mirror the np.maximum(diag, 0) guard in recovery.py.
        # Per-entry rule (see _uncertainties_from_pcov): the sequential
        # combination is diagonal-only, so an entry whose variance is unknown
        # (NaN: singular at every angle) or negative reads as NaN, a structural
        # zero (fixed slot) as 0.0. The whole-result placeholder flag is set
        # when ANY free entry is unknown.
        _, uncertainties = _uncertainties_from_pcov(combined_covariance, len(combined_physical))
        _seq_cov_placeholder = bool(np.any(~np.isfinite(uncertainties)))
        if _seq_cov_placeholder:
            logger.warning(
                "%d parameter(s) have no usable per-angle covariance; reporting NaN "
                "uncertainty there (covariance_is_placeholder=True).",
                int(np.sum(~np.isfinite(uncertainties))),
            )
        if isinstance(diagnostics_payload, dict):
            diagnostics_payload["covariance_is_placeholder"] = _seq_cov_placeholder

        # Summary logging
        logger.info("=" * 80)
        logger.info("SEQUENTIAL OPTIMIZATION COMPLETE")
        logger.info(f"  Success rate: {sequential_result.success_rate:.1%}")
        logger.info(
            f"  Angles optimized: {sequential_result.n_angles_optimized}/{sequential_result.n_angles_optimized + sequential_result.n_angles_failed}"
        )
        logger.info(f"  Combined cost: {sequential_result.total_cost:.4f}")
        logger.info(f"  Reduced chi2: {reduced_chi_squared:.4f}")
        logger.info(f"  Execution time: {execution_time:.2f}s")
        logger.info(f"  Weighting: {weighting}")
        logger.info("=" * 80)

        seq_out = OptimizationResult(
            parameters=combined_physical,
            uncertainties=uncertainties,
            covariance=combined_covariance,
            chi_squared=chi_squared,
            reduced_chi_squared=reduced_chi_squared,
            convergence_status=convergence_status,
            iterations=sum(r["n_iterations"] for r in sequential_result.per_angle_results),
            execution_time=execution_time,
            device_info=device_info,
            recovery_actions=recovery_actions,
            quality_flag=quality_flag,
            nlsq_diagnostics=diagnostics_payload,
        )
        if getattr(self, "_rank_loss", None) is not None:
            # every per-angle solve minimizes the loss; the combined vector is validated above
            stamp_cost(seq_out, final_residuals, self._rank_loss, loss_aware=True)
        return seq_out

    def _validate_initial_params(
        self,
        params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None,
    ) -> np.ndarray:
        """Validate initial parameters are within bounds, clip if necessary.

        Parameters
        ----------
        params : np.ndarray
            Initial parameter guess.
        bounds : tuple of np.ndarray or None
            ``(lower, upper)`` bounds tuple, or ``None``.

        Returns
        -------
        np.ndarray
            Validated/clipped parameter array.

        Raises
        ------
        ValueError
            If ``params`` shape doesn't match bounds.
        """
        params = np.asarray(params)

        # If no bounds, return params as-is
        if bounds is None:
            return params

        lower, upper = bounds
        lower = np.asarray(lower)
        upper = np.asarray(upper)

        # Validate parameter count matches bounds
        if params.shape != lower.shape or params.shape != upper.shape:
            raise ValueError(
                f"Parameter shape mismatch: params={params.shape}, "
                f"lower={lower.shape}, upper={upper.shape}",
            )

        # Clip parameters to bounds
        clipped_params = np.clip(params, lower, upper)

        # Warn if any parameters were clipped
        if not np.allclose(params, clipped_params):
            clipped_indices = np.where(~np.isclose(params, clipped_params))[0]
            logger = get_logger(__name__)
            logger.warning(
                f"Initial parameters clipped to bounds at indices {clipped_indices}",
            )

        return clipped_params

    def _convert_bounds(
        self,
        homodyne_bounds: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Convert homodyne bounds format to NLSQ format.

        Parameters
        ----------
        homodyne_bounds : tuple of np.ndarray or None
            ``(lower_array, upper_array)`` tuple, or ``None``.

        Returns
        -------
        tuple of np.ndarray or None
            NLSQ-compatible bounds tuple, or ``None`` for unbounded
            optimization.

        Raises
        ------
        ValueError
            If bounds are invalid (lower > upper).
        """
        # Handle None bounds (unbounded optimization)
        if homodyne_bounds is None:
            return None

        # Extract lower and upper bounds
        lower, upper = homodyne_bounds

        # Convert to numpy arrays if not already
        lower = np.asarray(lower)
        upper = np.asarray(upper)

        # Validate bounds: lower <= upper elementwise (allow equal for fixed params)
        if np.any(lower > upper):
            invalid_indices = np.where(lower > upper)[0]
            raise ValueError(
                f"Invalid bounds: lower > upper at indices {invalid_indices}. "
                f"Bounds must satisfy lower <= upper elementwise.",
            )

        # NLSQ uses the same (lower, upper) tuple format as homodyne
        # Just return validated bounds
        return (lower, upper)

    def _create_residual_function(
        self,
        data: Any,
        analysis_mode: AnalysisMode,
        per_angle_scaling: bool = True,
        resolved_per_angle_mode: str | None = None,
        fixed_scaling: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> Any:
        """Create JAX-compatible model function for NLSQ with per-angle scaling support.

        IMPORTANT: NLSQ's ``curve_fit_large`` expects a MODEL FUNCTION
        ``f(x, *params) -> y``, NOT a residual function. NLSQ internally computes
        ``residuals = data - model``.

        Parameters
        ----------
        data : Any
            XPCS experimental data.
        analysis_mode : AnalysisMode
            Analysis mode determining model computation.
        per_angle_scaling : bool, default True
            If ``True``, use per-angle contrast/offset parameters (physically
            correct). If ``False``, use legacy single contrast/offset for all
            angles.

        Returns
        -------
        Any
            Model function with signature ``f(xdata, *params) -> ydata_theory``,
            where ``xdata`` is a dummy variable for NLSQ compatibility.

        Raises
        ------
        AttributeError
            If data is missing required attributes.
        """
        # Import NLSQ physics backend for g2 computation
        from xpcsjax.core.physics_nlsq import compute_g2_scaled

        # Validate data has required attributes
        required_attrs = ["phi", "t1", "t2", "g2", "sigma", "q", "L"]
        for attr in required_attrs:
            if not hasattr(data, attr):
                raise AttributeError(
                    f"Data must have '{attr}' attribute for residual computation",
                )

        # Extract data attributes and convert to JAX arrays
        # CRITICAL FIX (Nov 11, 2025): Handle stratified vs non-stratified data differently
        #
        # Stratified data: phi_flat, t1_flat, t2_flat are all per-point arrays (same length)
        # Non-stratified data: phi, t1, t2 are unique grid values (different lengths)
        is_stratified = hasattr(data, "phi_flat")

        if is_stratified:
            # Stratified data: use per-point flat arrays
            phi = jnp.asarray(data.phi_flat)  # Shape: (n_data,)
            t1 = jnp.asarray(data.t1_flat)  # Shape: (n_data,)
            t2 = jnp.asarray(data.t2_flat)  # Shape: (n_data,)
            # Observed values, used only to zero the residual at t1 == t2 (see
            # the diagonal mask in model_function below).
            g2_obs = jnp.asarray(data.g2_flat, dtype=jnp.float64)  # Shape: (n_data,)
        else:
            # Non-stratified data: use unique grid values
            phi = jnp.asarray(data.phi)  # Shape: (n_phi,)
            t1 = jnp.asarray(data.t1)  # Shape: (n_t1,)
            t2 = jnp.asarray(data.t2)  # Shape: (n_t2,)

        q = float(data.q)
        L = float(data.L)

        # Get dt from data — required for compute_g2_scaled (float, not Optional).
        dt = _resolve_time_step(data)

        # Pre-compute phi_unique for per-angle parameter mapping
        phi_unique = jnp.asarray(np.unique(np.asarray(phi)))
        n_phi = len(phi_unique)
        # Invariant: per-angle parameters and grid theory are in SORTED-unique phi
        # order; data rows are in the caller's order. Map data row -> sorted slot
        # (identity for ascending phi).
        phi_row_to_unique = jnp.asarray(rows_to_sorted_phi_index(phi))

        # Phase 5: mode-aware scaling slice. None -> legacy individual (static + the
        # pre-Phase-5 default). "constant" closes over frozen per-angle arrays and the
        # param vector is physics-only. "averaged" broadcasts 2 head scalars to n_phi.
        _mode = resolved_per_angle_mode or "individual"
        _fixed_c = None
        _fixed_o = None
        if _mode == "constant":
            if fixed_scaling is None:
                raise ValueError(
                    "constant per_angle_mode requires fixed_scaling (contrast, offset)"
                )
            _fixed_c = jnp.asarray(fixed_scaling[0])
            _fixed_o = jnp.asarray(fixed_scaling[1])

        # Determine parameter structure based on analysis mode and per_angle_scaling
        # Legacy (per_angle_scaling=False): [contrast, offset, *physical_params]
        #   Static isotropic: 5 params total (2 scaling + 3 physical)
        #   Laminar flow: 9 params total (2 scaling + 7 physical)
        #
        # Per-angle (per_angle_scaling=True): [contrast_0, ..., contrast_{n_phi-1},
        #                                       offset_0, ..., offset_{n_phi-1}, *physical_params]
        #   Static isotropic: (2*n_phi + 3) params total
        #   Laminar flow: (2*n_phi + 7) params total

        def model_function(xdata: jnp.ndarray, *params_tuple: float) -> jnp.ndarray:
            """Compute theoretical g2 model for NLSQ optimization with per-angle scaling.

            IMPORTANT: xdata contains indices into the flattened data array.
            This function MUST respect xdata size for curve_fit_large chunking.
            When curve_fit_large chunks the data, xdata will be a subset of indices.

            NLSQ will internally compute residuals as: (ydata - model) / sigma

            Parameters
            ----------
            xdata : jnp.ndarray
                Array of indices into the flattened g2 array. Full dataset:
                ``[0, 1, ..., n-1]``; chunked: ``[0, 1, ..., chunk_size-1]``
                (subset).
            *params_tuple : float
                Unpacked parameters (per-angle scaling only), with format
                ``[contrast_0, ..., contrast_{n_phi-1}, offset_0, ...,
                offset_{n_phi-1}, *physical]``.

            Returns
            -------
            jnp.ndarray
                Theoretical g2 values at the requested indices (size matches
                ``xdata``).
            """
            # Convert params tuple to array (stack avoids retracing vs asarray)
            params_array = jnp.stack(params_tuple)

            # Scaling-first canonical slice per resolved per-angle mode.
            if _mode == "constant":
                contrast = _fixed_c  # frozen (n_phi,)
                offset = _fixed_o  # frozen (n_phi,)
                physical_params = params_array  # physics-only vector
            elif _mode == "averaged":
                contrast = jnp.full(n_phi, params_array[0])  # broadcast head scalar
                offset = jnp.full(n_phi, params_array[1])
                physical_params = params_array[2:]
            else:  # individual
                contrast = params_array[:n_phi]
                offset = params_array[n_phi : 2 * n_phi]
                physical_params = params_array[2 * n_phi :]

            # Get requested data point indices
            # Use int64 to prevent overflow when n_phi * n_t1 * n_t2 > 2.147B.
            indices = jnp.asarray(xdata, dtype=jnp.int64)

            # CRITICAL FIX (Nov 11, 2025): Handle stratified vs non-stratified data
            if is_stratified:
                # STRATIFIED DATA PATH (per-point arrays)
                # Extract per-point values for requested indices
                phi_requested = phi[indices]  # Shape: (chunk_size,)
                t1_requested = t1[indices]  # Shape: (chunk_size,)
                t2_requested = t2[indices]  # Shape: (chunk_size,)

                # Map phi values to indices in phi_unique to get correct contrast/offset
                # Find which unique phi each requested phi corresponds to
                # Since phi values come from phi_unique, we can use searchsorted
                # CRITICAL: Keep all arrays in JAX (no np.asarray) for JIT compatibility
                # Note: clip removed - phi_requested is a subset of phi which was used to
                # build phi_unique, so all values are guaranteed to be in range (unlike
                # residual_jit.py, which takes externally-supplied phi/t1/t2 that can
                # drift off their grids and legitimately need a clip).
                # The clip was causing optimization to converge to wrong local minima:
                # an out-of-range index is a case that provably cannot occur here, but if
                # it ever did, jnp.clip's gather-VJP CLAMPS the gradient contribution onto
                # the boundary element instead of DROPPING it (JAX's default out-of-bounds
                # gather clamps the forward value the same way either way, but the two
                # differ under grad) -- so the clip is not a pure no-op, it is a behavior
                # change for an index range this call site should never see.
                phi_idx = jnp.searchsorted(phi_unique, phi_requested)  # Shape: (chunk_size,)

                # Select per-angle contrast and offset for each data point
                contrast_requested = contrast[phi_idx]  # Shape: (chunk_size,)
                offset_requested = offset[phi_idx]  # Shape: (chunk_size,)

                # Compute g2 per-point using vmap
                # Each point has its own (phi, t1, t2, contrast, offset)
                compute_g2_per_point = jax.vmap(
                    lambda phi_val, t1_val, t2_val, c_val, o_val: compute_g2_scaled(
                        params=physical_params,
                        t1=jnp.array([t1_val]),  # Single value as 1D array
                        t2=jnp.array([t2_val]),
                        phi=phi_val,
                        q=q,
                        L=L,
                        contrast=c_val,
                        offset=o_val,
                        dt=dt,
                    )[0, 0],  # Extract scalar from (1, 1) output
                    in_axes=(0, 0, 0, 0, 0),  # Vmap over all arrays
                )

                g2_theory = compute_g2_per_point(
                    phi_requested,
                    t1_requested,
                    t2_requested,
                    contrast_requested,
                    offset_requested,
                )  # Shape: (chunk_size,) or possibly (chunk_size, 1)

                # Ensure 1D output by squeezing any trailing dimensions
                g2_theory = jnp.squeeze(g2_theory)

                # Diagonal (t1 == t2) mask. The data diagonal is the zero-lag
                # self-correlation spike (loader-corrected by neighbor
                # interpolation on real data); the theory value there is
                # offset + contrast, which matches neither. The non-stratified
                # branch below applies apply_diagonal_correction to the theory
                # grid and the engine residual (strategies/residual_jit.py)
                # masks t1 == t2; this branch did neither and let lag-free
                # points distort the physics. Return the observed value at
                # those points so their residual is exactly zero. laminar_flow
                # does not count them as observations (count_residual_rows, which
                # must keep this mask's tolerance).
                # Tolerance rather than exact equality so the mask survives a
                # loader that rounds t1 and t2 independently.
                return jnp.where(
                    jnp.abs(t1_requested - t2_requested) <= 1e-6 * dt,
                    g2_obs[indices],
                    g2_theory,
                )

            # NON-STRATIFIED DATA PATH (grid-based computation)
            # Original grid-based logic for non-stratified data
            compute_g2_scaled_vmap = jax.vmap(
                lambda phi_val, contrast_val, offset_val: jnp.squeeze(
                    compute_g2_scaled(
                        params=physical_params,
                        t1=t1,  # 1D arrays
                        t2=t2,
                        phi=phi_val,  # Single phi value
                        q=q,
                        L=L,
                        contrast=contrast_val,  # Per-angle contrast
                        offset=offset_val,  # Per-angle offset
                        dt=dt,
                    ),
                    axis=0,  # Squeeze the phi dimension
                ),
                in_axes=(0, 0, 0),  # Vectorize over all three arrays
            )

            # Compute on grid for all unique angles
            g2_theory = compute_g2_scaled_vmap(phi_unique, contrast, offset)
            # Shape: (n_phi, n_t1, n_t2)

            # Apply diagonal correction
            from xpcsjax.core.jax_backend import apply_diagonal_correction

            apply_diagonal_vmap = jax.vmap(apply_diagonal_correction, in_axes=0)
            g2_theory = apply_diagonal_vmap(g2_theory)

            # Grid-based indexing for non-stratified data
            n_t1 = len(t1)
            n_t2 = len(t2)
            grid_size_per_angle = n_t1 * n_t2

            # Decompose flat indices into grid coordinates
            phi_idx = indices // grid_size_per_angle
            remaining = indices % grid_size_per_angle
            t1_idx = remaining // n_t2
            t2_idx = remaining % n_t2

            return g2_theory[phi_row_to_unique[phi_idx], t1_idx, t2_idx]

        return model_function

    def _update_best_parameters(
        self,
        params: np.ndarray,
        loss: float,
        batch_idx: int,
        logger: Any,
    ) -> None:
        """Update best parameters if current loss is better.

        Parameters
        ----------
        params : np.ndarray
            Current parameter values
        loss : float
            Current loss value
        batch_idx : int
            Current batch index
        logger : logging.Logger
            Logger instance for reporting
        """
        if params is None:
            return  # Cannot update without parameters
        if loss < self.best_loss:
            prev_best = self.best_loss
            self.best_params = params.copy()
            self.best_loss = loss
            self.best_batch_idx = batch_idx
            logger.info(
                f"New best loss: {loss:.6e} at batch {batch_idx} (improved from {prev_best:.6e})"
            )

    def _fit_with_hybrid_streaming_optimizer(
        self,
        residual_fn: Any,
        xdata: np.ndarray,
        ydata: np.ndarray,
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        logger: Any,
        nlsq_config: Any = None,
        loss: str = "linear",
        sigma: np.ndarray | None = None,
        residual_is_prediction: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Fit using NLSQ AdaptiveHybridStreamingOptimizer."""
        return fit_with_hybrid_streaming_optimizer(
            residual_fn=residual_fn,
            xdata=xdata,
            ydata=ydata,
            initial_params=initial_params,
            bounds=bounds,
            logger=logger,
            nlsq_config=nlsq_config,
            fast_mode=self.fast_mode,
            loss=loss,
            sigma=sigma,
            residual_is_prediction=residual_is_prediction,
        )

    def _create_stratified_chunks(
        self,
        stratified_data: Any,
        target_chunk_size: int = 100_000,
    ) -> Any:
        """Convert stratified flat arrays into chunks for StratifiedResidualFunction."""
        return create_stratified_chunks(stratified_data, target_chunk_size)

    def _fit_with_stratified_least_squares(
        self,
        stratified_data: Any,
        per_angle_scaling: bool,
        physical_param_names: list[str],
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        logger: Any,
        target_chunk_size: int = 100_000,
        anti_degeneracy_config: dict | None = None,
        nlsq_config_dict: dict | None = None,
        analysis_mode: AnalysisMode | None = None,
        resolved_physical: ResolvedPhysicalParameters | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Fit using NLSQ's least_squares() with stratified residual function."""
        return fit_with_stratified_least_squares(
            stratified_data=stratified_data,
            per_angle_scaling=per_angle_scaling,
            physical_param_names=physical_param_names,
            initial_params=initial_params,
            bounds=bounds,
            log=logger,
            target_chunk_size=target_chunk_size,
            anti_degeneracy_config=anti_degeneracy_config,
            nlsq_config_dict=nlsq_config_dict,
            analysis_mode=analysis_mode,
            resolved_physical=resolved_physical,
        )

    def _fit_with_stratified_hybrid_streaming(
        self,
        stratified_data: Any,
        per_angle_scaling: bool,
        physical_param_names: list[str],
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        logger: Any,
        hybrid_config: dict | None = None,
        anti_degeneracy_config: dict | None = None,
        resolved_physical: ResolvedPhysicalParameters | None = None,
        loss: str = "linear",
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Fit using NLSQ AdaptiveHybridStreamingOptimizer for large datasets."""
        return fit_with_stratified_hybrid_streaming(
            stratified_data=stratified_data,
            per_angle_scaling=per_angle_scaling,
            physical_param_names=physical_param_names,
            initial_params=initial_params,
            bounds=bounds,
            logger=logger,
            hybrid_config=hybrid_config,
            anti_degeneracy_config=anti_degeneracy_config,
            resolved_physical=resolved_physical,
            loss=loss,
        )

    def _create_fit_result(
        self,
        popt: np.ndarray,
        pcov: np.ndarray,
        residuals: np.ndarray,
        n_data: int,
        iterations: int,
        execution_time: float,
        convergence_status: str = "converged",
        convergence_reason: str | None = None,
        solver_status: int | None = None,
        recovery_actions: list[str] | None = None,
        streaming_diagnostics: dict[str, Any] | None = None,
        stratification_diagnostics: StratificationDiagnostics | None = None,
        diagnostics_payload: dict[str, Any] | None = None,
        n_params_effective: int | None = None,
        anti_degeneracy_info: dict[str, Any] | None = None,
        covariance_is_placeholder: bool = False,
        n_data_observed: int | None = None,
        dropped_chunks: list[str] | None = None,
    ) -> OptimizationResult:
        """Convert NLSQ output to OptimizationResult.

        Parameters
        ----------
        popt : np.ndarray
            Optimized parameters.
        pcov : np.ndarray
            Parameter covariance matrix.
        residuals : np.ndarray
            Final residuals.
        n_data : int
            Number of data points.
        iterations : int
            Optimization iterations.
        execution_time : float
            Execution time in seconds.
        convergence_status : str, default "converged"
            Convergence status string.
        recovery_actions : list of str, optional
            Recovery actions taken.
        streaming_diagnostics : dict, optional
            Enhanced diagnostics for streaming optimization (Task 5.4).
        stratification_diagnostics : StratificationDiagnostics, optional
            Diagnostics from angle-stratified chunking.
        diagnostics_payload : dict, optional
            Pre-assembled ``nlsq_diagnostics`` payload.
        n_params_effective : int, optional
            Effective parameter count for reduced-chi-squared (used when the
            compressed optimizer vector has fewer entries than the model DOF).
        anti_degeneracy_info : dict, optional
            Anti-degeneracy activation/diagnostics block.
        n_data_observed : int, optional
            Number of observed rows. When given, reduced chi-squared counts
            these instead of ``n_data``, and a fit with no observed degrees of
            freedom reports ``NaN``, quality ``"unknown"`` and a placeholder
            covariance.
        dropped_chunks : list of str, optional
            NLSQ's reports of chunks it left out of the fit. Any report makes the
            result ``"partial"`` (a ``"failed"`` one stays ``"failed"``), with
            quality ``"unknown"``, a placeholder covariance and a note in
            ``recovery_actions``.

        Returns
        -------
        OptimizationResult
            Complete result dataclass.
        """
        # Convert to numpy arrays
        popt = np.asarray(popt)
        residuals = np.asarray(residuals)

        # Use n_params_effective when provided — in averaged mode the compressed
        # optimizer vector (e.g. 9 params) has fewer entries than the true model DOF
        # (e.g. 2*n_phi + n_physical = 53). Using len(popt) would underestimate the
        # true DOF, producing an artificially low reduced chi-squared and a falsely
        # optimistic quality_flag ("good" when the fit is "marginal" or "poor").
        n_params = n_params_effective if n_params_effective is not None else len(popt)
        degrees_of_freedom = (n_data if n_data_observed is None else n_data_observed) - n_params
        no_observed_dof = n_data_observed is not None and degrees_of_freedom <= 0
        covariance_is_placeholder = (
            covariance_is_placeholder or no_observed_dof or bool(dropped_chunks)
        )

        # Covariance / uncertainties under the shared rule (see
        # _uncertainties_from_pcov): a strategy-flagged placeholder is all-NaN
        # and is recorded in nlsq_diagnostics below; otherwise sqrt(diag)
        # with NaN for non-finite / negative variances and no floor.
        pcov, uncertainties = _uncertainties_from_pcov(
            pcov, len(popt), is_placeholder=covariance_is_placeholder
        )

        # Compute chi-squared
        chi_squared = float(np.sum(residuals**2))

        # Compute reduced chi-squared.
        if degrees_of_freedom > 0:
            reduced_chi_squared = chi_squared / degrees_of_freedom
        else:
            reduced_chi_squared = np.nan if no_observed_dof else np.inf

        # R2 (status-grading parity with heterodyne_result_builder): a trust-region
        # solve that exhausts SciPy's ``max_nfev`` (status 0) reports
        # ``success=False`` even when it landed on a usable point — common on
        # near-degenerate problems where ``gtol`` is never certified (C044: reduced
        # chi^2 ~= 0.68 yet status was FAILED). When a budget-exhausted solve still
        # produced a finite reduced chi^2, report ``max_iter`` (honest: not
        # certified-converged, but graded on its real chi^2) instead of a blanket
        # ``failed``. Numerics-safe: only the status label changes. Callers that do
        # not thread a reason/status keep the previous converged/failed behavior.
        if convergence_status == "failed" and np.isfinite(reduced_chi_squared):
            _hit_max_nfev = solver_status == 0 or (
                convergence_reason is not None
                and "maximum number of function evaluations" in convergence_reason.lower()
            )
            if _hit_max_nfev:
                convergence_status = "max_iter"

        if dropped_chunks:
            get_logger(__name__).warning(
                "NLSQ left chunks out of the fit; reporting it as not converged "
                "with unknown uncertainties."
            )
            if convergence_status != "failed":
                convergence_status = "partial"
            recovery_actions = [
                *(recovery_actions or []),
                *(f"{DROPPED_CHUNKS_NOTE}: {message}" for message in dropped_chunks),
            ]

        # Get device information
        devices = jax.devices()
        device_info = {
            "platform": devices[0].platform,
            "device": str(devices[0]),
            "device_kind": devices[0].device_kind,
            "n_devices": len(devices),
        }

        # Determine quality flag based on reduced chi-squared
        from xpcsjax.optimization.nlsq.results import (
            quality_flag_from_reduced_chi2,
        )

        quality_flag = (
            "unknown"
            if no_observed_dof or dropped_chunks
            else quality_flag_from_reduced_chi2(reduced_chi_squared)
        )

        # Build enhanced streaming diagnostics.
        enhanced_streaming_diagnostics = None
        if streaming_diagnostics is not None:
            enhanced_streaming_diagnostics = streaming_diagnostics.copy()

        # Create result
        result = OptimizationResult(
            parameters=popt,
            uncertainties=uncertainties,
            covariance=pcov,
            chi_squared=chi_squared,
            reduced_chi_squared=reduced_chi_squared,
            convergence_status=convergence_status,
            iterations=iterations,
            execution_time=execution_time,
            device_info=device_info,
            recovery_actions=recovery_actions or [],
            quality_flag=quality_flag,
            streaming_diagnostics=enhanced_streaming_diagnostics,  # Task 5.4
            stratification_diagnostics=stratification_diagnostics,  # Stratification diagnostics
            nlsq_diagnostics=diagnostics_payload,
        )

        # Anti-degeneracy: emit the SYMMETRIC top-level activation key set so
        # non-in-memory laminar paths mirror the in-memory / heterodyne contract.
        # Presence-based and honest (see ``_laminar_anti_degeneracy_block``):
        # streaming reports active L2/L3/L5 from info['anti_degeneracy'];
        # stratified-LS / sequential / out-of-core report inactive markers.
        # The in-memory path passes ``anti_degeneracy_info=None`` here (markers),
        # then overwrites with its own authoritative block in _post_process_results
        # — both are idempotent markers, so the values are identical. Strictly
        # diagnostic — never mutates popt/pcov/chi2.
        ad_block = _laminar_anti_degeneracy_block(anti_degeneracy_info)
        existing = getattr(result, "nlsq_diagnostics", None)
        if not isinstance(existing, dict):
            existing = {}
        existing.update(ad_block)
        existing["covariance_is_placeholder"] = bool(covariance_is_placeholder)
        result.nlsq_diagnostics = existing

        return result
