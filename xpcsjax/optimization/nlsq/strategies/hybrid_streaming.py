"""Hybrid streaming optimization strategy for NLSQ optimization.

Extracted from wrapper.py to reduce file size and improve maintainability.

This module provides:
- Hybrid streaming optimizer (L-BFGS warmup + Gauss-Newton refinement)
- Stratified hybrid streaming with anti-degeneracy defense
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from xpcsjax.optimization.exceptions import NLSQOptimizationError, NLSQTimeAxisError
from xpcsjax.optimization.nlsq.adaptive_regularization import (
    AdaptiveRegularizationConfig,
)
from xpcsjax.optimization.nlsq.config import HybridRecoveryConfig
from xpcsjax.optimization.nlsq.covariance import finalize_covariance, hessian_covariance
from xpcsjax.optimization.nlsq.data_prep import observed_sigma_mask
from xpcsjax.optimization.nlsq.gradient_monitor import (
    build_gradient_collapse_callback,
    gradient_monitor_diagnostics,
)
from xpcsjax.optimization.nlsq.hierarchical import (
    HierarchicalOptimizer,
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
from xpcsjax.optimization.nlsq.parameter_utils import (
    classify_parameter_status as _classify_parameter_status,
)
from xpcsjax.optimization.nlsq.parameter_utils import (
    compute_quantile_per_angle_scaling as _compute_quantile_per_angle_scaling,
)
from xpcsjax.optimization.nlsq.robust_loss import (
    robust_cost,
    robust_streaming_model,
    streaming_fit_failure,
    with_row_ids,
)
from xpcsjax.optimization.nlsq.shear_weighting import (
    ShearSensitivityWeighting,
)
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened
from xpcsjax.optimization.nlsq.strategies.hybrid_streaming_chunked import ChunkedObjective
from xpcsjax.optimization.nlsq.strategies.hybrid_streaming_layers import (
    apply_master_switch,
    configure_streaming_layers,
    l3_is_enabled,
)
from xpcsjax.optimization.nlsq.strategies.hybrid_streaming_transforms import (
    forward_transform_per_angle_params,
    inverse_transform_per_angle_params,
)
from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)


def _install_warmup_shear_weights(optimizer: Any, warmup_model: Callable[..., Any]) -> None:
    """Make ``optimizer`` warm up on ``warmup_model``, the loss-transformed weighted residual.

    nlsq builds its warm-up loss from the model every phase shares; here only that loss gets
    ``warmup_model`` (``rho(w * r**2)``), so the Gauss-Newton phase keeps the unweighted one.
    The ``NormalizedModelWrapper`` / ``build_warmup_loss`` pair is what
    ``AdaptiveHybridStreamingOptimizer._create_warmup_loss_fn`` builds, with weights off.
    shortcut: mirrors that private method (nlsq>=0.8.2), upgrade if nlsq exposes a warm-up model.
    """
    from nlsq.precision.parameter_normalizer import NormalizedModelWrapper
    from nlsq.streaming.phases.warmup import build_warmup_loss

    def create_warmup_loss_fn() -> Callable[..., Any]:
        cfg = optimizer.config
        scales, offsets = optimizer.normalizer.scales, optimizer.normalizer.offsets
        return build_warmup_loss(
            NormalizedModelWrapper(model_fn=warmup_model, normalizer=optimizer.normalizer),
            denormalize=lambda p: p * scales + offsets,
            var_reg_enabled=cfg.enable_group_variance_regularization,
            var_lambda=cfg.group_variance_lambda,
            var_indices=cfg.group_variance_indices,
            weights=None,
        )

    optimizer._create_warmup_loss_fn = create_warmup_loss_fn


# Try importing AdaptiveHybridStreamingOptimizer
try:
    from nlsq import AdaptiveHybridStreamingOptimizer, HybridStreamingConfig

    HYBRID_STREAMING_AVAILABLE = True
except ImportError:
    HYBRID_STREAMING_AVAILABLE = False
    AdaptiveHybridStreamingOptimizer = None
    HybridStreamingConfig = None


_sigma_weighted_residuals = whitened.sigma_weighted_residuals  # layer 2: data term and covariance


def fit_with_hybrid_streaming_optimizer(
    residual_fn: Any,
    xdata: np.ndarray,
    ydata: np.ndarray,
    initial_params: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    logger: Any,
    nlsq_config: Any = None,
    fast_mode: bool = False,
    loss: str = "linear",
    sigma: np.ndarray | None = None,
    residual_is_prediction: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit using NLSQ AdaptiveHybridStreamingOptimizer for large datasets.

    A non-linear ``loss`` is applied by wrapping the model (``robust_streaming_model``): the
    solve minimizes ``sum(rho(r**2))`` and the covariance is the one nlsq reports for that loss,
    computed from the raw residual (``whitened.data_covariance``). ``linear`` is unchanged.

    ``residual_is_prediction`` says ``residual_fn`` is a model ``f(x, *p) -> y`` rather than the
    residual this function otherwise reads it as (it has no effect on a ``jax_residual`` callable);
    with it the residual is ``(y - f) / sigma`` (``sigma`` ``None``: unweighted). Callers pass it
    only under a robust loss: ``linear`` keeps reading the callable as a residual.

    This method uses NLSQ's four-phase hybrid optimizer to fix three key issues:
    1. Shear-term weak gradients (scale imbalance) - via parameter normalization
    2. Slow convergence - via L-BFGS warmup + Gauss-Newton refinement
    3. Crude covariance - via exact J^T J accumulation + covariance transform

    Four Phases:
    - Phase 0: Parameter normalization setup (bounds-based)
    - Phase 1: L-BFGS warmup with adaptive switching
    - Phase 2: Streaming Gauss-Newton with exact J^T J accumulation
    - Phase 3: Denormalization and covariance transform

    Parameters
    ----------
    residual_fn : callable
        Residual function (StratifiedResidualFunction or similar)
    xdata : np.ndarray
        Independent variable data (flattened)
    ydata : np.ndarray
        Dependent variable data (flattened)
    initial_params : np.ndarray
        Initial parameter guess
    bounds : tuple of np.ndarray or None
        Parameter bounds (lower, upper)
    logger : logging.Logger
        Logger instance
    nlsq_config : NLSQConfig, optional
        NLSQ configuration with hybrid streaming settings

    Returns
    -------
    popt : np.ndarray
        Optimized parameters
    pcov : np.ndarray
        Covariance matrix (properly transformed to original space)
    info : dict
        Optimization information including phase diagnostics

    Raises
    ------
    RuntimeError
        If AdaptiveHybridStreamingOptimizer is not available
    NLSQOptimizationError
        If optimization fails
    """
    if not HYBRID_STREAMING_AVAILABLE:
        raise RuntimeError(
            "AdaptiveHybridStreamingOptimizer not available. "
            "Please upgrade NLSQ: pip install --upgrade nlsq"
        )

    logger.info("Initializing NLSQ AdaptiveHybridStreamingOptimizer...")
    logger.info("Fixes: 1) Shear-term gradients, 2) Convergence, 3) Covariance")

    # Create HybridStreamingConfig from NLSQConfig with 4-layer defense
    if nlsq_config is not None:
        config = HybridStreamingConfig(
            normalize=nlsq_config.hybrid_normalize,
            normalization_strategy=nlsq_config.hybrid_normalization_strategy,
            warmup_iterations=nlsq_config.hybrid_warmup_iterations,
            max_warmup_iterations=nlsq_config.hybrid_max_warmup_iterations,
            warmup_learning_rate=nlsq_config.hybrid_warmup_learning_rate,
            gauss_newton_max_iterations=nlsq_config.hybrid_gauss_newton_max_iterations,
            gauss_newton_tol=nlsq_config.hybrid_gauss_newton_tol,
            chunk_size=nlsq_config.hybrid_chunk_size,
            trust_region_initial=nlsq_config.hybrid_trust_region_initial,
            regularization_factor=nlsq_config.hybrid_regularization_factor,
            enable_checkpoints=nlsq_config.hybrid_enable_checkpoints,
            checkpoint_frequency=nlsq_config.hybrid_checkpoint_frequency,
            validate_numerics=nlsq_config.hybrid_validate_numerics,
            # 4-Layer Defense Strategy
            enable_warm_start_detection=nlsq_config.hybrid_enable_warm_start_detection,
            warm_start_threshold=nlsq_config.hybrid_warm_start_threshold,
            enable_adaptive_warmup_lr=nlsq_config.hybrid_enable_adaptive_warmup_lr,
            enable_cost_guard=nlsq_config.hybrid_enable_cost_guard,
            cost_increase_tolerance=nlsq_config.hybrid_cost_increase_tolerance,
            enable_step_clipping=nlsq_config.hybrid_enable_step_clipping,
            max_warmup_step_size=nlsq_config.hybrid_max_warmup_step_size,
        )
    else:
        # Use NLSQ defaults with 4-layer defense enabled
        config = HybridStreamingConfig(
            normalize=True,
            normalization_strategy="auto",
            warmup_iterations=200,
            max_warmup_iterations=500,
            gauss_newton_max_iterations=100,
            gauss_newton_tol=1e-8,
            chunk_size=10000,
            # 4-Layer Defense enabled by default
            enable_warm_start_detection=True,
            warm_start_threshold=0.01,
            enable_adaptive_warmup_lr=True,
            enable_cost_guard=True,
            cost_increase_tolerance=0.05,
            enable_step_clipping=True,
            max_warmup_step_size=0.1,
        )

    logger.info(f"  Normalization: {config.normalization_strategy}")
    logger.info(f"  Warmup iterations: {config.warmup_iterations}")
    logger.info(f"  Gauss-Newton max: {config.gauss_newton_max_iterations}")
    logger.info(f"  Chunk size: {config.chunk_size}")

    # Initialize optimizer
    optimizer = AdaptiveHybridStreamingOptimizer(config)

    # Create model function from residual function
    # The hybrid optimizer expects: func(x, *params) -> predictions
    # Our residual function computes: residuals = y - predictions
    # We need: predictions = y - residuals
    # The optimizer hands ``func`` one chunk of the streamed ``x`` at a time, so the
    # stream carries integer row ids and each call gathers its own rows (same
    # pattern as ``StreamingExecutor`` in executors.py).
    if (
        loss != "linear"
        and residual_is_prediction
        and sigma is not None
        and not hasattr(residual_fn, "jax_residual")
    ):
        # A +inf-sigma row has a zero residual (it is not an observation) but would still feed the
        # backend's ``var(y)`` start normalization: compact target, source and sigma by one mask.
        observed = np.isfinite(sigma)
        if not observed.any():
            # Every residual is zero for every parameter vector: a zero SSR would read as a perfect
            # fit. Report the failure instead of solving.
            _reason = "no observations: every row has a non-finite sigma"
            logger.warning("%s; not reporting convergence.", _reason)
            _start = np.asarray(initial_params, dtype=np.float64)
            return (
                _start,
                np.full((_start.size, _start.size), np.nan),
                {
                    "success": False,
                    "failure_reason": _reason,
                    "message": _reason,
                    "covariance_is_placeholder": True,
                    "hybrid_streaming_diagnostics": {},
                },
            )
        if not observed.all():
            xdata, ydata, sigma = xdata[observed], ydata[observed], sigma[observed]
    x_full = jnp.asarray(xdata)
    y_full = jnp.asarray(ydata)
    row_ids = np.arange(int(np.shape(ydata)[0]), dtype=np.float64)

    if hasattr(residual_fn, "jax_residual"):
        # Stratified residual function

        def model_fn(ids: Any, *params: float) -> Any:
            rows = jnp.asarray(ids).astype(jnp.result_type(int))
            residuals = residual_fn.jax_residual(jnp.asarray(params))
            return y_full[rows] - jnp.asarray(residuals)[rows]

    else:
        # Standard residual function

        sigma_full = None if sigma is None else jnp.asarray(sigma, dtype=y_full.dtype)

        def model_fn(ids: Any, *params: float) -> Any:
            rows = jnp.asarray(ids).astype(jnp.result_type(int))
            if not residual_is_prediction:
                return y_full[rows] - residual_fn(x_full[rows], *params)
            prediction = residual_fn(x_full[rows], *params)
            if sigma_full is None:
                return prediction
            return y_full[rows] - (y_full[rows] - prediction) / sigma_full[rows]

    # The solver sees the transformed model; the covariance below uses the raw one.
    solve_fn = robust_streaming_model(model_fn, y_full, loss)

    # T029/T030: progressive-recovery retry. On failure, retry up to
    # ``max_retries`` times with a more conservative config (increased
    # regularization, smaller trust region) before giving up
    # and raising to trigger the caller's fallback to basic streaming.
    #
    # ``get_retry_settings(attempt)`` returns multipliers relative to the
    # ORIGINAL config (e.g. attempt=2 -> trust_decay**2), so each retry must be
    # applied fresh from the snapshotted base values below — not accumulated
    # in place onto the already-adjusted config from the previous attempt
    # (that would compound quadratically: base**(1+2+...+attempt)).
    recovery_config = HybridRecoveryConfig()
    recoverable_errors = (ValueError, RuntimeError, TypeError, AttributeError, OSError, MemoryError)
    base_regularization_factor = config.regularization_factor
    base_trust_region_initial = config.trust_region_initial
    attempt_errors: list[str] = []

    for attempt in range(recovery_config.max_retries + 1):
        if attempt > 0:
            settings = recovery_config.get_retry_settings(attempt)
            config.regularization_factor = (
                base_regularization_factor * settings["lambda_multiplier"]
            )
            config.trust_region_initial = base_trust_region_initial * settings["trust_multiplier"]
            if recovery_config.log_retries:
                logger.warning(
                    f"Retrying hybrid streaming optimizer "
                    f"(attempt {attempt}/{recovery_config.max_retries}): "
                    f"lambda×{settings['lambda_multiplier']:.3g}, "
                    f"trust×{settings['trust_multiplier']:.3g}"
                )
            optimizer = AdaptiveHybridStreamingOptimizer(config)

        # Only the optimizer call itself is retried. Result extraction / info
        # assembly below is deliberately OUTSIDE this try block: a bug there
        # (e.g. a malformed ``result`` dict) must fail fast on attempt 0, not
        # get blamed on the optimizer and silently re-run up to 3 more times
        # against a large dataset.
        try:
            result = optimizer.fit(
                data_source=(row_ids, ydata),
                func=solve_fn,
                p0=initial_params,
                bounds=bounds,
                sigma=None,  # TODO: Add sigma support if needed
                verbose=1 if not fast_mode else 0,
            )
        except recoverable_errors as e:
            attempt_errors.append(f"attempt {attempt}: {type(e).__name__}: {e}")
            if attempt < recovery_config.max_retries:
                logger.warning(f"AdaptiveHybridStreamingOptimizer attempt {attempt} failed: {e}")
                continue

            # T031: Log detailed warning explaining failure and lost capabilities
            logger.error(f"AdaptiveHybridStreamingOptimizer failed: {e}")
            logger.warning(
                "=" * 60 + "\n"
                "HYBRID OPTIMIZER FAILURE - Falling back to basic streaming\n"
                "=" * 60 + "\n"
                f"The AdaptiveHybridStreamingOptimizer failed after "
                f"{recovery_config.max_retries + 1} attempts.\n"
                "\n"
                "Capabilities lost with fallback:\n"
                "  - Parameter normalization (gradient equalization)\n"
                "  - L-BFGS warmup + Gauss-Newton hybrid convergence\n"
                "  - Exact J^T J covariance accumulation\n"
                "\n"
                "Fallback uses basic streaming optimizer which may:\n"
                "  - Converge slower (1000+ vs ~110 iterations)\n"
                "  - Miss shear parameters (imbalanced gradients)\n"
                "  - Produce less accurate uncertainties\n"
                "\n"
                f"Error details: {type(e).__name__}: {str(e)}\n"
                "=" * 60
            )
            if isinstance(e, NLSQOptimizationError):
                raise
            raise NLSQOptimizationError(
                f"AdaptiveHybridStreamingOptimizer failed: {str(e)}",
                error_context={
                    "original_error": type(e).__name__,
                    "attempt_errors": attempt_errors,
                },
            ) from e

        # Extract results
        _kept_start = False
        if loss != "linear" and np.all(np.isfinite(np.asarray(result["x"], dtype=np.float64))):
            # The backend's success flag does not see the configured loss: a vector costing more
            # than the start is replaced by the start (a non-finite one keeps its own reason).
            result = dict(result)
            _kept_start = whitened.keep_start_if_costlier(
                result,
                initial_params,
                bounds,
                lambda q: whitened.weighted_cost(
                    model_fn,
                    row_ids,
                    np.asarray(ydata, dtype=np.float64),
                    q,
                    chunk_size=int(config.chunk_size),
                    loss=loss,
                ),
            )
        popt = np.asarray(result["x"])
        _raw = result.get("pcov")
        if loss != "linear":
            # nlsq's pcov belongs to the transformed model's Jacobian: recompute it from the raw
            # residual (the covariance nlsq reports for this loss); NaN + flag when unknown.
            _raw, _ = whitened.data_covariance(
                model_fn,
                row_ids,
                np.asarray(ydata, dtype=np.float64),
                popt,
                n_params_effective=len(popt),
                chunk_size=int(config.chunk_size),
                loss=loss,
            )
        pcov, perr, _ph = finalize_covariance(
            None if _raw is None else np.asarray(_raw, dtype=np.float64), len(popt)
        )
        # A bounded loss keeps the cost finite where the sum of squares overflows; nlsq's own
        # success flag says nothing about that.
        _failure = (
            None
            if loss == "linear"
            else streaming_fit_failure(
                model_fn,
                row_ids,
                np.asarray(ydata, dtype=np.float64),
                popt,
                chunk_size=int(config.chunk_size),
                loss=loss,
            )
        )

        # Build info dict with phase diagnostics
        info = {
            "success": result.get("success", False),
            "message": result.get("message", "Hybrid optimization completed"),
            "hybrid_streaming_diagnostics": result.get("streaming_diagnostics", {}),
            "perr": perr,
            "covariance_is_placeholder": bool(_ph),
            # the solver's final cost describes the discarded iterate when the start was kept
            "sigma_sq": None
            if _kept_start
            else result.get("streaming_diagnostics", {})
            .get("gauss_newton_diagnostics", {})
            .get("final_cost"),
            "phase_timings": result.get("streaming_diagnostics", {}).get("phase_timings", {}),
        }
        if _kept_start:
            _failure = _failure or result["failure_reason"]
        if _failure is not None:
            info["success"] = False
            info["failure_reason"] = _failure
        if attempt > 0:
            info["recovery_attempt"] = attempt

        logger.info("Hybrid streaming optimization completed successfully")
        phase_timings = info.get("phase_timings", {})
        if phase_timings:
            logger.info(
                f"  Phase 0 (normalization): {phase_timings.get('phase0_normalization', 0):.3f}s"
            )
            logger.info(f"  Phase 1 (L-BFGS warmup): {phase_timings.get('phase1_warmup', 0):.3f}s")
            logger.info(
                f"  Phase 2 (Gauss-Newton): {phase_timings.get('phase2_gauss_newton', 0):.3f}s"
            )
            logger.info(f"  Phase 3 (covariance): {phase_timings.get('phase3_finalize', 0):.3f}s")

        return popt, pcov, info

    # Unreachable: recovery_config.max_retries >= 0 guarantees the loop runs at
    # least once, and every iteration either returns or raises. This satisfies
    # mypy's return-flow analysis, which (unlike pyright) can't prove that.
    raise AssertionError(
        "unreachable: fit_with_hybrid_streaming_optimizer loop exited without return/raise"
    )


def _resolve_streaming_per_angle_mode(
    per_angle_mode: str,
    n_phi: int,
    constant_scaling_threshold: int,
    *,
    is_laminar_flow: bool,
) -> str:
    """Resolve the streaming per-angle mode, enforcing the static-mode pin.

    Wraps the shared :func:`resolve_per_angle_mode` seam and then applies the
    "static keeps individual" invariant. Static modes have no flow direction, so
    the laminar ``auto -> averaged`` scaling compression is a no-op for them; on
    every other fit path (standard wrapper Step 6.5; CMA-ES + stratified-LS,
    which gate the ``AntiDegeneracyController`` to laminar_flow / two_component)
    a static fit is pinned to the dense ``individual`` layout (n_physics +
    2*n_phi). The "static unification" that would let static honor
    ``auto`` / ``averaged`` / ``constant`` is deferred (spec §9). Enforcing the
    pin here keeps a static fit's optimized parameter count — and therefore its
    DOF / reduced-chi2 / uncertainties — the same regardless of whether the
    dataset happened to cross the streaming threshold. Only homodyne modes reach the
    streaming function, and ``is_laminar_flow`` is False for both static_isotropic
    and static_anisotropic, so this targets static exactly. Laminar_flow is
    unaffected and still honors the full resolver.
    """
    from xpcsjax.optimization.nlsq.per_angle_mode import (
        resolve_per_angle_mode_static_pinned,
    )

    # Delegate to the shared single-source-of-truth pin so the streaming fit and
    # the large-data DOF computations in NLSQWrapper enforce the same invariant.
    return resolve_per_angle_mode_static_pinned(
        per_angle_mode, n_phi, constant_scaling_threshold, is_laminar_flow=is_laminar_flow
    )


def _bin_to_grid(
    values: np.ndarray, grid: np.ndarray, axis_name: str, *, logger: Any = logger
) -> np.ndarray:
    """Bin values onto a grid via searchsorted, warning on out-of-grid points.

    An unguarded clip silently routes data lying outside the fitted grid to
    the boundary bin, mis-associating it with the wrong (phi, t1, t2) cell --
    a data-integrity violation. We clip (to stay in-bounds) but surface how
    many points were affected so misaligned data/config is not silent.

    Callers pass their injected ``logger`` so out-of-grid warnings carry the
    caller's logger name; mirrors the heterodyne twin in
    ``heterodyne_hybrid_streaming.py``.
    """
    raw = np.searchsorted(grid, values)
    n_oob = int(np.sum(raw >= len(grid)))
    # Below-grid points snap to bin 0 just like a legitimate grid[0] value,
    # so raw alone cannot surface them -- count them explicitly (mirrors
    # the heterodyne twin in heterodyne_hybrid_streaming.py).
    n_low = int(np.sum(np.asarray(values) < grid[0]))
    if n_oob > 0 or n_low > 0:
        logger.warning(
            "%d data point(s) lie above and %d below the %s grid; clipped to "
            "the boundary bin. Check data/config grid alignment.",
            n_oob,
            n_low,
            axis_name,
        )
    return np.clip(raw, 0, len(grid) - 1)


def _unique_streaming_axes(stratified_data: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sorted unique ``(phi, t1, t2)`` axes as float64 arrays.

    Chunked data is reduced with one rolling ``np.union1d`` per coordinate, so only the
    accumulated axis plus the current chunk's temporary are alive: memory does not grow with
    repeated chunks. Flat data takes one ``np.unique`` per coordinate. Floating outputs are cast to
    float64 after the reduction (small arrays), matching the old ``tolist()``/``set`` round trip
    that promoted float32 inputs.
    """
    names = (("phi", "phi_flat"), ("t1", "t1_flat"), ("t2", "t2_flat"))
    chunks = getattr(stratified_data, "chunks", None)
    axes: list[np.ndarray] = []
    for chunk_name, flat_name in names:
        if chunks is not None and len(chunks) > 0:
            axis = np.unique(np.asarray(getattr(chunks[0], chunk_name)))
            for chunk in chunks[1:]:
                axis = np.union1d(axis, getattr(chunk, chunk_name))
        else:
            axis = np.unique(np.asarray(getattr(stratified_data, flat_name)))
        axes.append(axis.astype(np.float64) if np.issubdtype(axis.dtype, np.floating) else axis)
    return axes[0], axes[1], axes[2]


def _find_bound_stuck_params(
    popt: np.ndarray,
    pcov: np.ndarray,
    lower_bounds: Any,
    upper_bounds: Any,
    n_phi: int,
) -> list[tuple[str, str, float, float]]:
    """Return laminar-flow physical parameters at a bound with zero uncertainty.

    A NaN (placeholder) variance means "uncertainty unknown", not "exactly
    zero", so it never qualifies; NaN propagates through ``sqrt``/``clip`` and
    fails the ``< 1e-15`` test.
    """
    perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    param_statuses = _classify_parameter_status(popt, lower_bounds, upper_bounds, atol=1e-6)

    # Layout: [n_phi contrasts] + [n_phi offsets] + [7 physical params]
    physical_param_names_local = [
        "D0",
        "alpha",
        "D_offset",
        "gamma_dot_t0",
        "beta",
        "gamma_dot_t_offset",
        "phi0",
    ]

    found: list[tuple[str, str, float, float]] = []
    for i, idx in enumerate(range(2 * n_phi, len(popt))):
        if idx < len(param_statuses):
            status = param_statuses[idx]
            uncertainty = perr[idx] if idx < len(perr) else 0.0
            if (
                status != "active"
                and uncertainty < 1e-15
                and lower_bounds[idx] != upper_bounds[idx]  # held there on purpose
            ):
                param_name = (
                    physical_param_names_local[i]
                    if i < len(physical_param_names_local)
                    else f"param[{idx}]"
                )
                found.append((param_name, status, popt[idx], uncertainty))
    return found


def fit_with_stratified_hybrid_streaming(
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
    """Fit using NLSQ AdaptiveHybridStreamingOptimizer for large datasets.

    A non-linear ``loss`` makes the plain (non-layer-2) solve minimize ``sum(rho(r**2))`` on
    the whitened residual: the solver's model is wrapped by ``robust_streaming_model``, which
    finds each streamed row's target through a trailing row-id column (``with_row_ids``); the
    start/end guard compares costs and the covariance is the one nlsq reports for the loss,
    computed from the raw residual. nlsq's residual weighting stays warm-up only. The layer-2
    branch minimizes ``sum(rho(w * r**2))`` (``w`` the shear weight, ``r`` the sigma-weighted
    residual), its penalty sees that cost, and its covariance is the reweighted Gauss-Newton one
    over the observed rows (all NaN with ``covariance_is_placeholder`` when unusable). ``linear``
    is unchanged.

    This method implements the 4-phase hybrid optimization from NLSQ:
    - Phase 0: Parameter normalization setup (bounds-based)
    - Phase 1: L-BFGS warmup with adaptive switching
    - Phase 2: Streaming Gauss-Newton with exact J^T J accumulation
    - Phase 3: Denormalization and covariance transform

    With Anti-Degeneracy Defense System integration:
    - Layer 1: Per-Angle Reparameterization (reduces per-angle DoF)
    - Layer 2: Hierarchical Optimization (alternating stage fitting)
    - Layer 3: Adaptive CV-based Regularization (scales properly)
    - Layer 4: Gradient Collapse Detection (runtime monitoring)

    Key improvements over basic StreamingOptimizer:
    1. Shear-term weak gradients: Fixed via parameter normalization
    2. Slow convergence: Fixed via L-BFGS warmup + Gauss-Newton refinement
    3. Crude covariance: Fixed via exact J^T J accumulation
    4. Structural degeneracy: Fixed via anti-degeneracy defense layers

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
    logger : Any
        Logger instance.
    hybrid_config : dict, optional
        Hybrid-streaming config dict. Recognized keys include ``normalize``,
        ``normalization_strategy``, ``warmup_iterations``,
        ``max_warmup_iterations``, ``warmup_learning_rate``,
        ``gauss_newton_max_iterations``, ``gauss_newton_tol``, and
        ``chunk_size``.
    anti_degeneracy_config : dict, optional
        Anti-Degeneracy Defense config dict. Recognized keys include
        ``per_angle_mode`` (``"individual"``, ``"constant"``, or
        ``"auto"`` — **the default, including when this config is absent/None**;
        there is no "freeze when unconfigured" special case),
        ``constant_scaling_threshold``,
        ``hierarchical.enable``, ``regularization.mode``, ``regularization.lambda``,
        and ``gradient_monitoring.enable``.

    Returns
    -------
    popt : np.ndarray
        Optimized parameters (expanded to the per-angle layout).
    pcov : np.ndarray
        Parameter covariance matrix.
    info : dict
        Optimization information including an ``anti_degeneracy`` diagnostics
        block.

    Raises
    ------
    RuntimeError
        If ``AdaptiveHybridStreamingOptimizer`` is not available; on the
        whitened route (see Notes), also if a solver phase failed or the result
        is rejected (non-finite, or costlier than its start).
    NLSQTimeAxisError
        If the ``t1`` and ``t2`` columns hold different times, on every branch.
        It is not a ``ValueError``, so the wrapper does not fall back.
    ValueError
        If the data or configuration cannot be used, e.g. off the whitened route
        every point is on the diagonal, or on it two times lie within 1e-15 of
        each other or ``sigma`` does not fit the data grid.
    NLSQNoObservationsError
        On the whitened route, if no row is left to fit, whether through the
        diagonal or ``sigma``. It is not one of the errors the wrapper's
        fallback catches.

    Notes
    -----
    Layers L1-L4 (per-angle reparameterization, hierarchical optimization,
    adaptive CV regularization, gradient-collapse monitoring) gate on
    ``per_angle_scaling`` and fire for all analysis modes. L4 is strictly
    diagnostic (monitor-on vs monitor-off is bit-identical). L5 shear weighting
    is gated additionally on ``laminar_flow`` (shear present).

    ``laminar_flow`` with per-angle scaling in ``averaged`` or ``constant`` mode,
    and no custom ``group_variance_indices`` under L3, takes the whitened route:
    data and model are divided by sigma, no L5 weighting is applied, the result
    is checked against the start's cost, and ``info["whitened"]``,
    ``info["convergence_status"]`` and ``info["n_params_effective"]`` are set.
    L3 adds no penalty there and is reported inactive. L4 is fed by the solver
    callback and reported only if it observed something; a frozen scaling builds
    no monitor.
    """
    if not HYBRID_STREAMING_AVAILABLE:
        raise RuntimeError(
            "AdaptiveHybridStreamingOptimizer not available. "
            "Please upgrade NLSQ: pip install --upgrade nlsq"
        )

    # Every branch indexes t1 and t2 into one grid built from t1, so differing
    # time sets would move or drop rows. This comes before the configuration is
    # read: the route turns a ValueError into a stratified least-squares fit.
    phi_unique, t1_unique, t2_unique = _unique_streaming_axes(stratified_data)
    if not np.array_equal(t1_unique, t2_unique):
        raise NLSQTimeAxisError(
            "streaming needs one time axis for t1 and t2: they hold different times"
        )

    logger.info("Initializing NLSQ AdaptiveHybridStreamingOptimizer...")
    logger.info("Fixes: 1) Shear-term gradients, 2) Convergence, 3) Covariance")

    start_time = time.perf_counter()

    # Parse hybrid streaming configuration
    # Uses NLSQ defaults which include 4-layer defense strategy
    config_dict = hybrid_config or {}
    normalize = config_dict.get("normalize", True)
    normalization_strategy = config_dict.get("normalization_strategy", "auto")
    # Standard warmup iterations - NLSQ has 4-layer defense to prevent
    # divergence when starting from good parameters
    warmup_iterations = config_dict.get("warmup_iterations", 200)
    max_warmup_iterations = config_dict.get("max_warmup_iterations", 500)
    warmup_learning_rate = config_dict.get("warmup_learning_rate", 0.001)
    gauss_newton_max_iterations = config_dict.get("gauss_newton_max_iterations", 100)
    gauss_newton_tol = config_dict.get("gauss_newton_tol", 1e-8)
    chunk_size = config_dict.get("chunk_size", 10_000)
    trust_region_initial = config_dict.get("trust_region_initial", 1.0)
    regularization_factor = config_dict.get("regularization_factor", 1e-10)
    enable_checkpoints = config_dict.get("enable_checkpoints", True)
    checkpoint_frequency = config_dict.get("checkpoint_frequency", 100)
    validate_numerics = config_dict.get("validate_numerics", True)

    # Learning rate scheduling
    use_learning_rate_schedule = config_dict.get("use_learning_rate_schedule", False)
    lr_schedule_warmup_steps = config_dict.get("lr_schedule_warmup_steps", warmup_iterations)
    lr_schedule_decay_steps = config_dict.get(
        "lr_schedule_decay_steps", max_warmup_iterations - warmup_iterations
    )
    lr_schedule_end_value = config_dict.get("lr_schedule_end_value", 0.0001)

    # 4-Layer Defense Strategy
    # Prevents L-BFGS warmup from diverging when starting from good parameters
    # Layer 1: Warm Start Detection - skip warmup if already at good solution
    enable_warm_start_detection = config_dict.get("enable_warm_start_detection", True)
    warm_start_threshold = float(config_dict.get("warm_start_threshold", 0.01))
    # Layer 2: Adaptive Learning Rate - scale LR based on initial loss quality
    enable_adaptive_warmup_lr = config_dict.get("enable_adaptive_warmup_lr", True)
    # Layer 3: Cost-Increase Guard - abort if loss increases during warmup
    enable_cost_guard = config_dict.get("enable_cost_guard", True)
    cost_increase_tolerance = float(config_dict.get("cost_increase_tolerance", 0.05))
    # Layer 4: Step Clipping - limit max parameter change per L-BFGS iteration
    enable_step_clipping = config_dict.get("enable_step_clipping", True)
    max_warmup_step_size = float(config_dict.get("max_warmup_step_size", 0.1))

    # Group Variance Regularization
    # Prevents per-angle parameters from absorbing angle-dependent physical signals
    enable_group_variance_regularization = config_dict.get(
        "enable_group_variance_regularization", False
    )
    group_variance_lambda = float(config_dict.get("group_variance_lambda", 0.01))
    # group_variance_indices will be auto-computed if not provided
    group_variance_indices_raw = config_dict.get("group_variance_indices", None)

    # n_phi comes from the unique axes computed once above (no per-row Python lists)
    n_phi = len(phi_unique)

    # is_laminar_flow (shear present) gates ONLY Layer 5 (shear weighting) and the
    # shear-specific bounds/popt handling below. Layers 1-4 (per-angle reparam,
    # hierarchical, adaptive regularization, gradient monitoring) gate on
    # per_angle_scaling alone so they fire for ALL analysis modes, not just
    # laminar_flow.
    is_laminar_flow = "gamma_dot_t0" in physical_param_names

    # =====================================================================
    # Anti-Degeneracy Defense System Initialization
    # =====================================================================
    # CRITICAL FIX (Jan 2026): Define n_physical unconditionally FIRST
    # This variable is used by multiple conditional blocks (hierarchical,
    # gradient_monitor, shear_weighter). Previously it was only defined
    # inside conditional blocks, causing UnboundLocalError when those
    # conditions were false but shear_weighter tried to use it.
    n_physical = len(physical_param_names)

    # Fixed physical parameters reduce the count structures BUILT IN THIS
    # SECTION (HierarchicalOptimizer, the L4 gradient monitor) must use --
    # both are constructed here, well before the mode-transform-derived
    # `fit_initial_params` strip further down, but both must size themselves
    # to match the REDUCED vector `active_model_fn`/`loss_fn` will actually
    # see once wrapped. Computed early (count only, not the strip itself) so
    # every consumer in this section can use it uniformly.
    _phys_free_mask_early: np.ndarray | None = (
        resolved_physical.free_mask
        if resolved_physical is not None and not resolved_physical.free_mask.all()
        else None
    )
    n_physical_free = (
        int(_phys_free_mask_early.sum()) if _phys_free_mask_early is not None else n_physical
    )
    free_physical_names = (
        [
            name
            for name, free in zip(physical_param_names, _phys_free_mask_early, strict=True)
            if free
        ]
        if _phys_free_mask_early is not None
        else physical_param_names
    )

    # Parse anti-degeneracy configuration
    ad_config = apply_master_switch(anti_degeneracy_config or {}, logger)
    hierarchical_config = ad_config.get("hierarchical", {})
    regularization_config = ad_config.get("regularization", {})
    gradient_monitoring_config = ad_config.get("gradient_monitoring", {})

    # Layer 1: per-angle reparameterization (averaged/constant/individual).
    # Distinct semantics for auto vs explicit constant mode
    per_angle_mode = ad_config.get("per_angle_mode", "auto")
    constant_scaling_threshold = ad_config.get("constant_scaling_threshold", 3)

    # Determine actual per-angle mode through the single shared seam
    # (``resolve_per_angle_mode``), then apply the static-mode pin — see
    # ``_resolve_streaming_per_angle_mode``. Keeps this streaming path symmetric
    # with the standard wrapper path and the anti-degeneracy controller:
    #   - auto (n_phi >= threshold): "averaged" → OPTIMIZED averaged scaling
    #   - auto (n_phi <  threshold): "individual" → per-angle scaling OPTIMIZED
    #   - constant (explicit): "constant" → FIXED per-angle scaling
    #   - individual / averaged (explicit): pass-through resolved variant
    #   - STATIC (is_laminar_flow=False): always "individual" (auto/averaged/
    #     constant deferred, spec §9)
    # An explicit "averaged" token is accepted here exactly as on the standard
    # path; legacy/unknown tokens still raise via the resolver.
    per_angle_mode_actual = _resolve_streaming_per_angle_mode(
        per_angle_mode,
        n_phi,
        constant_scaling_threshold,
        is_laminar_flow=is_laminar_flow,
    )
    logger.debug(
        "ANTI-DEGENERACY: resolved per_angle_mode %r -> %r%s",
        per_angle_mode,
        per_angle_mode_actual,
        " (static pinned to individual; auto->averaged deferred, spec §9)"
        if not is_laminar_flow
        else "",
    )

    # NLSQ refuses sigma, so these fits divide data and model by it themselves.
    # Custom variance groups under L3 stay out: stratified LS has no such term.
    l3_on = enable_group_variance_regularization or (
        per_angle_scaling and l3_is_enabled(regularization_config)
    )
    whitened_route = (
        is_laminar_flow
        and per_angle_scaling
        and per_angle_mode_actual in ("averaged", "constant")
        and not (group_variance_indices_raw is not None and l3_on)
    )

    layer_setup = configure_streaming_layers(
        per_angle_mode_actual=per_angle_mode_actual,
        constant_scaling_threshold=constant_scaling_threshold,
        per_angle_scaling=per_angle_scaling,
        n_phi=n_phi,
        n_physical=n_physical,
        n_physical_free=n_physical_free,
        free_physical_names=free_physical_names,
        physical_param_names=physical_param_names,
        is_laminar_flow=is_laminar_flow,
        phi_unique=phi_unique,
        initial_params=initial_params,
        bounds=bounds,
        stratified_data=stratified_data,
        resolved_physical=resolved_physical,
        ad_config=ad_config,
        hierarchical_config=hierarchical_config,
        regularization_config=regularization_config,
        gradient_monitoring_config=gradient_monitoring_config,
        enable_group_variance_regularization=enable_group_variance_regularization,
        group_variance_lambda=group_variance_lambda,
        logger=logger,
        HierarchicalOptimizer=HierarchicalOptimizer,
        AdaptiveRegularizationConfig=AdaptiveRegularizationConfig,
        ShearSensitivityWeighting=ShearSensitivityWeighting,
        compute_quantile_per_angle_scaling=_compute_quantile_per_angle_scaling,
        whitened_route=whitened_route,
    )
    use_constant = layer_setup.use_constant
    use_averaged_scaling = layer_setup.use_averaged_scaling
    use_fixed_scaling = layer_setup.use_fixed_scaling
    fixed_contrast_per_angle = layer_setup.fixed_contrast_per_angle
    fixed_offset_per_angle = layer_setup.fixed_offset_per_angle
    fixed_contrast_jax = layer_setup.fixed_contrast_jax
    fixed_offset_jax = layer_setup.fixed_offset_jax
    averaged_contrast_init = layer_setup.averaged_contrast_init
    averaged_offset_init = layer_setup.averaged_offset_init
    hierarchical_optimizer = layer_setup.hierarchical_optimizer
    adaptive_regularizer = layer_setup.adaptive_regularizer
    gradient_monitor = layer_setup.gradient_monitor
    shear_weighter = layer_setup.shear_weighter
    _phi0_is_free_for_shear = layer_setup.phi0_is_free_for_shear
    enable_group_variance_regularization = layer_setup.enable_group_variance_regularization
    group_variance_lambda = layer_setup.group_variance_lambda
    anti_degeneracy_components = layer_setup.anti_degeneracy_components

    # Held scaling slots (equal bounds), per resolved per-angle mode:
    #   individual -> strip the slot from the solver vector (like a held physical slot);
    #   averaged   -> the shared pair is held only if every angle holds it at one value;
    #   constant   -> the frozen quantile value is overwritten (no vector change).
    # The layers that index the per-angle head (L2/L3/L4, group variance) are skipped while a
    # head slot is stripped: they would address the wrong entries of the reduced vector.
    _head_free_mask: np.ndarray | None = None  # over the head slots of the solver vector
    _head_values: np.ndarray | None = None
    _n_held_expanded = 0  # parameters of the expanded constrained model that are held
    _dense_hold = (
        held_dense_head(bounds, n_phi, n_physical, resolved_physical) if per_angle_scaling else None
    )
    if _dense_hold is not None:
        _held, _held_values = _dense_hold
        if use_fixed_scaling:
            assert fixed_contrast_per_angle is not None and fixed_offset_per_angle is not None
            fixed_contrast_per_angle = np.where(
                _held[:n_phi], _held_values[:n_phi], fixed_contrast_per_angle
            )
            fixed_offset_per_angle = np.where(
                _held[n_phi:], _held_values[n_phi:], fixed_offset_per_angle
            )
            fixed_contrast_jax = jnp.asarray(fixed_contrast_per_angle)
            fixed_offset_jax = jnp.asarray(fixed_offset_per_angle)
        elif use_constant:  # the shared [contrast, offset] pair
            _head_free_mask, _head_values = shared_head_hold(_held, _held_values, n_phi)
            _head_values = np.where(_head_free_mask, 0.0, _head_values)
            _n_held_expanded = n_phi * int((~_head_free_mask).sum())
        else:
            _head_free_mask, _head_values = ~_held, _held_values
            _n_held_expanded = int(_held.sum())
    if _head_free_mask is not None and _head_free_mask.all():
        _head_free_mask = _head_values = None
    if _head_free_mask is not None:
        hierarchical_optimizer = adaptive_regularizer = gradient_monitor = None
        enable_group_variance_regularization = False
        logger.info(
            f"{int((~_head_free_mask).sum())} held scaling slot(s): layers 2-4 are skipped "
            "(they address the full per-angle layout)"
        )
    # The reduced solve replaces layer 2, which carried sigma; the solver takes none, so divide
    # data and model by it here, as the whitened route does.
    use_hierarchical = (
        hierarchical_optimizer is not None
        and anti_degeneracy_components.get("hierarchical_optimizer") is not None
        and _head_free_mask is None
    )
    # A robust plain solve (individual mode, no layer 2) has the same problem: NLSQ refuses sigma,
    # and ``linear`` keeps handing it over (the caller then falls back, as before).
    _whiten_plain = (
        loss != "linear"
        and not use_hierarchical
        and (
            getattr(stratified_data, "sigma", None) is not None
            or getattr(stratified_data, "sigma_rows", None) is not None
        )
    )
    _whiten_held = (_head_free_mask is not None or _whiten_plain) and not whitened_route
    # ===================================================================== #
    if enable_group_variance_regularization and group_variance_indices_raw is None:
        if is_laminar_flow and per_angle_scaling and n_phi > 3:
            # T031: Handle fixed scaling, constant, and individual modes
            # Fixed scaling mode: 0 per-angle params (all fixed)
            # Constant mode: 1 value per group (contrast/offset)
            # Individual mode: n_phi values per group
            if use_fixed_scaling:
                # No per-angle params to regularize - skip group variance
                n_per_group = 0
                group_variance_indices = []
                logger.info(
                    "  Fixed scaling mode: skipping group variance regularization "
                    "(no per-angle params)"
                )
            elif use_constant:
                n_per_group = 1
            else:
                n_per_group = n_phi

            # Only compute group indices if not using fixed scaling
            if not use_fixed_scaling:
                # Per-angle contrast: params[0:n_per_group]
                # Per-angle offset: params[n_per_group:2*n_per_group]
                group_variance_indices = [
                    (0, n_per_group),
                    (n_per_group, 2 * n_per_group),
                ]
                logger.info(
                    f"  Auto-computed group_variance_indices for {n_phi} angles: "
                    f"{group_variance_indices} (mode: {per_angle_mode_actual})"
                )
        else:
            group_variance_indices = None
            if enable_group_variance_regularization:
                logger.warning(
                    "Group variance regularization enabled but no indices provided. "
                    "Auto-computation requires laminar_flow mode with per_angle_scaling "
                    f"and n_phi > 3. (is_laminar_flow={is_laminar_flow}, "
                    f"per_angle_scaling={per_angle_scaling}, n_phi={n_phi})"
                )
    else:
        # Convert raw indices to list of tuples if provided
        if group_variance_indices_raw is not None:
            group_variance_indices = [tuple(idx) for idx in group_variance_indices_raw]
        else:
            group_variance_indices = None

    logger.info("Hybrid streaming config:")
    logger.info(f"  Normalization: {normalization_strategy}")
    logger.info(f"  Warmup iterations: {warmup_iterations}")
    logger.info(f"  Max warmup iterations: {max_warmup_iterations}")
    logger.info(f"  Learning rate: {warmup_learning_rate}")
    if use_learning_rate_schedule:
        logger.info(
            f"  LR schedule: warmup={lr_schedule_warmup_steps}, "
            f"decay={lr_schedule_decay_steps}, end={lr_schedule_end_value}"
        )
    logger.info(f"  Gauss-Newton iterations: {gauss_newton_max_iterations}")
    logger.info(f"  Gauss-Newton tolerance: {gauss_newton_tol}")
    logger.info(f"  Chunk size: {chunk_size:,}")
    logger.info("  4-Layer Defense Strategy:")
    logger.info(f"    L1 Warm Start Detection: {enable_warm_start_detection}")
    logger.info(f"    L2 Adaptive LR: {enable_adaptive_warmup_lr}")
    logger.info(f"    L3 Cost Guard: {enable_cost_guard}")
    logger.info(f"    L4 Step Clipping: {enable_step_clipping}")
    if enable_group_variance_regularization:
        logger.info("  Group Variance Regularization:")
        logger.info(f"    Enabled: {enable_group_variance_regularization}")
        logger.info(f"    Lambda: {group_variance_lambda}")
        logger.info(f"    Indices: {group_variance_indices}")

    # Prepare residual weighting for NLSQ optimizer (Layer 5 of Anti-Degeneracy)
    # Homodyne computes shear-sensitivity weights and passes them to NLSQ
    # as generic residual weights - NLSQ doesn't need to know about XPCS physics
    # A non-linear loss takes the weights inside the residual in warm-up (``rho(w * r**2)``, layer
    # 2's objective): nlsq would multiply the already transformed residual's square (``w *
    # rho(r**2)``). The later phases stay unweighted, as before. ``linear`` keeps nlsq's weighting.
    _warmup_fold = loss != "linear" and shear_weighter is not None and not use_hierarchical
    enable_residual_weighting = shear_weighter is not None and not _warmup_fold
    residual_weights_list = None
    if enable_residual_weighting:
        # Compute shear-sensitivity weights in xpcsjax, pass to NLSQ as generic weights
        assert shear_weighter is not None  # guarded by enable_residual_weighting
        residual_weights_list = shear_weighter.get_weights().tolist()
        logger.info("  Residual Weighting (Shear-Sensitivity):")
        logger.info(f"    Enabled: {enable_residual_weighting}")
        logger.info(f"    n_weights: {len(residual_weights_list)}")
        logger.info(
            f"    Weight range: [{min(residual_weights_list):.3f}, "
            f"{max(residual_weights_list):.3f}]"
        )

    # Layer 4 is fed through the solver callback on the whitened route only.
    feed_gradient_monitor = whitened_route and gradient_monitor is not None

    # Create HybridStreamingConfig with 4-layer defense
    optimizer_config = HybridStreamingConfig(
        # NLSQ calls back every 10th iteration by default.
        **({"callback_frequency": 1} if feed_gradient_monitor else {}),
        normalize=normalize,
        normalization_strategy=normalization_strategy,
        warmup_iterations=warmup_iterations,
        max_warmup_iterations=max_warmup_iterations,
        warmup_learning_rate=warmup_learning_rate,
        gauss_newton_max_iterations=gauss_newton_max_iterations,
        gauss_newton_tol=gauss_newton_tol,
        chunk_size=chunk_size,
        trust_region_initial=trust_region_initial,
        regularization_factor=regularization_factor,
        enable_checkpoints=enable_checkpoints,
        checkpoint_frequency=checkpoint_frequency,
        validate_numerics=validate_numerics,
        use_learning_rate_schedule=use_learning_rate_schedule,
        lr_schedule_warmup_steps=lr_schedule_warmup_steps,
        lr_schedule_decay_steps=lr_schedule_decay_steps,
        lr_schedule_end_value=lr_schedule_end_value,
        # 4-Layer Defense Strategy
        enable_warm_start_detection=enable_warm_start_detection,
        warm_start_threshold=warm_start_threshold,
        enable_adaptive_warmup_lr=enable_adaptive_warmup_lr,
        enable_cost_guard=enable_cost_guard,
        cost_increase_tolerance=cost_increase_tolerance,
        enable_step_clipping=enable_step_clipping,
        max_warmup_step_size=max_warmup_step_size,
        # Group Variance Regularization
        enable_group_variance_regularization=enable_group_variance_regularization,
        group_variance_lambda=group_variance_lambda,
        group_variance_indices=group_variance_indices,
        # Residual Weighting
        # Homodyne computes shear-sensitivity weights and passes them as generic
        # residual weights - NLSQ just does weighted least squares
        enable_residual_weighting=enable_residual_weighting,
        residual_weights=residual_weights_list,
        verbose=config_dict.get("verbose", 1),
        log_frequency=config_dict.get("log_frequency", 1),
    )

    # Initialize optimizer
    optimizer = AdaptiveHybridStreamingOptimizer(optimizer_config)

    # Extract global metadata from stratified data
    if hasattr(stratified_data, "chunks") and len(stratified_data.chunks) > 0:
        first_chunk = stratified_data.chunks[0]
        q = first_chunk.q
        L = first_chunk.L
        dt = first_chunk.dt
        from xpcsjax.optimization.nlsq.strategies.residual import (
            require_configured_instrument_settings,
        )

        # The streaming kernel is built from the first chunk's values, so the rest must agree.
        require_configured_instrument_settings(stratified_data, dt, L)
    else:
        q = stratified_data.q
        L = stratified_data.L
        dt = stratified_data.dt

    logger.debug(f"Global metadata: q={q}, L={L}, dt={dt}")

    # Extract unique values for theory computation
    n_phi = len(phi_unique)

    logger.info(f"Unique values: {n_phi} phi, {len(t1_unique)} t1")

    # Import physics utilities
    from xpcsjax.core.physics_utils import (
        PI,
        calculate_diffusion_coefficient,
        calculate_shear_rate,
        safe_sinc,
        trapezoid_cumsum,
    )

    # Pre-compute physics factors
    wavevector_q_squared_half_dt = 0.5 * (q**2) * dt
    sinc_prefactor = 0.5 / PI * q * L * dt

    # Convert to JAX arrays
    phi_unique_jax = jnp.asarray(phi_unique)
    t1_unique_jax = jnp.asarray(t1_unique)

    # Create model function
    is_laminar_flow = "gamma_dot_t0" in physical_param_names

    @jax.jit
    def model_fn_pointwise(x_batch: jnp.ndarray, *params_tuple: jnp.ndarray) -> jnp.ndarray:
        """Point-wise model function for hybrid streaming optimizer."""
        # Handle both single points (1D) and batches (2D)
        # The optimizer may call with single points during Jacobian computation
        x_batch_2d = jnp.atleast_2d(x_batch)

        params_all = jnp.stack(params_tuple)

        # Extract indices from x_batch (now guaranteed 2D)
        phi_idx = x_batch_2d[:, 0].astype(jnp.int32)
        t1_idx = x_batch_2d[:, 1].astype(jnp.int32)
        t2_idx = x_batch_2d[:, 2].astype(jnp.int32)

        # T042: Extract scaling and physical parameters based on mode
        # Fixed scaling mode: use pre-computed fixed arrays, all params are physical
        # Constant mode (fallback): params[0]=contrast, params[1]=offset, params[2:]=physical
        # Individual mode: params[:n_phi]=contrast, params[n_phi:2*n_phi]=offset, params[2*n_phi:]=physical
        if use_fixed_scaling:
            # Use pre-computed fixed per-angle scaling from quantiles
            # All params in params_all are physical
            contrast_all = fixed_contrast_jax
            offset_all = fixed_offset_jax
            physical_params = params_all
        elif use_constant:
            # Single contrast and offset shared across all angles
            contrast_all = jnp.full(n_phi, params_all[0])
            offset_all = jnp.full(n_phi, params_all[1])
            physical_params = params_all[2:]
        else:
            contrast_all = params_all[:n_phi]
            offset_all = params_all[n_phi : 2 * n_phi]
            physical_params = params_all[2 * n_phi :]

        # Extract physical parameters
        D0 = physical_params[0]
        alpha = physical_params[1]
        D_offset = physical_params[2]

        # Compute diffusion
        D_t = calculate_diffusion_coefficient(t1_unique_jax, D0, alpha, D_offset, dt)
        D_cumsum = trapezoid_cumsum(D_t)
        D_diff = D_cumsum[t1_idx] - D_cumsum[t2_idx]
        # P0-2: epsilon_abs=1e-12 (was 1e-20, below float32 precision)
        D_integral_batch = jnp.sqrt(D_diff**2 + 1e-12)

        log_g1_diff = -wavevector_q_squared_half_dt * D_integral_batch
        log_g1_diff_bounded = jnp.clip(log_g1_diff, -700.0, 0.0)
        g1_diffusion = jnp.exp(log_g1_diff_bounded)

        if is_laminar_flow:
            # Shear parameters
            gamma_dot_0 = physical_params[3]
            beta = physical_params[4]
            gamma_dot_offset = physical_params[5]
            phi0 = physical_params[6]

            # Compute shear
            gamma_t = calculate_shear_rate(t1_unique_jax, gamma_dot_0, beta, gamma_dot_offset, dt)
            gamma_cumsum = trapezoid_cumsum(gamma_t)
            gamma_diff = gamma_cumsum[t1_idx] - gamma_cumsum[t2_idx]
            # P0-2: epsilon_abs=1e-12 (was 1e-20, below float32 precision)
            gamma_integral_batch = jnp.sqrt(gamma_diff**2 + 1e-12)

            # Shear contribution with angle dependence
            # Formula: g₁_shear = |sinc(Φ)| where Φ = sinc_prefactor * cos(φ₀-φ) * ∫γ̇
            phi_values = phi_unique_jax[phi_idx]
            angle_diff = jnp.deg2rad(phi0 - phi_values)  # Match physics: cos(φ₀-φ)
            cos_phi = jnp.cos(angle_diff)

            sinc_arg = sinc_prefactor * gamma_integral_batch * cos_phi
            g1_shear = jnp.abs(safe_sinc(sinc_arg))  # |sinc|; c2 squares it once

            g1_total = g1_diffusion * g1_shear
            # P0-3: Use jnp.where (gradient-safe) instead of jnp.clip.
            # log-space clip above guarantees g1 ≤ 1.0; lower floor prevents log(0).
            epsilon = 1e-10
            g1 = jnp.where(g1_total > epsilon, g1_total, epsilon)
        else:
            epsilon = 1e-10
            g1 = jnp.where(g1_diffusion > epsilon, g1_diffusion, epsilon)

        # Compute g2 with per-angle scaling
        assert contrast_all is not None  # set in all branches above
        assert offset_all is not None  # set in all branches above
        contrast = contrast_all[phi_idx]
        offset = offset_all[phi_idx]
        g2_theory = offset + contrast * g1**2
        # P0-3: Removed jnp.clip(g2, 0.5, 2.5) — kills gradients at boundaries.
        # Bounds enforced via parameter bounds in optimizer, not g2 clipping.
        g2 = g2_theory

        # Squeeze output to match input dimensionality
        # Returns 0D scalar for single point, 1D array for batch
        return jnp.asarray(g2.squeeze())

    # Prepare data
    logger.info("Preparing hybrid streaming data...")
    prep_start = time.perf_counter()

    if hasattr(stratified_data, "chunks"):
        all_phi_data = np.concatenate([c.phi for c in stratified_data.chunks])
        all_t1_data = np.concatenate([c.t1 for c in stratified_data.chunks])
        all_t2_data = np.concatenate([c.t2 for c in stratified_data.chunks])
        y_data = np.concatenate([c.g2 for c in stratified_data.chunks])
    else:
        all_phi_data = stratified_data.phi_flat
        all_t1_data = stratified_data.t1_flat
        all_t2_data = stratified_data.t2_flat
        y_data = stratified_data.g2_flat

    # Equal indices stand for the diagonal below, which needs one distinct time axis.
    if (whitened_route or _whiten_held) and not np.all(np.diff(t1_unique) > 1e-15):
        raise ValueError("whitened streaming needs one time axis for t1 and t2")

    # Convert to indices (vectorized).
    # NOTE: Both t1 and t2 index into t1_unique because XPCS correlation
    # matrices use a shared time grid (t1_unique == t2_unique).
    phi_idx_arr = _bin_to_grid(all_phi_data, phi_unique, "phi", logger=logger)
    t1_idx_arr = _bin_to_grid(all_t1_data, t1_unique, "t1", logger=logger)
    t2_idx_arr = _bin_to_grid(all_t2_data, t1_unique, "t2", logger=logger)

    # B2: Store grid indices as int32 (not float64).  Grid indices are
    # non-negative integers; int32 covers any realistic grid (max ~2.1B).
    # The float64 cast wasted ~276 MB at 23M pts and the consumption site
    # (model_fn_pointwise) casts back to int32 anyway.  JAX_ENABLE_X64 stays on — this is indices,
    # not physical data.
    x_data = np.column_stack(
        [phi_idx_arr.astype(np.int32), t1_idx_arr.astype(np.int32), t2_idx_arr.astype(np.int32)]
    )
    y_data = np.asarray(y_data, dtype=np.float64)

    # =====================================================================
    # Diagonal Handling
    # =====================================================================
    # Hybrid streaming uses point-wise theory computation (no 2D grid), so
    # apply_diagonal_correction() cannot be applied to theory.
    #
    # Instead, diagonal points are FILTERED OUT from the data entirely:
    # - Data: Already has diagonal correction applied at load time
    # - Theory: Never computes diagonal values (filtered points excluded)
    # - Residual: Diagonal points excluded from loss (equivalent to mask=0)
    #
    # This is architecturally equivalent to correction + masking used in
    # Stratified LS and Out-of-Core methods. The result is the same:
    # diagonal points contribute ZERO to the optimization objective.
    # =====================================================================
    n_points_before = len(y_data)
    non_diagonal_mask = t1_idx_arr != t2_idx_arr
    x_data = x_data[non_diagonal_mask]
    y_data = y_data[non_diagonal_mask]
    n_diagonal_removed = n_points_before - len(y_data)
    if len(y_data) == 0 and not (whitened_route or _whiten_held):  # whiten raises instead
        raise ValueError(
            "fit_with_stratified_hybrid_streaming: all data points lie on the "
            f"diagonal (t1_idx == t2_idx); {n_points_before} point(s) were "
            "removed by the diagonal filter, leaving nothing to fit. This "
            "indicates a degenerate stratified dataset (e.g. a single unique "
            "time value) rather than a valid fit request."
        )

    # Sigma plumbing (Finding #4, 2026-07-23): stratified_data.sigma exists
    # (wrapper.py's StratifiedData copies it from original_data.sigma) but was
    # never threaded into this function before. Align it to x_data/y_data's
    # flattened, non-diagonal-filtered order the same way heterodyne's
    # build_heterodyne_pointwise_model does: index the raw (n_phi, n_t, n_t)
    # sigma grid by the pre-filter (phi_idx, t1_idx, t2_idx) triples, then
    # apply the same non_diagonal_mask.
    sigma: np.ndarray | None = None
    inv_sigma: np.ndarray | None = None
    n_rows_dropped_sigma = 0
    # Set when an angle repeats: one sigma per row (pre-filter order), because a
    # grid indexed by angle cannot tell two measurements at one angle apart.
    sigma_rows = getattr(stratified_data, "sigma_rows", None)
    if whitened_route or _whiten_held:
        # sigma stays None: the data are divided here and the model further below.
        n_rows_in = len(y_data)
        if sigma_rows is None:
            sigma_weights = whitened.full_sigma_grid(
                getattr(stratified_data, "sigma", None),
                getattr(stratified_data, "phi_raw", None),
                n_phi=n_phi,
                n_t=len(t1_unique),
            )
        else:
            # The model needs each row's weight: give x the row number as well.
            sigma_weights = np.asarray(sigma_rows, dtype=np.float64)[non_diagonal_mask]
            x_data = np.column_stack([x_data, np.arange(n_rows_in, dtype=np.int32)])
        x_data, y_data, inv_sigma = whitened.whiten_observations(
            x_data, y_data, sigma_weights, chunk_size=chunk_size
        )
        n_rows_dropped_sigma = n_rows_in - len(y_data)
        if n_rows_dropped_sigma:
            logger.warning(
                f"Dropped {n_rows_dropped_sigma:,} rows "
                f"({100 * n_rows_dropped_sigma / n_rows_in:.2f}% of the off-diagonal rows) "
                "whose sigma is at or below the floor or not finite"
            )
    elif sigma_rows is not None:
        sigma = np.asarray(sigma_rows, dtype=np.float64)[non_diagonal_mask]
    elif getattr(stratified_data, "sigma", None) is not None:
        sigma_3d = np.asarray(stratified_data.sigma, dtype=np.float64)
        # sigma_3d's axis-0 follows the RAW (loader-order) phi array, not the
        # sorted phi_unique that phi_idx_arr indexes into (built via
        # _bin_to_grid against phi_unique above). Reconcile the two orderings
        # via stratified_data.phi_raw before gathering, or a data set whose
        # phi angles aren't already ascending would silently misassign sigma
        # to the wrong angle.
        phi_raw = getattr(stratified_data, "phi_raw", None)
        if phi_raw is not None and len(phi_raw) == sigma_3d.shape[0]:
            phi_raw = np.asarray(phi_raw, dtype=np.float64)
            value_to_row = {float(v): i for i, v in enumerate(phi_raw)}
            try:
                sorted_to_raw_row = np.array(
                    [value_to_row[float(v)] for v in phi_unique], dtype=np.int64
                )
            except KeyError:
                logger.warning(
                    "Could not map sorted phi_unique values onto stratified_data."
                    "phi_raw (raw loader order); falling back to identity indexing "
                    "of sigma, which is only correct if phi was already ascending."
                )
                sorted_to_raw_row = np.arange(sigma_3d.shape[0])
        else:
            sorted_to_raw_row = np.arange(sigma_3d.shape[0])
        sigma_row_idx_arr = sorted_to_raw_row[phi_idx_arr]
        sigma_sel = sigma_3d[sigma_row_idx_arr, t1_idx_arr, t2_idx_arr]
        sigma = sigma_sel[non_diagonal_mask]

    prep_time = time.perf_counter() - prep_start
    logger.info(f"Data preparation completed in {prep_time:.2f}s")
    logger.info(f"  Dataset size: {len(y_data):,} points")
    logger.info(
        f"  Diagonal points removed: {n_diagonal_removed:,} "
        f"({100 * n_diagonal_removed / n_points_before:.1f}%)"
    )

    # NOTE (Dec 2025): Data is already pre-shuffled at stratification stage
    # in _apply_stratification_if_needed(). No additional shuffle needed here.
    # The pre-shuffle prevents L-BFGS warmup from seeing angle-sequential data,
    # which would cause local minimum traps (gamma_dot_t0 -> 0).

    # =====================================================================
    # Anti-Degeneracy Defense System - EXECUTION INTEGRATION
    # =====================================================================
    # Transform parameters and execute appropriate optimization path
    # Track params for fitting
    fit_initial_params, fit_bounds = forward_transform_per_angle_params(
        initial_params=initial_params,
        bounds=bounds,
        n_phi=n_phi,
        use_fixed_scaling=use_fixed_scaling,
        use_averaged_scaling=use_averaged_scaling,
        use_constant=use_constant,
        averaged_contrast_init=averaged_contrast_init,
        averaged_offset_init=averaged_offset_init,
        logger=logger,
        whitened_route=whitened_route,
    )

    # =====================================================================
    # Fixed/active physical parameters: strip the fixed physical slots out
    # of the optimizer-facing vector/bounds. Physical params are ALWAYS the
    # trailing ``n_physical`` slice of ``fit_initial_params`` regardless of
    # scaling mode (use_fixed_scaling: [physical] alone; use_averaged_scaling
    # / use_constant: [contrast_const, offset_const, physical]; else
    # (individual, ``fit_initial_params`` unmodified from ``initial_params``):
    # [contrast(n_phi), offset(n_phi), physical]) -- confirmed by tracing all
    # four branches above, so a single tail-strip applied AFTER the
    # scaling-mode transform resolves is correct for every mode.
    # ``resolved_physical=None`` (or an all-free mask) is a complete no-op.
    _phys_free_mask: np.ndarray | None = None
    _fixed_physical_full: np.ndarray | None = None
    _n_phys_free = n_physical
    if resolved_physical is not None and not resolved_physical.free_mask.all():
        _phys_free_mask = resolved_physical.free_mask
        _fixed_physical_full = resolved_physical.values_full
        _n_phys_free = int(_phys_free_mask.sum())
        _n_prefix_strip = len(fit_initial_params) - n_physical
        phys_slice = fit_initial_params[-n_physical:]
        fit_initial_params = np.concatenate(
            [fit_initial_params[:_n_prefix_strip], strip_by_mask(phys_slice, _phys_free_mask)]
        )
        if fit_bounds is not None:
            lower, upper = fit_bounds
            fit_bounds = (
                np.concatenate(
                    [
                        lower[:_n_prefix_strip],
                        strip_by_mask(lower[-n_physical:], _phys_free_mask),
                    ]
                ),
                np.concatenate(
                    [
                        upper[:_n_prefix_strip],
                        strip_by_mask(upper[-n_physical:], _phys_free_mask),
                    ]
                ),
            )
        logger.info(
            f"Fixed physical parameters active: {n_physical - _n_phys_free} "
            f"of {n_physical} physical params fixed; optimizer vector reduced to "
            f"{len(fit_initial_params)} params"
        )

    # Held head slots leave the solver vector too: the head is what precedes the physical tail.
    if _head_free_mask is not None and _head_values is not None:
        _n_head_now = len(fit_initial_params) - _n_phys_free
        assert _n_head_now == _head_free_mask.size, (_n_head_now, _head_free_mask.size)
        _head_full = np.array(fit_initial_params[:_n_head_now], dtype=np.float64)
        _head_full[~_head_free_mask] = _head_values[~_head_free_mask]
        fit_initial_params = np.concatenate(
            [strip_by_mask(_head_full, _head_free_mask), fit_initial_params[_n_head_now:]]
        )
        if fit_bounds is not None:
            fit_bounds = (
                np.concatenate(
                    [
                        strip_by_mask(fit_bounds[0][:_n_head_now], _head_free_mask),
                        fit_bounds[0][_n_head_now:],
                    ]
                ),
                np.concatenate(
                    [
                        strip_by_mask(fit_bounds[1][:_n_head_now], _head_free_mask),
                        fit_bounds[1][_n_head_now:],
                    ]
                ),
            )

    # The optimized pair gets the widest per-angle bounds, not the first angle's.
    if whitened_route and not use_fixed_scaling and fit_bounds is not None:
        assert bounds is not None
        _pair_free = np.ones(2, dtype=bool) if _head_free_mask is None else _head_free_mask
        for _slot, _k in enumerate(np.flatnonzero(_pair_free)):
            _blk = slice(_k * n_phi, (_k + 1) * n_phi)
            fit_bounds[0][_slot] = bounds[0][_blk].min()
            fit_bounds[1][_slot] = bounds[1][_blk].max()

    # Phase 6: per-angle scaling uses the standard pointwise model on all resolved modes.
    active_model_fn: Callable[..., Any] = model_fn_pointwise

    # Solver-facing model: when fixed physical parameters are active, the
    # optimizer only sees the reduced (free-only) vector. This wrapper
    # restores the full physical tail via `restore_by_mask_jax` (JAX
    # ``.at[].set()`` -- safe inside a function JAX traces for gradients/
    # Hessians) before delegating to the original point-wise model. Both
    # consumers below (the L2 hierarchical `loss_fn` and the plain
    # `optimizer.fit(func=...)` path) read `active_model_fn` by name, so
    # reassigning it once covers both call sites. When no physical
    # parameters are fixed this is exactly `model_fn_pointwise` itself, so
    # every call site is byte-identical to the pre-fix behavior.
    _solver_model_fn: Callable[..., Any]
    if _phys_free_mask is not None or _head_free_mask is not None:
        _base_model_fn = active_model_fn
        _fixed_physical_tail = (
            _fixed_physical_full if _fixed_physical_full is not None else np.zeros(n_physical)
        )
        _phys_mask_closure = (
            _phys_free_mask if _phys_free_mask is not None else np.ones(n_physical, dtype=bool)
        )
        _n_phys_free_closure = _n_phys_free
        _n_reduced_expected = len(fit_initial_params)

        def _solver_model_fn(x_batch: Any, *free_params: Any) -> Any:
            free_arr = jnp.stack(free_params)
            # NLSQ's optimizer must call this with one scalar per REDUCED
            # (free-only) parameter, matching `fit_initial_params`'s length
            # -- if it ever splats the full-length vector instead (or a
            # single array), fail loudly here rather than silently
            # restoring the wrong physical slots.
            if free_arr.shape[0] != _n_reduced_expected:
                raise ValueError(
                    "_solver_model_fn received "
                    f"{free_arr.shape[0]} parameters, expected "
                    f"{_n_reduced_expected} (the reduced free-only vector "
                    "length) -- the optimizer's call arity does not match "
                    "the fixed-parameter strip."
                )
            n_prefix = free_arr.shape[0] - _n_phys_free_closure
            full_physical = restore_by_mask_jax(
                free_arr[n_prefix:], _fixed_physical_tail, _phys_mask_closure
            )
            head = free_arr[:n_prefix]
            if _head_free_mask is not None and _head_values is not None:
                head = restore_by_mask_jax(head, _head_values, _head_free_mask)
            return _base_model_fn(x_batch, *jnp.concatenate([head, full_physical]))

        active_model_fn = _solver_model_fn

    if _whiten_held:
        active_model_fn = whitened.whiten_model(active_model_fn, inv_sigma)
    used_least_squares_start = False
    start_cost = end_cost = float("nan")
    solve_applied_loss = False  # set where the plain solve below ran with the loss applied
    no_observed_rows = False  # set where layer 2 finds every row masked
    n_static_observed: int | None = None  # a robust static layer-2 fit's observed-row count
    covariance_unknown_reason: str | None = None
    if whitened_route:
        active_model_fn = whitened.whiten_model(active_model_fn, inv_sigma)
        if fit_bounds is not None:
            fit_initial_params = np.clip(fit_initial_params, *fit_bounds)
        if use_averaged_scaling and _head_free_mask is None:
            fit_initial_params, used_least_squares_start = whitened.averaged_scaling_start(
                active_model_fn,
                x_data,
                y_data,
                fit_initial_params,
                fit_bounds,
                chunk_size=chunk_size,
                loss=loss,
            )
            start_source = (
                "weighted least-squares pair" if used_least_squares_start else "fallback values"
            )
            logger.info(
                f"Averaged start: {start_source} (contrast={fit_initial_params[0]:.6f}, "
                f"offset={fit_initial_params[1]:.6f})"
            )
        start_cost = whitened.weighted_cost(
            active_model_fn, x_data, y_data, fit_initial_params, chunk_size=chunk_size, loss=loss
        )

    # Run hybrid optimization
    logger.info("Starting hybrid optimization (L-BFGS + Gauss-Newton)...")
    opt_start = time.perf_counter()

    # Layer 2: Hierarchical optimization path
    result: dict[str, Any]
    if use_hierarchical:
        # Use hierarchical two-stage optimization
        logger.info("=" * 60)
        logger.info("ANTI-DEGENERACY EXECUTION: Hierarchical Two-Stage Optimization")

        shear_weighter_local = cast(
            ShearSensitivityWeighting | None,
            anti_degeneracy_components.get("shear_weighter"),
        )

        # L5 weights are a TRACED argument of the loss, not a closure capture:
        # ``jax.jit`` would otherwise bake ``shear_weighter._weights_jax`` in
        # as a trace-time constant, and ``update_phi0`` (called every outer
        # iteration by ``shear_weight_update_callback``) rebinds that array,
        # so the phi0 feedback loop would be silently frozen at iteration 0.
        _shear_enabled = shear_weighter_local is not None
        # A disabled weighter leaves the data unweighted (apply_weights_to_loss's own rule).
        _shear_active = shear_weighter_local is not None and shear_weighter_local.config.enable

        def _current_shear_weights() -> Any:
            return (
                shear_weighter_local.get_weights_jax() if shear_weighter_local is not None else None
            )

        def _data_term(params: Any, rows: tuple[Any, ...], shear_w: Any) -> Any:
            """Sum over ``rows`` of the layer-5-weighted, sigma-weighted squared residuals.

            A non-linear ``loss`` replaces each squared term by ``rho(w * r**2)`` (the cost); the
            CV penalty then sees the accumulated cost in place of the sum of squares.

            CRITICAL: Must use jnp (JAX) operations, NOT np (NumPy).
            Using np.mean breaks the JAX autodiff computation graph,
            resulting in zero gradients for all parameters.

            Layer 5: Shear-sensitivity weighting is applied here to prevent
            gradient cancellation for shear parameters (gamma_dot_t0, phi0);
            ``shear_w`` is the per-angle weight table (traced; see above).
            sigma weighting is orthogonal to shear weighting and applies in
            BOTH branches: residuals are divided by sigma once (identity when
            sigma is None), so shear weighting, when also active, combines
            with it rather than overriding it.
            """
            x_rows, y_rows, sigma_chunk = rows
            residuals = _sigma_weighted_residuals(
                y_rows - active_model_fn(x_rows, *params), sigma_chunk
            )
            if loss != "linear":
                # rho(w * r**2): the weight belongs to the residual, so it scales sqrt(w) * r.
                if _shear_active:
                    residuals = residuals * jnp.sqrt(shear_w[x_rows[:, 0].astype(jnp.int32)])
                return robust_cost(residuals, loss)
            if _shear_enabled:
                # Emphasizes angles parallel/antiparallel to the flow direction,
                # evaluated on the TRACED weight table so phi0 updates reach the
                # compiled evaluation.
                assert shear_weighter_local is not None
                return shear_weighter_local.apply_weights_to_loss(
                    residuals, x_rows[:, 0], weights=shear_w
                )
            return jnp.sum(residuals**2)

        n_hier_rows = len(y_data)

        def _regularization(params: Any, data_loss: Any) -> Any:
            """Adaptive regularization term; depends on the accumulated loss."""
            assert adaptive_regularizer is not None
            return adaptive_regularizer.compute_regularization_jax(
                params, data_loss / n_hier_rows, n_hier_rows
            )

        # The loss, gradient and Hessian are sums over chunks of ``chunk_size``
        # rows: no evaluation holds more than one chunk (ChunkedObjective). The
        # penalty is applied once, on the accumulated loss. One call supplies the
        # gradient and the loss value for the L4 monitor.
        objective = ChunkedObjective(
            _data_term,
            (x_data, np.asarray(y_data), sigma),
            chunk_size=chunk_size,
            penalty=_regularization if adaptive_regularizer is not None else None,
        )

        def loss_fn(params: Any) -> Any:
            """Loss on the live L5 weights (HierarchicalOptimizer.fit)."""
            return objective.value_and_grad(params, _current_shear_weights())[0]

        def grad_fn(params: Any) -> Any:
            """Gradient function with optional monitoring."""
            value_and_grad: Any = objective.value_and_grad(params, _current_shear_weights())
            loss_val, grad = value_and_grad

            # Layer 4: Gradient monitoring
            if gradient_monitor is not None:
                gradient_monitor.check(grad, iteration_counter[0], params, loss_val)
                iteration_counter[0] += 1

            return grad

        iteration_counter = [0]  # Mutable counter for gradient monitor

        # Layer 5: Create callback for shear weight updates
        # Updates weights based on current phi0 estimate at start of each outer iteration
        def shear_weight_update_callback(params: np.ndarray, outer_iter: int) -> None:
            """Update shear-sensitivity weights based on current phi0.

            No-op when phi0 itself is the fixed parameter: it is then absent
            from the REDUCED `params` vector this callback receives, so
            there is nothing to re-estimate -- the weighter keeps using the
            `initial_phi0` it was seeded with (the exact configured fixed
            value), which is correct since phi0 never varies in that case.
            """
            if shear_weighter_local is not None and _phi0_is_free_for_shear:
                shear_weighter_local.update_phi0(params, outer_iter)

        assert hierarchical_optimizer is not None  # guarded by use_hierarchical
        assert fit_bounds is not None  # hierarchical requires bounds
        hier_result = hierarchical_optimizer.fit(
            loss_fn=loss_fn,
            grad_fn=grad_fn,
            p0=fit_initial_params,
            bounds=fit_bounds,
            outer_iteration_callback=shear_weight_update_callback,
        )

        l2_failure: str | None = None
        l2_retained_objective: float | None = None
        if loss != "linear":
            # The block stages carry no descent guarantee across outer iterations (and the L5
            # weights move between them). On the final weights, points with a non-finite full
            # objective (penalty included) are ineligible; eligible ones compare by DATA cost only
            # (the plan: the penalty shapes the solve, not this comparison). ``linear`` is as before.
            _weights = _current_shear_weights()
            data_objective = (
                objective
                if adaptive_regularizer is None
                else ChunkedObjective(
                    _data_term, (x_data, np.asarray(y_data), sigma), chunk_size=chunk_size
                )
            )

            def _ssr_term(params: Any, rows: tuple[Any, ...], _aux: Any) -> Any:
                """Return the published sum of squares: sigma-weighted residuals (no L5 weights)."""
                x_rows, y_rows, sigma_chunk = rows
                return jnp.sum(
                    _sigma_weighted_residuals(
                        y_rows - active_model_fn(x_rows, *params), sigma_chunk
                    )
                    ** 2
                )

            ssr_objective = ChunkedObjective(
                _ssr_term, (x_data, np.asarray(y_data), sigma), chunk_size=chunk_size
            )
            keep_iterate, l2_failure, l2_retained_objective = whitened.layer2_keep_iterate(
                np.asarray(fit_initial_params, dtype=np.float64),
                hier_result.x,
                lambda q: float(objective.value_and_grad(q, _weights)[0]),
                None
                if data_objective is objective
                else lambda q: float(data_objective.value_and_grad(q, _weights)[0]),
                lambda q: float(ssr_objective.value_and_grad(q)[0]),
            )
            if not keep_iterate:
                hier_result = dataclasses.replace(
                    hier_result,
                    x=np.asarray(fit_initial_params, dtype=np.float64).copy(),
                    fun=float(objective.value_and_grad(fit_initial_params, _weights)[0]),
                    success=False,
                    message=l2_failure or "Layer 2 raised the cost; kept the start",
                )
            if l2_failure is not None:
                logger.warning(f"{l2_failure}; not reporting convergence.")

        # Compute covariance from Hessian of loss function (BUG-15 fix)
        # Gauss-Newton approximation: H ≈ 2 * J^T J for least-squares loss
        # So pcov = s² * inv(J^T J) ≈ 2 * s² * inv(H)
        # laminar_flow counts the observed rows: the diagonal is already
        # filtered out, and a masked sigma adds nothing to the loss. A robust loss does so in
        # every mode (the objective masks the same rows); ``linear`` static keeps its row count.
        counts_observed = is_laminar_flow or loss != "linear"
        n_hier_data = len(y_data)
        if counts_observed and sigma is not None:
            n_hier_data = int(np.count_nonzero(observed_sigma_mask(sigma)))
        n_hier_params = len(hier_result.x)
        no_observed_dof = counts_observed and n_hier_data <= n_hier_params
        if counts_observed and not is_laminar_flow:
            n_static_observed = n_hier_data  # published: the public chi-squared divides by it
        # Every residual is zero: a zero cost is no fit (robust loss only; ``linear`` is as before).
        no_observed_rows = loss != "linear" and n_hier_data == 0
        s2_hier = hier_result.fun / max(n_hier_data - n_hier_params, 1)
        # A robust loss: the Hessian of rho is not the normal matrix nlsq reports, so the
        # covariance is the reweighted Gauss-Newton one (below); ``linear`` keeps the Hessian.
        reweighted_covariance = loss != "linear" and not no_observed_dof
        H = None
        if not reweighted_covariance:
            try:
                # The FINAL L5 weights, evaluated chunk by chunk after the solve.
                H = objective.hessian(hier_result.x, _current_shear_weights())
            except (ValueError, RuntimeError, MemoryError, np.linalg.LinAlgError) as e:
                logger.warning(f"Could not compute Hessian: {e}. Using a NaN placeholder.")

        covariance_is_placeholder = False
        if reweighted_covariance:
            # The FINAL L5 weights again; the observed count (not the rows) is the dof.
            # A failed factorization keeps the completed fit (as the Hessian branch does).
            try:
                pcov_hier, hier_unknown_reason = whitened.data_covariance(
                    active_model_fn,
                    x_data,
                    np.asarray(y_data),
                    np.asarray(hier_result.x, dtype=np.float64),
                    n_params_effective=n_hier_params,
                    chunk_size=chunk_size,
                    loss=loss,
                    sigma=sigma,
                    shear_weights=_current_shear_weights() if _shear_active else None,
                    n_observations=n_hier_data,
                )
            except (ValueError, RuntimeError, MemoryError, np.linalg.LinAlgError) as e:
                pcov_hier = np.full((n_hier_params, n_hier_params), np.nan)
                hier_unknown_reason = f"factorization failed: {e}"
            covariance_is_placeholder = hier_unknown_reason is not None
            if covariance_is_placeholder:
                logger.error(
                    f"Reweighted covariance in hierarchical path is unknown ({hier_unknown_reason}); "
                    "covariance is a NaN placeholder — reported uncertainties are NOT meaningful."
                )
        elif no_observed_dof:
            logger.error(
                f"No observed degrees of freedom ({n_hier_data} observed rows, "
                f"{n_hier_params} parameters); covariance is a NaN placeholder."
            )
            pcov_hier = np.full((n_hier_params, n_hier_params), np.nan)
            covariance_is_placeholder = True
        elif H is not None:
            # The out-of-core rank check: a non-finite, indefinite or numerically
            # rank-deficient Hessian has no real covariance. A pseudo-inverse
            # would misreport the unidentified (null-space) direction's variance
            # as exactly 0.0 (infinite confidence) instead of the statistically
            # correct unbounded uncertainty, so fall back to the placeholder
            # (mirrors heterodyne_hybrid_streaming.py's equivalent guard). The
            # count is the rows accumulated, not the observed count behind s2.
            pcov_checked = hessian_covariance(H, s2_hier, objective.n_rows)
            if pcov_checked is not None:
                pcov_hier = pcov_checked
                logger.info(
                    f"Hierarchical covariance from Hessian: s^2={s2_hier:.6e} "
                    f"(n_data={n_hier_data}, n_params={n_hier_params})"
                )
            else:
                logger.error(
                    "Singular Hessian in hierarchical path; covariance is a "
                    "NaN placeholder — reported uncertainties are NOT meaningful."
                )
                pcov_hier = np.full((n_hier_params, n_hier_params), np.nan)
                covariance_is_placeholder = True
        else:
            # H-5: an identity covariance is fabricated, not measured. Report
            # all-NaN and flag it so downstream never treats it as real.
            logger.error(
                "Hessian computation failed in hierarchical path; covariance is a "
                "NaN placeholder — reported uncertainties are NOT available."
            )
            pcov_hier = np.full((n_hier_params, n_hier_params), np.nan)
            covariance_is_placeholder = True

        # Convert HierarchicalResult to standard format
        result = {
            "x": hier_result.x,
            "pcov": pcov_hier,
            "success": hier_result.success,
            "message": hier_result.message,
            "function_evaluations": hier_result.n_outer_iterations * 150,  # Estimate
            "covariance_is_placeholder": covariance_is_placeholder,
            **({"failure_reason": l2_failure} if l2_failure is not None else {}),
            **(
                {"retained_objective": l2_retained_objective}
                if l2_retained_objective is not None
                else {}
            ),
            "streaming_diagnostics": {
                "phase_iterations": {
                    "phase1": 0,
                    "phase2": hier_result.n_outer_iterations,
                },
                "warmup_diagnostics": {},
                "gauss_newton_diagnostics": {
                    "final_cost": hier_result.fun,
                },
                "hierarchical_history": hier_result.history,
                "covariance_is_placeholder": covariance_is_placeholder,
            },
        }
        solve_applied_loss = loss != "linear"  # the layer-2 data term is rho(w * r**2)
        logger.info(f"  Hierarchical result: success={hier_result.success}")
        logger.info(f"  Outer iterations: {hier_result.n_outer_iterations}")
        logger.info(f"  Final loss: {hier_result.fun:.6e}")
        logger.info("=" * 60)
    else:
        callback_kwargs: dict[str, Any] = {}
        if feed_gradient_monitor:
            assert gradient_monitor is not None
            callback_kwargs["callback"] = build_gradient_collapse_callback(
                gradient_monitor,
                whitened.half_cost_gradient(
                    active_model_fn, x_data, y_data, chunk_size=chunk_size, loss=loss
                ),
            )
        # Standard hybrid streaming optimization path. sigma is None on the
        # whitened route; other routes pass it, NLSQ refuses it and the caller
        # falls back.
        # A robust loss: the solver's model is wrapped (target = the data, residual = g(r)); the
        # raw ``active_model_fn`` stays what the guard, the start and the covariance evaluate.
        solve_x, solve_fn = x_data, active_model_fn
        if loss != "linear":
            solve_x = with_row_ids(x_data)
            solve_fn = robust_streaming_model(active_model_fn, y_data, loss)
            solve_applied_loss = True
            if _warmup_fold:
                assert shear_weighter is not None  # guarded by _warmup_fold
                _install_warmup_shear_weights(
                    optimizer,
                    robust_streaming_model(
                        active_model_fn,
                        y_data,
                        loss,
                        group_weights=shear_weighter.get_weights(),
                    ),
                )
        result = optimizer.fit(
            data_source=(solve_x, y_data),
            func=solve_fn,
            p0=fit_initial_params,
            bounds=fit_bounds,
            sigma=sigma,
            verbose=1,
            **callback_kwargs,
        )

    opt_time = time.perf_counter() - opt_start
    total_time = time.perf_counter() - start_time

    # Extract diagnostics from NLSQ result structure
    # NLSQ uses nested dicts: streaming_diagnostics -> phase_iterations/warmup_diagnostics
    diagnostics = result.get("streaming_diagnostics", {})
    phase_iterations = diagnostics.get("phase_iterations", {})
    warmup_diag = diagnostics.get("warmup_diagnostics", {})
    gn_diag = diagnostics.get("gauss_newton_diagnostics", {})

    lbfgs_epochs = phase_iterations.get("phase1", 0)
    gn_iterations = phase_iterations.get("phase2", 0)
    final_lbfgs_loss = warmup_diag.get("final_loss", float("inf"))
    final_gn_cost = gn_diag.get("final_cost", float("inf"))

    logger.info("=" * 80)
    logger.info("HYBRID STREAMING OPTIMIZATION COMPLETE")
    logger.info(f"  Success: {result.get('success', False)}")
    logger.info(f"  L-BFGS final loss: {final_lbfgs_loss:.6e}")
    logger.info(f"  GN final cost: {final_gn_cost:.6e}")
    logger.info(f"  L-BFGS epochs: {lbfgs_epochs}")
    logger.info(f"  GN iterations: {gn_iterations}")
    logger.info(f"  Optimization time: {opt_time:.2f}s")
    logger.info(f"  Total time: {total_time:.2f}s")
    logger.info("=" * 80)

    if whitened_route:
        # NLSQ returns, rather than raises, an exception from either of its phases.
        if result.get("convergence_reason") == "Phase failed":
            raise RuntimeError(f"streaming solver phase failed: {result.get('message')}")
        # Project once, so the cost, covariance and returned vector share one point.
        raw = np.asarray(result["x"], dtype=np.float64)
        result["x"] = raw if fit_bounds is None else np.clip(raw, *fit_bounds)
        end_cost = whitened.weighted_cost(
            active_model_fn, x_data, y_data, result["x"], chunk_size=chunk_size, loss=loss
        )
        # The unprojected vector: projection turns an infinity into a bound.
        whitened.check_streaming_result(raw, start_cost, end_cost)
        # One count for the covariance here and the wrapper's reduced chi-squared.
        n_params_effective = (
            2 * n_phi + _n_phys_free - _n_held_expanded
            if use_averaged_scaling
            else len(result["x"])
        )
        # NLSQ's covariance counts input rows; replace it before it is finalized.
        result["pcov"], covariance_unknown_reason = whitened.data_covariance(
            active_model_fn,
            x_data,
            y_data,
            result["x"],
            n_params_effective=n_params_effective,
            chunk_size=chunk_size,
            loss=loss,
        )

    elif _whiten_held:
        if loss != "linear":
            whitened.keep_start_if_costlier(
                result,
                fit_initial_params,
                fit_bounds,
                lambda q: whitened.weighted_cost(
                    active_model_fn, x_data, y_data, q, chunk_size=chunk_size, loss=loss
                ),
            )
        # The solve was whitened here; NLSQ's covariance counts the reduced width, so recompute
        # it with the count the wrapper uses for reduced chi-squared.
        result["pcov"], covariance_unknown_reason = whitened.data_covariance(
            active_model_fn,
            x_data,
            y_data,
            np.asarray(result["x"], dtype=np.float64),
            n_params_effective=(
                2 * n_phi + _n_phys_free - _n_held_expanded
                if use_averaged_scaling
                else len(result["x"])
            ),
            chunk_size=chunk_size,
            loss=loss,
        )

    elif solve_applied_loss and not use_hierarchical:
        # Neither whitened nor held: the solver's pcov belongs to the transformed model.
        whitened.keep_start_if_costlier(
            result,
            fit_initial_params,
            fit_bounds,
            lambda q: whitened.weighted_cost(
                active_model_fn, x_data, y_data, q, chunk_size=chunk_size, loss=loss
            ),
        )
        result["pcov"], covariance_unknown_reason = whitened.data_covariance(
            active_model_fn,
            x_data,
            y_data,
            np.asarray(result["x"], dtype=np.float64),
            n_params_effective=len(result["x"]),
            chunk_size=chunk_size,
            loss=loss,
        )

    # Extract results
    popt = np.asarray(result["x"])

    # ONE rule, shared with every other path (covariance.finalize_covariance),
    # applied to the REDUCED solver covariance before any fixed-slot / scaling
    # expansion injects structural zero rows: real only when finite everywhere
    # with a strictly positive diagonal. The streaming phase-3 pcov is a
    # ``pinv(JᵀJ)`` — a rank-deficient JᵀJ reports its null-space directions
    # as EXACTLY 0.0 variance — and a missing pcov used to become an identity;
    # both are all-NaN + ``covariance_is_placeholder`` now.
    _hs_raw_pcov = result.get("pcov")
    _hs_pcov, _, _hs_cov_placeholder = finalize_covariance(
        None if _hs_raw_pcov is None else np.asarray(_hs_raw_pcov, dtype=np.float64),
        int(popt.size),
    )
    result["pcov"] = _hs_pcov
    covariance_is_placeholder_final = bool(
        result.get("covariance_is_placeholder", False) or _hs_cov_placeholder
    )
    if _hs_cov_placeholder and not result.get("covariance_is_placeholder", False):
        if covariance_unknown_reason is not None:
            problem = f"unknown ({covariance_unknown_reason})"
        else:
            problem = "absent" if _hs_raw_pcov is None else "singular or non-positive"
        logger.warning(
            "Hybrid-streaming covariance is %s; reporting NaN uncertainties "
            "(covariance_is_placeholder=True).",
            problem,
        )

    # Restore fixed physical parameters into the full-length popt/pcov BEFORE
    # any of the downstream inverse-transformation blocks (which assume
    # ``len(popt)`` spans the full ``n_physical`` physical block, e.g.
    # ``n_physical_opt = len(popt) - 2``). Mutates ``result["pcov"]`` in
    # place since every downstream branch (including the final "individual
    # mode, no inverse transform" fallback) reads it via
    # ``result.get("pcov", None)`` rather than a pre-extracted local. Fixed
    # slots get a zero row/column (exact-zero uncertainty invariant), not an
    # approximated small variance.
    if _phys_free_mask is not None or _head_free_mask is not None:
        n_prefix = len(popt) - _n_phys_free
        _phys_mask_full = (
            _phys_free_mask if _phys_free_mask is not None else np.ones(n_physical, dtype=bool)
        )
        head_free_idx = list(range(n_prefix))
        head_full = popt[:n_prefix]
        if _head_free_mask is not None and _head_values is not None:
            head_full = restore_by_mask_numpy(head_full, _head_values, _head_free_mask)
            head_free_idx = [int(i) for i in np.flatnonzero(_head_free_mask)]
        n_head_full = len(head_full)
        full_physical = (
            restore_by_mask_numpy(popt[n_prefix:], _fixed_physical_full, _phys_free_mask)
            if _phys_free_mask is not None and _fixed_physical_full is not None
            else popt[n_prefix:]
        )
        popt = np.concatenate([head_full, full_physical])
        _pcov_reduced = result.get("pcov", None)
        if _pcov_reduced is not None and _pcov_reduced.shape[0] == n_prefix + _n_phys_free:
            n_full = n_head_full + n_physical
            full_cov = np.zeros((n_full, n_full))
            free_idx = head_free_idx + [
                n_head_full + i for i, free in enumerate(_phys_mask_full) if free
            ]
            full_cov[np.ix_(free_idx, free_idx)] = np.asarray(_pcov_reduced)
            result["pcov"] = full_cov
        elif _pcov_reduced is not None:
            logger.warning(
                "Fixed or held parameters active but result['pcov'] shape "
                f"{_pcov_reduced.shape} does not match the expected reduced "
                f"size ({n_prefix + _n_phys_free}, {n_prefix + _n_phys_free}); "
                "leaving it unexpanded (downstream shape-mismatch fallback "
                "will apply)."
            )

    # =====================================================================
    # Anti-Degeneracy Defense System - INVERSE TRANSFORMATION
    # =====================================================================
    # Fixed scaling mode inverse transformation
    # Expand physical-only params back to per-angle format using fixed scaling arrays
    popt = inverse_transform_per_angle_params(
        popt=popt,
        result=result,
        n_phi=n_phi,
        use_fixed_scaling=use_fixed_scaling,
        use_averaged_scaling=use_averaged_scaling,
        use_constant=use_constant,
        fixed_contrast_per_angle=fixed_contrast_per_angle,
        fixed_offset_per_angle=fixed_offset_per_angle,
        logger=logger,
    )

    # Log gradient monitor summary if available
    if gradient_monitor is not None:
        gradient_monitor.log_summary()
        if gradient_monitor.collapse_detected:
            logger.warning("=" * 60)
            logger.warning("GRADIENT COLLAPSE WAS DETECTED DURING OPTIMIZATION")
            logger.warning(f"  Collapse events: {len(gradient_monitor.collapse_events)}")
            for event in gradient_monitor.collapse_events:
                logger.warning(f"    Iteration {event.iteration}: ratio={event.ratio:.6f}")
            logger.warning("=" * 60)

    # Get covariance (properly transformed from normalized space)
    # Priority: 1) pcov_transformed (from reparameterized space), 2) pcov, 3) identity fallback
    pcov = result.get("pcov_transformed", None)
    if pcov is None:
        pcov = result.get("pcov", None)
    if pcov is None or pcov.shape[0] != len(popt):
        logger.warning(
            f"Covariance size mismatch or unavailable: expected ({len(popt)}, {len(popt)}), "
            f"got {pcov.shape if pcov is not None else None}. Reporting NaN uncertainties "
            "(covariance_is_placeholder=True)."
        )
        pcov = np.full((len(popt), len(popt)), np.nan)
        covariance_is_placeholder_final = True

    # Enforce bounds on final parameters
    if bounds is not None:
        lower_bounds, upper_bounds = bounds
        # Whitened: already projected; clipping the expanded vector would untie the
        # pair, move a frozen value, or change a fixed value outside its bound.
        if not whitened_route:
            popt = np.clip(popt, lower_bounds, upper_bounds)

    # Check for parameters stuck at bounds with zero/near-zero uncertainty
    # This indicates the optimizer could not move these parameters away from bounds
    bound_stuck_warning = None
    if bounds is not None and is_laminar_flow:
        bound_stuck_params = _find_bound_stuck_params(popt, pcov, lower_bounds, upper_bounds, n_phi)

        if bound_stuck_params:
            logger.warning("=" * 80)
            logger.warning("PARAMETER BOUNDS WARNING")
            logger.warning("The following parameters are stuck at bounds with zero uncertainty:")
            for param_name, status, value, unc in bound_stuck_params:
                logger.warning(f"  {param_name}: {value:.6e} ({status}, uncertainty={unc:.2e})")
            logger.warning("")
            logger.warning("This may indicate:")
            logger.warning(
                "  1. The optimizer cannot find gradient information for these parameters"
            )
            logger.warning("  2. The initial guess was already at or near the bounds")
            logger.warning(
                "  3. The model is insensitive to these parameters with this data coverage"
            )
            logger.warning("")
            logger.warning("RECOMMENDED ACTIONS:")
            logger.warning(
                "  - Enable phi_filtering to use only angles near 0 and 90 deg for laminar flow"
            )
            logger.warning("  - Use multi-start optimization to explore multiple parameter basins")
            logger.warning("  - Check if gamma_dot_t0 ~ 0 means shear contribution is missing")
            logger.warning("=" * 80)

            # Store for info dict
            bound_stuck_warning = {
                "parameters_at_bounds": [
                    {
                        "name": name,
                        "status": status,
                        "value": float(val),
                        "uncertainty": float(unc),
                    }
                    for name, status, val, unc in bound_stuck_params
                ]
            }

    # Build info dict
    info: dict[str, Any] = {
        "success": result.get("success", False),
        "message": result.get("message", "Hybrid streaming optimization completed"),
        "nfev": result.get("function_evaluations", 0),
        "nit": lbfgs_epochs + gn_iterations,
        "final_loss": final_gn_cost if final_gn_cost != float("inf") else final_lbfgs_loss,
        "lbfgs_epochs": lbfgs_epochs,
        "gauss_newton_iterations": gn_iterations,
        "optimization_time": opt_time,
        "total_time": total_time,
        "method": "adaptive_hybrid_streaming",
        "hybrid_streaming_diagnostics": diagnostics,
        "covariance_is_placeholder": covariance_is_placeholder_final,
        "n_held_scaling": _n_held_expanded,  # held scaling slots are not parameters in the DOF
        "held_scaling_slots": None if _dense_hold is None else _dense_hold[0],
    }
    info["solve_applied_loss"] = solve_applied_loss
    if loss != "linear" and result.get("failure_reason"):
        # The keep-the-start guard's reason, for the wrapper to publish beside ``success``.
        info["failure_reason"] = result["failure_reason"]
        info["convergence_reason"] = result.get("convergence_reason")
    if loss != "linear" and "retained_objective" in result:
        # The full objective (penalty included) where the fit ended: ranking's eligibility check.
        info["retained_objective"] = result["retained_objective"]
    if (
        n_static_observed is None
        and not use_hierarchical
        and not is_laminar_flow
        and loss != "linear"
    ):
        # The plain robust solve's rows: after the diagonal filter and any sigma mask.
        n_static_observed = len(y_data)
    if n_static_observed is not None:
        info["n_observed"] = n_static_observed
    if no_observed_rows:
        info["success"] = False
        info["failure_reason"] = "no observations: every row is masked"
    if whitened_route:
        info["whitened"] = True
        info["n_params_effective"] = n_params_effective
        # Never info["status"]: NLSQ returns 0 for other stops too; the wrapper regrades it.
        info["convergence_status"] = whitened.streaming_convergence_status(result)
        info["convergence_reason"] = result.get("convergence_reason")
        info["hybrid_streaming_diagnostics"] = {
            **diagnostics,
            "solver_status": result.get("status"),
            "convergence_reason": result.get("convergence_reason"),
            "weighted_cost": end_cost,
            "start_weighted_cost": start_cost,
            "n_rows_dropped_sigma": n_rows_dropped_sigma,
        }

    # Add anti-degeneracy defense diagnostics
    info["anti_degeneracy"] = {
        "per_angle_mode": anti_degeneracy_components["per_angle_mode"],
        "use_constant": anti_degeneracy_components.get("use_constant", False),
        "use_fixed_scaling": use_fixed_scaling,
        "hierarchical_enabled": hierarchical_optimizer is not None,
        "adaptive_regularization_enabled": adaptive_regularizer is not None,
        "gradient_monitor_enabled": gradient_monitor is not None,
        "shear_weighting_enabled": shear_weighter is not None,
    }
    # T048: Add constant mode diagnostics
    if use_fixed_scaling:
        # Fixed scaling mode - per-angle values are fixed, not optimized
        assert fixed_contrast_per_angle is not None  # set when use_fixed_scaling is True
        assert fixed_offset_per_angle is not None  # set when use_fixed_scaling is True
        info["anti_degeneracy"]["fixed_scaling"] = {
            "param_reduction": f"{2 * n_phi} -> 0 (physical only)",
            "method": "quantile_estimation",
            "contrast_mean": float(np.nanmean(fixed_contrast_per_angle)),
            "contrast_range": [
                float(np.nanmin(fixed_contrast_per_angle)),
                float(np.nanmax(fixed_contrast_per_angle)),
            ],
            "offset_mean": float(np.nanmean(fixed_offset_per_angle)),
            "offset_range": [
                float(np.nanmin(fixed_offset_per_angle)),
                float(np.nanmax(fixed_offset_per_angle)),
            ],
        }
    elif use_averaged_scaling:
        # Auto averaged mode - averaged values are OPTIMIZED
        info["anti_degeneracy"]["averaged"] = {
            "param_reduction": f"{2 * n_phi} -> 2 (averaged scaling)",
            "method": (
                "weighted_least_squares_start"
                if used_least_squares_start
                else "quantile_estimation_averaged"
            ),
            # After inverse transform, popt[0] is first contrast (uniform)
            "contrast_optimized": float(popt[0]) if len(popt) > 0 else None,
            "offset_optimized": float(popt[n_phi]) if len(popt) > n_phi else None,
        }
    if hierarchical_optimizer is not None:
        info["anti_degeneracy"]["hierarchical"] = hierarchical_optimizer.get_diagnostics()
    # Its penalty is zero on the whitened route, so it is not reported as active there.
    if adaptive_regularizer is not None and not whitened_route:
        info["anti_degeneracy"]["regularization"] = adaptive_regularizer.get_diagnostics()
    if gradient_monitor is not None:
        if not whitened_route:
            info["anti_degeneracy"]["gradient_monitor"] = gradient_monitor.get_diagnostics()
        elif gradient_monitor.history:
            info["anti_degeneracy"]["gradient_monitor"] = gradient_monitor_diagnostics(
                gradient_monitor
            )
        else:
            logger.warning(
                "Gradient monitor was fed but recorded no observation; "
                "no gradient_monitor block is reported"
            )
    if shear_weighter is not None:
        info["anti_degeneracy"]["shear_weighting"] = shear_weighter.get_diagnostics()

    # Add bounds warning info if detected
    if bound_stuck_warning is not None:
        info["bound_stuck_warning"] = bound_stuck_warning

    # Check for shear collapse: gamma_dot_t0 essentially zero
    if is_laminar_flow and len(popt) > 2 * n_phi + 3:
        gamma_dot_t0_idx = 2 * n_phi + 3
        gamma_dot_t0_value = popt[gamma_dot_t0_idx]
        # Check if shear rate is effectively zero (< 1e-5 s^-1)
        if abs(gamma_dot_t0_value) < 1e-5:
            logger.warning("=" * 80)
            logger.warning("SHEAR COLLAPSE WARNING")
            logger.warning(f"gamma_dot_t0 = {gamma_dot_t0_value:.2e} s^-1 is effectively zero")
            logger.warning("")
            logger.warning("This means the shear contribution to g1 is negligible.")
            logger.warning("The model has effectively collapsed to static_isotropic mode.")
            logger.warning("")
            logger.warning("POSSIBLE CAUSES:")
            logger.warning("  1. Per-angle contrast/offset absorbed the shear signal")
            logger.warning("  2. Inconsistent initialization of per-angle vs physical params")
            logger.warning("  3. Physical parameters at bounds with weak gradient signal")
            logger.warning("  4. The data may genuinely have no measurable shear")
            logger.warning("")
            logger.warning("RECOMMENDED ACTIONS:")
            logger.warning("  - Enable multi-start optimization to explore parameter basins")
            logger.warning(
                "  - Check reduced chi-squared: if worse than expected, re-run optimization"
            )
            logger.warning("  - Verify per-angle contrast/offset are not varying excessively")
            logger.warning("  - Consider static_isotropic mode if shear is truly absent")
            logger.warning("=" * 80)
            info["shear_collapse_warning"] = {
                "gamma_dot_t0": float(gamma_dot_t0_value),
                "threshold": 1e-5,
                "message": "Shear contribution effectively zero",
            }

    if _dense_hold is not None:
        pcov = zero_held_covariance(pcov, _dense_hold[0])
    return popt, pcov, info
