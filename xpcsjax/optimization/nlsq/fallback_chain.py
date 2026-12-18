"""Fallback chain logic for NLSQ optimization strategy selection.

Extracted from wrapper.py to reduce file size and improve maintainability.

This module provides:
- OptimizationStrategy enum for strategy selection
- Strategy info retrieval for logging/diagnostics
- NLSQ result normalization across different return formats
- Fallback strategy chain (STREAMING -> CHUNKED -> LARGE -> STANDARD)
- Optimization execution with automatic fallback
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from enum import Enum
from typing import Any

import numpy as np

from xpcsjax.optimization.nlsq.chunked_gls import chunked_gls_strategy, flag_chunked_gls
from xpcsjax.optimization.nlsq.robust_loss import data_cost
from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)


def is_backend_budget_stop(result: Any) -> bool:
    """Return True when the backend reports an exhausted evaluation budget (``success=False``, status 0)."""
    return getattr(result, "success", None) is False and getattr(result, "status", None) == 0


def apply_backend_outcome(result: Any, info: dict[str, Any], status: str) -> str:
    """Fold a backend-declared outcome into ``info`` and the convergence status.

    Copies the evaluation count (``nfev``) and success flag into ``info`` when the result object
    carries them. A backend that reports ``success=False`` is never labelled converged: status
    ``0`` (evaluation budget exhausted) with a usable candidate becomes ``"max_iter"`` (kept, not
    escalated, never a success), any other backend failure becomes ``"failed"``. A result with no
    metadata (a plain ``(popt, pcov)`` tuple) keeps the caller's heuristic status.
    """
    nfev = getattr(result, "nfev", None)
    if isinstance(nfev, (int, np.integer)) and not isinstance(nfev, bool) and nfev >= 0:
        info.setdefault("nfev", int(nfev))
    success = getattr(result, "success", None)
    if success is None:
        return status
    info["success"] = bool(success)
    if bool(success) or status != "converged":
        return status
    code = getattr(result, "status", info.get("status"))
    return "max_iter" if code == 0 else "failed"


def is_allocation_failure(error: BaseException) -> bool:
    """Report a typed ``MemoryError`` or an out-of-memory / ``RESOURCE_EXHAUSTED`` message.

    Every fallback tier is denser than the one that ran out of memory, and a retry repeats the
    same allocation, so callers surface this condition instead of retrying or degrading.
    """
    text = str(error).lower()
    return isinstance(error, MemoryError) or "resource_exhausted" in text or "out of memory" in text


def data_residuals_at(
    residual_fn: Callable[..., np.ndarray],
    xdata: np.ndarray,
    ydata: np.ndarray,
    sigma: np.ndarray | None,
    params: np.ndarray,
) -> np.ndarray:
    """Return the data-only residual vector of ``residual_fn`` at ``params``.

    A stratified residual callable (it carries ``n_total_points``) is evaluated directly; a
    model callable is compared with ``ydata`` and weighted by ``sigma``.
    """
    probe = getattr(residual_fn, "fn", residual_fn)
    if hasattr(probe, "n_total_points"):
        return np.asarray(residual_fn(params))
    residuals = np.asarray(residual_fn(xdata, *params)) - np.asarray(ydata)
    if sigma is not None:
        residuals = residuals / np.asarray(sigma)
    return residuals


def _is_soft_failure(convergence_status: str) -> bool:
    """Detect a completed-but-unconverged strategy attempt.

    Shared escalation predicate: Finding #3 of the 2026-07-23
    debug-audit-fixes spec. Both the STREAMING branch's
    success=False->"partial" and the recovery branch's "failed" (a plain
    return from execute_with_recovery, not a raise) must escalate to the
    next fallback strategy exactly like a caught exception does, per
    :func:`execute_optimization_with_fallback`'s docstring ("degrades...
    until one succeeds or all are exhausted").
    """
    return convergence_status in ("partial", "failed")


class OptimizationStrategy(Enum):
    """Local optimization strategy enum for internal use.

    Note: This replaces the deprecated selection.py OptimizationStrategy.
    For new code, use NLSQStrategy from memory.py instead.
    """

    STANDARD = "standard"
    LARGE = "large"
    CHUNKED = "chunked"
    STREAMING = "streaming"


def _progress_block(config: Any) -> Any:
    from xpcsjax.optimization.nlsq.nlsq_settings import extract_nlsq_settings

    return extract_nlsq_settings(config).get("progress")


def solver_progress_options(
    progress_cfg: Any, default_verbose: int, default_show_progress: bool
) -> tuple[int, bool]:
    """Apply the user's ``optimization.nlsq.progress`` controls to a solver call.

    ``progress_cfg`` is the raw ``progress`` mapping (``enable`` / ``verbose``) or ``None``.
    Without it the defaults pass through unchanged. ``enable: false`` or ``verbose: 0`` silences
    the iteration table and the progress bar; a smaller positive ``verbose`` lowers the level but
    never raises it above the default.
    """
    if not isinstance(progress_cfg, dict):
        return default_verbose, default_show_progress
    verbose = default_verbose
    raw_verbose = progress_cfg.get("verbose")
    if raw_verbose is not None:
        try:
            verbose = max(0, min(int(raw_verbose), default_verbose))
        except (TypeError, ValueError, OverflowError):
            logger.warning(
                "progress.verbose=%r is not an integer; keeping the default", raw_verbose
            )
    from xpcsjax.optimization.nlsq.heterodyne_config import safe_bool

    enabled = safe_bool(progress_cfg.get("enable"), True)  # quoted "false" is off, unset is on
    if not enabled:
        verbose = 0
    return verbose, bool(default_show_progress and enabled and verbose > 0)


def _get_strategy_info(strategy: OptimizationStrategy) -> dict:
    """Get information about a strategy for logging/diagnostics."""
    info = {
        OptimizationStrategy.STANDARD: {
            "name": "Standard",
            "supports_progress": False,
        },
        OptimizationStrategy.LARGE: {
            "name": "Large",
            "supports_progress": True,
        },
        OptimizationStrategy.CHUNKED: {
            "name": "Chunked",
            "supports_progress": True,
        },
        OptimizationStrategy.STREAMING: {
            "name": "Streaming",
            "supports_progress": True,
        },
    }
    return info.get(strategy, {"name": "Unknown", "supports_progress": False})


def get_fallback_strategy(
    current_strategy: OptimizationStrategy,
) -> OptimizationStrategy | None:
    """Get fallback strategy when current strategy fails.

    Implements the degradation chain
    ``STREAMING -> CHUNKED -> LARGE -> STANDARD -> None``.

    Parameters
    ----------
    current_strategy : OptimizationStrategy
        Strategy that failed.

    Returns
    -------
    OptimizationStrategy | None
        Next strategy to try, or None if no fallback is available.
    """
    fallback_chain = {
        OptimizationStrategy.STREAMING: OptimizationStrategy.CHUNKED,
        OptimizationStrategy.CHUNKED: OptimizationStrategy.LARGE,
        OptimizationStrategy.LARGE: OptimizationStrategy.STANDARD,
        OptimizationStrategy.STANDARD: None,  # No further fallback
    }
    return fallback_chain.get(current_strategy)


def handle_nlsq_result(
    result: Any,
    strategy: OptimizationStrategy,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Normalize NLSQ return values to consistent format.

    NLSQ has inconsistent return types across different functions:
    - curve_fit: Returns tuple (popt, pcov) OR CurveFitResult object
    - curve_fit_large: Returns tuple (popt, pcov) OR OptimizeResult object
    - StreamingOptimizer.fit: Returns dict with 'x', 'pcov', 'streaming_diagnostics'

    This function normalizes all these formats to a consistent
    ``(popt, pcov, info)`` tuple.

    Parameters
    ----------
    result : Any
        Return value from an NLSQ optimization call.
    strategy : OptimizationStrategy
        Optimization strategy used (for logging/diagnostics).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, dict]
        ``(popt, pcov, info)`` where ``popt`` is the optimized parameters,
        ``pcov`` is the covariance matrix (identity if missing), and ``info``
        is a dict of additional information (empty if not available).

    Raises
    ------
    AttributeError
        If an object result has neither an ``x`` nor a ``popt`` attribute.
    TypeError
        If the result format is unrecognized or a tuple has an unexpected
        length.
    """
    _logger = get_logger(__name__)

    # Case 1: Dict (from StreamingOptimizer)
    if isinstance(result, dict):
        popt = np.asarray(result.get("x", result.get("popt")))
        _raw_pcov = result.get("pcov")
        # Missing covariance is UNKNOWN (all-NaN + flag), never an identity.
        pcov = (
            np.asarray(_raw_pcov)
            if _raw_pcov is not None
            else np.full((len(popt), len(popt)), np.nan)
        )
        info = {
            "covariance_is_placeholder": _raw_pcov is None,
            "streaming_diagnostics": result.get("streaming_diagnostics", {}),
            "success": result.get("success", False),
            "message": result.get("message", ""),
            "best_loss": result.get("best_loss", None),
            "final_epoch": result.get("final_epoch", None),
        }
        _logger.debug(f"Normalized StreamingOptimizer dict result (strategy: {strategy.value})")
        return popt, pcov, info

    # Case 2: Tuple with 2 or 3 elements
    if isinstance(result, tuple):
        if len(result) == 2:
            # (popt, pcov) - most common case
            popt, pcov = result
            info = {}
            _logger.debug(f"Normalized (popt, pcov) tuple (strategy: {strategy.value})")
        elif len(result) == 3:
            # (popt, pcov, info) - from curve_fit with full_output=True
            popt, pcov, info = result
            # Ensure info is a dict
            if not isinstance(info, dict):
                _logger.warning(f"Info object is not a dict: {type(info)}. Converting to dict.")
                info = {"raw_info": info}
            _logger.debug(f"Normalized (popt, pcov, info) tuple (strategy: {strategy.value})")
        else:
            raise TypeError(
                f"Unexpected tuple length: {len(result)}. "
                f"Expected 2 (popt, pcov) or 3 (popt, pcov, info). "
                f"Got: {result}"
            )
        return np.asarray(popt), np.asarray(pcov), info

    # Case 3: Object with attributes (CurveFitResult, OptimizeResult, etc.)
    if hasattr(result, "x") or hasattr(result, "popt"):
        # Extract popt
        popt_raw = getattr(result, "x", getattr(result, "popt", None))
        if popt_raw is None:
            raise AttributeError(
                f"Result object has neither 'x' nor 'popt' attribute. "
                f"Available attributes: {dir(result)}"
            )
        popt = np.asarray(popt_raw)

        # Extract pcov
        pcov_raw = getattr(result, "pcov", None)
        if pcov_raw is None:
            _logger.warning("No pcov attribute in result object; covariance unknown (NaN).")
            pcov = np.full((len(popt), len(popt)), np.nan)
        else:
            pcov = np.asarray(pcov_raw)

        # Extract info dict
        info = {"covariance_is_placeholder": pcov_raw is None}
        # Common attributes to extract
        for attr in [
            "message",
            "success",
            "nfev",
            "njev",
            "fun",
            "jac",
            "optimality",
            "status",
        ]:
            if hasattr(result, attr):
                info[attr] = getattr(result, attr)

        # Check for 'info' attribute (some objects nest additional info)
        if hasattr(result, "info") and isinstance(result.info, dict):
            info.update(result.info)

        _logger.debug(
            f"Normalized object result (type: {type(result).__name__}, strategy: {strategy.value})"
        )
        return np.asarray(popt), np.asarray(pcov), info

    # Case 4: Unrecognized format
    raise TypeError(
        f"Unrecognized NLSQ result format: {type(result)}. "
        f"Expected tuple, dict, or object with 'x'/'popt' attributes. "
        f"Available attributes: {dir(result) if hasattr(result, '__dict__') else 'N/A'}"
    )


def execute_optimization_with_fallback(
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
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    enable_recovery: bool,
    execute_with_recovery_fn: Callable,
    fit_with_hybrid_streaming_fn: Callable,
    streaming_available: bool,
    curve_fit_fn: Callable,
    curve_fit_large_fn: Callable,
    fast_mode: bool = False,
    callback: Callable | None = None,
    sigma: np.ndarray | None = None,
    convergence: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any], list[str], str]:
    """Execute optimization with automatic strategy fallback.

    Tries the selected strategy first, then degrades to simpler strategies via
    :func:`get_fallback_strategy` until one succeeds or all are exhausted.

    Parameters
    ----------
    strategy : OptimizationStrategy
        Initial strategy to attempt.
    wrapped_residual_fn : Callable
        Residual function passed to the NLSQ solvers.
    xdata, ydata : np.ndarray
        Independent and dependent data arrays.
    validated_params : np.ndarray
        Validated initial parameter guess.
    nlsq_bounds : tuple[np.ndarray, np.ndarray] | None
        Parameter bounds as ``(lower, upper)``, or None.
    loss_name : str
        Loss function name.
    x_scale_value : float | str
        Parameter scaling value (or ``"jac"``-style string) for NLSQ.
    config : Any
        NLSQ configuration object.
    start_time : float
        Optimization start time (for elapsed-time reporting on failure).
    log : logging.Logger | logging.LoggerAdapter
        Logger instance.
    enable_recovery : bool
        Whether to route through ``execute_with_recovery_fn``.
    execute_with_recovery_fn : Callable
        Recovery-enabled execution function.
    fit_with_hybrid_streaming_fn : Callable
        Hybrid-streaming fit function (used for the STREAMING strategy).
    streaming_available : bool
        Whether the streaming backend is available.
    curve_fit_fn : Callable
        NLSQ standard ``curve_fit`` callable.
    curve_fit_large_fn : Callable
        NLSQ large-dataset ``curve_fit`` callable.
    fast_mode : bool, optional
        Reserved fast-mode flag.
    callback : Callable | None, optional
        Per-iteration L4 monitor callback (strictly observational).
    sigma : np.ndarray | None, optional
        Per-point uncertainty forwarded to the standard/large curve_fit calls
        and the recovery executor (root-cause fix: previously computed by the
        caller and silently dropped here). Not forwarded to the STREAMING
        (hybrid-streaming) branch, which has no sigma support yet.
    convergence : dict[str, float] | None, optional
        Resolved ``gtol``/``ftol``/``xtol``/``max_nfev`` overlaid on the
        no-recovery solves' defaults (1e-6 / 1e-6 / 5000; ``xtol`` only when
        given). The recovery path receives its own scaling and is unaffected.

    Returns
    -------
    tuple
        ``(popt, pcov, info, recovery_actions, convergence_status)``.

    Raises
    ------
    RuntimeError
        If every strategy in the fallback chain fails.
    """
    current_strategy = strategy
    strategy_attempts: list[OptimizationStrategy] = []
    _conv_kw: dict[str, Any] = {
        "gtol": 1e-6,
        "ftol": 1e-6,
        "max_nfev": 5000,
        **(convergence or {}),
    }

    while current_strategy is not None:
        try:
            strategy_info = _get_strategy_info(current_strategy)
            _solver_verbose, _solver_show = solver_progress_options(
                _progress_block(config), 2, strategy_info["supports_progress"]
            )
            log.info(f"Attempting optimization with {current_strategy.value} strategy...")

            if current_strategy == OptimizationStrategy.STREAMING and streaming_available:
                if not hasattr(config, "hybrid_normalize"):
                    # fit_with_hybrid_streaming_optimizer reads NLSQConfig.hybrid_*
                    # fields, but the wrapper hands this chain its ConfigManager.
                    # That call has always died with an AttributeError and fallen
                    # through to the next tier; say so instead of attempting it.
                    # (Very large datasets take the dedicated stratified
                    # hybrid-streaming route before this chain is reached.)
                    raise RuntimeError(
                        "the generic hybrid-streaming tier is not supported for this "
                        "config object; falling back to the next strategy"
                    )
                log.info("Using NLSQ AdaptiveHybridStreamingOptimizer for large datasets...")

                # The wrapper's callable is a MODEL f(x, *p) -> y and the tier reads a plain
                # callable as a residual: under a robust loss say so and hand over sigma, so the
                # solve minimizes rho(((y - f) / sigma) ** 2) like every other tier. ``linear``
                # keeps the call as it was.
                _robust_kw: dict[str, Any] = (
                    {}
                    if loss_name == "linear"
                    else {"sigma": sigma, "residual_is_prediction": True}
                )
                popt, pcov, info = fit_with_hybrid_streaming_fn(
                    residual_fn=wrapped_residual_fn,
                    xdata=xdata,
                    ydata=ydata,
                    initial_params=validated_params,
                    bounds=nlsq_bounds,
                    logger=log,
                    nlsq_config=config,
                    loss=loss_name,
                    **_robust_kw,
                )
                recovery_actions = info.get("recovery_actions", [])
                convergence_status = (
                    "failed"
                    if info.get("failure_reason")
                    else "converged"
                    if info.get("success", False)
                    else "partial"
                )
                if _is_soft_failure(convergence_status):
                    raise RuntimeError(
                        f"STREAMING strategy completed without converging "
                        f"(convergence_status={convergence_status!r}); escalating"
                    )

            elif enable_recovery:
                popt, pcov, info, recovery_actions, convergence_status = execute_with_recovery_fn(
                    residual_fn=wrapped_residual_fn,
                    xdata=xdata,
                    ydata=ydata,
                    initial_params=validated_params,
                    bounds=nlsq_bounds,
                    strategy=current_strategy,
                    logger=log,
                    loss_name=loss_name,
                    x_scale_value=x_scale_value,
                    callback=callback,
                    sigma=sigma,
                )
                if _is_soft_failure(convergence_status):
                    raise RuntimeError(
                        f"{current_strategy.value} strategy (recovery path) completed "
                        f"without converging (convergence_status={convergence_status!r}); "
                        "escalating"
                    )
            else:
                use_large = current_strategy != OptimizationStrategy.STANDARD

                if use_large:
                    x_scale_large: np.ndarray | float | str
                    if isinstance(x_scale_value, (int, float)):
                        x_scale_large = np.abs(validated_params) + 1e-3
                        log.info(
                            f"Replacing scalar x_scale={x_scale_value} with magnitude-based scaling"
                        )
                    else:
                        # ndarray (per-parameter scaling) or a solver keyword like
                        # "jac" (the default) — both are valid x_scale values on
                        # their own; only a bare numeric scalar needs conversion.
                        x_scale_large = x_scale_value

                    # Not recovery.py's import at module level: it imports this module.
                    from xpcsjax.optimization.nlsq.recovery import capture_dropped_chunks

                    _large_strategy = chunked_gls_strategy(
                        stability="auto",
                        rescale_data=False,
                        loss=loss_name,
                        x_scale=x_scale_large,
                        **_conv_kw,
                        verbose=_solver_verbose,
                    )
                    # curve_fit_large has no ``full_output`` (it raises on the chunked
                    # path and returns five values in memory); chunks NLSQ leaves out
                    # are read where it finalises the fit, as recovery.py does.
                    with capture_dropped_chunks() as dropped_chunks:
                        result = curve_fit_large_fn(
                            wrapped_residual_fn,
                            xdata,
                            ydata,
                            p0=validated_params.tolist(),
                            sigma=sigma,
                            bounds=nlsq_bounds if nlsq_bounds is not None else (-np.inf, np.inf),
                            show_progress=_solver_show,
                            strategy=_large_strategy,
                        )
                    popt, pcov, info = handle_nlsq_result(result, current_strategy)
                    if dropped_chunks:
                        info["dropped_chunks"] = list(dropped_chunks)
                    flag_chunked_gls(info, _large_strategy, len(ydata))
                else:
                    from xpcsjax.optimization.nlsq.gradient_monitor import (
                        _get_debug_curvefit_callback,
                    )

                    _std_kwargs: dict = dict(
                        sigma=sigma,
                        bounds=nlsq_bounds if nlsq_bounds is not None else (-np.inf, np.inf),
                        loss=loss_name,
                        x_scale=x_scale_value,
                        **_conv_kw,
                        verbose=0,
                        stability="auto",
                        rescale_data=False,
                    )
                    if callback is not None and "callback" not in _std_kwargs:
                        # Real L4 per-iteration monitor callback (strictly
                        # observational); precedence over the Task-0 debug seam.
                        _std_kwargs["callback"] = callback
                    _dbg_cb = _get_debug_curvefit_callback()
                    if _dbg_cb is not None and "callback" not in _std_kwargs:
                        _std_kwargs["callback"] = _dbg_cb
                    result = curve_fit_fn(
                        wrapped_residual_fn,
                        xdata,
                        ydata,
                        p0=validated_params.tolist(),
                        **_std_kwargs,
                    )
                    popt, pcov = result
                    info = {}

                log.info("NLSQ Result Analysis:")
                log.info(f"  p0 (initial):  {validated_params}")
                log.info(f"  popt (fitted): {popt}")
                log.info(f"  bounds lower:  {nlsq_bounds[0] if nlsq_bounds else 'None'}")
                log.info(f"  bounds upper:  {nlsq_bounds[1] if nlsq_bounds else 'None'}")
                log.info(f"  pcov diagonal: {np.diag(pcov)}")

                params_unchanged = np.allclose(popt, validated_params, rtol=1e-10, atol=1e-14)
                uncertainties_zero = np.any(np.abs(np.diag(pcov)) < 1e-15)

                if params_unchanged:
                    log.warning(
                        "Optimization failure: Parameters unchanged from initial guess!\n"
                        "   This suggests curve_fit returned immediately without optimizing.\n"
                        "   Possible causes: (1) Already at optimum, (2) Singular Jacobian, (3) Bounds too tight"
                    )

                if uncertainties_zero:
                    zero_unc_indices = np.where(np.abs(np.diag(pcov)) < 1e-15)[0]
                    log.warning(
                        f"Degenerate covariance: Zero uncertainties for parameters at indices {zero_unc_indices}\n"
                        f"   pcov diagonal: {np.diag(pcov)}\n"
                        f"   This indicates singular/ill-conditioned Jacobian matrix.\n"
                        f"   Affected parameters may not have been optimized properly."
                    )

                recovery_actions = []
                # Same candidate validation as recovery.py: under a non-linear loss a fit whose
                # parameters, native cost or data-only residual are not finite is not accepted.
                _native = getattr(result, "cost", None)
                _ineligible = loss_name != "linear" and not np.isfinite(
                    data_cost(
                        popt,
                        None if _native is None else float(_native),
                        lambda p: data_residuals_at(wrapped_residual_fn, xdata, ydata, sigma, p),
                        loss_name,
                    )
                )
                # Honest status: a detected stagnation on the final attempt is a
                # failure, not a convergence (mirrors recovery.py).
                if _ineligible:
                    log.warning("Fitted candidate has no finite configured cost; reporting failed.")
                    convergence_status = "failed"
                elif is_backend_budget_stop(result) and np.all(np.isfinite(popt)):
                    convergence_status = apply_backend_outcome(result, info, "converged")
                elif params_unchanged or uncertainties_zero:
                    convergence_status = "failed"
                else:
                    convergence_status = apply_backend_outcome(result, info, "converged")

                if _is_soft_failure(convergence_status):
                    raise RuntimeError(
                        f"{current_strategy.value} strategy (no-recovery path) completed "
                        f"without converging (convergence_status={convergence_status!r}); "
                        "escalating"
                    )

            # Every tier minimizes the configured loss: the hybrid streaming backend through the
            # wrapped model (``robust_streaming_model``), the others natively.
            info["loss_aware"] = True
            if strategy_attempts:
                recovery_actions.append(f"strategy_fallback_to_{current_strategy.value}")
                log.info(
                    f"Successfully optimized with fallback strategy: {current_strategy.value}\n"
                    f"  Previous attempts: {[s.value for s in strategy_attempts]}"
                )
            break

        except (
            MemoryError,
            ValueError,
            RuntimeError,
            TypeError,
            AttributeError,
            OSError,
        ) as e:
            if is_allocation_failure(e):
                raise
            strategy_attempts.append(current_strategy)

            fallback_strategy = get_fallback_strategy(current_strategy)

            if fallback_strategy is not None:
                log.warning(
                    f"Strategy {current_strategy.value} failed: {str(e)[:100]}\n"
                    f"  Attempting fallback to {fallback_strategy.value} strategy..."
                )
                current_strategy = fallback_strategy
            else:
                execution_time = time.time() - start_time
                log.error(
                    f"All strategies failed after {execution_time:.2f}s\n"
                    f"  Attempted: {[s.value for s in strategy_attempts]}\n"
                    f"  Final error: {e}"
                )

                if isinstance(e, RuntimeError) and (
                    "Recovery actions" in str(e) or "Suggestions" in str(e)
                ):
                    raise
                raise RuntimeError(
                    f"Optimization failed with all strategies: {[s.value for s in strategy_attempts]}"
                ) from e

    return popt, pcov, info, recovery_actions, convergence_status
