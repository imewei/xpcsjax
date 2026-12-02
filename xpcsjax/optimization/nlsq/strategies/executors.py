"""Optimization Strategy Executors for NLSQ.

This module implements the Strategy pattern for different optimization approaches,
enabling cleaner code organization and easier testing.

Extracted from wrapper.py as part of refactoring (Dec 2025).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

from xpcsjax.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

# Module-level logger for threshold warnings
_module_logger = get_logger(__name__)

# T040: Configurable threshold for slow operations (default 10s per FR-020)
SLOW_OPERATION_THRESHOLD_S = 10.0

# Import NLSQ functions
from nlsq import curve_fit, curve_fit_large  # noqa: E402

from xpcsjax.optimization.nlsq.recovery import capture_dropped_chunks  # noqa: E402

# Try importing AdaptiveHybridStreamingOptimizer (available in recent NLSQ)
# The old StreamingOptimizer was removed in a recent NLSQ release
try:
    from nlsq import AdaptiveHybridStreamingOptimizer, HybridStreamingConfig

    STREAMING_AVAILABLE = True  # For backwards compatibility
except ImportError:
    STREAMING_AVAILABLE = False
    AdaptiveHybridStreamingOptimizer = None
    HybridStreamingConfig = None


@dataclass
class ExecutionResult:
    """Result from optimization execution.

    Attributes
    ----------
    popt : np.ndarray
        Optimized parameters.
    pcov : np.ndarray
        Parameter covariance matrix.
    info : dict
        Additional optimization information.
    recovery_actions : list of str
        Recovery actions taken during the solve.
    convergence_status : str
        One of ``'converged'``, ``'partial'``, or ``'failed'``.
    """

    popt: np.ndarray
    pcov: np.ndarray
    info: dict[str, Any]
    recovery_actions: list[str]
    convergence_status: str


class OptimizationExecutor(ABC):
    """Abstract base class for optimization strategy executors.

    Implements the Strategy pattern for different optimization approaches.
    Each concrete implementation handles a specific optimization method.
    """

    @abstractmethod
    def execute(
        self,
        residual_fn: Callable[..., Any],
        xdata: np.ndarray,
        ydata: np.ndarray,
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        loss_name: str,
        x_scale_value: float | np.ndarray | str,
        logger: Any,
    ) -> ExecutionResult:
        """Execute optimization with the specific strategy.

        Parameters
        ----------
        residual_fn : callable
            Residual function to minimize.
        xdata : np.ndarray
            Independent variable data.
        ydata : np.ndarray
            Dependent variable data (observations).
        initial_params : np.ndarray
            Initial parameter guess.
        bounds : tuple of np.ndarray or None
            Parameter bounds as ``(lower, upper)``.
        loss_name : str
            Loss function name (e.g. ``'soft_l1'``).
        x_scale_value : float or np.ndarray or str
            Parameter scaling for the trust region.
        logger : Any
            Logger instance.

        Returns
        -------
        ExecutionResult
            Optimized parameters and diagnostics.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Strategy name for logging."""
        pass

    @property
    @abstractmethod
    def supports_progress(self) -> bool:
        """Whether this strategy supports progress bars."""
        pass


class StandardExecutor(OptimizationExecutor):
    """Standard curve_fit optimization for small datasets (<1M points).

    Uses scipy.optimize.curve_fit through the NLSQ wrapper.
    Fast for small datasets, but doesn't handle large datasets efficiently.
    """

    @property
    def name(self) -> str:
        """Strategy name for logging."""
        return "standard"

    @property
    def supports_progress(self) -> bool:
        """Whether this strategy supports progress bars (it does not)."""
        return False

    def execute(
        self,
        residual_fn: Callable[..., Any],
        xdata: np.ndarray,
        ydata: np.ndarray,
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        loss_name: str,
        x_scale_value: float | np.ndarray | str,
        logger: Any,
    ) -> ExecutionResult:
        """Execute standard curve_fit optimization."""
        logger.debug("Using standard curve_fit")
        _start_time = time.perf_counter()

        # Use parameter magnitude-based scaling for numerical stability
        if isinstance(x_scale_value, (int, float)) or (
            isinstance(x_scale_value, str) and x_scale_value == "jac"
        ):
            x_scale = np.abs(initial_params) + 1e-3
        elif isinstance(x_scale_value, np.ndarray):
            x_scale = x_scale_value
        else:
            x_scale = np.abs(initial_params) + 1e-3

        try:
            fit_result = curve_fit(
                residual_fn,
                xdata,
                ydata,
                p0=initial_params.tolist(),
                bounds=bounds if bounds is not None else (-np.inf, np.inf),
                loss=loss_name,
                x_scale=x_scale,
                gtol=1e-6,
                ftol=1e-6,
                max_nfev=5000,
                verbose=0,
                stability="auto",  # Enable memory management and stability
                rescale_data=False,  # xdata is indices, not physical data
                tr_solver="exact",  # Model uses closure data, not xdata
            )

            _duration = time.perf_counter() - _start_time
            # T040: Log operations exceeding threshold at DEBUG level
            if _duration > SLOW_OPERATION_THRESHOLD_S:
                logger.debug(
                    f"[SLOW_OP] standard curve_fit took {_duration:.2f}s "
                    f"(threshold: {SLOW_OPERATION_THRESHOLD_S}s)"
                )

            popt, pcov = fit_result
            info = {
                # The backend's verdict (False e.g. when max_nfev is exhausted).
                "success": bool(getattr(fit_result, "success", True)),
                "strategy": "standard",
                "duration_s": _duration,
            }
            return ExecutionResult(
                popt=np.asarray(popt),
                pcov=np.asarray(pcov),
                info=info,
                recovery_actions=[],
                convergence_status="converged" if info["success"] else "failed",
            )

        except (ValueError, RuntimeError, TypeError, OSError, MemoryError) as e:
            logger.error(f"Standard optimization failed: {e}")
            raise


class LargeDatasetExecutor(OptimizationExecutor):
    """Large dataset optimization using curve_fit_large.

    Uses NLSQ's memory-efficient curve_fit_large function for datasets
    that exceed memory limits with standard curve_fit.
    """

    @property
    def name(self) -> str:
        """Strategy name for logging."""
        return "large"

    @property
    def supports_progress(self) -> bool:
        """Whether this strategy supports progress bars (it does)."""
        return True

    def execute(
        self,
        residual_fn: Callable[..., Any],
        xdata: np.ndarray,
        ydata: np.ndarray,
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        loss_name: str,
        x_scale_value: float | np.ndarray | str,
        logger: Any,
    ) -> ExecutionResult:
        """Execute large dataset optimization."""
        logger.debug("Using curve_fit_large for memory-efficient optimization")

        # Use parameter magnitude-based scaling
        if isinstance(x_scale_value, (int, float)):
            x_scale = np.abs(initial_params) + 1e-3
            logger.info(f"Replacing scalar x_scale={x_scale_value} with magnitude-based scaling")
        elif isinstance(x_scale_value, np.ndarray):
            x_scale = x_scale_value
        else:
            x_scale = np.abs(initial_params) + 1e-3

        # Convert bounds to list format to avoid numpy array comparison issues in nlsq
        if bounds is not None:
            bounds_for_nlsq = (bounds[0].tolist(), bounds[1].tolist())
        else:
            bounds_for_nlsq = (-np.inf, np.inf)

        try:
            with capture_dropped_chunks() as dropped_chunks:
                result = curve_fit_large(
                    residual_fn,
                    xdata,
                    ydata,
                    p0=initial_params.tolist(),
                    bounds=bounds_for_nlsq,
                    loss=loss_name,
                    x_scale=x_scale,
                    gtol=1e-6,
                    ftol=1e-6,
                    max_nfev=5000,
                    verbose=0,
                    show_progress=True,
                    stability="auto",  # Enable memory management and stability
                    tr_solver="exact",  # Model uses closure data, not xdata
                )

            # Handle different return formats from curve_fit_large
            if isinstance(result, tuple):
                popt, pcov = result[0], result[1]
                info = result[2] if len(result) > 2 else {}
            else:
                # OptimizeResult object
                popt = result.x
                _no_pcov = not hasattr(result, "pcov")
                if _no_pcov:
                    # Missing covariance is UNKNOWN: all-NaN + placeholder flag,
                    # never an identity whose sqrt(diag) reads as sigma = 1.0.
                    _module_logger.warning(
                        "OptimizeResult has no pcov attribute; covariance unknown "
                        "(NaN, covariance_is_placeholder=True)."
                    )
                    pcov = np.full((len(popt), len(popt)), np.nan)
                else:
                    pcov = result.pcov
                # Capture the solver's own verdict instead of discarding it: an
                # OptimizeResult carries .success / .status, and dropping them
                # let a failed solve be re-stamped "converged" downstream.
                info = {
                    "nfev": getattr(result, "nfev", 0),
                    "success": bool(getattr(result, "success", False)),
                    "status": getattr(result, "status", 0),
                    "covariance_is_placeholder": _no_pcov,
                }

            # Tuple-return path (curve_fit_large): a normal return without an
            # explicit success flag means the solve completed — infer success.
            info.setdefault("success", True)
            info["strategy"] = "large"
            if dropped_chunks:
                # Chunks left out of the fit: not converged, as in recovery.py.
                info["dropped_chunks"] = list(dropped_chunks)
                info["success"] = False

            return ExecutionResult(
                popt=np.asarray(popt),
                pcov=np.asarray(pcov),
                info=info,
                recovery_actions=[],
                convergence_status="converged" if info.get("success", False) else "partial",
            )

        except (ValueError, RuntimeError, TypeError, OSError, MemoryError) as e:
            logger.error(f"Large dataset optimization failed: {e}")
            raise


class StreamingExecutor(OptimizationExecutor):
    """Streaming optimization for unlimited dataset sizes.

    Uses NLSQ's AdaptiveHybridStreamingOptimizer for datasets that are too large
    to fit in memory. Supports checkpointing and recovery.

    .. note:: The old StreamingOptimizer was removed in a recent NLSQ release.
        This executor now uses AdaptiveHybridStreamingOptimizer which provides
        better convergence and parameter estimation.
    """

    def __init__(self, checkpoint_config: dict[str, Any] | None = None):
        """Initialize streaming executor.

        Parameters
        ----------
        checkpoint_config : dict, optional
            Configuration for checkpointing and hybrid streaming. ``None``
            defaults to an empty dict.
        """
        self.checkpoint_config = checkpoint_config or {}

    @property
    def name(self) -> str:
        """Strategy name for logging."""
        return "streaming"

    @property
    def supports_progress(self) -> bool:
        """Whether this strategy supports progress bars (it does)."""
        return True

    def execute(
        self,
        residual_fn: Callable[..., Any],
        xdata: np.ndarray,
        ydata: np.ndarray,
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        loss_name: str,
        x_scale_value: float | np.ndarray | str,
        logger: Any,
    ) -> ExecutionResult:
        """Execute streaming optimization using AdaptiveHybridStreamingOptimizer.

        Notes
        -----
        Only a residual function exposing ``jax_residual`` (the stratified,
        full-batch residual) is supported. A plain callable is wrapped as
        ``ydata - residual_fn(x, *params)`` against the FULL ``ydata``, which is
        only meaningful when the optimizer evaluates one full-batch chunk; it is
        not a chunk-local model. No in-package code path uses this executor.
        """
        if not STREAMING_AVAILABLE:
            raise RuntimeError(
                "AdaptiveHybridStreamingOptimizer not available. Upgrade NLSQ: pip install --upgrade nlsq"
            )

        logger.info("Using NLSQ AdaptiveHybridStreamingOptimizer for large dataset...")

        # Configure hybrid streaming
        config = HybridStreamingConfig(
            chunk_size=self.checkpoint_config.get("chunk_size", 10000),
            warmup_iterations=self.checkpoint_config.get("warmup_iterations", 200),
            max_warmup_iterations=self.checkpoint_config.get("max_warmup_iterations", 500),
            gauss_newton_max_iterations=self.checkpoint_config.get(
                "gauss_newton_max_iterations", 100
            ),
            gauss_newton_tol=self.checkpoint_config.get("gauss_newton_tol", 1e-8),
            normalize=self.checkpoint_config.get("normalize", True),
            normalization_strategy=self.checkpoint_config.get("normalization_strategy", "bounds"),
        )

        optimizer = AdaptiveHybridStreamingOptimizer(config)

        # AdaptiveHybridStreamingOptimizer.fit expects a MODEL function
        # func(x, *params) -> predictions plus a data_source tuple, NOT a
        # residual fn. Our residual_fn computes y - predictions, so
        # predictions = y - residual. Mirror fit_with_hybrid_streaming_optimizer
        # (audit C8: the old positional call collided on `p0`).
        if hasattr(residual_fn, "jax_residual"):

            def model_fn(x: Any, *params: float) -> Any:
                residuals = residual_fn.jax_residual(jnp.asarray(params))
                return ydata - residuals

        else:

            def model_fn(x: Any, *params: float) -> Any:
                residuals = residual_fn(x, *params)
                return ydata - residuals

        try:
            result = optimizer.fit(
                data_source=(xdata, ydata),
                func=model_fn,
                p0=initial_params,
                bounds=bounds,
                sigma=None,
            )

            info = {
                "success": result.get("success", False),
                "strategy": "hybrid_streaming",
                "iterations": result.get("nit", 0),
                "streaming_diagnostics": result.get("streaming_diagnostics", {}),
            }

            popt = np.asarray(result["x"])
            if "pcov" not in result:
                # Missing covariance is UNKNOWN: all-NaN + placeholder flag.
                _module_logger.warning(
                    "Streaming optimizer result has no 'pcov' key; covariance unknown "
                    "(NaN, covariance_is_placeholder=True)."
                )
                pcov = np.full((len(popt), len(popt)), np.nan)
                info["covariance_is_placeholder"] = True
            else:
                pcov = np.asarray(result["pcov"])

            return ExecutionResult(
                popt=popt,
                pcov=np.asarray(pcov),
                info=info,
                recovery_actions=[],
                convergence_status="converged" if info["success"] else "partial",
            )

        except (ValueError, RuntimeError, TypeError, OSError, MemoryError) as e:
            logger.error(f"Hybrid streaming optimization failed: {e}")
            raise


def get_executor(
    strategy_name: str,
    checkpoint_config: dict[str, Any] | None = None,
) -> OptimizationExecutor:
    """Get the executor instance for a named optimization strategy.

    Parameters
    ----------
    strategy_name : str
        Name of the strategy: ``'standard'``, ``'large'``, ``'chunked'`` (an
        alias of ``'large'``), or ``'streaming'``.
    checkpoint_config : dict, optional
        Configuration for streaming checkpoints (passed only to the streaming
        executor).

    Returns
    -------
    OptimizationExecutor
        Executor instance for the requested strategy.

    Raises
    ------
    ValueError
        If ``strategy_name`` is not a recognized strategy.

    Examples
    --------
    >>> executor = get_executor("standard")
    >>> executor.name
    'standard'
    """
    executors = {
        "standard": StandardExecutor,
        "large": LargeDatasetExecutor,
        "chunked": LargeDatasetExecutor,  # Same as large
        "streaming": lambda: StreamingExecutor(checkpoint_config),
    }

    if strategy_name not in executors:
        raise ValueError(f"Unknown strategy: {strategy_name}. Available: {list(executors.keys())}")

    executor_class = executors[strategy_name]
    if callable(executor_class) and not isinstance(executor_class, type):
        return executor_class()
    return executor_class()
