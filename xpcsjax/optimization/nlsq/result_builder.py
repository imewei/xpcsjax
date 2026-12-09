"""Result Building Utilities for NLSQ Optimization.

This module provides utilities for building and processing optimization results,
extracted from wrapper.py to improve code organization.

Extracted from wrapper.py as part of refactoring (Dec 2025).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class QualityMetrics:
    """Quality metrics for optimization results.

    Attributes
    ----------
    chi_squared : float
        Sum of squared residuals.
    reduced_chi_squared : float
        ``chi_squared`` divided by the degrees of freedom.
    quality_flag : str
        Quality flag: ``"good"``, ``"marginal"``, or ``"poor"``.
    n_at_bounds : int
        Number of parameters resting at a bound.
    """

    chi_squared: float
    reduced_chi_squared: float
    quality_flag: str
    n_at_bounds: int = 0


def _iteration_count(info: dict[str, Any]) -> int:
    """Return ``info['nit']`` (else ``info['iterations']``) as int; None/NaN/garbage give 0."""
    value = info.get("nit")
    if value is None:
        value = info.get("iterations")
    try:
        return int(value) if value is not None and np.isfinite(value) else 0
    except (TypeError, ValueError, OverflowError):
        return 0


def _reduced_chi_squared(chi_squared: float, n_data: int, n_params: int) -> float:
    """Return chi^2 / dof, or NaN ("unknown") when no data DOF is left."""
    dof = n_data - n_params
    return chi_squared / dof if dof > 0 else float("nan")


def compute_quality_metrics(
    residuals: np.ndarray,
    n_data: int,
    n_params: int,
    parameter_status: list[str] | None = None,
) -> QualityMetrics:
    """Compute quality metrics from residuals.

    Parameters
    ----------
    residuals : np.ndarray
        Array of residuals.
    n_data : int
        Number of data points.
    n_params : int
        Number of parameters.
    parameter_status : list[str] | None, optional
        List of parameter statuses, used to count parameters at bounds.

    Returns
    -------
    QualityMetrics
        Computed chi-squared, reduced chi-squared, quality flag, and the
        count of parameters at bounds.
    """
    chi_squared = float(np.sum(residuals**2))
    reduced_chi_squared = _reduced_chi_squared(chi_squared, n_data, n_params)

    # Count parameters at bounds
    n_at_bounds = 0
    if parameter_status:
        n_at_bounds = sum(1 for s in parameter_status if s in ("at_lower_bound", "at_upper_bound"))

    # Determine quality flag
    if not np.isfinite(reduced_chi_squared):
        quality_flag = "unknown"
    elif reduced_chi_squared < 2.0 and n_at_bounds == 0:
        quality_flag = "good"
    elif reduced_chi_squared < 5.0 and n_at_bounds <= 2:
        quality_flag = "marginal"
    else:
        quality_flag = "poor"

    return QualityMetrics(
        chi_squared=chi_squared,
        reduced_chi_squared=reduced_chi_squared,
        quality_flag=quality_flag,
        n_at_bounds=n_at_bounds,
    )


def compute_uncertainties(covariance: np.ndarray) -> np.ndarray:
    """Extract parameter uncertainties from a covariance matrix.

    Parameters
    ----------
    covariance : np.ndarray
        Covariance matrix.

    Returns
    -------
    np.ndarray
        Standard deviations (square root of the diagonal). Non-finite
        variances surface as NaN ("unknown"); negative-but-finite variances
        (floating-point noise near zero) are clipped to 0 before the square
        root.
    """
    if covariance is None or covariance.size == 0:
        return np.array([])

    diagonal = np.asarray(np.diag(covariance), dtype=float)

    # Non-finite variances (NaN/inf from a singular or failed covariance
    # solve) must surface as NaN uncertainty ("unknown"/unconstrained), NOT
    # be zeroed into a false "uncertainty == 0" (perfect confidence) report.
    # Negative diagonal elements (floating-point noise near zero) are still
    # clipped to 0 for the finite entries only.
    finite_mask = np.isfinite(diagonal)
    diagonal = np.where(finite_mask, np.maximum(diagonal, 0.0), np.nan)

    return np.asarray(np.sqrt(diagonal))


def normalize_nlsq_result(
    result: Any,
    strategy_name: str = "unknown",
    logger: Any = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Normalize various NLSQ result formats to standard format.

    NLSQ can return results in different formats depending on the function
    and version used. This normalizes them to ``(popt, pcov, info)``.

    Parameters
    ----------
    result : Any
        NLSQ result in any supported format (dict, 2/3-tuple, or an object
        exposing ``x``/``popt``).
    strategy_name : str, optional
        Name of the strategy, for logging.
    logger : Any, optional
        Optional logger.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, dict[str, Any]]
        ``(popt, pcov, info)``.

    Raises
    ------
    KeyError
        If a dict result has neither an ``"x"`` nor a ``"popt"`` key.
    AttributeError
        If an object result has neither an ``x`` nor a ``popt`` attribute.
    TypeError
        If the result format is unrecognized or a tuple has an unexpected
        length.
    """
    # Case 1: Dict (from StreamingOptimizer or advanced functions)
    if isinstance(result, dict):
        popt_raw = result.get("x", result.get("popt"))
        if popt_raw is None:
            raise KeyError(
                f"Result dict has neither 'x' nor 'popt' key. Available keys: {list(result.keys())}"
            )
        popt = np.asarray(popt_raw)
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
        # A CurveFitResult is a dict subclass: keep its solver keys, otherwise the
        # objective is lost and downstream chi^2 would read as a perfect fit.
        for key in ("fun", "cost", "nfev", "nit", "njev", "status", "optimality", "jac"):
            if key in result:
                info[key] = result[key]
        if logger:
            logger.debug(f"Normalized dict result (strategy: {strategy_name})")
        return popt, pcov, info

    # Case 2: Tuple with 2 or 3 elements
    if isinstance(result, tuple):
        if len(result) == 2:
            popt, pcov = result
            info = {}
            if pcov is None:  # missing covariance is UNKNOWN (all-NaN + flag)
                pcov = np.full((len(popt), len(popt)), np.nan)
                info["covariance_is_placeholder"] = True
            if logger:
                logger.debug(f"Normalized (popt, pcov) tuple (strategy: {strategy_name})")
        elif len(result) == 3:
            popt, pcov, info = result
            if not isinstance(info, dict):
                if logger:
                    logger.warning(f"Info object is not a dict: {type(info)}. Converting to dict.")
                info = {"raw_info": info}
            if pcov is None:  # missing covariance is UNKNOWN (all-NaN + flag)
                pcov = np.full((len(popt), len(popt)), np.nan)
                info["covariance_is_placeholder"] = True
            if logger:
                logger.debug(f"Normalized (popt, pcov, info) tuple (strategy: {strategy_name})")
        else:
            raise TypeError(
                f"Unexpected tuple length: {len(result)}. "
                f"Expected 2 (popt, pcov) or 3 (popt, pcov, info). "
            )
        return np.asarray(popt), np.asarray(pcov), info

    # Case 3: Object with attributes (CurveFitResult, OptimizeResult, etc.)
    if hasattr(result, "x") or hasattr(result, "popt"):
        popt_raw = getattr(result, "x", getattr(result, "popt", None))
        if popt_raw is None:
            raise AttributeError(
                f"Result object has neither 'x' nor 'popt' attribute. "
                f"Available attributes: {dir(result)}"
            )
        popt = np.asarray(popt_raw)

        pcov_raw = getattr(result, "pcov", None)
        if pcov_raw is None:
            _logger = logger or get_logger(__name__)
            _logger.warning("No pcov attribute in result object; covariance unknown (NaN).")
            pcov = np.full((len(popt), len(popt)), np.nan)
        else:
            pcov = np.asarray(pcov_raw)

        info = {}
        if pcov_raw is None:  # missing covariance is UNKNOWN (all-NaN + flag)
            info["covariance_is_placeholder"] = True
        for attr in (
            "message",
            "success",
            "nfev",
            "nit",
            "njev",
            "fun",
            "cost",
            "status",
            "jac",
            "optimality",
        ):
            if hasattr(result, attr):
                info[attr] = getattr(result, attr)

        if hasattr(result, "info") and isinstance(result.info, dict):
            info.update(result.info)

        if logger:
            logger.debug(
                f"Normalized object result (type: {type(result).__name__}, "
                f"strategy: {strategy_name})"
            )
        return np.asarray(popt), np.asarray(pcov), info

    # Case 4: Unrecognized format
    raise TypeError(
        f"Unrecognized NLSQ result format: {type(result)}. "
        f"Expected tuple, dict, or object with 'x'/'popt' attributes."
    )


def determine_convergence_status(
    info: dict[str, Any],
    quality_metrics: QualityMetrics,
) -> str:
    """Determine convergence status from optimization info.

    Parameters
    ----------
    info : dict[str, Any]
        Optimization info dict.
    quality_metrics : QualityMetrics
        Quality metrics, used to infer status when no explicit ``success``
        flag is present.

    Returns
    -------
    str
        Convergence status: ``"converged"``, ``"max_iter"``, or ``"failed"``.
    """
    # Check explicit success flag
    if "success" in info:
        if info["success"]:
            return "converged"
        # Check for max iterations
        message = str(info.get("message", "")).lower()
        if "max" in message and (
            "iter" in message or "fev" in message or "function eval" in message
        ):
            return "max_iter"
        return "failed"

    # Infer from quality (no explicit success flag available)
    if quality_metrics.reduced_chi_squared < 5.0:
        logger.warning(
            f"Convergence inferred from reduced_chi_squared="
            f"{quality_metrics.reduced_chi_squared:.4f} < 5.0 "
            f"(no explicit success flag in optimizer info)"
        )
        return "converged"

    return "failed"


@dataclass
class ResultBuilder:
    """Builder for constructing OptimizationResult objects.

    Provides a fluent interface for building results with proper validation.
    """

    parameters: np.ndarray | None = None
    covariance: np.ndarray | None = None
    n_data: int = 0
    start_time: float = field(default_factory=time.time)
    recovery_actions: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    stratification_diagnostics: Any = None
    nlsq_diagnostics: dict[str, Any] | None = None

    def with_parameters(self, params: np.ndarray) -> ResultBuilder:
        """Set optimized parameters."""
        self.parameters = np.asarray(params)
        return self

    def with_covariance(self, cov: np.ndarray) -> ResultBuilder:
        """Set parameter covariance matrix."""
        self.covariance = np.asarray(cov)
        return self

    def with_data_size(self, n_data: int) -> ResultBuilder:
        """Set number of data points."""
        self.n_data = n_data
        return self

    def with_start_time(self, start_time: float) -> ResultBuilder:
        """Set optimization start time."""
        self.start_time = start_time
        return self

    def with_recovery_actions(self, actions: list[str]) -> ResultBuilder:
        """Set recovery actions taken."""
        self.recovery_actions = actions
        return self

    def with_info(self, info: dict[str, Any]) -> ResultBuilder:
        """Set optimization info dict."""
        self.info = info
        return self

    def _chi_squared_from_info(self) -> float:
        """Derive chi-squared from optimizer ``info`` robustly.

        scipy/NLSQ ``least_squares`` stores the residual VECTOR under ``"fun"``
        and the scalar cost (``0.5 * RSS``) under ``"cost"``. Treating the
        residual vector as a scalar (the old ``float(info["fun"]) * 2``) raises
        on a multi-element vector and is wrong for a single-element one.

        Returns
        -------
        float
            ``sum(residuals**2)`` when ``"fun"`` is an array; ``2*cost`` when
            ``"fun"`` is a bare scalar (legacy convention); ``2*info["cost"]``
            when ``"fun"`` is absent; NaN when neither is present.
        """
        fun = self.info.get("fun")
        if fun is not None and np.ndim(fun) > 0:
            arr = np.asarray(fun)
            if arr.size > 0:
                return float(np.sum(arr**2))
        elif fun is not None:
            # Bare scalar cost (0.5 * RSS) -> chi^2 = 2 * cost.
            return float(fun) * 2.0
        cost = self.info.get("cost")
        # Neither "fun" nor "cost": the objective is unknown, not a perfect fit.
        return float("nan") if cost is None else float(cost) * 2.0

    def with_stratification_diagnostics(self, diags: Any) -> ResultBuilder:
        """Set stratification diagnostics."""
        self.stratification_diagnostics = diags
        return self

    def with_nlsq_diagnostics(self, diags: dict[str, Any]) -> ResultBuilder:
        """Set NLSQ solver diagnostics."""
        self.nlsq_diagnostics = diags
        return self

    def build(
        self,
        residual_fn: Any = None,
        xdata: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Build the result dictionary.

        Parameters
        ----------
        residual_fn : Any, optional
            Residual function for computing chi-squared. When provided
            together with ``xdata``, quality metrics are computed from fresh
            residuals; otherwise they fall back to the optimizer ``info``.
        xdata : np.ndarray | None, optional
            X data for residual computation.

        Returns
        -------
        dict[str, Any]
            Dictionary with all result fields.

        Raises
        ------
        ValueError
            If ``parameters`` has not been set before building.
        """
        if self.parameters is None:
            raise ValueError("Parameters must be set before building result")

        n_params = len(self.parameters)
        execution_time = time.time() - self.start_time

        # Compute uncertainties. An absent covariance means "unknown", not
        # "perfectly known" -- NaN, not zero. Matches compute_uncertainties()'s
        # own non-finite-variance convention and OptimizationResult's documented
        # unknown-covariance (e.g. global-escape) contract.
        if self.covariance is not None:
            uncertainties = compute_uncertainties(self.covariance)
        else:
            uncertainties = np.full(n_params, np.nan)

        # Compute quality metrics
        if residual_fn is not None and xdata is not None:
            try:
                residuals = residual_fn(xdata, *self.parameters)
                quality = compute_quality_metrics(residuals, self.n_data, n_params)
            except (ValueError, RuntimeError, TypeError):
                # Fallback if residual computation fails.
                # scipy/NLSQ least_squares stores the residual VECTOR as "fun"
                # and the scalar cost (0.5*RSS) as "cost". Handle both: a vector
                # → chi^2 = sum of squared residuals; a bare scalar (legacy
                # cost convention) → chi^2 = 2*cost.
                # NOTE: OOC and hierarchical paths use different keys
                # ("chi_squared", "final_cost") and don't set "fun", so this
                # yields NaN for those callers (acceptable — they supply
                # residual_fn and hit the primary path above).
                chi_sq_fallback = self._chi_squared_from_info()
                quality = QualityMetrics(
                    chi_squared=chi_sq_fallback,
                    reduced_chi_squared=_reduced_chi_squared(
                        chi_sq_fallback, self.n_data, n_params
                    ),
                    quality_flag="unknown",
                )
        else:
            # Use info from optimizer. "fun" is the residual vector (scipy/NLSQ
            # least_squares convention); "cost" is the scalar 0.5*RSS. See helper.
            chi_sq = self._chi_squared_from_info()
            quality = QualityMetrics(
                chi_squared=chi_sq,
                reduced_chi_squared=_reduced_chi_squared(chi_sq, self.n_data, n_params),
                quality_flag="unknown",
            )

        # Determine convergence status
        convergence_status = determine_convergence_status(self.info, quality)

        return {
            "parameters": self.parameters,
            "uncertainties": uncertainties,
            "covariance": (
                self.covariance
                if self.covariance is not None
                else np.full((n_params, n_params), np.nan)
            ),
            "chi_squared": quality.chi_squared,
            "reduced_chi_squared": quality.reduced_chi_squared,
            "convergence_status": convergence_status,
            # Optimizer iteration count (NOT function-eval count): prefer "nit",
            # then an explicit "iterations" key, matching every sibling builder
            # (heterodyne_result_builder/wrapper use "nit"). Do NOT fall back to
            # "nfev" — for a trust-region solve nfev >> nit and the field documents
            # "Number of optimizer iterations".
            "iterations": _iteration_count(self.info),
            "execution_time": execution_time,
            "device_info": {"type": "cpu", "name": "CPU"},
            "recovery_actions": self.recovery_actions,
            "quality_flag": quality.quality_flag,
            "stratification_diagnostics": self.stratification_diagnostics,
            "nlsq_diagnostics": self.nlsq_diagnostics,
        }
