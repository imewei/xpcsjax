"""Build NLSQResult from raw optimizer output.

Centralizes result construction so that every strategy produces
consistent NLSQResult objects with covariance, uncertainties,
reduced chi-squared, and metadata.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np

from xpcsjax.optimization.nlsq.covariance import (
    finalize_covariance,
    rank_deficient_covariance,
    unidentified_names,
)
from xpcsjax.optimization.nlsq.heterodyne_data_prep import compute_degrees_of_freedom
from xpcsjax.optimization.nlsq.heterodyne_results import NLSQResult
from xpcsjax.utils.logging import get_logger

if TYPE_CHECKING:
    from scipy.optimize import OptimizeResult

logger = get_logger(__name__)


def sorted_angle_inputs(
    c2: Any, phi: Any, weights: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any] | None:
    """Return ``(order, c2, phi, weights)`` sorted by phi, or ``None`` if not needed.

    ``None`` when the angles are already ascending, when ``c2`` is not a
    per-angle stack, or when phi has duplicates (duplicate angles share one
    scaling slot, so :func:`restore_input_angle_order` does not apply). Only a
    per-angle weight stack is reordered; a shared ``(1, N, N)`` slab or a 2-D
    matrix broadcasts across angles and is passed through unchanged.
    """
    phi_arr = np.asarray(phi, dtype=np.float64)
    if np.ndim(c2) == 3 and phi_arr.ndim == 1 and np.shape(c2)[0] != phi_arr.size:
        # Rows are matched to angles by position; a mismatch would silently drop or relabel data.
        raise ValueError(
            f"c2 has {np.shape(c2)[0]} per-angle matrices but phi has {phi_arr.size} angles; "
            "they must correspond one-to-one."
        )
    order = np.argsort(phi_arr, kind="stable")
    if (
        np.ndim(c2) != 3
        or np.array_equal(order, np.arange(len(phi_arr)))
        or len(np.unique(phi_arr)) != len(phi_arr)
    ):
        return None
    w = None if weights is None else np.asarray(weights)
    if w is not None and w.ndim == 3 and w.shape[0] == len(phi_arr):
        weights = w[order]
    return order, np.asarray(c2)[order], phi_arr[order], weights


def restore_input_angle_order(result: Any, order: np.ndarray) -> Any:
    """Un-permute an ``individual``-mode result solved on phi-sorted data.

    The shared engine indexes per-angle scaling by SORTED phi, while heterodyne
    results are reported in the caller's angle order. ``order`` is the argsort
    that sorted the input; this maps the scaling-first ``[c | o | physics]``
    vector, its covariance/uncertainties and every per-angle diagnostics array
    back to input order.
    """
    from dataclasses import replace

    inv = np.argsort(order)
    n_phi = len(inv)
    params = np.asarray(result.parameters)
    if params.size < 2 * n_phi:
        raise ValueError(
            f"restore_input_angle_order expects a scaling-first individual-mode vector "
            f"(>= {2 * n_phi} entries for {n_phi} angles), got {params.size}"
        )
    perm = np.concatenate([inv, n_phi + inv, np.arange(2 * n_phi, params.size)])

    def _per_angle(value: Any, key: str = "") -> Any:
        if isinstance(value, dict):
            return {k: _per_angle(v, str(k)) for k, v in value.items()}
        # Only keys that name a per-angle quantity: with few angles an unrelated
        # array can also have length n_phi.
        if key != "phi_angles" and "per_angle" not in key:
            return value
        arr = np.asarray(value) if isinstance(value, (list, np.ndarray)) else None
        if arr is not None and arr.ndim == 1 and arr.size == n_phi and arr.dtype.kind in "fiu":
            return arr[inv] if isinstance(value, np.ndarray) else arr[inv].tolist()
        return value

    unc, cov = result.uncertainties, result.covariance
    if (unc is not None and np.shape(unc) != params.shape) or (
        cov is not None and np.shape(cov) != (params.size, params.size)
    ):
        # Left as returned: reordering a mis-shaped array would be a guess.
        logger.warning(
            "restore_input_angle_order: uncertainties %s / covariance %s do not match "
            "%d parameters; they are NOT reordered to the input angle order.",
            np.shape(unc),
            np.shape(cov),
            params.size,
        )
    return replace(
        result,
        parameters=params[perm],
        uncertainties=(
            np.asarray(unc)[perm] if unc is not None and np.shape(unc) == params.shape else unc
        ),
        covariance=(
            np.asarray(cov)[np.ix_(perm, perm)]
            if cov is not None and np.shape(cov) == (params.size, params.size)
            else cov
        ),
        nlsq_diagnostics=_per_angle(result.nlsq_diagnostics),
    )


def build_result_from_scipy(
    opt_result: OptimizeResult,
    parameter_names: list[str],
    n_data: int,
    wall_time: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> NLSQResult:
    """Construct an NLSQResult from ``nlsq.CurveFit`` (JAX-native trust-region) output.

    Covariance is estimated from the Jacobian when present, and the reduced
    chi-squared is computed against the supplied data-point count.

    Parameters
    ----------
    opt_result
        Raw scipy-style ``OptimizeResult`` returned by the solver.
    parameter_names
        Names for each fitted parameter, in order.
    n_data
        Number of data points (used for the reduced chi-squared).
    wall_time
        Wall-clock time in seconds, or ``None`` if not measured.
    metadata
        Additional metadata to attach to the result.

    Returns
    -------
    NLSQResult
        The populated result.
    """
    params = np.asarray(opt_result.x, dtype=np.float64)
    n_params = len(params)

    # Covariance from Jacobian: cov ≈ (J^T J)^{-1} * s²
    covariance = None
    uncertainties = None
    jacobian = getattr(opt_result, "jac", None)

    if jacobian is not None:
        covariance = _compute_covariance(jacobian, opt_result.fun, n_data, n_params)
        if covariance is not None:
            uncertainties = np.sqrt(np.diag(np.abs(covariance)))

    # Reduced chi-squared
    residuals = np.asarray(opt_result.fun, dtype=np.float64)
    ssr = float(np.sum(residuals**2))
    # final_cost = 0.5 * SSR matches build_result_from_nlsq's documented
    # convention (see that function for the full rationale).
    cost = 0.5 * ssr
    dof = compute_degrees_of_freedom(n_data, n_params)
    reduced_chi2 = ssr / dof

    # Map scipy status to success
    success = opt_result.status > 0 if hasattr(opt_result, "status") else opt_result.success
    message = getattr(opt_result, "message", str(opt_result.get("message", "")))

    result = NLSQResult(
        parameters=params,
        parameter_names=parameter_names,
        success=bool(success),
        message=str(message),
        uncertainties=uncertainties,
        covariance=covariance,
        final_cost=cost,
        reduced_chi_squared=reduced_chi2,
        n_iterations=getattr(opt_result, "nit", 0),
        n_function_evals=getattr(opt_result, "nfev", 0),
        convergence_reason=_status_to_reason(getattr(opt_result, "status", -1)),
        residuals=residuals,
        jacobian=jacobian,
        wall_time_seconds=wall_time,
        metadata=metadata or {},
    )
    logger.debug(
        "Built result: success=%s, n_iter=%d, n_fev=%d, chi2=%.4f, status=%d",
        bool(success),
        getattr(opt_result, "nit", 0),
        getattr(opt_result, "nfev", 0),
        reduced_chi2,
        getattr(opt_result, "status", -1),
    )
    return result


def build_result_from_arrays(
    parameters: np.ndarray,
    parameter_names: list[str],
    residuals: np.ndarray,
    n_data: int,
    success: bool = True,
    message: str = "",
    jacobian: np.ndarray | None = None,
    n_iterations: int = 0,
    n_function_evals: int = 0,
    wall_time: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> NLSQResult:
    """Construct an NLSQResult from raw arrays (for non-scipy backends).

    Parameters
    ----------
    parameters
        Fitted parameter values.
    parameter_names
        Names in order.
    residuals
        Residual vector at the solution.
    n_data
        Number of data points (used for the reduced chi-squared).
    success
        Whether the optimization converged.
    message
        Status message.
    jacobian
        Optional Jacobian at the solution, used to estimate covariance.
    n_iterations
        Number of solver iterations.
    n_function_evals
        Number of residual-function evaluations.
    wall_time
        Wall-clock time in seconds, or ``None`` if not measured.
    metadata
        Additional metadata to attach to the result.

    Returns
    -------
    NLSQResult
        The populated result.
    """
    params = np.asarray(parameters, dtype=np.float64)
    residuals = np.asarray(residuals, dtype=np.float64)
    n_params = len(params)

    covariance = None
    uncertainties = None
    if jacobian is not None:
        covariance = _compute_covariance(jacobian, residuals, n_data, n_params)
        if covariance is not None:
            uncertainties = np.sqrt(np.diag(np.abs(covariance)))

    ssr = float(np.sum(residuals**2))
    # final_cost = 0.5 * SSR matches build_result_from_nlsq's documented
    # convention (see that function for the full rationale).
    cost = 0.5 * ssr
    dof = compute_degrees_of_freedom(n_data, n_params)
    reduced_chi2 = ssr / dof

    return NLSQResult(
        parameters=params,
        parameter_names=parameter_names,
        success=success,
        message=message,
        uncertainties=uncertainties,
        covariance=covariance,
        final_cost=cost,
        reduced_chi_squared=reduced_chi2,
        n_iterations=n_iterations,
        n_function_evals=n_function_evals,
        convergence_reason=message,
        residuals=residuals,
        jacobian=jacobian,
        wall_time_seconds=wall_time,
        metadata=metadata or {},
    )


# ``f0*exp(-f1*f2)``: the one degeneracy whose sigmas are reported, with a label.
_LABELLED_DEGENERACY = frozenset({"f0", "f2"})


def labelled_pair(names: list[str]) -> tuple[int, int] | None:
    """Columns of ``f0`` and ``f2``, or None when the two are not both free."""
    if _LABELLED_DEGENERACY <= set(names):
        return names.index("f0"), names.index("f2")
    return None


def label_unidentified_fraction_parameters(result: Any) -> Any:
    """Record that ``f0`` and ``f2`` carry no individual uncertainty.

    ``f0·exp(f1·(t−f2)) + f3`` determines only ``f0·exp(−f1·f2)``. With both
    free, their reported sigmas are minimum-norm values of a pseudo-inverse, so
    ``nlsq_diagnostics["covariance_unidentified_parameters"]`` names them.
    """
    diag = getattr(result, "nlsq_diagnostics", None)
    if not isinstance(diag, dict) or "covariance_unidentified_parameters" in diag:
        return result
    names = list(diag.get("parameter_names", ()))
    if not {"f0", "f2"} <= set(names):
        return result
    sigma = np.asarray(result.uncertainties, dtype=np.float64)
    if len(names) != len(sigma):
        return result
    pair = sigma[[names.index("f0"), names.index("f2")]]
    if np.all(np.isfinite(pair) & (pair > 0.0)):
        diag["covariance_unidentified_parameters"] = ["f0", "f2"]
        logger.warning(
            "f0 and f2 are not separately identifiable (only f0*exp(-f1*f2) is): "
            "their individual uncertainties are not meaningful."
        )
    return result


def build_result_from_nlsq(
    nlsq_result: Any,
    parameter_names: list[str],
    n_data: int,
    wall_time: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> NLSQResult:
    """Normalize any NLSQ-package return format into an NLSQResult.

    Handles the four return shapes the NLSQ backends may produce:

    - a dict with ``'x'``/``'popt'`` and ``'pcov'`` keys
      (``AdaptiveHybridStreamingOptimizer``);
    - a ``(popt, pcov)`` tuple (``curve_fit``);
    - a ``(popt, pcov, info)`` tuple (``curve_fit`` with ``full_output``);
    - an object exposing ``.x``/``.popt`` and ``.pcov`` attributes
      (``CurveFit`` result).

    Parameters
    ----------
    nlsq_result
        Raw return value from an NLSQ optimization call.
    parameter_names
        Names for each fitted parameter, in order.
    n_data
        Number of data points (used for the reduced chi-squared).
    wall_time
        Wall-clock time in seconds.
    metadata
        Additional metadata to attach to the result.

    Returns
    -------
    NLSQResult
        The populated result.

    Raises
    ------
    TypeError
        If the result format is not one of the four recognised shapes.
    """
    merged_meta: dict[str, Any] = dict(metadata) if metadata else {}
    popt: np.ndarray
    pcov: np.ndarray | None
    residuals: np.ndarray | None = None

    # Case 1: Dict (from StreamingOptimizer)
    if isinstance(nlsq_result, dict):
        popt_raw = nlsq_result.get("x", nlsq_result.get("popt"))
        if popt_raw is None:
            raise TypeError(
                "Dict result has neither 'x' nor 'popt' key. "
                f"Available keys: {list(nlsq_result.keys())}"
            )
        popt = np.asarray(popt_raw, dtype=np.float64)
        pcov_raw = nlsq_result.get("pcov")
        pcov = np.asarray(pcov_raw, dtype=np.float64) if pcov_raw is not None else None

        # Extract residuals if present
        fun_raw = nlsq_result.get("fun")
        if fun_raw is not None:
            residuals = np.asarray(fun_raw, dtype=np.float64)

        # Merge dict info into metadata.
        # Include nfev/nit/njev so that nlsq CurveFitResult (OptimizeResult
        # subclass, which is a dict) exposes iteration counts correctly.
        for key in (
            "streaming_diagnostics",
            "success",
            "status",
            "message",
            "best_loss",
            "final_epoch",
            "nfev",
            "nit",
            "njev",
        ):
            val = nlsq_result.get(key)
            if val is not None:
                merged_meta[key] = val
        if nlsq_result.get("failure_reason"):
            # A driver-set structured reason (the keep-the-start guard's), with its label.
            merged_meta["failure_reason"] = nlsq_result["failure_reason"]
            merged_meta["convergence_reason"] = nlsq_result.get("convergence_reason")

        logger.debug("Normalized StreamingOptimizer dict result")

    # Case 2: Tuple with 2 or 3 elements
    elif isinstance(nlsq_result, tuple):
        if len(nlsq_result) == 2:
            popt_raw, pcov_raw = nlsq_result
            logger.debug("Normalized (popt, pcov) tuple")
        elif len(nlsq_result) == 3:
            popt_raw, pcov_raw, info = nlsq_result
            if isinstance(info, dict):
                merged_meta.update(info)
            else:
                logger.warning(
                    "Info object is not a dict: %s. Wrapping as raw_info.",
                    type(info),
                )
                merged_meta["raw_info"] = info
            logger.debug("Normalized (popt, pcov, info) tuple")
        else:
            raise TypeError(
                f"Unexpected tuple length: {len(nlsq_result)}. "
                "Expected 2 (popt, pcov) or 3 (popt, pcov, info)."
            )
        popt = np.asarray(popt_raw, dtype=np.float64)
        pcov = np.asarray(pcov_raw, dtype=np.float64) if pcov_raw is not None else None

    # Case 3: Object with attributes (CurveFitResult, OptimizeResult, etc.)
    elif hasattr(nlsq_result, "x") or hasattr(nlsq_result, "popt"):
        popt_raw = getattr(nlsq_result, "x", getattr(nlsq_result, "popt", None))
        if popt_raw is None:
            raise TypeError(
                "Result object has neither 'x' nor 'popt' attribute. "
                f"Available attributes: {dir(nlsq_result)}"
            )
        popt = np.asarray(popt_raw, dtype=np.float64)

        pcov_raw = getattr(nlsq_result, "pcov", None)
        pcov = np.asarray(pcov_raw, dtype=np.float64) if pcov_raw is not None else None
        if pcov_raw is None:
            logger.warning("No pcov attribute in result object")

        # Extract residuals if present
        fun_raw = getattr(nlsq_result, "fun", None)
        if fun_raw is not None:
            residuals = np.asarray(fun_raw, dtype=np.float64)

        # Extract common attributes into metadata
        for attr in ("message", "success", "status", "nfev", "nit", "njev", "optimality"):
            if hasattr(nlsq_result, attr):
                merged_meta[attr] = getattr(nlsq_result, attr)

        if hasattr(nlsq_result, "info") and isinstance(nlsq_result.info, dict):
            merged_meta.update(nlsq_result.info)

        logger.debug("Normalized object result (type: %s)", type(nlsq_result).__name__)

    # Case 4: Unrecognized format
    else:
        raise TypeError(
            f"Unrecognized NLSQ result format: {type(nlsq_result)}. "
            "Expected tuple, dict, or object with 'x'/'popt' attributes."
        )

    # --- Build NLSQResult ---
    n_params = len(popt)

    if pcov is not None:
        # CurveFitResult is a dict; other result shapes expose attributes.
        read = (
            nlsq_result.get
            if isinstance(nlsq_result, dict)
            else lambda key: getattr(nlsq_result, key, None)
        )
        # None unless J is rank-deficient: nlsq then reports all-inf, or accepts
        # a matrix whose degenerate entries can be wrong by orders of magnitude.
        names = list(parameter_names)
        pair = labelled_pair(names)
        jac = read("jac")
        if jac is not None and np.shape(jac)[1:] != (len(names),):
            jac = None  # the columns cannot be matched to parameter names
        recomputed = rank_deficient_covariance(jac, cost=read("cost"), n_data=n_data, pair=pair)
        if recomputed is not None:
            if np.isfinite(recomputed).all():
                logger.info(
                    "Rank-deficient Jacobian (f0, f2): covariance computed as "
                    "pinv(J^T J) from the other columns."
                )
            else:
                # Anything but a clean f0/f2 pair must not look measured: the
                # parameters in the null space get NaN, the others keep their sigma.
                involved = unidentified_names(recomputed, names)
                logger.warning(
                    "Rank-deficient Jacobian beyond the f0/f2 pair: no uncertainty for the "
                    "parameters in its null space: %s.",
                    ", ".join(involved) or "all (none is separately determined)",
                )
            pcov = recomputed

    # Uncertainties from the covariance diagonal — ONE rule for every
    # heterodyne path (see covariance.finalize_covariance): nlsq's all-``inf``
    # singular marker, a pseudo-inverse's exact-zero null-space variance, or a
    # non-finite / non-positive diagonal are all-NaN + ``covariance_is_placeholder``
    # in ``metadata``, never ``inf`` / ``0.0`` shipped as a measured sigma.
    # An ABSENT solver covariance is the same case: all-NaN + flag, never
    # ``None`` (which downstream code could mistake for "not applicable").
    pcov, uncertainties, _cov_placeholder = finalize_covariance(pcov, n_params)
    merged_meta["covariance_is_placeholder"] = bool(_cov_placeholder)

    # Cost and reduced chi-squared from residuals (if available)
    final_cost: float | None = None
    reduced_chi2: float | None = None
    if residuals is not None:
        ssr = float(np.sum(residuals**2))
        # final_cost = 0.5 * SSR matches the codebase's documented NLSQ
        # least-squares convention (see heterodyne_core.py's _fit_local /
        # _fit_cmaes, which recover SSR via ``2.0 * result.final_cost``).
        final_cost = 0.5 * ssr
        dof = compute_degrees_of_freedom(n_data, n_params)
        reduced_chi2 = ssr / dof

    return NLSQResult(
        parameters=popt,
        parameter_names=parameter_names,
        success=bool(merged_meta.get("success", True)),
        message=str(merged_meta.get("message", "")),
        uncertainties=uncertainties,
        covariance=pcov,
        final_cost=final_cost,
        reduced_chi_squared=reduced_chi2,
        n_iterations=int(merged_meta.get("nit", 0)),
        n_function_evals=int(merged_meta.get("nfev", 0)),
        convergence_reason=str(merged_meta.get("message", "")),
        residuals=residuals,
        wall_time_seconds=wall_time,
        metadata=merged_meta,
    )


def build_failed_result(
    parameter_names: list[str],
    message: str,
    initial_params: np.ndarray | None = None,
    wall_time: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> NLSQResult:
    """Construct a failed NLSQResult.

    Parameters
    ----------
    parameter_names
        Names for the parameters.
    message
        Description of the failure.
    initial_params
        Initial guess, returned as the "best" parameters; defaults to zeros
        when ``None``.
    wall_time
        Wall-clock time elapsed before the failure, or ``None``.
    metadata
        Additional metadata to attach to the result.

    Returns
    -------
    NLSQResult
        A result with ``success=False``.
    """
    logger.warning("NLSQ failed: %s", message)
    params = initial_params if initial_params is not None else np.zeros(len(parameter_names))
    return NLSQResult(
        parameters=np.asarray(params, dtype=np.float64),
        parameter_names=parameter_names,
        success=False,
        message=message,
        convergence_reason=message,
        wall_time_seconds=wall_time,
        metadata=metadata or {},
    )


class TimedContext:
    """Context manager for timing optimizer calls.

    Usage::

        timer = TimedContext()
        with timer:
            result = optimizer.run(...)
        print(f"Took {timer.elapsed:.2f}s")
    """

    def __init__(self) -> None:
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> TimedContext:
        """Start the timer and return the context manager."""
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: object) -> None:
        """Stop the timer, recording the elapsed seconds on :attr:`elapsed`."""
        self.elapsed = time.perf_counter() - self._start


def _compute_covariance(
    jacobian: np.ndarray,
    residuals: np.ndarray,
    n_data: int,
    n_params: int,
) -> np.ndarray | None:
    r"""Compute the parameter covariance from the Jacobian.

    Uses the Gauss-Newton approximation
    :math:`\mathrm{cov} = s^2 (J^T J)^{-1}` with
    :math:`s^2 = \sum r^2 / (n_\mathrm{data} - n_\mathrm{params})`. A
    near-singular :math:`J^T J` is stabilised with a small Tikhonov term.

    Parameters
    ----------
    jacobian
        Jacobian matrix at the solution, shape ``(n_residuals, n_params)``.
    residuals
        Residual vector at the solution.
    n_data
        Number of fitted data points.
    n_params
        Number of parameters.

    Returns
    -------
    numpy.ndarray or None
        Covariance matrix of shape ``(n_params, n_params)``, or ``None`` if the
        linear solve fails.
    """
    try:
        jac = np.asarray(jacobian, dtype=np.float64)
        res = np.asarray(residuals, dtype=np.float64)

        # J^T J
        jtj = jac.T @ jac

        # Regularize if near-singular
        cond = np.linalg.cond(jtj)
        if cond > 1e14:
            logger.warning("J^T J condition number %.2e; adding Tikhonov regularization", cond)
            jtj += 1e-10 * np.eye(n_params)

        jtj_inv = np.linalg.inv(jtj)

        # Variance estimate
        dof = max(n_data - n_params, 1)
        s2 = float(np.sum(res**2)) / dof

        return s2 * jtj_inv

    except np.linalg.LinAlgError:
        logger.warning("Failed to compute covariance: singular J^T J")
        return None


def _status_to_reason(status: int) -> str:
    """Map scipy least_squares status codes to human-readable reasons."""
    reasons = {
        -1: "Improper input parameters",
        0: "Maximum function evaluations reached",
        1: "gtol convergence (gradient sufficiently small)",
        2: "ftol convergence (cost change sufficiently small)",
        3: "xtol convergence (parameter change sufficiently small)",
        4: "Both xtol and ftol convergence",
    }
    return reasons.get(status, f"Unknown status: {status}")


def build_hybrid_streaming_result(
    *,
    model: Any,
    popt: np.ndarray,
    pcov: np.ndarray,
    info: dict[str, Any],
    phi_angles: np.ndarray,
    per_angle_mode: str = "hybrid_streaming",
    scaling_source: str = "quantile",
    chi2_per_angle: np.ndarray | None = None,
    stratification_diagnostics: Any | None = None,
    parameter_names: list[str] | None = None,
) -> Any:
    """Build an OptimizationResult from heterodyne hybrid-streaming optimizer output.

    Mirrors the tail of ``_fit_joint_averaged_multi_phi`` in ``heterodyne_core.py``.
    The result carries the full ``nlsq_diagnostics`` schema expected by downstream
    consumers including the ``shear_weighting="not_applicable_heterodyne"`` marker
    (set by ``_build_heterodyne_diagnostics``).

    Parameters
    ----------
    model :
        HeterodyneModel; provides ``param_manager``.
    popt :
        Fitted varying-parameter vector, shape (n_varying,).
    pcov :
        Parameter covariance, shape (n_varying, n_varying).
    info :
        Raw optimizer info dict (at least ``nit``/``success`` and optionally
        ``hybrid_streaming_diagnostics``).
    phi_angles :
        Array of phi angles (degrees) used in the fit, shape (n_phi,).

    Returns
    -------
    OptimizationResult
        Populated result with ``nlsq_diagnostics`` and proper schema.
    """
    from xpcsjax.optimization.nlsq.heterodyne_core import _build_heterodyne_diagnostics
    from xpcsjax.optimization.nlsq.results import OptimizationResult
    from xpcsjax.optimization.nlsq.validation import classify_quality_flag

    popt = np.asarray(popt, dtype=np.float64)
    pcov = np.asarray(pcov, dtype=np.float64)
    n = len(popt)
    n_phi = len(np.asarray(phi_angles))

    # ------------------------------------------------------------------
    # Uncertainties from covariance diagonal
    # ------------------------------------------------------------------
    # The L2/hierarchical hybrid-streaming branch computes a real
    # Hessian-based covariance, but falls back to an all-NaN ``pcov`` when
    # that computation fails or the Hessian is unusable (a bounded L-BFGS-B
    # solution resting on a bound is not an interior stationary point, so its
    # unconstrained Hessian need not be positive-definite). It signals
    # which case it is via ``info["covariance_is_placeholder"]`` (see
    # strategies/heterodyne_hybrid_streaming.py). Older callers can still hand
    # over an identity placeholder, which reports a false-but-finite
    # ``uncertainty = 1.0`` for every parameter regardless of true physical
    # scale. Honor the flag the same way the nearby L4
    # post-solve-condition fallback already does (NaN, not a fabricated
    # number) instead of silently shipping it as real.
    # The stratified-LS driver (heterodyne_stratified_ls.py) threads the same
    # flag under ``info["anti_degeneracy"]`` only, so read both locations.
    _ad_flag = (info.get("anti_degeneracy") or {}).get("covariance_is_placeholder", False)
    if info.get("covariance_is_placeholder", False) or _ad_flag:
        pcov = np.full_like(pcov, np.nan)
        uncertainties = np.full(n, np.nan)
    else:
        uncertainties = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    # A held scaling value is known exactly, even when the rest of the covariance is not.
    _held_slots = info.get("held_scaling_slots")
    if _held_slots is not None:
        _held_idx = np.flatnonzero(np.asarray(_held_slots, dtype=bool))
        if _held_idx.size:
            uncertainties = np.array(uncertainties, dtype=np.float64)
            pcov = np.array(pcov, dtype=np.float64)  # writable copy
            uncertainties[_held_idx] = 0.0
            pcov[_held_idx, :] = 0.0  # a held row and column stay exact zeros in a NaN placeholder
            pcov[:, _held_idx] = 0.0

    # ------------------------------------------------------------------
    # chi2 placeholder — the hybrid-streaming optimizer does not decompose
    # per-angle chi2 during Phase 2-A; fill with NaN so downstream can detect.
    # The stratified-LS driver passes a real ``chi2_per_angle`` (computed from
    # the final residual grouped by phi_idx) so the SSR-conservation invariant
    # ``chi2_per_angle.sum() == chi_squared`` holds for that path.
    # ------------------------------------------------------------------
    if chi2_per_angle is None:
        chi2_per_angle = np.full(n_phi, np.nan, dtype=np.float64)
    else:
        chi2_per_angle = np.asarray(chi2_per_angle, dtype=np.float64)

    # ------------------------------------------------------------------
    # Build nlsq_diagnostics via the canonical heterodyne helper
    # ------------------------------------------------------------------
    # ``parameter_names`` defaults to physics-only ``varying_names`` (length
    # n_physics), preserving the existing hybrid-streaming caller. The
    # stratified-LS driver passes the FULL joint name list (canonical
    # scaling-first [scaling | physics], Phase 3) so the diagnostics names align
    # with ``popt`` length (Fix 4).
    diag_param_names = (
        list(parameter_names)
        if parameter_names is not None
        else list(model.param_manager.varying_names)
    )
    # Propagate the REAL anti-degeneracy activation block computed by the
    # streaming fit (``info["anti_degeneracy"]``) into ``nlsq_diagnostics`` so the
    # public OptimizationResult surfaces the SAME activation keys as the in-memory
    # heterodyne paths. Without threading these flags through, the assembler would
    # default L2/L3/L4 to inactive and the streaming result would under-report what
    # actually ran. ``shear_weighting`` stays the canonical heterodyne
    # ``not_applicable_heterodyne`` marker (set inside the helper); we forward only
    # the activation flags + the real per-angle mode.
    ad_block = info.get("anti_degeneracy") or {}
    # Forward the streaming-computed n_optimized when present so the public
    # streaming OptimizationResult carries the same scaling-head-length key as
    # the joint paths (the helper can't derive it from a path-label mode token).
    _extra_n_opt = (
        {"n_optimized": int(ad_block["n_optimized"])}
        if ad_block.get("n_optimized") is not None
        else {}
    )
    # Forward the frozen per-angle constant-mode scaling arrays when the
    # caller threaded them into the anti-degeneracy block (stratified-LS and
    # hybrid-streaming constant-mode paths). Without this, downstream helpers
    # like heterodyne_views.reconstruct_per_angle_scaling(mode="constant")
    # raise KeyError on results from these paths — heterodyne_constant_mode.py
    # and heterodyne_engine_route.py already attach these keys directly.
    _extra_constant_scaling = {
        k: ad_block[k]
        for k in ("contrast_per_angle_fixed", "offset_per_angle_fixed")
        if k in ad_block
    }
    diagnostics = _build_heterodyne_diagnostics(
        per_angle_mode=ad_block.get("per_angle_mode", per_angle_mode),
        chi2_per_angle=chi2_per_angle,
        scaling_source=scaling_source,
        parameter_names=diag_param_names,
        phi_angles=np.asarray(phi_angles, dtype=np.float64),
        n_angles_joint=int(n_phi),
        n_iterations=int(info.get("nit", 0)),
        success=bool(info.get("success", True)),
        hierarchical_active=bool(ad_block.get("hierarchical_active", False)),
        regularization_active=bool(ad_block.get("regularization_active", False)),
        gradient_monitor=ad_block.get("gradient_monitor"),
        **_extra_n_opt,
        **_extra_constant_scaling,
    )

    # Surface controller_diagnostics when the stratified-LS path captured the
    # AntiDegeneracyController (mirrors laminar's strategies/stratified_ls.py
    # ``anti_degeneracy_info["controller_diagnostics"] = ad_controller.get_diagnostics()``
    # which wrapper.py then threads into the public nlsq_diagnostics dict).
    # Present only when ad_controller was successfully constructed; absent
    # otherwise (best-effort contract preserved).
    _cd = ad_block.get("controller_diagnostics")
    if _cd is not None:
        diagnostics["controller_diagnostics"] = _cd

    # Surface the gated execute-layers status keys when present (heterodyne
    # stratified-LS Phase 3). Absent on the flag-off path, so the default result
    # surface is unchanged.
    for _k in (
        "execute_layers",
        "execute_layers_status",
        "execute_layers_kind",
        "execute_layers_n_outer",
        "execute_layers_converged",
        "covariance_is_placeholder",
    ):
        if _k in ad_block:
            diagnostics[_k] = ad_block[_k]

    # ------------------------------------------------------------------
    # Attach hybrid-streaming-specific diagnostics block
    # ------------------------------------------------------------------
    diagnostics["hybrid_streaming"] = info.get(
        "hybrid_streaming_diagnostics",
        {k: info[k] for k in ("nit", "success") if k in info},
    )
    if "failure_reason" in info:
        diagnostics["failure_reason"] = info["failure_reason"]

    # ------------------------------------------------------------------
    # SSR + noise-normalized reduced chi^2
    # ------------------------------------------------------------------
    # Prefer the driver-computed authoritative SSR. The hybrid-streaming driver
    # threads the true sum-of-squared-residuals under ``info['ssr']`` for EVERY
    # branch; the L2/individual hierarchical branch builds ``info`` manually with
    # NO ``'cost'`` key, so reading ``info.get('cost', 0.0)`` there silently
    # yields ssr=0 -> chi_squared=0 -> quality='good' on a real fit. ``info['ssr']``
    # is also the plain SSR (not the robust-loss optimizer cost), so it is the
    # correct chi^2 source even when ``'cost'`` is present. Fall back to the scipy
    # ``cost = 0.5 * SSR`` convention only when ssr is absent (legacy callers).
    if "ssr" in info:
        ssr = float(info["ssr"])
    else:
        ssr = float(info.get("cost", 0.0)) * 2.0  # optimizer cost = 0.5 * SSR
    # Finding 3: dof = n_data - n_params.  n_data_points is threaded from the
    # wrapper via info so this is always correct when the hybrid path ran.
    # In ``info`` it is the OBSERVATION count (zero-weight rows excluded), not the
    # residual length: that is ``info["n_data_rows"]`` (set by the stratified-LS
    # and hybrid-streaming drivers), or ``meta["n_data_points"]`` upstream.
    n_data = int(info.get("n_data_points", 0))
    # Codex review: for the compressed averaged layout popt is
    # [c_avg, o_avg, physics] (n_physics + 2), but the constrained model consumes
    # the EXPANDED 2*n_phi + n_physics scaling DOF, so reduced chi2 / covariance
    # must use the expanded constrained-model DOF (spec §5 decision 3), not
    # len(popt). constant -> n_physics (== len(popt)); individual -> len(popt)
    # (already dense). Falls back to len(popt) for non-resolved/unknown tokens.
    _resolved_mode = ad_block.get("per_angle_mode")
    _n_params_for_dof = n
    if "n_params_effective" in info:
        # The driver counted the constrained model's parameters once (held slots already out).
        _n_params_for_dof = int(info["n_params_effective"])
    elif _resolved_mode in ("constant", "averaged", "individual"):
        from xpcsjax.optimization.nlsq.per_angle_mode import effective_constrained_dof

        try:
            # Assumes varying_names only raises AttributeError (missing
            # attribute on a None model/param_manager) — widen this except if
            # the property ever grows validation that raises something else,
            # since this whole block is a cosmetic DOF display value and must
            # never take down result assembly for an otherwise-successful fit.
            _n_physics = len(model.param_manager.varying_names)
        except AttributeError:
            logger.debug(
                "model.param_manager.varying_names unavailable; "
                "falling back to len(popt) for reduced-chi2 DOF"
            )
            _n_physics = None
        if _n_physics is not None:
            _eff = effective_constrained_dof(_resolved_mode, n_phi=n_phi, n_physical=_n_physics)
            if _eff is not None:
                _n_params_for_dof = int(_eff)
    if "n_params_effective" not in info:
        _n_params_for_dof -= int(info.get("n_held_scaling", 0))  # held slots are not parameters
    n_dof = max(1, n_data - _n_params_for_dof)
    # Noise-normalized reduced chi^2 (targets ~1.0 for a good fit), mirroring the
    # in-memory averaged joint paths (heterodyne_core: noise_normalized_
    # reduced_chi2). The driver threads an estimated far-lag photon-noise variance
    # via ``info['sigma2_noise']``; dividing SSR by it restores the conventional
    # chi^2_red scale. Without it, raw SSR/dof collapses to MSE << 1 on normalized
    # C2 data (C2 ~ 1, residuals ~ 5%), which is not an interpretable goodness-of-
    # fit (this produced the bogus chi^2_red = 0.0024 on the stratified-LS path).
    # Falls back to plain MSE when the noise estimate is absent/degenerate,
    # matching ``noise_normalized_reduced_chi2``.
    sigma2_noise = float(info.get("sigma2_noise", 0.0))
    # No data dof left (masked down: ``n_data_rows`` counts the masked rows too; or, with the
    # driver's parameter count, at most as many observations as parameters): the statistic is
    # undefined, not 0 and not SSR / 1.
    _n_rows = info.get("n_data_rows")
    _masked = _n_rows is not None and int(_n_rows) != n_data
    _no_data_dof = n_data <= _n_params_for_dof and (_masked or "n_params_effective" in info)
    if _no_data_dof:
        reduced_chi2 = float("nan")
    elif ssr <= 0:
        reduced_chi2 = 0.0
    elif sigma2_noise > 1e-12:
        reduced_chi2 = ssr / (sigma2_noise * n_dof)
    else:
        reduced_chi2 = ssr / n_dof

    # ------------------------------------------------------------------
    # Convergence status and quality
    # ------------------------------------------------------------------
    success = bool(info.get("success", True))
    # Distinguish "budget exhausted" from "diverged". A trust-region solve that
    # hits SciPy's ``max_nfev`` (status 0) reports ``success=False`` even though it
    # may have landed on a perfectly usable point — common on near-degenerate
    # problems where ``gtol`` is never certified (C044 two_component: reduced
    # chi^2 ~= 0.68 yet status was FAILED). The driver threads the SciPy
    # termination reason via ``info['convergence_reason']`` so we can report
    # ``max_iter`` (honest: not certified-converged, but graded on its real chi^2)
    # instead of a blanket ``failed`` / ``poor``. Callers that do not thread a
    # reason keep the previous converged/failed behavior unchanged.
    reason = str(info.get("convergence_reason", ""))
    hit_max_nfev = (
        not success
        and (
            reason in ("Maximum function evaluations reached", "max_iter")
            or "maximum number of function evaluations" in reason.lower()
        )
        and np.isfinite(reduced_chi2)
    )
    if success:
        convergence_status = "converged"
    elif hit_max_nfev:
        convergence_status = "max_iter"
    else:
        convergence_status = "failed"
    # Classify from the REAL noise-normalized reduced chi^2 (parity with the
    # in-memory joint paths) rather than a hardcoded 1.0 — a converged-but-poor
    # fit must not advertise "good". A genuinely failed solve is forced to "poor";
    # a max_iter solve is graded on its actual reduced chi^2 (it produced a fit).
    if convergence_status in ("converged", "max_iter"):
        quality_flag = (
            "unknown"
            if _no_data_dof and "n_params_effective" in info
            else classify_quality_flag(reduced_chi2=reduced_chi2)
        )
    else:
        quality_flag = "poor"

    # Coerce to valid ConvergenceStatus literal
    if convergence_status not in ("converged", "max_iter", "failed", "partial"):
        convergence_status = "failed"

    n_scaling = n - len(model.param_manager.varying_indices)
    parameters_full, covariance_full, uncertainties_full = (
        model.param_manager.expand_reduced_result(
            popt, pcov, uncertainties, n_scaling=n_scaling, scaling_first=True
        )
    )
    if model.param_manager.tied_idx_pairs:
        diagnostics["tied_parameters"] = dict(model.param_manager.space.tied)

    # ``diag_param_names`` above was built from the REDUCED physics block
    # (either caller-supplied ``[scaling | varying_names]`` from the
    # stratified-LS driver, or the bare ``varying_names`` default on the
    # direct hybrid path) -- it does not track the full-14-physics
    # ``parameters_full`` (``[scaling | physics(14)]``) just assembled above.
    # Rebuild the label list at the full-14 physics length so
    # ``diagnostics["parameter_names"]`` zips correctly against
    # ``result.parameters`` (bugfix: codex/agy audit finding #2, 2026-07-29).
    from xpcsjax.config.heterodyne_parameter_names import ALL_PARAM_NAMES

    n_varying_names = len(model.param_manager.varying_indices)
    if len(diag_param_names) == n_scaling + n_varying_names:
        # Caller supplied a real ``[scaling | varying_physics]`` list
        # (stratified-LS convention) -- keep its scaling prefix, which
        # already matches ``n_scaling`` exactly.
        diag_scaling_names = list(diag_param_names[:n_scaling])
    else:
        # No (or a mismatched) scaling prefix was supplied (the direct
        # hybrid-streaming path only threads physics-only ``varying_names``)
        # -- fall back to generic positional scaling labels sized to the
        # actual scaling-head length. This is a legitimate by-design branch
        # today (not an error), but log it so a future genuinely-wrong-length
        # ``diag_param_names`` doesn't silently degrade with zero trace.
        logger.debug(
            "build_hybrid_streaming_result: diag_param_names length (%d) does "
            "not match n_scaling + n_varying_names (%d + %d = %d); using "
            "placeholder scaling_i labels instead of the caller-supplied names.",
            len(diag_param_names),
            n_scaling,
            n_varying_names,
            n_scaling + n_varying_names,
        )
        diag_scaling_names = [f"scaling_{i}" for i in range(n_scaling)]
    diagnostics["parameter_names"] = [*diag_scaling_names, *ALL_PARAM_NAMES]

    return OptimizationResult(
        parameters=parameters_full,
        uncertainties=uncertainties_full,
        covariance=covariance_full,
        chi_squared=ssr,
        reduced_chi_squared=reduced_chi2,
        convergence_status=convergence_status,  # type: ignore[arg-type]
        iterations=int(info.get("nit", 0)),
        execution_time=float(info.get("wall_time", 0.0)),
        device_info={"backend": "cpu", "adapter": "AdaptiveHybridStreamingOptimizer"},
        recovery_actions=[],
        quality_flag=quality_flag,  # type: ignore[arg-type]
        streaming_diagnostics=None,
        stratification_diagnostics=stratification_diagnostics,
        nlsq_diagnostics=diagnostics,
        n_physics=14,
    )
