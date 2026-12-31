"""Error recovery and diagnostics for NLSQ optimization.

Extracted from wrapper.py to reduce file size and improve maintainability.

This module provides:
- Safe uncertainty extraction from covariance matrices
- Automatic error recovery with retry strategies (T022-T024)
- Error diagnosis with actionable recovery guidance
"""

from __future__ import annotations

import contextlib
import functools
import logging
import re
import threading
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from xpcsjax.optimization.nlsq.chunked_gls import chunked_gls_strategy, flag_chunked_gls
from xpcsjax.optimization.nlsq.covariance import _rho
from xpcsjax.optimization.nlsq.fallback_chain import (
    OptimizationStrategy,
    apply_backend_outcome,
    data_residuals_at,
    is_allocation_failure,
    is_backend_budget_stop,
    solver_progress_options,
)
from xpcsjax.optimization.nlsq.robust_loss import data_cost, host_cost
from xpcsjax.utils.logging import get_logger, log_exception

logger = get_logger(__name__)

# Whole words only: "inf" is also inside "infer", "information", "influence"; "nan" inside "finance".
_NON_FINITE_TOKEN = re.compile(r"\b(?:nans?|infs?|infinit(?:e|y|ies))\b")


def safe_uncertainties_from_pcov(pcov: np.ndarray, n_params: int) -> np.ndarray:
    """Uncertainties from a covariance diagonal, with NO fabricated floor.

    Historically this floored every near-zero or non-finite variance to
    ``1e-10`` (sigma ``1e-5``), which reported a tiny "known" uncertainty for
    exactly the directions the solver could NOT determine (singular /
    pseudo-inverse null space). The shared rule now is: a non-finite or
    negative variance reads as ``NaN`` ("unknown"), an exact zero reads as
    ``0.0`` (structural: fixed / frozen slot), and a shape mismatch is all-NaN.
    Callers that need the whole-matrix placeholder verdict use
    :func:`xpcsjax.optimization.nlsq.covariance.finalize_covariance`.
    """
    if pcov is None or np.asarray(pcov).shape != (n_params, n_params):
        return np.full(n_params, np.nan)
    diag = np.asarray(np.diag(pcov), dtype=np.float64)
    ok = np.isfinite(diag) & (diag >= 0.0)
    if not ok.all():
        logger.warning(
            f"Covariance has {int((~ok).sum())}/{n_params} non-finite or negative "
            "variances; reporting NaN uncertainty there."
        )
    return np.where(ok, np.sqrt(np.clip(diag, 0.0, None)), np.nan)


DROPPED_CHUNKS_NOTE = "nlsq_dropped_chunks"  # prefix of the recovery_actions entries
_FINALIZE = "_finalize_chunked_results"  # nlsq 0.8.1 and 0.8.2, LargeDatasetFitter
_wrap_lock = threading.Lock()
_capture = threading.local()  # .sink: the calling thread's open capture


class NLSQInternalsError(Exception):
    """NLSQ lacks the internals that dropped-chunk detection reads.

    Not a ``ValueError`` or ``RuntimeError``: the recovery and fallback loops
    must not retry it.
    """


class _Sink(list[str]):
    error: NLSQInternalsError | None = None


def _internals_error(what: str) -> NLSQInternalsError:
    return NLSQInternalsError(
        f"Cannot detect dropped chunks: {what}. xpcsjax reads internals of nlsq 0.8.2 "
        f"(LargeDatasetFitter.{_FINALIZE}); install that version."
    )


def _chunk_reports(fitter: Any, result: Any) -> list[str]:
    """List the two ways NLSQ leaves chunks out of a finalised chunked fit."""
    chunks = result["chunk_results"]
    failed = [chunk for chunk in chunks if not chunk.get("success")]
    n_unusable = fitter._n_unusable_cov_chunks
    reports = []
    if failed:
        reports.append(
            f"{len(failed)} of {len(chunks)} chunks failed and were dropped from the fit "
            f"({sum(chunk.get('n_points', 0) for chunk in failed)} points; indices "
            f"{[chunk.get('chunk_idx') for chunk in failed]}); "
            "the result uses the remaining data only."
        )
    if n_unusable:
        reports.append(
            f"{n_unusable} of {result['n_chunks']} chunks had unusable covariance and "
            "were excluded from the precision-weighted combination."
        )
    return reports


def _wrap_chunk_finalize() -> None:
    """Install, once and for good, the wrap that reports dropped chunks."""
    try:
        from nlsq.streaming.large_dataset import LargeDatasetFitter

        original = getattr(LargeDatasetFitter, _FINALIZE)
    except (ImportError, AttributeError) as exc:
        raise _internals_error(str(exc)) from exc
    if getattr(original, "_xpcsjax_reports_chunks", False):
        return

    @functools.wraps(original)
    def finalize(self: Any, *args: Any, **kwargs: Any) -> Any:
        sink = getattr(_capture, "sink", None)
        if sink is not None and not hasattr(self, "_n_unusable_cov_chunks"):
            # The original would raise inside NLSQ, which swallows it.
            sink.error = _internals_error("_n_unusable_cov_chunks is missing")
        result = original(self, *args, **kwargs)
        if sink is not None:
            try:
                sink.extend(_chunk_reports(self, result))
            except (AttributeError, KeyError, TypeError) as exc:
                # NLSQ catches whatever is raised here and returns a failed fit,
                # which would be retried: capture_dropped_chunks raises it instead.
                sink.error = _internals_error(f"{type(exc).__name__}: {exc}")
        return result

    finalize._xpcsjax_reports_chunks = True  # type: ignore[attr-defined]
    setattr(LargeDatasetFitter, _FINALIZE, finalize)


@contextlib.contextmanager
def capture_dropped_chunks() -> Iterator[list[str]]:
    """Collect the chunks NLSQ leaves out of a chunked fit run by this thread.

    ``curve_fit_large``'s chunked engine returns a bare ``(popt, pcov)``, so the
    counts are read where NLSQ finalises the chunked result, which it does on the
    calling thread. A nested capture takes the reports of the fits run inside it.

    Raises
    ------
    NLSQInternalsError
        If NLSQ no longer has the internals read here. It replaces an exception
        raised by the body, which becomes its cause.
    """
    with _wrap_lock:
        _wrap_chunk_finalize()
    found = _Sink()
    outer = getattr(_capture, "sink", None)
    _capture.sink = found
    try:
        yield found
    except Exception as exc:
        if found.error is not None:
            raise found.error from exc
        raise
    finally:
        _capture.sink = outer
    if found.error is not None:
        raise found.error


def execute_with_recovery(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    xdata: np.ndarray,
    ydata: np.ndarray,
    initial_params: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    strategy: OptimizationStrategy,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    loss_name: str,
    x_scale_value: float | str | np.ndarray,
    handle_nlsq_result_fn: Callable,
    curve_fit_fn: Callable,
    curve_fit_large_fn: Callable,
    callback: Callable | None = None,
    convergence: dict[str, float] | None = None,
    sigma: np.ndarray | None = None,
    progress: dict | None = None,
    max_attempts: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict, list[str], str]:
    """Execute optimization with automatic error recovery (T022-T024).

    Implements intelligent retry strategies across up to three attempts:
    the first uses the original parameters, and subsequent attempts apply
    recovery actions chosen by :func:`diagnose_error` (e.g. parameter
    perturbation). Parameter stagnation or identity covariance triggers a
    perturbed retry. On exhaustion, a ``RuntimeError`` carries comprehensive
    diagnostics.

    Parameters
    ----------
    residual_fn : Callable
        Residual function.
    xdata, ydata : np.ndarray
        Data arrays.
    initial_params : np.ndarray
        Initial parameter guess.
    bounds : tuple[np.ndarray, np.ndarray] | None
        Parameter bounds, or None.
    strategy : OptimizationStrategy
        Optimization strategy to use.
    log : logging.Logger | logging.LoggerAdapter
        Logger instance.
    loss_name : str
        Loss function name.
    x_scale_value : float | str | np.ndarray
        Scaling value for parameters.
    handle_nlsq_result_fn : Callable
        Function to normalize NLSQ results.
    curve_fit_fn : Callable
        Standard ``curve_fit`` function.
    curve_fit_large_fn : Callable
        Large-dataset ``curve_fit`` function.
    callback : Callable | None, optional
        Per-iteration L4 monitor callback (strictly observational).
    sigma : np.ndarray | None, optional
        Per-point uncertainty forwarded to ``curve_fit_fn``/``curve_fit_large_fn``.
    progress : dict | None, optional
        User progress controls (``optimization.nlsq.progress``).
    max_attempts : int | None, optional
        Total solve attempts (``recovery.max_attempts``, floored at 1); ``None`` keeps 3.

    Returns
    -------
    tuple
        ``(popt, pcov, info, recovery_actions, convergence_status)``.

    Raises
    ------
    RuntimeError
        If optimization fails after all retry attempts or the error is
        diagnosed as unrecoverable.
    """
    recovery_actions: list[str] = []
    current_params = initial_params.copy()

    # Resolve solver tolerances from the caller's NLSQ config when supplied,
    # falling back to the recovery-path defaults only for keys left unset. This
    # makes the recovery executor honor user ftol/gtol/xtol/max_iterations instead
    # of always hard-coding 1e-6 / 5000.
    _conv = convergence or {}
    # ``recovery.max_attempts`` (floor of 1); unset keeps the historical 3.
    max_retries = 3 if max_attempts is None else max(1, int(max_attempts))
    _tol_kwargs: dict[str, Any] = {
        "gtol": float(_conv.get("gtol", 1e-6)),
        "ftol": float(_conv.get("ftol", 1e-6)),
        "max_nfev": int(_conv.get("max_nfev", 5000)),
    }
    if _conv.get("xtol") is not None:
        # xtol was not passed on the legacy path; only forward it when the config
        # explicitly sets it, so the default recovery solve stays unchanged.
        _tol_kwargs["xtol"] = float(_conv["xtol"])

    # Initial cost for optimization success tracking is computed lazily inside
    # the retry loop below (not here) so a residual_fn(initial_params) failure
    # -- e.g. a domain error at a pathological caller-supplied starting point
    # -- goes through the same diagnose_error()/retry machinery as every other
    # failure in this function, instead of crashing before the loop even starts.
    initial_cost: float | None = None
    # Lowest-cost usable solve whose covariance came back NaN/Inf.
    # Keyed by ``(dropped_chunks_flag, cost)``; the flag is always 0 under the linear loss.
    best_unknown: tuple[tuple[int, float], np.ndarray, np.ndarray, dict] | None = None

    def _residuals_at(params: np.ndarray) -> np.ndarray:
        """Return the data-only residual vector at ``params`` from the residual callable."""
        return data_residuals_at(residual_fn, xdata, ydata, sigma, params)

    def _cost_at(params: np.ndarray) -> float:
        """Return the solver cost ``0.5 · Σρ`` at ``params`` from the residual callable."""
        residuals = _residuals_at(params)
        if loss_name != "linear":
            return 0.5 * host_cost(residuals, loss_name)
        return float(0.5 * np.sum(_rho(loss_name, residuals**2)[0]))

    def _ineligible(params: np.ndarray, result: Any) -> bool:
        """Return True when a non-linear-loss candidate has no finite configured cost.

        Parameters, the native cost the backend reported and the data-only residual (and its sum
        of squares, the published ``chi_squared``) must all be finite. The linear loss keeps the
        legacy checks and evaluates nothing extra.
        """
        if loss_name == "linear":
            return False
        native = getattr(result, "cost", None)
        return not np.isfinite(
            data_cost(params, None if native is None else float(native), _residuals_at, loss_name)
        )

    def _objective(params: np.ndarray, result: Any) -> float:
        """Return the solver cost ``0.5 · Σρ``, computing it when none is reported."""
        cost = getattr(result, "cost", None)
        return float(cost) if cost is not None else _cost_at(params)

    def _accept_unknown() -> tuple[np.ndarray, np.ndarray, dict, list[str], str]:
        assert best_unknown is not None
        _, popt, pcov, info = best_unknown
        log.warning(
            "No attempt returned a finite covariance; accepting the lowest-cost "
            "solve with covariance unknown (NaN, covariance_is_placeholder=True)."
        )
        info["covariance_is_placeholder"] = True
        unknown = np.full_like(np.asarray(pcov, dtype=float), np.nan)
        return popt, unknown, info, recovery_actions, "converged"

    def _complete_fit_outranks(info: dict) -> bool:
        """Whether a kept complete attempt must be returned instead of this dropped-chunk one.

        Under a non-linear loss a partial fit never displaces an earlier complete one. The
        linear loss keeps the legacy order.
        """
        return (
            loss_name != "linear"
            and bool(info.get("dropped_chunks"))
            and best_unknown is not None
            and best_unknown[0][0] == 0
        )

    # The solvers reject ``bounds=None``; "unbounded" is spelled (-inf, inf).
    _solver_bounds = bounds if bounds is not None else (-np.inf, np.inf)

    # Determine if we should use large dataset functions
    use_large = strategy != OptimizationStrategy.STANDARD
    show_progress = strategy in [
        OptimizationStrategy.LARGE,
        OptimizationStrategy.CHUNKED,
        OptimizationStrategy.STREAMING,
    ]

    # User progress controls (``optimization.nlsq.progress``); None keeps the defaults.
    _solver_verbose, show_progress = solver_progress_options(progress, 2, show_progress)
    for attempt in range(max_retries):
        try:
            log.info(
                f"Optimization attempt {attempt + 1}/{max_retries} ({strategy.value} strategy)"
            )

            if initial_cost is None:
                # Same residual construction as the solver cost (see ``_cost_at``).
                initial_cost = _cost_at(current_params)

            if use_large:
                log.debug("Using curve_fit_large with NLSQ automatic memory management")

                x_scale_large: np.ndarray | float | str
                if isinstance(x_scale_value, (int, float)):
                    x_scale_large = np.abs(current_params) + 1e-3
                    log.info(
                        f"Replacing scalar x_scale={x_scale_value} with magnitude-based scaling"
                    )
                else:
                    # ndarray (per-parameter scaling) or a solver keyword like "jac"
                    # (the default) — both are valid x_scale values on their own;
                    # only a bare numeric scalar needs conversion.
                    x_scale_large = x_scale_value

                _large_strategy = chunked_gls_strategy(
                    stability="auto",
                    loss=loss_name,
                    x_scale=x_scale_large,
                    verbose=_solver_verbose,
                    **_tol_kwargs,
                )
                with capture_dropped_chunks() as dropped_chunks:
                    result = curve_fit_large_fn(
                        residual_fn,
                        xdata,
                        ydata,
                        p0=current_params.tolist(),
                        sigma=sigma,
                        bounds=_solver_bounds,
                        show_progress=show_progress,
                        strategy=_large_strategy,
                    )
                popt, pcov, info = handle_nlsq_result_fn(result, OptimizationStrategy.LARGE)
                info["initial_cost"] = initial_cost
                flag_chunked_gls(info, _large_strategy, len(ydata))
                if dropped_chunks:
                    info["dropped_chunks"] = list(dropped_chunks)
            else:
                x_scale_array = np.abs(current_params) + 1e-3

                n_show = min(8, len(current_params))
                log.info(
                    f"DEBUG: Bounds and scaling (showing first {n_show} of {len(current_params)} params):"
                )
                if bounds is not None:
                    lower, upper = bounds
                    for i in range(n_show):
                        log.info(
                            f"  param[{i}]: [{lower[i]:.6f}, {upper[i]:.6f}], "
                            f"initial={current_params[i]:.6f}, x_scale={x_scale_array[i]:.6e}"
                        )
                else:
                    log.info("  bounds=None (unbounded)")
                    for i in range(n_show):
                        log.info(
                            f"  param[{i}]: initial={current_params[i]:.6f}, "
                            f"x_scale={x_scale_array[i]:.6e}"
                        )

                from xpcsjax.optimization.nlsq.gradient_monitor import (
                    _get_debug_curvefit_callback,
                )

                _std_kwargs: dict = dict(
                    sigma=sigma,
                    bounds=_solver_bounds,
                    loss=loss_name,
                    x_scale=x_scale_array,
                    verbose=_solver_verbose,
                    stability="auto",
                    rescale_data=False,
                    **_tol_kwargs,
                )
                if callback is not None and "callback" not in _std_kwargs:
                    # Real L4 per-iteration monitor callback (strictly
                    # observational); takes precedence over the Task-0 debug seam.
                    _std_kwargs["callback"] = callback
                _dbg_cb = _get_debug_curvefit_callback()
                if _dbg_cb is not None and "callback" not in _std_kwargs:
                    _std_kwargs["callback"] = _dbg_cb
                result = curve_fit_fn(
                    residual_fn,
                    xdata,
                    ydata,
                    p0=current_params.tolist(),
                    **_std_kwargs,
                )
                popt, pcov = result
                info = {"initial_cost": initial_cost}

                log.info("=" * 80)
                log.info("NLSQ curve_fit RESULT DIAGNOSTICS")
                log.info("=" * 80)
                log.info(f"  Initial params (p0):  {current_params}")
                log.info(f"  Fitted params (popt): {popt}")
                log.info(f"  Params changed: {not np.allclose(popt, current_params, rtol=1e-10)}")
                log.info(f"  pcov shape: {pcov.shape}")
                log.info(f"  pcov diagonal (uncertainties^2): {np.diag(pcov)}")
                log.info(f"  pcov condition number: {np.linalg.cond(pcov):.2e}")

                zero_unc_mask = np.abs(np.diag(pcov)) < 1e-15
                if np.any(zero_unc_mask):
                    zero_indices = np.where(zero_unc_mask)[0]
                    log.warning(
                        f"ZERO UNCERTAINTIES detected for parameters at indices: {zero_indices}"
                    )
                    log.warning("   This indicates singular/ill-conditioned Jacobian matrix!")
                    log.warning("   Affected parameters were likely NOT optimized by NLSQ.")
                log.info("=" * 80)

            # A backend that stopped on its evaluation budget with a finite candidate and cost is
            # reported as such (max_iter, never success) even if it stopped before moving: the
            # stagnation/covariance retries below are for unexplained results, not a budget stop.
            candidate_ineligible = _ineligible(popt, result)
            if (
                is_backend_budget_stop(result)
                and np.all(np.isfinite(popt))
                and not candidate_ineligible
            ):
                budget_cost = _objective(popt, result)
                if np.isfinite(budget_cost) and _complete_fit_outranks(info):
                    recovery_actions.append("dropped_chunks_after_complete_fit")
                    return _accept_unknown()
                if np.isfinite(budget_cost):
                    info["initial_cost"] = info.get("initial_cost", initial_cost)
                    status = apply_backend_outcome(result, info, "converged")
                    recovery_actions.append(f"backend_{status}")
                    log.warning(
                        f"Backend stopped on its evaluation budget (nfev {info.get('nfev')}); "
                        f"reporting {status!r} with the current candidate"
                    )
                    return popt, pcov, info, recovery_actions, status
            # Validate result
            params_unchanged = np.allclose(popt, current_params, rtol=1e-10)
            identity_covariance = np.allclose(pcov, np.eye(len(popt)), rtol=1e-10)
            # A solve that moved the parameters but returned a NaN/Inf covariance
            # is retried from a perturbed start, which often yields a real
            # covariance. If no attempt does, the best usable one (solver did not
            # report failure, parameters and objective finite) is converged with
            # UNKNOWN covariance, not failed: nlsq >= 0.8 returns all-inf whenever
            # a rank-deficient Jacobian's pseudo-inverse cannot be trusted.
            # Not stored in ``info``: it only decides what may be accepted below.
            solver_success = bool(getattr(result, "success", info.get("success", True)))
            # A failed solve with a zero variance has no covariance either: the
            # public result discards such a matrix (``finalize_covariance``).
            pcov_unusable = not np.all(np.isfinite(pcov)) or (
                not solver_success and not np.all(np.diag(pcov) > 0.0)
            )
            stagnated = params_unchanged or identity_covariance
            if (
                pcov_unusable
                and not stagnated
                and solver_success
                and np.all(np.isfinite(popt))
                and not candidate_ineligible
            ):
                cost = _objective(popt, result)
                # Under a non-linear loss a complete attempt outranks one with dropped chunks.
                rank = (
                    1 if loss_name != "linear" and info.get("dropped_chunks") else 0,
                    cost,
                )
                if np.isfinite(cost) and (best_unknown is None or rank < best_unknown[0]):
                    best_unknown = (rank, popt, pcov, info)
            if (
                attempt >= max_retries - 1
                and best_unknown is not None
                and (pcov_unusable or stagnated or candidate_ineligible)
            ):
                return _accept_unknown()

            if params_unchanged or identity_covariance or pcov_unusable or candidate_ineligible:
                log.warning(
                    f"Potential optimization failure detected:\n"
                    f"  Parameters unchanged: {params_unchanged}\n"
                    f"  Identity covariance: {identity_covariance}\n"
                    f"  Unusable covariance: {pcov_unusable}\n"
                    f"  Ineligible (no finite configured cost): {candidate_ineligible}\n"
                    f"  This may indicate NLSQ streaming bug or failed optimization"
                )

                if attempt < max_retries - 1:
                    if candidate_ineligible:
                        recovery_actions.append("retry_non_finite_residual")
                    elif params_unchanged or identity_covariance:
                        recovery_actions.append("detected_parameter_stagnation")
                    elif not np.all(np.isfinite(pcov)):
                        recovery_actions.append("retry_non_finite_covariance")
                    else:
                        recovery_actions.append("retry_non_positive_variance")
                    log.info("Retrying with perturbed parameters...")
                    _rng = np.random.default_rng(seed=42 + attempt)
                    # Use an absolute-value scale with a unit floor so parameters
                    # that are exactly zero still receive a non-zero perturbation
                    # (a purely multiplicative kick cannot escape a zero value).
                    perturb_scale = np.where(
                        np.abs(current_params) > 1e-12, np.abs(current_params), 1.0
                    )
                    perturbation = (
                        0.05 * perturb_scale * _rng.uniform(-1, 1, size=len(current_params))
                    )
                    current_params = current_params + perturbation
                    if bounds is not None:
                        current_params = np.clip(current_params, bounds[0], bounds[1])
                    continue
                log.error(
                    "No usable solve after all retries (see the flags above). "
                    "This may indicate a bug in NLSQ or an intractable problem."
                )
                # Honest status: a detected stagnation on the final attempt is
                # a failure, not a convergence. Returning "converged" here would
                # silently mislabel an unoptimized fit as successful.
                recovery_actions.append(
                    "non_finite_residual_after_all_retries"
                    if candidate_ineligible
                    else "stagnation_after_all_retries"
                    if stagnated
                    else "unusable_covariance_after_all_retries"
                )
                return popt, pcov, info, recovery_actions, "failed"

            if _complete_fit_outranks(info):
                recovery_actions.append("dropped_chunks_after_complete_fit")
                return _accept_unknown()
            # Success!
            # Always "converged": the retry history lives in recovery_actions, and
            # any other string is read as a failure by OptimizationResult.success.
            # A backend that declared failure (e.g. evaluation budget exhausted) is never
            # reported converged; tuple-only results carry no metadata and keep the heuristic.
            status = apply_backend_outcome(result, info, "converged")
            if status == "converged":
                log.info(f"Optimization converged on attempt {attempt + 1}")
            else:
                log.warning(
                    f"Backend reported success=False (status {getattr(result, 'status', '?')}, "
                    f"nfev {info.get('nfev')}); reporting {status!r}"
                )
                recovery_actions.append(f"backend_{status}")
            return popt, pcov, info, recovery_actions, status

        except (
            ValueError,
            RuntimeError,
            TypeError,
            AttributeError,
            OSError,
            MemoryError,
        ) as e:
            log_exception(
                log,
                e,
                context={
                    "attempt": attempt + 1,
                    "max_retries": max_retries,
                    "strategy": strategy.value,
                    "n_params": len(current_params),
                    "params_summary": f"[{current_params[0]:.4g}, ..., {current_params[-1]:.4g}]",
                },
                level=logging.WARNING,
            )

            diagnostic = diagnose_error(
                error=e,
                params=current_params,
                bounds=bounds,
                attempt=attempt,
            )

            log.warning(
                f"Attempt {attempt + 1} failed: {diagnostic['error_type']}",
            )
            log.info(f"Diagnostic: {diagnostic['message']}")

            recovery_strategy = diagnostic["recovery_strategy"]
            unrecoverable = recovery_strategy.get("action") == "no_recovery_available"
            if best_unknown is not None and (unrecoverable or attempt >= max_retries - 1):
                # An earlier attempt solved the problem; a failed retry does not undo it.
                recovery_actions.append(f"retry_raised_{diagnostic['error_type']}")
                return _accept_unknown()
            if unrecoverable:
                error_msg = (
                    f"Optimization failed: {diagnostic['error_type']} (unrecoverable)\n"
                    f"Diagnostic: {diagnostic['message']}\n"
                    f"Suggestions:\n"
                )
                for suggestion in diagnostic["suggestions"]:
                    error_msg += f"  - {suggestion}\n"

                log.error(error_msg)
                if isinstance(e, MemoryError):
                    # Retrying the same allocation cannot help, and a RuntimeError would be
                    # read by callers as a failure to escalate to a denser strategy.
                    raise
                raise RuntimeError(error_msg) from e

            if attempt < max_retries - 1:
                recovery_actions.append(recovery_strategy["action"])
                params_before = current_params.copy()

                log.info(f"Applying recovery: {recovery_strategy['action']}")

                current_params = recovery_strategy["new_params"]

                log.info(
                    f"Recovery parameter adjustment:\n"
                    f"  Before: [{params_before[0]:.4g}, ..., {params_before[-1]:.4g}]\n"
                    f"  After:  [{current_params[0]:.4g}, ..., {current_params[-1]:.4g}]\n"
                    f"  Max change: {np.max(np.abs(current_params - params_before)):.4g}"
                )

                continue
            error_msg = (
                f"Optimization failed after {max_retries} attempts.\n"
                f"Recovery actions attempted: {recovery_actions}\n"
                f"Final diagnostic: {diagnostic['message']}\n"
                f"Suggestions:\n"
            )
            for suggestion in diagnostic["suggestions"]:
                error_msg += f"  - {suggestion}\n"

            log.error(error_msg)
            raise RuntimeError(error_msg) from e

    # Unreachable: loop always returns or raises, but mypy needs this
    raise RuntimeError("Optimization failed: exhausted all retry attempts")


def diagnose_error(
    error: Exception,
    params: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    attempt: int,
) -> dict[str, Any]:
    """Diagnose an optimization error and propose a recovery strategy.

    Classifies the error (out-of-memory, convergence failure, bounds
    violation, ill-conditioned Jacobian, numerical instability, or unknown)
    and returns actionable suggestions plus a concrete recovery action.

    Parameters
    ----------
    error : Exception
        Exception raised during optimization.
    params : np.ndarray
        Current parameter values.
    bounds : tuple[np.ndarray, np.ndarray] | None
        Parameter bounds, or None.
    attempt : int
        Current attempt number (0-indexed).

    Returns
    -------
    dict[str, Any]
        Diagnostic dictionary with ``error_type``, ``message``,
        ``suggestions``, and a ``recovery_strategy`` (which may carry
        ``new_params`` or signal ``no_recovery_available``).
    """
    error_str = str(error).lower()
    error_type = type(error).__name__

    diagnostic: dict[str, Any] = {
        "error_type": error_type,
        "message": str(error),
        "suggestions": [],
        "recovery_strategy": {},
    }

    # A typed allocation failure (NumPy's ``Unable to allocate ...`` is a MemoryError subclass
    # with no "out of memory" text) is the same condition as the text heuristic below.
    if is_allocation_failure(error):
        diagnostic["error_type"] = "out_of_memory"
        diagnostic["suggestions"] = [
            "Dataset too large for available CPU memory",
            "IMMEDIATE FIX: Reduce dataset size:",
            "  - Enable phi angle filtering in config (reduce angles from 23 to 8-12)",
            "  - Reduce time points via subsampling (1001x1001 -> 200x200)",
            "  - Use smaller time window in config (frames: 1000-2000 -> 1000-1500)",
            "ALTERNATIVE: Increase system memory or use machine with more RAM",
            "NOTE: the chunked large-data tier does not lower memory use; reduce the data first",
        ]
        diagnostic["recovery_strategy"] = {
            "action": "no_recovery_available",
            "reason": "Memory exhaustion requires data reduction",
            "suggested_actions": [
                "enable_angle_filtering",
                "reduce_time_points",
                "increase_system_memory",
            ],
        }

    elif "convergence" in error_str or "max" in error_str or "iteration" in error_str:
        diagnostic["error_type"] = "convergence_failure"
        diagnostic["suggestions"] = [
            "Try different initial parameters",
            "Relax convergence tolerance",
            "Check if data quality is sufficient",
            "Verify parameter bounds are reasonable",
        ]

        # Absolute-value scale with a unit floor (mirrors the stagnation-retry
        # perturbation above) so a parameter that starts at exactly 0 still
        # receives a non-zero perturbation — a purely multiplicative kick
        # (``params * (1 + noise)``) can never move it.
        perturb_scale = np.where(np.abs(params) > 1e-12, np.abs(params), 1.0)
        if attempt == 0:
            perturbation = np.random.default_rng(seed=42).standard_normal(params.shape) * 0.1
            new_params = params + perturb_scale * perturbation
            if bounds is not None:
                new_params = np.clip(new_params, bounds[0], bounds[1])
            diagnostic["recovery_strategy"] = {
                "action": "perturb_initial_parameters_10pct",
                "new_params": new_params,
            }
        else:
            perturbation = np.random.default_rng(seed=123).standard_normal(params.shape) * 0.2
            new_params = params + perturb_scale * perturbation
            if bounds is not None:
                new_params = np.clip(new_params, bounds[0], bounds[1])
            diagnostic["recovery_strategy"] = {
                "action": "perturb_initial_parameters_20pct",
                "new_params": new_params,
            }

    elif "bound" in error_str or "constraint" in error_str:
        diagnostic["error_type"] = "bounds_violation"
        diagnostic["suggestions"] = [
            "Check that lower bounds < upper bounds",
            "Verify bounds are physically reasonable",
            "Consider expanding bounds if parameters consistently hit limits",
        ]
        if bounds is not None:
            lower, upper = bounds
            range_width = upper - lower
            new_params = lower + 0.5 * range_width
            diagnostic["recovery_strategy"] = {
                "action": "reset_to_bounds_center",
                "new_params": new_params,
            }
        else:
            new_params = params * 0.9
            diagnostic["recovery_strategy"] = {
                "action": "scale_parameters_0.9x",
                "new_params": new_params,
            }

    elif "singular" in error_str or "condition" in error_str or "rank" in error_str:
        diagnostic["error_type"] = "ill_conditioned_jacobian"
        diagnostic["suggestions"] = [
            "Data may be insufficient to constrain all parameters",
            "Consider fixing some parameters",
            "Check for parameter correlation",
            "Verify data quality and noise levels",
        ]
        new_params = params * 0.1
        if bounds is not None:
            new_params = np.clip(new_params, bounds[0], bounds[1])
        diagnostic["recovery_strategy"] = {
            "action": "scale_parameters_0.1x_for_conditioning",
            "new_params": new_params,
        }

    elif _NON_FINITE_TOKEN.search(error_str) or "not finite" in error_str:
        diagnostic["error_type"] = "numerical_instability"
        diagnostic["suggestions"] = [
            "Check for extreme parameter values",
            "Verify data contains no NaN/Inf values",
            "Consider parameter rescaling",
            "Check residual function implementation",
        ]
        if bounds is not None:
            lower, upper = bounds
            # An infinite bound (unbounded parameter) makes the midpoint
            # NaN/inf — fall back to the same safe default as the no-bounds
            # case for those components instead of feeding a non-finite
            # value back into the numerical-instability recovery it exists
            # to escape. inf-inf is anticipated here, so silence the
            # transient invalid-value warning.
            with np.errstate(invalid="ignore"):
                range_width = upper - lower
                midpoint = lower + 0.5 * range_width
            new_params = np.where(np.isfinite(midpoint), midpoint, 0.5)
        else:
            new_params = np.ones_like(params) * 0.5
        diagnostic["recovery_strategy"] = {
            "action": "reset_to_bounds_center",
            "new_params": new_params,
        }

    else:
        diagnostic["error_type"] = "unknown_error"
        diagnostic["suggestions"] = [
            f"Unexpected error: {error_type}",
            "Check data format and residual function",
            "Verify NLSQ package installation",
            "Consult error message for details",
        ]
        perturbation = np.random.default_rng(seed=99 + attempt).standard_normal(params.shape) * 0.05
        # Absolute-value scale with a unit floor (mirrors the stagnation-retry
        # perturbation) so a zero-valued parameter still moves.
        perturb_scale = np.where(np.abs(params) > 1e-12, np.abs(params), 1.0)
        new_params = params + perturb_scale * perturbation
        if bounds is not None:
            new_params = np.clip(new_params, bounds[0], bounds[1])
        diagnostic["recovery_strategy"] = {
            "action": "generic_perturbation_5pct",
            "new_params": new_params,
        }

    return diagnostic


def collapsed_fit_nrmse(
    raw_residuals: np.ndarray, ydata: np.ndarray, stratified_data: Any
) -> float:
    """Unweighted RMS residual over the data's spread about each angle's mean.

    A constant per angle scores 1, as in ``results.flag_unexplained_fit``. NaN when the
    spread is zero or a residual is not finite.
    """
    r = np.asarray(raw_residuals, dtype=np.float64)
    y = np.asarray(ydata, dtype=np.float64)
    if r.size == 0 or r.size != y.size or not np.all(np.isfinite(r)):
        return float("nan")
    if hasattr(stratified_data, "phi_flat"):
        phi = np.asarray(stratified_data.phi_flat)
    else:
        n_rows = np.size(stratified_data.phi)
        phi = np.repeat(np.arange(n_rows), y.size // n_rows)
    _, inv = np.unique(phi, return_inverse=True)
    means = np.bincount(inv, weights=y) / np.bincount(inv)
    spread = float(np.mean((y - means[inv]) ** 2))
    return float(np.sqrt(np.mean(r**2) / spread)) if spread > 0.0 else float("nan")


def build_quantile_rescue_params(
    validated_params: np.ndarray,
    stratified_data: Any,
    *,
    head_len: int,
    head_free: np.ndarray,
    resolved_per_angle_mode: str | None,
    nlsq_bounds: tuple[np.ndarray, np.ndarray] | None,
    full_nlsq_bounds: tuple[np.ndarray, np.ndarray] | None,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
) -> np.ndarray | None:
    """Build a rescue starting vector with data-estimated (quantile) scaling.

    Keeps the original physical start and respects held scaling slots
    (``head_free``) and solver bounds (``nlsq_bounds``). Returns ``None`` when
    there are no free scaling slots, the estimate is non-finite, or it already
    matches the original scaling start.
    """
    n_head_free = int(np.sum(head_free))
    if head_len <= 0 or n_head_free == 0 or resolved_per_angle_mode == "constant":
        return None

    from xpcsjax.optimization.nlsq.parameter_utils import (
        compute_quantile_per_angle_scaling,
        strip_by_mask,
    )

    contrast_bounds = (0.0, 1.0)
    offset_bounds = (0.5, 1.5)
    if full_nlsq_bounds is not None and head_len >= 2:
        half = head_len // 2
        c_lo = float(np.min(full_nlsq_bounds[0][:half]))
        c_hi = float(np.max(full_nlsq_bounds[1][:half]))
        o_lo = float(np.min(full_nlsq_bounds[0][half:head_len]))
        o_hi = float(np.max(full_nlsq_bounds[1][half:head_len]))
        if np.isfinite(c_lo) and np.isfinite(c_hi) and c_lo < c_hi:
            contrast_bounds = (c_lo, c_hi)
        if np.isfinite(o_lo) and np.isfinite(o_hi) and o_lo < o_hi:
            offset_bounds = (o_lo, o_hi)

    c_est, o_est = compute_quantile_per_angle_scaling(
        stratified_data,
        contrast_bounds=contrast_bounds,
        offset_bounds=offset_bounds,
        logger=log,
    )
    if head_len == 2:
        full_head = np.array([float(np.mean(c_est)), float(np.mean(o_est))], dtype=np.float64)
    else:
        full_head = np.concatenate(
            [np.asarray(c_est, dtype=np.float64), np.asarray(o_est, dtype=np.float64)]
        )
    if full_head.size != head_len:
        return None

    free_head = strip_by_mask(full_head, head_free)
    if nlsq_bounds is not None:
        free_head = np.clip(free_head, nlsq_bounds[0][:n_head_free], nlsq_bounds[1][:n_head_free])
    if not np.all(np.isfinite(free_head)):
        return None
    if np.allclose(free_head, validated_params[:n_head_free], rtol=1e-4, atol=1e-4):
        return None

    rescue = np.array(validated_params, dtype=np.float64, copy=True)
    rescue[:n_head_free] = free_head
    return rescue


def build_least_squares_rescue_params(
    start: np.ndarray,
    residual_at: Callable[[np.ndarray], np.ndarray],
    n_scaling: int,
    nlsq_bounds: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Return ``start`` with its ``n_scaling`` leading slots set to the best contrast and offset.

    The model is linear in contrast and offset, so for the physics in ``start`` they follow
    from one bounded linear least-squares fit. ``residual_at`` is the data residual of a solver
    vector; it is evaluated ``n_scaling + 1`` times.
    """
    from scipy.optimize import lsq_linear
    from scipy.sparse import csc_matrix, hstack

    rescue = np.array(start, dtype=np.float64, copy=True)
    rescue[:n_scaling] = 0.0
    base = np.asarray(residual_at(rescue), dtype=np.float64)
    columns = []
    for i in range(n_scaling):
        rescue[i] = 1.0
        # Sparse: in ``individual`` mode a slot touches the rows of one angle only.
        columns.append(csc_matrix((np.asarray(residual_at(rescue)) - base)[:, None]))
        rescue[i] = 0.0
    lower, upper = (-np.inf, np.inf) if nlsq_bounds is None else nlsq_bounds
    bounds = (
        np.broadcast_to(lower, rescue.shape)[:n_scaling],
        np.broadcast_to(upper, rescue.shape)[:n_scaling],
    )
    rescue[:n_scaling] = lsq_linear(hstack(columns, format="csc"), -base, bounds=bounds).x
    return rescue


def raise_d_offset_bound(
    start: np.ndarray, bounds: tuple[np.ndarray, np.ndarray], index: int, *, start_is_lost: bool
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Keep ``D_offset`` (slot ``index``) from falling below zero during one solve.

    A negative start value is kept as the lower bound, unless the diffusion term is already
    lost there. Returns ``bounds`` itself when the user's bounds leave no room for this.
    """
    floor = 0.0 if start_is_lost else min(0.0, float(start[index]))
    lower, upper = bounds
    if not lower[index] < floor < upper[index]:
        return start, bounds
    start, lower = np.array(start, dtype=np.float64), np.array(lower, dtype=np.float64)
    start[index] = max(start[index], floor)
    lower[index] = floor
    return start, (lower, upper)


def large_route_start(
    data: Any,
    start: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    n_physical: int,
    resolved: Any,
    scaling: dict[str, list[float]] | None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    """Estimate dense scaling starts on at most four angles and 64 frames.

    Move a diffusion-free start toward zero D_offset when allowed. Keep the
    caller's bounds so the single retry can still fit a negative D_offset.
    """
    import jax.numpy as jnp

    from xpcsjax.core.physics_nlsq import compute_g2_scaled
    from xpcsjax.core.physics_utils import diffusion_term_is_lost
    from xpcsjax.optimization.nlsq.data_prep import expand_per_angle_parameters
    from xpcsjax.optimization.nlsq.parameter_utils import parse_per_angle_scaling_overrides

    phi = np.asarray(data.phi).ravel()
    n = phi.size
    start = np.array(start, dtype=np.float64)
    if start.size == 2 + n_physical:
        expanded = expand_per_angle_parameters(start, bounds, n, n_physical)
        start, bounds = expanded.params, expanded.bounds
    if resolved is not None:
        start[-n_physical:] = resolved.values_full
    if (
        bounds is not None
        and (resolved is None or resolved.free_mask[2])
        and diffusion_term_is_lost(data.t1, start[-n_physical:], data.dt)
    ):
        start, _ = raise_d_offset_bound(start, bounds, 2 - n_physical, start_is_lost=True)
    # Hand-built stratified rows need not span a grid. Keep their scaling head.
    if np.ndim(data.g2) != 3:
        return start, bounds
    rows = np.linspace(0, n - 1, min(4, n), dtype=np.int64)
    axis = np.asarray(data.t1)
    t = jnp.asarray(axis[:64, 0] if axis.ndim == 2 else axis[:64], dtype=jnp.float64)
    y = np.asarray(data.g2)[rows, : len(t), : len(t)]
    signal = np.asarray(
        compute_g2_scaled(
            jnp.asarray(start[-n_physical:]),
            t,
            t,
            jnp.asarray(phi[rows]),
            data.q,
            data.L,
            1.0,
            0.0,
            data.dt,
        )
    )
    sigma = getattr(data, "sigma", None)
    divisor = np.ones_like(y) if sigma is None else np.asarray(sigma)[rows, : len(t), : len(t)]
    off = ~np.eye(len(t), dtype=bool)
    valid = off & (divisor > 1e-10) & np.isfinite(divisor)
    if not valid.any():
        return start, bounds

    def residual(p: np.ndarray) -> np.ndarray:
        return (p[0] * signal + p[1] - y)[valid] / divisor[valid]

    estimate = build_least_squares_rescue_params(np.zeros(2), residual, 2, None)
    overrides = parse_per_angle_scaling_overrides(scaling, n, logger)
    for block, value, override in zip(
        start[:-n_physical].reshape(2, n), estimate, overrides, strict=True
    ):
        block[:] = value if override is None else override
    if bounds is not None:
        np.clip(
            start[:-n_physical],
            bounds[0][:-n_physical],
            bounds[1][:-n_physical],
            out=start[:-n_physical],
        )
    return start, bounds
