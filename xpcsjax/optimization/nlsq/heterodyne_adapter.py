"""NLSQ adapters: NLSQAdapter (JAX-traced) and NLSQWrapper (memory-aware fallback).

Import order: nlsq imports appear before JAX so that nlsq can configure
JAX x64 mode before JAX is initialised.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

# ---------------------------------------------------------------------------
# nlsq imports — MUST precede any JAX import so nlsq can set x64 mode
# ---------------------------------------------------------------------------
from nlsq import CurveFit, curve_fit, curve_fit_large
from nlsq.streaming import Auto

try:
    from nlsq import AdaptiveHybridStreamingOptimizer, HybridStreamingConfig

    STREAMING_AVAILABLE = True
except ImportError:
    STREAMING_AVAILABLE = False
    AdaptiveHybridStreamingOptimizer = None  # type: ignore[assignment,misc]
    HybridStreamingConfig = None  # type: ignore[assignment,misc]

import jax.numpy as jnp

from xpcsjax.optimization.nlsq.chunked_gls import chunked_gls_strategy, flag_chunked_gls
from xpcsjax.optimization.nlsq.fallback_chain import is_allocation_failure
from xpcsjax.optimization.nlsq.gradient_monitor import _get_debug_curvefit_callback
from xpcsjax.optimization.nlsq.heterodyne_adapter_base import NLSQAdapterBase
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_memory import NLSQStrategy, select_nlsq_strategy
from xpcsjax.optimization.nlsq.heterodyne_result_builder import (
    build_failed_result,
    build_result_from_nlsq,
)
from xpcsjax.optimization.nlsq.heterodyne_results import NLSQResult, is_budget_stop
from xpcsjax.optimization.nlsq.robust_loss import (
    cost_tier,
    robust_streaming_model,
    solve_applies_loss,
)
from xpcsjax.optimization.nlsq.robust_loss import data_cost as _data_cost
from xpcsjax.utils.logging import get_logger

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Model cache — avoids re-JIT-compiling CurveFit for identical problem shapes
# ---------------------------------------------------------------------------

_MODEL_CACHE_MAX_SIZE = 64
# Rows per pass of the STREAMING tier's robust covariance (each pass evaluates the residual once).
_STREAMING_COVARIANCE_CHUNK = 100_000


def _optimizer_kwargs(config: NLSQConfig, method: str) -> dict:
    """Build the kwargs dict passed to every nlsq CurveFit.curve_fit call.

    Centralises all config→optimizer parameter mapping so every call site
    stays in sync.  ``max_nfev=None`` (unlimited) is omitted so nlsq keeps
    its own default; an explicit int is passed through.
    """
    kw: dict = {
        "method": method,
        "loss": config.loss,
        "ftol": config.ftol,
        "xtol": config.xtol,
        "gtol": config.gtol,
        "x_scale": config.x_scale,
    }
    if config.max_nfev is not None:
        kw["max_nfev"] = config.max_nfev
    return kw


@dataclass(frozen=True)
class ModelCacheKey:
    """Cache key for CurveFit instances.

    Includes phi_angles and scaling_mode so that different multi-angle
    or scaling configurations do not share the same compiled fitter.
    """

    n_data: int
    n_params: int
    phi_angles: tuple[float, ...] | None
    scaling_mode: str
    callable_scope: object | None = None


@dataclass
class CachedModel:
    """A cached CurveFit instance with usage stats."""

    fitter: object  # nlsq.CurveFit
    created_at: float = field(default_factory=time.monotonic)
    last_accessed: float = field(default_factory=time.monotonic)
    n_hits: int = 0


_model_cache: dict[ModelCacheKey, CachedModel] = {}
_cache_stats: dict[str, int] = {"hits": 0, "misses": 0}


def get_or_create_fitter(
    n_data: int,
    n_params: int,
    phi_angles: tuple[float, ...] | None = None,
    scaling_mode: str = "auto",
    callable_scope: object | None = None,
) -> tuple[object, bool]:
    """Get a CurveFit instance from cache or create a new one.

    Parameters
    ----------
    n_data : int
        Number of data points (CurveFit ``flength``).
    n_params : int
        Number of parameters.
    phi_angles : tuple of float, optional
        Azimuthal angles (distinguishes multi-angle configs).
    scaling_mode : str
        Contrast/offset scaling mode (e.g. ``"auto"``, ``"individual"``).
    callable_scope : object, optional
        Residual/model callable that must not share a stateful fitter with
        different residual closures. A per-fit closure is ephemeral and usually captures
        the whole dataset, so a scoped request gets a fresh, uncached fitter: caching it
        would keep every finished dataset alive (up to ``_MODEL_CACHE_MAX_SIZE`` of them)
        for a key nothing can ever hit again.

    Returns
    -------
    tuple of (object, bool)
        The ``CurveFit`` fitter and whether it was a cache hit.
    """
    if callable_scope is not None:
        return CurveFit(flength=int(n_data)), False

    key = ModelCacheKey(
        n_data=n_data,
        n_params=n_params,
        phi_angles=phi_angles,
        scaling_mode=scaling_mode,
        callable_scope=callable_scope,
    )

    if key in _model_cache:
        _model_cache[key].last_accessed = time.monotonic()
        _model_cache[key].n_hits += 1
        _cache_stats["hits"] += 1
        logger.debug(
            "CurveFit cache hit: n_data=%d n_params=%d phi=%s scaling=%s",
            n_data,
            n_params,
            phi_angles,
            scaling_mode,
        )
        return _model_cache[key].fitter, True

    _cache_stats["misses"] += 1

    # Evict oldest entry if cache is full
    if len(_model_cache) >= _MODEL_CACHE_MAX_SIZE:
        oldest_key = min(_model_cache, key=lambda k: _model_cache[k].last_accessed)
        logger.debug("CurveFit cache eviction: removing oldest entry %s", oldest_key)
        del _model_cache[oldest_key]

    fitter = CurveFit(flength=int(n_data))
    _model_cache[key] = CachedModel(fitter=fitter)
    return fitter, False


def clear_model_cache() -> None:
    """Clear the CurveFit model cache and reset hit/miss counters."""
    _model_cache.clear()
    _cache_stats["hits"] = 0
    _cache_stats["misses"] = 0


def get_cache_stats() -> dict[str, int]:
    """Return cache hit/miss/size statistics."""
    return {**_cache_stats, "size": len(_model_cache)}


# ---------------------------------------------------------------------------
# Shared convergence assessment
# ---------------------------------------------------------------------------


def _assess_convergence(
    fitted_params: np.ndarray,
    initial_params: np.ndarray,
    reduced_chi2: float | None,
) -> tuple[bool, str, str]:
    """Apply post-fit convergence heuristics.

    Flags non-finite parameters, an extreme reduced chi-squared (poor fit), and
    a solution unchanged from the initial guess (no progress).

    Parameters
    ----------
    fitted_params : np.ndarray
        Parameter vector returned by the optimizer.
    initial_params : np.ndarray
        Starting parameter values.
    reduced_chi2 : float or None
        Reduced chi-squared of the fit, if available.

    Returns
    -------
    tuple of (bool, str, str)
        ``(success, message, convergence_reason)``.
    """
    if not np.all(np.isfinite(fitted_params)):
        return False, "Non-finite parameters in result", "failed"

    if reduced_chi2 is not None and not np.isfinite(reduced_chi2):
        return (
            False,
            f"Non-finite reduced chi-squared ({reduced_chi2})",
            "failed",
        )

    if reduced_chi2 is not None and reduced_chi2 > 1e6:
        return (
            False,
            f"Poor fit quality (reduced chi-squared = {reduced_chi2:.2e})",
            "poor_fit",
        )

    if np.allclose(fitted_params, initial_params, rtol=1e-12, atol=1e-12):
        return False, "Optimizer made no progress from initial values", "no_progress"

    return True, "Optimization converged", "tolerance"


def _with_backend_outcome(
    base: NLSQResult, success: bool, message: str, reason: str
) -> tuple[bool, str, str]:
    """Keep a backend-declared failure that the heuristics alone would have accepted.

    ``_assess_convergence`` only looks at the vector and chi-squared, so a solver that
    reports ``success=False`` (for example status 0: evaluation budget exhausted) would
    otherwise be relabelled as converged. Non-finite or poor-fit verdicts already say
    failure and are kept as they are.
    """
    meta = base.metadata or {}
    if meta.get("success") is not False or reason not in ("tolerance", "no_progress"):
        return success, message, reason
    backend_message = str(meta.get("message") or "Backend reported failure")
    if meta.get("failure_reason"):  # the driver's own reason outranks the status code
        return False, backend_message, str(meta["failure_reason"])
    return False, backend_message, "max_iter" if meta.get("status") == 0 else "failed"


def _resolve_method(config: NLSQConfig) -> str:
    """Return the solver method nlsq can run for ``config``; both adapters resolve it here.

    ``dogbox`` is not supported by nlsq, and ``lm`` supports only the ``linear`` loss
    (``nlsq/core/least_squares.py`` raises for any other), so both become ``trf``. ``lm`` with
    ``linear`` is passed through unchanged.
    """
    method = config.method
    if method == "dogbox":
        logger.warning("Method 'dogbox' not supported by nlsq; using 'trf'")
        return "trf"
    if method == "lm" and config.loss != "linear":
        logger.warning(
            "Method 'lm' supports only the 'linear' loss (loss=%r); using 'trf'", config.loss
        )
        return "trf"
    return method


# Under a non-linear loss each candidate carries its configured cost over the data-only
# residual here (``inf`` = ineligible); it is private to the tier cascade and removed before
# a result leaves the wrapper.
_RANK_KEY = "_candidate_cost"


def _candidate_cost(result: NLSQResult) -> float:
    """Return the ranking cost a candidate was given (``inf`` when ineligible or unscored)."""
    return float((result.metadata or {}).get(_RANK_KEY, np.inf))


def _published(result: NLSQResult) -> NLSQResult:
    """Return ``result`` without the cascade-private ranking cost."""
    result.metadata.pop(_RANK_KEY, None)
    return result


def _chi2_rank(result: NLSQResult) -> float:
    """Reduced chi^2 of ``result``; ``None`` or non-finite ranks worst."""
    chi2 = result.reduced_chi_squared
    return chi2 if chi2 is not None and np.isfinite(chi2) else np.inf


def _cascade_key(result: NLSQResult) -> tuple[int, float]:
    """Rank key of a poor attempt under a non-linear loss (lower is better).

    Scored eligible fits first, by data-only cost; then unscored ones (a STREAMING solve, which
    minimized plain least squares), by reduced chi^2; then ineligible ones (cost ``inf``).
    """
    cost = _candidate_cost(result)
    if math.isfinite(cost) and not solve_applies_loss(result.metadata):
        return cost_tier(None), _chi2_rank(result)
    return cost_tier(cost), cost


def _supersedes(new: NLSQResult, kept: NLSQResult | None) -> bool:
    """Whether a later attempt of one tier replaces the poor result kept so far.

    The last attempt wins (always under ``linear``, which carries no rank cost). Under a
    non-linear loss the attempt with the better :func:`_cascade_key` is kept (a tie keeps the
    last): an ineligible attempt never displaces an eligible one.
    """
    if kept is None or _RANK_KEY not in new.metadata or _RANK_KEY not in kept.metadata:
        return True
    return _cascade_key(new) <= _cascade_key(kept)


def _published_ssr_is_finite(result: NLSQResult) -> bool:
    """Whether the sum of squares of the residual ``result`` publishes is finite.

    The data-only ranking residual leaves out the penalty rows, so a point whose penalty overflows
    would otherwise rank by its data rows; the chi-squared it publishes is the full residual's.
    """
    if result.residuals is None:
        return True
    with np.errstate(over="ignore", invalid="ignore"):
        return bool(np.isfinite(np.sum(np.asarray(result.residuals, dtype=np.float64) ** 2)))


def _native_cost(raw: Any) -> float | None:
    """Return the cost the solver itself reported for ``raw``, or ``None`` if it reported none."""
    if isinstance(raw, tuple):  # hardening: no backend returns (popt, pcov, info) today
        raw = raw[2] if len(raw) == 3 and isinstance(raw[2], dict) else {}
    read = raw.get if isinstance(raw, dict) else lambda key: getattr(raw, key, None)
    cost = read("cost")
    return None if cost is None else float(cost)


_INELIGIBLE_MESSAGE = (
    "the fit has non-finite parameters, data residual or solver objective under a robust loss"
)


#: The one structured marker, in ``NLSQResult.metadata``, that NLSQAdapter and NLSQWrapper both set
#: wherever they reject a result as an ineligible candidate (non-finite parameters, data residual
#: or native objective under a robust loss). Callers read it with :func:`flagged_ineligible`.
INELIGIBLE_KEY = "candidate_ineligible"


def flagged_ineligible(result: Any) -> bool:
    """Whether the adapter or the wrapper rejected ``result`` as an ineligible candidate."""
    return bool((getattr(result, "metadata", None) or {}).get(INELIGIBLE_KEY))


def _ineligible(
    parameters: np.ndarray,
    native_cost: float | None,
    residual_fn: Callable[[np.ndarray], np.ndarray] | None,
    loss: str,
) -> bool:
    """Whether a fit is ineligible under a non-linear ``loss`` (``linear`` keeps every fit).

    Checked on the raw solver result, before it is normalized: ``build_result_from_nlsq``
    keeps only half the raw sum of squares as ``final_cost`` and drops the native objective.
    """
    return loss != "linear" and not math.isfinite(
        _data_cost(parameters, native_cost, residual_fn, loss)
    )


def _run_curve_fit(
    *,
    f: Callable[..., Any],
    xdata: np.ndarray,
    ydata: np.ndarray,
    p0: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    config: NLSQConfig,
    callback: Callable[..., Any] | None,
    n_data: int,
    n_params: int,
    callable_scope: object,
    log_prefix: str,
) -> Any:
    """Resolve the solver method, fetch/create a cached ``CurveFit``, and run it.

    Shared by ``NLSQAdapter.fit`` and ``fit_jax``, which previously carried
    near-identical copies of this block.

    Parameters
    ----------
    f
        The ``(xdata, *params) -> residuals`` callable passed to ``CurveFit``.
    callable_scope
        Passed to :func:`get_or_create_fitter` so different residual closures
        don't share a stateful fitter.
    log_prefix
        Distinguishes the two call sites in the settings log line (e.g.
        ``"NLSQAdapter.fit"`` vs ``"NLSQAdapter.fit_jax"``).
    """
    fitter, cache_hit = get_or_create_fitter(
        n_data=n_data,
        n_params=n_params,
        phi_angles=None,
        scaling_mode="auto",
        callable_scope=callable_scope,
    )
    if cache_hit:
        logger.debug("CurveFit cache hit for shape (%d, %d)", n_data, n_params)

    method = _resolve_method(config)

    logger.info(
        "%s settings: method=%s loss=%s gtol=%.2e max_nfev=%s x_scale=%s",
        log_prefix,
        method,
        config.loss,
        config.gtol,
        config.max_nfev if config.max_nfev is not None else f"auto({100 * n_params})",
        config.x_scale,
    )
    fit_kwargs = _optimizer_kwargs(config, method)
    if callback is not None and "callback" not in fit_kwargs:
        fit_kwargs["callback"] = callback
    _dbg_cb = _get_debug_curvefit_callback()
    if _dbg_cb is not None and "callback" not in fit_kwargs:
        fit_kwargs["callback"] = _dbg_cb
    return fitter.curve_fit(  # type: ignore[attr-defined,union-attr]
        f=f,
        xdata=xdata,
        ydata=ydata,
        p0=p0,
        bounds=bounds,
        **fit_kwargs,
    )


def _expand_held(
    result: NLSQResult,
    names: list[str],
    free: np.ndarray,
    full_values: np.ndarray,
) -> NLSQResult:
    """Put the held (equal-bounds) slots back into a result fitted without them.

    A held slot has the held value, zero uncertainty and zero covariance.
    """
    from dataclasses import replace

    n = len(names)
    idx = np.flatnonzero(free)
    params = full_values.copy()
    params[idx] = np.asarray(result.parameters, dtype=float)
    unc = None
    if result.uncertainties is not None:
        unc = np.zeros(n)
        unc[idx] = np.asarray(result.uncertainties, dtype=float)
    cov = None
    if result.covariance is not None:
        cov = np.zeros((n, n))
        cov[np.ix_(idx, idx)] = np.asarray(result.covariance, dtype=float)
    jac = None
    if result.jacobian is not None:
        jac = np.zeros((result.jacobian.shape[0], n))
        jac[:, idx] = result.jacobian
    return replace(
        result,
        parameters=params,
        parameter_names=names,
        uncertainties=unc,
        covariance=cov,
        jacobian=jac,
        metadata={**result.metadata, "n_held": int(n - idx.size), "held_mask": ~free},
    )


def _reduce_config_and_callback(
    config: NLSQConfig,
    callback: Callable[..., Any] | None,
    free: np.ndarray,
    full: np.ndarray,
) -> tuple[NLSQConfig, Callable[..., Any] | None]:
    """Fit ``config`` and ``callback`` to a solve that omits the held slots.

    A numeric ``x_scale`` is cut to the free slots; a callback keeps receiving the
    full parameter vector it was built for.
    """
    from dataclasses import replace

    x_scale = config.x_scale
    if isinstance(x_scale, (np.ndarray, list, tuple)) and np.size(x_scale) == free.size:
        config = replace(config, x_scale=np.asarray(x_scale, dtype=float)[free])
    if callback is None:
        return config, None
    idx = np.flatnonzero(free)

    def _full_callback(iteration: Any, cost: Any, params: Any, *args: Any, **kwargs: Any) -> Any:
        restored = np.array(full, dtype=float)
        restored[idx] = np.asarray(params, dtype=float)
        return callback(iteration, cost, restored, *args, **kwargs)

    return config, _full_callback


def _held_slots(bounds: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    """Free-slot mask for ``bounds``, or ``None`` when no bound pair is equal.

    Equal bounds hold a parameter at that value; the solver needs ``lower < upper``.
    """
    lower, upper = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)
    free = lower != upper
    return None if free.all() else free


# ---------------------------------------------------------------------------
# NLSQAdapter — primary JAX-traced adapter
# ---------------------------------------------------------------------------


class NLSQAdapter(NLSQAdapterBase):
    """Adapter for the nlsq library's CurveFit optimizer.

    Uses JAX-accelerated nonlinear least squares from the nlsq package.
    The ``fit()`` method calls ``nlsq.CurveFit`` directly — no scipy delegation.
    For pure-JAX residual functions, prefer ``fit_jax()`` which passes a
    JAX-traceable function to ``CurveFit.curve_fit()``.
    """

    def __init__(self, parameter_names: list[str]) -> None:
        """Initialise the adapter.

        Parameters
        ----------
        parameter_names : list of str
            Names of parameters being optimised, in order.
        """
        self._parameter_names = parameter_names

    def fit(
        self,
        residual_fn: Callable[[np.ndarray], np.ndarray],
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        config: NLSQConfig,
        callback: Callable[..., Any] | None = None,
    ) -> NLSQResult:
        """Run NLSQ optimisation; slots with equal bounds are held at that value.

        See :meth:`_fit_free` for the parameters.
        """
        free = _held_slots(bounds)
        if free is None:
            return self._fit_free(residual_fn, initial_params, bounds, config, callback)
        full = np.clip(np.asarray(initial_params, dtype=float), bounds[0], bounds[1])
        full[~free] = np.asarray(bounds[0], dtype=float)[~free]
        idx = np.flatnonzero(free)

        def _restored(p: Any) -> Any:
            return residual_fn(jnp.asarray(full).at[idx].set(p))  # type: ignore[arg-type]

        sub = NLSQAdapter([n for n, f in zip(self._parameter_names, free, strict=True) if f])
        config, callback = _reduce_config_and_callback(config, callback, free, full)
        result = sub._fit_free(
            _restored,
            full[free],
            (np.asarray(bounds[0])[free], np.asarray(bounds[1])[free]),
            config,
            callback,
        )
        return _expand_held(result, self._parameter_names, free, full)

    def fit_jax(
        self,
        jax_residual_fn: Callable[..., Any],
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        config: NLSQConfig,
        n_data: int,
        callback: Callable[..., Any] | None = None,
    ) -> NLSQResult:
        """Run NLSQ optimisation on a JAX residual; equal-bounds slots are held.

        See :meth:`_fit_jax_free` for the parameters.
        """
        free = _held_slots(bounds)
        if free is None:
            return self._fit_jax_free(
                jax_residual_fn, initial_params, bounds, config, n_data, callback
            )
        full = np.clip(np.asarray(initial_params, dtype=float), bounds[0], bounds[1])
        full[~free] = np.asarray(bounds[0], dtype=float)[~free]
        idx = np.flatnonzero(free)

        def _restored(x: Any, *p: Any) -> Any:
            return jax_residual_fn(x, *jnp.asarray(full).at[idx].set(jnp.stack(p)))

        sub = NLSQAdapter([n for n, f in zip(self._parameter_names, free, strict=True) if f])
        config, callback = _reduce_config_and_callback(config, callback, free, full)
        result = sub._fit_jax_free(
            _restored,
            full[free],
            (np.asarray(bounds[0])[free], np.asarray(bounds[1])[free]),
            config,
            n_data,
            callback,
        )
        return _expand_held(result, self._parameter_names, free, full)

    def _fit_free(
        self,
        residual_fn: Callable[[np.ndarray], np.ndarray],
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        config: NLSQConfig,
        callback: Callable[..., Any] | None = None,
    ) -> NLSQResult:
        """Run NLSQ optimisation using nlsq.CurveFit.

        Wraps the residual function into the ``(xdata, *params)`` signature
        expected by ``CurveFit.curve_fit`` and normalises the result via
        ``build_result_from_nlsq``.

        Parameters
        ----------
        residual_fn : callable
            ``(params: ndarray) -> residuals: ndarray``.
        initial_params : np.ndarray
            Starting parameter values.
        bounds : tuple of np.ndarray
            ``(lower, upper)`` bound arrays.
        config : NLSQConfig
            Optimisation configuration.
        callback : callable, optional
            Per-iteration ``curve_fit`` callback
            ``(iteration, cost, params, info=None, **kwargs) -> None``. Strictly
            observational — must not mutate solve state. Forwarded to
            ``CurveFit.curve_fit`` when provided; takes precedence over the
            Task-0 debug seam, which remains as a secondary fallback.

        Returns
        -------
        NLSQResult
            Normalised fit result.
        """
        start_time = time.perf_counter()

        lower_bounds, upper_bounds = bounds
        initial_params = np.clip(initial_params, lower_bounds, upper_bounds)
        n_params = len(initial_params)

        logger.info("NLSQAdapter.fit: %d parameters", n_params)

        try:
            # Probe residual length
            probe = residual_fn(initial_params)
            n_data = len(np.asarray(probe))

            # Create xdata/ydata for CurveFit API (target = zero residuals)
            xdata = np.arange(n_data, dtype=np.float64)
            ydata = np.zeros(n_data, dtype=np.float64)

            # Wrap residual_fn into (xdata, *params) signature.
            # jnp.array is required: nlsq calls func(xdata, *args) inside
            # @jit, so *params are traced JAX scalars — np.array would raise
            # TracerArrayConversionError.
            def _wrapped(x: np.ndarray, *params: Any) -> Any:
                # jnp.Array satisfies the ndarray protocol at runtime; ignore static mismatch.
                return residual_fn(jnp.array(params, dtype=jnp.float64))  # type: ignore[arg-type]

            nlsq_result = _run_curve_fit(
                f=_wrapped,
                xdata=xdata,
                ydata=ydata,
                p0=initial_params,
                bounds=(lower_bounds, upper_bounds),
                config=config,
                callback=callback,
                n_data=n_data,
                n_params=n_params,
                callable_scope=residual_fn,
                log_prefix="NLSQAdapter.fit",
            )

            wall_time = time.perf_counter() - start_time

            # Normalise via result_builder (handles tuple / object / dict formats)
            result = build_result_from_nlsq(
                nlsq_result=nlsq_result,
                parameter_names=self._parameter_names,
                n_data=n_data,
                wall_time=wall_time,
            )

            # Apply convergence heuristics on top of build_result_from_nlsq
            success, message, reason = _assess_convergence(
                fitted_params=result.parameters,
                initial_params=initial_params,
                reduced_chi2=result.reduced_chi_squared,
            )
            success, message, reason = _with_backend_outcome(result, success, message, reason)
            if _ineligible(result.parameters, _native_cost(nlsq_result), residual_fn, config.loss):
                success, message, reason = False, _INELIGIBLE_MESSAGE, "failed"
                result.metadata[INELIGIBLE_KEY] = True
            if not success:
                logger.warning("NLSQAdapter convergence check failed: %s", message)
                # Return a corrected result with success=False
                return NLSQResult(
                    parameters=result.parameters,
                    parameter_names=self._parameter_names,
                    success=False,
                    message=message,
                    uncertainties=result.uncertainties,
                    covariance=result.covariance,
                    final_cost=result.final_cost,
                    reduced_chi_squared=result.reduced_chi_squared,
                    n_iterations=result.n_iterations,
                    n_function_evals=result.n_function_evals,
                    convergence_reason=reason,
                    residuals=result.residuals,
                    jacobian=result.jacobian,
                    wall_time_seconds=wall_time,
                    metadata=result.metadata,
                )

            return result

        except (RuntimeError, ValueError, TypeError) as exc:
            logger.error("NLSQAdapter.fit failed: %s", exc)
            wall_time = time.perf_counter() - start_time
            return build_failed_result(
                parameter_names=self._parameter_names,
                message=str(exc),
                initial_params=initial_params,
                wall_time=wall_time,
            )

    def _fit_jax_free(
        self,
        jax_residual_fn: Callable[..., Any],
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        config: NLSQConfig,
        n_data: int,
        callback: Callable[..., Any] | None = None,
    ) -> NLSQResult:
        """Run NLSQ optimisation using a pure JAX-traceable residual function.

        This method accepts a function with the signature
        ``(xdata, *params) -> residuals`` that nlsq can trace through JAX.

        Parameters
        ----------
        jax_residual_fn : callable
            JAX-compatible ``(x, *params) -> residuals``.
        initial_params : np.ndarray
            Starting parameter values.
        bounds : tuple of np.ndarray
            ``(lower, upper)`` bound arrays.
        config : NLSQConfig
            Optimisation configuration.
        n_data : int
            Number of data points (used as CurveFit ``flength``).
        callback : callable, optional
            Per-iteration ``curve_fit`` callback (strictly observational).
            Forwarded to ``CurveFit.curve_fit`` when provided; takes precedence
            over the Task-0 debug seam.

        Returns
        -------
        NLSQResult
            Normalised fit result.
        """
        start_time = time.perf_counter()

        lower_bounds, upper_bounds = bounds
        initial_params = np.clip(initial_params, lower_bounds, upper_bounds)
        n_params = len(initial_params)

        logger.info("NLSQAdapter.fit_jax: %d parameters, %d data points", n_params, n_data)

        try:
            xdata = np.arange(n_data, dtype=np.float64)
            ydata = np.zeros(n_data, dtype=np.float64)

            nlsq_result = _run_curve_fit(
                f=jax_residual_fn,
                xdata=xdata,
                ydata=ydata,
                p0=initial_params,
                bounds=(lower_bounds, upper_bounds),
                config=config,
                callback=callback,
                n_data=n_data,
                n_params=n_params,
                callable_scope=jax_residual_fn,
                log_prefix="NLSQAdapter.fit_jax",
            )

            wall_time = time.perf_counter() - start_time

            # Normalise result via build_result_from_nlsq (single source of truth)
            base = build_result_from_nlsq(
                nlsq_result=nlsq_result,
                parameter_names=self._parameter_names,
                n_data=n_data,
                wall_time=wall_time,
            )

            # Use residuals already stored in the optimizer result.
            # ``build_result_from_nlsq`` extracts them from ``nlsq_result.fun``
            # which is the final residual vector the optimizer converged to —
            # re-evaluating at the same point is numerically identical and wastes
            # one full N×N forward pass.  Fall back to re-evaluation only when
            # the optimizer did not expose residuals (e.g. streaming backends).
            if base.residuals is not None:
                final_residuals = base.residuals
            else:
                logger.debug(
                    "fit_jax: optimizer did not expose final residuals; "
                    "re-evaluating residual function"
                )
                final_residuals_jax = jax_residual_fn(jnp.arange(n_data), *base.parameters)
                final_residuals = np.asarray(final_residuals_jax)
            final_cost = 0.5 * float(np.sum(final_residuals**2))
            n_dof = n_data - n_params
            reduced_chi2: float | None = 2.0 * final_cost / n_dof if n_dof > 0 else None

            success, message, reason = _assess_convergence(
                fitted_params=base.parameters,
                initial_params=initial_params,
                reduced_chi2=reduced_chi2,
            )
            success, message, reason = _with_backend_outcome(base, success, message, reason)
            if _ineligible(
                base.parameters, _native_cost(nlsq_result), lambda _p: final_residuals, config.loss
            ):
                success, message, reason = False, _INELIGIBLE_MESSAGE, "failed"
                base.metadata[INELIGIBLE_KEY] = True
            if not success:
                logger.warning("fit_jax convergence check failed: %s", message)

            return NLSQResult(
                parameters=base.parameters,
                parameter_names=self._parameter_names,
                success=success,
                message=message,
                uncertainties=base.uncertainties,
                covariance=base.covariance,
                final_cost=final_cost,
                reduced_chi_squared=reduced_chi2,
                n_iterations=base.n_iterations,
                n_function_evals=base.n_function_evals,
                convergence_reason=reason,
                residuals=final_residuals,
                jacobian=base.jacobian,
                wall_time_seconds=wall_time,
                metadata=base.metadata,
            )

        except (RuntimeError, ValueError, TypeError) as exc:
            logger.error("NLSQAdapter.fit_jax failed: %s", exc)
            wall_time = time.perf_counter() - start_time
            return build_failed_result(
                parameter_names=self._parameter_names,
                message=str(exc),
                initial_params=initial_params,
                wall_time=wall_time,
            )


# ---------------------------------------------------------------------------
# NLSQWrapper — stable fallback with memory-aware strategy routing
# ---------------------------------------------------------------------------


class NLSQWrapper(NLSQAdapterBase):
    """Stable fallback adapter with memory-aware strategy routing.

    Selects between STANDARD, LARGE, and STREAMING optimization tiers based
    on the estimated peak memory usage of the Jacobian matrix.  Falls back
    down the tier list if a higher tier fails.

    Fallback order (descending resource intensity):
        STREAMING → LARGE → STANDARD

    Each tier is retried up to ``max_retries`` times before falling back.
    """

    def __init__(
        self,
        parameter_names: list[str],
        enable_large_dataset: bool = True,
        enable_recovery: bool = True,
        max_retries: int = 3,
    ) -> None:
        """Initialise the wrapper.

        Parameters
        ----------
        parameter_names : list of str
            Names of parameters being optimised, in order.
        enable_large_dataset : bool
            Allow the LARGE tier when memory warrants it.
        enable_recovery : bool
            Enable cross-tier fallback on failure.
        max_retries : int
            Maximum per-tier retries before falling back.
        """
        self._parameter_names = parameter_names
        self._enable_large_dataset = enable_large_dataset
        self._enable_recovery = enable_recovery
        self._max_retries = max(1, max_retries)

    def fit(
        self,
        residual_fn: Callable[[np.ndarray], np.ndarray],
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        config: NLSQConfig,
        base_residual_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> NLSQResult:
        """Run NLSQ optimisation; slots with equal bounds are held at that value.

        See :meth:`_fit_free` for the parameters.
        """
        free = _held_slots(bounds)
        if free is None:
            return self._fit_free(residual_fn, initial_params, bounds, config, base_residual_fn)
        full = np.clip(np.asarray(initial_params, dtype=float), bounds[0], bounds[1])
        full[~free] = np.asarray(bounds[0], dtype=float)[~free]
        idx = np.flatnonzero(free)

        def _restored(p: Any) -> Any:
            return residual_fn(jnp.asarray(full).at[idx].set(p))  # type: ignore[arg-type]

        # The ranking callback sees free-only vectors, like the solve callback.
        _restored_base = (
            None
            if base_residual_fn is None
            else lambda p: base_residual_fn(jnp.asarray(full).at[idx].set(p))  # type: ignore[arg-type]
        )

        sub = NLSQWrapper(
            [n for n, f in zip(self._parameter_names, free, strict=True) if f],
            self._enable_large_dataset,
            self._enable_recovery,
            self._max_retries,
        )
        config, _ = _reduce_config_and_callback(config, None, free, full)
        result = sub._fit_free(
            _restored,
            full[free],
            (np.asarray(bounds[0])[free], np.asarray(bounds[1])[free]),
            config,
            _restored_base,
        )
        return _expand_held(result, self._parameter_names, free, full)

    def _fit_free(
        self,
        residual_fn: Callable[[np.ndarray], np.ndarray],
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        config: NLSQConfig,
        base_residual_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> NLSQResult:
        """Run NLSQ optimisation with automatic memory-based strategy routing.

        Parameters
        ----------
        residual_fn : callable
            ``(params: ndarray) -> residuals: ndarray``.
        initial_params : np.ndarray
            Starting parameter values.
        bounds : tuple of np.ndarray
            ``(lower, upper)`` bound arrays.
        config : NLSQConfig
            Optimisation configuration.
        base_residual_fn : callable, optional
            The data-only residual (no penalty rows), same parameter layout as
            ``residual_fn``. Under a non-linear loss it ranks and validates the
            candidates of the tier cascade; ``None`` ranks by ``residual_fn``.

        Returns
        -------
        NLSQResult
            Normalised fit result.
        """
        start_time = time.perf_counter()

        lower_bounds, upper_bounds = bounds
        initial_params = np.clip(initial_params, lower_bounds, upper_bounds)
        n_params = len(initial_params)

        # --- Determine data size via a probe call ---
        try:
            probe = residual_fn(initial_params)
            n_data = len(np.asarray(probe))
        except Exception as exc:
            logger.error("NLSQWrapper: residual probe failed: %s", exc)
            wall_time = time.perf_counter() - start_time
            return build_failed_result(
                parameter_names=self._parameter_names,
                message=f"Residual probe failed: {exc}",
                initial_params=initial_params,
                wall_time=wall_time,
            )

        # --- Memory-based strategy selection ---
        decision = select_nlsq_strategy(n_points=n_data, n_params=n_params)
        logger.info(
            "NLSQWrapper strategy: %s (%s)",
            decision.strategy.value,
            decision.reason,
        )

        # --- Build xdata/ydata for CurveFit-style API ---
        xdata = np.arange(n_data, dtype=np.float64)
        ydata = np.zeros(n_data, dtype=np.float64)

        # jnp.array required: nlsq calls func(xdata, *args) inside @jit.
        # ``x`` carries the original row ids, so a tier that evaluates in chunks (STREAMING,
        # LARGE) gets back exactly the rows it asked for. Each call still computes the full
        # residual vector, the same cost as ``StreamingExecutor.jax_residual``.
        def _wrapped(x: np.ndarray, *params: Any) -> Any:
            full = residual_fn(jnp.array(params, dtype=jnp.float64))  # type: ignore[arg-type]
            return jnp.asarray(full)[jnp.asarray(x).astype(jnp.result_type(int))]

        method = _resolve_method(config)
        loss = config.loss
        logger.info(
            "NLSQWrapper settings: method=%s ftol=%.2e xtol=%.2e gtol=%.2e "
            "max_nfev=%s x_scale=%r loss=%r (the STREAMING tier ignores tolerances)",
            method,
            config.ftol,
            config.xtol,
            config.gtol,
            config.max_nfev if config.max_nfev is not None else f"auto({100 * n_params})",
            config.x_scale,
            loss,
        )

        # --- Tier ordering: initial strategy → fallback cascade ---
        tiers = self._build_tier_list(decision.strategy)
        # Candidates are ranked by the data-only residual: penalty rows steer a solve, but
        # they are not part of what a candidate fits.
        rank_residual_fn = base_residual_fn if base_residual_fn is not None else residual_fn

        last_exc: Exception | None = None
        # Best (most recent) real-but-poor fit across every tier, so the final
        # fallback below can return actual fitted parameters instead of
        # discarding them in favor of the raw, un-fitted initial_params.
        last_poor_result: NLSQResult | None = None
        for tier in tiers:
            try:
                result = self._try_tier(
                    tier=tier,
                    wrapped_fn=_wrapped,
                    xdata=xdata,
                    ydata=ydata,
                    initial_params=initial_params,
                    bounds=(lower_bounds, upper_bounds),
                    n_data=n_data,
                    n_params=n_params,
                    method=method,
                    loss=loss,
                    config=config,
                    start_time=start_time,
                    rank_residual_fn=rank_residual_fn,
                )
            except Exception as exc:
                if not is_allocation_failure(exc):
                    raise
                # No denser tier is tried; the wrapper still reports a failed result.
                logger.error("NLSQWrapper: tier %s ran out of memory: %s", tier.value, exc)
                last_exc = RuntimeError(f"Tier {tier.value} ran out of memory: {exc}")
                break
            if result is not None:
                if result.success:
                    return _published(result)
                if is_budget_stop(result):
                    # Finite evaluation-budget stop: another tier would get the same budget.
                    # Under a non-linear loss it does not displace a strictly better earlier tier.
                    if (
                        loss != "linear"
                        and last_poor_result is not None
                        and _cascade_key(last_poor_result) < _cascade_key(result)
                    ):
                        return _published(last_poor_result)
                    return _published(result)
                if last_poor_result is None:
                    last_poor_result = result
                elif loss != "linear":
                    # The lower configured cost of the data-only residual; a STREAMING fit
                    # (plain least squares) is unscored and ranks below every scored one, and
                    # an ineligible candidate (cost inf) never displaces an eligible one.
                    if _cascade_key(result) < _cascade_key(last_poor_result):
                        last_poor_result = result
                # Keep whichever poor result has the lower reduced chi^2,
                # not merely the most recent tier's — None/non-finite
                # ranks worst so a real (if bad) fit is never displaced
                # by an unscored one.
                elif _chi2_rank(result) < _chi2_rank(last_poor_result):
                    last_poor_result = result
            # This tier exhausted all retries; try next
            last_exc = RuntimeError(f"Tier {tier.value} failed after {self._max_retries} retries")
            if not self._enable_recovery:
                break

        if last_poor_result is not None:
            return _published(last_poor_result)

        # All tiers failed
        wall_time = time.perf_counter() - start_time
        message = str(last_exc) if last_exc else "All NLSQ tiers failed"
        logger.error("NLSQWrapper: %s", message)
        return build_failed_result(
            parameter_names=self._parameter_names,
            message=message,
            initial_params=initial_params,
            wall_time=wall_time,
        )

    def _build_tier_list(self, initial_strategy: NLSQStrategy) -> list[NLSQStrategy]:
        """Return ordered list of tiers to attempt, starting from initial_strategy."""
        all_tiers = [NLSQStrategy.STREAMING, NLSQStrategy.LARGE, NLSQStrategy.STANDARD]

        # Start from the selected strategy and work downward
        try:
            start_idx = all_tiers.index(initial_strategy)
        except ValueError:
            start_idx = len(all_tiers) - 1  # default to STANDARD

        tiers = all_tiers[start_idx:]

        # Drop LARGE if large-dataset support is disabled
        if not self._enable_large_dataset and NLSQStrategy.LARGE in tiers:
            tiers = [t for t in tiers if t != NLSQStrategy.LARGE]

        return tiers

    def _try_tier(
        self,
        tier: NLSQStrategy,
        wrapped_fn: Callable[..., np.ndarray],
        xdata: np.ndarray,
        ydata: np.ndarray,
        initial_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        n_data: int,
        n_params: int,
        method: str,
        loss: str,
        start_time: float,
        config: NLSQConfig | None = None,
        rank_residual_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> NLSQResult | None:
        """Attempt a single tier up to ``max_retries`` times.

        Under a non-linear ``loss`` every attempt is first checked for eligibility, before
        any early return: complete (no dropped chunk), finite parameters, a finite solver
        cost when it reports one, and a finite configured cost of ``rank_residual_fn`` at
        the returned parameters. An ineligible attempt is never a success or a budget stop.
        Its cost is ``inf`` and it never displaces an eligible attempt kept earlier.

        Returns
        -------
        NLSQResult or None
            The result on success (``.success is True``), the last poor-but-
            real fitted result (``.success is False``) if every attempt ran
            but none passed the convergence heuristic, or ``None`` if every
            attempt raised an exception (nothing was ever fitted). Under a non-linear
            ``loss`` each carries its ranking cost privately (see ``_published``).
        """
        last_poor_result: NLSQResult | None = None
        lower_bounds, upper_bounds = bounds
        # Not a module-level import: recovery imports this package's solvers.
        from xpcsjax.optimization.nlsq.recovery import NLSQInternalsError, capture_dropped_chunks

        for attempt in range(self._max_retries):
            try:
                # ``curve_fit_large`` returns a bare ``(popt, pcov)``, so chunks NLSQ left
                # out are only visible where it finalises the chunked fit.
                scope: contextlib.AbstractContextManager[list[str]] = (
                    capture_dropped_chunks()
                    if tier == NLSQStrategy.LARGE
                    else contextlib.nullcontext([])
                )
                with scope as dropped_chunks:
                    raw_result = self._call_tier(
                        tier=tier,
                        wrapped_fn=wrapped_fn,
                        xdata=xdata,
                        ydata=ydata,
                        p0=initial_params,
                        lower_bounds=lower_bounds,
                        upper_bounds=upper_bounds,
                        n_data=n_data,
                        n_params=n_params,
                        method=method,
                        loss=loss,
                        config=config,
                        rank_residual_fn=rank_residual_fn,
                    )
                wall_time = time.perf_counter() - start_time
                metadata: dict[str, Any] = {"strategy": tier.value, "attempt": attempt}
                if tier == NLSQStrategy.LARGE:
                    flag_chunked_gls(metadata, self._large_strategy(config), len(ydata))
                result = build_result_from_nlsq(
                    nlsq_result=raw_result,
                    parameter_names=self._parameter_names,
                    n_data=n_data,
                    wall_time=wall_time,
                    metadata=metadata,
                )
                cost: float | None = None
                if loss != "linear":
                    cost = (
                        math.inf
                        if dropped_chunks or not _published_ssr_is_finite(result)
                        else _data_cost(
                            result.parameters,
                            _native_cost(raw_result),
                            rank_residual_fn,
                            loss,
                        )
                    )
                    result.metadata[_RANK_KEY] = cost
                    if not math.isfinite(cost):
                        # Flagged before any branch: the partial and poor results below copy
                        # this metadata, so the joint floor never adopts them.
                        result.metadata[INELIGIBLE_KEY] = True

                if dropped_chunks:
                    # A fit over the chunks that worked is not this problem's solution:
                    # never a success or a budget stop, and its covariance and fit
                    # statistics describe partial data, so none are kept. The cascade
                    # takes the full-data tier; this stays the answer only if no tier
                    # does better.
                    message = f"LARGE tier left out {len(dropped_chunks)} chunk(s): " + "; ".join(
                        dropped_chunks
                    )
                    logger.warning(
                        "NLSQWrapper: tier %s attempt %d/%d: %s",
                        tier.value,
                        attempt + 1,
                        self._max_retries,
                        message,
                    )
                    partial = NLSQResult(
                        parameters=result.parameters,
                        parameter_names=self._parameter_names,
                        success=False,
                        message=message,
                        convergence_reason="dropped_chunks",
                        wall_time_seconds=wall_time,
                        metadata={
                            **result.metadata,
                            "dropped_chunks": list(dropped_chunks),
                            "covariance_is_placeholder": True,  # absent on purpose
                        },
                    )
                    if _supersedes(partial, last_poor_result):
                        last_poor_result = partial
                    break  # the same chunks fail again; the cascade takes the full-data tier

                # Apply convergence heuristics (same as NLSQAdapter)
                success, message, reason = _assess_convergence(
                    fitted_params=result.parameters,
                    initial_params=initial_params,
                    reduced_chi2=result.reduced_chi_squared,
                )
                success, message, reason = _with_backend_outcome(result, success, message, reason)
                if (
                    cost is not None
                    and not math.isfinite(cost)
                    and (success or reason == "max_iter")
                ):
                    # Finite parameters are not enough under a non-linear loss: the data
                    # residual or the solver's own objective is not finite there.
                    success, reason = False, "failed"
                    message = f"Non-finite objective for loss {loss!r} at the returned parameters"
                if reason == "max_iter":
                    # A finite candidate from an exhausted evaluation budget: retrying the same
                    # budget on another tier cannot help, so keep it, labelled as not converged.
                    return NLSQResult(
                        parameters=result.parameters,
                        parameter_names=self._parameter_names,
                        success=False,
                        message=message,
                        uncertainties=result.uncertainties,
                        covariance=result.covariance,
                        final_cost=result.final_cost,
                        reduced_chi_squared=result.reduced_chi_squared,
                        n_iterations=result.n_iterations,
                        n_function_evals=result.n_function_evals,
                        convergence_reason=reason,
                        residuals=result.residuals,
                        jacobian=result.jacobian,
                        wall_time_seconds=wall_time,
                        metadata=result.metadata,
                    )
                if not success:
                    # Ran without raising, but the fit itself is poor (non-finite
                    # params / chi2 too high / no progress) -- treat this the
                    # same as an exception: retry, and if this was the last
                    # attempt, fall through to `return last_poor_result` below
                    # so the caller's tier cascade (STREAMING -> LARGE ->
                    # STANDARD) actually escalates instead of accepting a bad
                    # fit, without discarding this attempt's real fitted
                    # parameters if every tier ends up this way.
                    logger.warning(
                        "NLSQWrapper: tier %s attempt %d/%d converged to a poor fit, retrying: %s",
                        tier.value,
                        attempt + 1,
                        self._max_retries,
                        message,
                    )
                    poor = NLSQResult(
                        parameters=result.parameters,
                        parameter_names=self._parameter_names,
                        success=False,
                        message=message,
                        uncertainties=result.uncertainties,
                        covariance=result.covariance,
                        final_cost=result.final_cost,
                        reduced_chi_squared=result.reduced_chi_squared,
                        n_iterations=result.n_iterations,
                        n_function_evals=result.n_function_evals,
                        convergence_reason=reason,
                        residuals=result.residuals,
                        jacobian=result.jacobian,
                        wall_time_seconds=wall_time,
                        metadata=result.metadata,
                    )
                    if _supersedes(poor, last_poor_result):
                        last_poor_result = poor
                    continue

                logger.info(
                    "NLSQWrapper: tier %s succeeded on attempt %d/%d",
                    tier.value,
                    attempt + 1,
                    self._max_retries,
                )
                return result

            except NLSQInternalsError:
                raise  # incompatible NLSQ internals: neither retried nor escalated
            except Exception as exc:
                if is_allocation_failure(exc):
                    # A retry repeats the allocation and every later tier is denser.
                    raise
                logger.warning(
                    "NLSQWrapper: tier %s attempt %d/%d failed: %s",
                    tier.value,
                    attempt + 1,
                    self._max_retries,
                    exc,
                )

        return last_poor_result

    @staticmethod
    def _solver_kwargs(config: NLSQConfig | None) -> dict[str, Any]:
        """Solver kwargs propagated to the STANDARD and LARGE tiers."""
        solver_kwargs: dict[str, Any] = {}
        if config is not None:
            solver_kwargs["ftol"] = config.ftol
            solver_kwargs["xtol"] = config.xtol
            solver_kwargs["gtol"] = config.gtol
            solver_kwargs["x_scale"] = config.x_scale
            if config.max_nfev is not None:
                solver_kwargs["max_nfev"] = config.max_nfev
        return solver_kwargs

    def _large_strategy(self, config: NLSQConfig | None, loss: str = "linear") -> Auto:
        """Explicit ``curve_fit_large`` strategy; chunked GLS at >= 1M points.

        A non-linear ``loss`` rides in the strategy's solver options: ``curve_fit_large``
        raises ``TypeError`` for ``loss=`` beside ``strategy=`` (nlsq 0.8.2).
        """
        solver_options: dict[str, Any] = self._solver_kwargs(config)
        if loss != "linear":
            solver_options["loss"] = loss
        return chunked_gls_strategy(**solver_options)

    def _call_tier(
        self,
        tier: NLSQStrategy,
        wrapped_fn: Callable[..., np.ndarray],
        xdata: np.ndarray,
        ydata: np.ndarray,
        p0: np.ndarray,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        n_data: int,
        n_params: int,
        method: str,
        loss: str,
        config: NLSQConfig | None = None,
        rank_residual_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> Any:
        """Dispatch a single call to the appropriate nlsq function/class.

        ``ftol``/``xtol``/``gtol``/``x_scale``/``max_nfev`` are propagated to
        STANDARD and LARGE tiers via ``**kwargs`` (both ``nlsq.curve_fit`` and
        ``curve_fit_large`` forward unknown kwargs to scipy ``least_squares``).
        A non-linear ``loss`` goes to STANDARD as a keyword and to LARGE through the
        strategy (``curve_fit_large`` rejects ``loss=`` beside ``strategy=``).
        STREAMING tier ignores tolerances (fixed ``AdaptiveHybridStreamingOptimizer``
        signature).
        """
        solver_kwargs: dict[str, Any] = self._solver_kwargs(config)
        if loss != "linear":
            solver_kwargs["loss"] = loss

        if tier == NLSQStrategy.STREAMING:
            if not STREAMING_AVAILABLE or AdaptiveHybridStreamingOptimizer is None:
                raise RuntimeError(
                    "AdaptiveHybridStreamingOptimizer not available in this nlsq build"
                )
            optimizer = AdaptiveHybridStreamingOptimizer()
            # ``wrapped_fn`` is a residual function over a zero target (there is no data/model
            # split here), so the wrapped model is ``y - g(y - r) = g(r)``: the optimizer's
            # residual ``y - f`` is ``-g(r)`` and its sum of squares is the cost. nlsq's
            # ``var(y)`` scaling sees the same zero target as before. ``linear`` is unchanged.
            solved = optimizer.fit(
                data_source=(xdata, ydata),
                func=robust_streaming_model(wrapped_fn, ydata, loss),
                p0=p0,
                bounds=(lower_bounds, upper_bounds),
            )
            if loss == "linear":
                return solved
            # nlsq's ``fun`` and ``pcov`` belong to the wrapped model: report the raw residual
            # (its sum of squares is the published chi-squared) and the covariance nlsq gives
            # for this loss, computed from the raw residual.
            from xpcsjax.optimization.nlsq.strategies.hybrid_streaming_whitened import (
                data_covariance,
                keep_start_if_costlier,
                weighted_cost,
            )

            # The backend's success flag does not see the configured loss: a result costing more
            # than the start is replaced by the start before the covariance and residual are read.
            solved = dict(solved)
            keep_start_if_costlier(
                solved,
                p0,
                (lower_bounds, upper_bounds),
                # Ranked by the data rows when the caller has them: penalty rows steer the solve
                # but a result is not better for satisfying them.
                (lambda q: _data_cost(q, None, rank_residual_fn, loss))
                if rank_residual_fn is not None
                else lambda q: weighted_cost(
                    wrapped_fn, xdata, ydata, q, chunk_size=_STREAMING_COVARIANCE_CHUNK, loss=loss
                ),
            )
            popt = np.asarray(solved["x"], dtype=np.float64)
            pcov, _ = data_covariance(
                wrapped_fn,
                xdata,
                ydata,
                popt,
                n_params_effective=len(popt),
                chunk_size=_STREAMING_COVARIANCE_CHUNK,
                loss=loss,
            )
            return {
                **solved,
                "pcov": pcov,
                "fun": np.asarray(wrapped_fn(xdata, *popt), dtype=np.float64),
            }

        if tier == NLSQStrategy.LARGE:
            return curve_fit_large(
                f=wrapped_fn,
                xdata=xdata,
                ydata=ydata,
                p0=p0,
                bounds=(lower_bounds, upper_bounds),
                strategy=self._large_strategy(config, loss),
            )

        return curve_fit(  # type: ignore[call-arg, arg-type]
            f=wrapped_fn,
            xdata=xdata,
            ydata=ydata,
            p0=p0,
            bounds=(lower_bounds, upper_bounds),
            method=method,  # type: ignore[arg-type]
            **solver_kwargs,
        )


__all__ = [
    "CachedModel",
    "ModelCacheKey",
    "NLSQAdapter",
    "NLSQWrapper",
    "STREAMING_AVAILABLE",
    "clear_model_cache",
    "get_cache_stats",
    "get_or_create_fitter",
]
