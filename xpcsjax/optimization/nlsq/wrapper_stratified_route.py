"""Shared stratified-least-squares (>=1M-point) fit route for :class:`NLSQWrapper.fit`.

``NLSQWrapper.fit`` activates this route when angle-stratified chunking has
produced a flat dataset of at least 1,000,000 points with per-angle scaling
enabled (the "double-chunking" case NLSQ's own ``curve_fit``/``curve_fit_large``
cannot handle directly). This ~640-line block used to live inline inside
``NLSQWrapper.fit``: it re-validates bounds, expands per-angle parameters,
re-runs strategy selection (recreating a second HYBRID_STREAMING/OUT_OF_CORE
decision from the stratified, per-angle-expanded point/parameter counts --
distinct from the initial, pre-stratification decision earlier in
``fit()``), tries hybrid streaming, falls back to stratified least-squares,
and assembles the :class:`~xpcsjax.optimization.nlsq.results.OptimizationResult`.

D1 of the 2026-09-15 codebase review (deferred by A4/bf8f35a, which extracted
the sibling out-of-core route into :mod:`wrapper_out_of_core_route` first).
This module is the single owner of that route now; ``wrapper.py`` funnels
through :func:`run_stratified_ls_route`.

Returns ``None`` to signal "fall through to the standard in-memory path" --
the one case where the original inline block did not return: a
``(ValueError, RuntimeError, OSError)`` from the stratified least-squares
solve itself (a ``MemoryError`` still propagates -- the dense fallback needs
STRICTLY MORE memory than the stratified route that just OOM'd, so masking it
as recoverable only guarantees a second, worse OOM).
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.config.types import dict_section
from xpcsjax.optimization.exceptions import AntiDegeneracyConfigError, NLSQTimeAxisError
from xpcsjax.optimization.nlsq.config import safe_positive_int
from xpcsjax.optimization.nlsq.data_prep import same_time_axis
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, config_memory_fraction
from xpcsjax.optimization.nlsq.nlsq_settings import extract_nlsq_settings
from xpcsjax.optimization.nlsq.result_helpers import _info_cov_placeholder
from xpcsjax.optimization.nlsq.results import OptimizationResult, sigma_basis_of
from xpcsjax.optimization.nlsq.robust_loss import host_cost, nonfinite_fit_reason, stamp_cost
from xpcsjax.optimization.nlsq.strategies.chunking import StratificationDiagnostics
from xpcsjax.optimization.nlsq.strategies.residual import (
    create_stratified_residual_function,
    require_configured_instrument_settings,
)
from xpcsjax.optimization.nlsq.strategies.stratified_ls import _n_contributing_rows

if TYPE_CHECKING:
    from xpcsjax.optimization.nlsq.parameter_utils import ResolvedPhysicalParameters
    from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

__all__ = ["run_stratified_ls_route"]


def _laminar_observed_rows(
    analysis_mode: AnalysisMode, stratified_data: Any, chunked_data: Any, info: dict
) -> int | None:
    """Observed rows of a ``laminar_flow`` fit; ``None`` keeps the row count."""
    if analysis_mode != AnalysisMode.LAMINAR_FLOW:
        return None
    # Stratified LS publishes the count its covariance used; streaming does not.
    n_observed = info.get("n_observed")
    if n_observed is None:
        n_observed = _n_contributing_rows(stratified_data, chunked_data.sigma)
    return n_observed


def _stratified_sigma_basis(data: Any, stratified_data: Any) -> str:
    """Name the ``sigma`` that stratified least squares and hybrid streaming divide by.

    Both read ``sigma_rows`` when it is set, else the stratified copy's grid sigma. The
    placeholder flag lives on ``data`` and describes the grid; rows count as the
    placeholder only when they are the placeholder value (repeated angles build them
    from it), not when they override it.
    """
    from xpcsjax.optimization.nlsq.core import _DEFAULT_SIGMA

    is_default = bool(getattr(data, "sigma_is_default", False))
    divisor = getattr(stratified_data, "sigma_rows", None)
    if divisor is None:
        divisor = getattr(stratified_data, "sigma", None)
    else:
        # The placeholder is created in the observation dtype (float32 -> 0.00999999977648),
        # so match exactly the values it can take, never a tolerance window.
        g2_dtype = np.asarray(getattr(data, "g2", 0.0)).dtype
        placeholders = {_DEFAULT_SIGMA}
        if g2_dtype.kind == "f":
            placeholders.add(float(g2_dtype.type(_DEFAULT_SIGMA)))
        is_default = is_default and bool(np.isin(np.asarray(divisor), list(placeholders)).all())
    return sigma_basis_of(divisor, is_default)


def _result_step_chunks(wrapper: NLSQWrapper, data: Any, target_chunk_size: int) -> tuple[Any, str]:
    """Chunk the rows of the streaming result step; return the chunks and how they were cut.

    Without ``chunk_sizes`` the sequential slices of phi-ordered rows miss angles, which the
    residual function refuses. It evaluates every row in one pass whatever the chunking, so
    such rows go in as one chunk.
    """
    if getattr(data, "chunk_sizes", None) is not None:
        return wrapper._create_stratified_chunks(data, target_chunk_size), "stratified"
    return wrapper._create_stratified_chunks(data, max(1, len(data.g2_flat))), "single_chunk"


def run_stratified_ls_route(
    wrapper: NLSQWrapper,
    *,
    stratified_data: Any,
    data: Any,
    per_angle_scaling: bool,
    analysis_mode: AnalysisMode,
    config: Any,
    initial_params: np.ndarray | None,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    resolved_physical: ResolvedPhysicalParameters | None,
    logger: Any,
    start_time: float,
    stratification_diagnostics: StratificationDiagnostics | None,
    retry_method: str | None = None,
    recovery_loss: str | None = None,
) -> OptimizationResult | None:
    """Run the >=1M-point stratified-least-squares route.

    A retry already has a dense scaling head. Keep it on the original method,
    without a second solve on fallback. For recovery only score a first fit
    with placeholder covariance, since both collapse checks require it.

    Parameters mirror what ``NLSQWrapper.fit`` has in hand at the point it
    used to inline this block -- see the module docstring for why this now
    lives in one place. Returns ``None`` when the caller should fall through
    to the standard in-memory path (see module docstring); every other
    outcome either returns an :class:`OptimizationResult` or raises.
    """
    import time

    # Every consumer below reads dt and L from the chunks: they must be the configured ones.
    from xpcsjax.optimization.nlsq.core import (
        _resolve_dt_for_local_fit,
        _resolve_gap_for_local_fit,
    )

    require_configured_instrument_settings(
        stratified_data,
        _resolve_dt_for_local_fit(config, None),
        # Only laminar_flow reads the gap; the static modes' chunks carry whatever the data had.
        _resolve_gap_for_local_fit(config, None, analysis_mode)
        if analysis_mode == AnalysisMode.LAMINAR_FLOW
        else None,
    )

    # The solve models one time axis, read from t1: rows whose t2 holds other times (an
    # upper triangle) would get the wrong model values. Not a ValueError, so the
    # fallbacks below do not turn it into a result.
    if not same_time_axis(
        np.unique(stratified_data.t1_flat),
        np.unique(stratified_data.t2_flat),
        getattr(stratified_data, "dt", None),
    ):
        raise NLSQTimeAxisError(
            "stratified least squares needs one time axis for t1 and t2: they hold different times"
        )

    # Deferred import, resolved at call time on purpose: tests force the
    # streaming tier by monkeypatching these flags on the wrapper module, and
    # _routing_effective_n_params is the wrapper's static-pin owner. (The
    # pure result helpers come from result_helpers at module level.)
    from xpcsjax.optimization.nlsq.wrapper import (
        HYBRID_STREAMING_AVAILABLE,
        STREAMING_AVAILABLE,
        _routing_effective_n_params,
    )

    logger.info("=" * 80)
    logger.info("STRATIFIED LEAST-SQUARES PATH ACTIVATED")
    logger.info("Solving double-chunking problem with NLSQ's least_squares()")
    logger.info("=" * 80)

    # Validate initial parameters
    if initial_params is None:
        raise ValueError("initial_params must be provided")
    validated_params = wrapper._validate_initial_params(initial_params, bounds)

    # Convert bounds
    nlsq_bounds = wrapper._convert_bounds(bounds)

    def ranking_loss(result: OptimizationResult) -> str | None:
        requested = getattr(wrapper, "_rank_loss", None)
        if retry_method is not None or (result.nlsq_diagnostics or {}).get(
            "covariance_is_placeholder"
        ):
            return requested or recovery_loss
        return requested

    # Get physical parameter names for this analysis mode
    physical_param_names = wrapper._get_physical_param_names(analysis_mode)
    logger.info(f"Physical parameters for {analysis_mode}: {physical_param_names}")

    # FIX: Expand scaling parameters for per-angle scaling
    # When per_angle_scaling=True with N angles, we need:
    # - All physical parameters (7 for laminar_flow, 3 for static)
    # - N contrast parameters (one per angle)
    # - N offset parameters (one per angle)
    # Total: n_physical + 2*N parameters
    #
    # Config provides: n_physical + 2 parameters (single contrast, single offset)
    # We must expand: [contrast, offset] → [c0, c1, ..., cN-1, o0, o1, ..., oN-1]

    if per_angle_scaling and retry_method is None:
        # Determine number of angles from stratified data
        n_angles = len(np.unique(stratified_data.phi_flat))
        n_physical = len(physical_param_names)

        logger.info("Expanding scaling parameters for per-angle scaling:")
        logger.info(f"  Angles: {n_angles}")
        logger.info(f"  Physical parameters: {n_physical}")
        logger.info(f"  Input parameters: {len(validated_params)} (expected: {n_physical + 2})")

        # Validate input parameter count
        expected_input = n_physical + 2  # Physical params + single contrast + single offset
        if len(validated_params) != expected_input:
            raise ValueError(
                f"Parameter count mismatch for per-angle scaling: "
                f"got {len(validated_params)}, expected {expected_input} "
                f"({n_physical} physical + 2 scaling). "
                f"For {n_angles} angles, will expand to {n_physical + 2 * n_angles} parameters."
            )

        # Expand compact [contrast, offset, physical...] to per-angle format
        # matching StratifiedResidualFunction order:
        #   [contrast_per_angle, offset_per_angle, physical_params]
        from xpcsjax.optimization.nlsq.data_prep import (
            expand_per_angle_parameters,
        )

        expanded = expand_per_angle_parameters(
            validated_params,
            nlsq_bounds,
            n_angles,
            n_physical,
            logger=logger,
        )
        validated_params = expanded.params
        nlsq_bounds = expanded.bounds

    # Parameter count validation (CRITICAL)
    # Per-angle scaling is always enabled (legacy mode removed Nov 2025)
    n_physical = len(physical_param_names)
    n_angles = len(np.unique(stratified_data.phi_flat))
    expected_params = n_physical + 2 * n_angles

    if len(validated_params) != expected_params:
        raise ValueError(
            f"Parameter count mismatch: got {len(validated_params)}, "
            f"expected {expected_params} "
            f"(physical={n_physical}, per_angle_scaling=True, "
            f"n_angles={n_angles})"
        )

    logger.info(f"Parameter validation passed: {len(validated_params)} parameters")

    # Step: Re-run unified strategy selection with EFFECTIVE parameter count
    # (anti-degeneracy pre-check)
    #
    # The expanded param count (e.g. 53 for 23 angles individual) may be much
    # larger than the effective count after anti-degeneracy mode selection
    # (e.g. 9 for averaged). Using the expanded count for memory estimation
    # can unnecessarily trigger out-of-core routing, which bypasses the
    # anti-degeneracy defense system entirely — causing parameter absorption
    # degeneracy and false convergence.
    #
    # Fix: Pre-check what anti-degeneracy would select, and use the effective
    # param count for memory routing. The actual anti-degeneracy transformation
    # still happens inside _fit_with_stratified_least_squares().
    n_total_points = len(stratified_data.g2_flat)
    actual_n_params = len(validated_params)
    effective_n_params = actual_n_params  # Default: no reduction

    n_angles_check = len(np.unique(stratified_data.phi_flat))
    if per_angle_scaling and config is not None and hasattr(config, "config"):
        nlsq_cfg = extract_nlsq_settings(config.config)
        ad_cfg = dict_section(nlsq_cfg, "anti_degeneracy")
        # Static-pinned resolver owner (spec Seam 1): same numeric outcome
        # as the former inline auto/constant ladder for laminar, but static
        # fits always route on the dense individual count so a static
        # auto/averaged/constant config never under-estimates Jacobian
        # memory and mis-routes a large dataset.
        effective_n_params = _routing_effective_n_params(
            analysis_mode,
            ad_cfg,
            n_phi=n_angles_check,
            n_physical=n_physical,
            actual_n_params=actual_n_params,
        )
        if effective_n_params < actual_n_params:
            logger.info(
                f"Anti-Degeneracy pre-check: effective params "
                f"{effective_n_params} (expanded: {actual_n_params})"
            )

    # Resolved through the wrapper module at call time, not the module-level
    # import above: tests (and any caller) that monkeypatch
    # ``xpcsjax.optimization.nlsq.wrapper.select_nlsq_strategy`` to force a
    # tier must still steer this re-check, exactly as they did when the
    # block lived inside ``NLSQWrapper.fit``. Function-local import: wrapper
    # imports this module lazily, so there is no cycle at import time.
    from xpcsjax.optimization.nlsq import wrapper as _wrapper_mod

    strategy_recheck = _wrapper_mod.select_nlsq_strategy(
        n_total_points, effective_n_params, config_memory_fraction(config)
    )

    logger.info(
        f"Strategy re-check (with {effective_n_params} effective params, "
        f"{actual_n_params} expanded): "
        f"{strategy_recheck.strategy.value} ({strategy_recheck.reason})"
    )

    # Route to OUT_OF_CORE if peak memory exceeds threshold
    if retry_method == "out_of_core_recheck_delegation" or (
        retry_method is None and strategy_recheck.strategy == NLSQStrategy.OUT_OF_CORE
    ):
        # Safety check: warn if anti-degeneracy would have prevented this
        if effective_n_params < actual_n_params:
            logger.warning(
                f"Out-of-core triggered with {actual_n_params} expanded params, "
                f"but anti-degeneracy would reduce to {effective_n_params}. "
                f"This should not happen - the pre-check should have used "
                f"effective params for memory estimation. Check routing logic."
            )
        logger.info("=" * 80)
        logger.info("OUT-OF-CORE ACCUMULATION MODE (Re-check)")
        logger.info(
            f"Peak memory ({strategy_recheck.peak_memory_gb:.1f} GB) exceeds "
            f"threshold ({strategy_recheck.threshold_gb:.1f} GB)"
        )
        logger.info("Using chunk-wise J^T J accumulation for memory efficiency")
        logger.info("=" * 80)

        from xpcsjax.optimization.nlsq.wrapper_out_of_core_route import (
            run_out_of_core_route,
        )

        return run_out_of_core_route(
            stratified_data=stratified_data,
            data=data,
            per_angle_scaling=per_angle_scaling,
            physical_param_names=physical_param_names,
            initial_params=validated_params,
            bounds=nlsq_bounds,
            logger=logger,
            config=config,
            analysis_mode=analysis_mode,
            n_points=n_total_points,
            n_phi=n_angles_check,
            resolved_physical=resolved_physical,
            start_time=start_time,
            strategy_reason=strategy_recheck.reason,
            recovery_tag="out_of_core_recheck_delegation",
            fast_mode_override=wrapper.fast_mode,
            # The same default as NLSQWrapper.fit's loss_name.
            loss_name=wrapper._extract_nlsq_settings(config).get("loss") or "soft_l1",
            rank_loss=getattr(wrapper, "_rank_loss", None) or recovery_loss,
        )

    # Route to HYBRID_STREAMING if index array exceeds threshold (extreme scale)
    if strategy_recheck.strategy == NLSQStrategy.HYBRID_STREAMING:
        if not HYBRID_STREAMING_AVAILABLE:
            logger.critical(
                "AdaptiveHybridStreamingOptimizer required for extreme-scale "
                f"dataset ({n_total_points:,} points) but not available."
            )
            raise MemoryError(
                f"Dataset too large for RAM (index={strategy_recheck.index_memory_gb:.1f} GB > "
                f"threshold={strategy_recheck.threshold_gb:.1f} GB) and Streaming unavailable."
            )
        logger.warning(
            f"Extreme-scale dataset: {strategy_recheck.reason}. "
            "Proceeding with Adaptive Hybrid Streaming."
        )
        # Fall through to streaming path below (use_streaming_mode will be set)

    # Extract target chunk size from config
    target_chunk_size = 100_000  # Default
    hybrid_streaming_config = None
    use_streaming_mode = False
    use_hybrid_streaming = False

    # Memory routing was decided above by ``select_nlsq_strategy`` (``memory_fraction``).
    if config is not None and hasattr(config, "config"):
        strat_config = dict_section(dict_section(config.config, "optimization"), "stratification")
        target_chunk_size = safe_positive_int(strat_config.get("target_chunk_size"), 100_000)

        # Extract streaming configuration
        nlsq_config = extract_nlsq_settings(config.config)
        hybrid_streaming_config = nlsq_config.get("hybrid_streaming", {})

    # Check for hybrid streaming mode (preferred for large datasets)
    if hybrid_streaming_config is not None:
        use_hybrid_streaming = hybrid_streaming_config.get("enable", False)

    # Check for forced streaming mode from config
    # Also set from strategy_recheck if it returned HYBRID_STREAMING
    if config is not None and hasattr(config, "config"):
        nlsq_config = extract_nlsq_settings(config.config)
        use_streaming_mode = nlsq_config.get("use_streaming", False)

    # Set streaming mode if strategy_recheck returned HYBRID_STREAMING (extreme scale)
    # This unified decision replaces the legacy _should_use_streaming() check
    if strategy_recheck.strategy == NLSQStrategy.HYBRID_STREAMING:
        logger.info("=" * 80)
        logger.info("HYBRID STREAMING MODE (Strategy Re-check)")
        logger.info(
            f"Index array ({strategy_recheck.index_memory_gb:.1f} GB) exceeds "
            f"threshold ({strategy_recheck.threshold_gb:.1f} GB)"
        )
        logger.info("=" * 80)
        use_streaming_mode = True

    # Log strategy decision for STANDARD (in-memory) path
    if not use_streaming_mode:
        logger.info(
            f"Memory check: {strategy_recheck.reason}. "
            "Proceeding with in-memory stratified least-squares."
        )

    # Set when the requested streaming solve did not produce the result.
    streaming_fallback_reason: str | None = None

    # Use streaming optimizer if needed
    if retry_method is not None:
        use_streaming_mode = retry_method == "hybrid_streaming_optimizer_method"
    if use_streaming_mode:
        # Prefer AdaptiveHybridStreamingOptimizer when available
        # It fixes shear-term gradients, convergence, and covariance issues
        # Use hybrid if: (1) explicitly enabled, OR (2) basic streaming unavailable
        use_hybrid = HYBRID_STREAMING_AVAILABLE and (
            use_hybrid_streaming or not STREAMING_AVAILABLE
        )

        if use_hybrid:
            logger.info("=" * 80)
            logger.info("ADAPTIVE HYBRID STREAMING MODE (Preferred)")
            logger.info(
                "Using NLSQ AdaptiveHybridStreamingOptimizer for better "
                "convergence and parameter estimation"
            )
            logger.info("=" * 80)
            # Extract anti-degeneracy config for defense system
            anti_degeneracy_config = nlsq_config.get("anti_degeneracy", {})
            # The same default as NLSQWrapper.fit's loss_name.
            hybrid_loss = wrapper._extract_nlsq_settings(config).get("loss") or "soft_l1"
            try:
                popt, pcov, info = wrapper._fit_with_stratified_hybrid_streaming(
                    stratified_data=stratified_data,
                    per_angle_scaling=per_angle_scaling,
                    physical_param_names=physical_param_names,
                    initial_params=validated_params,
                    bounds=nlsq_bounds,
                    logger=logger,
                    hybrid_config=hybrid_streaming_config,
                    anti_degeneracy_config=anti_degeneracy_config,
                    resolved_physical=resolved_physical,
                    loss=hybrid_loss,
                )

                # Compute final residuals for result creation
                residual_data = stratified_data
                if (info.get("whitened") or info.get("n_held_scaling")) and getattr(
                    stratified_data, "sigma", None
                ) is None:
                    # The solve used unit weights, but the evaluator masks every
                    # residual when sigma is None.
                    residual_data = copy.copy(stratified_data)
                    residual_data.sigma = 1.0
                chunked_data, result_chunking = _result_step_chunks(
                    wrapper, residual_data, target_chunk_size
                )
                residual_fn = create_stratified_residual_function(
                    stratified_data=chunked_data,
                    per_angle_scaling=per_angle_scaling,
                    physical_param_names=physical_param_names,
                    logger=cast(logging.Logger | None, logger),
                    validate=False,
                )
                final_residuals = residual_fn(popt)
                n_data = len(final_residuals)
                n_observed = _laminar_observed_rows(
                    analysis_mode, stratified_data, chunked_data, info
                )
                if n_observed is None and analysis_mode != AnalysisMode.LAMINAR_FLOW:
                    # A robust static layer-2 fit publishes the rows its objective observed.
                    n_observed = info.get("n_observed")

                # Get execution time
                execution_time = time.time() - start_time

                # The solver's success flag does not see a sum of squares that overflowed under a
                # bounded loss: check the residuals the result publishes.
                _residuals_np = np.asarray(final_residuals, dtype=np.float64)
                _hs_failure = (
                    None  # ``linear`` keeps its previous behaviour: no such check
                    if hybrid_loss == "linear"
                    else nonfinite_fit_reason(
                        float(np.sum(_residuals_np**2)), host_cost(_residuals_np, hybrid_loss)
                    )
                    or info.get("failure_reason")
                )
                if _hs_failure is not None:
                    logger.warning(f"{_hs_failure}; not reporting convergence.")

                # Compute effective DOF for reduced_chi_squared.
                # In averaged mode, popt has compressed length (e.g. 9),
                # but the true model DOF is 2*n_phi + n_physical (e.g. 53).
                # A fixed physical parameter must not consume a DOF either --
                # subtract the fixed count from n_physical before computing
                # the constrained-mode formula, and override the
                # individual-mode None fallback (which would otherwise
                # default to len(popt), overcounting by the fixed count
                # since popt is restored to full length by this point).
                _hs_n_fixed_physical = (
                    0
                    if resolved_physical is None
                    else n_physical - int(resolved_physical.free_mask.sum())
                )
                _hs_n_params_effective: int | None = None
                if per_angle_scaling and anti_degeneracy_config:
                    from xpcsjax.optimization.nlsq.per_angle_mode import (
                        effective_constrained_dof as _eff_dof,
                    )
                    from xpcsjax.optimization.nlsq.per_angle_mode import (
                        resolve_per_angle_mode_static_pinned as _resolve_pam_pinned,
                    )

                    _hs_ad_mode = anti_degeneracy_config.get("per_angle_mode", "auto")
                    _hs_thresh = anti_degeneracy_config.get("constant_scaling_threshold", 3)
                    # Resolve through the static pin so a static fit's DOF reflects
                    # the dense individual vector (2*n_phi + n_physical), not the
                    # inert config token. EXPLICIT averaged still gets the expanded
                    # constrained DOF on laminar (Codex Finding 2).
                    _hs_n_params_effective = _eff_dof(
                        _resolve_pam_pinned(
                            _hs_ad_mode,
                            n_angles_check,
                            _hs_thresh,
                            is_laminar_flow=(analysis_mode == AnalysisMode.LAMINAR_FLOW),
                        ),
                        n_phi=n_angles_check,
                        n_physical=n_physical - _hs_n_fixed_physical,
                    )
                if _hs_n_params_effective is None and _hs_n_fixed_physical > 0:
                    _hs_n_params_effective = len(popt) - _hs_n_fixed_physical
                # A held contrast/offset is not a degree of freedom either.
                _hs_n_held = int(info.get("n_held_scaling", 0))
                if _hs_n_held:
                    if _hs_n_params_effective is None:
                        _hs_n_params_effective = len(popt) - _hs_n_fixed_physical
                    _hs_n_params_effective -= _hs_n_held

                # Create result
                result = wrapper._create_fit_result(
                    popt=popt,
                    pcov=pcov,
                    residuals=final_residuals,
                    n_data=n_data,
                    iterations=info.get("nit", 0),
                    execution_time=execution_time,
                    convergence_status="failed"
                    if _hs_failure is not None
                    else (
                        info.get("convergence_status")
                        or ("converged" if info.get("success", False) else "failed")
                    ),
                    convergence_reason=info.get("convergence_reason"),
                    solver_status=info.get("status"),
                    recovery_actions=["hybrid_streaming_optimizer_method"],
                    streaming_diagnostics={
                        **(info.get("hybrid_streaming_diagnostics") or {}),
                        "result_step_chunking": result_chunking,
                    },
                    stratification_diagnostics=stratification_diagnostics,
                    diagnostics_payload=None,
                    # The whitened route publishes the count its covariance used.
                    n_params_effective=info.get("n_params_effective", _hs_n_params_effective),
                    anti_degeneracy_info=info.get("anti_degeneracy"),
                    covariance_is_placeholder=_info_cov_placeholder(info),
                    n_data_observed=n_observed,
                )
                result.device_info["sigma_basis"] = _stratified_sigma_basis(data, stratified_data)
                if _hs_failure is not None:
                    result.nlsq_diagnostics = {
                        **(result.nlsq_diagnostics or {}),
                        "failure_reason": _hs_failure,
                    }

                # A fixed physical parameter's true covariance diagonal is
                # exactly 0 -- `fit_with_stratified_hybrid_streaming`
                # already restores it that way. But `_create_fit_result`'s
                # `_safe_uncertainties_from_pcov` floors ANY near-zero
                # diagonal entry as a numerical-safety net for genuinely
                # singular/ill-conditioned solves; it cannot distinguish
                # "singular" from "deliberately fixed". Force the reported
                # uncertainty back to exactly 0.0 at every FIXED physical
                # position, mirroring `_post_process_results`'s equivalent
                # re-zero for the plain/out-of-core/stratified-LS tiers.
                from xpcsjax.optimization.nlsq.parameter_utils import (
                    zero_fixed_uncertainties,
                    zero_held_scaling_slots,
                )

                zero_held_scaling_slots(result, info.get("held_scaling_slots"))
                result.uncertainties = zero_fixed_uncertainties(
                    result.uncertainties, resolved_physical
                )

                logger.info("=" * 80)
                logger.info("HYBRID STREAMING OPTIMIZATION COMPLETE")
                logger.info(
                    f"Final chi2: {result.chi_squared:.4e}, "
                    f"Reduced chi2: {result.reduced_chi_squared:.4f}"
                )
                logger.info("=" * 80)

                # The start is scored by the data-only cost of the final residuals only when the
                # solve reported that it applied the loss (``solve_applied_loss``); otherwise it
                # stays unscored.
                rank_loss = ranking_loss(result)
                if rank_loss is not None:
                    stamp_cost(
                        result,
                        final_residuals,
                        str(rank_loss),
                        loss_aware=bool(info.get("solve_applied_loss"))
                        and str(rank_loss) == hybrid_loss,
                        # A full objective that is not finite leaves nothing to rank by.
                        native_cost=info.get("retained_objective"),
                    )
                return result

            except AntiDegeneracyConfigError:
                raise
            except (ValueError, RuntimeError, MemoryError, OSError) as e:
                if retry_method is not None:
                    raise
                logger.warning(
                    f"Hybrid streaming optimization failed: {e}\n"
                    f"Falling back to stratified least-squares...",
                    exc_info=True,
                )
                streaming_fallback_reason = f"hybrid streaming: {type(e).__name__}: {e}"
                # Fall through to stratified least-squares

        if not STREAMING_AVAILABLE:
            streaming_fallback_reason = "hybrid streaming: optimizer not available"
            # AdaptiveHybridStreamingOptimizer not available
            logger.error(
                "Streaming mode requested but AdaptiveHybridStreamingOptimizer "
                "not available. Upgrade NLSQ. "
                "Falling back to stratified least-squares."
            )
            # Fall through to stratified least-squares

    # Extract NLSQ config dict for tolerance propagation and anti-degeneracy
    nlsq_config_dict = None
    anti_degeneracy_config = None
    if config is not None and hasattr(config, "config"):
        nlsq_config_dict = extract_nlsq_settings(config.config)
        anti_degeneracy_config = nlsq_config_dict.get("anti_degeneracy", {})
        if anti_degeneracy_config:
            logger.info(
                f"Anti-Degeneracy config loaded: per_angle_mode="
                f"{anti_degeneracy_config.get('per_angle_mode', 'auto')}"
            )
    elif isinstance(config, dict):
        # Only the loss is forwarded: a plain dict's other settings were never read here, so
        # honouring them would move results off main. Without the loss ``linear`` would resolve
        # to the ``soft_l1`` default.
        nlsq_config_dict = {"loss": extract_nlsq_settings(config).get("loss")}

    # Call stratified least_squares optimization
    try:
        popt, pcov, info = wrapper._fit_with_stratified_least_squares(
            stratified_data=stratified_data,
            per_angle_scaling=per_angle_scaling,
            physical_param_names=physical_param_names,
            initial_params=validated_params,
            bounds=nlsq_bounds,
            logger=logger,
            target_chunk_size=target_chunk_size,
            anti_degeneracy_config=anti_degeneracy_config,
            nlsq_config_dict=nlsq_config_dict,
            analysis_mode=analysis_mode,
            resolved_physical=resolved_physical,
        )

        # Compute final residuals for result creation
        # We need to recreate the residual function to compute final residuals
        chunked_data = wrapper._create_stratified_chunks(stratified_data, target_chunk_size)
        residual_fn = create_stratified_residual_function(
            stratified_data=chunked_data,
            per_angle_scaling=per_angle_scaling,
            physical_param_names=physical_param_names,
            logger=cast(logging.Logger | None, logger),
            validate=False,  # Already validated
        )
        final_residuals = residual_fn(popt)
        n_data = len(final_residuals)
        n_observed = _laminar_observed_rows(analysis_mode, stratified_data, chunked_data, info)

        # Get execution time
        execution_time = time.time() - start_time

        # Compute effective DOF for reduced_chi_squared.
        # In averaged mode, popt has compressed length (e.g. 9),
        # but the true model DOF is 2*n_phi + n_physical (e.g. 53).
        _sls_n_params_effective: int | None = None
        # A fixed physical parameter must not consume a DOF (popt is restored
        # to full length by this point).
        _sls_n_fixed_physical = (
            0 if resolved_physical is None else n_physical - int(resolved_physical.free_mask.sum())
        )
        if per_angle_scaling:
            from xpcsjax.optimization.nlsq.per_angle_mode import (
                effective_constrained_dof as _eff_dof,
            )
            from xpcsjax.optimization.nlsq.per_angle_mode import (
                resolve_per_angle_mode_static_pinned as _resolve_pam_pinned,
            )

            # An empty/absent anti_degeneracy block still activates averaged
            # scaling downstream (stratified_ls gates on `is not None`), so the
            # DOF must come from the resolved default mode, not len(popt).
            _sls_ad_cfg = anti_degeneracy_config or {}
            _sls_ad_mode = _sls_ad_cfg.get("per_angle_mode", "auto")
            _sls_thresh = _sls_ad_cfg.get("constant_scaling_threshold", 3)
            # Resolve through the static pin so a static fit's DOF reflects the
            # dense individual vector (2*n_phi + n_physical), not the inert config
            # token. EXPLICIT averaged still gets the expanded constrained DOF on
            # laminar (Codex Finding 2).
            _sls_n_params_effective = _eff_dof(
                _resolve_pam_pinned(
                    _sls_ad_mode,
                    n_angles_check,
                    _sls_thresh,
                    is_laminar_flow=(analysis_mode == AnalysisMode.LAMINAR_FLOW),
                ),
                n_phi=n_angles_check,
                n_physical=n_physical - _sls_n_fixed_physical,
            )
        if _sls_n_params_effective is None and _sls_n_fixed_physical > 0:
            _sls_n_params_effective = len(popt) - _sls_n_fixed_physical

        # Create result
        result = wrapper._create_fit_result(
            popt=popt,
            pcov=pcov,
            residuals=final_residuals,
            n_data=n_data,
            iterations=info.get("nit", 0),
            execution_time=execution_time,
            convergence_status=("converged" if info.get("success", False) else "failed"),
            convergence_reason=info.get("convergence_reason"),
            solver_status=info.get("status"),
            recovery_actions=["stratified_least_squares_method"],
            streaming_diagnostics=None,
            stratification_diagnostics=stratification_diagnostics,
            diagnostics_payload=None,
            # The count the covariance used; the config token can disagree
            # (e.g. a disabled controller fits the dense vector).
            n_params_effective=info.get("n_params_effective", _sls_n_params_effective),
            anti_degeneracy_info=info.get("anti_degeneracy"),
            covariance_is_placeholder=_info_cov_placeholder(info),
            n_data_observed=n_observed,
        )

        # A fixed physical parameter's true covariance diagonal is
        # exactly 0 -- `fit_with_stratified_least_squares` already
        # restores it that way. But `_create_fit_result`'s
        # `_safe_uncertainties_from_pcov` floors ANY near-zero
        # diagonal entry as a numerical-safety net for genuinely
        # singular/ill-conditioned solves; it cannot distinguish
        # "singular" from "deliberately fixed". Force the reported
        # uncertainty back to exactly 0.0 at every FIXED physical
        # position, mirroring `_post_process_results`'s equivalent
        # re-zero for the plain/out-of-core tiers.
        from xpcsjax.optimization.nlsq.parameter_utils import (
            zero_fixed_uncertainties,
            zero_held_scaling_slots,
        )

        result.uncertainties = zero_fixed_uncertainties(result.uncertainties, resolved_physical)
        zero_held_scaling_slots(result, info.get("held_scaling_slots"))

        # shortcut: if this solve fails too, the standard path below drops the
        # reason; carry it through NLSQWrapper.fit if that double failure matters.
        if streaming_fallback_reason is not None:
            result.device_info["fallback_occurred"] = True
            result.device_info["fallback_reason"] = streaming_fallback_reason

        result.device_info["sigma_basis"] = _stratified_sigma_basis(data, stratified_data)

        logger.info("=" * 80)
        logger.info("STRATIFIED LEAST-SQUARES COMPLETE")
        logger.info(
            f"Final chi2: {result.chi_squared:.4e}, Reduced chi2: {result.reduced_chi_squared:.4f}"
        )
        logger.info("=" * 80)

        rank_loss = ranking_loss(result)
        if rank_loss is not None:
            stamp_cost(
                result,
                final_residuals,
                str(rank_loss),
                loss_aware=True,  # LS uses the loss
                native_cost=None if info.get("native_solve_usable", True) else float("inf"),
            )
        return result

    except MemoryError:
        # The dense in-memory curve_fit_large fallback below needs
        # STRICTLY MORE memory than the stratified route that just
        # OOM'd (it re-materializes the full, unchunked residual/
        # Jacobian) -- falling through here only guarantees a second,
        # worse OOM. Propagate instead of masking it as recoverable.
        raise
    except AntiDegeneracyConfigError:
        raise  # configuration error, not a solver failure
    except (ValueError, RuntimeError, OSError) as e:
        if retry_method is not None:
            raise
        logger.error(
            f"Stratified least_squares failed: {e}\n"
            f"Falling back to standard curve_fit_large path..."
        )
        # Fall through to standard optimization path below
        return None
