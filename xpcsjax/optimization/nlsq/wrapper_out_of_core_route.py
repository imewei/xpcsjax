"""Shared out-of-core (>=75% RAM) fit route for :class:`NLSQWrapper.fit`.

``NLSQWrapper.fit`` can decide to route to the out-of-core accumulator from
two places: the initial memory-based strategy decision (before any
stratification), and a strategy *recheck* after angle-stratified chunking
resolves the effective per-angle parameter count. Both call sites used to
carry their own ~90-line copy of "run the accumulator, un-placeholder pcov,
re-zero fixed-parameter uncertainties, compute DOF, derive quality_flag,
build ``OptimizationResult``", and the copies had drifted in how they counted
degrees of freedom. The count now comes from the strategy itself
(``info["n_params_effective"]``), the one its covariance used.

This module is the single owner of that route now; both call sites in
``wrapper.py`` funnel through :func:`run_out_of_core_route`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.config.types import dict_section
from xpcsjax.optimization.exceptions import NLSQPreStratifiedInputError
from xpcsjax.optimization.nlsq.parameter_utils import zero_fixed_uncertainties
from xpcsjax.optimization.nlsq.result_helpers import (
    _info_cov_placeholder,
    _laminar_anti_degeneracy_block,
    _uncertainties_from_pcov,
)
from xpcsjax.optimization.nlsq.results import (
    OptimizationResult,
    QualityFlag,
    quality_flag_from_reduced_chi2,
    sigma_basis_of,
)
from xpcsjax.optimization.nlsq.robust_loss import stamp_accumulated_cost
from xpcsjax.optimization.nlsq.strategies.out_of_core import (
    fit_with_out_of_core_accumulation,
)

if TYPE_CHECKING:
    from xpcsjax.optimization.nlsq.parameter_utils import ResolvedPhysicalParameters

__all__ = ["run_out_of_core_route"]


def run_out_of_core_route(
    *,
    stratified_data: Any,
    data: Any,
    per_angle_scaling: bool,
    physical_param_names: list[str],
    initial_params: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    logger: Any,
    config: Any,
    analysis_mode: AnalysisMode,
    n_points: int,
    n_phi: int,
    resolved_physical: ResolvedPhysicalParameters | None,
    start_time: float,
    strategy_reason: str,
    recovery_tag: str,
    fast_mode_override: bool = False,
    fit_ooc: Callable[..., tuple[np.ndarray, np.ndarray, dict]] = fit_with_out_of_core_accumulation,
    loss_name: str = "linear",
    rank_loss: str | None = None,
) -> OptimizationResult:
    """Run the out-of-core accumulator and assemble its ``OptimizationResult``.

    Parameters mirror what each of ``NLSQWrapper.fit``'s two OOC call sites
    already had in hand -- see the module docstring for why this now lives in
    one place. ``n_phi`` is accepted from both call sites and not used: the
    degrees of freedom come from the strategy's ``n_params_effective``.

    ``loss_name`` is the configured robust loss the accumulator minimizes (both call sites
    pass it; ``"linear"`` is plain least squares). ``rank_loss`` is the wrapper's ranking loss
    (``None`` unless a ranking caller asked): the result then carries the accumulated cost.
    """
    import time

    # The accumulator reads g2 as a (n_phi, n_t1, n_t2) grid in axis order; rows in any
    # other order would be paired with the wrong times and fitted without an error.
    # Rows are flat observations with one coordinate each. A row field left as None, or a
    # flat cache carried beside a gridded (multi-dimensional) g2, is not row input.
    phi_flat, g2 = getattr(data, "phi_flat", None), np.asarray(getattr(data, "g2", []))
    if phi_flat is not None and g2.ndim == 1 and np.size(phi_flat) == g2.size:
        raise NLSQPreStratifiedInputError(
            "the out-of-core route cannot read pre-stratified rows (phi_flat, t1_flat, "
            "t2_flat, g2_flat): it reads g2 as a (n_phi, n_t1, n_t2) grid. Pass gridded data."
        )

    # A null or non-mapping section reads as absent (``dict_section`` warns on the latter).
    ad_cfg: dict[str, Any] = {}
    opt_cfg: dict[str, Any] = {}
    if config is not None and hasattr(config, "config"):
        opt_cfg = dict_section(config.config, "optimization")
        ad_cfg = dict_section(dict_section(opt_cfg, "nlsq"), "anti_degeneracy")

    use_fast_mode = fast_mode_override or bool(opt_cfg.get("fast_chi2_mode", False))

    popt, pcov, info = fit_ooc(
        stratified_data=stratified_data,
        data=data,
        per_angle_scaling=per_angle_scaling,
        physical_param_names=physical_param_names,
        initial_params=initial_params,
        bounds=bounds,
        log=logger,
        config=config,
        fast_chi2_mode=use_fast_mode,
        anti_degeneracy_config=ad_cfg,
        resolved_physical=resolved_physical,
        analysis_mode=analysis_mode,
        loss=loss_name,
    )

    execution_time = time.time() - start_time

    # A robust fit that observed no row has a zero cost and sum of squares by construction: it is
    # no fit, and never a finite ranking score. (``linear`` is unchanged: no stamp, and the
    # strategy already reports it failed.)
    no_observations = loss_name != "linear" and info.get("n_observed") == 0
    if no_observations:
        info = {
            **info,
            "convergence_status": "failed",
            "failure_reason": "no observations: every row is masked",
            "cost": math.inf,
        }

    # The strategy's count (fixed parameters removed) is the one its covariance used.
    dof = info.get("n_params_effective", len(popt))
    # laminar_flow, and any robust fit, count the rows that carry a residual, as the covariance does
    # (``linear`` static keeps the input row count).
    n_observed = (
        info.get("n_observed")
        if analysis_mode == AnalysisMode.LAMINAR_FLOW or loss_name != "linear"
        else None
    )
    no_observed_dof = n_observed is not None and n_observed <= dof
    quality_flag: QualityFlag
    if no_observed_dof:
        reduced_chi2 = np.nan
        quality_flag = "unknown"
    else:
        n_rows = n_points if n_observed is None else n_observed
        reduced_chi2 = info.get("chi_squared", 0.0) / max(1, n_rows - dof)
        quality_flag = quality_flag_from_reduced_chi2(reduced_chi2)

    is_placeholder = _info_cov_placeholder(info) or no_observed_dof
    pcov, uncertainties = _uncertainties_from_pcov(pcov, len(popt), is_placeholder=is_placeholder)

    # A fixed physical parameter's true covariance diagonal is exactly 0
    # (out_of_core.py's masked pcov build never writes a nonzero value
    # there); keep the reported uncertainty exactly 0.0 there even on a
    # placeholder (NaN) covariance.
    uncertainties = zero_fixed_uncertainties(uncertainties, resolved_physical)

    result = OptimizationResult(
        parameters=popt,
        uncertainties=uncertainties,
        covariance=pcov,
        chi_squared=info.get("chi_squared", 0.0),
        reduced_chi_squared=reduced_chi2,
        convergence_status=info.get("convergence_status", "unknown"),
        iterations=info.get("iterations", 0),
        execution_time=execution_time,
        device_info={
            "device": "cpu_accumulated",
            "strategy": "out_of_core",
            "fast_mode": use_fast_mode,
            "decision": strategy_reason,
            "sigma_basis": sigma_basis_of(
                getattr(data, "sigma", None), getattr(data, "sigma_is_default", False)
            ),
        },
        recovery_actions=[recovery_tag],
        quality_flag=quality_flag,
        # Anti-degeneracy is unsupported on the out-of-core path; emit the
        # symmetric inactive markers so this result mirrors the contract.
        nlsq_diagnostics={
            **_laminar_anti_degeneracy_block(None),
            "covariance_is_placeholder": bool(is_placeholder),
            # Why a robust fit is not converged (a non-finite cost or sum of squares), if it is not.
            **({"failure_reason": info["failure_reason"]} if "failure_reason" in info else {}),
        },
    )
    # The accumulator minimized the loss (linear: nothing to rank), so the cost it accumulated at
    # the returned point is the fit's data-only cost; the full unstrided refresh produced it.
    if rank_loss is not None and "cost" in info:
        stamp_accumulated_cost(
            result, info["cost"], info["chi_squared"], rank_loss, loss_aware=True
        )
    return result
